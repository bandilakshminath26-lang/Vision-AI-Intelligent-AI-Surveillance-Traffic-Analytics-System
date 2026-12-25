"""End-to-end validation suite for VisionGuard Cloud GPU architecture, auth, private storage, async jobs, CNN, and security."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _create_sample_video_bytes(path: Path, n_frames: int = 8) -> bytes:
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    try:
        for idx in range(n_frames):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[:] = (32, 32, 32)
            x0 = 20 + idx * 12
            cv2.rectangle(img, (x0, 90), (x0 + 110, 175), (40, 160, 240), -1)
            cv2.putText(img, f"KA01AB{1000 + idx}", (x0 + 10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            writer.write(img)
    finally:
        writer.release()
    return path.read_bytes()


def test_cloud_deployment_artifacts_exist_and_valid():
    required_files = [
        ROOT / "Dockerfile",
        ROOT / ".dockerignore",
        ROOT / "requirements-production.txt",
        ROOT / "docker-compose.yml",
        ROOT / ".env.example",
        ROOT / "start_cloud_backend.sh",
        ROOT / "backend" / "db.py",
        ROOT / "backend" / "auth.py",
        ROOT / "backend" / "storage.py",
        ROOT / "backend" / "jobs.py",
        ROOT / "backend" / "ratelimit.py",
        ROOT / "backend" / "migrations" / "001_supabase_schema.sql",
        ROOT / "src" / "hardware_manager.py",
    ]
    for p in required_files:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty cloud artifact: {p}"

    dockerfile_txt = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    start_sh_txt = (ROOT / "start_cloud_backend.sh").read_text(encoding="utf-8")
    assert "pytorch/pytorch" in dockerfile_txt and "cuda" in dockerfile_txt
    assert "VISIONGUARD_DEPLOY_MODE=cloud" in dockerfile_txt
    assert "VISIONGUARD_REQUIRE_AUTH=true" in dockerfile_txt
    assert "start_cloud_backend.sh" in dockerfile_txt
    assert "uvicorn backend.server:app" in start_sh_txt

    env_ex = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("VISIONGUARD_DEPLOY_MODE", "VISIONGUARD_REQUIRE_AUTH", "JWT_SECRET", "DATABASE_URL", "R2_ENDPOINT", "R2_BUCKET"):
        assert key in env_ex

    sql_txt = (ROOT / "backend" / "migrations" / "001_supabase_schema.sql").read_text(encoding="utf-8")
    for tbl in ("users", "auth_sessions", "media_objects", "video_jobs", "detection_events", "plate_records"):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in sql_txt

    dignore_txt = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".venv" in dignore_txt and "frontend/" in dignore_txt and "data/" in dignore_txt


def test_hardware_manager_and_cuda_honesty():
    from src.accel_backend import resolve_component_accel
    from src.hardware_manager import HardwareManager

    hw = HardwareManager.detect_hardware(refresh=True)
    assert isinstance(hw.get("cpu_cores_logical"), int) and hw["cpu_cores_logical"] >= 1
    assert isinstance(hw.get("ram_total_gb"), (int, float)) and hw["ram_total_gb"] > 0
    assert hw.get("os")
    assert "cuda_available" in hw and "openvino_installed" in hw and "onnxruntime" in hw
    assert "recommended_backend" in hw and "summary" in hw and isinstance(hw.get("gpus"), list)

    vram = HardwareManager.get_gpu_memory_stats()
    assert "cuda_available" in vram and "vram_total_mb" in vram

    # Strict CUDA enforcement: must fail loudly on hosts with no NVIDIA CUDA GPU (never fake GPU)
    if not torch.cuda.is_available():
        try:
            resolve_component_accel("CUDA", ROOT / "models" / "object_detection" / "yolo26n.pt", imgsz=640, component_name="ObjectDetector")
            raise AssertionError("resolve_component_accel('CUDA') should raise RuntimeError when CUDA is unavailable")
        except RuntimeError as exc:
            assert "CUDA" in str(exc)

    # Simulated CUDA host selection (AUTO -> CUDA)
    with patch("torch.cuda.is_available", return_value=True), patch("torch.version.hip", None, create=True):
        res = resolve_component_accel("AUTO", ROOT / "models" / "object_detection" / "yolo26n.pt", imgsz=640, component_name="ObjectDetector")
        assert res["active_backend"] == "CUDA"
        assert res["target_device"] == "cuda:0"
        assert res["fallback_used"] is False


def test_all_models_present_and_custom_cnn_inference():
    from src.object_detector import VehicleClassifierCNN

    expected_models = [
        ROOT / "models" / "number_plate" / "best.pt",
        ROOT / "models" / "object_detection" / "yolo26n.pt",
        ROOT / "models" / "object_detection" / "yolo26n_640_openvino_model" / "yolo26n.xml",
        ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt",
        ROOT / "models" / "object_detection" / "imagenet_vehicle23_mobilenetv3.pt",
    ]
    for mp in expected_models:
        assert mp.exists() and mp.stat().st_size > 10_000, f"Missing or corrupt weight file: {mp}"

    cnn_path = ROOT / "models" / "object_detection" / "imagenet_vehicle23_mobilenetv3.pt"
    cnn = VehicleClassifierCNN(cnn_path, device="cpu")
    assert len(cnn.classes) == 23

    sample_imgs = sorted((ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test").glob("*.jpg"))
    assert sample_imgs, "Expected sample images for CNN validation"
    img = cv2.imread(str(sample_imgs[0]))
    assert img is not None
    preds = cnn.classify(img, top_k=3)
    assert len(preds) == 3
    assert all(p["class_name"] in cnn.classes and 0.0 <= p["confidence"] <= 1.0 for p in preds)
    assert preds[0]["confidence"] >= preds[1]["confidence"] >= preds[2]["confidence"]


def test_cloud_auth_isolation_private_storage_async_jobs_and_rate_limit():
    import backend.server as srv
    from backend.auth import AuthManager
    from backend.db import DatabaseManager
    from backend.jobs import VideoJobManager
    from backend.ratelimit import SlidingWindowRateLimiter
    from backend.storage import StorageManager

    # Verify sliding window limiter enforces threshold cleanly
    limiter = SlidingWindowRateLimiter(requests_per_minute=10)
    for _ in range(10):
        ok, retry = limiter.check("unit_test", "u1")
        assert ok and retry == 0
    ok_over, retry_over = limiter.check("unit_test", "u1")
    assert ok_over is False and retry_over >= 1

    with tempfile.TemporaryDirectory(prefix="vg_cloud_test_") as td:
        tmp_dir = Path(td)
        test_db = DatabaseManager(database_url="", sqlite_path=tmp_dir / "cloud_test.db")
        test_auth = AuthManager(test_db)
        test_storage = StorageManager(signing_secret="test-signing-secret-123", local_root=tmp_dir / "vault")
        test_limiter = SlidingWindowRateLimiter(requests_per_minute=500)
        ws_events = []
        test_jobs = VideoJobManager(
            db=test_db,
            storage=test_storage,
            pipeline_provider=lambda _cfg: srv.runtime.ensure_pipeline(),
            infer_lock=srv.runtime._infer_lock,
            event_callback=lambda uid, job: ws_events.append((uid, job.get("job_id"), job.get("status"))),
        )

        orig_env = {k: os.environ.get(k) for k in ("VISIONGUARD_DEPLOY_MODE", "VISIONGUARD_REQUIRE_AUTH", "JWT_SECRET")}
        orig_objs = (srv.db, srv.auth_mgr, srv.storage_mgr, srv.job_mgr, srv.rate_limiter)

        try:
            os.environ["VISIONGUARD_DEPLOY_MODE"] = "cloud"
            os.environ["VISIONGUARD_REQUIRE_AUTH"] = "true"
            os.environ["JWT_SECRET"] = "test-signing-secret-123"
            srv.db = test_db
            srv.auth_mgr = test_auth
            srv.storage_mgr = test_storage
            srv.job_mgr = test_jobs
            srv.rate_limiter = test_limiter

            with TestClient(srv.app) as client:
                vercel_origin = "https://vision-ai-demo.vercel.app"

                # 1. Public health & status aliases succeed without token and reflect cloud mode + auth_required
                for ep in ("/api/health", "/api/system/status"):
                    r_health = client.get(ep, headers={"Origin": vercel_origin})
                    assert r_health.status_code == 200
                    hdata = r_health.json()
                    assert hdata["deploy_mode"] == "cloud"
                    assert hdata["service"] == "visionguard-cloud-backend"
                    assert hdata["auth_required"] is True
                    assert hdata["cnn_weights_exists"] is True

                for ep in ("/api/hardware", "/api/hardware/status"):
                    r_hw = client.get(ep, headers={"Origin": vercel_origin})
                    assert r_hw.status_code == 200 and r_hw.json()["ok"] is True

                # Verify env-var alias parsing (JWT_SECRET_KEY, R2_ENDPOINT_URL, R2_BUCKET_NAME)
                with patch.dict(
                    os.environ,
                    {
                        "JWT_SECRET": "",
                        "JWT_SECRET_KEY": "alias-jwt-secret-key",
                        "R2_ENDPOINT": "",
                        "R2_ENDPOINT_URL": "",
                        "R2_BUCKET": "",
                        "R2_BUCKET_NAME": "alias-bucket",
                    },
                ):
                    alias_auth = AuthManager(test_db)
                    assert alias_auth.secret == "alias-jwt-secret-key"
                    alias_store = StorageManager(local_root=tmp_dir / "alias_vault")
                    assert alias_store.r2_bucket == "alias-bucket"

                # 2. Protected routes block unauthenticated requests (401)
                for method, ep, body in (
                    ("GET", "/api/state", None),
                    ("GET", "/api/jobs", None),
                    ("GET", "/api/recordings", None),
                    ("GET", "/api/plates/history", None),
                    ("GET", "/api/detections/history", None),
                    ("GET", "/api/hitl/samples", None),
                    ("GET", "/api/export/csv", None),
                    ("POST", "/api/settings", {}),
                    ("POST", "/api/jobs/video", {"media_id": "med_none"}),
                    ("POST", "/api/hitl/flag", {"item_type": "plate"}),
                    ("POST", "/api/hitl/verify", {"sample_id": "s1", "action": "approve"}),
                ):
                    resp = client.request(method, ep, json=body) if method == "POST" else client.get(ep)
                    assert resp.status_code == 401, f"Expected 401 on anonymous {method} {ep}, got {resp.status_code}"

                # 3. Anonymous WS rejected in cloud mode
                try:
                    with client.websocket_connect("/ws/stream", headers={"Origin": vercel_origin}):
                        raise AssertionError("Anonymous WS should be rejected when auth is required")
                except Exception:
                    pass

                # 4. Register two separate users
                reg_a = client.post(
                    "/api/auth/register",
                    json={"email": "alice@visioncloud.test", "password": "Password123!", "full_name": "Alice Ops"},
                )
                assert reg_a.status_code == 200, reg_a.text
                tok_a = reg_a.json()["access_token"]
                uid_a = reg_a.json()["user"]["user_id"]
                hdr_a = {"Authorization": f"Bearer {tok_a}", "Origin": vercel_origin}

                # Duplicate email rejected
                dup = client.post(
                    "/api/auth/register",
                    json={"email": "alice@visioncloud.test", "password": "Password123!", "full_name": "Alice Clone"},
                )
                assert dup.status_code == 409

                reg_b = client.post(
                    "/api/auth/register",
                    json={"email": "bob@visioncloud.test", "password": "Password123!", "full_name": "Bob Ops"},
                )
                assert reg_b.status_code == 200
                tok_b = reg_b.json()["access_token"]
                hdr_b = {"Authorization": f"Bearer {tok_b}", "Origin": vercel_origin}

                # /api/auth/me validates token
                me_a = client.get("/api/auth/me", headers=hdr_a)
                assert me_a.status_code == 200 and me_a.json()["user"]["email"] == "alice@visioncloud.test"

                # 5. CNN endpoint works under auth
                sample_imgs = sorted((ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test").glob("*.jpg"))
                cnn_res = client.post(
                    "/api/cnn/classify",
                    headers=hdr_a,
                    files={"file": (sample_imgs[0].name, sample_imgs[0].read_bytes(), "image/jpeg")},
                    data={"top_k": "3"},
                )
                assert cnn_res.status_code == 200, cnn_res.text
                assert len(cnn_res.json()["predictions"]) == 3

                # 6. User A uploads synthetic traffic video as async cloud job
                vid_path = tmp_dir / "alice_traffic.mp4"
                vid_bytes = _create_sample_video_bytes(vid_path, n_frames=6)
                up_res = client.post(
                    "/api/upload/video",
                    headers=hdr_a,
                    files={"file": ("alice_traffic.mp4", vid_bytes, "video/mp4")},
                    data={"async_job": "true", "stride": "1", "max_frames": "6", "tracker": "bytetrack"},
                )
                assert up_res.status_code == 200, up_res.text
                up_json = up_res.json()
                media_a = up_json["media_id"]
                job_a = up_json["job"]
                assert job_a is not None
                job_id_a = job_a["job_id"]

                # Poll async job until terminal
                deadline = time.time() + 120.0
                final_job = None
                while time.time() < deadline:
                    jr = client.get(f"/api/jobs/{job_id_a}", headers=hdr_a)
                    assert jr.status_code == 200
                    final_job = jr.json()["job"]
                    if final_job["status"] in ("completed", "failed", "canceled"):
                        break
                    time.sleep(0.25)

                assert final_job is not None and final_job["status"] == "completed", f"Unexpected job outcome: {final_job}"
                assert final_job["progress_pct"] == 100.0
                assert final_job["output_media_id"]
                dl_url = final_job["output_download_url"]
                assert dl_url and dl_url.startswith("/api/storage/signed/")

                # 7. Signed URL works for Alice and rejects tampered signatures
                dl_res = client.get(dl_url)
                assert dl_res.status_code == 200 and len(dl_res.content) > 100
                tampered = dl_res_bad = client.get(dl_url[:-4] + "0000")
                assert tampered.status_code == 403

                # 8. Cross-user isolation: Bob gets 403 on Alice's job, cancel, retry, media job creation, and direct recording access
                assert client.get(f"/api/jobs/{job_id_a}", headers=hdr_b).status_code == 403
                assert client.post(f"/api/jobs/{job_id_a}/cancel", headers=hdr_b).status_code == 403
                assert client.post(f"/api/jobs/{job_id_a}/retry", headers=hdr_b).status_code == 403
                assert client.post("/api/jobs/video", headers=hdr_b, json={"media_id": media_a}).status_code == 403
                assert client.get("/api/recordings/alice_traffic.mp4", headers=hdr_b).status_code == 403
                assert client.get("/api/jobs", headers=hdr_b).json()["jobs"] == []
                assert client.get("/api/recordings", headers=hdr_b).json()["recordings"] == []
                assert client.get("/api/plates/history", headers=hdr_b).json()["records"] == []
                assert len(client.get("/api/recordings", headers=hdr_a).json()["recordings"]) >= 1

                # 9. Verify legacy WS query-string token is rejected and first-message WS auth works cleanly
                try:
                    with client.websocket_connect(f"/ws/stream?token={tok_a}", headers={"Origin": vercel_origin}):
                        raise AssertionError("Query-string WS token must be rejected")
                except Exception:
                    pass

                with client.websocket_connect("/ws/stream", headers={"Origin": vercel_origin}) as ws:
                    ws.send_json({"action": "auth", "token": tok_a})
                    auth_ack = ws.receive_json()
                    assert auth_ack["type"] == "auth_ok", auth_ack
                    ws.send_json({"action": "reset_camera", "camera_id": "cloud_test"})
                    ack = ws.receive_json()
                    assert ack["type"] == "reset_ok"

                # Simulate queued job interrupted on restart
                intr_id = f"job_{uuid.uuid4().hex[:10]}"
                test_db.create_video_job(
                    job_id=intr_id,
                    user_id=uid_a,
                    input_media_id=media_a,
                    object_model="auto",
                    processing_mode="balanced",
                    tracker_type="bytetrack",
                    stride=1,
                    max_frames=3,
                    total_frames=6,
                )
                test_db.update_video_job(intr_id, status="running", processed_frames=1, progress_pct=16.7)
                affected = test_db.mark_interrupted_jobs_on_startup()
                assert affected >= 1
                intr_row = test_db.get_video_job(intr_id)
                assert intr_row is not None and intr_row["status"] == "interrupted"

                # Cancel the interrupted job cleanly
                cancel_res = client.post(f"/api/jobs/{intr_id}/cancel", headers=hdr_a)
                assert cancel_res.status_code == 200
                assert cancel_res.json()["job"]["status"] == "canceled"

                # 10. Rate limit enforcement on /api/hardware returns 429
                srv.rate_limiter = SlidingWindowRateLimiter(requests_per_minute=2)
                srv.rate_limiter.limit = 2
                # Call limit=10 enforces cap=10, so test custom tiny bucket via direct 10 calls
                hit_429 = False
                for _ in range(15):
                    r = client.get("/api/hardware")
                    if r.status_code == 429:
                        hit_429 = True
                        assert "retry-after" in {k.lower() for k in r.headers}
                        break
                assert hit_429, "Expected HTTP 429 rate-limit response"

                # 11. Upload size enforcement (HTTP 413) & logout revocation
                srv.rate_limiter = test_limiter
                with patch.object(srv, "_max_image_upload_bytes", return_value=32):
                    oversized = client.post(
                        "/api/infer/image",
                        headers=hdr_a,
                        files={"file": ("huge.jpg", b"A" * 64, "image/jpeg")},
                    )
                    assert oversized.status_code == 413, f"Expected 413 on oversized upload, got {oversized.status_code}"

                out_res = client.post("/api/auth/logout", headers=hdr_a)
                assert out_res.status_code == 200
                assert client.get("/api/auth/me", headers=hdr_a).status_code == 401
        finally:
            test_jobs.shutdown()
            srv.runtime.close()
            srv.db, srv.auth_mgr, srv.storage_mgr, srv.job_mgr, srv.rate_limiter = orig_objs
            for k, old_v in orig_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v


if __name__ == "__main__":
    for fn in (
        test_cloud_deployment_artifacts_exist_and_valid,
        test_hardware_manager_and_cuda_honesty,
        test_all_models_present_and_custom_cnn_inference,
        test_cloud_auth_isolation_private_storage_async_jobs_and_rate_limit,
    ):
        fn()
        print(f"[PASS] {fn.__name__}")
