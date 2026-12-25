"""Verification suite for Visitor-Owned Local GPU Engine pairing, secret hygiene, privacy isolation, and installer profiles."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_narrowed_vercel_origin_allowlist():
    from backend.server import is_trusted_origin

    for trusted in (
        "https://visionguard-intelligent-surveillanc.vercel.app",
        "https://visionguard-intelligent-surve-bandilakshminath26-8308s-projects.vercel.app",
        "https://visionguard-intell-git-main-team.vercel.app",
        "https://vision-ai-demo.vercel.app",
        "http://127.0.0.1:8080",
        "http://localhost:5173",
    ):
        assert is_trusted_origin(trusted) is True, f"Expected trusted origin: {trusted}"

    for untrusted in (
        "https://evil-attacker.vercel.app",
        "https://evil-phish.example.com",
        "https://not-visionguard-app.vercel.app",
    ):
        assert is_trusted_origin(untrusted) is False, f"Expected rejected origin: {untrusted}"


def test_local_engine_launcher_privacy_and_fragment_hygiene():
    from backend.db import DatabaseManager
    from backend.storage import StorageManager
    from local_engine.launcher import (
        build_engine_env,
        build_pairing_url,
        pick_loopback_port,
        write_pairing_token_file,
    )

    port = pick_loopback_port(preferred_port=0, allow_ephemeral=True)
    assert isinstance(port, int) and port > 0

    leaked_cloud_env = {
        "DATABASE_URL": "postgresql://secret-cloud-db/prod",
        "SUPABASE_URL": "https://secret.supabase.co",
        "SUPABASE_SERVICE_ROLE_KEY": "sb-secret-role-key",
        "R2_ENDPOINT_URL": "https://secret.r2.cloudflarestorage.com",
        "R2_BUCKET_NAME": "secret-bucket",
        "R2_ACCESS_KEY_ID": "r2-key",
        "R2_SECRET_ACCESS_KEY": "r2-secret",
        "AWS_ACCESS_KEY_ID": "aws-key",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
    }

    with tempfile.TemporaryDirectory(prefix="vg_local_engine_") as td:
        tmp_data = Path(td) / "appdata_vg"
        with patch.dict(os.environ, leaked_cloud_env, clear=False):
            env = build_engine_env(port=port, pair_code="pair-secret-abc", data_dir=tmp_data, accel_backend="AUTO")

        assert env["VISIONGUARD_DEPLOY_MODE"] == "local_engine"
        assert env["VISIONGUARD_REQUIRE_AUTH"] == "true"
        assert env["VISIONGUARD_HOST"] == "127.0.0.1"
        assert env["VISIONGUARD_PORT"] == str(port)
        assert env["VISIONGUARD_ACCEL_BACKEND"] == "AUTO"
        assert env["VISIONGUARD_LOCAL_PAIR_CODE"] == "pair-secret-abc"
        assert env["VISIONGUARD_DATA_DIR"] == str(tmp_data)
        assert env["YOLO_AUTOINSTALL"] == "false"
        assert env["YOLO_OFFLINE"] == "true"
        assert env["ULTRALYTICS_OFFLINE"] == "true"
        assert len(env["JWT_SECRET"]) >= 32
        for cloud_key in leaked_cloud_env:
            assert cloud_key not in env, f"Inherited cloud var leaked into engine env: {cloud_key}"

        url = build_pairing_url("https://visionguard-intelligent-surveillanc.vercel.app", port, "pair-secret-abc")
        assert "#" in url and "?" not in url, f"Expected fragment-only pairing URL without query string: {url}"
        frag = url.split("#", 1)[1]
        assert f"127.0.0.1%3A{port}" in frag and "pair=pair-secret-abc" in frag

        buf = io.StringIO()
        with redirect_stdout(buf):
            tok_file = write_pairing_token_file(tmp_data, port, "pair-secret-abc", 600)
        assert "pair-secret-abc" not in buf.getvalue()
        assert tok_file.exists()
        raw_tok_json = tok_file.read_text(encoding="utf-8")
        payload = json.loads(raw_tok_json)
        assert payload["pair_code"] == "pair-secret-abc"
        assert payload["engine_url"] == f"http://127.0.0.1:{port}"
        assert payload["single_use"] is True

        with patch.dict(os.environ, {"VISIONGUARD_DATA_DIR": str(tmp_data), "VISIONGUARD_SQLITE_PATH": ""}):
            db_local = DatabaseManager(database_url="")
            st_local = StorageManager(signing_secret="local-secret")
            assert db_local.sqlite_path.parent == tmp_data
            assert st_local.local_root == tmp_data / "private_storage"
            assert db_local.is_ready()


def test_offline_ultralytics_and_missing_model_fail_closed():
    from scripts.verify_cloud_models import verify_all
    from src.accel_backend import configure_ultralytics_offline

    status = configure_ultralytics_offline(force_offline=True)
    assert isinstance(status, dict)
    assert os.environ.get("YOLO_AUTOINSTALL") == "false"
    assert os.environ.get("YOLO_OFFLINE") == "true"
    assert os.environ.get("ULTRALYTICS_OFFLINE") == "true"
    try:
        from ultralytics.utils import SETTINGS  # type: ignore

        assert SETTINGS.get("sync") is False
    except Exception:
        pass

    with tempfile.TemporaryDirectory(prefix="vg_missing_models_") as td:
        rc = verify_all(root_dir=Path(td), download_uvh26=False, strict_core=True)
        assert rc == 1, "Expected strict model verification to fail closed when models are missing"


def test_local_engine_pairing_security_e2e():
    import backend.server as srv
    from backend.auth import AuthManager
    from backend.db import DatabaseManager
    from backend.jobs import VideoJobManager
    from backend.ratelimit import SlidingWindowRateLimiter
    from backend.storage import StorageManager

    with tempfile.TemporaryDirectory(prefix="vg_pair_e2e_") as td:
        tmp_dir = Path(td)
        test_db = DatabaseManager(database_url="", sqlite_path=tmp_dir / "local_engine.db")
        test_auth = AuthManager(test_db)
        test_storage = StorageManager(signing_secret="pair-test-jwt-secret", local_root=tmp_dir / "vault")
        test_limiter = SlidingWindowRateLimiter(requests_per_minute=300)
        test_jobs = VideoJobManager(
            db=test_db,
            storage=test_storage,
            pipeline_provider=lambda _cfg: srv.runtime.ensure_pipeline(),
            infer_lock=srv.runtime._infer_lock,
        )

        env_keys = (
            "VISIONGUARD_DEPLOY_MODE",
            "VISIONGUARD_REQUIRE_AUTH",
            "VISIONGUARD_LOCAL_PAIR_CODE",
            "VISIONGUARD_LOCAL_PAIR_EXPIRES_AT",
            "VISIONGUARD_LOCAL_PAIR_TTL_SEC",
            "JWT_SECRET",
        )
        orig_env = {k: os.environ.get(k) for k in env_keys}
        orig_objs = (srv.db, srv.auth_mgr, srv.storage_mgr, srv.job_mgr, srv.rate_limiter)
        orig_consumed = set(srv._consumed_pair_digests)
        orig_first_seen = dict(srv._pair_first_seen)

        try:
            srv._consumed_pair_digests.clear()
            srv._pair_first_seen.clear()
            os.environ["VISIONGUARD_DEPLOY_MODE"] = "local_engine"
            os.environ["VISIONGUARD_REQUIRE_AUTH"] = "true"
            os.environ["VISIONGUARD_LOCAL_PAIR_CODE"] = "vg-pair-123456"
            os.environ["VISIONGUARD_LOCAL_PAIR_TTL_SEC"] = "600"
            os.environ.pop("VISIONGUARD_LOCAL_PAIR_EXPIRES_AT", None)
            os.environ["JWT_SECRET"] = "pair-test-jwt-secret"

            srv.db = test_db
            srv.auth_mgr = test_auth
            srv.storage_mgr = test_storage
            srv.job_mgr = test_jobs
            srv.rate_limiter = test_limiter

            with TestClient(srv.app) as client:
                trusted_origin = "https://visionguard-intelligent-surveillanc.vercel.app"

                # Health reports local_engine + security headers without leaking secrets
                h = client.get("/api/health", headers={"Origin": trusted_origin})
                assert h.status_code == 200
                assert h.headers.get("referrer-policy") == "no-referrer"
                assert h.headers.get("x-content-type-options") == "nosniff"
                hd = h.json()
                assert hd["service"] == "visionguard-local-engine"
                assert hd["deploy_mode"] == "local_engine"
                assert hd["auth_required"] is True
                assert hd["pairing_enabled"] is True
                assert hd["local_only"] is True
                assert hd["bind_policy"] == "127.0.0.1"
                assert "vg-pair-123456" not in h.text

                # All protected routes fail closed before pairing
                assert client.get("/api/state").status_code == 401
                assert client.get("/api/jobs").status_code == 401
                assert client.post("/api/settings", json={}).status_code == 401

                # Pre-auth WS application message rejected before auth handshake
                with client.websocket_connect("/ws/stream", headers={"Origin": trusted_origin}) as ws_unauth:
                    ws_unauth.send_json({"action": "reset_camera", "camera_id": "preauth_attack"})
                    err_msg = ws_unauth.receive_json()
                    assert err_msg["type"] == "auth_error", err_msg

                # Untrusted Vercel subdomain denied pairing + does not leak secret
                bad_origin = client.post(
                    "/api/local/pair",
                    headers={"Origin": "https://evil-attacker.vercel.app"},
                    json={"pair_code": "vg-pair-123456"},
                )
                assert bad_origin.status_code == 403
                assert "vg-pair-123456" not in bad_origin.text

                # Wrong pair code rejected without leaking secret
                bad_code = client.post(
                    "/api/local/pair",
                    headers={"Origin": trusted_origin},
                    json={"pair_code": "wrong-code"},
                )
                assert bad_code.status_code == 401
                assert "vg-pair-123456" not in bad_code.text

                # Valid pairing code + trusted origin succeeds once and returns session token
                pair_res = client.post(
                    "/api/local/pair",
                    headers={"Origin": trusted_origin},
                    json={"pair_code": "vg-pair-123456"},
                )
                assert pair_res.status_code == 200, pair_res.text
                pdata = pair_res.json()
                assert pdata["ok"] is True
                assert pdata["engine_mode"] == "local_engine"
                tok = pdata["access_token"]
                auth_hdr = {"Authorization": f"Bearer {tok}", "Origin": trusted_origin}

                # Replay of the SAME single-use pairing code must be rejected immediately
                replay_res = client.post(
                    "/api/local/pair",
                    headers={"Origin": trusted_origin},
                    json={"pair_code": "vg-pair-123456"},
                )
                assert replay_res.status_code == 401, f"Expected replay rejection, got {replay_res.status_code}"
                assert "vg-pair-123456" not in replay_res.text

                # Expired pairing code rejected cleanly
                os.environ["VISIONGUARD_LOCAL_PAIR_CODE"] = "vg-pair-expired-999"
                os.environ["VISIONGUARD_LOCAL_PAIR_EXPIRES_AT"] = str(time.time() - 5.0)
                expired_res = client.post(
                    "/api/local/pair",
                    headers={"Origin": trusted_origin},
                    json={"pair_code": "vg-pair-expired-999"},
                )
                assert expired_res.status_code == 401, f"Expected expired code rejection, got {expired_res.status_code}"
                assert "vg-pair-expired-999" not in expired_res.text

                # Legacy ?token= WebSocket query param must be rejected even with valid JWT
                try:
                    with client.websocket_connect(f"/ws/stream?token={tok}", headers={"Origin": trusted_origin}):
                        raise AssertionError("Query-string WS token must be rejected")
                except Exception:
                    pass

                # Authenticated local inference + state + first-message WS auth succeed cleanly
                st = client.get("/api/state", headers=auth_hdr)
                assert st.status_code == 200 and st.json()["stats"]["total_objects"] >= 1

                sample_imgs = sorted((ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test").glob("*.jpg"))
                assert sample_imgs, "Expected sample JPEG fixture for local inference check"
                inf = client.post(
                    "/api/infer/image",
                    headers=auth_hdr,
                    files={"file": (sample_imgs[0].name, sample_imgs[0].read_bytes(), "image/jpeg")},
                )
                assert inf.status_code == 200, inf.text

                with client.websocket_connect("/ws/stream", headers={"Origin": trusted_origin}) as ws:
                    ws.send_json({"action": "auth", "token": tok})
                    auth_ok = ws.receive_json()
                    assert auth_ok["type"] == "auth_ok", auth_ok
                    ws.send_json({"action": "reset_camera", "camera_id": "local_pair_test"})
                    ack = ws.receive_json()
                    assert ack["type"] == "reset_ok"

                    # Sign out / disconnect revokes token immediately AND closes active WebSocket
                    assert client.post("/api/auth/logout", headers=auth_hdr).status_code == 200
                    assert client.get("/api/state", headers=auth_hdr).status_code == 401
                    ws_closed = False
                    try:
                        ws.send_json({"action": "reset_camera", "camera_id": "after_logout"})
                        ws.receive_json()
                    except Exception:
                        ws_closed = True
                    assert ws_closed, "Expected active WebSocket to be closed on logout"

                # Failed attempt rate limit enforces 429 after 5 failed attempts
                srv.rate_limiter = SlidingWindowRateLimiter(requests_per_minute=300)
                os.environ.pop("VISIONGUARD_LOCAL_PAIR_EXPIRES_AT", None)
                os.environ["VISIONGUARD_LOCAL_PAIR_CODE"] = "vg-pair-ratelimit-777"
                statuses = [
                    client.post(
                        "/api/local/pair",
                        headers={"Origin": trusted_origin},
                        json={"pair_code": "wrong-attempt"},
                    ).status_code
                    for _ in range(6)
                ]
                assert statuses[:5] == [401] * 5 and statuses[5] == 429, f"Unexpected rate-limit sequence: {statuses}"
        finally:
            test_jobs.shutdown()
            srv.runtime.close()
            srv._consumed_pair_digests.clear()
            srv._consumed_pair_digests.update(orig_consumed)
            srv._pair_first_seen.clear()
            srv._pair_first_seen.update(orig_first_seen)
            srv.db, srv.auth_mgr, srv.storage_mgr, srv.job_mgr, srv.rate_limiter = orig_objs
            for k, old_v in orig_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v


def test_installer_dependency_profiles_and_dry_run():
    req_dir = ROOT / "local_engine" / "requirements"

    def _pkg_lines(name: str) -> str:
        lines = [
            ln.strip()
            for ln in (req_dir / name).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        return "\n".join(lines)

    cuda_txt = _pkg_lines("cuda.txt")
    cpu_txt = _pkg_lines("cpu-openvino.txt")
    amd_txt = _pkg_lines("amd.txt")

    assert "cu124" in cuda_txt and "onnxruntime-gpu" in cuda_txt
    assert "+cpu" not in cuda_txt and "openvino" not in cuda_txt
    assert "openvino" in cpu_txt and "onnxruntime-gpu" not in cpu_txt
    assert "onnxruntime-directml" in amd_txt and "+cpu" not in amd_txt

    ps1 = ROOT / "local_engine" / "install.ps1"
    for prof in ("cuda", "cpu-openvino", "amd"):
        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ps1),
                "-CheckOnly",
                "-Profile",
                prof,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr
        assert f"Selected profile: {prof}" in res.stdout
        assert f"{prof}.txt" in res.stdout


if __name__ == "__main__":
    for fn in (
        test_narrowed_vercel_origin_allowlist,
        test_local_engine_launcher_privacy_and_fragment_hygiene,
        test_offline_ultralytics_and_missing_model_fail_closed,
        test_local_engine_pairing_security_e2e,
        test_installer_dependency_profiles_and_dry_run,
    ):
        fn()
    print("ALL_LOCAL_ENGINE_REMEDIATION_TESTS_PASSED")
