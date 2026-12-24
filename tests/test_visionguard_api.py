"""End-to-end verification tests for the VisionGuard FastAPI + WebSocket backend."""

from __future__ import annotations

import base64
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.server import app  # noqa: E402


def run_visionguard_api_tests():
    client = TestClient(app)

    # 1. Verify SPA root & initial real state
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "Vision — Intelligent AI Surveillance System" in root_res.text
    print("[PASS] GET / serves compiled VisionGuard React SPA")

    state_res = client.get("/api/state")
    assert state_res.status_code == 200
    st = state_res.json()
    assert st["annotated_frame_b64"].startswith("data:image/jpeg;base64,")
    assert st["stats"]["total_objects"] > 0
    assert len(st["recent_detections"]) > 0
    assert st["recent_detections"][0]["thumbnail_b64"].startswith("data:image/jpeg;base64,")
    print(f"[PASS] GET /api/state real bootstrap: objs={st['stats']['total_objects']}, plates={st['stats']['number_plates']}")

    # 2. Verify Image Input (.jpg, .png, .webp + reject invalid extension)
    src_img = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "Datacluster_number_plates (22).jpg"
    with tempfile.TemporaryDirectory() as td:
        pil_im = Image.open(src_img)
        for ext, mime in [(".jpg", "image/jpeg"), (".png", "image/png"), (".webp", "image/webp")]:
            tp = Path(td) / f"sample{ext}"
            pil_im.save(tp)
            with open(tp, "rb") as f:
                r = client.post("/api/infer/image", files={"file": (tp.name, f, mime)})
            assert r.status_code == 200, r.text
            payload = r.json()["state"]
            assert payload["source_mode"] == "image"
            assert payload["stats"]["number_plates"] >= 1
            assert any(p["plate_text"] == "TN18D1866" for p in payload["plate_records"])
            assert payload["plate_records"][0]["thumbnail_b64"].startswith("data:image/jpeg;base64,")
        bad = Path(td) / "bad.txt"
        bad.write_text("not an image")
        with open(bad, "rb") as f:
            r_bad = client.post("/api/infer/image", files={"file": ("bad.txt", f, "text/plain")})
        assert r_bad.status_code == 400
    print("[PASS] POST /api/infer/image verified (.jpg, .png, .webp -> TN18D1866 + thumbnails; rejected .txt)")

    # 3. Verify Video Upload & WebSocket ByteTrack Streaming
    vid_file = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
    with open(vid_file, "rb") as f:
        up = client.post("/api/upload/video", files={"file": ("street_test.mp4", f, "video/mp4")})
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["total_frames"] == 75
    # Cleanup uploaded copy right after streaming or stream directly via sample video
    uploaded_path = ROOT / "datasets" / "uploaded_media" / "videos" / up_data["filename"]

    created_mp4 = None
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({
            "action": "stream_video",
            "video_id": up_data["video_id"],
            "tracker": "bytetrack",
            "stride": 1,
            "max_frames": 4,
        })
        frames_seen = 0
        completed_msg = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "frame":
                frames_seen += 1
                assert msg["state"]["source_mode"] == "video"
                assert msg["state"]["stats"]["unique_tracks"] >= 1
            elif msg["type"] == "completed":
                completed_msg = msg
                break
            elif msg["type"] == "error":
                raise AssertionError(msg)
        assert frames_seen == 4
        assert completed_msg.get("analyzed_frames") == 4
        assert completed_msg.get("skipped_frames") == 0
        assert completed_msg["output_video_url"].startswith("/api/recordings/")
        created_mp4 = completed_msg["output_video_url"].split("/")[-1]
        dl = client.get(completed_msg["output_video_url"])
        assert dl.status_code == 200 and len(dl.content) > 5000
        # Verify exported video is genuinely readable via OpenCV
        import cv2
        with tempfile.TemporaryDirectory() as vtd:
            vp = Path(vtd) / "dl_check.mp4"
            vp.write_bytes(dl.content)
            vcap = cv2.VideoCapture(str(vp))
            rok, _ = vcap.read()
            vcnt = int(vcap.get(cv2.CAP_PROP_FRAME_COUNT))
            vcap.release()
            assert rok and vcnt == 4
    print(f"[PASS] WS /ws/stream video ByteTrack streamed {frames_seen} frames & wrote readable MP4")

    # 4. Verify Live Camera Frame WebSocket Flow & Accounting
    img_b64 = base64.b64encode(src_img.read_bytes()).decode("ascii")
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"action": "camera_frame", "image_b64": f"data:image/jpeg;base64,{img_b64}", "frame_idx": 0, "track": True})
        cam_msg = ws.receive_json()
        assert cam_msg["type"] == "frame"
        assert cam_msg["state"]["source_mode"] == "camera"
        assert cam_msg["state"]["analyzed_frames"] == 1
        assert cam_msg["state"]["dropped_frames"] == 0
        assert cam_msg["state"]["stats"]["number_plates"] >= 1
        ws.send_json({"action": "reset_camera"})
        rst = ws.receive_json()
        assert rst["type"] == "reset_ok"
    print("[PASS] WS /ws/stream live camera frame processed & reset cleanly")

    # 5. Verify Auxiliary Endpoints (benchmarks, recordings, reports, CSV export, settings & HITL)
    assert client.get("/api/benchmarks").status_code == 200
    assert len(client.get("/api/reports").json()["reports"]) >= 5
    assert len(client.get("/api/recordings").json()["recordings"]) >= 3
    csv_res = client.get("/api/export/csv")
    assert csv_res.status_code == 200 and "record_type,id,class_or_plate" in csv_res.text

    flag_res = client.post("/api/hitl/flag", json={
        "item_type": "plate",
        "item_id": "test-plate-1",
        "suggested_label": "number_plate",
        "ocr_text": "TN18D1866",
        "bbox_xyxy": [100.0, 200.0, 300.0, 260.0],
        "notes": "API automated verification sample",
    })
    assert flag_res.status_code == 200 and flag_res.json()["ok"]
    sid = flag_res.json()["sample"]["sample_id"]
    list_res = client.get("/api/hitl/samples")
    assert list_res.status_code == 200 and any(x["sample_id"] == sid for x in list_res.json()["pending"])
    ver_res = client.post("/api/hitl/verify", json={"sample_id": sid, "action": "reject"})
    assert ver_res.status_code == 200 and ver_res.json()["action"] == "rejected"

    s_upd = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert s_upd.status_code == 200
    st_final = client.get("/api/state").json()
    for scope in ("current_frame", "active_tracked", "cumulative_unique"):
        assert scope in st_final["stats_breakdown"]
    assert "dropped_frames" in st_final and "analyzed_frames" in st_final and "skipped_frames" in st_final
    print("[PASS] GET /api/{benchmarks,reports,recordings,export/csv}, HITL API & POST /api/settings verified")

    # Clean temporary uploaded test video, HITL test images & test output recording so repo stays clean
    hitl_img_tmp = ROOT / "datasets" / "hitl_curated" / "pending_images" / f"{sid}.jpg"
    if hitl_img_tmp.exists():
        hitl_img_tmp.unlink(missing_ok=True)
    if uploaded_path.exists():
        uploaded_path.unlink(missing_ok=True)
    if created_mp4:
        out_p = ROOT / "results" / "videos" / created_mp4
        if out_p.exists():
            out_p.unlink(missing_ok=True)

    print("ALL VISIONGUARD FASTAPI + WEBSOCKET END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    run_visionguard_api_tests()
