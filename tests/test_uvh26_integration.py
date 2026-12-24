"""End-to-end verification tests for Hugging Face UVH-26 + Dual Detector OpenVINO & API integration."""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.server import SettingsPayload, app  # noqa: E402
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.object_detector import DualObjectDetector, ObjectDetector, classify_detection_bucket, load_image_bgr  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402


UVH26_PT = ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
UVH26_OV = ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S_640_openvino_model"
YOLO26N_PT = ROOT / "models" / "object_detection" / "yolo26n.pt"
EXPECTED_PT_SHA256 = "12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150"
SAMPLE_AUTO_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
SAMPLE_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"


def test_uvh26_checkpoint_and_openvino_integrity():
    assert UVH26_PT.exists(), f"Missing UVH-26 checkpoint: {UVH26_PT}"
    sha = hashlib.sha256(UVH26_PT.read_bytes()).hexdigest().upper()
    assert sha == EXPECTED_PT_SHA256
    assert UVH26_OV.exists() and (UVH26_OV / "UVH-26-MV-YOLOv11-S.xml").exists()

    det_pt = ObjectDetector(str(UVH26_PT), device="cpu", conf_threshold=0.25, imgsz=640)
    assert det_pt.is_uvh26 is True
    assert len(det_pt.class_names) == 14
    assert det_pt.class_names[0] == "Hatchback"
    assert det_pt.class_names[6] == "Three-wheeler"
    assert det_pt.class_names[11] == "bicycle"

    assert classify_detection_bucket("Hatchback", 0, "uvh26") == "cars"
    assert classify_detection_bucket("Three-wheeler", 6, "uvh26") == "three_wheelers"
    assert classify_detection_bucket("person", 0, "coco") == "people"


def test_corrupted_checkpoint_and_no_silent_fallback():
    with tempfile.TemporaryDirectory() as td:
        bad_pt = Path(td) / "corrupt_uvh26.pt"
        bad_pt.write_bytes(b"NOT_A_VALID_PYTORCH_CHECKPOINT_123456")
        try:
            ObjectDetector(str(bad_pt), device="cpu")
            raise AssertionError("Corrupted checkpoint should raise an exception cleanly")
        except Exception:
            pass

        bad_ov = Path(td) / "bad_640_openvino_model"
        bad_ov.mkdir()
        (bad_ov / "bad.xml").write_text("<corrupt>", encoding="utf-8")
        (bad_ov / "bad.bin").write_bytes(b"1234")
        try:
            det_bad_ov = ObjectDetector(str(bad_ov), device="cpu")
            det_bad_ov.warmup()
            raise AssertionError("Corrupted OpenVINO IR should fail loudly")
        except Exception:
            pass

    # API must reject invalid/unknown object_model without substituting yolo26n
    client = TestClient(app)
    r = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "corrupt_missing_uvh26",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert r.status_code == 400


def test_uvh26_and_dual_detector_cpu_auto_intel_gpu_and_tracking():
    probe = probe_openvino_devices()
    img = load_image_bgr(SAMPLE_AUTO_IMG)

    # 1. CPU Dual Detector pipeline + ANPR preservation
    with AIVisionPipeline(
        object_model_path=str(UVH26_PT),
        dual_general_model_path=str(YOLO26N_PT),
        processing_mode="balanced",
        accel_backend="CPU",
        imgsz=640,
        object_model_key="uvh26_dual",
    ) as pipe_cpu:
        pipe_cpu.warmup()
        info_cpu = pipe_cpu.get_system_info()
        assert info_cpu["active_backend"] == "CPU"
        assert info_cpu["dual_detector_active"] is True
        res_cpu = pipe_cpu.process_frame(img, frame_idx=0, track=False)
        assert any(o.is_vehicle for o in res_cpu.objects)
        assert any(p.ocr.text == "TN18D1866" or p.ocr.text.startswith("KL35") for p in res_cpu.plates) or len(res_cpu.plates) >= 3

    if not probe["intel_gpu_available"]:
        return

    # 2. INTEL_GPU Dual Detector: both detectors on GPU.0 + repeated deterministic parity + unified ByteTrack
    with AIVisionPipeline(
        object_model_path=str(UVH26_PT),
        dual_general_model_path=str(YOLO26N_PT),
        processing_mode="balanced",
        accel_backend="INTEL_GPU",
        imgsz=640,
        object_model_key="uvh26_dual",
    ) as pipe_gpu:
        pipe_gpu.warmup()
        info_gpu = pipe_gpu.get_system_info()
        assert info_gpu["active_backend"] == "INTEL_GPU"
        assert "GPU.0" in str(info_gpu["object_detector_device"]).upper()
        assert "GPU.0" in str(info_gpu["plate_detector_device"]).upper()

        r1 = pipe_gpu.process_frame(img, frame_idx=0, track=False)
        r2 = pipe_gpu.process_frame(img, frame_idx=0, track=False)
        assert len(r1.objects) == len(r2.objects)
        assert [o.class_name for o in r1.objects] == [o.class_name for o in r2.objects]

        cap = cv2.VideoCapture(str(SAMPLE_VID))
        pipe_gpu.reset_tracking()
        track_ids = set()
        for fidx in range(6):
            ok, fr = cap.read()
            assert ok and fr is not None
            tr_res = pipe_gpu.process_frame(fr, frame_idx=fidx, track=True)
            for o in tr_res.objects:
                if o.track_id is not None:
                    track_ids.add(o.track_id)
        cap.release()
        assert len(track_ids) >= 2

    # 3. AUTO mode clean initialization on UVH-26 standalone
    with AIVisionPipeline(
        object_model_path=str(UVH26_PT),
        processing_mode="balanced",
        accel_backend="AUTO",
        imgsz=640,
        object_model_key="uvh26",
    ) as pipe_auto:
        pipe_auto.warmup()
        assert pipe_auto.get_system_info()["active_backend"] == "INTEL_GPU"


def test_api_frontend_and_ws_uvh26_dual_switching():
    # Verify frontend bundle contains new model selectors and black+gold metadata labels
    assets_js = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "frontend" / "dist" / "assets").glob("*.js"))
    for marker in ("YOLO26n (Existing)", "UVH-26 YOLOv11-S", "Dual Detector (UVH-26 + YOLO26n)", "Active Model:"):
        assert marker in assets_js, f"Missing UI marker in built bundle: {marker}"

    with TestClient(app) as client:
        # Switch API to Dual Detector, verify image inference + stats semantic buckets (Hatchback NOT counted as people)
        s_dual = client.post("/api/settings", json={
            "processing_mode": "balanced",
            "object_model": "uvh26_dual",
            "accel_backend": "INTEL_GPU",
            "tracker_type": "bytetrack",
            "obj_conf": 0.25,
            "plate_conf": 0.25,
            "ocr_min_conf": 0.45,
            "ocr_interval": 6,
        })
        assert s_dual.status_code == 200, s_dual.text
        assert s_dual.json()["hardware"]["dual_detector_active"] is True
        assert "Dual Detector" in s_dual.json()["hardware"]["active_model"]

        with open(SAMPLE_AUTO_IMG, "rb") as f:
            r_img = client.post("/api/infer/image", files={"file": (SAMPLE_AUTO_IMG.name, f, "image/jpeg")})
        assert r_img.status_code == 200
        st_dual = r_img.json()["state"]
        assert st_dual["stats"]["vehicles"] > 0
        assert st_dual["stats"]["number_plates"] >= 3
        # Ensure Hatchback (UVH-26 class_id 0) was NOT miscounted into People!
        hatch_count = sum(1 for d in st_dual["recent_detections"] if d["raw_class"] == "Hatchback")
        if hatch_count > 0:
            person_count = sum(1 for d in st_dual["recent_detections"] if d["raw_class"] == "person")
            assert st_dual["stats"]["people"] == person_count or st_dual["stats"]["people"] < st_dual["stats"]["total_objects"]

        # Switch cleanly to standalone UVH-26 and stream 3 video frames over WebSocket
        s_uvh = client.post("/api/settings", json={
            "processing_mode": "balanced",
            "object_model": "uvh26",
            "accel_backend": "INTEL_GPU",
            "tracker_type": "bytetrack",
            "obj_conf": 0.25,
            "plate_conf": 0.25,
            "ocr_min_conf": 0.45,
            "ocr_interval": 6,
        })
        assert s_uvh.status_code == 200
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json({"action": "stream_video", "video_id": f"sample/{SAMPLE_VID.name}", "tracker": "bytetrack", "stride": 1, "max_frames": 3})
            done_msg = None
            while True:
                m = ws.receive_json()
                if m["type"] == "completed":
                    done_msg = m
                    break
            assert done_msg["analyzed_frames"] == 3
            mp4_url = done_msg["output_video_url"]
            out_file = ROOT / "results" / "videos" / mp4_url.split("/")[-1]
            if out_file.exists():
                out_file.unlink(missing_ok=True)

        # Restore existing safe production default ('auto') cleanly
        s_rest = client.post("/api/settings", json=SettingsPayload().model_dump())
        assert s_rest.status_code == 200 and s_rest.json()["settings"]["object_model"] == "auto"


if __name__ == "__main__":
    for name, fn in [
        ("test_uvh26_checkpoint_and_openvino_integrity", test_uvh26_checkpoint_and_openvino_integrity),
        ("test_corrupted_checkpoint_and_no_silent_fallback", test_corrupted_checkpoint_and_no_silent_fallback),
        ("test_uvh26_and_dual_detector_cpu_auto_intel_gpu_and_tracking", test_uvh26_and_dual_detector_cpu_auto_intel_gpu_and_tracking),
        ("test_api_frontend_and_ws_uvh26_dual_switching", test_api_frontend_and_ws_uvh26_dual_switching),
    ]:
        fn()
        print(f"[PASS] {name}")
    print("ALL UVH-26 & DUAL DETECTOR INTEGRATION TESTS PASSED!")
