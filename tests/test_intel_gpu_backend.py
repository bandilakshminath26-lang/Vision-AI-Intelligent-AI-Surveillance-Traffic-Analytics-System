"""Tests for optional OpenVINO Intel iGPU backend selection, validation, fallback, and E2E API parity."""

from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.server import SettingsPayload, app  # noqa: E402
from src.accel_backend import probe_openvino_devices, resolve_component_accel  # noqa: E402
from src.object_detector import load_image_bgr  # noqa: E402
from src.ocr_engine import levenshtein_distance  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402


SAMPLE_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
SAMPLE_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
DC_OCR_GT = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "ocr_ground_truth.json"


def test_default_cpu_preserved():
    payload = SettingsPayload()
    assert payload.accel_backend == "CPU"
    pipe = AIVisionPipeline(processing_mode="balanced")
    pipe.warmup()
    info = pipe.get_system_info()
    assert info["requested_backend"] == "CPU"
    assert info["active_backend"] == "CPU"
    assert info["fallback_used"] is False
    assert "CPU" in str(info["object_detector_device"])
    assert "CPU" in str(info["plate_detector_device"])


def test_intel_gpu_unavailable_errors_and_auto_fallback():
    no_gpu_probe = {
        "openvino_installed": True,
        "openvino_version": "2026.5.0",
        "available_devices": ["CPU"],
        "intel_gpu_available": False,
        "intel_gpu_name": None,
        "probe_error": None,
    }
    try:
        resolve_component_accel(
            "INTEL_GPU",
            ROOT / "models" / "object_detection" / "yolo26n.pt",
            imgsz=640,
            component_name="object_detector",
            probe_info=no_gpu_probe,
        )
        raise AssertionError("Expected RuntimeError when INTEL_GPU requested without GPU")
    except RuntimeError as exc:
        assert "unavailable" in str(exc).lower()

    auto_sel = resolve_component_accel(
        "AUTO",
        ROOT / "models" / "object_detection" / "yolo26n.pt",
        imgsz=640,
        component_name="object_detector",
        probe_info=no_gpu_probe,
    )
    assert auto_sel["active_backend"] == "CPU"
    assert auto_sel["target_device"] == "cpu"
    assert auto_sel["fallback_used"] is True
    assert "unavailable" in str(auto_sel["fallback_reason"]).lower()

    # Pipeline AUTO initialization under mocked no-GPU probe must cleanly fall back to CPU
    with patch("src.pipeline.probe_openvino_devices", return_value=no_gpu_probe):
        pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="AUTO")
        pipe.warmup()
        info = pipe.get_system_info()
        assert info["active_backend"] == "CPU"
        assert info["fallback_used"] is True
        assert "CPU" in str(info["object_detector_device"])


def test_runtime_gpu_error_and_misreport_protection():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        print("[SKIP] Intel GPU not detected on host; skipping live GPU runtime tests")
        return

    # 1. Verify INTEL_GPU in balanced accelerates object detector cleanly on GPU.0 while plate stays CPU honestly
    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe.warmup()
    info = pipe.get_system_info()
    assert info["active_backend"] == "INTEL_GPU"
    assert "GPU" in str(info["object_detector_device"]).upper()
    assert "CPU" in str(info["plate_detector_device"]).upper()

    # 2. Verify runtime fallback when AUTO sees GPU inference failure on a frame
    pipe_auto = AIVisionPipeline(processing_mode="balanced", accel_backend="AUTO")
    pipe_auto.warmup()
    assert pipe_auto.get_system_info()["active_backend"] == "INTEL_GPU"
    bgr = load_image_bgr(SAMPLE_IMG)
    with patch.object(pipe_auto.object_detector, "detect", side_effect=RuntimeError("Simulated GPU driver reset")):
        res = pipe_auto.process_frame(bgr, frame_idx=0, track=False)
    assert len(res.objects) >= 1
    info_after = pipe_auto.get_system_info()
    assert info_after["active_backend"] == "CPU"
    assert info_after["fallback_used"] is True
    assert "runtime fallback" in str(info_after["fallback_reason"]).lower()

    # 3. Verify strict INTEL_GPU refuses to misreport GPU if OpenVINO EXECUTION_DEVICES returned CPU
    pipe_bad = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    with patch("src.pipeline.inspect_detector_execution_device", side_effect=[("OpenVINO CPU", ["CPU"], False), ("PyTorch CPU", ["CPU"], False)]):
        try:
            pipe_bad.warmup()
            raise AssertionError("Expected RuntimeError when OpenVINO fell back to CPU under INTEL_GPU mode")
        except RuntimeError as exc:
            assert "OpenVINO CPU" in str(exc)


def test_api_intel_gpu_settings_e2e_and_ocr_parity():
    probe = probe_openvino_devices()
    client = TestClient(app)

    # Default state must stay CPU
    h0 = client.get("/api/health").json()
    assert h0["settings"]["accel_backend"] == "CPU"
    assert h0["hardware"]["active_backend"] == "CPU"

    # Requesting INTEL_GPU on accuracy preset (yolo26s lacks IR) must return HTTP 400 and keep CPU running
    bad = client.post("/api/settings", json={
        "processing_mode": "accuracy",
        "object_model": "auto",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert bad.status_code == 400
    assert client.get("/api/state").json()["hardware"]["active_backend"] == "CPU"

    if probe["intel_gpu_available"]:
        # Enable optional experimental INTEL_GPU on balanced preset and run Image + Video + Camera + CSV
        ok_gpu = client.post("/api/settings", json={
            "processing_mode": "balanced",
            "object_model": "auto",
            "accel_backend": "INTEL_GPU",
            "tracker_type": "bytetrack",
            "obj_conf": 0.25,
            "plate_conf": 0.25,
            "ocr_min_conf": 0.45,
            "ocr_interval": 6,
        })
        assert ok_gpu.status_code == 200, ok_gpu.text
        hw = ok_gpu.json()["hardware"]
        assert hw["active_backend"] == "INTEL_GPU"
        assert "GPU" in hw["object_detector_device"].upper()

        with open(SAMPLE_IMG, "rb") as f:
            r_im = client.post("/api/infer/image", files={"file": (SAMPLE_IMG.name, f, "image/jpeg")})
        assert r_im.status_code == 200
        st_im = r_im.json()["state"]
        assert st_im["hardware"]["active_backend"] == "INTEL_GPU"
        assert st_im["stats"]["number_plates"] >= 3

        # Video WebSocket (3 frames) + Camera WebSocket (2 frames)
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
            dl = client.get(mp4_url)
            assert dl.status_code == 200 and len(dl.content) > 4000
            out_file = ROOT / "results" / "videos" / mp4_url.split("/")[-1]
            if out_file.exists():
                out_file.unlink(missing_ok=True)

            ws.send_json({"action": "reset_camera"})
            assert ws.receive_json()["type"] == "reset_ok"
            img_b64 = base64.b64encode(SAMPLE_IMG.read_bytes()).decode("ascii")
            for idx in range(2):
                ws.send_json({"action": "camera_frame", "image_b64": f"data:image/jpeg;base64,{img_b64}", "frame_idx": idx, "track": True})
                cm = ws.receive_json()
                assert cm["type"] == "frame"
                assert cm["state"]["analyzed_frames"] == idx + 1
                assert cm["state"]["dropped_frames"] == 0

        assert client.get("/api/export/csv").status_code == 200

        # Verify OCR exact-match & corpus CER parity cleanly preserved (21/25 = 84%, CER = 4.76%)
        pipe_ocr = AIVisionPipeline(processing_mode="balanced", accel_backend="CPU")
        gt_rows = json.loads(DC_OCR_GT.read_text(encoding="utf-8"))
        exact = 0
        total_edits = 0
        total_chars = 0
        for row in gt_rows:
            crop = cv2.imread(str(ROOT / row["padded_crop_file"]))
            gt_txt = row["ground_truth_text"].strip().upper()
            pred_txt = pipe_ocr.ocr_engine.recognize(crop).text or ""
            if pred_txt == gt_txt:
                exact += 1
            total_edits += levenshtein_distance(gt_txt, pred_txt)
            total_chars += len(gt_txt)
        assert exact == 21 and round(total_edits / max(1, total_chars), 4) == 0.0476

        # Restore default CPU settings cleanly
        rst = client.post("/api/settings", json={
            "processing_mode": "balanced",
            "object_model": "auto",
            "accel_backend": "CPU",
            "tracker_type": "bytetrack",
            "obj_conf": 0.25,
            "plate_conf": 0.25,
            "ocr_min_conf": 0.45,
            "ocr_interval": 6,
        })
        assert rst.status_code == 200 and rst.json()["hardware"]["active_backend"] == "CPU"


if __name__ == "__main__":
    for name, fn in [
        ("test_default_cpu_preserved", test_default_cpu_preserved),
        ("test_intel_gpu_unavailable_errors_and_auto_fallback", test_intel_gpu_unavailable_errors_and_auto_fallback),
        ("test_runtime_gpu_error_and_misreport_protection", test_runtime_gpu_error_and_misreport_protection),
        ("test_api_intel_gpu_settings_e2e_and_ocr_parity", test_api_intel_gpu_settings_e2e_and_ocr_parity),
    ]:
        fn()
        print(f"[PASS] {name}")
    print("ALL INTEL GPU BACKEND & REGRESSION TESTS PASSED!")
