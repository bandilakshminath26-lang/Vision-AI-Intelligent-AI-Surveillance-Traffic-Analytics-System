"""Tests for OpenVINO Intel iGPU default backend, explicit CPU/AUTO modes, fallback, UI build, and E2E API parity."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.server import SettingsPayload, app  # noqa: E402
from src.accel_backend import normalize_accel_backend, probe_openvino_devices, resolve_component_accel  # noqa: E402
from src.object_detector import load_image_bgr  # noqa: E402
from src.ocr_engine import levenshtein_distance  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402


SAMPLE_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
SAMPLE_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
DC_OCR_GT = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "ocr_ground_truth.json"


def test_default_intel_gpu_and_explicit_cpu_preserved():
    assert normalize_accel_backend(None) == "INTEL_GPU"
    assert normalize_accel_backend("auto") == "AUTO"
    try:
        normalize_accel_backend("INVALID_BACKEND")
        raise AssertionError("Expected ValueError for unsupported accel_backend")
    except ValueError:
        pass

    payload = SettingsPayload()
    assert payload.accel_backend == "INTEL_GPU"

    probe = probe_openvino_devices()
    if probe["intel_gpu_available"]:
        pipe = AIVisionPipeline(processing_mode="balanced")
        pipe.warmup()
        info = pipe.get_system_info()
        assert info["requested_backend"] == "INTEL_GPU"
        assert info["active_backend"] == "INTEL_GPU"
        assert info["fallback_used"] is False
        assert "GPU.0" in str(info["object_detector_device"]).upper()
        assert "GPU.0" in str(info["plate_detector_device"]).upper()

    # Explicit CPU selection must still work deterministically on CPU
    pipe_cpu = AIVisionPipeline(processing_mode="balanced", accel_backend="CPU")
    pipe_cpu.warmup()
    info_cpu = pipe_cpu.get_system_info()
    assert info_cpu["requested_backend"] == "CPU"
    assert info_cpu["active_backend"] == "CPU"
    assert info_cpu["fallback_used"] is False
    assert "CPU" in str(info_cpu["object_detector_device"])
    assert "CPU" in str(info_cpu["plate_detector_device"])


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

    # 1. Verify INTEL_GPU in balanced accelerates BOTH production detectors cleanly on GPU.0
    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe.warmup()
    info = pipe.get_system_info()
    assert info["active_backend"] == "INTEL_GPU"
    assert "GPU.0" in str(info["object_detector_device"]).upper()
    assert "GPU.0" in str(info["plate_detector_device"]).upper()

    # 2a. Verify runtime fallback when AUTO sees GPU object-detector failure on a frame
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

    # 2b. Verify runtime fallback when AUTO sees GPU plate-detector failure (ROI & full-frame)
    pipe_auto_pl = AIVisionPipeline(processing_mode="balanced", accel_backend="AUTO")
    pipe_auto_pl.warmup()
    with patch.object(pipe_auto_pl.plate_detector, "detect_in_vehicle_rois_batched", side_effect=RuntimeError("Simulated iGPU plate ROI failure")):
        _ = pipe_auto_pl.process_frame(bgr, frame_idx=0, track=False)
    info_pl = pipe_auto_pl.get_system_info()
    assert "CPU" in str(info_pl["plate_detector_device"]).upper()
    assert info_pl["fallback_used"] is True
    assert "plate_detector runtime fallback" in str(info_pl["fallback_reason"]).lower()

    pipe_auto_ff = AIVisionPipeline(processing_mode="balanced", accel_backend="AUTO")
    pipe_auto_ff.warmup()
    with patch.object(pipe_auto_ff.plate_detector, "detect", side_effect=RuntimeError("Simulated iGPU full-frame failure")):
        _ = pipe_auto_ff.process_frame(bgr, frame_idx=0, track=False, run_full_frame_plate_fallback=True)
    info_ff = pipe_auto_ff.get_system_info()
    assert "CPU" in str(info_ff["plate_detector_device"]).upper()
    assert info_ff["fallback_used"] is True
    assert "plate_detector runtime fallback" in str(info_ff["fallback_reason"]).lower()

    # 3. Verify strict INTEL_GPU refuses to misreport GPU if OpenVINO EXECUTION_DEVICES returned CPU
    pipe_bad = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    with patch("src.pipeline.inspect_detector_execution_device", side_effect=[("OpenVINO CPU", ["CPU"], False), ("PyTorch CPU", ["CPU"], False)]):
        try:
            pipe_bad.warmup()
            raise AssertionError("Expected RuntimeError when OpenVINO fell back to CPU under INTEL_GPU mode")
        except RuntimeError as exc:
            assert "OpenVINO CPU" in str(exc)

    # 4. Verify strict INTEL_GPU surfaces GPU compile/warmup exceptions instead of masking them
    pipe_err = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    with patch.object(pipe_err.object_detector, "warmup", side_effect=RuntimeError("Simulated OpenVINO GPU compile error")):
        try:
            pipe_err.warmup()
            raise AssertionError("Expected RuntimeError on GPU warmup failure under INTEL_GPU")
        except RuntimeError as exc:
            assert "compile error" in str(exc).lower()


def test_frontend_dist_and_api_intel_gpu_default_e2e():
    dist_dir = ROOT / "frontend" / "dist"
    index_html = dist_dir / "index.html"
    assert index_html.exists(), "frontend/dist/index.html missing"
    bundle_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (dist_dir / "assets").glob("*.js"))
    assert "INTEL_GPU (Default" in bundle_text
    assert "Actual Active Hardware Status" in bundle_text

    probe = probe_openvino_devices()
    client = TestClient(app)

    # Startup health reports INTEL_GPU requested default honestly without claiming active GPU before verification
    h0 = client.get("/api/health").json()
    assert h0["settings"]["accel_backend"] == "INTEL_GPU"
    assert h0["hardware"]["requested_backend"] == "INTEL_GPU"
    if probe["intel_gpu_available"]:
        assert h0["hardware"]["active_backend"] in ("Pending Verification", "INTEL_GPU")

    if not probe["intel_gpu_available"]:
        print("[SKIP] Intel GPU not detected on host; skipping live API GPU verification")
        return

    # Running default image inference activates & verifies INTEL_GPU on BOTH detectors
    with open(SAMPLE_IMG, "rb") as f:
        r_default = client.post("/api/infer/image", files={"file": (SAMPLE_IMG.name, f, "image/jpeg")})
    assert r_default.status_code == 200, r_default.text
    st_def = r_default.json()["state"]
    assert st_def["settings"]["accel_backend"] == "INTEL_GPU"
    assert st_def["hardware"]["active_backend"] == "INTEL_GPU"
    assert "GPU.0" in st_def["hardware"]["object_detector_device"].upper()
    assert "GPU.0" in st_def["hardware"]["plate_detector_device"].upper()
    assert st_def["stats"]["number_plates"] >= 3

    # Settings persistence check across GET /api/state and GET /api/health
    assert client.get("/api/state").json()["hardware"]["active_backend"] == "INTEL_GPU"
    assert client.get("/api/health").json()["hardware"]["active_backend"] == "INTEL_GPU"

    # Unsupported model IR (yolo26m) on INTEL_GPU must return HTTP 400 and preserve working INTEL_GPU state
    bad_ir = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "yolo26m",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert bad_ir.status_code == 400
    assert client.get("/api/state").json()["hardware"]["active_backend"] == "INTEL_GPU"

    # Invalid backend string must return HTTP 422/400 and keep prior working state
    bad_backend = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "TPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert bad_backend.status_code == 400
    assert client.get("/api/state").json()["hardware"]["active_backend"] == "INTEL_GPU"

    # Accuracy preset with yolo26s IR succeeds on INTEL_GPU
    acc_ok = client.post("/api/settings", json={
        "processing_mode": "accuracy",
        "object_model": "auto",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert acc_ok.status_code == 200, acc_ok.text
    assert acc_ok.json()["hardware"]["active_backend"] == "INTEL_GPU"

    # Explicit CPU switch works cleanly, AUTO switch activates INTEL_GPU, and restore INTEL_GPU balanced default
    cpu_ok = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "CPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert cpu_ok.status_code == 200 and cpu_ok.json()["hardware"]["active_backend"] == "CPU"

    auto_ok = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "AUTO",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert auto_ok.status_code == 200 and auto_ok.json()["hardware"]["active_backend"] == "INTEL_GPU"

    def_ok = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert def_ok.status_code == 200 and def_ok.json()["hardware"]["active_backend"] == "INTEL_GPU"

    # Concurrent image inference requests under INTEL_GPU must be thread-safe
    raw_bytes = SAMPLE_IMG.read_bytes()
    def _post_im(_idx: int) -> int:
        res = client.post("/api/infer/image", files={"file": (SAMPLE_IMG.name, raw_bytes, "image/jpeg")})
        return res.status_code
    with ThreadPoolExecutor(max_workers=3) as ex:
        codes = list(ex.map(_post_im, range(3)))
    assert codes == [200, 200, 200]

    # Video WebSocket (3 frames) + Camera WebSocket (2 frames + restart 1 frame) + CSV
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"action": "stream_video", "video_id": f"sample/{SAMPLE_VID.name}", "tracker": "bytetrack", "stride": 1, "max_frames": 3})
        done_msg = None
        while True:
            m = ws.receive_json()
            if m["type"] == "completed":
                done_msg = m
                break
        assert done_msg["analyzed_frames"] == 3
        assert done_msg["skipped_frames"] == 0
        mp4_url = done_msg["output_video_url"]
        dl = client.get(mp4_url)
        assert dl.status_code == 200 and len(dl.content) > 4000
        out_file = ROOT / "results" / "videos" / mp4_url.split("/")[-1]
        if out_file.exists():
            out_file.unlink(missing_ok=True)

        ws.send_json({"action": "reset_camera"})
        assert ws.receive_json()["type"] == "reset_ok"
        img_b64 = base64.b64encode(raw_bytes).decode("ascii")
        for idx in range(2):
            ws.send_json({"action": "camera_frame", "image_b64": f"data:image/jpeg;base64,{img_b64}", "frame_idx": idx, "track": True})
            cm = ws.receive_json()
            assert cm["type"] == "frame"
            assert cm["state"]["analyzed_frames"] == idx + 1
            assert cm["state"]["dropped_frames"] == 0

        ws.send_json({"action": "reset_camera"})
        assert ws.receive_json()["type"] == "reset_ok"
        ws.send_json({"action": "camera_frame", "image_b64": f"data:image/jpeg;base64,{img_b64}", "frame_idx": 0, "track": True})
        cm_rst = ws.receive_json()
        assert cm_rst["type"] == "frame" and cm_rst["state"]["analyzed_frames"] == 1

    assert client.get("/api/export/csv").status_code == 200

    # Verify OCR exact-match & corpus CER cleanly improved / preserved (>= 23/25 = 92%, CER <= 0.0476)
    pipe_ocr = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe_ocr.warmup()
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
    assert exact >= 23 and round(total_edits / max(1, total_chars), 4) <= 0.0476, (
        f"Unexpected OCR regression: exact={exact}/25, cer={total_edits/max(1,total_chars):.4f}"
    )


if __name__ == "__main__":
    for name, fn in [
        ("test_default_intel_gpu_and_explicit_cpu_preserved", test_default_intel_gpu_and_explicit_cpu_preserved),
        ("test_intel_gpu_unavailable_errors_and_auto_fallback", test_intel_gpu_unavailable_errors_and_auto_fallback),
        ("test_runtime_gpu_error_and_misreport_protection", test_runtime_gpu_error_and_misreport_protection),
        ("test_frontend_dist_and_api_intel_gpu_default_e2e", test_frontend_dist_and_api_intel_gpu_default_e2e),
    ]:
        fn()
        print(f"[PASS] {name}")
    print("ALL INTEL GPU BACKEND & REGRESSION TESTS PASSED!")
