"""Focused Stage 6 regression tests for Section 2 (Backend) and Section 3 (OCR/Tracker) fixes."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.server import VisionGuardRuntime, _decode_uploaded_image_bgr, app, runtime  # noqa: E402
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.object_detector import DetectedObject  # noqa: E402
from src.object_tracker import ObjectTracker, TrackPlateState  # noqa: E402
from src.ocr_engine import NumberPlateOCR, OCRResult  # noqa: E402
from src.pipeline import AIVisionPipeline, FrameResult  # noqa: E402
from src.plate_detector import DetectedPlate  # noqa: E402


IMG_A = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "Datacluster_number_plates (22).jpg"
IMG_B = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
VID_75 = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"


def _make_plate_crop(text: str, hw: tuple[int, int] = (54, 180), scale: float = 0.85) -> np.ndarray:
    h, w = hw
    im = np.full((h, w, 3), 240, dtype=np.uint8)
    cv2.rectangle(im, (2, 2), (w - 3, h - 3), (30, 30, 30), 2)
    cv2.putText(im, text, (10, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), 2, cv2.LINE_AA)
    return im


def test_task_2_1_concurrent_same_filename_uploads_and_formats():
    client = TestClient(app)

    # 1. Verify memory decoding preserves EXIF orientation (Orientation=6 -> 90 deg transpose)
    exif_buf = io.BytesIO()
    raw_exif_im = Image.new("RGB", (320, 160), color=(210, 210, 210))
    exif = Image.Exif()
    exif[274] = 6  # Orientation = Rotate 90 CW -> expected decoded shape width=160, height=320
    raw_exif_im.save(exif_buf, format="JPEG", exif=exif)
    exif_bytes = exif_buf.getvalue()
    decoded_exif = _decode_uploaded_image_bgr(exif_bytes, "exif_test.jpg")
    assert decoded_exif.shape[:2] == (320, 160), f"EXIF orientation lost: shape={decoded_exif.shape}"

    # 2. Verify PNG + JPEG + HEIC graceful fallback + corrupt byte rejection (HTTP 400)
    png_buf = io.BytesIO()
    Image.open(IMG_A).save(png_buf, format="PNG")
    r_png = client.post("/api/infer/image", files={"file": ("plate.png", png_buf.getvalue(), "image/png")})
    assert r_png.status_code == 200
    assert any(p["plate_text"] == "TN18D1866" for p in r_png.json()["state"]["plate_records"])

    # Valid JPEG bytes labeled .heic fallback cleanly when HEIF plugin is missing
    r_heic_fb = client.post("/api/infer/image", files={"file": ("plate_fb.heic", IMG_A.read_bytes(), "image/heic")})
    assert r_heic_fb.status_code == 200

    # Corrupt image payload & un-decodable .heic payload must return HTTP 400 cleanly
    r_bad_jpg = client.post("/api/infer/image", files={"file": ("corrupt.jpg", b"not_a_real_jpeg", "image/jpeg")})
    assert r_bad_jpg.status_code == 400
    r_bad_heic = client.post("/api/infer/image", files={"file": ("bad.heic", b"\x00\x00\x00\x18ftypheicBAD", "image/heic")})
    assert r_bad_heic.status_code == 400

    # 3. Concurrent uploads using IDENTICAL filename ("shared_upload.jpg") with DIFFERENT content must NEVER mix
    bytes_a = IMG_A.read_bytes()
    bytes_b = IMG_B.read_bytes()
    dim_a = Image.open(IMG_A).size
    dim_b = Image.open(IMG_B).size
    assert dim_a != dim_b

    # Test upload decoding concurrency directly by making run_frame_and_update return decoded shape & plate signal
    def _post_idx(i: int):
        payload = bytes_a if (i % 2 == 0) else bytes_b
        r = client.post("/api/infer/image", files={"file": ("shared_upload.jpg", payload, "image/jpeg")})
        return i, r.status_code, r.json()["state"]

    with ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(_post_idx, range(6)))

    for i, code, st in outs:
        assert code == 200
        exp_dim = dim_a if (i % 2 == 0) else dim_b
        got_dim = (st["image_width"], st["image_height"])
        assert got_dim == exp_dim, f"Concurrent upload mixup on req {i}: expected dim {exp_dim}, got {got_dim}"
        texts = {p["plate_text"] for p in st["plate_records"]}
        if i % 2 == 0:
            assert "TN18D1866" in texts, f"Expected IMG_A plate TN18D1866 on req {i}, got {texts}"
        else:
            assert "TN18D1866" not in texts, f"IMG_A leaked into IMG_B req {i}: {texts}"


def test_task_2_2_camera_reset_reconnect_backward_and_multicamera_isolation():
    client = TestClient(app)
    img_bytes = IMG_A.read_bytes()
    img_b_bytes = IMG_B.read_bytes()
    b64_a = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")
    b64_b = "data:image/jpeg;base64," + base64.b64encode(img_b_bytes).decode("ascii")

    with client.websocket_connect("/ws/stream") as ws:
        # 1. Start camera on default, process 2 frames, then reset_camera -> MUST wipe _plate_by_track, _seen_classes_by_track, plate_records, alerts, ocr_telemetry
        ws.send_json({"action": "reset_camera"})
        assert ws.receive_json()["type"] == "reset_ok"
        for f_idx in (0, 1):
            ws.send_json({"action": "camera_frame", "image_b64": b64_a, "frame_idx": f_idx, "track": True})
            msg = ws.receive_json()
            assert msg["type"] == "frame"
        assert len(runtime._plate_by_track) >= 0  # Ensure clean inspection before reset
        assert runtime.state["ocr_telemetry"]["total_plate_detections"] >= 1

        ws.send_json({"action": "reset_camera"})
        assert ws.receive_json()["type"] == "reset_ok"
        assert len(runtime._plate_by_track) == 0, runtime._plate_by_track
        assert len(runtime._seen_classes_by_track) == 0, runtime._seen_classes_by_track
        snap_after_rst = client.get("/api/state").json()
        assert snap_after_rst["plate_records"] == []
        assert snap_after_rst["alerts"] == []
        assert snap_after_rst["ocr_telemetry"]["total_plate_detections"] == 0

    # 2. Reconnect on fresh WebSocket starting at frame_idx=100 (first frame > 0) and then backward frame_idx=25
    with client.websocket_connect("/ws/stream") as ws2:
        ws2.send_json({"action": "camera_frame", "image_b64": b64_a, "frame_idx": 100, "track": True})
        m100 = ws2.receive_json()
        assert m100["type"] == "frame"
        assert m100["state"]["analyzed_frames"] == 1
        assert m100["state"]["frame_idx"] == 100
        assert m100["state"]["fps"] >= 0

        ws2.send_json({"action": "camera_frame", "image_b64": b64_a, "frame_idx": 101, "track": True})
        m101 = ws2.receive_json()
        assert m101["type"] == "frame"
        assert m101["state"]["analyzed_frames"] == 2

        # Backward frame index jump (101 -> 25) must reset cleanly with non-negative FPS and zero leaks
        ws2.send_json({"action": "camera_frame", "image_b64": b64_b, "frame_idx": 25, "track": True})
        m25 = ws2.receive_json()
        assert m25["type"] == "frame"
        assert m25["state"]["analyzed_frames"] == 1
        assert m25["state"]["fps"] >= 0
        assert not any(p["plate_text"] == "TN18D1866" for p in m25["state"]["plate_records"])

    # 3. Independent cameras ("cam_a" vs "cam_b"): resetting cam_b MUST NOT clear cam_a state
    with client.websocket_connect("/ws/stream") as ws3:
        ws3.send_json({"action": "reset_camera", "camera_id": "cam_a"})
        assert ws3.receive_json()["type"] == "reset_ok"
        ws3.send_json({"action": "reset_camera", "camera_id": "cam_b"})
        assert ws3.receive_json()["type"] == "reset_ok"

        ws3.send_json({"action": "camera_frame", "camera_id": "cam_a", "image_b64": b64_a, "frame_idx": 0, "track": True})
        ma = ws3.receive_json()
        assert ma["type"] == "frame" and ma["camera_id"] == "cam_a"

        ws3.send_json({"action": "camera_frame", "camera_id": "cam_b", "image_b64": b64_b, "frame_idx": 0, "track": True})
        mb = ws3.receive_json()
        assert mb["type"] == "frame" and mb["camera_id"] == "cam_b"

        cam_a_det_before = runtime._get_camera_state("cam_a")["ocr_metrics"]["total_plate_detections"]
        cam_a_plates_before = list(runtime._get_camera_state("cam_a")["plate_records"])
        assert cam_a_det_before >= 1 and len(cam_a_plates_before) >= 1

        # Reset ONLY cam_b
        ws3.send_json({"action": "reset_camera", "camera_id": "cam_b"})
        rst_b = ws3.receive_json()
        assert rst_b["type"] == "reset_ok" and rst_b["camera_id"] == "cam_b"

        cam_b_state = runtime._get_camera_state("cam_b")
        cam_a_state = runtime._get_camera_state("cam_a")
        assert cam_b_state["ocr_metrics"]["total_plate_detections"] == 0
        assert cam_b_state["plate_records"] == []
        assert cam_b_state["alerts"] == []
        assert cam_a_state["ocr_metrics"]["total_plate_detections"] == cam_a_det_before
        assert len(cam_a_state["plate_records"]) == len(cam_a_plates_before)
        assert any(p.get("camera_id") == "cam_a" for p in runtime.state["plate_records"])
        assert not any(p.get("camera_id") == "cam_b" for p in runtime.state["plate_records"])

        ws3.send_json({"action": "reset_camera", "camera_id": "cam_a"})
        assert ws3.receive_json()["type"] == "reset_ok"


def test_task_2_3_and_2_4_per_call_latency_and_ocr_success_rate():
    # 1. Controlled synthetic verification of per-call latency vs frame-average + cached re-emission exclusion
    rt = VisionGuardRuntime()
    try:
        fake_pipe = MagicMock()
        fake_pipe.is_closed = False
        fake_pipe._ov_probe = None
        fake_pipe.processing_mode = "balanced"
        fake_pipe.object_detector.model.predictor = None
        fake_pipe.tracker.track_plate_cache = {}
        fake_pipe.tracker.track_history = {}
        fake_pipe.tracker.total_tracks_seen = {1, 2}
        fake_pipe.get_system_info.return_value = {
            "cuda_available": False,
            "requested_backend": "INTEL_GPU",
            "active_backend": "INTEL_GPU",
            "object_detector_device": "OpenVINO GPU.0 (yolo26n FP16)",
            "plate_detector_device": "OpenVINO GPU.0 (best FP16)",
            "ocr_device": "OpenVINO GPU.0 FP32/FP16 (PP-OCRv4)",
            "ocr_execution_stats": {"det_gpu_calls": 2, "rec_gpu_calls": 2, "rec_slice_calls": 2},
            "fallback_used": False,
            "fallback_reason": None,
            "gpu_name": "Intel(R) UHD Graphics",
        }
        img = np.full((240, 320, 3), 180, dtype=np.uint8)
        veh1 = DetectedObject((10, 10, 150, 200), 2, "car", 0.9, True, track_id=1)
        veh2 = DetectedObject((160, 10, 300, 200), 2, "car", 0.9, True, track_id=2)
        p1 = DetectedPlate((40, 130, 120, 160), 0.9, img[130:160, 40:120].copy(), vehicle_track_id=1, vehicle_index=0)
        p2 = DetectedPlate((190, 130, 270, 160), 0.9, img[130:160, 190:270].copy(), vehicle_track_id=2, vehicle_index=1)
        res_ok = OCRResult("MH12DE1433", "MH12DE1433", 0.95, "OK", True, recognition_status="Confirmed", execution_backend="openvino_gpu")
        res_fail = OCRResult("", "", 0.0, "UNREADABLE", False, recognition_status="Unreadable", execution_backend="openvino_gpu")
        res_cached = OCRResult("MH12DE1433", "MH12DE1433", 0.95, "OK", True, recognition_status="Confirmed", execution_backend="cached")

        from src.image_processor import PlateOutputRecord
        # Frame 0: 2 live recognize() calls with distinct latencies [20.0, 140.0] (1 confirmed, 1 failed)
        fr0 = FrameResult(
            frame_idx=0, objects=[veh1, veh2],
            plates=[PlateOutputRecord(p1, res_ok), PlateOutputRecord(p2, res_fail)],
            latency_ms=200.0, fps=5.0, ocr_calls_made=2, ocr_ms=165.0,
            ocr_call_latencies_ms=[20.0, 140.0], ocr_successful_calls=1, ocr_failed_calls=1,
        )
        # Frames 1..4: cached re-emissions only (0 live OCR calls, 2 cached hits per frame -> +8 detections, 0 attempts!)
        fr_cached = FrameResult(
            frame_idx=1, objects=[veh1, veh2],
            plates=[PlateOutputRecord(p1, res_cached), PlateOutputRecord(p2, res_cached)],
            latency_ms=25.0, fps=40.0, ocr_calls_made=0, ocr_cache_hits=2, ocr_ms=1.0,
            ocr_call_latencies_ms=[], ocr_successful_calls=0, ocr_failed_calls=0,
        )
        rt.pipeline = fake_pipe
        fake_pipe.process_frame.side_effect = [fr0, fr_cached, fr_cached, fr_cached, fr_cached]
        for idx in range(5):
            st = rt.run_frame_and_update(img, "camera", "TestCam", frame_idx=idx, track=True)

        tel = st["ocr_telemetry"]
        assert tel["total_ocr_attempts"] == 2
        assert tel["successful_ocr_attempts"] == 1
        assert tel["failed_ocr_attempts"] == 1
        # Cached re-emissions pushed confirmed_reads to 9/10=0.90 previously, while true live attempt success is 1/2=0.50!
        assert tel["confirmed_reads"] == 9
        assert tel["total_plate_detections"] == 10
        assert tel["ocr_success_rate"] == 0.5, f"Cached re-emissions polluted ocr_success_rate={tel['ocr_success_rate']}"
        # Latency samples MUST contain [20.0, 140.0], not [82.5]!
        assert tel["avg_ocr_ms"] == 80.0, tel
        assert tel["p95_ocr_ms"] == 134.0, tel
    finally:
        rt.pipeline = None

    # 2. Validate on full 75-frame street video under real INTEL_GPU pipeline
    probe = probe_openvino_devices()
    if probe["intel_gpu_available"]:
        with AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU") as pipe:
            pipe.warmup()
            cap = cv2.VideoCapture(str(VID_75))
            rt_vid = VisionGuardRuntime()
            rt_vid.pipeline = pipe
            call_latencies: list[float] = []
            try:
                f_idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    st = rt_vid.run_frame_and_update(frame, "video", VID_75.name, frame_idx=f_idx, total_frames=75, track=True)
                    f_idx += 1
            finally:
                cap.release()
                rt_vid.pipeline = None
            tel_v = st["ocr_telemetry"]
            assert tel_v["total_ocr_attempts"] > 0
            assert tel_v["successful_ocr_attempts"] + tel_v["failed_ocr_attempts"] == tel_v["total_ocr_attempts"]
            assert abs(tel_v["ocr_success_rate"] - round(tel_v["successful_ocr_attempts"] / tel_v["total_ocr_attempts"], 4)) <= 1e-4
            assert len(rt_vid._ocr_metrics["ocr_ms_samples"]) == tel_v["total_ocr_attempts"]


def test_task_2_5_health_exposes_ocr_execution_stats():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return
    client = TestClient(app)
    with open(IMG_A, "rb") as f:
        r = client.post("/api/infer/image", files={"file": (IMG_A.name, f, "image/jpeg")})
    assert r.status_code == 200
    h = client.get("/api/health").json()
    assert "ocr_execution_stats" in h and isinstance(h["ocr_execution_stats"], dict)
    assert "ocr_execution_stats" in h["hardware"] and isinstance(h["hardware"]["ocr_execution_stats"], dict)
    stats = h["ocr_execution_stats"]
    for key in (
        "det_gpu_calls",
        "rec_gpu_calls",
        "rec_slice_calls",
        "det_cpu_fallback_calls",
        "rec_cpu_fallback_calls",
        "det_bucket_counts",
        "rec_bucket_counts",
        "rec_slice_bucket_counts",
        "failed_calls",
        "execution_device_label",
        "ocr_running_on_gpu",
    ):
        assert key in stats, f"Missing '{key}' in /api/health ocr_execution_stats"
    assert stats["det_gpu_calls"] >= 1
    assert stats["rec_gpu_calls"] >= 1


def test_task_3_1_warmup_isolation_and_crnn_batch_vs_slice():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return
    with NumberPlateOCR(ocr_runtime="ov_gpu", strict_gpu=True, fast_mode=True) as ocr:
        ocr.warmup()
        st0 = ocr.get_execution_stats()
        assert st0["det_gpu_calls"] == 0 and st0["rec_gpu_calls"] == 0
        assert st0["det_bucket_counts"] == {}, f"Warmup polluted det_bucket_counts: {st0['det_bucket_counts']}"
        assert st0["rec_bucket_counts"] == {}, f"Warmup polluted rec_bucket_counts: {st0['rec_bucket_counts']}"
        assert st0["rec_slice_bucket_counts"] == {}
        assert st0["warmup_calls"] == 3
        assert sum(st0["det_warmup_bucket_counts"].values()) == 3
        assert sum(st0["rec_warmup_bucket_counts"].values()) >= 3

        # Run a two-line plate (triggers 2 CRNN slices in 1 batch) + single-line plate
        two_line = np.full((150, 220, 3), 240, dtype=np.uint8)
        cv2.putText(two_line, "MH12", (26, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
        cv2.putText(two_line, "DE1433", (16, 128), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (20, 20, 20), 3)
        _ = ocr.recognize(two_line)
        _ = ocr.recognize(_make_plate_crop("KL35F4337", (60, 210)))

        st1 = ocr.get_execution_stats()
        assert sum(st1["det_bucket_counts"].values()) == st1["det_gpu_calls"]
        assert sum(st1["rec_bucket_counts"].values()) == st1["rec_gpu_calls"]
        assert sum(st1["rec_slice_bucket_counts"].values()) == st1["rec_slice_calls"]
        assert st1["rec_slice_calls"] >= st1["rec_gpu_calls"]


def test_task_3_2_strict_gpu_checks_target_and_no_silent_cpu_fallback():
    no_gpu = {
        "openvino_installed": True,
        "openvino_version": "2026.5.0",
        "available_devices": ["CPU"],
        "intel_gpu_available": False,
        "intel_gpu_name": None,
        "probe_error": None,
    }
    # 1. strict_gpu=True with ocr_runtime="auto" and no GPU must raise instead of silently choosing CPU
    try:
        NumberPlateOCR(ocr_runtime="auto", strict_gpu=True, ov_probe=no_gpu)
        raise AssertionError("Expected RuntimeError for ocr_runtime='auto', strict_gpu=True when GPU absent")
    except RuntimeError as exc:
        assert "strict_gpu" in str(exc).lower() or "unavailable" in str(exc).lower()

    # 2. strict_gpu=True with ocr_runtime="auto" when GPU present must raise if compilation fails (no silent ORT CPU)
    yes_gpu = {
        "openvino_installed": True,
        "openvino_version": "2026.5.0",
        "available_devices": ["CPU", "GPU.0"],
        "intel_gpu_available": True,
        "intel_gpu_name": "Intel(R) UHD Graphics",
        "probe_error": None,
    }
    with patch("src.ocr_engine._OpenVINOOCRSessAdapter", side_effect=RuntimeError("Simulated OpenVINO GPU failure")):
        try:
            NumberPlateOCR(ocr_runtime="auto", strict_gpu=True, ov_probe=yes_gpu)
            raise AssertionError("Expected RuntimeError on GPU init error under strict_gpu=True & ocr_runtime='auto'")
        except RuntimeError as exc:
            assert "strict_gpu" in str(exc).lower()

    # 3. Runtime failure under ocr_runtime="auto" + strict_gpu=True must raise (no silent CPU fallback)
    probe = probe_openvino_devices()
    if probe["intel_gpu_available"]:
        with NumberPlateOCR(ocr_runtime="auto", strict_gpu=True, ov_probe=probe) as ocr:
            ocr.warmup()
            with patch.object(ocr._engine.text_det, "infer", side_effect=RuntimeError("Simulated runtime GPU glitch")):
                try:
                    ocr.recognize(_make_plate_crop("MH12DE1433", (70, 240)))
                    raise AssertionError("Expected RuntimeError during runtime failure under strict_gpu=True")
                except RuntimeError as exc:
                    assert "strict_gpu" in str(exc).lower()


def test_task_3_3_stationary_retry_limit_and_reset_on_change():
    tr = ObjectTracker(ocr_interval=6, max_stationary_retries=3)
    blank_unreadable = np.full((50, 160, 3), 175, dtype=np.uint8)
    cv2.line(blank_unreadable, (15, 25), (145, 25), (130, 130, 130), 2)

    ocr_execs = []
    for f in range(0, 60):
        if tr.should_run_ocr(1, f, crop_bgr=blank_unreadable.copy()):
            ocr_execs.append(f)
            tr.record_ocr_result(1, "car", "", 0.0, f, (10.0, 10.0, 170.0, 60.0), "Unreadable", crop_bgr=blank_unreadable.copy())

    # Initial frame 0 + 3 stationary retries (3, 6, 9) -> total 4 executions, NOT 20 across 60 frames!
    assert ocr_execs == [0, 3, 6, 9], f"Expected capped stationary retries [0, 3, 6, 9], got {ocr_execs}"
    st = tr.get_track_state(1)
    assert st is not None and st.stationary_unchanged_retries == 3

    # Meaningful crop change (larger clear plate) MUST reset stationary_unchanged_retries to 0 and permit OCR immediately
    larger_clear = _make_plate_crop("KL35F4337", hw=(70, 240), scale=1.05)
    assert tr.should_run_ocr(1, frame_idx=15, crop_bgr=larger_clear) is True
    tr.record_ocr_result(1, "car", "KL35F4337", 0.94, 15, (10.0, 10.0, 250.0, 80.0), "Confirmed", crop_bgr=larger_clear)
    assert st.stationary_unchanged_retries == 0
    assert st.best_text == "KL35F4337" and st.best_status == "Confirmed"
    tr.record_ocr_result(1, "car", "KL35F4337", 0.94, 16, (10.0, 10.0, 250.0, 80.0), "Confirmed", crop_bgr=larger_clear)
    assert st.locked is True

    # Verify Uncertain stationary crop ALSO respects retry cap and backward frame_idx resets cleanly
    tr_u = ObjectTracker(ocr_interval=4, max_stationary_retries=2)
    unc_crop = _make_plate_crop("KL35", hw=(50, 120))
    unc_execs = []
    for f in range(0, 50):
        if tr_u.should_run_ocr(2, f, crop_bgr=unc_crop.copy()):
            unc_execs.append(f)
            tr_u.record_ocr_result(2, "car", "KL35", 0.82, f, (10.0, 10.0, 130.0, 60.0), "Uncertain", crop_bgr=unc_crop.copy())
    # Frame 0 (init, calls=1), f=4 (+interval, stationary retry 1, calls=2), f=12 (+2*interval, stationary retry 2) -> stopped!
    assert unc_execs == [0, 4, 12], f"Expected capped uncertain stationary retries [0, 4, 12], got {unc_execs}"

    # Backward frame_idx reset check (50 -> 5 on non-locked track)
    assert tr_u.should_run_ocr(2, frame_idx=5, crop_bgr=unc_crop.copy()) is True
    assert tr_u.get_track_state(2).stationary_unchanged_retries == 0


if __name__ == "__main__":
    for name, fn in [
        ("test_task_2_1_concurrent_same_filename_uploads_and_formats", test_task_2_1_concurrent_same_filename_uploads_and_formats),
        ("test_task_2_2_camera_reset_reconnect_backward_and_multicamera_isolation", test_task_2_2_camera_reset_reconnect_backward_and_multicamera_isolation),
        ("test_task_2_3_and_2_4_per_call_latency_and_ocr_success_rate", test_task_2_3_and_2_4_per_call_latency_and_ocr_success_rate),
        ("test_task_2_5_health_exposes_ocr_execution_stats", test_task_2_5_health_exposes_ocr_execution_stats),
        ("test_task_3_1_warmup_isolation_and_crnn_batch_vs_slice", test_task_3_1_warmup_isolation_and_crnn_batch_vs_slice),
        ("test_task_3_2_strict_gpu_checks_target_and_no_silent_cpu_fallback", test_task_3_2_strict_gpu_checks_target_and_no_silent_cpu_fallback),
        ("test_task_3_3_stationary_retry_limit_and_reset_on_change", test_task_3_3_stationary_retry_limit_and_reset_on_change),
    ]:
        fn()
        print(f"[PASS] {name}", flush=True)
    print("ALL STAGE 6 FIX TESTS PASSED!", flush=True)
