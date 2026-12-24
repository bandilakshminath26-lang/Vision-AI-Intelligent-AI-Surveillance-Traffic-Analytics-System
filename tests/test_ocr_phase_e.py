"""Comprehensive unit & integration tests for Phase E OCR Optimization."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.server import app  # noqa: E402
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.object_detector import DetectedObject  # noqa: E402
from src.object_tracker import ObjectTracker, associate_plate_to_vehicle  # noqa: E402
from src.ocr_engine import (  # noqa: E402
    NumberPlateOCR,
    levenshtein_distance,
    validate_and_repair_indian_plate,
)


GT_JSON = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "ocr_ground_truth.json"
SAMPLE_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
SAMPLE_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"


def _apply_low_light(img: np.ndarray) -> np.ndarray:
    norm = img.astype(np.float32) / 255.0
    dark = np.power(norm, 2.15) * 0.52
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.015, size=dark.shape).astype(np.float32)
    return np.clip((dark + noise) * 255.0, 0, 255).astype(np.uint8)


def _apply_motion_blur(img: np.ndarray) -> np.ndarray:
    kernel = np.zeros((5, 5), dtype=np.float32)
    kernel[2, :] = 1.0 / 5.0
    return cv2.filter2D(img, -1, kernel)


def test_indian_plate_validation_and_normalization():
    # Official standard & BH formats
    txt, valid, repaired, reason = validate_and_repair_indian_plate("MH12DE1433")
    assert txt == "MH12DE1433" and valid is True and repaired is False and reason == "valid_standard_indian"

    txt, valid, repaired, reason = validate_and_repair_indian_plate("22BH1234AA")
    assert txt == "22BH1234AA" and valid is True and repaired is False and reason == "valid_bh_series"

    # Positional confusion repair on official state prefix ONLY
    txt, valid, repaired, reason = validate_and_repair_indian_plate("GJ010Y6855")
    assert txt == "GJ01DY6855" and valid is True and repaired is True and reason == "positional_standard_repair"

    txt, valid, repaired, reason = validate_and_repair_indian_plate("RJ116B1829")
    assert txt == "RJ11GB1829" and valid is True and repaired is True and reason == "positional_standard_repair"

    # Non-official prefix must NEVER be blindly mutated
    txt, valid, repaired, _ = validate_and_repair_indian_plate("XL03S6894")
    assert txt == "XL03S6894" and repaired is False

    # Complete valid short old-series plate passes; truncated partial crop 'KL34F' stays unconfirmed & unmutated
    txt_short, valid_short, repaired_short, _ = validate_and_repair_indian_plate("KL34A465")
    assert txt_short == "KL34A465" and valid_short is True and repaired_short is False

    txt, valid, repaired, _ = validate_and_repair_indian_plate("KL34F")
    assert txt == "KL34F" and valid is False and repaired is False


def test_ocr_preprocessing_and_antihallucination():
    ocr = NumberPlateOCR(ocr_runtime="ort_cpu", intra_op_threads=2)
    # Too tiny crop
    tiny = np.zeros((8, 16, 3), dtype=np.uint8)
    r_tiny = ocr.recognize(tiny)
    assert r_tiny.text == "" and r_tiny.recognition_status == "Unreadable" and r_tiny.validation_reason == "skipped_too_small"

    # Featureless severely blurry / blank plate crop
    blur_blank = np.full((60, 180, 3), 140, dtype=np.uint8)
    r_blur = ocr.recognize(blur_blank)
    assert r_blur.text == "" and r_blur.recognition_status == "Unreadable" and r_blur.validation_reason == "skipped_severely_blurry"


def test_gt_accuracy_and_stress_conditions():
    gt_records = json.loads(GT_JSON.read_text(encoding="utf-8"))
    probe = probe_openvino_devices()

    # Verify ORT CPU fallback engine preserves gains cleanly
    ocr_cpu = NumberPlateOCR(ocr_runtime="ort_cpu", intra_op_threads=2)
    assert "ONNX Runtime" in ocr_cpu.execution_device_label
    assert ocr_cpu.ocr_running_on_gpu is False
    assert ocr_cpu.recognize(cv2.imread(str(ROOT / gt_records[2]["padded_crop_file"]))).text == "KL34F"
    assert ocr_cpu.recognize(cv2.imread(str(ROOT / gt_records[10]["padded_crop_file"]))).text == "MP07L7524"

    r_gj = ocr_cpu.recognize(cv2.imread(str(ROOT / gt_records[7]["padded_crop_file"])))
    assert r_gj.text == "GJ01DY6855"
    assert r_gj.raw_text != "" and "GJ010Y" in r_gj.raw_text.replace(" ", "")
    assert r_gj.syntax_repaired is True

    if not probe["intel_gpu_available"]:
        print("[SKIP] Intel GPU unavailable; skipping GPU crop stress test")
        return

    ocr_gpu = NumberPlateOCR(ocr_runtime="ov_gpu", intra_op_threads=2)
    ocr_gpu.warmup()
    assert ocr_gpu.ocr_running_on_gpu is True
    assert "GPU" in ocr_gpu.execution_device_label

    for cond_name, fn, min_exact, max_cer in [
        ("clean", lambda x: x, 23, 0.042),
        ("low_light", _apply_low_light, 19, 0.18),
        ("motion_blur", _apply_motion_blur, 19, 0.18),
    ]:
        exact, edits, chars = 0, 0, 0
        for rec in gt_records:
            im = fn(cv2.imread(str(ROOT / rec["padded_crop_file"])))
            pred = ocr_gpu.recognize(im).text or ""
            gt = rec["ground_truth_text"].strip().upper()
            if pred == gt:
                exact += 1
            edits += levenshtein_distance(gt, pred)
            chars += len(gt)
        cer = edits / max(1, chars)
        assert exact >= min_exact and cer <= max_cer, f"{cond_name}: exact={exact}/25 cer={cer:.4f}"


def test_ocr_openvino_to_cpu_fallback():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        ocr_missing = NumberPlateOCR(ocr_runtime="ov_gpu", ov_probe={"openvino_installed": True, "intel_gpu_available": False})
        assert ocr_missing.fallback_used is True
        return

    gt_records = json.loads(GT_JSON.read_text(encoding="utf-8"))
    crop = cv2.imread(str(ROOT / gt_records[3]["padded_crop_file"]))  # KL35F4337
    ocr = NumberPlateOCR(ocr_runtime="ov_gpu", intra_op_threads=2)
    assert ocr.ocr_running_on_gpu is True

    with patch.object(ocr._engine.text_det, "infer", side_effect=RuntimeError("Simulated OpenVINO GPU OCR error")):
        res = ocr.recognize(crop)

    assert res.text == "KL35F4337"
    assert ocr.fallback_used is True
    assert ocr.ocr_running_on_gpu is False
    assert "ONNX Runtime" in ocr.execution_device_label


def test_track_caching_similarity_and_retries():
    tracker = ObjectTracker(tracker_type="bytetrack", ocr_interval=6)
    base_crop = np.full((60, 180, 3), 180, dtype=np.uint8)
    cv2.putText(base_crop, "KL35H5834", (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)

    tracker.record_ocr_result(
        track_id=1,
        vehicle_class="car",
        text="KL35",
        confidence=0.65,
        frame_idx=0,
        plate_bbox=(10.0, 10.0, 190.0, 70.0),
        recognition_status="Uncertain",
        crop_bgr=base_crop,
    )
    # Near-identical crop inside cooldown interval -> should be skipped & counted as cache hit
    assert tracker.should_run_ocr(1, frame_idx=1, crop_bgr=base_crop.copy()) is False
    assert tracker.get_summary()["total_ocr_cache_hits"] == 1

    # Noticeably higher resolution (height >= 1.15x) crop -> controlled retry allowed even within interval!
    larger_crop = cv2.resize(base_crop, (240, 84), interpolation=cv2.INTER_CUBIC)
    assert tracker.should_run_ocr(1, frame_idx=2, crop_bgr=larger_crop) is True

    # Reset must wipe stale cache so recycled track IDs never inherit old text
    tracker.reset()
    assert tracker.get_track_state(1) is None


def test_vehicle_plate_association_geometry():
    plate_box = (210.0, 220.0, 290.0, 250.0)  # area = 2400
    fg_car = DetectedObject(class_id=2, class_name="car", confidence=0.92, bbox_xyxy=(160.0, 120.0, 340.0, 270.0), is_vehicle=True, track_id=10)
    bg_bus = DetectedObject(class_id=5, class_name="bus", confidence=0.88, bbox_xyxy=(50.0, 20.0, 500.0, 360.0), is_vehicle=True, track_id=11)
    tiny_noise = DetectedObject(class_id=3, class_name="motorcycle", confidence=0.6, bbox_xyxy=(210.0, 215.0, 290.0, 255.0), is_vehicle=True, track_id=12)

    # Tiny noise box where plate > 45% of vehicle area must be rejected; tight foreground car must beat huge overlapping bus
    assoc = associate_plate_to_vehicle(plate_box, [(0, tiny_noise), (1, bg_bus), (2, fg_car)])
    assert assoc is not None
    assert assoc.vehicle_track_id == 10 and assoc.vehicle_index == 2

    # Plate above vehicle roof (rel_y < 0.15) or outside box must return None
    above_plate = (210.0, 122.0, 290.0, 138.0)
    assert associate_plate_to_vehicle(above_plate, [(0, fg_car)]) is None


def test_ocr_telemetry_and_streaming_api():
    client = TestClient(app)
    with open(SAMPLE_IMG, "rb") as f:
        r = client.post("/api/infer/image", files={"file": (SAMPLE_IMG.name, f, "image/jpeg")})
    assert r.status_code == 200
    st = r.json()["state"]
    tel = st.get("ocr_telemetry")
    assert isinstance(tel, dict)
    expected_keys = {
        "total_plate_detections",
        "total_ocr_attempts",
        "unique_plates_processed",
        "confirmed_reads",
        "uncertain_reads",
        "rejected_unreadable",
        "ocr_success_rate",
        "avg_ocr_ms",
        "p95_ocr_ms",
        "cached_ocr_hits",
        "ocr_retries",
        "confirmed_vehicle_associations",
        "ocr_backend",
    }
    assert expected_keys.issubset(tel.keys())
    assert tel["total_plate_detections"] >= 3
    assert tel["confirmed_reads"] + tel["uncertain_reads"] + tel["rejected_unreadable"] == tel["total_plate_detections"]
    assert tel["confirmed_vehicle_associations"] >= 1
    assert tel["avg_ocr_ms"] is not None and tel["p95_ocr_ms"] is not None
    assert tel["ocr_backend"] == st["hardware"]["ocr_device"]

    # Stream 10 frames via WebSocket & confirm track cache hits + telemetry reset cleanly
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"action": "stream_video", "video_id": f"sample/{SAMPLE_VID.name}", "tracker": "bytetrack", "stride": 1, "max_frames": 10})
        last_st = None
        done_msg = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "frame":
                last_st = msg["state"]
            elif msg["type"] == "completed":
                done_msg = msg
                break
        assert done_msg["analyzed_frames"] == 10
        vtel = last_st["ocr_telemetry"]
        assert vtel["total_plate_detections"] >= 1
        assert vtel["cached_ocr_hits"] >= 1
        assert vtel["total_ocr_attempts"] <= vtel["total_plate_detections"]
        mp4_url = done_msg.get("output_video_url")
        if mp4_url:
            out_f = ROOT / "results" / "videos" / mp4_url.split("/")[-1]
            if out_f.exists():
                out_f.unlink(missing_ok=True)

        ws.send_json({"action": "reset_camera"})
        assert ws.receive_json()["type"] == "reset_ok"
        assert client.get("/api/state").json()["ocr_telemetry"]["total_plate_detections"] == 0


if __name__ == "__main__":
    for name, fn in [
        ("test_indian_plate_validation_and_normalization", test_indian_plate_validation_and_normalization),
        ("test_ocr_preprocessing_and_antihallucination", test_ocr_preprocessing_and_antihallucination),
        ("test_gt_accuracy_and_stress_conditions", test_gt_accuracy_and_stress_conditions),
        ("test_ocr_openvino_to_cpu_fallback", test_ocr_openvino_to_cpu_fallback),
        ("test_track_caching_similarity_and_retries", test_track_caching_similarity_and_retries),
        ("test_vehicle_plate_association_geometry", test_vehicle_plate_association_geometry),
        ("test_ocr_telemetry_and_streaming_api", test_ocr_telemetry_and_streaming_api),
    ]:
        fn()
        print(f"[PASS] {name}")
    print("ALL PHASE E OCR TESTS PASSED!")
