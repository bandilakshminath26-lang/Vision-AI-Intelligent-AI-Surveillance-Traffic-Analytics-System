"""Focused unit and integration tests for Phase F2.1: DBNet Preprocessing, Static Buckets & Execution Telemetry."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.ocr_engine import NumberPlateOCR, _BoundedDetPreProcess  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402


GT_JSON = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "ocr_ground_truth.json"


def _make_plate_crop(text: str, hw: tuple[int, int], font_scale: float = 1.0) -> np.ndarray:
    h, w = hw
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    cv2.putText(img, text, (10, max(22, int(h * 0.72))), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def test_bounded_det_preprocess_enforces_max_side():
    ocr = NumberPlateOCR(ocr_runtime="ort_cpu", det_limit_side_len=320, det_limit_type="max", intra_op_threads=2)
    pre_op = ocr._engine.text_det.get_preprocess(960)
    assert isinstance(pre_op, _BoundedDetPreProcess)

    # Very wide crop (220x880) MUST shrink to <= 320 max side instead of RapidOCR's 960 bypass
    wide = np.zeros((220, 880, 3), dtype=np.uint8)
    t_wide = pre_op(wide)
    assert t_wide is not None and t_wide.shape[2] <= 320 and t_wide.shape[3] <= 320
    assert t_wide.shape[2] >= 32 and t_wide.shape[3] >= 32
    assert t_wide.shape[2] % 32 == 0 and t_wide.shape[3] % 32 == 0

    # Tall/portrait crop (600x180) MUST shrink height <= 320 while keeping mod-32
    tall = np.zeros((600, 180, 3), dtype=np.uint8)
    t_tall = pre_op(tall)
    assert t_tall is not None and t_tall.shape[2] <= 320 and t_tall.shape[3] <= 320

    # Extremely wide aspect (24x1200) must clamp height >= 32 (never 0)
    extreme = np.zeros((24, 1200, 3), dtype=np.uint8)
    t_ext = pre_op(extreme)
    assert t_ext is not None and t_ext.shape[2] == 32 and t_ext.shape[3] <= 320


def test_invalid_crops_and_cpu_telemetry():
    ocr = NumberPlateOCR(ocr_runtime="ort_cpu", intra_op_threads=2)
    r_none = ocr.recognize(None)  # type: ignore[arg-type]
    assert r_none.execution_backend == "skipped" and r_none.used_cpu_fallback is False

    r_tiny = ocr.recognize(np.zeros((8, 12, 3), dtype=np.uint8))
    assert r_tiny.execution_backend == "skipped" and r_tiny.recognition_status == "Unreadable"

    crop = _make_plate_crop("MH12DE1433", (90, 340))
    r_ok = ocr.recognize(crop)
    assert r_ok.text == "MH12DE1433"
    assert r_ok.execution_backend == "ort_cpu"
    assert "ONNX Runtime" in r_ok.execution_device
    assert r_ok.used_cpu_fallback is False
    stats = ocr.get_execution_stats()
    assert stats["ort_cpu_calls"] >= 1
    assert stats["det_gpu_calls"] == 0 and stats["rec_gpu_calls"] == 0


def test_strict_intel_gpu_and_auto_cpu_modes():
    no_gpu = {
        "openvino_installed": True,
        "openvino_version": "2026.5.0",
        "available_devices": ["CPU"],
        "intel_gpu_available": False,
        "intel_gpu_name": None,
        "probe_error": None,
    }
    # Strict INTEL_GPU must raise when GPU is unavailable
    try:
        NumberPlateOCR(ocr_runtime="ov_gpu", strict_gpu=True, ov_probe=no_gpu)
        raise AssertionError("Expected RuntimeError when strict_gpu=True and GPU is unavailable")
    except RuntimeError as exc:
        assert "strict INTEL_GPU" in str(exc) or "unavailable" in str(exc).lower()

    # AUTO must gracefully run on OpenVINO CPU & report CPU truthfully
    ocr_auto = NumberPlateOCR(ocr_runtime="auto", ov_probe=no_gpu, intra_op_threads=2)
    r_auto = ocr_auto.recognize(_make_plate_crop("KL35H5834", (90, 340)))
    assert r_auto.execution_backend == "openvino_cpu"
    assert "CPU" in r_auto.execution_device and "GPU" not in r_auto.execution_device
    assert ocr_auto.ocr_running_on_gpu is False


def test_gpu_all_buckets_crop_variants_and_off_bucket_telemetry():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        print("[SKIP] Intel GPU not present on host; skipping live GPU bucket tests")
        return

    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe.warmup()
    ocr = pipe.ocr_engine
    assert ocr.ocr_running_on_gpu is True

    # Reset counters cleanly after warmup to test genuine production shapes
    ocr.det_gpu_calls = ocr.det_cpu_calls = ocr.det_cpu_fallback_calls = 0
    ocr.rec_gpu_calls = ocr.rec_cpu_calls = ocr.rec_cpu_fallback_calls = 0

    # 1. All 25 GT crops (normal, small, wide DataCluster plates)
    for row in gt_rows:
        im = cv2.imread(str(ROOT / row["padded_crop_file"]))
        res = ocr.recognize(im)
        assert res.used_cpu_fallback is False, f"Unexpected CPU fallback on GT crop {row['ground_truth_text']}: {res.execution_device}"
        assert res.execution_backend == "openvino_gpu"

    # 2. Small (50x135), standard (90x380), very wide (44x620), square two-line crop
    small = cv2.imread(str(ROOT / gt_rows[3]["padded_crop_file"]))
    r_small = ocr.recognize(small)
    assert r_small.text == "KL35F4337" and r_small.execution_backend == "openvino_gpu"

    wide = _make_plate_crop("TN58AP5280", (80, 640), font_scale=1.6)
    r_wide = ocr.recognize(wide)
    assert r_wide.execution_backend == "openvino_gpu" and r_wide.used_cpu_fallback is False

    two_line = np.full((160, 220, 3), 240, dtype=np.uint8)
    cv2.putText(two_line, "MH12", (28, 66), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3)
    cv2.putText(two_line, "DE1433", (18, 132), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    r_2l = ocr.recognize(two_line)
    assert r_2l.execution_backend == "openvino_gpu" and r_2l.used_cpu_fallback is False

    # Exercise both det static buckets (192x352 and 352x352) cleanly with 0 CPU fallbacks
    det_ad = ocr._engine.text_det.infer
    _ = det_ad(np.zeros((1, 3, 192, 320), dtype=np.float32))
    assert det_ad.last_bucket_shape == (1, 3, 192, 352)
    _ = det_ad(np.zeros((1, 3, 288, 288), dtype=np.float32))
    assert det_ad.last_bucket_shape == (1, 3, 352, 352)

    rec_ad = ocr._engine.text_rec.session
    _ = rec_ad(np.zeros((1, 3, 48, 320), dtype=np.float32))
    assert rec_ad.last_bucket_shape == (1, 3, 48, 320)
    _ = rec_ad(np.zeros((1, 3, 48, 440), dtype=np.float32))
    assert rec_ad.last_bucket_shape == (1, 3, 48, 480)

    stats = ocr.get_execution_stats()
    assert stats["det_cpu_fallback_calls"] == 0 and stats["rec_cpu_fallback_calls"] == 0
    assert stats["det_gpu_coverage_pct"] == 100.0 and stats["rec_gpu_coverage_pct"] == 100.0

    # 3. Direct off-bucket tensor trigger MUST execute CPU fallback AND report CPU explicitly (never claim GPU!)
    ocr_fb = NumberPlateOCR(ocr_runtime="ov_gpu", strict_gpu=False, intra_op_threads=2)
    ocr_fb.warmup()
    rec_sess = ocr_fb._engine.text_rec.session
    fb_before = rec_sess.cpu_fallback_calls
    off_out = rec_sess(np.zeros((1, 3, 48, 560), dtype=np.float32))
    assert len(off_out) == 1
    assert rec_sess.cpu_fallback_calls == fb_before + 1
    assert rec_sess.last_call_backend == "openvino_cpu_fallback"
    assert "CPU" in rec_sess.last_call_device

    # Also simulate full recognize() call where det off-bucket tensor hits CPU fallback -> OCRResult & instance telemetry must expose CPU fallback!
    ocr_fb2 = NumberPlateOCR(ocr_runtime="ov_gpu", strict_gpu=False, intra_op_threads=2)
    ocr_fb2.warmup()
    det_ad2 = ocr_fb2._engine.text_det.infer
    with patch.object(ocr_fb2._engine.text_det, "get_preprocess", side_effect=lambda _mx: (lambda im: np.zeros((1, 3, 224, 512), dtype=np.float32))):
        r_off = ocr_fb2.recognize(_make_plate_crop("MH12DE1433", (80, 300)))
    assert det_ad2.cpu_fallback_calls >= 1
    assert r_off.used_cpu_fallback is True
    assert r_off.det_backend == "openvino_cpu_fallback"
    assert "Fallback" in r_off.execution_device
    assert ocr_fb2.fallback_used is True and ocr_fb2.fallback_count >= 1
    assert "Off-Bucket" in ocr_fb2.execution_device_label


if __name__ == "__main__":
    for name, fn in [
        ("test_bounded_det_preprocess_enforces_max_side", test_bounded_det_preprocess_enforces_max_side),
        ("test_invalid_crops_and_cpu_telemetry", test_invalid_crops_and_cpu_telemetry),
        ("test_strict_intel_gpu_and_auto_cpu_modes", test_strict_intel_gpu_and_auto_cpu_modes),
        ("test_gpu_all_buckets_crop_variants_and_off_bucket_telemetry", test_gpu_all_buckets_crop_variants_and_off_bucket_telemetry),
    ]:
        fn()
        print(f"[PASS] {name}")
    print("ALL PHASE F2.1 GPU EXECUTION INTEGRITY TESTS PASSED!")
