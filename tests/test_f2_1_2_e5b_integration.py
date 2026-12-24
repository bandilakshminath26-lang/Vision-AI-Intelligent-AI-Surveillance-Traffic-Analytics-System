"""Phase F2.1.2 Integration Tests for Production E5b_416_aspect_up284 Configuration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.exp_phase_e_ocr_baseline_and_eval import GT_JSON, _apply_low_light, _apply_motion_blur  # noqa: E402
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.ocr_engine import NumberPlateOCR, _BoundedDetPreProcess, compute_cer, levenshtein_distance  # noqa: E402
from src.pipeline import PROCESSING_MODE_CONFIGS, AIVisionPipeline  # noqa: E402


def test_production_e5b_defaults_and_independent_params():
    assert PROCESSING_MODE_CONFIGS["balanced"]["ocr_det_limit_side_len"] == 416
    assert PROCESSING_MODE_CONFIGS["balanced"]["ocr_upscale_max_width"] == 284
    assert PROCESSING_MODE_CONFIGS["accuracy"]["ocr_det_limit_side_len"] == 416

    ocr_cpu = NumberPlateOCR(ocr_runtime="ort_cpu", intra_op_threads=2)
    assert ocr_cpu.det_limit_side_len == 416
    assert ocr_cpu.upscale_max_width == 284
    assert ocr_cpu.max_plate_height == 200

    # Small plate (36x108) MUST stay capped at 284 px width (<= 2.63x) even though det_limit_side_len == 416!
    small_crop = np.zeros((36, 108, 3), dtype=np.uint8)
    scaled_small, step = ocr_cpu._resize_to_target_range(small_crop)
    assert scaled_small.shape[1] <= 284, f"Small plate over-upscaled to width {scaled_small.shape[1]} > 284!"
    assert step and "lanczos_upscale_" in step

    # Large tall plate (250x700) MUST still respect max_plate_height=200
    tall_crop = np.zeros((250, 700, 3), dtype=np.uint8)
    scaled_tall, step_t = ocr_cpu._resize_to_target_range(tall_crop)
    assert scaled_tall.shape[0] <= 200
    assert step_t and "area_downscale_" in step_t

    # On ORT CPU (dynamic ONNX), mod32 alignment stays active so dynamic ONNX never fails
    pre_cpu = ocr_cpu._engine.text_det.get_preprocess(960)
    assert isinstance(pre_cpu, _BoundedDetPreProcess)
    assert pre_cpu.preserve_aspect is False


def test_gpu_e5b_buckets_aspect_strict_rejection_and_datasets():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        print("[SKIP] Intel GPU unavailable; skipping GPU E5b integration tests")
        return

    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe.warmup()
    ocr = pipe.ocr_engine

    # 1. Verify compiled E5b parameters, existing static buckets (no extra 224x416), precision, and preserve_aspect
    assert ocr.strict_gpu is True
    assert ocr.ocr_running_on_gpu is True
    assert ocr.det_limit_side_len == 416
    assert ocr.upscale_max_width == 284
    assert ocr.max_plate_height == 200
    assert ocr._ov_det_adapter is not None and ocr._ov_rec_adapter is not None
    assert ocr._ov_det_adapter.static_buckets == [(1, 3, 192, 352), (1, 3, 352, 352), (1, 3, 416, 416)]
    assert (1, 3, 224, 416) not in ocr._ov_det_adapter.static_buckets
    assert ocr._ov_det_adapter.allow_cpu_fallback is False
    assert ocr._ov_rec_adapter.allow_cpu_fallback is False
    assert "FP32" in ocr._ov_det_adapter._gpu_dev_label()
    assert "FP16" in ocr._ov_rec_adapter._gpu_dev_label()
    assert ocr._det_preprocess_op is not None and ocr._det_preprocess_op.preserve_aspect is True

    # Reset counters after warmup
    ocr.det_gpu_calls = ocr.det_cpu_calls = ocr.det_cpu_fallback_calls = 0
    ocr.rec_gpu_calls = ocr.rec_cpu_calls = ocr.rec_cpu_fallback_calls = 0
    ocr.failed_calls = 0

    # 2. Verify all three Phase F2.1.1 datasets on production AIVisionPipeline.ocr_engine
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    results_summary = {}
    for cond_name, fn, min_exact in [
        ("lowlight", _apply_low_light, 20),
        ("clean", None, 23),
        ("motion_blur", _apply_motion_blur, 20),
    ]:
        exact, raw_exact, edits, chars = 0, 0, 0, 0
        for row in gt_rows:
            orig = cv2.imread(str(ROOT / row["padded_crop_file"]))
            img = fn(orig) if fn is not None else orig
            res = ocr.recognize(img)
            gt = row["ground_truth_text"].strip().upper()
            raw_clean = ocr._clean_plate_text(res.raw_text or "")
            if (res.text or "") == gt:
                exact += 1
            if raw_clean == gt:
                raw_exact += 1
            edits += levenshtein_distance(gt, res.text or "")
            chars += len(gt)
            assert res.used_cpu_fallback is False
            if res.execution_backend != "skipped":
                assert res.execution_backend == "openvino_gpu"
                assert res.preprocessing_metadata.get("orig_crop_hw") == [int(img.shape[0]), int(img.shape[1])]
                for pinfo in res.preprocessing_metadata.get("passes", []):
                    assert (pinfo.get("det_aspect_distortion_pct") or 0.0) <= 0.6, pinfo
        results_summary[cond_name] = {
            "exact": exact,
            "raw_exact": raw_exact,
            "cer": round(edits / max(1, chars), 4),
        }
        assert exact >= min_exact, f"{cond_name} regression: exact={exact}/25 < {min_exact}/25 ({results_summary[cond_name]})"

    stats = ocr.get_execution_stats()
    assert stats["det_gpu_coverage_pct"] == 100.0
    assert stats["rec_gpu_coverage_pct"] == 100.0
    assert stats["det_cpu_fallback_calls"] == 0 and stats["rec_cpu_fallback_calls"] == 0
    assert stats["fallback_used"] is False

    # 3. Verify strict GPU rejects off-bucket inputs loudly & records rejected shape details (no silent CPU fallback!)
    rej_before = len(ocr.rejected_shapes)
    with patch.object(ocr._engine.text_det, "get_preprocess", side_effect=lambda _mx: (lambda im: np.zeros((1, 3, 224, 512), dtype=np.float32))):
        try:
            ocr.recognize(cv2.imread(str(ROOT / gt_rows[9]["padded_crop_file"])))
            raise AssertionError("Expected RuntimeError for off-bucket tensor under strict_gpu=True")
        except RuntimeError as exc:
            assert "strict INTEL_GPU" in str(exc) or "Unsupported DBNet input shape" in str(exc)
    assert len(ocr.rejected_shapes) == rej_before + 1
    last_rej = ocr.rejected_shapes[-1]
    assert last_rej["det_last_input_shape"] == [1, 3, 224, 512]
    assert "Unsupported DBNet input shape" in last_rej["reason"]
    print("E5B_INTEGRATION_SUMMARY:", results_summary, "STATS:", stats)


if __name__ == "__main__":
    test_production_e5b_defaults_and_independent_params()
    print("[PASS] test_production_e5b_defaults_and_independent_params")
    test_gpu_e5b_buckets_aspect_strict_rejection_and_datasets()
    print("[PASS] test_gpu_e5b_buckets_aspect_strict_rejection_and_datasets")
    print("ALL PHASE F2.1.2 E5B INTEGRATION TESTS PASSED!")
