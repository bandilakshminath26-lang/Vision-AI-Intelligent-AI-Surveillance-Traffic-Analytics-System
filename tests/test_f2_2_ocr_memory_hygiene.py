"""Phase F2.2 Tests: ORT-free OpenVINO OCR Initialization, CTC Dictionary Parity, and Fallback Integrity."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import onnxruntime as ort
import rapidocr_onnxruntime
from rapidocr_onnxruntime.ch_ppocr_rec.utils import CTCLabelDecode
from rapidocr_onnxruntime.utils import OrtInferSession

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.exp_phase_e_ocr_baseline_and_eval import GT_JSON  # noqa: E402
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.ocr_engine import (  # noqa: E402
    NumberPlateOCR,
    _extract_onnx_character_list,
    _OpenVINOOCRSessAdapter,
)

EXPECTED_CTC_SHA256 = "7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b"


def _count_live_ort_sessions() -> int:
    gc.collect()
    return sum(1 for obj in gc.get_objects() if isinstance(obj, ort.InferenceSession))


def test_ctc_character_dictionary_exact_parity():
    rec_onnx = Path(rapidocr_onnxruntime.__file__).parent / "models" / "ch_PP-OCRv4_rec_infer.onnx"

    # Ground truth from RapidOCR OrtInferSession + CTCLabelDecode
    ort_sess = OrtInferSession({"model_path": str(rec_onnx), "intra_op_num_threads": 1, "inter_op_num_threads": 1})
    ort_chars = CTCLabelDecode(character=ort_sess.get_character_list()).character
    del ort_sess
    gc.collect()

    assert len(ort_chars) == 6625
    assert hashlib.sha256("\n".join(ort_chars).encode("utf-8")).hexdigest() == EXPECTED_CTC_SHA256

    # Pure ONNX protobuf fallback path (ov_model=None) must produce bit-for-bit identical character list
    pb_base = _extract_onnx_character_list(rec_onnx, ov_model=None)
    assert pb_base is not None
    pb_chars = CTCLabelDecode(character=pb_base).character
    assert pb_chars == ort_chars

    # Production OpenVINO OCR engine path (0 ORT sessions)
    probe = probe_openvino_devices()
    rt = "ov_gpu" if probe["intel_gpu_available"] else "ov_cpu"
    ocr = NumberPlateOCR(ocr_runtime=rt, strict_gpu=(rt == "ov_gpu"))
    ov_chars = ocr._engine.text_rec.postprocess_op.character
    assert len(ov_chars) == 6625
    assert ov_chars == ort_chars
    assert ov_chars[0] == "blank"
    assert ov_chars[-1] == " "
    assert hashlib.sha256("\n".join(ov_chars).encode("utf-8")).hexdigest() == EXPECTED_CTC_SHA256


def test_zero_ort_sessions_under_openvino_paths():
    gc.collect()
    baseline_live = _count_live_ort_sessions()
    assert baseline_live == 0, f"Expected 0 leaked ORT sessions before test, found {baseline_live}"

    probe = probe_openvino_devices()
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    sample_img = cv2.imread(str(ROOT / gt_rows[0]["padded_crop_file"]))
    assert sample_img is not None

    ort_init_calls = []
    orig_ort_init = ort.InferenceSession.__init__

    def _spy_ort_init(self, *args, **kwargs):
        ort_init_calls.append(args[0] if args else kwargs.get("path_or_bytes"))
        return orig_ort_init(self, *args, **kwargs)

    with patch.object(ort.InferenceSession, "__init__", _spy_ort_init):
        # 1. Default fast_mode=True (use_cls=False) on OpenVINO CPU
        ocr_cpu = NumberPlateOCR(ocr_runtime="ov_cpu", fast_mode=True)
        assert len(ort_init_calls) == 0
        assert _count_live_ort_sessions() == 0
        assert ocr_cpu._engine.text_cls is None
        assert ocr_cpu.get_execution_stats()["cls_loaded"] is False
        ocr_cpu.warmup()
        res_cpu = ocr_cpu.recognize(sample_img)
        assert res_cpu.execution_backend == "openvino_cpu"
        assert len(ort_init_calls) == 0
        assert _count_live_ort_sessions() == 0
        del ocr_cpu
        gc.collect()

        # 2. If Intel GPU available, test both fast_mode=True (balanced/realtime) & use_cls=True (accuracy)
        if probe["intel_gpu_available"]:
            ocr_gpu_fast = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
            assert len(ort_init_calls) == 0
            assert _count_live_ort_sessions() == 0
            assert ocr_gpu_fast._engine.text_cls is None
            assert ocr_gpu_fast._ov_cls_adapter is None
            ocr_gpu_fast.warmup()
            res_fast = ocr_gpu_fast.recognize(sample_img)
            assert res_fast.execution_backend == "openvino_gpu"
            assert res_fast.text == "KL34A465"
            assert len(ort_init_calls) == 0
            del ocr_gpu_fast
            gc.collect()

            ocr_gpu_cls = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=False, use_cls=True, strict_gpu=True)
            assert len(ort_init_calls) == 0
            assert _count_live_ort_sessions() == 0
            assert ocr_gpu_cls._engine.text_cls is not None
            assert isinstance(ocr_gpu_cls._ov_cls_adapter, _OpenVINOOCRSessAdapter)
            assert ocr_gpu_cls._ov_cls_adapter.is_running_on_gpu is True
            assert ocr_gpu_cls.get_execution_stats()["cls_loaded"] is True
            ocr_gpu_cls.warmup()
            res_cls = ocr_gpu_cls.recognize(sample_img)
            assert res_cls.execution_backend == "openvino_gpu"
            assert res_cls.text == "KL34A465"
            assert len(ort_init_calls) == 0
            del ocr_gpu_cls
            gc.collect()

        # 3. auto path
        ocr_auto = NumberPlateOCR(ocr_runtime="auto", fast_mode=True)
        assert len(ort_init_calls) == 0
        assert _count_live_ort_sessions() == 0
        del ocr_auto
        gc.collect()

        # 4. strict_gpu=True must fail loudly without constructing ORT when OV unavailable
        try:
            NumberPlateOCR(
                ocr_runtime="ov_gpu",
                strict_gpu=True,
                ov_probe={"openvino_installed": False, "intel_gpu_available": False},
            )
            raise AssertionError("Expected RuntimeError when OpenVINO is unavailable under strict_gpu=True")
        except RuntimeError:
            pass
        assert len(ort_init_calls) == 0


def test_explicit_ort_cpu_and_runtime_fallback_integrity():
    gc.collect()
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    sample_img = cv2.imread(str(ROOT / gt_rows[0]["padded_crop_file"]))

    ort_init_calls = []
    orig_ort_init = ort.InferenceSession.__init__

    def _spy_ort_init(self, *args, **kwargs):
        ort_init_calls.append(args[0] if args else kwargs.get("path_or_bytes"))
        return orig_ort_init(self, *args, **kwargs)

    with patch.object(ort.InferenceSession, "__init__", _spy_ort_init):
        # Explicit ort_cpu allocates exactly 3 ORT sessions (det, cls, rec)
        ocr_ort = NumberPlateOCR(ocr_runtime="ort_cpu")
        assert len(ort_init_calls) == 3
        assert ocr_ort._ov_det_adapter is None
        assert ocr_ort._ov_rec_adapter is None
        assert ocr_ort._ov_cls_adapter is None
        res_ort = ocr_ort.recognize(sample_img)
        assert res_ort.execution_backend == "ort_cpu"
        assert res_ort.text == "KL34A465"
        del ocr_ort
        gc.collect()
        ort_init_calls.clear()

        # Runtime fallback from OpenVINO -> ORT CPU allocates 0 upfront, then exactly 3 (not 6!) on fallback
        probe = probe_openvino_devices()
        rt = "ov_gpu" if probe["intel_gpu_available"] else "ov_cpu"
        ocr_fb = NumberPlateOCR(ocr_runtime=rt, strict_gpu=False)
        assert len(ort_init_calls) == 0
        assert _count_live_ort_sessions() == 0

        ocr_fb._fallback_to_ort_cpu("simulated_runtime_fallback")
        assert len(ort_init_calls) == 3
        assert _count_live_ort_sessions() == 3
        assert ocr_fb._ov_det_adapter is None
        assert ocr_fb._ov_rec_adapter is None
        assert ocr_fb._ov_cls_adapter is None
        assert ocr_fb.ocr_running_on_gpu is False
        assert ocr_fb.fallback_used is True
        res_fb = ocr_fb.recognize(sample_img)
        assert res_fb.execution_backend == "ort_cpu"
        assert res_fb.text == "KL34A465"
        del ocr_fb
        gc.collect()


def test_clean_dataset_parity_zero_ort():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        print("[SKIP] Intel GPU unavailable; skipping GPU clean parity check")
        return

    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
    ocr.warmup()
    assert _count_live_ort_sessions() == 0

    exact = 0
    for row in gt_rows:
        img = cv2.imread(str(ROOT / row["padded_crop_file"]))
        res = ocr.recognize(img)
        if res.text == row["ground_truth_text"].strip().upper():
            exact += 1
        assert res.used_cpu_fallback is False
    assert exact >= 23, f"Expected >=23/25 clean exact match after F2.2, got {exact}/25"
    assert _count_live_ort_sessions() == 0


if __name__ == "__main__":
    test_ctc_character_dictionary_exact_parity()
    print("[PASS] test_ctc_character_dictionary_exact_parity")
    test_zero_ort_sessions_under_openvino_paths()
    print("[PASS] test_zero_ort_sessions_under_openvino_paths")
    test_explicit_ort_cpu_and_runtime_fallback_integrity()
    print("[PASS] test_explicit_ort_cpu_and_runtime_fallback_integrity")
    test_clean_dataset_parity_zero_ort()
    print("[PASS] test_clean_dataset_parity_zero_ort")
    print("ALL PHASE F2.2 OCR MEMORY HYGIENE TESTS PASSED!")
