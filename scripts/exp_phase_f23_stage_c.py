"""Phase F2.3 Stage C: Combined Candidate Benchmark & Selection (Non-Destructive).

Evaluates:
  - C0:        Unmodified production baseline
  - C1:        Primary combined candidate (B1 + B4 + B2b + B3b)
  - C1_repeat: Reproducibility repeat of C1
  - C2:        Optional startup candidate (C1 + B5)
  - C2_repeat: Reproducibility repeat of C2

Plus thermal-stabilized paired A/B checks cleanly comparing C0 vs C1 vs C2.
Zero production files in src/, backend/, frontend/, or tests/ are modified.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import openvino as ov
import psutil
import rapidocr_onnxruntime

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_phase_e_ocr_baseline_and_eval import (  # noqa: E402
    GT_JSON,
    SAMPLE_VID,
    _apply_low_light,
    _apply_motion_blur,
)
from scripts.exp_phase_f23_stage_b import (  # noqa: E402
    _assert_gpu_integrity,
    _eval_ocr_datasets,
    _get_power_info,
    _live_ort_count,
    _mem_snap,
    _model_checksums,
    _reset_ocr_counters,
)
from src import ocr_engine as ocr_mod  # noqa: E402
from src.image_processor import PlateOutputRecord  # noqa: E402
from src.object_tracker import ObjectTracker, associate_plate_to_vehicle  # noqa: E402
from src.ocr_engine import (  # noqa: E402
    NumberPlateOCR,
    OCRResult,
    _OpenVINOOCRSessAdapter,
    _extract_onnx_character_list,
    validate_and_repair_indian_plate,
)
from src.pipeline import AIVisionPipeline, FrameResult  # noqa: E402

STAGE_C_DIR = ROOT / "results" / "metrics" / "phase_f23_stage_c"
STAGE_C_DIR.mkdir(parents=True, exist_ok=True)
EXPECTED_DICT_SHA = "7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b"
EXPECTED_DET_SHA = "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"
EXPECTED_REC_SHA = "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"


def _verify_power_ac(tag: str) -> Dict[str, Any]:
    power = _get_power_info()
    assert power["battery_status"] == 2, f"{tag}: AC power required (BatteryStatus=2), got {power}"
    return power


def _apply_c1_ocr_optimizations(ocr: NumberPlateOCR) -> Dict[str, Any]:
    """Attach isolated B4 + B2b + B3b optimizations to a NumberPlateOCR instance."""
    c1_state: Dict[str, Any] = {
        "blur_calls": 0,
        "gray_reused_for_skew": 0,
        "cand1_constructed_count": 0,
        "cand1_used_count": 0,
        "b4_blur_ms": 0.0,
        "cand_gen_ms": 0.0,
        "b3b_norm_ms": 0.0,
        "track_perf": False,
    }

    # --- C1.4 (B3b): Float32 256-entry LUT DBNet normalization (with float32 math fallback) ---
    op = ocr._det_preprocess_op
    assert op is not None and op.preserve_aspect is True
    inner = op.inner
    mean_f32 = np.asarray(inner.mean, dtype=np.float32).reshape(1, 1, 3)
    std_f32 = np.asarray(inner.std, dtype=np.float32).reshape(1, 1, 3)
    scale_f32 = np.float32(1.0 / 255.0)
    alpha_f32 = (scale_f32 / std_f32).astype(np.float32)
    beta_f32 = (-mean_f32 / std_f32).astype(np.float32)
    uniform_ch = bool(np.allclose(mean_f32, mean_f32[0, 0, 0]) and np.allclose(std_f32, std_f32[0, 0, 0]))
    lut_f32 = ((np.arange(256, dtype=np.float32) * scale_f32 - mean_f32[0, 0, 0]) / std_f32[0, 0, 0]).astype(np.float32)

    def _c1_det_preprocess(img: np.ndarray) -> Optional[np.ndarray]:
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return None
        op.last_input_hw = (int(h), int(w))
        if max(h, w) > op.max_side:
            ratio = float(op.max_side) / float(max(h, w))
            rh = min(op.max_side, max(16, int(round(h * ratio))))
            rw = min(op.max_side, max(16, int(round(w * ratio))))
            resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
        elif h < 16 or w < 16:
            rh = min(op.max_side, max(16, int(h)))
            rw = min(op.max_side, max(16, int(w)))
            resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
        else:
            rh, rw = int(h), int(w)
            resized = img

        in_ar = float(w) / float(max(1, h))
        out_ar = float(rw) / float(max(1, rh))
        op.last_output_hw = (int(rh), int(rw))
        op.last_aspect_distortion_pct = round(abs(out_ar - in_ar) / max(1e-6, in_ar) * 100.0, 3)

        if c1_state["track_perf"]:
            t0 = time.perf_counter()
            norm = lut_f32[resized] if uniform_ch else ((resized.astype(np.float32) * alpha_f32) + beta_f32)
            out = np.ascontiguousarray(norm.transpose((2, 0, 1))[np.newaxis, ...])
            c1_state["b3b_norm_ms"] += (time.perf_counter() - t0) * 1000.0
            return out
        norm = lut_f32[resized] if uniform_ch else ((resized.astype(np.float32) * alpha_f32) + beta_f32)
        return np.ascontiguousarray(norm.transpose((2, 0, 1))[np.newaxis, ...])

    ocr._engine.text_det.get_preprocess = lambda _mx: _c1_det_preprocess

    # --- C1.2 (B4) + C1.3 (B2b): CV_32F blur/luma + safe grayscale reuse + lazy Cand-1 with 256-LUT gamma ---
    gamma_lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)

    def _c1_preprocess_crop_reusing_gray(crop_bgr: np.ndarray, gray_orig: Optional[np.ndarray]) -> Tuple[np.ndarray, List[str]]:
        steps: List[str] = []
        img, scale_step = ocr._resize_to_target_range(crop_bgr)
        if scale_step:
            steps.append(scale_step)
            gray_for_skew = None
        else:
            gray_for_skew = gray_orig
            if gray_orig is not None and ocr.enable_deskew:
                c1_state["gray_reused_for_skew"] += 1

        if ocr.enable_deskew:
            gray = gray_for_skew if gray_for_skew is not None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            angle = ocr._estimate_skew_angle(gray)
            if abs(angle) >= 3.0:
                ch, cw = img.shape[:2]
                mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
                img = cv2.warpAffine(img, mat, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                steps.append(f"deskew_{angle:+.1f}deg")

        if ocr.enable_enhancement:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = ocr._clahe.apply(l_ch)
            img = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
            steps.append("lab_clahe")
            if ocr.enable_unsharp:
                blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.1)
                img = cv2.addWeighted(img, 1.35, blurred, -0.35, 0)
                steps.append("unsharp_mask")

        img = cv2.copyMakeBorder(img, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
        steps.append("replicate_border_18px")
        return img, steps

    def _c1_recognize(crop_bgr: np.ndarray) -> OCRResult:
        if (
            crop_bgr is None
            or crop_bgr.size == 0
            or crop_bgr.shape[0] < ocr.min_plate_height_px
            or crop_bgr.shape[1] < ocr.min_plate_width_px
        ):
            return OCRResult(
                text="", raw_text="", normalized_text="", confidence=0.0,
                status="UNREADABLE", recognition_status="Unreadable", blur_score=0.0,
                is_valid_indian_format=False, validation_reason="skipped_too_small",
                line_count=0, execution_backend="skipped", execution_device="Skipped (Too Small)",
                preprocessing_applied=["skipped_too_small"],
            )

        tb0 = time.perf_counter() if c1_state["track_perf"] else 0.0
        gray_q = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gray_q.setflags(write=False)  # Safe read-only guarantee when reused in skew estimation
        lap = cv2.Laplacian(gray_q, cv2.CV_32F)
        _, stddev = cv2.meanStdDev(lap)
        blur_score = float(stddev[0, 0] ** 2)
        mean_luma = float(cv2.mean(gray_q)[0])
        if c1_state["track_perf"]:
            c1_state["b4_blur_ms"] += (time.perf_counter() - tb0) * 1000.0
        c1_state["blur_calls"] += 1

        if ocr.fast_mode and ocr.min_blur_variance > 0 and blur_score < ocr.min_blur_variance:
            return OCRResult(
                text="", raw_text="", normalized_text="", confidence=0.0,
                status="UNREADABLE", recognition_status="Unreadable", blur_score=blur_score,
                is_valid_indian_format=False, validation_reason="skipped_severely_blurry",
                line_count=0, execution_backend="skipped", execution_device="Skipped (Severely Blurry)",
                preprocessing_applied=["skipped_severely_blurry"],
            )

        tc0 = time.perf_counter() if c1_state["track_perf"] else 0.0
        if ocr.enable_enhancement:
            proc_img, steps = _c1_preprocess_crop_reusing_gray(crop_bgr, gray_q)
            max_candidates = 1 if ocr.single_candidate_only else 2
        else:
            raw_scaled, raw_step = ocr._resize_to_target_range(crop_bgr)
            proc_img, steps = raw_scaled, ([raw_step] if raw_step else ["raw_no_enhancement"])
            max_candidates = 1
        if c1_state["track_perf"]:
            c1_state["cand_gen_ms"] += (time.perf_counter() - tc0) * 1000.0

        def _build_lazy_cand1() -> Tuple[str, np.ndarray, List[str]]:
            c1_state["cand1_constructed_count"] += 1
            t1 = time.perf_counter() if c1_state["track_perf"] else 0.0
            plain_up, plain_scale = ocr._resize_to_target_range(crop_bgr)
            if mean_luma < 85.0:
                lifted = cv2.LUT(plain_up, gamma_lut)
                lifted = cv2.copyMakeBorder(lifted, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                plain_steps = ([plain_scale] if plain_scale else []) + ["dark_gamma_0.72", "border_18px"]
                res_c = ("dark_gamma_retry", lifted, plain_steps)
            else:
                plain_up = cv2.copyMakeBorder(plain_up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                plain_steps = ([plain_scale] if plain_scale else []) + ["border_18px"]
                res_c = ("upscaled_plain", plain_up, plain_steps)
            if c1_state["track_perf"]:
                c1_state["cand_gen_ms"] += (time.perf_counter() - t1) * 1000.0
            return res_c

        runner = ocr._run_rapidocr_candidate
        det_ad_pre, rec_ad_pre = ocr._ov_det_adapter, ocr._ov_rec_adapter
        d0 = (det_ad_pre.gpu_bucket_calls, det_ad_pre.cpu_fallback_calls, det_ad_pre.ov_cpu_calls, det_ad_pre.failed_calls)
        r0 = (rec_ad_pre.gpu_bucket_calls, rec_ad_pre.cpu_fallback_calls, rec_ad_pre.ov_cpu_calls, rec_ad_pre.failed_calls)

        best_score = -1.0
        best_tuple = ("", "", "", 0.0, 0, ["none"], False, False, "empty")
        passes_run = 0
        pass_debug_meta: List[Dict[str, Any]] = []
        orig_crop_hw = [int(crop_bgr.shape[0]), int(crop_bgr.shape[1])]

        for cand_idx in range(max_candidates):
            if cand_idx == 0:
                cand_name = "enhanced" if ocr.enable_enhancement else "raw"
                cand_img, cand_steps = proc_img, steps
            else:
                c1_state["cand1_used_count"] += 1
                cand_name, cand_img, cand_steps = _build_lazy_cand1()

            try:
                raw_txt, conf, n_rows = runner(cand_img)
            except Exception as exc:
                if ocr.strict_gpu and ocr.requested_ocr_runtime == "ov_gpu":
                    ocr.failed_calls += 1
                    raise RuntimeError(f"Intel GPU OCR execution failed under strict INTEL_GPU mode: {exc}") from exc
                raise

            passes_run += 1
            pre_op_ref = ocr._det_preprocess_op
            det_ad_p, rec_ad_p = ocr._ov_det_adapter, ocr._ov_rec_adapter
            pass_debug_meta.append({
                "pass_idx": cand_idx,
                "candidate": cand_name,
                "preprocessed_hw": [int(cand_img.shape[0]), int(cand_img.shape[1])],
                "det_input_hw": list(pre_op_ref.last_output_hw) if pre_op_ref and pre_op_ref.last_output_hw else None,
                "det_aspect_distortion_pct": pre_op_ref.last_aspect_distortion_pct if pre_op_ref else None,
                "det_tensor_shape": list(det_ad_p.last_input_shape) if det_ad_p and det_ad_p.last_input_shape else None,
                "det_bucket_shape": list(det_ad_p.last_bucket_shape) if det_ad_p and det_ad_p.last_bucket_shape else None,
                "rec_tensor_shape": list(rec_ad_p.last_input_shape) if rec_ad_p and rec_ad_p.last_input_shape else None,
                "rec_bucket_shape": list(rec_ad_p.last_bucket_shape) if rec_ad_p and rec_ad_p.last_bucket_shape else None,
            })
            tokens = [t for t in raw_txt.split() if t]
            norm_txt = ocr._extract_best_from_tokens(tokens) if tokens else ocr._clean_plate_text(raw_txt)
            if not norm_txt:
                continue
            final_txt, valid_fmt, syntax_repaired, val_reason = validate_and_repair_indian_plate(norm_txt)
            official_state = ocr_mod.has_valid_indian_prefix(final_txt)
            eff_conf = conf * (0.96 if syntax_repaired else 1.0)
            score = (
                eff_conf
                + (0.12 if valid_fmt else 0.0)
                + (0.08 if official_state else 0.0)
                + (0.04 if ocr.min_chars <= len(final_txt) <= ocr.max_chars else -0.2)
            )
            steps_used = list(cand_steps) + ([val_reason] if syntax_repaired else [])
            if score > best_score:
                best_score = score
                best_tuple = (final_txt, raw_txt, norm_txt, conf, n_rows, steps_used, valid_fmt, syntax_repaired, val_reason)
            if ocr.fast_mode and not syntax_repaired:
                if valid_fmt and official_state and conf >= 0.72 and ocr.min_chars <= len(final_txt) <= ocr.max_chars:
                    break
                if valid_fmt and conf >= ocr.early_exit_conf and ocr.min_chars <= len(final_txt) <= ocr.max_chars:
                    break

        clean_txt, raw_txt, norm_txt, conf, n_rows, used_steps, valid_fmt, syntax_repaired, val_reason = best_tuple
        d1 = (det_ad_pre.gpu_bucket_calls, det_ad_pre.cpu_fallback_calls, det_ad_pre.ov_cpu_calls, det_ad_pre.failed_calls)
        r1 = (rec_ad_pre.gpu_bucket_calls, rec_ad_pre.cpu_fallback_calls, rec_ad_pre.ov_cpu_calls, rec_ad_pre.failed_calls)
        d_gpu, r_gpu = d1[0] - d0[0], r1[0] - r0[0]
        ocr.det_gpu_calls += d_gpu
        ocr.rec_gpu_calls += r_gpu
        exec_backend = "openvino_gpu" if (d_gpu > 0 or r_gpu > 0) else "skipped"
        exec_device = ocr.execution_device_label if exec_backend == "openvino_gpu" else "Skipped"
        ocr.last_execution_backend = exec_backend
        ocr.last_execution_device = exec_device
        prep_meta = {
            "orig_crop_hw": orig_crop_hw,
            "det_limit_side_len": ocr.det_limit_side_len,
            "upscale_max_width": ocr.upscale_max_width,
            "max_plate_height": ocr.max_plate_height,
            "preserve_aspect": bool(ocr._det_preprocess_op.preserve_aspect) if ocr._det_preprocess_op else False,
            "passes": pass_debug_meta,
        }
        if not clean_txt or len(clean_txt) < ocr.min_chars or len(clean_txt) > ocr.max_chars:
            return OCRResult(
                text="", raw_text=raw_txt, normalized_text=norm_txt,
                confidence=0.0 if not clean_txt else conf, status="UNREADABLE",
                recognition_status="Unreadable", blur_score=blur_score,
                is_valid_indian_format=False, syntax_repaired=syntax_repaired,
                validation_reason="length_out_of_range" if clean_txt else val_reason,
                line_count=n_rows, retry_count=max(0, passes_run - 1),
                execution_backend=exec_backend, execution_device=exec_device,
                det_backend="openvino_gpu" if d_gpu else "none",
                rec_backend="openvino_gpu" if r_gpu else "none",
                used_cpu_fallback=False, preprocessing_applied=used_steps,
                preprocessing_metadata=prep_meta, enhanced_crop_bgr=proc_img,
            )
        if conf < ocr.min_confidence:
            return OCRResult(
                text="", raw_text=raw_txt, normalized_text=norm_txt,
                confidence=conf, status="LOW_CONFIDENCE", recognition_status="Uncertain",
                blur_score=blur_score, is_valid_indian_format=valid_fmt,
                syntax_repaired=syntax_repaired, validation_reason="below_min_confidence",
                line_count=n_rows, retry_count=max(0, passes_run - 1),
                execution_backend=exec_backend, execution_device=exec_device,
                det_backend="openvino_gpu" if d_gpu else "none",
                rec_backend="openvino_gpu" if r_gpu else "none",
                used_cpu_fallback=False, preprocessing_applied=used_steps,
                preprocessing_metadata=prep_meta, enhanced_crop_bgr=proc_img,
            )
        rec_status = ocr.classify_recognition_status("OK", valid_fmt, conf, clean_txt)
        return OCRResult(
            text=clean_txt, raw_text=raw_txt, normalized_text=norm_txt,
            confidence=conf, status="OK", recognition_status=rec_status,
            blur_score=blur_score, is_valid_indian_format=valid_fmt,
            syntax_repaired=syntax_repaired, validation_reason=val_reason,
            line_count=n_rows, retry_count=max(0, passes_run - 1),
            execution_backend=exec_backend, execution_device=exec_device,
            det_backend="openvino_gpu" if d_gpu else "none",
            rec_backend="openvino_gpu" if r_gpu else "none",
            used_cpu_fallback=False, preprocessing_applied=used_steps,
            preprocessing_metadata=prep_meta, enhanced_crop_bgr=proc_img,
        )

    ocr.recognize = _c1_recognize  # type: ignore[method-assign]
    return c1_state


def _apply_b5_init_build() -> Tuple[NumberPlateOCR, Dict[str, Any]]:
    """Build NumberPlateOCR using B5: single shared ov.Core() + 1 read_model per ONNX + clone()."""
    b5_meta = {"read_model_calls": 0, "compile_model_calls": 0, "compile_ms": 0.0}

    class _B5SessAdapter(_OpenVINOOCRSessAdapter):
        def __init__(self, onnx_path, device, precision_hint, static_buckets, is_rec, cache_dir, core, allow_cpu_fallback, extract_char_dict=False):
            self.core = core
            self.onnx_path = Path(onnx_path)
            self.device = str(device).upper()
            self.is_rec = is_rec
            self.static_buckets = list(static_buckets or [])
            self.allow_cpu_fallback = bool(allow_cpu_fallback)
            self._infer_lock = threading.Lock()
            self._reqs = {}
            self._cpu_fb_req = None
            self.exec_devices = []
            self.active_precision = "float32"
            self.rec_character_list = None
            self.gpu_bucket_calls = self.cpu_fallback_calls = self.ov_cpu_calls = self.failed_calls = 0
            self.last_call_backend = "uninitialized"
            self.last_call_device = self.device
            self.last_bucket_shape = self.last_input_shape = self.last_rejection_reason = None
            self.bucket_call_counts = {}
            self.rejected_shapes = []

            if cache_dir is not None and self.device.startswith("GPU"):
                cache_dir.mkdir(parents=True, exist_ok=True)
                self.core.set_property({"CACHE_DIR": str(cache_dir)})

            cfg: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
            if self.device.startswith("GPU"):
                cfg["INFERENCE_PRECISION_HINT"] = precision_hint

            base_model = self.core.read_model(str(onnx_path))
            b5_meta["read_model_calls"] += 1
            if self.is_rec or extract_char_dict:
                self.rec_character_list = _extract_onnx_character_list(self.onnx_path, ov_model=base_model)

            if not self.static_buckets:
                tc0 = time.perf_counter()
                compiled = self.core.compile_model(base_model, self.device, cfg)
                b5_meta["compile_ms"] += (time.perf_counter() - tc0) * 1000.0
                b5_meta["compile_model_calls"] += 1
                self._reqs["dynamic"] = compiled.create_infer_request()
                self.exec_devices = [str(d) for d in np.atleast_1d(compiled.get_property("EXECUTION_DEVICES"))]
                self.active_precision = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
            else:
                for idx_b, sh in enumerate(self.static_buckets):
                    m = base_model if idx_b == len(self.static_buckets) - 1 else base_model.clone()
                    m.reshape({m.inputs[0].any_name: list(sh)})
                    tc0 = time.perf_counter()
                    compiled = self.core.compile_model(m, self.device, cfg)
                    b5_meta["compile_ms"] += (time.perf_counter() - tc0) * 1000.0
                    b5_meta["compile_model_calls"] += 1
                    self._reqs[tuple(sh)] = compiled.create_infer_request()
                    for d in [str(x) for x in np.atleast_1d(compiled.get_property("EXECUTION_DEVICES"))]:
                        if d not in self.exec_devices:
                            self.exec_devices.append(d)
                    self.active_precision = str(compiled.get_property("INFERENCE_PRECISION_HINT"))

    shared_core = ov.Core()
    avail = list(shared_core.available_devices)
    gpu_devs = [d for d in avail if str(d).upper().startswith("GPU")]
    probe = {
        "openvino_installed": True,
        "intel_gpu_available": bool(gpu_devs),
        "available_devices": avail,
        "intel_gpu_name": str(shared_core.get_property(gpu_devs[0], "FULL_DEVICE_NAME")) if gpu_devs else None,
    }
    orig_cls = ocr_mod._OpenVINOOCRSessAdapter
    orig_core = ov.Core
    ocr_mod._OpenVINOOCRSessAdapter = _B5SessAdapter  # type: ignore[misc]
    ov.Core = lambda *a, **kw: shared_core  # type: ignore[misc]
    try:
        ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True, ov_probe=probe)
    finally:
        ocr_mod._OpenVINOOCRSessAdapter = orig_cls  # type: ignore[misc]
        ov.Core = orig_core  # type: ignore[misc]
    b5_meta["compile_ms"] = round(b5_meta["compile_ms"], 2)
    b5_meta["det_exec_devices"] = ocr._ov_det_adapter.exec_devices
    b5_meta["rec_exec_devices"] = ocr._ov_rec_adapter.exec_devices
    b5_meta["det_precision"] = ocr._ov_det_adapter.active_precision
    b5_meta["rec_precision"] = ocr._ov_rec_adapter.active_precision
    return ocr, b5_meta


def _measure_ocr_substages(ocr: NumberPlateOCR, is_combined: bool, c1_state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Run one sub-stage-instrumented pass over the 75 crops to decompose stage timings cleanly."""
    st = defaultdict(float)
    cnt = defaultdict(int)
    det_ad = ocr._ov_det_adapter
    rec_ad = ocr._ov_rec_adapter
    orig_det = det_ad.__call__
    orig_rec = rec_ad.__call__
    orig_ctc_op = ocr._engine.text_rec.postprocess_op
    orig_ctc = orig_ctc_op.__call__

    def _det_w(x):
        t0 = time.perf_counter()
        try:
            return orig_det(x)
        finally:
            st["dbnet_infer_ms"] += (time.perf_counter() - t0) * 1000.0
            cnt["dbnet_calls"] += 1

    def _rec_w(x):
        t0 = time.perf_counter()
        try:
            return orig_rec(x)
        finally:
            st["crnn_infer_ms"] += (time.perf_counter() - t0) * 1000.0
            cnt["crnn_calls"] += 1

    def _ctc_w(preds, return_word_box=False, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_ctc(preds, return_word_box, **kwargs)
        finally:
            st["ctc_decode_ms"] += (time.perf_counter() - t0) * 1000.0
            cnt["ctc_calls"] += 1

    if is_combined and c1_state is not None:
        c1_state["track_perf"] = True
        c1_state["b4_blur_ms"] = 0.0
        c1_state["cand_gen_ms"] = 0.0
        c1_state["b3b_norm_ms"] = 0.0
    else:
        orig_blur_fn = cv2.Laplacian
        orig_prep_crop = ocr.preprocess_crop
        orig_det_norm = ocr._det_preprocess_op.inner.normalize

        def _prep_crop_w(crop_bgr):
            t0 = time.perf_counter()
            try:
                return orig_prep_crop(crop_bgr)
            finally:
                st["cand0_prep_ms"] += (time.perf_counter() - t0) * 1000.0

        def _norm_w(img):
            t0 = time.perf_counter()
            try:
                return orig_det_norm(img)
            finally:
                st["det_norm_ms"] += (time.perf_counter() - t0) * 1000.0

        ocr.preprocess_crop = _prep_crop_w  # type: ignore[method-assign]
        ocr._det_preprocess_op.inner.normalize = _norm_w  # type: ignore[method-assign]

    ocr._engine.text_det.infer = _det_w
    ocr._engine.text_rec.session = _rec_w
    ocr._engine.text_rec.postprocess_op = _ctc_w

    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    all_imgs = []
    for fn in (_apply_low_light, None, _apply_motion_blur):
        for r in gt_rows:
            orig = cv2.imread(str(ROOT / r["padded_crop_file"]))
            all_imgs.append(fn(orig) if fn is not None else orig)

    t_all0 = time.perf_counter()
    for im in all_imgs:
        ocr.recognize(im)
    tot_ms = (time.perf_counter() - t_all0) * 1000.0

    # Restore cleanly
    ocr._engine.text_det.infer = det_ad
    ocr._engine.text_rec.session = rec_ad
    ocr._engine.text_rec.postprocess_op = orig_ctc_op
    if is_combined and c1_state is not None:
        c1_state["track_perf"] = False
        return {
            "total_75_ms": round(tot_ms, 2),
            "blur_luma_ms": round(c1_state["b4_blur_ms"], 2),
            "candidate_gen_ms": round(c1_state["cand_gen_ms"], 2),
            "det_norm_ms": round(c1_state["b3b_norm_ms"], 2),
            "dbnet_infer_ms": round(st["dbnet_infer_ms"], 2),
            "crnn_infer_ms": round(st["crnn_infer_ms"], 2),
            "ctc_decode_ms": round(st["ctc_decode_ms"], 2),
            "cand1_constructed_count": c1_state["cand1_constructed_count"],
            "cand1_used_count": c1_state["cand1_used_count"],
            "gray_reused_for_skew": c1_state["gray_reused_for_skew"],
        }
    else:
        ocr.preprocess_crop = orig_prep_crop  # type: ignore[method-assign]
        ocr._det_preprocess_op.inner.normalize = orig_det_norm  # type: ignore[method-assign]
        # Measure standalone blur+luma on same 75 crops cleanly without altering CV_64F math
        tb = time.perf_counter()
        for im in all_imgs:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            _ = float(cv2.Laplacian(g, cv2.CV_64F).var())
            _ = float(np.mean(g))
        blur_ms = (time.perf_counter() - tb) * 1000.0
        return {
            "total_75_ms": round(tot_ms, 2),
            "blur_luma_ms": round(blur_ms, 2),
            "candidate_gen_ms": round(st["cand0_prep_ms"], 2),
            "det_norm_ms": round(st["det_norm_ms"], 2),
            "dbnet_infer_ms": round(st["dbnet_infer_ms"], 2),
            "crnn_infer_ms": round(st["crnn_infer_ms"], 2),
            "ctc_decode_ms": round(st["ctc_decode_ms"], 2),
        }


def _verify_c1_gates(ocr: NumberPlateOCR, is_combined: bool) -> Dict[str, Any]:
    """Run all Section 6 component-level verification gates inside C1/C2."""
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    # Gate B4: Exact blur classification agreement vs CV_64F across 75 crops
    agree = fp = fn_err = 0
    for fn in (None, _apply_low_light, _apply_motion_blur):
        for r in gt_rows:
            orig = cv2.imread(str(ROOT / r["padded_crop_file"]))
            im = fn(orig) if fn is not None else orig
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            b64 = float(cv2.Laplacian(g, cv2.CV_64F).var())
            lap = cv2.Laplacian(g, cv2.CV_32F)
            _, sd = cv2.meanStdDev(lap)
            b32 = float(sd[0, 0] ** 2)
            if (b64 < 6.0) == (b32 < 6.0):
                agree += 1
            elif b32 < 6.0:
                fp += 1
            else:
                fn_err += 1
    assert agree == 75 and fp == 0 and fn_err == 0, f"B4 blur gate failed: {agree}/75, fp={fp}, fn={fn_err}"

    # Gate B2b: Exact 256-entry 3-channel LUT gamma equality
    arr = np.repeat(np.arange(256, dtype=np.uint8).reshape(1, 256, 1), 3, axis=2)
    orig_g = np.clip(np.power(arr.astype(np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
    lut_g = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
    max_g_diff = int(np.max(np.abs(cv2.LUT(arr, lut_g).astype(np.int32) - orig_g.astype(np.int32))))
    assert max_g_diff == 0, f"B2b gamma LUT diff {max_g_diff} != 0"

    # Gate B3b: Exact tensor equality & shape/dtype check across 25 clean crops
    op = ocr._det_preprocess_op
    inner = op.inner
    max_t_diff = 0.0
    if is_combined:
        fn_pre = ocr._engine.text_det.get_preprocess(960)
        for r in gt_rows:
            im = cv2.imread(str(ROOT / r["padded_crop_file"]))
            sc, _ = ocr._resize_to_target_range(im)
            cand = fn_pre(sc)
            ref = np.expand_dims(inner.permute(inner.normalize(op.inner.resize(sc) if False else cv2.resize(sc, (cand.shape[3], cand.shape[2]), interpolation=cv2.INTER_AREA) if sc.shape[:2] != (cand.shape[2], cand.shape[3]) else sc)), axis=0).astype(np.float32)
            assert cand.shape == ref.shape and cand.dtype == np.float32
            max_t_diff = max(max_t_diff, float(np.max(np.abs(cand - ref))))
        assert max_t_diff == 0.0, f"B3b tensor diff {max_t_diff} != 0.0"

    return {
        "b4_blur_agreement": f"{agree}/75",
        "b4_fp": fp,
        "b4_fn": fn_err,
        "b2b_gamma_max_diff": max_g_diff,
        "b3b_tensor_max_diff": max_t_diff,
    }


def _patch_pipeline_b1(pipe: AIVisionPipeline) -> Dict[str, Any]:
    """Apply B1 unreadable-track negative cache handling + explicit changed-crop gate support."""
    counters = {
        "ocr_attempts": 0,
        "actual_ocr_executions": 0,
        "positive_cache_hits": 0,
        "negative_cache_hits": 0,
        "retry_count": 0,
        "per_track_pos_hits": {},
        "per_track_neg_hits": {},
    }

    def _b1_process_frame(
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        track: bool = False,
        run_full_frame_plate_fallback: Optional[bool] = None,
    ) -> FrameResult:
        t0 = time.perf_counter()
        ocr_calls_made = 0
        h_orig, w_orig = frame_bgr.shape[:2]
        infer_frame = frame_bgr
        inv_scale = 1.0
        if pipe.max_infer_dim > 0 and max(h_orig, w_orig) > pipe.max_infer_dim:
            sc = pipe.max_infer_dim / float(max(h_orig, w_orig))
            inv_scale = 1.0 / sc
            infer_frame = cv2.resize(
                frame_bgr,
                (max(2, int(round(w_orig * sc))), max(2, int(round(h_orig * sc)))),
                interpolation=cv2.INTER_AREA,
            )

        t_obj0 = time.perf_counter()
        objects = (
            pipe.tracker.update(pipe.object_detector, infer_frame, frame_idx=frame_idx)
            if track
            else pipe.object_detector.detect(infer_frame)
        )
        obj_det_ms = (time.perf_counter() - t_obj0) * 1000.0

        t_pl0 = time.perf_counter()
        vehicles = [(idx, obj) for idx, obj in enumerate(objects) if obj.is_vehicle]
        vehicles_sorted = sorted(vehicles, key=lambda item: item[1].area, reverse=True)
        eligible_entries = []
        skipped_rois = 0
        for veh_idx, veh in vehicles_sorted:
            vw = max(0.0, veh.bbox_xyxy[2] - veh.bbox_xyxy[0])
            vh = max(0.0, veh.bbox_xyxy[3] - veh.bbox_xyxy[1])
            if min(vw, vh) < pipe.min_veh_px or len(eligible_entries) >= pipe.max_roi_vehicles:
                skipped_rois += 1
                continue
            eligible_entries.append((veh_idx, veh.bbox_xyxy, veh.track_id))

        raw_plates = pipe.plate_detector.detect_in_vehicle_rois_batched(
            infer_frame, eligible_entries, include_crops=False, min_veh_px=pipe.min_veh_px
        )
        has_any = bool(raw_plates)
        should_ff = (not has_any) if pipe.full_frame_policy == "if_no_plates" else (pipe.full_frame_policy == "always")
        if should_ff:
            ff_imgsz = 640 if not pipe.plate_detector._is_static_batch else pipe.plate_detector.imgsz
            ff_conf = max(0.16, pipe.plate_detector.conf_threshold * 0.75) if not has_any else None
            raw_plates.extend(pipe.plate_detector.detect(infer_frame, conf=ff_conf, imgsz=ff_imgsz, include_crops=False))
        plates = pipe._deduplicate_plates(raw_plates, iou_thresh=0.45)
        if inv_scale != 1.0:
            for obj in objects:
                x1, y1, x2, y2 = obj.bbox_xyxy
                obj.bbox_xyxy = (x1 * inv_scale, y1 * inv_scale, x2 * inv_scale, y2 * inv_scale)
            for p in plates:
                px1, py1, px2, py2 = p.bbox_xyxy
                p.bbox_xyxy = (px1 * inv_scale, py1 * inv_scale, px2 * inv_scale, py2 * inv_scale)
                p.crop_bgr = pipe.plate_detector.crop_plate(frame_bgr, p.bbox_xyxy)
        plate_det_ms = (time.perf_counter() - t_pl0) * 1000.0

        t_ocr0 = time.perf_counter()
        ocr_cache_hits = 0
        ocr_retries = 0
        plate_records: List[PlateOutputRecord] = []
        for plate in plates:
            assoc = associate_plate_to_vehicle(plate.bbox_xyxy, vehicles, min_containment=0.65)
            if assoc is not None:
                plate.vehicle_index = assoc.vehicle_index
                plate.vehicle_track_id = assoc.vehicle_track_id
            else:
                plate.vehicle_index = None
                plate.vehicle_track_id = None

            veh_class = objects[plate.vehicle_index].class_name if plate.vehicle_index is not None else "unknown"
            veh_orig_bbox = objects[plate.vehicle_index].bbox_xyxy if plate.vehicle_index is not None else None
            crop = plate.crop_bgr
            if crop is None or crop.size == 0:
                crop = pipe.plate_detector.crop_plate(frame_bgr, plate.bbox_xyxy)
                plate.crop_bgr = crop

            counters["ocr_attempts"] += 1
            if track and plate.vehicle_track_id is not None and not pipe.tracker.should_run_ocr(
                plate.vehicle_track_id, frame_idx, crop_bgr=crop
            ):
                cached = pipe.tracker.get_track_state(plate.vehicle_track_id)
                tid_s = str(plate.vehicle_track_id)
                if cached and cached.best_text:
                    rec_status = cached.best_status if cached.best_status in ("Confirmed", "Uncertain") else "Uncertain"
                    internal_status = "OK" if rec_status == "Confirmed" else "LOW_CONFIDENCE"
                    if cached.best_status == "Confirmed":
                        cached.last_plate_bbox = plate.bbox_xyxy
                        cached.last_plate_det_frame = frame_idx
                        if veh_orig_bbox is not None:
                            cached.last_vehicle_bbox = veh_orig_bbox
                    ocr_res = OCRResult(
                        text=cached.best_text,
                        raw_text=cached.best_text,
                        normalized_text=cached.best_text,
                        confidence=cached.best_confidence,
                        status=internal_status,
                        recognition_status=rec_status,
                        is_valid_indian_format=(rec_status == "Confirmed"),
                        validation_reason="track_cache_reuse",
                        preprocessing_applied=["track_cache_reuse"],
                    )
                    ocr_cache_hits += 1
                    counters["positive_cache_hits"] += 1
                    counters["per_track_pos_hits"][tid_s] = counters["per_track_pos_hits"].get(tid_s, 0) + 1
                    plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))
                    continue
                elif cached is not None and cached.ocr_calls > 0:
                    ocr_res = OCRResult(
                        text="",
                        raw_text="",
                        normalized_text="",
                        confidence=0.0,
                        status="UNREADABLE",
                        recognition_status="Unreadable",
                        is_valid_indian_format=False,
                        validation_reason="track_negative_cache_reuse",
                        execution_backend="cached",
                        execution_device="Track Negative Cache",
                        preprocessing_applied=["track_negative_cache_reuse"],
                    )
                    ocr_cache_hits += 1
                    counters["negative_cache_hits"] += 1
                    counters["per_track_neg_hits"][tid_s] = counters["per_track_neg_hits"].get(tid_s, 0) + 1
                    plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))
                    continue

            ocr_res = pipe.ocr_engine.recognize(crop)
            counters["actual_ocr_executions"] += 1
            ocr_calls_made += 1
            ocr_retries += int(getattr(ocr_res, "retry_count", 0))
            if track and plate.vehicle_track_id is not None:
                state = pipe.tracker.record_ocr_result(
                    track_id=plate.vehicle_track_id,
                    vehicle_class=veh_class,
                    text=ocr_res.text,
                    confidence=ocr_res.confidence,
                    frame_idx=frame_idx,
                    plate_bbox=plate.bbox_xyxy,
                    recognition_status=ocr_res.recognition_status,
                    vehicle_bbox=veh_orig_bbox,
                    crop_bgr=crop,
                )
                if state and state.best_text and not ocr_res.text:
                    carry_status = state.best_status if state.best_status in ("Confirmed", "Uncertain") else "Uncertain"
                    ocr_res = OCRResult(
                        text=state.best_text,
                        raw_text=state.best_text,
                        normalized_text=state.best_text,
                        confidence=state.best_confidence,
                        status="OK" if carry_status == "Confirmed" else "LOW_CONFIDENCE",
                        recognition_status=carry_status,
                        is_valid_indian_format=(carry_status == "Confirmed"),
                        validation_reason="temporal_vote_carryover",
                        preprocessing_applied=["temporal_vote_carryover"],
                    )
            plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))

        ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0
        counters["retry_count"] += ocr_retries
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(
            frame_idx=frame_idx, objects=objects, plates=plate_records, latency_ms=latency_ms,
            fps=1000.0 / max(latency_ms, 1e-6), ocr_calls_made=ocr_calls_made,
            obj_det_ms=obj_det_ms, plate_det_ms=plate_det_ms, ocr_ms=ocr_ms,
            roi_vehicles_inspected=len(eligible_entries), roi_vehicles_skipped=skipped_rois,
            ocr_cache_hits=ocr_cache_hits, ocr_retries=ocr_retries,
        )

    pipe.process_frame = _b1_process_frame  # type: ignore[method-assign]
    return counters


def _verify_b1_changed_crop_retrigger(ocr: NumberPlateOCR) -> bool:
    """Confirm empty negative-cached track skips identical frame+1 crop yet retriggers when crop clears/grows."""
    trk = ObjectTracker(tracker_type="bytetrack", ocr_interval=6)
    blurry = np.full((24, 56, 3), 80, dtype=np.uint8)
    trk.record_ocr_result(
        track_id=99, vehicle_class="car", text="", confidence=0.0,
        frame_idx=0, plate_bbox=(10.0, 10.0, 66.0, 34.0),
        recognition_status="Unreadable", crop_bgr=blurry,
    )
    # Immediately next frame: unchanged unreadable crop MUST be skipped cleanly (False)
    skip_immediately = trk.should_run_ocr(99, frame_idx=1, crop_bgr=blurry)
    assert skip_immediately is False
    st = trk.get_track_state(99)
    assert st is not None and st.ocr_calls == 1 and st.best_text == ""

    # Frame 3 with a much larger & sharper readable plate crop MUST re-trigger OCR cleanly (True)
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    clear_crop = cv2.imread(str(ROOT / gt_rows[0]["padded_crop_file"]))
    retrigger = trk.should_run_ocr(99, frame_idx=3, crop_bgr=clear_crop)
    assert retrigger is True
    res = ocr.recognize(clear_crop)
    assert res.text == "KL34A465"
    return True


def run_candidate(config_tag: str) -> Dict[str, Any]:
    """Execute one complete isolated Stage C run (C0, C1, C1_repeat, C2, C2_repeat)."""
    power = _verify_power_ac(config_tag)
    checksums = _model_checksums()
    assert checksums["det_onnx_sha256"] == EXPECTED_DET_SHA
    assert checksums["rec_onnx_sha256"] == EXPECTED_REC_SHA

    is_combined = config_tag.startswith("C1") or config_tag.startswith("C2")
    use_b5 = config_tag.startswith("C2")

    proc = psutil.Process()
    gc.collect()
    mem_base = _mem_snap(proc)

    # Track read_model / compile_model counts during OCR initialization
    init_trace = {"read_model_calls": 0, "compile_model_calls": 0, "compile_ms": 0.0}
    orig_read = ov.Core.read_model
    orig_compile = ov.Core.compile_model
    b5_meta: Dict[str, Any] = {}

    if not use_b5:
        def _tr_read(self, *args, **kwargs):
            init_trace["read_model_calls"] += 1
            return orig_read(self, *args, **kwargs)

        def _tr_compile(self, *args, **kwargs):
            t_c = time.perf_counter()
            try:
                return orig_compile(self, *args, **kwargs)
            finally:
                init_trace["compile_ms"] += (time.perf_counter() - t_c) * 1000.0
                init_trace["compile_model_calls"] += 1

        ov.Core.read_model = _tr_read  # type: ignore[method-assign]
        ov.Core.compile_model = _tr_compile  # type: ignore[method-assign]

    try:
        t0 = time.perf_counter()
        if use_b5:
            ocr, b5_meta = _apply_b5_init_build()
            init_trace["read_model_calls"] = b5_meta["read_model_calls"]
            init_trace["compile_model_calls"] = b5_meta["compile_model_calls"]
            init_trace["compile_ms"] = b5_meta["compile_ms"]
        else:
            ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
        init_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        ov.Core.read_model = orig_read  # type: ignore[method-assign]
        ov.Core.compile_model = orig_compile  # type: ignore[method-assign]

    c1_state: Optional[Dict[str, Any]] = _apply_c1_ocr_optimizations(ocr) if is_combined else None

    mem_post_init = _mem_snap(proc)
    ort_count_ocr = _live_ort_count()
    assert ort_count_ocr == 0, f"{config_tag}: live ORT sessions {ort_count_ocr} != 0"
    chars = list(ocr._engine.text_rec.postprocess_op.character)
    assert len(chars) == 6625
    dict_sha = hashlib.sha256("\n".join(chars).encode("utf-8")).hexdigest()
    assert dict_sha == EXPECTED_DICT_SHA

    tw0 = time.perf_counter()
    ocr.warmup()
    warmup_ms = round((time.perf_counter() - tw0) * 1000.0, 2)
    mem_post_warmup = _mem_snap(proc)

    # Uninstrumented clean E2E OCR accuracy + latency over 25x3 datasets
    _reset_ocr_counters(ocr)
    if c1_state is not None:
        c1_state["cand1_constructed_count"] = 0
        c1_state["cand1_used_count"] = 0
        c1_state["gray_reused_for_skew"] = 0
    eval_res = _eval_ocr_datasets(ocr, return_per_sample=True)
    ocr_stats = ocr.get_execution_stats()
    _assert_gpu_integrity(ocr_stats, config_tag)
    assert ocr_stats["rejected_shapes_count"] == 0, f"{config_tag}: rejected_shapes {ocr_stats['rejected_shapes']}"
    mem_end_ocr = _mem_snap(proc)

    # Sub-stage breakdown + component gates
    substages = _measure_ocr_substages(ocr, is_combined=is_combined, c1_state=c1_state)
    gates = _verify_c1_gates(ocr, is_combined=is_combined)
    b1_retrigger_ok = _verify_b1_changed_crop_retrigger(ocr)

    del ocr
    gc.collect()
    mem_post_del_ocr = _mem_snap(proc)

    # Video pipeline run (75-frame multi_vehicle_indian_street_gt.mp4)
    _verify_power_ac(f"{config_tag}_video")
    if use_b5:
        pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
        # Re-init pipe.ocr_engine with B5 startup + C1 runtime
        b5_pipe_ocr, _ = _apply_b5_init_build()
        _apply_c1_ocr_optimizations(b5_pipe_ocr)
        pipe.ocr_engine = b5_pipe_ocr
    else:
        pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
        if is_combined:
            _apply_c1_ocr_optimizations(pipe.ocr_engine)
    pipe.warmup()

    vid_counters: Dict[str, Any] = {
        "ocr_attempts": 0, "actual_ocr_executions": 0, "positive_cache_hits": 0,
        "negative_cache_hits": 0, "retry_count": 0, "per_track_pos_hits": {}, "per_track_neg_hits": {},
    }
    if is_combined:
        vid_counters = _patch_pipeline_b1(pipe)
    else:
        orig_pf = pipe.process_frame
        orig_should = pipe.tracker.should_run_ocr
        orig_rec = pipe.ocr_engine.recognize

        def _c0_pf(*a, **kw):
            fr = orig_pf(*a, **kw)
            vid_counters["retry_count"] += int(fr.ocr_retries)
            return fr

        def _c0_should(track_id, frame_idx, crop_bgr=None):
            vid_counters["ocr_attempts"] += 1
            res = orig_should(track_id, frame_idx, crop_bgr=crop_bgr)
            if not res and track_id is not None:
                st = pipe.tracker.get_track_state(track_id)
                tid_s = str(track_id)
                if st and st.best_text:
                    vid_counters["positive_cache_hits"] += 1
                    vid_counters["per_track_pos_hits"][tid_s] = vid_counters["per_track_pos_hits"].get(tid_s, 0) + 1
                elif st is not None:
                    vid_counters["negative_cache_hits"] += 1
                    vid_counters["per_track_neg_hits"][tid_s] = vid_counters["per_track_neg_hits"].get(tid_s, 0) + 1
            return res

        def _c0_rec(crop):
            vid_counters["actual_ocr_executions"] += 1
            return orig_rec(crop)

        pipe.process_frame = _c0_pf  # type: ignore[method-assign]
        pipe.tracker.should_run_ocr = _c0_should  # type: ignore[method-assign]
        pipe.ocr_engine.recognize = _c0_rec  # type: ignore[method-assign]

    _reset_ocr_counters(pipe.ocr_engine)
    with tempfile.TemporaryDirectory() as td:
        vid_res = pipe.process_video(SAMPLE_VID, Path(td) / f"{config_tag}.mp4", frame_stride=1)

    v_stats = pipe.ocr_engine.get_execution_stats()
    _assert_gpu_integrity(v_stats, f"{config_tag}_video")
    assert v_stats["rejected_shapes_count"] == 0
    assert _live_ort_count() == 0
    mem_end_video = _mem_snap(proc)

    per_track = {}
    for tid, st in pipe.tracker.track_plate_cache.items():
        tid_s = str(tid)
        per_track[tid_s] = {
            "vehicle_class": st.vehicle_class,
            "best_text": st.best_text,
            "best_status": st.best_status,
            "best_confidence": round(st.best_confidence, 4),
            "ocr_calls": st.ocr_calls,
            "pos_cache_hits": vid_counters["per_track_pos_hits"].get(tid_s, 0),
            "neg_cache_hits": vid_counters["per_track_neg_hits"].get(tid_s, 0),
            "locked": st.locked,
        }

    actual_skips = (
        vid_counters["positive_cache_hits"] + vid_counters["negative_cache_hits"]
        if is_combined
        else vid_counters["positive_cache_hits"]
    )
    return {
        "config": config_tag,
        "power": power,
        "model_checksums": checksums,
        "ctc_dict_len": len(chars),
        "ctc_dict_sha256": dict_sha,
        "ort_sessions_live": 0,
        "init": {
            "init_ms": init_ms,
            "warmup_ms": warmup_ms,
            "read_model_calls": init_trace["read_model_calls"],
            "compile_model_calls": init_trace["compile_model_calls"],
            "compile_ms": round(init_trace["compile_ms"], 2),
            "det_exec_devices": b5_meta.get("det_exec_devices", ["GPU.0"]),
            "rec_exec_devices": b5_meta.get("rec_exec_devices", ["GPU.0"]),
            "det_precision": b5_meta.get("det_precision", "f32"),
            "rec_precision": b5_meta.get("rec_precision", "f16"),
        },
        "memory": {
            "baseline": mem_base,
            "post_init": mem_post_init,
            "post_warmup": mem_post_warmup,
            "end_ocr": mem_end_ocr,
            "post_del_ocr": mem_post_del_ocr,
            "end_video": mem_end_video,
        },
        "ocr_datasets": eval_res["datasets"],
        "ocr_per_sample": eval_res["per_sample"],
        "ocr_substages_75crops": substages,
        "ocr_gpu_integrity": {
            "det_gpu_calls": ocr_stats["det_gpu_calls"],
            "det_cpu_calls": ocr_stats["det_cpu_calls"],
            "det_cpu_fallback_calls": ocr_stats["det_cpu_fallback_calls"],
            "det_gpu_coverage_pct": ocr_stats["det_gpu_coverage_pct"],
            "rec_gpu_calls": ocr_stats["rec_gpu_calls"],
            "rec_cpu_calls": ocr_stats["rec_cpu_calls"],
            "rec_cpu_fallback_calls": ocr_stats["rec_cpu_fallback_calls"],
            "rec_gpu_coverage_pct": ocr_stats["rec_gpu_coverage_pct"],
            "ort_cpu_calls": ocr_stats["ort_cpu_calls"],
            "rejected_shapes_count": ocr_stats["rejected_shapes_count"],
            "det_bucket_counts": ocr_stats["det_bucket_counts"],
            "rec_bucket_counts": ocr_stats["rec_bucket_counts"],
        },
        "component_gates": {**gates, "b1_changed_crop_retrigger_ok": b1_retrigger_ok},
        "video": {
            "total_elapsed_sec": round(vid_res.total_elapsed_sec, 2),
            "processing_fps": round(vid_res.processing_fps, 2),
            "mean_frame_latency_ms": round(vid_res.mean_frame_latency_ms, 2),
            "mean_obj_det_ms": round(vid_res.mean_obj_det_ms, 2),
            "mean_plate_det_ms": round(vid_res.mean_plate_det_ms, 2),
            "mean_ocr_ms": round(vid_res.mean_ocr_ms, 2),
            "ocr_attempts": vid_counters["ocr_attempts"],
            "actual_ocr_executions": vid_res.total_ocr_calls,
            "det_gpu_calls": v_stats["det_gpu_calls"],
            "rec_gpu_calls": v_stats["rec_gpu_calls"],
            "det_gpu_coverage_pct": v_stats["det_gpu_coverage_pct"],
            "rec_gpu_coverage_pct": v_stats["rec_gpu_coverage_pct"],
            "cpu_fallbacks": v_stats["det_cpu_fallback_calls"] + v_stats["rec_cpu_fallback_calls"],
            "rejected_shapes_count": v_stats["rejected_shapes_count"],
            "positive_cache_hits": vid_counters["positive_cache_hits"],
            "negative_cache_hits": vid_counters["negative_cache_hits"] if is_combined else 0,
            "ignored_negative_decisions": 0 if is_combined else vid_counters["negative_cache_hits"],
            "repeated_ocr_calls_avoided": actual_skips,
            "retry_count": vid_counters["retry_count"],
            "recognized_tracks": {str(k): v["plate_text"] for k, v in vid_res.recognized_plates.items()},
            "per_track": per_track,
        },
    }


def run_paired_steady_state() -> Dict[str, Any]:
    """Run thermal-stabilized alternating paired A/B checks for C0 vs C1 (OCR 75 crops + video) and C1 vs C2 (init)."""
    power = _verify_power_ac("StageC_paired")

    # 1. OCR 75-crop paired alternating rounds (C0 <-> C1) in settled steady state
    ocr_c0 = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
    ocr_c0.warmup()
    ocr_c1 = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
    _apply_c1_ocr_optimizations(ocr_c1)
    ocr_c1.warmup()

    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    all_75 = []
    for fn in (_apply_low_light, None, _apply_motion_blur):
        for r in gt_rows:
            orig = cv2.imread(str(ROOT / r["padded_crop_file"]))
            all_75.append(fn(orig) if fn is not None else orig)

    # Settle thermal state briefly
    for im in all_75[:15]:
        ocr_c0.recognize(im)

    c0_rounds, c1_rounds = [], []
    for _ in range(4):
        t0 = time.perf_counter()
        for im in all_75:
            ocr_c0.recognize(im)
        c0_rounds.append(round((time.perf_counter() - t0) * 1000.0, 2))

        t0 = time.perf_counter()
        for im in all_75:
            ocr_c1.recognize(im)
        c1_rounds.append(round((time.perf_counter() - t0) * 1000.0, 2))

    del ocr_c0, ocr_c1
    gc.collect()

    # 2. Video paired alternating rounds (C0 vs C1) on single settled pipeline
    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe.warmup()
    orig_pf = pipe.process_frame
    orig_rec = pipe.ocr_engine.recognize
    orig_get_pre = pipe.ocr_engine._engine.text_det.get_preprocess
    c0_v, c1_v = [], []
    for r_idx in range(2):
        # C0 pass
        pipe.process_frame = orig_pf
        pipe.ocr_engine.recognize = orig_rec
        pipe.ocr_engine._engine.text_det.get_preprocess = orig_get_pre
        with tempfile.TemporaryDirectory() as td:
            vr = pipe.process_video(SAMPLE_VID, Path(td) / f"pc0_{r_idx}.mp4", frame_stride=1)
        c0_v.append({"fps": round(vr.processing_fps, 2), "frame_ms": round(vr.mean_frame_latency_ms, 2), "ocr_ms": round(vr.mean_ocr_ms, 2), "ocr_calls": vr.total_ocr_calls})

        # C1 pass
        _apply_c1_ocr_optimizations(pipe.ocr_engine)
        _patch_pipeline_b1(pipe)
        with tempfile.TemporaryDirectory() as td:
            vr = pipe.process_video(SAMPLE_VID, Path(td) / f"pc1_{r_idx}.mp4", frame_stride=1)
        c1_v.append({"fps": round(vr.processing_fps, 2), "frame_ms": round(vr.mean_frame_latency_ms, 2), "ocr_ms": round(vr.mean_ocr_ms, 2), "ocr_calls": vr.total_ocr_calls})

    return {
        "power": power,
        "ocr_75_paired": {
            "c0_rounds_ms": c0_rounds,
            "c1_rounds_ms": c1_rounds,
            "c0_median_ms": round(float(np.median(c0_rounds)), 2),
            "c1_median_ms": round(float(np.median(c1_rounds)), 2),
            "c0_mean_ms": round(float(np.mean(c0_rounds)), 2),
            "c1_mean_ms": round(float(np.mean(c1_rounds)), 2),
        },
        "video_paired": {"c0_runs": c0_v, "c1_runs": c1_v},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=["C0", "C1", "C1_repeat", "C2", "C2_repeat", "paired"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.run == "paired":
        res = run_paired_steady_state()
        (STAGE_C_DIR / "stage_c_paired.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if args.run:
        res = run_candidate(args.run)
        out_p = STAGE_C_DIR / f"{args.run}.json"
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"SAVED {out_p}")
        print(
            args.run,
            "init=", res["init"],
            "mem_peak=", res["memory"]["end_video"]["peak_ws_mb"],
            "ds=", res["ocr_datasets"],
            "sub=", res["ocr_substages_75crops"],
            "vid=", {k: res["video"][k] for k in ("processing_fps", "mean_frame_latency_ms", "mean_ocr_ms", "actual_ocr_executions", "det_gpu_calls", "rec_gpu_calls", "positive_cache_hits", "negative_cache_hits", "retry_count", "recognized_tracks")},
        )
        return

    if args.all:
        seq = ["C0", "C1", "C1_repeat", "C2", "C2_repeat"]
        runs = {}
        for tag in seq:
            _verify_power_ac(f"pre_{tag}")
            print(f"\n>>> STAGE C SUBPROCESS: {tag} <<<", flush=True)
            cp = subprocess.run([sys.executable, __file__, "--run", tag], cwd=str(ROOT), capture_output=False)
            if cp.returncode != 0:
                raise RuntimeError(f"Stage C run {tag} failed with exit code {cp.returncode}")
            runs[tag] = json.loads((STAGE_C_DIR / f"{tag}.json").read_text(encoding="utf-8"))

        _verify_power_ac("pre_paired")
        print("\n>>> STAGE C SUBPROCESS: paired <<<", flush=True)
        cp_p = subprocess.run([sys.executable, __file__, "--run", "paired"], cwd=str(ROOT), capture_output=False)
        if cp_p.returncode != 0:
            raise RuntimeError(f"Stage C paired run failed with exit code {cp_p.returncode}")
        paired = json.loads((STAGE_C_DIR / "stage_c_paired.json").read_text(encoding="utf-8"))

        # Check exact 75-sample OCR parity vs C0 across C1, C1_repeat, C2, C2_repeat
        c0_s = runs["C0"]["ocr_per_sample"]
        parity = {}
        for tag in ["C1", "C1_repeat", "C2", "C2_repeat"]:
            diffs = []
            for ds in ("lowlight", "clean", "motion_blur"):
                for i, (a, b) in enumerate(zip(c0_s[ds], runs[tag]["ocr_per_sample"][ds])):
                    if a["pred"] != b["pred"] or a["raw"] != b["raw"]:
                        diffs.append({"ds": ds, "idx": i, "gt": a["gt"], "c0_pred": a["pred"], "cand_pred": b["pred"], "c0_raw": a["raw"], "cand_raw": b["raw"]})
            assert len(diffs) == 0, f"{tag} failed 75-sample OCR parity gate: {diffs}"
            assert runs[tag]["video"]["recognized_tracks"] == runs["C0"]["video"]["recognized_tracks"]
            parity[tag] = {"diffs_vs_c0": len(diffs), "video_tracks_exact_match": True}

        summary = {"runs": runs, "paired": paired, "parity_gates": parity}
        (STAGE_C_DIR / "stage_c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nALL STAGE C BENCHMARKS & GATES PASSED -> {STAGE_C_DIR / 'stage_c_summary.json'}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
