"""Phase F2.1.1: Controlled Low-Light OCR Validation & DBNet GPU Bucket Experiment.

Strictly experimental script: does NOT modify any production files (`src/`, `backend/`,
`frontend/`), model weights, or Phase E artifacts (`results/metrics/phase_e_*`).
All outputs are written under `results/metrics/phase_f211_lowlight/`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import openvino as ov
import psutil
import rapidocr_onnxruntime
from rapidocr_onnxruntime.ch_ppocr_det.text_detect import TextDetector
from rapidocr_onnxruntime.ch_ppocr_det.utils import DetPreProcess

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_phase_e_ocr_baseline_and_eval import (  # noqa: E402
    GT_JSON,
    _apply_low_light,
    _apply_motion_blur,
    _get_power_info,
)
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.ocr_engine import (  # noqa: E402
    NumberPlateOCR,
    _BoundedDetPreProcess,
    _OpenVINOOCRSessAdapter,
    compute_cer,
    levenshtein_distance,
)
from src.pipeline import PROCESSING_MODE_CONFIGS  # noqa: E402

OUT_DIR = ROOT / "results" / "metrics" / "phase_f211_lowlight"
VIS_DIR = OUT_DIR / "visuals"

BUCKETS_352: List[Tuple[int, ...]] = [(1, 3, 192, 352), (1, 3, 352, 352)]
BUCKETS_416_SQ: List[Tuple[int, ...]] = [(1, 3, 192, 352), (1, 3, 352, 352), (1, 3, 416, 416)]
BUCKETS_416_WIDE: List[Tuple[int, ...]] = [
    (1, 3, 192, 352),
    (1, 3, 224, 416),
    (1, 3, 352, 352),
    (1, 3, 416, 416),
]

EXPERIMENT_SPECS: Dict[str, Dict[str, Any]] = {
    "E0_uncapped_phase_e": {
        "cap": 320,
        "preprocess": "uncapped_native",
        "bucket_layout": "B_352",
        "buckets": BUCKETS_352,
        "description": "Phase E native TextDetector.get_preprocess (limit_type='max' ignores 320 -> 960px + CPU fallback)",
    },
    "E1_320_mod32": {
        "cap": 320,
        "preprocess": "mod32_bounded",
        "bucket_layout": "B_352",
        "buckets": BUCKETS_352,
        "description": "Current F2.1 _BoundedDetPreProcess(320) with mod-32 resize",
    },
    "E1b_320_aspect": {
        "cap": 320,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_352",
        "buckets": BUCKETS_352,
        "description": "Aspect-ratio-exact resize (<=320px) + adapter static bucket zero-pad",
    },
    "E2_352_mod32": {
        "cap": 352,
        "preprocess": "mod32_bounded",
        "bucket_layout": "B_352",
        "buckets": BUCKETS_352,
        "description": "_BoundedDetPreProcess(352) fitting existing 352 GPU buckets",
    },
    "E2b_352_aspect": {
        "cap": 352,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_352",
        "buckets": BUCKETS_352,
        "description": "Aspect-ratio-exact resize (<=352px) + existing 352 GPU bucket zero-pad",
    },
    "E3_384_mod32": {
        "cap": 384,
        "preprocess": "mod32_bounded",
        "bucket_layout": "B_416_sq",
        "buckets": BUCKETS_416_SQ,
        "description": "_BoundedDetPreProcess(384) with existing B_416_sq buckets",
    },
    "E3b_384_aspect_sq": {
        "cap": 384,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_416_sq",
        "buckets": BUCKETS_416_SQ,
        "description": "Aspect-ratio-exact resize (<=384px) + existing B_416_sq buckets",
    },
    "E3c_384_aspect_wide": {
        "cap": 384,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_416_wide",
        "buckets": BUCKETS_416_WIDE,
        "description": "Aspect-ratio-exact resize (<=384px) + rectangular wide bucket (1,3,224,416)",
    },
    "E4_416_mod32": {
        "cap": 416,
        "preprocess": "mod32_bounded",
        "bucket_layout": "B_416_sq",
        "buckets": BUCKETS_416_SQ,
        "description": "_BoundedDetPreProcess(416) with existing B_416_sq buckets",
    },
    "E4b_416_aspect_sq": {
        "cap": 416,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_416_sq",
        "buckets": BUCKETS_416_SQ,
        "description": "Aspect-ratio-exact resize (<=416px) + existing B_416_sq buckets",
    },
    "E4c_416_aspect_wide": {
        "cap": 416,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_416_wide",
        "buckets": BUCKETS_416_WIDE,
        "description": "Aspect-ratio-exact resize (<=416px) + rectangular wide bucket (1,3,224,416)",
    },
    "E5a_416_mod32_up284": {
        "cap": 416,
        "preprocess": "mod32_bounded",
        "bucket_layout": "B_416_sq",
        "buckets": BUCKETS_416_SQ,
        "upscale_max_w": 284,
        "max_plate_height": 200,
        "description": "DBNet cap=416 mod32 with small-plate upscale cap decoupled at 284px",
    },
    "E5b_416_aspect_up284": {
        "cap": 416,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_416_sq",
        "buckets": BUCKETS_416_SQ,
        "upscale_max_w": 284,
        "max_plate_height": 200,
        "description": "DBNet cap=416 exact-aspect + adapter zero-pad with small-plate upscale cap decoupled at 284px",
    },
    "E5c_416_aspect_up284_noh200": {
        "cap": 416,
        "preprocess": "aspect_bucket_pad",
        "bucket_layout": "B_416_sq",
        "buckets": BUCKETS_416_SQ,
        "upscale_max_w": 284,
        "max_plate_height": 0,
        "description": "DBNet cap=416 exact-aspect + up284 + single-stage large-plate downscale (max_plate_height=0)",
    },
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _proc_mem_mb() -> Dict[str, float]:
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    rss = round(mi.rss / (1024 * 1024), 2)
    peak_wset = round(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024), 2)
    priv = round(getattr(mi, "private", mi.rss) / (1024 * 1024), 2)
    try:
        full_mi = proc.memory_full_info()
        uss = round(getattr(full_mi, "uss", mi.rss) / (1024 * 1024), 2)
    except Exception:
        uss = priv
    return {
        "working_set_mb": rss,
        "peak_working_set_mb": peak_wset,
        "private_committed_mb": priv,
        "uss_mb": uss,
    }


def _crop_image_metrics(bgr: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "mean_gray_luminance": round(float(np.mean(gray)), 3),
        "mean_lab_l": round(float(np.mean(lab_l)), 3),
        "contrast_std": round(float(np.std(gray)), 3),
        "sharpness_lap_var": round(lap_var, 3),
    }


def _tensor_to_vis_bgr(tensor: np.ndarray) -> np.ndarray:
    chw = tensor[0]
    hwc = np.transpose(chw, (1, 2, 0)).astype(np.float32)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    unnorm = (hwc * std + mean) * 255.0
    return np.clip(unnorm, 0, 255).astype(np.uint8)


def _char_diff_summary(gt: str, pred: str) -> str:
    if gt == pred:
        return "EXACT"
    if not pred:
        return f"EMPTY (missing {len(gt)} chars: '{gt}')"
    if len(gt) == len(pred):
        diffs = [f"@{i}:{g}->{p}" for i, (g, p) in enumerate(zip(gt, pred)) if g != p]
        return ", ".join(diffs)
    return f"len {len(gt)}->{len(pred)}: '{gt}' vs '{pred}' (ed={levenshtein_distance(gt, pred)})"


class _AspectExactDetPreProcess:
    """Experimental DetPreProcess: scales <= max_side preserving EXACT aspect ratio without mod-32 stretching.

    Static GPU buckets in _OpenVINOOCRSessAdapter pad (1, 3, rh_exact, rw_exact) cleanly into mod-32
    GPU tensors and slice [out[:, :, :rh_exact, :rw_exact]] before DBPostProcess, preserving exact geometry.
    """

    def __init__(self, inner_op: Any, max_side: int) -> None:
        self.inner = inner_op
        self.max_side = int(max_side)

    def __call__(self, img: np.ndarray) -> Optional[np.ndarray]:
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return None
        if max(h, w) > self.max_side:
            ratio = float(self.max_side) / float(max(h, w))
            interp = cv2.INTER_AREA
            rh = min(self.max_side, max(16, int(round(h * ratio))))
            rw = min(self.max_side, max(16, int(round(w * ratio))))
            resized = cv2.resize(img, (rw, rh), interpolation=interp)
        else:
            resized = img
        normed = self.inner.normalize(resized)
        trans = self.inner.permute(normed)
        return np.expand_dims(trans, axis=0).astype(np.float32)


def _build_engine_from_spec(spec_name: str, ov_probe: Optional[Dict[str, Any]] = None) -> NumberPlateOCR:
    spec = EXPERIMENT_SPECS[spec_name]
    bal_cfg = PROCESSING_MODE_CONFIGS["balanced"]
    cap = int(spec["cap"])
    pre_mode = str(spec["preprocess"])
    buckets = list(spec["buckets"])

    max_plate_h = int(spec.get("max_plate_height", 200))
    eng = NumberPlateOCR(
        min_confidence=0.45,
        fast_mode=bool(bal_cfg["ocr_fast_mode"]),
        use_cls=bool(bal_cfg["ocr_use_cls"]),
        det_limit_side_len=cap,
        det_limit_type="max",
        early_exit_conf=float(bal_cfg["ocr_early_exit_conf"]),
        max_plate_height=max_plate_h,
        intra_op_threads=2,
        backend="rapidocr_ppocrv4",
        ocr_runtime="ov_gpu",
        ov_probe=ov_probe,
        strict_gpu=False,
    )
    if "upscale_max_w" in spec:
        up_max_w = int(spec["upscale_max_w"])
        def _decoupled_resize_to_target_range(crop_bgr: np.ndarray):
            h, w = crop_bgr.shape[:2]
            max_upscaled_w = max(w, up_max_w)
            if eng.target_min_height > 0 and h < eng.target_min_height and w < max_upscaled_w:
                scale_h = max(1.5, eng.target_min_height / float(max(h, 1)))
                scale_cap = max_upscaled_w / float(max(w, 1))
                scale = min(4.0, scale_h, scale_cap)
                if scale >= 1.15:
                    resized = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                    return resized, f"lanczos_upscale_{scale:.2f}x"
            if eng.max_plate_height > 0 and h > eng.max_plate_height:
                scale = eng.max_plate_height / float(max(h, 1))
                resized = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                return resized, f"area_downscale_{scale:.2f}x"
            return crop_bgr, None
        eng._resize_to_target_range = _decoupled_resize_to_target_range
    td = eng._engine.text_det
    if pre_mode == "uncapped_native":
        td.get_preprocess = types.MethodType(TextDetector.get_preprocess, td)
    elif pre_mode == "aspect_bucket_pad":
        def _aspect_get_preprocess(_max_wh: int):
            return _AspectExactDetPreProcess(
                DetPreProcess(cap, "max", td.mean, td.std),
                max_side=cap,
            )
        td.get_preprocess = _aspect_get_preprocess
    # Ensure exact bucket layout under test
    if eng._ov_det_adapter is not None and list(eng._ov_det_adapter.static_buckets) != buckets:
        old_ad = eng._ov_det_adapter
        new_ad = _OpenVINOOCRSessAdapter(
            old_ad.onnx_path,
            device=old_ad.device,
            precision_hint="f32",
            static_buckets=buckets,
            is_rec=False,
            cache_dir=Path(tempfile.gettempdir()) / "visionguard_ov_ocr_cache",
            core=old_ad.core,
            allow_cpu_fallback=True,
        )
        eng._engine.text_det.infer = new_ad
        eng._ov_det_adapter = new_ad
    return eng


def _trace_dataset_run(
    config_name: str,
    dataset_label: str,
    engine: NumberPlateOCR,
    gt_rows: List[dict],
    transform_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    save_visuals_dir: Optional[Path] = None,
    save_all_visuals: bool = False,
) -> Dict[str, Any]:
    """Run one dataset cleanly through a warmed engine, separating Stage A/B/C and Pass-0 vs Retry."""
    engine.det_gpu_calls = engine.det_cpu_calls = engine.det_cpu_fallback_calls = 0
    engine.rec_gpu_calls = engine.rec_cpu_calls = engine.rec_cpu_fallback_calls = 0
    engine.ort_cpu_calls = engine.failed_calls = engine.fallback_count = 0
    if engine._ov_det_adapter is not None:
        ad = engine._ov_det_adapter
        ad.gpu_bucket_calls = ad.cpu_fallback_calls = ad.ov_cpu_calls = ad.failed_calls = 0
    if engine._ov_rec_adapter is not None:
        ar = engine._ov_rec_adapter
        ar.gpu_bucket_calls = ar.cpu_fallback_calls = ar.ov_cpu_calls = ar.failed_calls = 0

    td = engine._engine.text_det
    orig_get_pre = td.get_preprocess
    orig_det_infer = td.infer
    orig_post = td.postprocess_op
    orig_rec_sess = engine._engine.text_rec.session
    orig_resize_range = engine._resize_to_target_range
    orig_run_cand = engine._run_rapidocr_candidate

    trace_state: Dict[str, Any] = {}

    def _hook_resize(crop_bgr: np.ndarray):
        out_img, step = orig_resize_range(crop_bgr)
        trace_state.setdefault("stage_b_resized", []).append({
            "in_hw": list(crop_bgr.shape[:2]),
            "out_hw": list(out_img.shape[:2]),
            "step": step,
        })
        trace_state.setdefault("_stage_b_imgs", []).append(out_img.copy())
        return out_img, step

    def _hook_get_pre(max_wh: int):
        op = orig_get_pre(max_wh)
        def _wrapped_op(img: np.ndarray):
            t0 = time.perf_counter()
            tens = op(img)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            trace_state.setdefault("det_pre_ms", 0.0)
            trace_state["det_pre_ms"] += dt_ms
            if tens is not None:
                ih, iw = img.shape[:2]
                th, tw = int(tens.shape[2]), int(tens.shape[3])
                in_ar = iw / float(max(1, ih))
                out_ar = tw / float(max(1, th))
                ar_err_pct = abs(out_ar - in_ar) / max(1e-6, in_ar) * 100.0
                trace_state.setdefault("det_calls", []).append({
                    "pre_tensor_input_hw": [ih, iw],
                    "tensor_shape": list(tens.shape),
                    "tensor_dtype": str(tens.dtype),
                    "tensor_min": round(float(np.min(tens)), 4),
                    "tensor_max": round(float(np.max(tens)), 4),
                    "aspect_distortion_pct": round(ar_err_pct, 2),
                    "det_pre_ms": round(dt_ms, 3),
                    "_tensor_ref": tens,
                })
            return tens
        return _wrapped_op

    def _hook_det_infer(arr: np.ndarray):
        t0 = time.perf_counter()
        out = orig_det_infer(arr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        trace_state.setdefault("det_infer_ms", 0.0)
        trace_state["det_infer_ms"] += dt_ms
        if trace_state.get("det_calls"):
            rec = trace_state["det_calls"][-1]
            rec["det_infer_ms"] = round(dt_ms, 3)
            rec["bucket_shape"] = list(orig_det_infer.last_bucket_shape) if orig_det_infer.last_bucket_shape else None
            rec["exec_backend"] = orig_det_infer.last_call_backend
            rec["exec_device"] = orig_det_infer.last_call_device
        return out

    def _hook_post(preds: np.ndarray, ori_shape: Tuple[int, int]):
        boxes, scores = orig_post(preds, ori_shape)
        if trace_state.get("det_calls"):
            rec = trace_state["det_calls"][-1]
            rec["det_box_count"] = int(len(boxes)) if boxes is not None else 0
            rec["det_box_scores"] = [round(float(s), 4) for s in scores] if scores else []
            rec["det_boxes_xyxy"] = [
                [int(np.min(b[:, 0])), int(np.min(b[:, 1])), int(np.max(b[:, 0])), int(np.max(b[:, 1]))]
                for b in (boxes if boxes is not None else [])
            ]
        return boxes, scores

    def _hook_rec_sess(arr: np.ndarray):
        t0 = time.perf_counter()
        out = orig_rec_sess(arr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        trace_state.setdefault("rec_infer_ms", 0.0)
        trace_state["rec_infer_ms"] += dt_ms
        trace_state.setdefault("rec_calls", []).append({
            "tensor_shape": list(arr.shape),
            "bucket_shape": list(orig_rec_sess.last_bucket_shape) if orig_rec_sess.last_bucket_shape else None,
            "exec_backend": orig_rec_sess.last_call_backend,
            "exec_device": orig_rec_sess.last_call_device,
            "rec_infer_ms": round(dt_ms, 3),
        })
        return out

    def _hook_run_cand(img_bgr: np.ndarray):
        t_c0 = time.perf_counter()
        raw_t, conf, n_rows = orig_run_cand(img_bgr)
        dt_c = (time.perf_counter() - t_c0) * 1000.0
        trace_state.setdefault("cand_results", []).append({
            "cand_idx": len(trace_state.get("cand_results", [])),
            "raw_text": raw_t,
            "raw_clean": engine._clean_plate_text(raw_t),
            "conf": round(float(conf), 4),
            "n_rows": int(n_rows),
            "pass_ms": round(dt_c, 2),
        })
        trace_state.setdefault("_cand_imgs", []).append(img_bgr.copy())
        return raw_t, conf, n_rows

    engine._resize_to_target_range = _hook_resize
    td.get_preprocess = _hook_get_pre
    td.infer = _hook_det_infer
    td.postprocess_op = _hook_post
    engine._engine.text_rec.session = _hook_rec_sess
    engine._run_rapidocr_candidate = _hook_run_cand

    per_plate: List[Dict[str, Any]] = []
    det_trace_all: List[Dict[str, Any]] = []
    latencies: List[float] = []
    pass0_latencies: List[float] = []
    retry_latencies: List[float] = []
    det_pre_latencies: List[float] = []
    det_infer_latencies: List[float] = []
    rec_infer_latencies: List[float] = []
    ar_distortions: List[float] = []

    exact_cnt = 0
    pass0_exact_cnt = 0
    raw_exact_cnt = 0
    norm_exact_cnt = 0
    total_edits = 0
    raw_edits = 0
    total_chars = 0
    unreadable_cnt = 0
    det_fail_cnt = 0
    rec_fail_cnt = 0
    retries_triggered = 0

    try:
        for idx, rec in enumerate(gt_rows):
            crop_path = ROOT / rec["padded_crop_file"]
            sha256_orig = _sha256_bytes(crop_path.read_bytes())
            orig_bgr = cv2.imread(str(crop_path))
            eval_bgr = transform_fn(orig_bgr) if transform_fn is not None else orig_bgr

            img_stats = _crop_image_metrics(eval_bgr)
            orig_stats = _crop_image_metrics(orig_bgr)
            oh, ow = eval_bgr.shape[:2]
            gt_txt = rec["ground_truth_text"].strip().upper()

            trace_state.clear()
            t0 = time.perf_counter()
            res = engine.recognize(eval_bgr)
            total_ms = (time.perf_counter() - t0) * 1000.0

            pred = res.text or ""
            raw_clean = engine._clean_plate_text(res.raw_text or "")
            norm_txt = res.normalized_text or ""
            edits = levenshtein_distance(gt_txt, pred)
            r_edits = levenshtein_distance(gt_txt, raw_clean)
            cer = compute_cer(gt_txt, pred)
            raw_cer = compute_cer(gt_txt, raw_clean)

            cand_res = trace_state.get("cand_results", [])
            pass0_raw = cand_res[0]["raw_clean"] if cand_res else ""
            pass0_ms = float(cand_res[0]["pass_ms"]) if cand_res else total_ms
            retry_ms = float(cand_res[1]["pass_ms"]) if len(cand_res) > 1 else 0.0
            pass0_latencies.append(pass0_ms)
            if len(cand_res) > 1:
                retries_triggered += 1
                retry_latencies.append(retry_ms)
            if pass0_raw == gt_txt:
                pass0_exact_cnt += 1

            exact = pred == gt_txt
            raw_exact = raw_clean == gt_txt
            norm_exact = norm_txt == gt_txt
            if exact:
                exact_cnt += 1
            if raw_exact:
                raw_exact_cnt += 1
            if norm_exact:
                norm_exact_cnt += 1
            if res.recognition_status == "Unreadable":
                unreadable_cnt += 1

            det_calls = trace_state.get("det_calls", [])
            rec_calls = trace_state.get("rec_calls", [])
            if not det_calls or all(dc.get("det_box_count", 0) == 0 for dc in det_calls):
                det_fail_cnt += 1
            if not res.text:
                rec_fail_cnt += 1

            pre_ms = float(trace_state.get("det_pre_ms", 0.0))
            d_ms = float(trace_state.get("det_infer_ms", 0.0))
            r_ms = float(trace_state.get("rec_infer_ms", 0.0))
            latencies.append(total_ms)
            det_pre_latencies.append(pre_ms)
            det_infer_latencies.append(d_ms)
            rec_infer_latencies.append(r_ms)
            total_edits += edits
            raw_edits += r_edits
            total_chars += len(gt_txt)

            det_summary = [
                {
                    "pass_idx": ci,
                    "pre_tensor_input_hw": dc["pre_tensor_input_hw"],
                    "tensor_shape": dc["tensor_shape"],
                    "bucket_shape": dc.get("bucket_shape"),
                    "aspect_distortion_pct": dc.get("aspect_distortion_pct", 0.0),
                    "exec_backend": dc.get("exec_backend"),
                    "exec_device": dc.get("exec_device"),
                    "det_box_count": dc.get("det_box_count", 0),
                    "det_box_scores": dc.get("det_box_scores", []),
                    "det_boxes_xyxy": dc.get("det_boxes_xyxy", []),
                    "det_pre_ms": dc["det_pre_ms"],
                    "det_infer_ms": dc.get("det_infer_ms", 0.0),
                }
                for ci, dc in enumerate(det_calls)
            ]
            for dc in det_summary:
                ar_distortions.append(dc["aspect_distortion_pct"])
                det_trace_all.append({
                    "plate_idx": idx,
                    "dataset": dataset_label,
                    "ground_truth": gt_txt,
                    "orig_padded_hw": [oh, ow],
                    "xml_bbox_wh": [rec["crop_width"], rec["crop_height"]],
                    **dc,
                })

            if save_visuals_dir is not None and (save_all_visuals or not exact or gt_txt == "WB42AX7446"):
                save_visuals_dir.mkdir(parents=True, exist_ok=True)
                tag = f"p{idx:02d}_{gt_txt}_{config_name}_{dataset_label}"
                cv2.imwrite(str(save_visuals_dir / f"{tag}_A_orig.png"), eval_bgr)
                if trace_state.get("_stage_b_imgs"):
                    cv2.imwrite(str(save_visuals_dir / f"{tag}_B_resized.png"), trace_state["_stage_b_imgs"][0])
                for ci, dc in enumerate(det_calls):
                    tens = dc.get("_tensor_ref")
                    if tens is not None:
                        cv2.imwrite(str(save_visuals_dir / f"{tag}_C_dbnet_p{ci}.png"), _tensor_to_vis_bgr(tens))

            last_det = det_summary[-1] if det_summary else {}
            per_plate.append({
                "plate_idx": idx,
                "dataset": dataset_label,
                "config_name": config_name,
                "source_xml": rec["source_xml"],
                "padded_crop_file": rec["padded_crop_file"],
                "orig_padded_sha256": sha256_orig,
                "orig_padded_hw": [oh, ow],
                "xml_bbox_wh": [rec["crop_width"], rec["crop_height"]],
                "aspect_ratio_wh": round(ow / float(max(1, oh)), 3),
                "orig_clean_luminance": orig_stats["mean_gray_luminance"],
                "eval_luminance": img_stats["mean_gray_luminance"],
                "eval_lab_l": img_stats["mean_lab_l"],
                "eval_contrast_std": img_stats["contrast_std"],
                "eval_sharpness_lap": img_stats["sharpness_lap_var"],
                "ground_truth": gt_txt,
                "predicted": pred,
                "raw_text": res.raw_text,
                "raw_clean": raw_clean,
                "normalized_text": norm_txt,
                "pass0_raw_clean": pass0_raw,
                "pass0_exact_match": pass0_raw == gt_txt,
                "pass0_ms": round(pass0_ms, 2),
                "retry_ms": round(retry_ms, 2),
                "cand_results": cand_res,
                "char_diff": _char_diff_summary(gt_txt, pred),
                "exact_match": exact,
                "raw_exact_match": raw_exact,
                "norm_exact_match": norm_exact,
                "cer": round(cer, 4),
                "raw_cer": round(raw_cer, 4),
                "confidence": round(float(res.confidence), 4),
                "recognition_status": res.recognition_status,
                "validation_reason": res.validation_reason,
                "syntax_repaired": res.syntax_repaired,
                "retry_count": res.retry_count,
                "execution_backend": res.execution_backend,
                "execution_device": res.execution_device,
                "det_backend": res.det_backend,
                "rec_backend": res.rec_backend,
                "used_cpu_fallback": res.used_cpu_fallback,
                "steps": list(res.preprocessing_applied),
                "stage_b_resizes": trace_state.get("stage_b_resized", []),
                "dbnet_passes": det_summary,
                "dbnet_final_tensor_shape": last_det.get("tensor_shape"),
                "dbnet_final_bucket_shape": last_det.get("bucket_shape"),
                "aspect_distortion_pct": last_det.get("aspect_distortion_pct", 0.0),
                "rec_calls": rec_calls,
                "total_ms": round(total_ms, 2),
                "det_pre_ms": round(pre_ms, 2),
                "det_infer_ms": round(d_ms, 2),
                "rec_infer_ms": round(r_ms, 2),
            })
    finally:
        engine._resize_to_target_range = orig_resize_range
        td.get_preprocess = orig_get_pre
        td.infer = orig_det_infer
        td.postprocess_op = orig_post
        engine._engine.text_rec.session = orig_rec_sess
        engine._run_rapidocr_candidate = orig_run_cand

    stats = engine.get_execution_stats()
    cer_overall = total_edits / max(1, total_chars)
    raw_cer_overall = raw_edits / max(1, total_chars)
    return {
        "config_name": config_name,
        "dataset": dataset_label,
        "det_limit_side_len": engine.det_limit_side_len,
        "static_det_buckets": list(engine._ov_det_adapter.static_buckets) if engine._ov_det_adapter else [],
        "total_plates": len(gt_rows),
        "exact_matches": exact_cnt,
        "exact_pct": round(100.0 * exact_cnt / max(1, len(gt_rows)), 2),
        "pass0_exact_matches": pass0_exact_cnt,
        "norm_exact_matches": norm_exact_cnt,
        "raw_exact_matches": raw_exact_cnt,
        "character_accuracy": round(max(0.0, 1.0 - cer_overall), 4),
        "cer": round(cer_overall, 4),
        "raw_cer": round(raw_cer_overall, 4),
        "unreadable_count": unreadable_cnt,
        "det_empty_boxes_count": det_fail_cnt,
        "rec_unreadable_count": rec_fail_cnt,
        "retries_triggered": retries_triggered,
        "max_aspect_distortion_pct": round(max(ar_distortions), 2) if ar_distortions else 0.0,
        "mean_aspect_distortion_pct": round(float(np.mean(ar_distortions)), 2) if ar_distortions else 0.0,
        "execution_stats": stats,
        "mean_total_ms": round(float(np.mean(latencies)), 2),
        "p50_total_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_total_ms": round(float(np.percentile(latencies, 95)), 2),
        "mean_pass0_ms": round(float(np.mean(pass0_latencies)), 2),
        "mean_retry_ms": round(float(np.mean(retry_latencies)), 2) if retry_latencies else 0.0,
        "mean_det_pre_ms": round(float(np.mean(det_pre_latencies)), 2),
        "mean_det_infer_ms": round(float(np.mean(det_infer_latencies)), 2),
        "mean_rec_infer_ms": round(float(np.mean(rec_infer_latencies)), 2),
        "per_plate": per_plate,
        "det_trace": det_trace_all,
    }


def measure_cold_bucket_compile() -> Dict[str, Any]:
    """Measure fresh uncached OpenVINO static bucket compilation times into isolated temp cache dirs."""
    pkg_models = Path(rapidocr_onnxruntime.__file__).parent / "models"
    det_onnx = pkg_models / "ch_PP-OCRv4_det_infer.onnx"
    layouts = {
        "B_352": BUCKETS_352,
        "B_416_sq": BUCKETS_416_SQ,
        "B_416_wide": BUCKETS_416_WIDE,
    }
    results: Dict[str, Any] = {}
    for name, bkts in layouts.items():
        with tempfile.TemporaryDirectory() as tmpdir:
            core = ov.Core()
            mem0 = _proc_mem_mb()
            t0 = time.perf_counter()
            ad = _OpenVINOOCRSessAdapter(
                det_onnx,
                device="GPU",
                precision_hint="f32",
                static_buckets=list(bkts),
                is_rec=False,
                cache_dir=Path(tmpdir),
                core=core,
                allow_cpu_fallback=True,
            )
            compile_ms = (time.perf_counter() - t0) * 1000.0
            # Also measure first cold bucket inference per bucket shape
            cold_infer_ms = {}
            for b in bkts:
                dummy = np.zeros(b, dtype=np.float32)
                ti0 = time.perf_counter()
                _ = ad(dummy)
                cold_infer_ms["x".join(str(x) for x in b)] = round((time.perf_counter() - ti0) * 1000.0, 2)
            mem1 = _proc_mem_mb()
            results[name] = {
                "buckets": [list(b) for b in bkts],
                "uncached_compile_ms": round(compile_ms, 2),
                "cold_bucket_first_infer_ms": cold_infer_ms,
                "mem_before": mem0,
                "mem_after": mem1,
            }
            del ad, core
            gc.collect()
    return results


def run_worker_config(config_name: str) -> Dict[str, Any]:
    """Execute one config cleanly in an isolated process across Low-Light, Clean, and Motion-Blur."""
    power_start = _get_power_info()
    ov_probe = probe_openvino_devices()
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))

    mem_baseline = _proc_mem_mb()
    t_init0 = time.perf_counter()
    eng = _build_engine_from_spec(config_name, ov_probe=ov_probe)
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    mem_post_init = _proc_mem_mb()

    # Cold-start measurement: 1st inference BEFORE warmup on Plate 9 low-light (not counted in warm steady-state)
    p9_orig = cv2.imread(str(ROOT / gt_rows[9]["padded_crop_file"]))
    p9_low = _apply_low_light(p9_orig)
    t_cold0 = time.perf_counter()
    cold_res = eng.recognize(p9_low)
    cold_first_infer_ms = (time.perf_counter() - t_cold0) * 1000.0

    # Explicit warmup across all static buckets before steady-state measurement
    t_w0 = time.perf_counter()
    _ = eng.warmup()
    # Second warmup pass guarantees wide buckets (e.g. 224x416 / 416x416) are fully active in GPU queues
    for b in eng._ov_det_adapter.static_buckets if eng._ov_det_adapter else []:
        dummy = np.full((max(32, b[2] - 16), max(32, b[3] - 16), 3), 240, dtype=np.uint8)
        cv2.putText(dummy, "MH12AB1234", (12, max(40, b[2] // 2)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
        _ = eng.recognize(dummy)
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0
    mem_post_warmup = _proc_mem_mb()

    save_vis = VIS_DIR / f"stage2_{config_name}"
    lowlight_res = _trace_dataset_run(
        config_name, "lowlight", eng, gt_rows, transform_fn=_apply_low_light, save_visuals_dir=save_vis, save_all_visuals=False
    )
    clean_res = _trace_dataset_run(
        config_name, "clean", eng, gt_rows, transform_fn=None, save_visuals_dir=save_vis, save_all_visuals=False
    )
    motion_res = _trace_dataset_run(
        config_name, "motion_blur", eng, gt_rows, transform_fn=_apply_motion_blur, save_visuals_dir=save_vis, save_all_visuals=False
    )
    gc.collect()
    mem_end = _proc_mem_mb()
    power_end = _get_power_info()

    return {
        "config_name": config_name,
        "spec": {k: v for k, v in EXPERIMENT_SPECS[config_name].items() if k != "buckets"},
        "static_det_buckets": [list(b) for b in EXPERIMENT_SPECS[config_name]["buckets"]],
        "power_start": power_start,
        "power_end": power_end,
        "init_ms": round(init_ms, 2),
        "cold_first_infer_ms": round(cold_first_infer_ms, 2),
        "cold_first_infer_pred": cold_res.text,
        "warmup_ms": round(warmup_ms, 2),
        "memory": {
            "baseline": mem_baseline,
            "post_init": mem_post_init,
            "post_warmup": mem_post_warmup,
            "end": mem_end,
            "peak_working_set_mb": mem_end["peak_working_set_mb"],
            "private_committed_end_mb": mem_end["private_committed_mb"],
            "private_delta_from_baseline_mb": round(mem_end["private_committed_mb"] - mem_baseline["private_committed_mb"], 2),
        },
        "datasets": {
            "lowlight": lowlight_res,
            "clean": clean_res,
            "motion_blur": motion_res,
        },
    }


def _spawn_worker_config(config_name: str) -> Dict[str, Any]:
    out_file = OUT_DIR / f"_worker_{config_name}.json"
    res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--stage", "worker", "--config", config_name, "--out-file", str(out_file)],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Worker {config_name} failed:\n{res.stderr}\n{res.stdout}")
    return json.loads(out_file.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def run_full_matrix() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    power_start = _get_power_info()
    print("FULL MATRIX Start Power:", power_start, flush=True)

    # 1. Experiment config definitions
    exp_cfg_payload = {
        "power_start": power_start,
        "experiments": {
            k: {**{kk: vv for kk, vv in v.items() if kk != "buckets"}, "buckets": [list(b) for b in v["buckets"]]}
            for k, v in EXPERIMENT_SPECS.items()
        },
    }
    (OUT_DIR / "experiment_configurations.json").write_text(json.dumps(exp_cfg_payload, indent=2), encoding="utf-8")

    # 2. Cold bucket compile benchmark in fresh isolated process
    cold_res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--stage", "cold_compile"],
        capture_output=True, text=True, check=True,
    )
    cold_data = json.loads(cold_res.stdout.strip().splitlines()[-1].replace("COLD_COMPILE_JSON=", ""))

    # 3. Run every config cleanly in isolated subprocesses
    all_worker_data: Dict[str, Any] = {}
    for cfg_name in EXPERIMENT_SPECS:
        print(f"Running isolated config: {cfg_name} ...", flush=True)
        wdata = _spawn_worker_config(cfg_name)
        all_worker_data[cfg_name] = wdata
        for ds in ("lowlight", "clean", "motion_blur"):
            s = wdata["datasets"][ds]
            ex_st = s["execution_stats"]
            print(
                f"  [{cfg_name}][{ds}] exact={s['exact_matches']}/25 ({s['exact_pct']}%) "
                f"raw={s['raw_exact_matches']}/25 cer={s['cer']} "
                f"det_gpu={ex_st['det_gpu_calls']} det_fb={ex_st['det_cpu_fallback_calls']} "
                f"({ex_st['det_gpu_coverage_pct']}%) mean={s['mean_total_ms']}ms p95={s['p95_total_ms']}ms",
                flush=True,
            )

    # Clean temporary per-worker json files after assembling master artifacts
    for cfg_name in EXPERIMENT_SPECS:
        tmp = OUT_DIR / f"_worker_{cfg_name}.json"
        if tmp.exists():
            tmp.unlink()

    # 4. Write requested artifacts
    plate_fields = [
        "config_name", "dataset", "plate_idx", "ground_truth", "orig_padded_hw", "xml_bbox_wh",
        "orig_padded_sha256", "aspect_ratio_wh", "orig_clean_luminance", "eval_luminance",
        "eval_contrast_std", "eval_sharpness_lap", "predicted", "raw_text", "raw_clean",
        "normalized_text", "pass0_raw_clean", "pass0_exact_match", "exact_match", "raw_exact_match",
        "cer", "raw_cer", "char_diff", "confidence", "recognition_status", "validation_reason",
        "retry_count", "dbnet_final_tensor_shape", "dbnet_final_bucket_shape",
        "aspect_distortion_pct", "execution_backend", "execution_device", "used_cpu_fallback",
        "total_ms", "pass0_ms", "retry_ms", "det_pre_ms", "det_infer_ms", "rec_infer_ms",
    ]
    for ds_key, csv_name in (
        ("lowlight", "lowlight_per_plate_results.csv"),
        ("clean", "clean_per_plate_results.csv"),
        ("motion_blur", "motion_blur_per_plate_results.csv"),
    ):
        rows = []
        for cfg_name in EXPERIMENT_SPECS:
            for pr in all_worker_data[cfg_name]["datasets"][ds_key]["per_plate"]:
                flat = dict(pr)
                for lk in ("orig_padded_hw", "xml_bbox_wh", "dbnet_final_tensor_shape", "dbnet_final_bucket_shape"):
                    flat[lk] = json.dumps(flat.get(lk))
                rows.append(flat)
        _write_csv(OUT_DIR / csv_name, rows, plate_fields)

    # 5. Latency comparison CSV
    lat_fields = [
        "config_name", "dataset", "cap", "preprocess", "bucket_layout", "power_status",
        "cold_first_infer_ms", "warmup_ms", "exact_matches", "exact_pct", "raw_exact_matches",
        "cer", "raw_cer", "unreadable_count", "det_empty_boxes_count",
        "det_gpu_calls", "det_cpu_fallback_calls", "det_gpu_coverage_pct",
        "rec_gpu_calls", "rec_cpu_fallback_calls", "rec_gpu_coverage_pct",
        "max_aspect_distortion_pct", "mean_aspect_distortion_pct",
        "mean_total_ms", "p50_total_ms", "p95_total_ms", "mean_pass0_ms", "mean_retry_ms",
        "mean_det_pre_ms", "mean_det_infer_ms", "mean_rec_infer_ms",
        "peak_working_set_mb", "private_committed_end_mb",
    ]
    lat_rows = []
    acc_comp: Dict[str, Any] = {"power_start": power_start, "power_end": _get_power_info(), "configs": {}}
    tensor_shapes_summary: Dict[str, Any] = {}
    gpu_cpu_trace: Dict[str, Any] = {}

    for cfg_name in EXPERIMENT_SPECS:
        wd = all_worker_data[cfg_name]
        spec = wd["spec"]
        acc_comp["configs"][cfg_name] = {
            "spec": spec,
            "buckets": wd["static_det_buckets"],
            "memory": wd["memory"],
            "cold_first_infer_ms": wd["cold_first_infer_ms"],
            "warmup_ms": wd["warmup_ms"],
            "power_start": wd["power_start"],
            "power_end": wd["power_end"],
            "datasets": {},
        }
        tensor_shapes_summary[cfg_name] = {}
        gpu_cpu_trace[cfg_name] = {}
        for ds in ("lowlight", "clean", "motion_blur"):
            ds_obj = wd["datasets"][ds]
            st = ds_obj["execution_stats"]
            row = {
                "config_name": cfg_name,
                "dataset": ds,
                "cap": spec["cap"],
                "preprocess": spec["preprocess"],
                "bucket_layout": spec["bucket_layout"],
                "power_status": wd["power_start"]["battery_status"],
                "cold_first_infer_ms": wd["cold_first_infer_ms"],
                "warmup_ms": wd["warmup_ms"],
                "exact_matches": ds_obj["exact_matches"],
                "exact_pct": ds_obj["exact_pct"],
                "raw_exact_matches": ds_obj["raw_exact_matches"],
                "cer": ds_obj["cer"],
                "raw_cer": ds_obj["raw_cer"],
                "unreadable_count": ds_obj["unreadable_count"],
                "det_empty_boxes_count": ds_obj["det_empty_boxes_count"],
                "det_gpu_calls": st["det_gpu_calls"],
                "det_cpu_fallback_calls": st["det_cpu_fallback_calls"],
                "det_gpu_coverage_pct": st["det_gpu_coverage_pct"],
                "rec_gpu_calls": st["rec_gpu_calls"],
                "rec_cpu_fallback_calls": st["rec_cpu_fallback_calls"],
                "rec_gpu_coverage_pct": st["rec_gpu_coverage_pct"],
                "max_aspect_distortion_pct": ds_obj["max_aspect_distortion_pct"],
                "mean_aspect_distortion_pct": ds_obj["mean_aspect_distortion_pct"],
                "mean_total_ms": ds_obj["mean_total_ms"],
                "p50_total_ms": ds_obj["p50_total_ms"],
                "p95_total_ms": ds_obj["p95_total_ms"],
                "mean_pass0_ms": ds_obj["mean_pass0_ms"],
                "mean_retry_ms": ds_obj["mean_retry_ms"],
                "mean_det_pre_ms": ds_obj["mean_det_pre_ms"],
                "mean_det_infer_ms": ds_obj["mean_det_infer_ms"],
                "mean_rec_infer_ms": ds_obj["mean_rec_infer_ms"],
                "peak_working_set_mb": wd["memory"]["peak_working_set_mb"],
                "private_committed_end_mb": wd["memory"]["private_committed_end_mb"],
            }
            lat_rows.append(row)
            acc_comp["configs"][cfg_name]["datasets"][ds] = {
                k: v for k, v in ds_obj.items() if k not in ("per_plate", "det_trace")
            }
            shape_counts: Dict[str, int] = {}
            bkt_counts: Dict[str, int] = {}
            dev_counts: Dict[str, int] = {}
            for tr in ds_obj["det_trace"]:
                tk = str(tuple(tr["tensor_shape"]))
                bk = str(tuple(tr["bucket_shape"])) if tr["bucket_shape"] else "CPU_FALLBACK"
                dk = str(tr["exec_backend"])
                shape_counts[tk] = shape_counts.get(tk, 0) + 1
                bkt_counts[bk] = bkt_counts.get(bk, 0) + 1
                dev_counts[dk] = dev_counts.get(dk, 0) + 1
            tensor_shapes_summary[cfg_name][ds] = {
                "tensor_shapes": shape_counts,
                "buckets_used": bkt_counts,
                "backends_used": dev_counts,
            }
            gpu_cpu_trace[cfg_name][ds] = ds_obj["det_trace"]

    _write_csv(OUT_DIR / "latency_comparison.csv", lat_rows, lat_fields)
    (OUT_DIR / "accuracy_comparison.json").write_text(json.dumps(acc_comp, indent=2), encoding="utf-8")
    (OUT_DIR / "dbnet_tensor_shapes.json").write_text(json.dumps(tensor_shapes_summary, indent=2), encoding="utf-8")
    (OUT_DIR / "gpu_cpu_execution_trace.json").write_text(json.dumps(gpu_cpu_trace, indent=2), encoding="utf-8")
    (OUT_DIR / "cold_compile_and_memory.json").write_text(json.dumps(cold_data, indent=2), encoding="utf-8")
    print("FULL MATRIX COMPLETE! Power end:", _get_power_info(), flush=True)


def run_stage1_reproduce() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    power = _get_power_info()
    ov_probe = probe_openvino_devices()

    print("STAGE 1 Power:", power, flush=True)
    eng_uncapped = _build_engine_from_spec("E0_uncapped_phase_e", ov_probe=ov_probe)
    _ = eng_uncapped.warmup()
    res_uncapped = _trace_dataset_run(
        "E0_uncapped_phase_e", "lowlight", eng_uncapped, gt_rows, transform_fn=_apply_low_light,
        save_visuals_dir=VIS_DIR / "stage1_uncapped", save_all_visuals=True,
    )
    del eng_uncapped
    gc.collect()

    eng_320 = _build_engine_from_spec("E1_320_mod32", ov_probe=ov_probe)
    _ = eng_320.warmup()
    res_320 = _trace_dataset_run(
        "E1_320_mod32", "lowlight", eng_320, gt_rows, transform_fn=_apply_low_light,
        save_visuals_dir=VIS_DIR / "stage1_cap320", save_all_visuals=True,
    )
    del eng_320
    gc.collect()

    divergences = []
    for p_u, p_320 in zip(res_uncapped["per_plate"], res_320["per_plate"]):
        if (
            p_u["predicted"] != p_320["predicted"]
            or p_u["raw_clean"] != p_320["raw_clean"]
            or p_u["used_cpu_fallback"] != p_320["used_cpu_fallback"]
            or p_u["dbnet_final_tensor_shape"] != p_320["dbnet_final_tensor_shape"]
        ):
            divergences.append({
                "plate_idx": p_u["plate_idx"],
                "ground_truth": p_u["ground_truth"],
                "orig_padded_hw": p_u["orig_padded_hw"],
                "xml_bbox_wh": p_u["xml_bbox_wh"],
                "uncapped_pred": p_u["predicted"],
                "uncapped_raw": p_u["raw_clean"],
                "uncapped_det_tensor": p_u["dbnet_final_tensor_shape"],
                "uncapped_cpu_fb": p_u["used_cpu_fallback"],
                "cap320_pred": p_320["predicted"],
                "cap320_raw": p_320["raw_clean"],
                "cap320_det_tensor": p_320["dbnet_final_tensor_shape"],
                "cap320_det_bucket": p_320["dbnet_final_bucket_shape"],
                "cap320_cpu_fb": p_320["used_cpu_fallback"],
            })

    summary = {
        "power_at_stage1": power,
        "uncapped_summary": {k: v for k, v in res_uncapped.items() if k not in ("per_plate", "det_trace")},
        "cap320_summary": {k: v for k, v in res_320.items() if k not in ("per_plate", "det_trace")},
        "divergences_uncapped_vs_320": divergences,
        "uncapped_full": res_uncapped,
        "cap320_full": res_320,
    }
    (OUT_DIR / "stage1_reproduction.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_extra_ablation(extra_names: List[str]) -> None:
    """Run specific new configs cleanly in isolated subprocesses and merge into existing artifacts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    acc_comp = json.loads((OUT_DIR / "accuracy_comparison.json").read_text(encoding="utf-8"))
    tensor_shapes_summary = json.loads((OUT_DIR / "dbnet_tensor_shapes.json").read_text(encoding="utf-8"))
    gpu_cpu_trace = json.loads((OUT_DIR / "gpu_cpu_execution_trace.json").read_text(encoding="utf-8"))
    exp_cfg_payload = json.loads((OUT_DIR / "experiment_configurations.json").read_text(encoding="utf-8"))

    # Load existing CSV rows (filtering out configs being refreshed)
    drop_set = set(extra_names)
    lat_rows = [r for r in csv.DictReader((OUT_DIR / "latency_comparison.csv").open("r", encoding="utf-8")) if r["config_name"] not in drop_set]
    plate_rows_by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for ds_key, csv_name in (
        ("lowlight", "lowlight_per_plate_results.csv"),
        ("clean", "clean_per_plate_results.csv"),
        ("motion_blur", "motion_blur_per_plate_results.csv"),
    ):
        plate_rows_by_ds[ds_key] = [
            r for r in csv.DictReader((OUT_DIR / csv_name).open("r", encoding="utf-8")) if r["config_name"] not in drop_set
        ]

    plate_fields = [
        "config_name", "dataset", "plate_idx", "ground_truth", "orig_padded_hw", "xml_bbox_wh",
        "orig_padded_sha256", "aspect_ratio_wh", "orig_clean_luminance", "eval_luminance",
        "eval_contrast_std", "eval_sharpness_lap", "predicted", "raw_text", "raw_clean",
        "normalized_text", "pass0_raw_clean", "pass0_exact_match", "exact_match", "raw_exact_match",
        "cer", "raw_cer", "char_diff", "confidence", "recognition_status", "validation_reason",
        "retry_count", "dbnet_final_tensor_shape", "dbnet_final_bucket_shape",
        "aspect_distortion_pct", "execution_backend", "execution_device", "used_cpu_fallback",
        "total_ms", "pass0_ms", "retry_ms", "det_pre_ms", "det_infer_ms", "rec_infer_ms",
    ]
    lat_fields = [
        "config_name", "dataset", "cap", "preprocess", "bucket_layout", "power_status",
        "cold_first_infer_ms", "warmup_ms", "exact_matches", "exact_pct", "raw_exact_matches",
        "cer", "raw_cer", "unreadable_count", "det_empty_boxes_count",
        "det_gpu_calls", "det_cpu_fallback_calls", "det_gpu_coverage_pct",
        "rec_gpu_calls", "rec_cpu_fallback_calls", "rec_gpu_coverage_pct",
        "max_aspect_distortion_pct", "mean_aspect_distortion_pct",
        "mean_total_ms", "p50_total_ms", "p95_total_ms", "mean_pass0_ms", "mean_retry_ms",
        "mean_det_pre_ms", "mean_det_infer_ms", "mean_rec_infer_ms",
        "peak_working_set_mb", "private_committed_end_mb",
    ]

    for cfg_name in extra_names:
        print(f"Running isolated config: {cfg_name} ...", flush=True)
        wd = _spawn_worker_config(cfg_name)
        tmp = OUT_DIR / f"_worker_{cfg_name}.json"
        if tmp.exists():
            tmp.unlink()
        spec_orig = EXPERIMENT_SPECS[cfg_name]
        exp_cfg_payload["experiments"][cfg_name] = {
            **{kk: vv for kk, vv in spec_orig.items() if kk != "buckets"},
            "buckets": [list(b) for b in spec_orig["buckets"]],
        }
        spec = wd["spec"]
        acc_comp["configs"][cfg_name] = {
            "spec": spec,
            "buckets": wd["static_det_buckets"],
            "memory": wd["memory"],
            "cold_first_infer_ms": wd["cold_first_infer_ms"],
            "warmup_ms": wd["warmup_ms"],
            "power_start": wd["power_start"],
            "power_end": wd["power_end"],
            "datasets": {},
        }
        tensor_shapes_summary[cfg_name] = {}
        gpu_cpu_trace[cfg_name] = {}
        for ds in ("lowlight", "clean", "motion_blur"):
            ds_obj = wd["datasets"][ds]
            st = ds_obj["execution_stats"]
            print(
                f"  [{cfg_name}][{ds}] exact={ds_obj['exact_matches']}/25 ({ds_obj['exact_pct']}%) "
                f"raw={ds_obj['raw_exact_matches']}/25 cer={ds_obj['cer']} "
                f"det_gpu={st['det_gpu_calls']} det_fb={st['det_cpu_fallback_calls']} "
                f"({st['det_gpu_coverage_pct']}%) mean={ds_obj['mean_total_ms']}ms p95={ds_obj['p95_total_ms']}ms",
                flush=True,
            )
            lat_rows.append({
                "config_name": cfg_name,
                "dataset": ds,
                "cap": spec["cap"],
                "preprocess": spec["preprocess"],
                "bucket_layout": spec["bucket_layout"],
                "power_status": wd["power_start"]["battery_status"],
                "cold_first_infer_ms": wd["cold_first_infer_ms"],
                "warmup_ms": wd["warmup_ms"],
                "exact_matches": ds_obj["exact_matches"],
                "exact_pct": ds_obj["exact_pct"],
                "raw_exact_matches": ds_obj["raw_exact_matches"],
                "cer": ds_obj["cer"],
                "raw_cer": ds_obj["raw_cer"],
                "unreadable_count": ds_obj["unreadable_count"],
                "det_empty_boxes_count": ds_obj["det_empty_boxes_count"],
                "det_gpu_calls": st["det_gpu_calls"],
                "det_cpu_fallback_calls": st["det_cpu_fallback_calls"],
                "det_gpu_coverage_pct": st["det_gpu_coverage_pct"],
                "rec_gpu_calls": st["rec_gpu_calls"],
                "rec_cpu_fallback_calls": st["rec_cpu_fallback_calls"],
                "rec_gpu_coverage_pct": st["rec_gpu_coverage_pct"],
                "max_aspect_distortion_pct": ds_obj["max_aspect_distortion_pct"],
                "mean_aspect_distortion_pct": ds_obj["mean_aspect_distortion_pct"],
                "mean_total_ms": ds_obj["mean_total_ms"],
                "p50_total_ms": ds_obj["p50_total_ms"],
                "p95_total_ms": ds_obj["p95_total_ms"],
                "mean_pass0_ms": ds_obj["mean_pass0_ms"],
                "mean_retry_ms": ds_obj["mean_retry_ms"],
                "mean_det_pre_ms": ds_obj["mean_det_pre_ms"],
                "mean_det_infer_ms": ds_obj["mean_det_infer_ms"],
                "mean_rec_infer_ms": ds_obj["mean_rec_infer_ms"],
                "peak_working_set_mb": wd["memory"]["peak_working_set_mb"],
                "private_committed_end_mb": wd["memory"]["private_committed_end_mb"],
            })
            for pr in ds_obj["per_plate"]:
                flat = dict(pr)
                for lk in ("orig_padded_hw", "xml_bbox_wh", "dbnet_final_tensor_shape", "dbnet_final_bucket_shape"):
                    flat[lk] = json.dumps(flat.get(lk))
                plate_rows_by_ds[ds].append(flat)
            acc_comp["configs"][cfg_name]["datasets"][ds] = {
                k: v for k, v in ds_obj.items() if k not in ("per_plate", "det_trace")
            }
            shape_counts: Dict[str, int] = {}
            bkt_counts: Dict[str, int] = {}
            dev_counts: Dict[str, int] = {}
            for tr in ds_obj["det_trace"]:
                tk = str(tuple(tr["tensor_shape"]))
                bk = str(tuple(tr["bucket_shape"])) if tr["bucket_shape"] else "CPU_FALLBACK"
                dk = str(tr["exec_backend"])
                shape_counts[tk] = shape_counts.get(tk, 0) + 1
                bkt_counts[bk] = bkt_counts.get(bk, 0) + 1
                dev_counts[dk] = dev_counts.get(dk, 0) + 1
            tensor_shapes_summary[cfg_name][ds] = {
                "tensor_shapes": shape_counts,
                "buckets_used": bkt_counts,
                "backends_used": dev_counts,
            }
            gpu_cpu_trace[cfg_name][ds] = ds_obj["det_trace"]

    acc_comp["power_end"] = _get_power_info()
    _write_csv(OUT_DIR / "latency_comparison.csv", lat_rows, lat_fields)
    for ds_key, csv_name in (
        ("lowlight", "lowlight_per_plate_results.csv"),
        ("clean", "clean_per_plate_results.csv"),
        ("motion_blur", "motion_blur_per_plate_results.csv"),
    ):
        _write_csv(OUT_DIR / csv_name, plate_rows_by_ds[ds_key], plate_fields)
    (OUT_DIR / "experiment_configurations.json").write_text(json.dumps(exp_cfg_payload, indent=2), encoding="utf-8")
    (OUT_DIR / "accuracy_comparison.json").write_text(json.dumps(acc_comp, indent=2), encoding="utf-8")
    (OUT_DIR / "dbnet_tensor_shapes.json").write_text(json.dumps(tensor_shapes_summary, indent=2), encoding="utf-8")
    (OUT_DIR / "gpu_cpu_execution_trace.json").write_text(json.dumps(gpu_cpu_trace, indent=2), encoding="utf-8")
    print("EXTRA ABLATIONS MERGED! Power end:", acc_comp["power_end"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["stage1", "cold_compile", "worker", "full", "extra_ablation"], default="stage1")
    parser.add_argument("--config", default="E1_320_mod32")
    parser.add_argument("--out-file", default="")
    args = parser.parse_args()

    if args.stage == "stage1":
        run_stage1_reproduce()
    elif args.stage == "cold_compile":
        print("COLD_COMPILE_JSON=" + json.dumps(measure_cold_bucket_compile()))
    elif args.stage == "worker":
        payload = run_worker_config(args.config)
        Path(args.out_file).write_text(json.dumps(payload), encoding="utf-8")
    elif args.stage == "full":
        run_full_matrix()
    elif args.stage == "extra_ablation":
        run_extra_ablation(["E5a_416_mod32_up284", "E5b_416_aspect_up284", "E5c_416_aspect_up284_noh200"])


if __name__ == "__main__":
    main()
