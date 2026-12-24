"""Phase E3-E5 Controlled Ablations: OCR Engines (ORT threads vs OpenVINO CPU/GPU) & Preprocessing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import openvino as ov
import rapidocr_onnxruntime
from rapidocr_onnxruntime import RapidOCR

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ocr_engine import INDIAN_PLATE_REGEX, NumberPlateOCR, compute_cer, levenshtein_distance  # noqa: E402


DATACLUSTER_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval"
GT_JSON = DATACLUSTER_DIR / "ocr_ground_truth.json"
OUT_JSON = ROOT / "results" / "metrics" / "phase_e_ocr_ablations.json"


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


class OpenVINOSessionAdapter:
    """Drop-in replacement for RapidOCR's OrtInferSession using OpenVINO Core."""

    def __init__(
        self,
        onnx_path: Path,
        device: str = "CPU",
        precision_hint: str = "f16",
        static_shape: Optional[Tuple[int, ...]] = None,
    ) -> None:
        self.core = ov.Core()
        self.device = device
        self.static_shape = static_shape
        model = self.core.read_model(str(onnx_path))
        if static_shape is not None:
            model.reshape({model.inputs[0].any_name: list(static_shape)})
        cfg: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if device.upper().startswith("GPU"):
            cfg["INFERENCE_PRECISION_HINT"] = precision_hint
        self.compiled = self.core.compile_model(model, device, cfg)
        self.exec_devices = [str(d) for d in np.atleast_1d(self.compiled.get_property("EXECUTION_DEVICES"))]
        try:
            self.active_precision = str(self.compiled.get_property("INFERENCE_PRECISION_HINT"))
        except Exception:
            self.active_precision = "unknown"
        self.infer_request = self.compiled.create_infer_request()

    def __call__(self, x: np.ndarray) -> List[np.ndarray]:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if self.static_shape is not None and tuple(arr.shape) != tuple(self.static_shape):
            # Support dynamic batch > 1 by running batch=1 slices cleanly when static batch=1
            if self.static_shape[0] == 1 and arr.shape[0] > 1 and arr.shape[1:] == tuple(self.static_shape[1:]):
                outs = [self(arr[i : i + 1])[0] for i in range(arr.shape[0])]
                return [np.concatenate(outs, axis=0)]
            raise ValueError(f"OpenVINO static shape mismatch: expected {self.static_shape}, got {arr.shape}")
        res = self.infer_request.infer({0: arr})
        out = next(iter(res.values()))
        return [np.asarray(out)]


def _eval_engine_cfg(label: str, engine: NumberPlateOCR, gt_rows: List[dict], transform_fn=None) -> Dict[str, Any]:
    engine.warmup()
    lats: List[float] = []
    exact = 0
    edits_sum = 0
    chars_sum = 0
    for r in gt_rows:
        im = cv2.imread(str(ROOT / r["padded_crop_file"]))
        if transform_fn is not None:
            im = transform_fn(im)
        gt = r["ground_truth_text"].strip().upper()
        t0 = time.perf_counter()
        res = engine.recognize(im)
        lats.append((time.perf_counter() - t0) * 1000.0)
        pred = res.text or ""
        if pred == gt:
            exact += 1
        edits_sum += levenshtein_distance(gt, pred)
        chars_sum += len(gt)
    cer = edits_sum / max(1, chars_sum)
    row = {
        "label": label,
        "exact_matches": exact,
        "total": len(gt_rows),
        "exact_accuracy": round(exact / len(gt_rows), 4),
        "cer": round(cer, 4),
        "mean_ms": round(float(np.mean(lats)), 2),
        "p50_ms": round(float(np.median(lats)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
    }
    print(f"  [{label}] Exact={exact}/{len(gt_rows)} ({row['exact_accuracy']*100:.1f}%), CER={row['cer']:.4f}, Mean={row['mean_ms']}ms, P50={row['p50_ms']}ms, P95={row['p95_ms']}ms", flush=True)
    return row


def run_engine_ablations(gt_rows: List[dict]) -> Dict[str, Any]:
    pkg_models = Path(rapidocr_onnxruntime.__file__).parent / "models"
    det_onnx = pkg_models / "ch_PP-OCRv4_det_infer.onnx"
    rec_onnx = pkg_models / "ch_PP-OCRv4_rec_infer.onnx"
    results = []

    print("\n=== PART 1: ENGINE & RUNTIME BACKEND ABLATIONS ===", flush=True)
    for t_cnt in (1, 2, 4, 6):
        eng = NumberPlateOCR(fast_mode=True, det_limit_side_len=320, early_exit_conf=0.80, intra_op_threads=t_cnt)
        results.append(_eval_engine_cfg(f"ort_cpu_threads_{t_cnt}_lim320", eng, gt_rows))

    for lim in (256, 224, 192):
        eng = NumberPlateOCR(fast_mode=True, det_limit_side_len=lim, early_exit_conf=0.80, intra_op_threads=4)
        results.append(_eval_engine_cfg(f"ort_cpu_threads_4_lim{lim}", eng, gt_rows))

    # OpenVINO CPU dynamic (exact RapidOCR det+rec ONNX models)
    t_c0 = time.perf_counter()
    eng_ov_cpu = NumberPlateOCR(fast_mode=True, det_limit_side_len=320, early_exit_conf=0.80, intra_op_threads=4)
    ov_det_cpu = OpenVINOSessionAdapter(det_onnx, device="CPU")
    ov_rec_cpu = OpenVINOSessionAdapter(rec_onnx, device="CPU")
    eng_ov_cpu._engine.text_det.infer = ov_det_cpu
    eng_ov_cpu._engine.text_rec.session = ov_rec_cpu
    compile_ov_cpu_ms = round((time.perf_counter() - t_c0) * 1000.0, 1)
    r_ov_cpu = _eval_engine_cfg("openvino_cpu_det_rec_lim320", eng_ov_cpu, gt_rows)
    r_ov_cpu["compile_ms"] = compile_ov_cpu_ms
    r_ov_cpu["det_exec"] = ov_det_cpu.exec_devices
    r_ov_cpu["rec_exec"] = ov_rec_cpu.exec_devices
    results.append(r_ov_cpu)

    # OpenVINO CPU with static rec [1,3,48,320] + GPU static rec/det check
    try:
        t_g0 = time.perf_counter()
        eng_ov_gpu = NumberPlateOCR(fast_mode=True, det_limit_side_len=320, early_exit_conf=0.80, intra_op_threads=4)
        # Keep det on OV CPU or test OV GPU for rec [1,3,48,320] first!
        ov_rec_gpu = OpenVINOSessionAdapter(rec_onnx, device="GPU", precision_hint="f16", static_shape=(1, 3, 48, 320))
        eng_ov_gpu._engine.text_det.infer = OpenVINOSessionAdapter(det_onnx, device="CPU")
        # Wrap rec to verify exact shape handling on GPU
        orig_call = eng_ov_gpu._engine.text_rec
        eng_ov_gpu._engine.text_rec.session = ov_rec_gpu
        # Patch resize width cap cleanly when wh_ratio > 320/48: clamp img_width via rec_img_shape dynamically if needed
        compile_ov_gpu_ms = round((time.perf_counter() - t_g0) * 1000.0, 1)
        r_ov_hybrid = _eval_engine_cfg("openvino_cpu_det_plus_gpu_fp16_rec_320", eng_ov_gpu, gt_rows)
        r_ov_hybrid["compile_ms"] = compile_ov_gpu_ms
        r_ov_hybrid["rec_exec"] = ov_rec_gpu.exec_devices
        r_ov_hybrid["rec_prec"] = ov_rec_gpu.active_precision
        results.append(r_ov_hybrid)
    except Exception as exc:
        print(f"  [openvino_gpu_rec FAIL]: {exc}", flush=True)
        results.append({"label": "openvino_cpu_det_plus_gpu_fp16_rec_320", "error": str(exc)})

    # Test full GPU (both det padded static [1,3,320,320] and rec static [1,3,48,320])
    for prec in ("f32", "f16"):
        try:
            t_fg0 = time.perf_counter()
            eng_full_gpu = NumberPlateOCR(fast_mode=True, det_limit_side_len=320, early_exit_conf=0.80, intra_op_threads=4)
            ov_det_gpu_base = OpenVINOSessionAdapter(det_onnx, device="GPU", precision_hint=prec, static_shape=(1, 3, 320, 320))
            ov_rec_gpu_base = OpenVINOSessionAdapter(rec_onnx, device="GPU", precision_hint=prec, static_shape=(1, 3, 48, 320))

            class _DetPaddedAdapter:
                def __init__(self, inner):
                    self.inner = inner
                def __call__(self, x):
                    _, _, h, w = x.shape
                    if h <= 320 and w <= 320:
                        pad = np.zeros((1, 3, 320, 320), dtype=np.float32)
                        pad[:, :, :h, :w] = x
                        out = self.inner(pad)[0]
                        return [out[:, :, :h, :w]]
                    return ov_det_cpu(x)

            eng_full_gpu._engine.text_det.infer = _DetPaddedAdapter(ov_det_gpu_base)
            eng_full_gpu._engine.text_rec.session = ov_rec_gpu_base
            r_fg = _eval_engine_cfg(f"openvino_full_gpu_{prec}_det320_rec320", eng_full_gpu, gt_rows)
            r_fg["compile_ms"] = round((time.perf_counter() - t_fg0) * 1000.0, 1)
            r_fg["det_exec"] = ov_det_gpu_base.exec_devices
            r_fg["rec_exec"] = ov_rec_gpu_base.exec_devices
            results.append(r_fg)
        except Exception as exc:
            print(f"  [openvino_full_gpu_{prec} FAIL]: {exc}", flush=True)
            results.append({"label": f"openvino_full_gpu_{prec}_det320_rec320", "error": str(exc)})

    return {"engine_ablations": results}


def run_preprocessing_ablations(gt_rows: List[dict]) -> Dict[str, Any]:
    """Compare individual preprocessing transforms cleanly using fast OpenVINO CPU session."""
    print("\n=== PART 2: PREPROCESSING ABLATIONS (Clean, Low-Light, Motion-Blur) ===", flush=True)
    pkg_models = Path(rapidocr_onnxruntime.__file__).parent / "models"
    ov_det = OpenVINOSessionAdapter(pkg_models / "ch_PP-OCRv4_det_infer.onnx", device="CPU")
    ov_rec = OpenVINOSessionAdapter(pkg_models / "ch_PP-OCRv4_rec_infer.onnx", device="CPU")

    def _make_engine(**kwargs) -> NumberPlateOCR:
        eng = NumberPlateOCR(fast_mode=True, det_limit_side_len=320, early_exit_conf=0.80, **kwargs)
        eng._engine.text_det.infer = ov_det
        eng._engine.text_rec.session = ov_rec
        return eng

    def _run_transform_variant(name: str, prep_fn, dataset_fn=None) -> Dict[str, Any]:
        eng = _make_engine()
        exact = 0
        edits = 0
        chars = 0
        lats = []
        details = []
        for r in gt_rows:
            im = cv2.imread(str(ROOT / r["padded_crop_file"]))
            if dataset_fn is not None:
                im = dataset_fn(im)
            gt = r["ground_truth_text"].strip().upper()
            t0 = time.perf_counter()
            proc_im = prep_fn(im, eng)
            raw_txt, conf, n_rows = eng._run_rapidocr_candidate(proc_im)
            toks = [t for t in raw_txt.split() if t]
            clean = eng._extract_best_from_tokens(toks) if toks else eng._clean_plate_text(raw_txt)
            pred = clean if (clean and 4 <= len(clean) <= 12 and conf >= 0.45) else ""
            lats.append((time.perf_counter() - t0) * 1000.0)
            if pred == gt:
                exact += 1
            else:
                details.append((gt, pred, raw_txt, round(conf, 3)))
            edits += levenshtein_distance(gt, pred)
            chars += len(gt)
        cer = edits / max(1, chars)
        out = {
            "variant": name,
            "exact": exact,
            "exact_acc": round(exact / len(gt_rows), 4),
            "cer": round(cer, 4),
            "mean_ms": round(float(np.mean(lats)), 2),
            "misses": details,
        }
        print(f"  [{name}] Exact={exact}/{len(gt_rows)} ({out['exact_acc']*100:.1f}%), CER={cer:.4f}, Mean={out['mean_ms']}ms | misses={[(m[0], m[1]) for m in details]}", flush=True)
        return out

    def p_orig_border(im, eng):
        up, _ = eng._resize_to_target_range(im)
        return cv2.copyMakeBorder(up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    def p_raw_no_resize(im, eng):
        return cv2.copyMakeBorder(im, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    def p_gray_border(im, eng):
        up, _ = eng._resize_to_target_range(im)
        g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        return cv2.copyMakeBorder(bgr, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    def p_clahe_only(im, eng):
        up, _ = eng._resize_to_target_range(im)
        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = eng._clahe.apply(l)
        bgr = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
        return cv2.copyMakeBorder(bgr, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    def p_clahe_unsharp_cur(im, eng):
        out, _ = eng.preprocess_crop(im)
        return out

    def p_sharpen_only(im, eng):
        up, _ = eng._resize_to_target_range(im)
        bl = cv2.GaussianBlur(up, (0, 0), sigmaX=1.1)
        sh = cv2.addWeighted(up, 1.35, bl, -0.35, 0)
        return cv2.copyMakeBorder(sh, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    def p_otsu(im, eng):
        up, _ = eng._resize_to_target_range(im)
        g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bgr = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        return cv2.copyMakeBorder(bgr, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    def p_adaptive(im, eng):
        up, _ = eng._resize_to_target_range(im)
        g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 7)
        bgr = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        return cv2.copyMakeBorder(bgr, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    def p_denoise_clahe(im, eng):
        up, _ = eng._resize_to_target_range(im)
        den = cv2.bilateralFilter(up, 5, 45, 45)
        lab = cv2.cvtColor(den, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        bgr = cv2.cvtColor(cv2.merge([eng._clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)
        return cv2.copyMakeBorder(bgr, 18, 18, 18, 18, cv2.BORDER_REPLICATE)

    variants = [
        ("P0_raw_no_resize_border", p_raw_no_resize),
        ("P1_upscale_border_only", p_orig_border),
        ("P2_gray_upscale_border", p_gray_border),
        ("P3_clahe_no_unsharp", p_clahe_only),
        ("P4_sharpen_only", p_sharpen_only),
        ("P5_current_clahe_unsharp_deskew", p_clahe_unsharp_cur),
        ("P6_otsu_thresh", p_otsu),
        ("P7_adaptive_thresh", p_adaptive),
        ("P8_bilateral_denoise_clahe", p_denoise_clahe),
    ]

    clean_res = [_run_transform_variant(f"clean_{n}", fn) for n, fn in variants]
    low_res = [_run_transform_variant(f"low_light_{n}", fn, _apply_low_light) for n, fn in variants[:6] + [variants[8]]]
    blur_res = [_run_transform_variant(f"blur_{n}", fn, _apply_motion_blur) for n, fn in variants[:6]]

    return {"clean": clean_res, "low_light": low_res, "motion_blur": blur_res}


def main() -> None:
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    out = {}
    out.update(run_engine_ablations(gt_rows))
    out.update(run_preprocessing_ablations(gt_rows))
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved ablations -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
