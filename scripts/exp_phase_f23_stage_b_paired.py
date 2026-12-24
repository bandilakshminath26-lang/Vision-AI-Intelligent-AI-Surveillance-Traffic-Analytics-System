"""Paired steady-state A/B micro & E2E verification for Phase F2.3 Stage B experiments.

Eliminates laptop cold-to-warm PL2/PL1 thermal drift by warming up the iGPU first and then
interleaving Control (A) vs Variant (B) measurements back-to-back under identical thermal state.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import openvino as ov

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
    METRICS_DIR,
    _eval_ocr_datasets,
    _get_power_info,
    _install_b2,
    _run_video_pipeline_common,
)
from src import ocr_engine as ocr_mod  # noqa: E402
from src.ocr_engine import NumberPlateOCR, OCRResult, _OpenVINOOCRSessAdapter, _extract_onnx_character_list  # noqa: E402


def _bench_paired_ocr_ab():
    ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
    ocr.warmup()
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    imgs_clean = [cv2.imread(str(ROOT / r["padded_crop_file"])) for r in gt_rows]
    imgs_ll = [_apply_low_light(im) for im in imgs_clean]
    imgs_mb = [_apply_motion_blur(im) for im in imgs_clean]
    all_75 = imgs_ll + imgs_clean + imgs_mb

    # Settle iGPU clocks to steady state
    for im in imgs_clean[:10]:
        ocr.recognize(im)

    # 1. Paired micro-bench B3 (Orig Float64 norm vs Float32 math vs Float32 LUT) across 20 rounds x 75 crops
    op = ocr._det_preprocess_op
    inner = op.inner
    mean_f32 = np.asarray(inner.mean, dtype=np.float32).reshape(1, 1, 3)
    std_f32 = np.asarray(inner.std, dtype=np.float32).reshape(1, 1, 3)
    scale_f32 = np.float32(1.0 / 255.0)
    alpha_f32 = (scale_f32 / std_f32).astype(np.float32)
    beta_f32 = (-mean_f32 / std_f32).astype(np.float32)
    lut_f32 = ((np.arange(256, dtype=np.float32) * scale_f32 - mean_f32[0, 0, 0]) / std_f32[0, 0, 0]).astype(np.float32)

    pre_resized = []
    for im in all_75:
        sc, _ = ocr._resize_to_target_range(im)
        h, w = sc.shape[:2]
        if max(h, w) > op.max_side:
            r = float(op.max_side) / float(max(h, w))
            sc = cv2.resize(sc, (max(16, int(round(w * r))), max(16, int(round(h * r)))), interpolation=cv2.INTER_AREA)
        pre_resized.append(sc)

    b3_t = {"orig_ms": [], "f32_math_ms": [], "f32_lut_ms": []}
    for _ in range(15):
        t0 = time.perf_counter()
        for sc in pre_resized:
            _ = np.expand_dims(inner.permute(inner.normalize(sc)), axis=0).astype(np.float32)
        b3_t["orig_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for sc in pre_resized:
            norm = sc.astype(np.float32)
            norm *= alpha_f32
            norm += beta_f32
            _ = np.ascontiguousarray(norm.transpose((2, 0, 1))[np.newaxis, ...])
        b3_t["f32_math_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for sc in pre_resized:
            _ = np.ascontiguousarray(lut_f32[sc].transpose((2, 0, 1))[np.newaxis, ...])
        b3_t["f32_lut_ms"].append((time.perf_counter() - t0) * 1000.0)

    # 2. Paired micro-bench B4 (CV_64F vs CV_32F + meanStdDev blur/luma across 15 alternating rounds x 75 crops)
    b4_t = {"cv64_ms": [], "cv32_ms": []}
    for _ in range(15):
        t0 = time.perf_counter()
        for im in all_75:
            gq = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            _ = float(cv2.Laplacian(gq, cv2.CV_64F).var())
            _ = float(np.mean(gq))
        b4_t["cv64_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for im in all_75:
            gq = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gq, cv2.CV_32F)
            _, st = cv2.meanStdDev(lap)
            _ = float(st[0, 0] ** 2)
            _ = float(cv2.mean(gq)[0])
        b4_t["cv32_ms"].append((time.perf_counter() - t0) * 1000.0)

    # 3. Paired B2 (Orig Eager vs B2a Lazy Pow vs B2b Lazy LUT) end-to-end across 5 alternating rounds x 75 crops
    orig_recognize = ocr.recognize
    gamma_lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
    b2_t = {"orig_75_ms": [], "lazy_pow_75_ms": [], "lazy_lut_75_ms": []}
    for _ in range(4):
        ocr.recognize = orig_recognize
        t0 = time.perf_counter()
        for im in all_75:
            ocr.recognize(im)
        b2_t["orig_75_ms"].append((time.perf_counter() - t0) * 1000.0)

        _install_b2(ocr, use_lut=False)
        t0 = time.perf_counter()
        for im in all_75:
            ocr.recognize(im)
        b2_t["lazy_pow_75_ms"].append((time.perf_counter() - t0) * 1000.0)

        _install_b2(ocr, use_lut=True)
        t0 = time.perf_counter()
        for im in all_75:
            ocr.recognize(im)
        b2_t["lazy_lut_75_ms"].append((time.perf_counter() - t0) * 1000.0)
    ocr.recognize = orig_recognize

    # 4. Paired B6 (Orig np.zeros vs Persistent Buffer vs Direct Tensor) across 5 alternating rounds on all 75 preprocessed DBNet+CRNN calls
    det_ad = ocr._ov_det_adapter
    rec_ad = ocr._ov_rec_adapter
    orig_det_infer = det_ad.__call__
    orig_rec_infer = rec_ad.__call__
    det_bufs = {tuple(sh): np.zeros(sh, dtype=np.float32) for sh in det_ad.static_buckets}
    rec_bufs = {tuple(sh): np.zeros(sh, dtype=np.float32) for sh in rec_ad.static_buckets}
    det_prev_hw = {}
    rec_prev_w = {}

    # Capture real 75 DBNet input tensors and 75 CRNN input tensors
    captured_det_x = []
    captured_rec_x = []

    def _cap_det(x):
        captured_det_x.append(x.copy())
        return orig_det_infer(x)

    def _cap_rec(x):
        captured_rec_x.append(x.copy())
        return orig_rec_infer(x)

    ocr._engine.text_det.infer = _cap_det
    ocr._engine.text_rec.session = _cap_rec
    for im in all_75:
        ocr.recognize(im)
    ocr._engine.text_det.infer = det_ad
    ocr._engine.text_rec.session = rec_ad

    b6_t = {"orig_det_ms": [], "persist_det_ms": [], "direct_det_ms": [], "orig_rec_ms": [], "persist_rec_ms": [], "direct_rec_ms": []}

    def _run_det_persist(x):
        arr = x if (x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
        h, w = arr.shape[2], arr.shape[3]
        chosen = next(tuple(sh) for sh in det_ad.static_buckets if sh[2] >= h and sh[3] >= w)
        buf = det_bufs[chosen]
        ph, pw = det_prev_hw.get(chosen, chosen[2:])
        if ph > h:
            buf[:, :, h:ph, :pw] = 0.0
        if pw > w:
            buf[:, :, :min(ph, h), w:pw] = 0.0
        buf[:, :, :h, :w] = arr
        det_prev_hw[chosen] = (h, w)
        out = np.asarray(next(iter(det_ad._reqs[chosen].infer({0: buf}).values())))
        return out[:, :, :h, :w].copy()

    def _run_det_direct(x):
        arr = x if (x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
        h, w = arr.shape[2], arr.shape[3]
        chosen = next(tuple(sh) for sh in det_ad.static_buckets if sh[2] >= h and sh[3] >= w)
        req = det_ad._reqs[chosen]
        buf = req.get_input_tensor(0).data
        ph, pw = det_prev_hw.get(chosen, chosen[2:])
        if ph > h:
            buf[:, :, h:ph, :pw] = 0.0
        if pw > w:
            buf[:, :, :min(ph, h), w:pw] = 0.0
        buf[:, :, :h, :w] = arr
        det_prev_hw[chosen] = (h, w)
        req.infer()
        return np.array(req.get_output_tensor(0).data[:, :, :h, :w], copy=True)

    def _run_rec_persist(x):
        arr = x if (x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
        n, _, h, w = arr.shape
        outs = []
        for i in range(n):
            sub = arr[i : i + 1]
            chosen = next(tuple(sh) for sh in rec_ad.static_buckets if sh[2] == h and sh[3] >= w)
            buf = rec_bufs[chosen]
            pw = rec_prev_w.get(chosen, chosen[3])
            if pw > w:
                buf[:, :, :, w:pw] = 0.0
            buf[:, :, :h, :w] = sub
            rec_prev_w[chosen] = w
            out = np.asarray(next(iter(rec_ad._reqs[chosen].infer({0: buf}).values())))
            ts = max(1, int(round(out.shape[1] * (w / float(chosen[3])))))
            outs.append(out[:, :ts, :].copy())
        return outs

    def _run_rec_direct(x):
        arr = x if (x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
        n, _, h, w = arr.shape
        outs = []
        for i in range(n):
            sub = arr[i : i + 1]
            chosen = next(tuple(sh) for sh in rec_ad.static_buckets if sh[2] == h and sh[3] >= w)
            req = rec_ad._reqs[chosen]
            buf = req.get_input_tensor(0).data
            pw = rec_prev_w.get(chosen, chosen[3])
            if pw > w:
                buf[:, :, :, w:pw] = 0.0
            buf[:, :, :h, :w] = sub
            rec_prev_w[chosen] = w
            req.infer()
            out = np.asarray(req.get_output_tensor(0).data)
            ts = max(1, int(round(out.shape[1] * (w / float(chosen[3])))))
            outs.append(out[:, :ts, :].copy())
        return outs

    for _ in range(5):
        t0 = time.perf_counter()
        for x in captured_det_x:
            orig_det_infer(x)
        b6_t["orig_det_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for x in captured_det_x:
            _run_det_persist(x)
        b6_t["persist_det_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for x in captured_det_x:
            _run_det_direct(x)
        b6_t["direct_det_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for x in captured_rec_x:
            orig_rec_infer(x)
        b6_t["orig_rec_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for x in captured_rec_x:
            _run_rec_persist(x)
        b6_t["persist_rec_ms"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        for x in captured_rec_x:
            _run_rec_direct(x)
        b6_t["direct_rec_ms"].append((time.perf_counter() - t0) * 1000.0)

    def _stats(arr):
        return {
            "median_ms": round(float(np.median(arr)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
            "min_ms": round(float(np.min(arr)), 2),
        }

    return {
        "b3_det_norm_75crops": {k: _stats(v) for k, v in b3_t.items()},
        "b4_blur_luma_75crops": {k: _stats(v) for k, v in b4_t.items()},
        "b2_e2e_75crops": {k: _stats(v) for k, v in b2_t.items()},
        "b6_det_and_rec_tensor_paths": {
            "det_tensors_count": len(captured_det_x),
            "rec_tensors_count": len(captured_rec_x),
            **{k: _stats(v) for k, v in b6_t.items()},
        },
    }


def _bench_paired_video_ab():
    # Alternating C0_video vs B1 inside steady thermal state (2 rounds each: C0, B1, C0, B1)
    runs = []
    for tag, fix in [("C0_r1", False), ("B1_r1", True), ("C0_r2", False), ("B1_r2", True)]:
        res = _run_video_pipeline_common(tag, fix_negative_cache=fix)
        runs.append({
            "tag": tag,
            "fps": res["processing_fps"],
            "frame_ms": res["mean_frame_latency_ms"],
            "obj_det_ms": res["mean_obj_det_ms"],
            "plate_det_ms": res["mean_plate_det_ms"],
            "ocr_ms": res["mean_ocr_ms"],
            "actual_ocr_executions": res["actual_ocr_executions"],
            "pos_hits": res["positive_cache_hits"],
            "neg_hits": res["negative_cache_hits"],
            "retry_count": res["retry_count"],
            "tracks": res["recognized_tracks"],
        })
    return runs


def _bench_paired_init_ab():
    # Alternating cold subprocess init timings: Orig vs B5 (3 alternating pairs)
    cmd_orig = (
        "import sys, time; sys.path.insert(0, 'AI-VISION-SYSTEM'); "
        "from src.ocr_engine import NumberPlateOCR; "
        "t0=time.perf_counter(); o=NumberPlateOCR(ocr_runtime='ov_gpu', fast_mode=True, strict_gpu=True); "
        "t1=time.perf_counter(); w=o.warmup(); print(round((t1-t0)*1000,2), round(w,2))"
    )
    cmd_b5 = (
        "import sys, time; sys.path.insert(0, 'AI-VISION-SYSTEM'); "
        "import scripts.exp_phase_f23_stage_b as b; "
        "from src import ocr_engine as m; import openvino as ov; "
        "t0=time.perf_counter(); r=b.run_exp_b5(); print(r['init_ms'], r['warmup_ms'])"
    )
    orig_inits, b5_inits = [], []
    # Quick alternate subprocesses via python inline using run_exp helpers cleanly
    for i in range(3):
        p1 = subprocess.check_output([sys.executable, str(ROOT / "scripts" / "exp_phase_f23_stage_b.py"), "--exp", "C0"], cwd=str(ROOT), text=True)
        d1 = json.loads((METRICS_DIR / "C0.json").read_text(encoding="utf-8"))
        orig_inits.append({"init_ms": d1["init_ms"], "warmup_ms": d1["warmup_ms"], "peak_ws_mb": d1["mem"]["post_init"]["peak_ws_mb"], "priv_mb": d1["mem"]["post_init"]["priv_mb"]})

        p2 = subprocess.check_output([sys.executable, str(ROOT / "scripts" / "exp_phase_f23_stage_b.py"), "--exp", "B5"], cwd=str(ROOT), text=True)
        d2 = json.loads((METRICS_DIR / "B5.json").read_text(encoding="utf-8"))
        b5_inits.append({"init_ms": d2["init_ms"], "warmup_ms": d2["warmup_ms"], "peak_ws_mb": d2["mem"]["post_init"]["peak_ws_mb"], "priv_mb": d2["mem"]["post_init"]["priv_mb"]})
    return {"orig_trials": orig_inits, "b5_trials": b5_inits}


def main():
    power = _get_power_info()
    assert power["battery_status"] == 2, f"AC power required: {power}"

    print(">>> Re-running fixed B2b standalone check <<<", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "exp_phase_f23_stage_b.py"), "--exp", "B2b"], cwd=str(ROOT), check=True)

    print(">>> Running Paired OCR A/B steady-state bench <<<", flush=True)
    ocr_paired = _bench_paired_ocr_ab()

    print(">>> Running Paired Video B1 vs C0_video steady-state bench <<<", flush=True)
    vid_paired = _bench_paired_video_ab()

    print(">>> Running Paired Cold Init B5 vs C0 (3 alternating subprocess pairs) <<<", flush=True)
    init_paired = _bench_paired_init_ab()

    out = {
        "power": _get_power_info(),
        "ocr_paired": ocr_paired,
        "video_paired": vid_paired,
        "init_paired": init_paired,
    }
    out_p = METRICS_DIR / "stage_b_paired.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
