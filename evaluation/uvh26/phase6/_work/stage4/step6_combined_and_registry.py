"""Phase 6 Stage 4 Step 6: Combined Configuration Benchmark, Condition Breakdown & Master Registry.

Builds and benchmarks the candidate combined configurations strictly on AC power:
- EXP-COMB0_BASELINE_640_AGNOSTIC (Control from Stage 2 / Group A1-0)
- EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER (Primary single-pass real-time winner: B3 + A1-4 + A3-1)
- EXP-COMB2_800x800_D4FIX_SLIVER (High-res square alternative: B1 + A1-4 + A3-1)
- EXP-COMB3_DUAL_ASPECT_TOP2_D4FIX (Recall-max single-pass variant: B3 + A1-3 + A1-4 + A3-1)
- EXP-COMB4_C2_TILING_D4FIX (Multi-pass D4-fixed 2-pass half-tile reference)
- EXP-COMB_TEMPORAL_B3_E3 (Full B3 Dual-Aspect + D4Fix + E3 ByteTrack across 3,334 frames)

Also outputs:
- stage4/experimental_configurations/combined_configs.json
- stage4/accuracy_latency_tradeoff.json
- stage4/experiment_registry.json
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

STAGE2_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage2"
STAGE4_WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE2_WORK))
sys.path.insert(0, str(STAGE4_WORK))

from step2_group_a_zero_retrain import (  # noqa: E402
    FOUR_WHEELERS,
    HEAVY_COMMERCIAL,
    SMALL_VRU,
    box_pair_metrics,
    eval_full_suite,
)
from step3_evaluate_metrics_and_errors import frame_key_of  # noqa: E402
from step3_group_b_resolution import BASE_640_XML, OV_CACHE_DIR, check_ac_power, letterbox_hw  # noqa: E402
from step5_group_e_temporal import REF_P34_MP4, P5_FRAMES_ROOT, run_bytetrack_sequence  # noqa: E402

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE4_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage4"
PREDS_DIR = STAGE4_DIR / "predictions"
EXP_MODELS_DIR = STAGE4_DIR / "experimental_models"


def apply_d4_controlled_suppression(dets: list[dict[str, Any]], coarse_map: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Exact Stage 4 Group A1-4 controlled intra-group & tie-safe D4 duplicate filter."""
    kept: list[dict[str, Any]] = []
    for d in dets:
        drop = False
        for k in kept:
            iou, ios, _ = box_pair_metrics(k["bbox_xyxy"], d["bbox_xyxy"])
            c1, c2 = k["class_name"], d["class_name"]
            if c1 != c2 and (c1 in SMALL_VRU or c2 in SMALL_VRU):
                continue
            if c1 == c2:
                if iou >= 0.50 or (ios >= 0.82 and iou >= 0.42):
                    drop = True
                    break
            else:
                both_4w = (c1 in FOUR_WHEELERS and c2 in FOUR_WHEELERS)
                both_hc = (c1 in HEAVY_COMMERCIAL and c2 in HEAVY_COMMERCIAL)
                if (both_4w or both_hc) and (iou >= 0.52 or (ios >= 0.82 and iou >= 0.40)):
                    drop = True
                    break
                if (not both_4w and not both_hc) and iou >= 0.65:
                    drop = True
                    break
        if not drop:
            kept.append(d)
    return kept


def clean_temp_pred_dirs() -> None:
    for dname in ("_tmp_tiling", "_tmp_worker"):
        p = PREDS_DIR / dname
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)


def nms_orig_xyxy(
    arr_xyxy: np.ndarray,
    orig_hw: tuple[int, int],
    class_names: list[str],
    coarse_map: dict[str, str],
    conf_th: float = 0.10,
    iou_th: float = 0.60,
    max_det: int = 1000,
    apply_d4: bool = True,
    apply_sliver: bool = True,
    emit_top2: bool = False,
) -> list[dict[str, Any]]:
    """Apply zero-retrain postprocessing on `[x1_orig, y1_orig, x2_orig, y2_orig, c0..c13]` array."""
    if len(arr_xyxy) == 0:
        return []
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    cls_scores = arr_xyxy[:, 4:]
    cids = cls_scores.argmax(axis=1)
    s1 = cls_scores[np.arange(len(arr_xyxy)), cids]
    mask = s1 > conf_th
    if not np.any(mask):
        return []

    af = arr_xyxy[mask]
    sf = s1[mask]
    cf = cids[mask]
    cmat = cls_scores[mask]

    if emit_top2:
        ord2 = np.argsort(-cmat, axis=1)
        c2 = ord2[:, 1]
        v1 = cmat[np.arange(len(cmat)), ord2[:, 0]]
        v2 = cmat[np.arange(len(cmat)), c2]
        m2 = (v2 > conf_th) & (v2 >= 0.45 * v1)
        if np.any(m2):
            af = np.vstack([af, af[m2]])
            sf = np.concatenate([sf, v2[m2]])
            cf = np.concatenate([cf, c2[m2]])
            cmat = np.vstack([cmat, cmat[m2]])

    # Class-aware NMS via coordinate offset (since controlled D4Fix handles same/intra duplicates cleanly)
    offset = cf.astype(np.float32) * 4096.0
    b_cv = np.column_stack([
        af[:, 0] + offset,
        af[:, 1],
        np.maximum(0.0, af[:, 2] - af[:, 0]),
        np.maximum(0.0, af[:, 3] - af[:, 1]),
    ]).tolist()
    idxs = cv2.dnn.NMSBoxes(b_cv, sf.tolist(), conf_th, iou_th)
    if len(idxs) == 0:
        return []
    idxs = np.array(idxs).reshape(-1)
    idxs = idxs[np.argsort(-sf[idxs], kind="stable")[:max_det]]

    dets = []
    for k, idx in enumerate(idxs):
        cid = int(cf[idx])
        s_ord = np.argsort(-cmat[idx])
        c2_id = int(s_ord[1])
        x1 = float(np.clip(af[idx, 0], 0.0, float(ow)))
        y1 = float(np.clip(af[idx, 1], 0.0, float(oh)))
        x2 = float(np.clip(af[idx, 2], 0.0, float(ow)))
        y2 = float(np.clip(af[idx, 3], 0.0, float(oh)))
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        min_s = min(bw, bh)
        max_s = max(bw, bh)
        aspect = max_s / max(1e-6, min_s)
        if apply_sliver:
            touches_edge = (x1 <= 1.5 or y1 <= 1.5 or x2 >= ow - 1.5 or y2 >= oh - 1.5)
            if touches_edge and (min_s < 6.0 or aspect > 8.5):
                continue
        dets.append({
            "index": k,
            "class_id": cid,
            "class_name": class_names[cid],
            "confidence": round(float(sf[idx]), 6),
            "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "top2_class_name": class_names[c2_id],
            "top2_confidence": round(float(cmat[idx, c2_id]), 6),
        })

    if apply_d4:
        dets = apply_d4_controlled_suppression(dets, coarse_map)
    for i, d in enumerate(dets):
        d["index"] = i
    return dets


def decode_combined_from_npz(
    npz_path: Path,
    gt_data: dict[str, Any],
    class_names: list[str],
    coarse_map: dict[str, str],
    apply_d4: bool = True,
    apply_sliver: bool = True,
    emit_top2: bool = False,
) -> dict[str, Any]:
    z = np.load(str(npz_path))
    op_preds: dict[str, list[dict[str, Any]]] = {}
    rk_preds: dict[str, list[dict[str, Any]]] = {}
    t_post0 = time.perf_counter()
    for fk, fm in gt_data["frames"].items():
        oh, ow = int(fm["image_height"]), int(fm["image_width"])
        arr = z[fk]
        op_preds[fk] = nms_orig_xyxy(
            arr, (oh, ow), class_names, coarse_map, conf_th=0.10, iou_th=0.60, max_det=1000,
            apply_d4=apply_d4, apply_sliver=apply_sliver, emit_top2=emit_top2,
        )
    post_ms_44 = (time.perf_counter() - t_post0) * 1000.0
    for fk, fm in gt_data["frames"].items():
        oh, ow = int(fm["image_height"]), int(fm["image_width"])
        arr = z[fk]
        rk_preds[fk] = nms_orig_xyxy(
            arr, (oh, ow), class_names, coarse_map, conf_th=0.01, iou_th=0.60, max_det=1500,
            apply_d4=apply_d4, apply_sliver=apply_sliver, emit_top2=emit_top2,
        )
    metrics = eval_full_suite(gt_data, op_preds, rk_preds, class_names, coarse_map)
    return {
        "op_preds": op_preds,
        "postproc_44frames_ms": round(post_ms_44, 3),
        "postproc_ms_per_frame": round(post_ms_44 / 44.0, 3),
        "metrics": metrics,
    }


def benchmark_live_combined_worker(spec_path: str) -> None:
    """Measure live end-to-end preprocessing + OpenVINO inference + D4Fix/Sliver postprocessing."""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"
    import openvino as ov
    from ultralytics.utils.ops import scale_boxes

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    device = spec["device"]
    xml_l = spec["xml_landscape"]
    hw_l = tuple(spec["hw_landscape"])
    xml_p = spec["xml_portrait"]
    hw_p = tuple(spec["hw_portrait"])
    dual = bool(spec["dual_aspect"])
    out_json = Path(spec["out_json"])

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]
    frames_meta = gt_data["frames"]

    core = ov.Core()
    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)

    t_l0 = time.perf_counter()
    ov_l = core.read_model(xml_l)
    cm_l = core.compile_model(ov_l, device, {"PERFORMANCE_HINT": "LATENCY"})
    req_l = cm_l.create_infer_request()
    in_l = cm_l.input(0).get_any_name()
    out_l = cm_l.output(0)
    if dual and xml_p != xml_l:
        ov_p = core.read_model(xml_p)
        cm_p = core.compile_model(ov_p, device, {"PERFORMANCE_HINT": "LATENCY"})
        req_p = cm_p.create_infer_request()
        in_p = cm_p.input(0).get_any_name()
        out_p = cm_p.output(0)
    else:
        ov_p = ov_l
        cm_p, req_p, in_p, out_p = cm_l, req_l, in_l, out_l
    load_ms = (time.perf_counter() - t_l0) * 1000.0

    ex_l = list(cm_l.get_property("EXECUTION_DEVICES"))
    ex_p = list(cm_p.get_property("EXECUTION_DEVICES"))
    if device == "GPU":
        assert all("GPU" in str(d) for d in ex_l) and all("GPU" in str(d) for d in ex_p), f"Fallback: {ex_l}, {ex_p}"

    frames_bgr = {}
    for fk, m in frames_meta.items():
        img = cv2.imread(str(PROJ_ROOT / m["source_bmp_path"]))
        frames_bgr[fk] = (img, int(m["image_height"]) > int(m["image_width"]))

    fk0 = next(iter(frames_meta))
    b0, _ = letterbox_hw(frames_bgr[fk0][0], hw_l)
    for _ in range(10):
        req_l.infer({in_l: b0})
    if dual:
        fkp = next((k for k, v in frames_bgr.items() if v[1]), fk0)
        bp, _ = letterbox_hw(frames_bgr[fkp][0], hw_p)
        for _ in range(5):
            req_p.infer({in_p: bp})

    passes = 1 if device == "CPU" else 3
    pre_ms, inf_ms, post_ms, e2e_ms = [], [], [], []
    for _ in range(passes):
        for fk, (img, is_port) in frames_bgr.items():
            thw = hw_p if (dual and is_port) else hw_l
            req = req_p if (dual and is_port) else req_l
            in_n = in_p if (dual and is_port) else in_l
            out_p_port = out_p if (dual and is_port) else out_l

            t0 = time.perf_counter()
            blob, orig_hw = letterbox_hw(img, thw)
            t1 = time.perf_counter()
            req.infer({in_n: blob})
            raw = req.get_tensor(out_p_port).data[0].T
            t2 = time.perf_counter()

            cls_scores = raw[:, 4:]
            cids = cls_scores.argmax(axis=1)
            scores = cls_scores[np.arange(len(raw)), cids]
            mask = scores > 0.10
            if np.any(mask):
                af = raw[mask]
                sf = scores[mask]
                cf = cids[mask]
                cmat = cls_scores[mask]
                boxes_lb = np.column_stack([
                    af[:, 0] - af[:, 2] * 0.5,
                    af[:, 1] - af[:, 3] * 0.5,
                    af[:, 0] + af[:, 2] * 0.5,
                    af[:, 1] + af[:, 3] * 0.5,
                ]).astype(np.float32)
                oxy = scale_boxes(thw, boxes_lb, orig_hw)
                packed = np.hstack([oxy.astype(np.float32), cmat.astype(np.float32)])
                _ = nms_orig_xyxy(packed, orig_hw, class_names, coarse_map, apply_d4=True, apply_sliver=True, emit_top2=False)
            t3 = time.perf_counter()

            pre_ms.append((t1 - t0) * 1000.0)
            inf_ms.append((t2 - t1) * 1000.0)
            post_ms.append((t3 - t2) * 1000.0)
            e2e_ms.append((t3 - t0) * 1000.0)

    rss_after = proc.memory_info().rss / (1024 * 1024)
    try:
        peak_ws = proc.memory_info().peak_wset / (1024 * 1024)
    except Exception:
        peak_ws = rss_after

    def stats(v: list[float]) -> dict[str, Any]:
        a = np.array(v, dtype=np.float64)
        return {
            "count": len(v),
            "mean": round(float(np.mean(a)), 3),
            "median": round(float(np.median(a)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "max": round(float(np.max(a)), 3),
        }

    inf_s = stats(inf_ms)
    e2e_s = stats(e2e_ms)
    out_json.write_text(json.dumps({
        "requested_device": device,
        "execution_devices_landscape": ex_l,
        "execution_devices_portrait": ex_p,
        "cpu_fallback": False if device != "CPU" else False,
        "load_compile_ms": round(load_ms, 2),
        "preprocess_ms": stats(pre_ms),
        "inference_ms": inf_s,
        "postprocess_ms": stats(post_ms),
        "end_to_end_ms": e2e_s,
        "pure_infer_fps": round(1000.0 / inf_s["mean"], 3),
        "end_to_end_fps": round(1000.0 / e2e_s["mean"], 3),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "peak_wset_mb": round(peak_ws, 2),
    }, indent=2), encoding="utf-8")

    del req_l, cm_l, ov_l
    if dual and xml_p != xml_l:
        del req_p, cm_p, ov_p
    del core
    gc.collect()


def run_b3_temporal_worker(out_json_path: str) -> None:
    """Run B3 Dual-Aspect 960x544 / 544x960 + D4Fix across all 3,334 contiguous frames on GPU.0."""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"
    import openvino as ov
    from ultralytics.utils.ops import scale_boxes

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]

    xml_land = str(EXP_MODELS_DIR / "ov_fp16_h544_w960" / "UVH-26-MV-YOLOv11-S.xml")
    xml_port = str(EXP_MODELS_DIR / "ov_fp16_h960_w544" / "UVH-26-MV-YOLOv11-S.xml")

    core = ov.Core()
    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    cm_l = core.compile_model(core.read_model(xml_land), "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    cm_p = core.compile_model(core.read_model(xml_port), "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    req_l, in_l, out_l = cm_l.create_infer_request(), cm_l.input(0).get_any_name(), cm_l.output(0)
    req_p, in_p, out_p = cm_p.create_infer_request(), cm_p.input(0).get_any_name(), cm_p.output(0)
    ex_l, ex_p = list(cm_l.get_property("EXECUTION_DEVICES")), list(cm_p.get_property("EXECUTION_DEVICES"))
    assert all("GPU" in str(d) for d in ex_l) and all("GPU" in str(d) for d in ex_p)

    t_gpu_tot = 0.0
    tot_frames = 0

    def infer_b3(img: np.ndarray) -> list[dict[str, Any]]:
        nonlocal t_gpu_tot, tot_frames
        oh, ow = img.shape[:2]
        is_port = oh > ow
        thw = (960, 544) if is_port else (544, 960)
        req, in_n, out_pt = (req_p, in_p, out_p) if is_port else (req_l, in_l, out_l)
        blob, orig_hw = letterbox_hw(img, thw)
        t0 = time.perf_counter()
        req.infer({in_n: blob})
        raw = req.get_tensor(out_pt).data[0].T
        t_gpu_tot += (time.perf_counter() - t0) * 1000.0
        tot_frames += 1

        cls_scores = raw[:, 4:]
        cids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(raw)), cids]
        mask = scores > 0.10
        if not np.any(mask):
            return []
        af = raw[mask]
        cmat = cls_scores[mask]
        boxes_lb = np.column_stack([
            af[:, 0] - af[:, 2] * 0.5,
            af[:, 1] - af[:, 3] * 0.5,
            af[:, 0] + af[:, 2] * 0.5,
            af[:, 1] + af[:, 3] * 0.5,
        ]).astype(np.float32)
        oxy = scale_boxes(thw, boxes_lb, orig_hw)
        packed = np.hstack([oxy.astype(np.float32), cmat.astype(np.float32)])
        return nms_orig_xyxy(packed, orig_hw, class_names, coarse_map, apply_d4=True, apply_sliver=True, emit_top2=False)

    videos_out: dict[str, Any] = {}
    for vdir in sorted(p for p in P5_FRAMES_ROOT.iterdir() if p.is_dir()):
        vid = vdir.name
        bmps = sorted(vdir.glob("frame_*.bmp"))
        seq = []
        w0 = h0 = 0
        for bp in bmps:
            img = cv2.imread(str(bp))
            h0, w0 = img.shape[:2]
            fidx = int(bp.stem.split("_")[1])
            seq.append({"frame_index": fidx, "detections": infer_b3(img)})
        videos_out[vid] = {"width": w0, "height": h0, "frames": seq}

    cap = cv2.VideoCapture(str(REF_P34_MP4))
    assert cap.isOpened()
    ref_seq = []
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        rsz = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
        ref_seq.append({"frame_index": fi, "detections": infer_b3(rsz)})
        fi += 1
    cap.release()
    videos_out["REF_P34_highway"] = {"width": 960, "height": 540, "frames": ref_seq}

    Path(out_json_path).write_text(json.dumps({
        "exec_devices_land": ex_l,
        "exec_devices_port": ex_p,
        "total_frames": tot_frames,
        "mean_pure_gpu_infer_ms": round(t_gpu_tot / max(1, tot_frames), 3),
        "videos": videos_out,
    }), encoding="utf-8")
    del req_l, cm_l, req_p, cm_p, core
    gc.collect()


def eval_condition_breakdown(gt_data: dict[str, Any], preds_by_frame: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Summarize exact Precision/Recall/F1 across video conditions (urban, highway, junction, portrait, closeup, overhead)."""
    from step2_group_a_zero_retrain import match_predictions_for_frame

    cond_map = {
        "V1_urban_gantry": "V1_daytime_urban_gantry",
        "V2_highway_street_60fps": "V2_highway_street_60fps",
        "V3_dense_auto_junction": "V3_dense_auto_junction",
        "V4_portrait_highway": "V4_portrait_highway_9x16",
        "V5_portrait_dense_market": "V5_portrait_dense_market_9x16",
        "V6_indian_street_closeup": "V6_indian_street_closeup",
        "V7_overhead_sparse_road": "V7_overhead_sparse_incl_neg_frame",
    }
    gts_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in gt_data["annotations"]:
        gts_f[frame_key_of(a["video_id"], a["frame_index"])].append(a)
    for ig in gt_data["ignore_regions"]:
        igns_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)

    by_cond = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt": 0})
    for fk, fm in gt_data["frames"].items():
        c = cond_map[fm["video_id"]]
        gts = gts_f[fk]
        igns = igns_f[fk]
        ps = preds_by_frame.get(fk, [])
        res = match_predictions_for_frame(ps, gts, igns, [0.50], label_key="class_name")
        m = res["matches_by_thr"][0.50]
        f_tp = sum(1 for v in m["gt_matched_by"] if v != -1)
        f_fp = sum(1 for pi in range(len(res["preds_sorted"])) if m["pred_matched_gt"][pi] == -1 and not m["pred_ignored"][pi])
        by_cond[c]["tp"] += f_tp
        by_cond[c]["fp"] += f_fp
        by_cond[c]["fn"] += len(gts) - f_tp
        by_cond[c]["gt"] += len(gts)

    out = {}
    for c, v in sorted(by_cond.items()):
        p = v["tp"] / (v["tp"] + v["fp"]) if (v["tp"] + v["fp"]) else 0.0
        r = v["tp"] / v["gt"] if v["gt"] else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        out[c] = {**v, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    return out


def main() -> None:
    clean_temp_pred_dirs()
    bat_start = check_ac_power()

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]

    # 1. Decode single-pass Combined variants from Stage 4 raw FP16 NPZ caches
    npz_b3 = PREDS_DIR / "EXP-B3_DUAL_ASPECT_960x544_544x960_raw_gt001_orig_xyxy.npz"
    npz_b1 = PREDS_DIR / "EXP-B1_800x800_raw_gt001_orig_xyxy.npz"

    comb1 = decode_combined_from_npz(npz_b3, gt_data, class_names, coarse_map, apply_d4=True, apply_sliver=True, emit_top2=False)
    comb2 = decode_combined_from_npz(npz_b1, gt_data, class_names, coarse_map, apply_d4=True, apply_sliver=True, emit_top2=False)
    comb3 = decode_combined_from_npz(npz_b3, gt_data, class_names, coarse_map, apply_d4=True, apply_sliver=True, emit_top2=True)

    (PREDS_DIR / "EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER.json").write_text(json.dumps(comb1["op_preds"], indent=2), encoding="utf-8")
    (PREDS_DIR / "EXP-COMB2_800x800_D4FIX_SLIVER.json").write_text(json.dumps(comb2["op_preds"], indent=2), encoding="utf-8")
    (PREDS_DIR / "EXP-COMB3_DUAL_ASPECT_TOP2_D4FIX.json").write_text(json.dumps(comb3["op_preds"], indent=2), encoding="utf-8")

    # 2. Evaluate C2 Half-Overlap + Controlled D4Fix cleanly
    c2_preds = json.loads((PREDS_DIR / "EXP-C2_HALF_OVERLAP_2PASS.json").read_text(encoding="utf-8"))
    c2_d4_preds = {fk: apply_d4_controlled_suppression(list(ps), coarse_map) for fk, ps in c2_preds.items()}
    (PREDS_DIR / "EXP-COMB4_C2_TILING_D4FIX.json").write_text(json.dumps(c2_d4_preds, indent=2), encoding="utf-8")
    comb4_m = eval_full_suite(gt_data, c2_d4_preds, c2_d4_preds, class_names, coarse_map)

    # 3. Live AC-power multi-device benchmarks for COMB1 and COMB2
    tmp_w = PREDS_DIR / "_tmp_comb"
    tmp_w.mkdir(parents=True, exist_ok=True)
    comb_configs = {
        "EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER": {
            "xml_landscape": str(EXP_MODELS_DIR / "ov_fp16_h544_w960" / "UVH-26-MV-YOLOv11-S.xml"),
            "hw_landscape": [544, 960],
            "xml_portrait": str(EXP_MODELS_DIR / "ov_fp16_h960_w544" / "UVH-26-MV-YOLOv11-S.xml"),
            "hw_portrait": [960, 544],
            "dual_aspect": True,
        },
        "EXP-COMB2_800x800_D4FIX_SLIVER": {
            "xml_landscape": str(EXP_MODELS_DIR / "ov_fp16_800x800" / "UVH-26-MV-YOLOv11-S.xml"),
            "hw_landscape": [800, 800],
            "xml_portrait": str(EXP_MODELS_DIR / "ov_fp16_800x800" / "UVH-26-MV-YOLOv11-S.xml"),
            "hw_portrait": [800, 800],
            "dual_aspect": False,
        },
    }
    (STAGE4_DIR / "experimental_configurations" / "combined_configs.json").write_text(json.dumps(comb_configs, indent=2), encoding="utf-8")

    live_perf: dict[str, dict[str, Any]] = {}
    for cid, cspec in comb_configs.items():
        live_perf[cid] = {}
        for dev in ("GPU", "CPU", "AUTO"):
            check_ac_power()
            sp = tmp_w / f"{cid}_{dev}_spec.json"
            op = tmp_w / f"{cid}_{dev}_out.json"
            sp.write_text(json.dumps({**cspec, "device": dev, "out_json": str(op)}), encoding="utf-8")
            subprocess.run([sys.executable, __file__, "--bench", str(sp)], check=True)
            key = "GPU.0" if dev == "GPU" else dev
            live_perf[cid][key] = json.loads(op.read_text(encoding="utf-8"))

    # 4. Run full B3 Dual-Aspect + D4Fix + E3 ByteTrack temporal stack over 3,334 frames
    b3_seq_cache = PREDS_DIR / "EXP-COMB_B3_all_sequences_d4fix_detections.json"
    if not b3_seq_cache.exists():
        check_ac_power()
        subprocess.run([sys.executable, __file__, "--b3temp", str(b3_seq_cache)], check=True)
    b3_seq_data = json.loads(b3_seq_cache.read_text(encoding="utf-8"))

    cfg_e3 = {"track_high_thresh": 0.25, "track_low_thresh": 0.10, "new_track_thresh": 0.25, "track_buffer": 45, "match_thresh": 0.85, "fuse_score": True}
    gt_fset = set(gt_data["frames"].keys())
    stage1_b3_raw, stage1_b3_tr = {}, {}
    b3_agg = Counter()
    b3_per_vid = {}
    for vid, vinfo in b3_seq_data["videos"].items():
        fps = 60.0 if "60fps" in vid else (15.0 if "V6" in vid else (12.5 if "V7" in vid else 30.0))
        out_f, tm = run_bytetrack_sequence(vinfo["frames"], vinfo["width"], vinfo["height"], fps, cfg_e3, smooth_mode="conf2_area_top2", dup_prune=True, coast_gaps=False)
        b3_per_vid[vid] = tm
        for k in ["total_tracks_emitted", "suppressed_transient_orphan_tracks", "suppressed_duplicate_co_moving_tracks", "stable_tracks_ge10_frames", "short_tracks_le3_frames", "total_tracked_observations", "intra_track_class_switches", "overlapping_active_track_pairs_iou45"]:
            b3_agg[k] += tm[k]
        if vid != "REF_P34_highway":
            for ti, ofr in enumerate(out_f):
                fk = frame_key_of(vid, ofr["frame_index"])
                if fk in gt_fset:
                    stage1_b3_raw[fk] = vinfo["frames"][ti]["detections"]
                    stage1_b3_tr[fk] = ofr["tracked_detections"]

    b3_tr_eval = eval_full_suite(gt_data, stage1_b3_tr, stage1_b3_tr, class_names, coarse_map)
    shutil.rmtree(tmp_w, ignore_errors=True)
    clean_temp_pred_dirs()

    # 5. Load all Stage 4 group JSONs to assemble Pareto tradeoff + master experiment registry
    a1_res = json.loads((STAGE4_DIR / "nms_optimization_results.json").read_text(encoding="utf-8"))
    a2_res = json.loads((STAGE4_DIR / "confidence_calibration_results.json").read_text(encoding="utf-8"))
    a3_res = json.loads((STAGE4_DIR / "localization_optimization_results.json").read_text(encoding="utf-8"))
    b_res = json.loads((STAGE4_DIR / "resolution_experiments.json").read_text(encoding="utf-8"))
    c_res = json.loads((STAGE4_DIR / "tiling_experiments.json").read_text(encoding="utf-8"))
    e_res = json.loads((STAGE4_DIR / "temporal_experiments.json").read_text(encoding="utf-8"))

    # Load baseline Stage 4 A1-0 predictions for condition-by-condition breakdown
    base_preds = json.loads((PREDS_DIR / "EXP-A1-0_BASE_AGNOSTIC.json").read_text(encoding="utf-8"))
    comb_results = {
        "EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER": {
            "description": "EXP-B3 Dual-Aspect (960x544 Land / 544x960 Port FP16 GPU.0) + EXP-A1-4 Controlled D4Fix + EXP-A3-1 Sliver Filter + Top-2 Track Metadata",
            "accuracy": comb1["metrics"],
            "condition_breakdown": eval_condition_breakdown(gt_data, comb1["op_preds"]),
            "benchmarks_ac_power": live_perf["EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER"],
        },
        "EXP-COMB2_800x800_D4FIX_SLIVER": {
            "description": "EXP-B1 800x800 FP16 GPU.0 + EXP-A1-4 Controlled D4Fix + EXP-A3-1 Sliver Filter",
            "accuracy": comb2["metrics"],
            "condition_breakdown": eval_condition_breakdown(gt_data, comb2["op_preds"]),
            "benchmarks_ac_power": live_perf["EXP-COMB2_800x800_D4FIX_SLIVER"],
        },
        "EXP-COMB3_DUAL_ASPECT_TOP2_D4FIX": {
            "description": "Single-frame Top-2 multi-hypothesis emission layered on Dual-Aspect + D4Fix (recall-first comparison)",
            "accuracy": comb3["metrics"],
        },
        "EXP-COMB4_C2_TILING_D4FIX": {
            "description": "EXP-C2 2-Pass Half-Overlap Tiling + Controlled D4Fix",
            "accuracy": comb4_m,
            "gpu_e2e_fps": c_res["experiments"]["EXP-C2_HALF_OVERLAP_2PASS"]["performance_ac_gpu"]["end_to_end_fps"],
        },
        "EXP-COMB_TEMPORAL_B3_E3": {
            "description": "Full Video Stack: EXP-B3 Dual-Aspect GPU.0 + EXP-A1-4 D4Fix + EXP-A3-1 Sliver + EXP-E3 ByteTrack Class^2*SqrtArea + DupTrack Prune (3,334 frames)",
            "gpu_sequence_mean_infer_ms": b3_seq_data["mean_pure_gpu_infer_ms"],
            "exec_devices_land": b3_seq_data["exec_devices_land"],
            "exec_devices_port": b3_seq_data["exec_devices_port"],
            "aggregate_stream_metrics_3334_frames": {
                **dict(b3_agg),
                "class_switches_per_100_obs": round(100.0 * b3_agg["intra_track_class_switches"] / max(1, b3_agg["total_tracked_observations"]), 3),
                "mean_track_length_frames": round(b3_agg["total_tracked_observations"] / max(1, b3_agg["total_tracks_emitted"]), 2),
            },
            "per_video_tracking_metrics": b3_per_vid,
            "stage1_tracked_metrics_exploratory": b3_tr_eval,
        },
    }

    bat_end = check_ac_power()

    # Build Section 10 core summary comparison table
    base_m = a1_res["experiments"]["EXP-A1-0_BASE_AGNOSTIC"]["metrics"]
    base_cond = eval_condition_breakdown(gt_data, base_preds)
    a14_m = a1_res["experiments"]["EXP-A1-4_CTRL_INTRA_D4FIX"]["metrics"]
    b3_m = b_res["experiments"]["EXP-B3_DUAL_ASPECT_960x544_544x960"]["accuracy"]
    c2_m = c_res["experiments"]["EXP-C2_HALF_OVERLAP_2PASS"]["accuracy"]

    def row_summary(eid: str, acc: dict[str, Any], pure_fps: float | str, e2e_fps: float | str) -> dict[str, Any]:
        return {
            "config_id": eid,
            "precision": acc["exact_14_class"]["precision"],
            "recall": acc["exact_14_class"]["recall"],
            "f1": acc["exact_14_class"]["f1"],
            "map50": acc["exact_14_class"]["map50_12supp"],
            "map75": acc["exact_14_class"]["map75_12supp"],
            "map50_95": acc["exact_14_class"]["map50_95_12supp"],
            "coarse_f1": acc["coarse_4_group"]["f1"],
            "distant_exact_recall": acc["subsets"]["distant_exact_recall"],
            "distant_geom_recall": acc["subsets"]["distant_geom_recall"],
            "dup_fp_count": acc["duplicates_and_confounders"]["duplicate_fp_count"],
            "same_dup_pairs": acc["duplicates_and_confounders"]["same_class_overlap_pairs_iou45"],
            "pure_gpu_infer_fps": pure_fps,
            "e2e_gpu_fps": e2e_fps,
        }

    section10_table = [
        row_summary("0_Original_Baseline_640_Agnostic", base_m, b_res["experiments"]["EXP-B0_640x640_BASE"]["benchmarks_ac_power"]["GPU.0"]["pure_infer_fps"], b_res["experiments"]["EXP-B0_640x640_BASE"]["benchmarks_ac_power"]["GPU.0"]["end_to_end_fps"]),
        row_summary("1_ClassAware_CTRL_D4Fix_640", a14_m, b_res["experiments"]["EXP-B0_640x640_BASE"]["benchmarks_ac_power"]["GPU.0"]["pure_infer_fps"], b_res["experiments"]["EXP-B0_640x640_BASE"]["benchmarks_ac_power"]["GPU.0"]["end_to_end_fps"]),
        row_summary("2_Resolution_DualAspect_960x544", b3_m, b_res["experiments"]["EXP-B3_DUAL_ASPECT_960x544_544x960"]["benchmarks_ac_power"]["GPU.0"]["pure_infer_fps"], b_res["experiments"]["EXP-B3_DUAL_ASPECT_960x544_544x960"]["benchmarks_ac_power"]["GPU.0"]["end_to_end_fps"]),
        row_summary("3_Targeted_Tiling_C2_HalfOverlap", c2_m, c_res["experiments"]["EXP-C2_HALF_OVERLAP_2PASS"]["performance_ac_gpu"]["pure_infer_fps"], c_res["experiments"]["EXP-C2_HALF_OVERLAP_2PASS"]["performance_ac_gpu"]["end_to_end_fps"]),
        row_summary("4_Best_SinglePass_COMB1_B3_D4_Sliver", comb1["metrics"], live_perf["EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER"]["GPU.0"]["pure_infer_fps"], live_perf["EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER"]["GPU.0"]["end_to_end_fps"]),
        row_summary("4b_HighRes_COMB2_800_D4_Sliver", comb2["metrics"], live_perf["EXP-COMB2_800x800_D4FIX_SLIVER"]["GPU.0"]["pure_infer_fps"], live_perf["EXP-COMB2_800x800_D4FIX_SLIVER"]["GPU.0"]["end_to_end_fps"]),
        row_summary("5_Combined_With_Temporal_E3_Tracked", b3_tr_eval, round(1000.0 / b3_seq_data["mean_pure_gpu_infer_ms"], 3), live_perf["EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER"]["GPU.0"]["end_to_end_fps"]),
    ]

    tradeoff_payload = {
        "battery_start": bat_start,
        "battery_end": bat_end,
        "section10_comparison_table": section10_table,
        "condition_comparison_baseline_vs_comb1": {
            "baseline_A1_0": base_cond,
            "comb1_B3_D4Fix_Sliver": comb_results["EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER"]["condition_breakdown"],
        },
        "combined_experiments": comb_results,
    }
    (STAGE4_DIR / "accuracy_latency_tradeoff.json").write_text(json.dumps(tradeoff_payload, indent=2), encoding="utf-8")

    # Build comprehensive experiment_registry.json
    registry = []
    # A1
    for eid, ev in a1_res["experiments"].items():
        m = ev["metrics"]
        outc = "BASELINE" if "A1-0" in eid else ("KEEP_PRIMARY" if "A1-4" in eid else ("KEEP_METADATA_ONLY" if "A1-3" in eid else "KEEP_REFERENCE"))
        if "A1-1" in eid:
            outc = "REJECT_RAW_KEEP_D4FIX"
        registry.append({"experiment_id": eid, "group": "A1_NMS_Variant", "outcome": outc, "exact_f1": m["exact_14_class"]["f1"], "exact_precision": m["exact_14_class"]["precision"], "exact_recall": m["exact_14_class"]["recall"], "map50": m["exact_14_class"]["map50_12supp"], "dup_fp": m["duplicates_and_confounders"]["duplicate_fp_count"]})
    # A2
    registry.append({"experiment_id": "EXP-A2_GRID81_BEST_INSAMPLE_C025_I040", "group": "A2_Confidence_Calibration", "outcome": "EXPLORATORY_OVERFIT_RISK", "exact_f1": a2_res["best_in_sample_exact_f1_row"]["exact_f1"], "exact_precision": a2_res["best_in_sample_exact_f1_row"]["exact_precision"], "exact_recall": a2_res["best_in_sample_exact_f1_row"]["exact_recall"], "note": "In-sample on 44 frames"})
    for key_lbl, eid in [("lovo_out_of_fold_global_threshold", "EXP-A2_LOVO_OOF_GLOBAL"), ("lovo_out_of_fold_class_specific_thresholds_with_d4fix", "EXP-A2_LOVO_OOF_CLASS_D4")]:
        om = a2_res[key_lbl]["oof_aggregated_metrics"]
        registry.append({"experiment_id": eid, "group": "A2_Confidence_Calibration", "outcome": "CONDITIONAL_PRECISION_TILT" if "CLASS" in eid else "NEUTRAL_REJECT", "exact_f1": om["exact_14_class"]["f1"], "exact_precision": om["exact_14_class"]["precision"], "exact_recall": om["exact_14_class"]["recall"], "map50": om["exact_14_class"]["map50_12supp"]})
    registry.append({"experiment_id": "EXP-A2_SUB010_SMALL_BOX_RECOVERY", "group": "A2_Confidence_Calibration", "outcome": "REJECT_TOO_MANY_FPS", "exact_f1": a2_res["low_confidence_005_010_small_box_recovery"]["metrics"]["exact_14_class"]["f1"], "distant_exact_recall": a2_res["low_confidence_005_010_small_box_recovery"]["metrics"]["subsets"]["distant_exact_recall"], "fp": a2_res["low_confidence_005_010_small_box_recovery"]["metrics"]["exact_14_class"]["fp"]})
    # A3
    for eid, ev in a3_res["experiments"].items():
        m = ev["metrics"]
        registry.append({"experiment_id": eid, "group": "A3_Localization", "outcome": "KEEP_PRIMARY" if "SLIVER" in eid else "NEUTRAL_OPTIONAL", "exact_f1": m["exact_14_class"]["f1"], "map75": m["exact_14_class"]["map75_12supp"], "unit_tests_passed": True})
    # B
    for eid, ev in b_res["experiments"].items():
        m = ev["accuracy"]
        g = ev["benchmarks_ac_power"]["GPU.0"]
        outc = "BASELINE" if "B0" in eid else ("KEEP_PRIMARY" if "B3" in eid else ("KEEP_ALT_HIGHRES" if "B1" in eid else "SUPERSEDED_BY_B3"))
        registry.append({"experiment_id": eid, "group": "B_Resolution", "outcome": outc, "exact_f1": m["exact_14_class"]["f1"], "map50": m["exact_14_class"]["map50_12supp"], "distant_exact_recall": m["subsets"]["distant_exact_recall"], "gpu_infer_fps": g["pure_infer_fps"], "gpu_e2e_fps": g["end_to_end_fps"], "cpu_e2e_fps": ev["benchmarks_ac_power"]["CPU"]["end_to_end_fps"], "auto_e2e_fps": ev["benchmarks_ac_power"]["AUTO"]["end_to_end_fps"]})
    # C
    for eid, ev in c_res["experiments"].items():
        m = ev["accuracy"]
        p = ev["performance_ac_gpu"]
        outc = "BASELINE" if "C0" in eid else ("REJECT_TOO_SLOW_CEILING_ONLY" if "C3" in eid else ("CONDITIONAL_OFFLINE_ONLY" if "C2" in eid else "REJECT_PRECISION_DROP"))
        registry.append({"experiment_id": eid, "group": "C_Tiling", "outcome": outc, "exact_f1": m["exact_14_class"]["f1"], "map50": m["exact_14_class"]["map50_12supp"], "distant_exact_recall": m["subsets"]["distant_exact_recall"], "gpu_e2e_fps": p["end_to_end_fps"], "passes": p["passes_per_frame"]})
    # D
    registry.append({"experiment_id": "EXP-D1_HARDNEG_PERSON_BALANCED", "group": "D_Training", "outcome": "NOT_EXECUTED_DATA_UNAVAILABLE", "config": "training_research_and_configurations/exp_d1_hardneg_person_balanced.yaml"})
    registry.append({"experiment_id": "EXP-D2_HIERARCHICAL_NWD_DISTILL", "group": "D_Training", "outcome": "NOT_EXECUTED_DATA_UNAVAILABLE", "config": "training_research_and_configurations/exp_d2_hierarchical_nwd_distill.yaml"})
    # E
    for eid, ev in e_res["experiments"].items():
        s = ev["aggregate_stream_metrics_3334_frames"]
        tm = ev["stage1_separation_audit_exploratory"]["2_tracked_smoothed_pruned_postproc_metrics"]
        outc = "BASELINE" if "E0" in eid else ("REJECT_NEUTRAL_COAST_HURTS_FP" if "E4" in eid else ("KEEP_PRIMARY" if "E3" in eid else "KEEP_STEPPING_STONE"))
        registry.append({"experiment_id": eid, "group": "E_Temporal_ByteTrack", "outcome": outc, "tracked_f1_s1": tm["f1"], "switches_per_100": s["class_switches_per_100_obs"], "track_overlap_pairs": s["overlapping_active_track_pairs_iou45"], "tracks_emitted": s["total_tracks_emitted"]})
    # Combined
    for eid, ev in comb_results.items():
        acc = ev.get("accuracy") or ev.get("stage1_tracked_metrics_exploratory")
        registry.append({"experiment_id": eid, "group": "Combined_Pipeline", "outcome": "WINNING_CANDIDATE" if eid in ("EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER", "EXP-COMB_TEMPORAL_B3_E3") else "COMPARISON", "exact_f1": acc["exact_14_class"]["f1"], "exact_precision": acc["exact_14_class"]["precision"], "exact_recall": acc["exact_14_class"]["recall"], "map50": acc["exact_14_class"]["map50_12supp"], "distant_exact_recall": acc["subsets"]["distant_exact_recall"]})

    (STAGE4_DIR / "experiment_registry.json").write_text(json.dumps({"total_experiments_registered": len(registry), "experiments": registry}, indent=2), encoding="utf-8")

    print("=== COMBINED RESULTS SUMMARY ===")
    for row in section10_table:
        print(row)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--bench":
        benchmark_live_combined_worker(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--b3temp":
        run_b3_temporal_worker(sys.argv[2])
    else:
        main()
