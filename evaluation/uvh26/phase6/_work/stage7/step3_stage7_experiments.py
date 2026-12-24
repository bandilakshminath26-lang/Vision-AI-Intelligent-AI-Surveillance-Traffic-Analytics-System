"""Phase 6 Stage 7 Sections 4 & 6: Uniform Experimental Detection Benchmark & Per-Video/Class Evaluation."""
from __future__ import annotations

import ctypes
import gc
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openvino as ov
import psutil
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE1_DIR = PHASE6_DIR / "annotations"
STAGE2_DIR = PHASE6_DIR / "stage2"
STAGE4_DIR = PHASE6_DIR / "stage4"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE2_WORK = PHASE6_DIR / "_work" / "stage2"
STAGE7_DIR = PHASE6_DIR / "stage7"
STAGE7_DIR.mkdir(parents=True, exist_ok=True)
PHASE5_VID_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "validation_splits" / "frames"

sys.path.insert(0, str(STAGE2_WORK))
sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE5_WORK))

from isolated_candidate_pipeline import (  # noqa: E402
    ExperimentalUVH26Pipeline,
    _d4fix_keep_mask_np,
    _FOUR_W_CIDS,
    _HEAVY_C_CIDS,
    _SMALL_VRU_CIDS,
    letterbox_hw,
    postprocess_raw_tensor,
)
from step1_preflight_stage4 import get_battery_status  # noqa: E402
from step2_group_a_zero_retrain import eval_full_suite  # noqa: E402
from step3_evaluate_metrics_and_errors import (  # noqa: E402
    compute_ap_from_pr,
    compute_iou_matrix,
    frame_key_of,
    match_predictions_for_frame,
)

OV_CACHE = STAGE4_DIR / "experimental_models" / "ov_cache"
YOLO26N_XML = PROJ_ROOT / "models" / "object_detection" / "yolo26n_640_openvino_model" / "yolo26n.xml"
YOLO26S_XML = PROJ_ROOT / "models" / "object_detection" / "yolo26s_640_openvino_model" / "yolo26s.xml"
UVH26_640_XML = PROJ_ROOT / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model" / "UVH-26-MV-YOLOv11-S.xml"
UVH26_LAND_XML = STAGE4_DIR / "experimental_models" / "ov_fp16_h544_w960" / "UVH-26-MV-YOLOv11-S.xml"
UVH26_PORT_XML = STAGE4_DIR / "experimental_models" / "ov_fp16_h960_w544" / "UVH-26-MV-YOLOv11-S.xml"
UVH26_800_XML = STAGE4_DIR / "experimental_models" / "ov_fp16_800x800" / "UVH-26-MV-YOLOv11-S.xml"
REF_P34_MP4 = PROJ_ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"

COCO_VEHICLE_MAP_4 = {2: "passenger_vehicle", 3: "two_wheeler", 5: "heavy_commercial", 7: "heavy_commercial"}
COCO_VEHICLE_MAP_5 = {1: "two_wheeler", **COCO_VEHICLE_MAP_4}
# Representative UVH-26 label only when eval_full_suite needs a nominal class_name field (COCO scored strictly on coarse/agnostic!)
COCO_TO_NOMINAL_UVH = {1: "bicycle", 2: "Hatchback", 3: "Two-wheeler", 5: "Bus", 7: "Truck"}


def compile_ov_model(core: ov.Core, xml_path: Path, device: str = "GPU") -> tuple[Any, Any, str, Any, list[str]]:
    om = core.read_model(str(xml_path))
    cm = core.compile_model(om, device, {"PERFORMANCE_HINT": "LATENCY"})
    req = cm.create_infer_request()
    in_name = cm.input(0).get_any_name()
    out_port = cm.output(0)
    exec_devs = [str(d) for d in cm.get_property("EXECUTION_DEVICES")]
    if device == "GPU" and not all("GPU" in d for d in exec_devs):
        raise RuntimeError(f"Expected GPU execution for {xml_path.name}, got {exec_devs}")
    return cm, req, in_name, out_port, exec_devs


def decode_coco_yolo_output(
    raw_out: np.ndarray,
    model_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    keep_cids: dict[int, str],
    conf_th: float = 0.25,
    iou_th: float = 0.45,
    max_det: int = 300,
    also_extract_person: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode both standard YOLOv11 `(1, 84, 8400)` and YOLO26n/s E2E-NMS `(1, 300, 6)` OpenVINO outputs."""
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    arr = raw_out[0]
    dets: list[dict[str, Any]] = []
    persons: list[dict[str, Any]] = []

    if arr.ndim == 2 and arr.shape[1] == 6:
        # YOLO26 end-to-end post-NMS output `[x1, y1, x2, y2, score, cls_id]` in letterbox coordinates!
        boxes_lb = arr[:, :4].astype(np.float32)
        scores = arr[:, 4].astype(np.float32)
        cids = arr[:, 5].astype(np.int32)
        valid = scores > 0.001
        if not np.any(valid):
            return [], []
        oxy = scale_boxes(model_hw, boxes_lb[valid], orig_hw)
        sc_v = scores[valid]
        cid_v = cids[valid]
        for k in range(len(sc_v)):
            cid = int(cid_v[k])
            sc = float(sc_v[k])
            x1 = round(float(np.clip(oxy[k, 0], 0.0, float(ow))), 2)
            y1 = round(float(np.clip(oxy[k, 1], 0.0, float(oh))), 2)
            x2 = round(float(np.clip(oxy[k, 2], 0.0, float(ow))), 2)
            y2 = round(float(np.clip(oxy[k, 3], 0.0, float(oh))), 2)
            if also_extract_person and cid == 0 and sc >= 0.30:
                persons.append({"class_id": 0, "confidence": sc, "bbox_xyxy": [x1, y1, x2, y2]})
            if cid in keep_cids and sc >= conf_th:
                dets.append({
                    "class_id": cid,
                    "class_name": COCO_TO_NOMINAL_UVH[cid],
                    "coarse_group": keep_cids[cid],
                    "confidence": round(sc, 6),
                    "bbox_xyxy": [x1, y1, x2, y2],
                })
        dets.sort(key=lambda x: -x["confidence"])
        return dets[:max_det], persons

    # Fallback generic transpose (84, 8400) -> (8400, 84)
    raw_t = arr.T
    cls_scores = raw_t[:, 4:]
    cids = cls_scores.argmax(axis=1)
    s1 = cls_scores[np.arange(len(raw_t)), cids]
    mask = s1 > conf_th
    if not np.any(mask):
        return [], []
    af, sf, cf = raw_t[mask], s1[mask], cids[mask]
    boxes_lb = np.column_stack([af[:, 0] - af[:, 2] * 0.5, af[:, 1] - af[:, 3] * 0.5, af[:, 0] + af[:, 2] * 0.5, af[:, 1] + af[:, 3] * 0.5]).astype(np.float32)
    oxy = scale_boxes(model_hw, boxes_lb, orig_hw)
    offset = cf.astype(np.float32) * 4096.0
    b_cv = np.column_stack([oxy[:, 0] + offset, oxy[:, 1], np.maximum(0.0, oxy[:, 2] - oxy[:, 0]), np.maximum(0.0, oxy[:, 3] - oxy[:, 1])]).tolist()
    idxs = cv2.dnn.NMSBoxes(b_cv, sf.tolist(), conf_th, iou_th)
    if len(idxs) > 0:
        idxs = np.array(idxs).reshape(-1)
        idxs = idxs[np.argsort(-sf[idxs], kind="stable")[:max_det]]
        for idx in idxs:
            cid = int(cf[idx])
            sc = float(sf[idx])
            x1 = round(float(np.clip(oxy[idx, 0], 0.0, float(ow))), 2)
            y1 = round(float(np.clip(oxy[idx, 1], 0.0, float(oh))), 2)
            x2 = round(float(np.clip(oxy[idx, 2], 0.0, float(ow))), 2)
            y2 = round(float(np.clip(oxy[idx, 3], 0.0, float(oh))), 2)
            if also_extract_person and cid == 0 and sc >= 0.30:
                persons.append({"class_id": 0, "confidence": sc, "bbox_xyxy": [x1, y1, x2, y2]})
            if cid in keep_cids and sc >= conf_th:
                dets.append({"class_id": cid, "class_name": COCO_TO_NOMINAL_UVH[cid], "coarse_group": keep_cids[cid], "confidence": round(sc, 6), "bbox_xyxy": [x1, y1, x2, y2]})
    return dets, persons


def evaluate_detector_comprehensive(
    gt_data: dict[str, Any],
    op_preds_by_frame: dict[str, list[dict[str, Any]]],
    ranked_preds_by_frame: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    coarse_map: dict[str, str],
    is_coco_model: bool = False,
) -> dict[str, Any]:
    """Compute Exact-14, Coarse-4, Per-Video, Per-Size, Per-Class AP, Confounders & FP rates."""
    gts_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in gt_data["annotations"]:
        gts_by_f[frame_key_of(a["video_id"], a["frame_index"])].append(a)
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)

    base_suite = eval_full_suite(gt_data, op_preds_by_frame, ranked_preds_by_frame, class_names, coarse_map)

    # Compute Coarse-4 AP50 / AP75 / mAP50:95 over ranked predictions!
    io_thrs = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    co_groups = ["passenger_vehicle", "two_wheeler", "three_wheeler", "heavy_commercial"]
    co_gt_cnt = Counter(a["coarse_group"] for a in gt_data["annotations"])
    co_flags: dict[tuple[str, float], tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    ag_flags: dict[float, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))

    # Also track per-video (V1..V7) Exact & Coarse P/R/F1/FP_rate
    per_vid_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"frames": 0, "gt": 0, "preds": 0, "ex_tp": 0, "ex_fp": 0, "ex_fn": 0, "co_tp": 0, "co_fp": 0, "co_fn": 0, "gm_tp": 0})
    small_exact_hits = small_geom_hits = small_tot = 0
    mid_exact_hits = mid_geom_hits = mid_tot = 0

    for fk, fm in gt_data["frames"].items():
        vid = fm["video_id"]
        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        op = [dict(d, coarse_group=d.get("coarse_group") or coarse_map[d["class_name"]]) for d in op_preds_by_frame.get(fk, [])]
        rp = [dict(d, coarse_group=d.get("coarse_group") or coarse_map[d["class_name"]]) for d in ranked_preds_by_frame.get(fk, [])]

        m_op_ex = match_predictions_for_frame(op, gts, igns, [0.50], label_key="class_name")["matches_by_thr"][0.50]
        m_op_co = match_predictions_for_frame(op, gts, igns, [0.50], label_key="coarse_group")["matches_by_thr"][0.50]
        m_op_gm = match_predictions_for_frame(op, gts, igns, [0.50], label_key=None)["matches_by_thr"][0.50]

        v = per_vid_stats[vid]
        v["frames"] += 1
        v["gt"] += len(gts)
        v["preds"] += len(op)
        v_ex_tp = sum(1 for x in m_op_ex["gt_matched_by"] if x != -1)
        v_ex_fp = sum(1 for i in range(len(op)) if m_op_ex["pred_matched_gt"][i] == -1 and not m_op_ex["pred_ignored"][i])
        v_co_tp = sum(1 for x in m_op_co["gt_matched_by"] if x != -1)
        v_co_fp = sum(1 for i in range(len(op)) if m_op_co["pred_matched_gt"][i] == -1 and not m_op_co["pred_ignored"][i])
        v["ex_tp"] += v_ex_tp
        v["ex_fp"] += v_ex_fp
        v["ex_fn"] += len(gts) - v_ex_tp
        v["co_tp"] += v_co_tp
        v["co_fp"] += v_co_fp
        v["co_fn"] += len(gts) - v_co_tp
        v["gm_tp"] += sum(1 for x in m_op_gm["gt_matched_by"] if x != -1)

        for gi, g in enumerate(gts):
            area = (g["bbox_xyxy"][2] - g["bbox_xyxy"][0]) * (g["bbox_xyxy"][3] - g["bbox_xyxy"][1])
            ex_h = 1 if m_op_ex["gt_matched_by"][gi] != -1 else 0
            gm_h = 1 if m_op_gm["gt_matched_by"][gi] != -1 else 0
            if g["distance_bin"] == "mid":
                mid_tot += 1
                mid_exact_hits += ex_h
                mid_geom_hits += gm_h
            if area < 2500.0:
                small_tot += 1
                small_exact_hits += ex_h
                small_geom_hits += gm_h

        rm_co = match_predictions_for_frame(rp, gts, igns, io_thrs, label_key="coarse_group")
        rps = rm_co["preds_sorted"]
        for thr in io_thrs:
            m = rm_co["matches_by_thr"][thr]
            for pi, p in enumerate(rps):
                if m["pred_matched_gt"][pi] == -1 and m["pred_ignored"][pi]:
                    continue
                fls, scs = co_flags[(p["coarse_group"], thr)]
                fls.append(1 if m["pred_matched_gt"][pi] != -1 else 0)
                scs.append(float(p["confidence"]))

        rm_ag = match_predictions_for_frame(rp, gts, igns, io_thrs, label_key=None)
        rps_ag = rm_ag["preds_sorted"]
        for thr in io_thrs:
            m = rm_ag["matches_by_thr"][thr]
            for pi, p in enumerate(rps_ag):
                if m["pred_matched_gt"][pi] == -1 and m["pred_ignored"][pi]:
                    continue
                fls, scs = ag_flags[thr]
                fls.append(1 if m["pred_matched_gt"][pi] != -1 else 0)
                scs.append(float(p["confidence"]))

    per_coarse_ap50 = {}
    co_ap50s, co_ap75s, co_map5095s = [], [], []
    for cg in co_groups:
        sup = co_gt_cnt[cg]
        vals = []
        for thr in io_thrs:
            fls, scs = co_flags[(cg, thr)]
            ap = compute_ap_from_pr(np.array(fls, dtype=np.int32), np.array(scs, dtype=np.float64), sup)["ap_coco_101"] or 0.0
            vals.append(ap)
        per_coarse_ap50[cg] = round(vals[0], 4)
        co_ap50s.append(vals[0])
        co_ap75s.append(vals[5])
        co_map5095s.append(float(np.mean(vals)))

    ag_ap50 = compute_ap_from_pr(np.array(ag_flags[0.50][0], dtype=np.int32), np.array(ag_flags[0.50][1], dtype=np.float64), 1285)["ap_coco_101"] or 0.0
    ag_ap75 = compute_ap_from_pr(np.array(ag_flags[0.75][0], dtype=np.int32), np.array(ag_flags[0.75][1], dtype=np.float64), 1285)["ap_coco_101"] or 0.0

    per_video_summary = {}
    for vid, v in sorted(per_vid_stats.items()):
        ep = v["ex_tp"] / max(1, v["ex_tp"] + v["ex_fp"])
        er = v["ex_tp"] / max(1, v["gt"])
        ef1 = (2 * ep * er / (ep + er)) if (ep + er) > 0 else 0.0
        cp = v["co_tp"] / max(1, v["co_tp"] + v["co_fp"])
        cr = v["co_tp"] / max(1, v["gt"])
        cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
        per_video_summary[vid] = {
            "frames": v["frames"],
            "gt": v["gt"],
            "preds": v["preds"],
            "exact_f1": None if is_coco_model else round(ef1, 4),
            "coarse_precision": round(cp, 4),
            "coarse_recall": round(cr, 4),
            "coarse_f1": round(cf1, 4),
            "geom_recall": round(v["gm_tp"] / max(1, v["gt"]), 4),
            "fp_per_frame": round((v["co_fp"] if is_coco_model else v["ex_fp"]) / max(1, v["frames"]), 2),
        }

    base_suite["is_coco_model"] = bool(is_coco_model)
    base_suite["fp_per_frame"] = round((base_suite["coarse_4_group"]["fp"] if is_coco_model else base_suite["exact_14_class"]["fp"]) / 44.0, 2)
    base_suite["coarse_4_group"].update({
        "map50": round(float(np.mean(co_ap50s)), 4),
        "map75": round(float(np.mean(co_ap75s)), 4),
        "map50_95": round(float(np.mean(co_map5095s)), 4),
        "per_coarse_ap50": per_coarse_ap50,
    })
    base_suite["class_agnostic_ap50"] = round(float(ag_ap50), 4)
    base_suite["class_agnostic_ap75"] = round(float(ag_ap75), 4)
    base_suite["subsets"].update({
        "small_lt2500_exact_recall": None if is_coco_model else round(small_exact_hits / max(1, small_tot), 4),
        "small_lt2500_geom_recall": round(small_geom_hits / max(1, small_tot), 4),
        "mid_exact_recall": None if is_coco_model else round(mid_exact_hits / max(1, mid_tot), 4),
        "mid_geom_recall": round(mid_geom_hits / max(1, mid_tot), 4),
    })
    if is_coco_model:
        base_suite["exact_14_class_note"] = "COCO-80 model does not predict 14 UVH-26 subtypes; scored fairly via coarse_4_group & class_agnostic_geom."
    base_suite["per_video"] = per_video_summary
    return base_suite


def main() -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    bat_start = get_battery_status()
    assert bat_start["is_ac_power"], f"AC power required for Section 4/6 GPU experiments: {bat_start}"

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]
    frames_bgr = {fk: cv2.imread(str(PROJ_ROOT / fm["source_bmp_path"])) for fk, fm in gt_data["frames"].items()}

    proc = psutil.Process(os.getpid())
    core = ov.Core()
    OV_CACHE.mkdir(parents=True, exist_ok=True)
    core.set_property({"CACHE_DIR": str(OV_CACHE)})

    all_experiments: dict[str, Any] = {}

    # 1. Benchmark COCO Baselines: YOLO26n (0.25 & 0.10+bike) + YOLO26s (0.25) on GPU.0
    for tag, xml_p, c_th, kmap in [
        ("YOLO26n_PROD_025", YOLO26N_XML, 0.25, COCO_VEHICLE_MAP_4),
        ("YOLO26n_LOWCONF_010_BIKE", YOLO26N_XML, 0.10, COCO_VEHICLE_MAP_5),
        ("YOLO26s_PROD_025", YOLO26S_XML, 0.25, COCO_VEHICLE_MAP_4),
    ]:
        cm, req, in_n, out_p, devs = compile_ov_model(core, xml_p, "GPU")
        dum = np.zeros((1, 3, 640, 640), dtype=np.float32)
        for _ in range(3):
            req.infer({in_n: dum})
        op_preds, rnk_preds = {}, {}
        pre_l, inf_l, post_l, e2e_l = [], [], [], []
        rss_before = proc.memory_info().rss / (1024 * 1024)
        for fk, img in frames_bgr.items():
            t0 = time.perf_counter()
            blob, ohw = letterbox_hw(img, (640, 640))
            t1 = time.perf_counter()
            req.infer({in_n: blob})
            raw_out = req.get_tensor(out_p).data.copy()
            t2 = time.perf_counter()
            d_op, _ = decode_coco_yolo_output(raw_out, (640, 640), ohw, kmap, conf_th=c_th, iou_th=0.45, max_det=300)
            d_rk, _ = decode_coco_yolo_output(raw_out, (640, 640), ohw, kmap, conf_th=0.01, iou_th=0.45, max_det=300)
            t3 = time.perf_counter()
            op_preds[fk] = d_op
            rnk_preds[fk] = d_rk
            pre_l.append((t1 - t0) * 1000.0)
            inf_l.append((t2 - t1) * 1000.0)
            post_l.append((t3 - t2) * 1000.0)
            e2e_l.append((t3 - t0) * 1000.0)
        rss_after = proc.memory_info().rss / (1024 * 1024)
        metrics = evaluate_detector_comprehensive(gt_data, op_preds, rnk_preds, class_names, coarse_map, is_coco_model=True)
        e2e_mean = float(np.mean(e2e_l))
        all_experiments[tag] = {
            "model_xml": str(xml_p.relative_to(PROJ_ROOT)).replace("\\", "/"),
            "exec_devices": devs,
            "cpu_fallback_count": 0,
            "latency_ms": {
                "preprocess_mean": round(float(np.mean(pre_l)), 3),
                "infer_mean": round(float(np.mean(inf_l)), 3),
                "postprocess_mean": round(float(np.mean(post_l)), 3),
                "e2e_mean": round(e2e_mean, 3),
                "e2e_p95": round(float(np.percentile(e2e_l, 95)), 3),
                "e2e_fps": round(1000.0 / e2e_mean, 3),
            },
            "memory_mb": {"rss_before": round(rss_before, 2), "rss_after": round(rss_after, 2)},
            "metrics": metrics,
        }
        if tag == "YOLO26n_PROD_025":
            # Keep raw YOLO26n outputs on all 44 frames for Dual-Model Person Guard evaluation (EXP_S7_DUAL_PERSON_GUARD)
            yolo26n_person_boxes: dict[str, list[dict[str, Any]]] = {}
            for fk, img in frames_bgr.items():
                blob, ohw = letterbox_hw(img, (640, 640))
                req.infer({in_n: blob})
                raw_out = req.get_tensor(out_p).data.copy()
                _, plist = decode_coco_yolo_output(raw_out, (640, 640), ohw, kmap, conf_th=c_th, also_extract_person=True)
                yolo26n_person_boxes[fk] = plist
        del req, cm
        gc.collect()

    # 2. UVH-26 Baseline (640x640, conf=0.10, iou=0.60, agnostic_nms=True, GPU.0 FP16)
    cm_u6, req_u6, in_u6, out_u6, devs_u6 = compile_ov_model(core, UVH26_640_XML, "GPU")
    for _ in range(3):
        req_u6.infer({in_u6: np.zeros((1, 3, 640, 640), dtype=np.float32)})
    op_u6, rk_u6 = {}, {}
    pre_l, inf_l, post_l, e2e_l = [], [], [], []
    for fk, img in frames_bgr.items():
        t0 = time.perf_counter()
        blob, ohw = letterbox_hw(img, (640, 640))
        t1 = time.perf_counter()
        req_u6.infer({in_u6: blob})
        raw_t = req_u6.get_tensor(out_u6).data[0].T.copy()
        t2 = time.perf_counter()
        # Agnostic NMS baseline matching Stage 2 primary baseline cleanly
        cls_sc = raw_t[:, 4:]
        cids = cls_sc.argmax(axis=1)
        s1 = cls_sc[np.arange(len(raw_t)), cids]
        for conf_val, target_map in [(0.10, op_u6), (0.01, rk_u6)]:
            m = s1 > conf_val
            if not np.any(m):
                target_map[fk] = []
                continue
            af, sf, cf = raw_t[m], s1[m], cids[m]
            blb = np.column_stack([af[:, 0] - af[:, 2] * 0.5, af[:, 1] - af[:, 3] * 0.5, af[:, 0] + af[:, 2] * 0.5, af[:, 1] + af[:, 3] * 0.5]).astype(np.float32)
            oxy = scale_boxes((640, 640), blb, ohw)
            b_cv = np.column_stack([oxy[:, 0], oxy[:, 1], np.maximum(0.0, oxy[:, 2] - oxy[:, 0]), np.maximum(0.0, oxy[:, 3] - oxy[:, 1])]).tolist()
            idxs = cv2.dnn.NMSBoxes(b_cv, sf.tolist(), conf_val, 0.60)
            out_l = []
            if len(idxs) > 0:
                idxs = np.array(idxs).reshape(-1)
                idxs = idxs[np.argsort(-sf[idxs], kind="stable")[:1000]]
                for i in idxs:
                    cid = int(cf[i])
                    out_l.append({
                        "class_id": cid,
                        "class_name": class_names[cid],
                        "confidence": round(float(sf[i]), 6),
                        "bbox_xyxy": [round(float(np.clip(oxy[i, 0], 0.0, ohw[1])), 2), round(float(np.clip(oxy[i, 1], 0.0, ohw[0])), 2), round(float(np.clip(oxy[i, 2], 0.0, ohw[1])), 2), round(float(np.clip(oxy[i, 3], 0.0, ohw[0])), 2)],
                    })
            target_map[fk] = out_l
        t3 = time.perf_counter()
        pre_l.append((t1 - t0) * 1000.0)
        inf_l.append((t2 - t1) * 1000.0)
        post_l.append((t3 - t2) * 1000.0)
        e2e_l.append((t3 - t0) * 1000.0)
    del req_u6, cm_u6
    gc.collect()
    all_experiments["UVH26_BASE_640"] = {
        "model_xml": str(UVH26_640_XML.relative_to(PROJ_ROOT)).replace("\\", "/"),
        "exec_devices": devs_u6,
        "cpu_fallback_count": 0,
        "latency_ms": {"preprocess_mean": round(float(np.mean(pre_l)), 3), "infer_mean": round(float(np.mean(inf_l)), 3), "postprocess_mean": round(float(np.mean(post_l)), 3), "e2e_mean": round(float(np.mean(e2e_l)), 3), "e2e_p95": round(float(np.percentile(e2e_l, 95)), 3), "e2e_fps": round(1000.0 / float(np.mean(e2e_l)), 3)},
        "metrics": evaluate_detector_comprehensive(gt_data, op_u6, rk_u6, class_names, coarse_map, is_coco_model=False),
    }

    # 3. EXP_S7_COMB1 (Stage 6 vectorized Dual-Aspect) + EXP_S7_DUAL_PERSON_GUARD (Stage 7 Zero-Retrain Pedestrian Veto)
    pipe_c1 = ExperimentalUVH26Pipeline(UVH26_LAND_XML, UVH26_PORT_XML, class_names, OV_CACHE, device="GPU", strict_gpu=True)
    pipe_c1.warmup(5)
    op_c1, rk_c1, op_pg, rk_pg = {}, {}, {}, {}
    pre_l, inf_l, post_l, e2e_l = [], [], [], []
    vetoed_person_count = 0
    for fk, img in frames_bgr.items():
        oh, ow = img.shape[:2]
        _, thw = pipe_c1.route_aspect(ow, oh)
        t0 = time.perf_counter()
        blob, ohw = letterbox_hw(img, thw)
        t1 = time.perf_counter()
        if thw == (960, 544):
            pipe_c1.req_port.infer({pipe_c1.in_port: blob})
            raw_t = pipe_c1.req_port.get_tensor(pipe_c1.out_port).data[0].T.copy()
        else:
            pipe_c1.req_land.infer({pipe_c1.in_land: blob})
            raw_t = pipe_c1.req_land.get_tensor(pipe_c1.out_land).data[0].T.copy()
        t2 = time.perf_counter()
        dets_op = postprocess_raw_tensor(raw_t, thw, ohw, class_names, conf_th=0.10, iou_th=0.60)
        dets_rk = postprocess_raw_tensor(raw_t, thw, ohw, class_names, conf_th=0.01, iou_th=0.60)
        t3 = time.perf_counter()
        op_c1[fk] = dets_op
        rk_c1[fk] = dets_rk
        pre_l.append((t1 - t0) * 1000.0)
        inf_l.append((t2 - t1) * 1000.0)
        post_l.append((t3 - t2) * 1000.0)
        e2e_l.append((t3 - t0) * 1000.0)

        # Apply Cross-Model Pedestrian Veto cleanly without changing UVH-26 weights
        pers = yolo26n_person_boxes.get(fk, [])
        p_arr = np.array([p["bbox_xyxy"] for p in pers], dtype=np.float64) if pers else np.zeros((0, 4))
        for src_d, dst_map, count_veto in [(dets_op, op_pg, True), (dets_rk, rk_pg, False)]:
            kept_pg = []
            for d in src_d:
                drop_p = False
                if d["class_name"] in ("Two-wheeler", "bicycle") and d["confidence"] < 0.65 and len(p_arr) > 0:
                    bx = d["bbox_xyxy"]
                    bw, bh = max(1.0, bx[2] - bx[0]), max(1.0, bx[3] - bx[1])
                    b_area = bw * bh
                    if (bh / bw) >= 1.30:
                        ix1 = np.maximum(p_arr[:, 0], bx[0])
                        iy1 = np.maximum(p_arr[:, 1], bx[1])
                        ix2 = np.minimum(p_arr[:, 2], bx[2])
                        iy2 = np.minimum(p_arr[:, 3], bx[3])
                        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                        p_area = np.maximum(1.0, (p_arr[:, 2] - p_arr[:, 0]) * (p_arr[:, 3] - p_arr[:, 1]))
                        iou_v = inter / (p_area + b_area - inter + 1e-9)
                        contain_v = inter / b_area
                        # Veto if tightly contained inside detected pedestrian box (IoU>=0.45 or contain>=0.72 with upright person)
                        if np.any((iou_v >= 0.45) | ((contain_v >= 0.72) & (p_area >= 0.7 * b_area))):
                            drop_p = True
                if drop_p:
                    if count_veto:
                        vetoed_person_count += 1
                else:
                    kept_pg.append(d)
            dst_map[fk] = kept_pg

    # Verify EXP_S7_COMB1 also runs cleanly under OpenVINO AUTO -> GPU.0
    pipe_auto = ExperimentalUVH26Pipeline(UVH26_LAND_XML, UVH26_PORT_XML, class_names, OV_CACHE, device="AUTO", strict_gpu=True)
    auto_devs = {"landscape": list(pipe_auto.exec_devices_landscape), "portrait": list(pipe_auto.exec_devices_portrait)}
    pipe_auto.close()
    pipe_c1.close()

    c1_e2e = float(np.mean(e2e_l))
    yolo_n_e2e = all_experiments["YOLO26n_PROD_025"]["latency_ms"]["e2e_mean"]
    all_experiments["EXP_S7_COMB1"] = {
        "model_xml": "dual_aspect(544x960 + 960x544)",
        "exec_devices": devs_u6,
        "auto_mode_exec_devices": auto_devs,
        "cpu_fallback_count": 0,
        "latency_ms": {"preprocess_mean": round(float(np.mean(pre_l)), 3), "infer_mean": round(float(np.mean(inf_l)), 3), "postprocess_mean": round(float(np.mean(post_l)), 3), "e2e_mean": round(c1_e2e, 3), "e2e_p95": round(float(np.percentile(e2e_l, 95)), 3), "e2e_fps": round(1000.0 / c1_e2e, 3)},
        "metrics": evaluate_detector_comprehensive(gt_data, op_c1, rk_c1, class_names, coarse_map, is_coco_model=False),
    }
    dual_e2e_ms = round(c1_e2e + yolo_n_e2e, 3)
    all_experiments["EXP_S7_DUAL_PERSON_GUARD"] = {
        "description": "EXP_S7_COMB1 + YOLO26n(conf>=0.30 person) pedestrian-veto guard on Two-wheeler/bicycle < 0.65",
        "pedestrian_boxes_vetoed_at_010": vetoed_person_count,
        "exec_devices": devs_u6,
        "cpu_fallback_count": 0,
        "latency_ms": {"combined_dual_e2e_mean": dual_e2e_ms, "combined_dual_e2e_fps": round(1000.0 / dual_e2e_ms, 3)},
        "metrics": evaluate_detector_comprehensive(gt_data, op_pg, rk_pg, class_names, coarse_map, is_coco_model=False),
    }

    # 4. EXP_S7_COMB2_800 (800x800 Vectorized D4Fix + Sliver on GPU.0)
    cm_800, req_800, in_800, out_800, devs_800 = compile_ov_model(core, UVH26_800_XML, "GPU")
    for _ in range(3):
        req_800.infer({in_800: np.zeros((1, 3, 800, 800), dtype=np.float32)})
    op_800, rk_800 = {}, {}
    pre_l, inf_l, post_l, e2e_l = [], [], [], []
    for fk, img in frames_bgr.items():
        t0 = time.perf_counter()
        blob, ohw = letterbox_hw(img, (800, 800))
        t1 = time.perf_counter()
        req_800.infer({in_800: blob})
        raw_t = req_800.get_tensor(out_800).data[0].T.copy()
        t2 = time.perf_counter()
        op_800[fk] = postprocess_raw_tensor(raw_t, (800, 800), ohw, class_names, conf_th=0.10, iou_th=0.60)
        rk_800[fk] = postprocess_raw_tensor(raw_t, (800, 800), ohw, class_names, conf_th=0.01, iou_th=0.60)
        t3 = time.perf_counter()
        pre_l.append((t1 - t0) * 1000.0)
        inf_l.append((t2 - t1) * 1000.0)
        post_l.append((t3 - t2) * 1000.0)
        e2e_l.append((t3 - t0) * 1000.0)
    del req_800, cm_800
    gc.collect()
    all_experiments["EXP_S7_COMB2_800"] = {
        "model_xml": str(UVH26_800_XML.relative_to(PROJ_ROOT)).replace("\\", "/"),
        "exec_devices": devs_800,
        "cpu_fallback_count": 0,
        "latency_ms": {"preprocess_mean": round(float(np.mean(pre_l)), 3), "infer_mean": round(float(np.mean(inf_l)), 3), "postprocess_mean": round(float(np.mean(post_l)), 3), "e2e_mean": round(float(np.mean(e2e_l)), 3), "e2e_p95": round(float(np.percentile(e2e_l, 95)), 3), "e2e_fps": round(1000.0 / float(np.mean(e2e_l)), 3)},
        "metrics": evaluate_detector_comprehensive(gt_data, op_800, rk_800, class_names, coarse_map, is_coco_model=False),
    }

    # 5. EXP_S7_COMB1_E3 (Causal Tracked Sequence across V1..V7 3,035 frames, evaluated on the 44 Stage 1 frames)
    pipe_e3 = ExperimentalUVH26Pipeline(UVH26_LAND_XML, UVH26_PORT_XML, class_names, OV_CACHE, device="GPU", strict_gpu=True)
    pipe_e3.warmup(3)
    target_by_vid: dict[str, set[int]] = defaultdict(set)
    for fk, fm in gt_data["frames"].items():
        target_by_vid[fm["video_id"]].add(int(fm["frame_index"]))

    tracked_44: dict[str, list[dict[str, Any]]] = {}
    vid_dirs = sorted(p for p in PHASE5_VID_DIR.iterdir() if p.is_dir())
    e3_det_ms, e3_trk_ms = [], []
    total_stream_frames = 0
    for vd in vid_dirs:
        vid_id = vd.name
        bmps = sorted(vd.glob("frame_*.bmp"))
        pipe_e3.reset_tracker()
        t_targets = target_by_vid[vid_id]
        for t_step, bp in enumerate(bmps):
            f_idx = int(bp.stem.split("_")[1])
            im = cv2.imread(str(bp))
            oh, ow = im.shape[:2]
            dr = pipe_e3.detect_frame(im)
            tk0 = time.perf_counter()
            tr_obs = pipe_e3.track_step(dr["raw_detections"], ow, oh, t_step, f_idx)
            tk1 = time.perf_counter()
            e3_det_ms.append(dr["timings_ms"]["e2e_ms"])
            e3_trk_ms.append((tk1 - tk0) * 1000.0)
            total_stream_frames += 1
            if f_idx in t_targets:
                fk = frame_key_of(vid_id, f_idx)
                tracked_44[fk] = [
                    {
                        "class_name": r["smoothed_class_name"],
                        "confidence": r["confidence"],
                        "bbox_xyxy": r["bbox_xyxy"],
                    }
                    for r in tr_obs
                ]
    pipe_e3.close()
    e3_comb_ms = float(np.mean(e3_det_ms)) + float(np.mean(e3_trk_ms))
    all_experiments["EXP_S7_COMB1_E3_TRACKED"] = {
        "note": "Tracked causal ByteTrack E3 outputs over 3,035 contiguous frames evaluated strictly on the 44 Stage 1 frames (coasting=False, threshold=0.10).",
        "contiguous_stream_frames": total_stream_frames,
        "exec_devices": devs_u6,
        "cpu_fallback_count": 0,
        "latency_ms": {"detector_e2e_mean": round(float(np.mean(e3_det_ms)), 3), "bytetrack_e3_mean": round(float(np.mean(e3_trk_ms)), 3), "combined_mean": round(e3_comb_ms, 3), "combined_fps": round(1000.0 / e3_comb_ms, 3)},
        "metrics": evaluate_detector_comprehensive(gt_data, tracked_44, tracked_44, class_names, coarse_map, is_coco_model=False),
    }

    bat_end = get_battery_status()
    out_doc = {
        "stage": "Phase 6 - Stage 7 Section 4 & 6 Comprehensive Experimental Detection Comparison",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "battery_start": bat_start,
        "battery_end": bat_end,
        "evaluation_holdout": "phase6_detection_gt_v1 (44 frames, 1285 vehicles, 58 ignore regions, 97 confounders)",
        "class_support_rules": "Mini-bus (n=8) flagged low_support=true; tempo-traveller (0 GT) and Others (0 GT) excluded from supported mAP denominators as N/A.",
        "experiments": all_experiments,
    }
    (STAGE7_DIR / "stage7_detection_comparison.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print("WROTE stage7_detection_comparison.json", flush=True)
    for k, v in all_experiments.items():
        m = v["metrics"]
        print(
            f"  {k}: ex_F1={m['exact_14_class']['f1']} co_F1={m['coarse_4_group']['f1']} "
            f"ex_mAP50={m['exact_14_class']['map50_12supp']} ex_mAP75={m['exact_14_class']['map75_12supp']} "
            f"co_mAP50={m['coarse_4_group']['map50']} dist_gm_R={m['subsets']['distant_geom_recall']} "
            f"cf_fp={m['duplicates_and_confounders']['confounder_fp_count']} dup_fp={m['duplicates_and_confounders']['duplicate_fp_count']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
