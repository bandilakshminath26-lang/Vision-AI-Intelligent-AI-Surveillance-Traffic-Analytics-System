"""Phase 6 Stage 2 Step 3: COCO-compatible detection metrics, threshold matrix & error analysis.

Reads raw GPU candidates & saved prediction JSONs from `stage2/predictions/` and
frozen Stage 1 ground truth from `annotations/phase6_detection_gt_v1.json`.

Produces:
- stage2_baseline_metrics.json
- stage2_per_class_metrics.json
- stage2_coarse_group_metrics.json
- stage2_confusion_matrix.json
- stage2_error_analysis.json
- stage2_threshold_experiments.json
- stage2_frame_level_results.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir(), f"Unexpected PROJ_ROOT: {PROJ_ROOT}"

PHASE5_SCRIPTS = PROJ_ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "scripts"
sys.path.insert(0, str(PHASE5_SCRIPTS))
from run_phase5_postproc_track_class import d4_filter_frame  # noqa: E402

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
PRED_DIR = STAGE2_DIR / "predictions"

IOU_THRS_COCO = [round(0.50 + 0.05 * i, 2) for i in range(10)]  # 0.50..0.95
REC_THRS_101 = np.linspace(0.0, 1.0, 101)
LOW_SUPPORT_THRESHOLD = 15


def frame_key_of(video_id: str, frame_index: int) -> str:
    return f"{video_id}__F{frame_index:04d}"


def box_area(b: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute `(Na, Nb)` pairwise IoU matrix between XYXY boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = boxes_a[:, None, :].astype(np.float64)
    b = boxes_b[None, :, :].astype(np.float64)
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = box_area(a)
    ba = box_area(b)
    union = aa + ba - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_ioa_first(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute `area(A ∩ B) / area(A)` of shape `(Na, Nb)`."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = boxes_a[:, None, :].astype(np.float64)
    b = boxes_b[None, :, :].astype(np.float64)
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(1e-9, box_area(a))
    return inter / aa


def compute_ap_from_pr(tp_flags: np.ndarray, scores: np.ndarray, num_gt: int) -> dict[str, Any]:
    """Compute COCO 101-point interpolated AP + all-point AUC cross-check."""
    if num_gt == 0:
        return {"ap_coco_101": None, "ap_all_points": None, "max_recall": None}
    if len(tp_flags) == 0:
        return {"ap_coco_101": 0.0, "ap_all_points": 0.0, "max_recall": 0.0}

    order = np.argsort(-scores, kind="mergesort")
    tp = tp_flags[order].astype(np.float64)
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls = tp_cum / float(num_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # Monotonic envelope backward scan
    pr_env = precisions.copy()
    for i in range(len(pr_env) - 2, -1, -1):
        if pr_env[i + 1] > pr_env[i]:
            pr_env[i] = pr_env[i + 1]

    # COCO 101-point interpolation
    inds = np.searchsorted(recalls, REC_THRS_101, side="left")
    q = np.zeros_like(REC_THRS_101)
    for ri, idx in enumerate(inds):
        if idx < len(pr_env):
            q[ri] = pr_env[idx]
    ap_101 = float(np.mean(q))

    # All-point VOC/step AUC cross-check
    mrec = np.concatenate(([0.0], recalls, [recalls[-1]]))
    mpre = np.concatenate(([pr_env[0] if len(pr_env) else 0.0], pr_env, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap_all = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))

    return {
        "ap_coco_101": round(ap_101, 6),
        "ap_all_points": round(ap_all, 6),
        "max_recall": round(float(recalls[-1]), 6),
    }


def match_predictions_for_frame(
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    ignores: list[dict[str, Any]],
    iou_thrs: list[float],
    ignore_ioa_th: float = 0.50,
    label_key: str | None = "class_name",
) -> dict[str, Any]:
    """One-to-one greedy confidence-sorted matching in a single frame across IoU thresholds.

    If `label_key` is None, matches class-agnostically by geometry.
    If `label_key` is `'class_name'` or `'coarse_group'`, requires exact group match.
    """
    preds_sorted = sorted(preds, key=lambda d: -float(d["confidence"]))
    p_boxes = np.array([d["bbox_xyxy"] for d in preds_sorted], dtype=np.float64) if preds_sorted else np.zeros((0, 4))
    g_boxes = np.array([g["bbox_xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
    i_boxes = np.array([ig["bbox_xyxy"] for ig in ignores], dtype=np.float64) if ignores else np.zeros((0, 4))

    iou_pg = compute_iou_matrix(p_boxes, g_boxes)
    ioa_pi = compute_ioa_first(p_boxes, i_boxes)
    max_ignore_ioa = ioa_pi.max(axis=1) if len(ignores) and len(preds_sorted) else np.zeros(len(preds_sorted))

    matches_by_thr: dict[float, dict[str, Any]] = {}
    for thr in iou_thrs:
        gt_matched_by = [-1] * len(gts)
        pred_matched_gt = [-1] * len(preds_sorted)
        pred_matched_iou = [0.0] * len(preds_sorted)
        pred_ignored = [False] * len(preds_sorted)

        for pi, pred in enumerate(preds_sorted):
            best_gi = -1
            best_iou = thr - 1e-12
            for gi, gt in enumerate(gts):
                if gt_matched_by[gi] != -1:
                    continue
                if label_key is not None and pred[label_key] != gt[label_key]:
                    continue
                v = float(iou_pg[pi, gi])
                if v >= thr and v > best_iou:
                    best_iou = v
                    best_gi = gi
            if best_gi != -1:
                gt_matched_by[best_gi] = pi
                pred_matched_gt[pi] = best_gi
                pred_matched_iou[pi] = float(best_iou)
            else:
                if max_ignore_ioa[pi] >= ignore_ioa_th:
                    pred_ignored[pi] = True

        matches_by_thr[thr] = {
            "gt_matched_by": gt_matched_by,
            "pred_matched_gt": pred_matched_gt,
            "pred_matched_iou": pred_matched_iou,
            "pred_ignored": pred_ignored,
        }

    return {
        "preds_sorted": preds_sorted,
        "max_ignore_ioa": max_ignore_ioa,
        "matches_by_thr": matches_by_thr,
    }


def evaluate_dataset(
    gt_data: dict[str, Any],
    preds_by_frame: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    coarse_mapping: dict[str, str],
    iou_thrs: list[float] | None = None,
    ranked_preds_by_frame: dict[str, list[dict[str, Any]]] | None = None,
    label_key: str | None = "class_name",
) -> dict[str, Any]:
    """Evaluate operating-point metrics (at IoU=0.50 & 0.75) and ranked AP metrics."""
    if iou_thrs is None:
        iou_thrs = IOU_THRS_COCO

    frames_meta = gt_data["frames"]
    frame_keys = list(frames_meta.keys())

    gts_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in gt_data["annotations"]:
        gts_by_frame[frame_key_of(ann["video_id"], ann["frame_index"])].append(ann)
    for ig in gt_data["ignore_regions"]:
        igns_by_frame[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)

    # Determine label vocabulary for breakdown
    if label_key is None:
        labels_list = ["all_vehicles"]
    elif label_key == "class_name":
        labels_list = list(class_names)
    elif label_key == "coarse_group":
        labels_list = ["passenger_vehicle", "two_wheeler", "three_wheeler", "heavy_commercial"]
    else:
        raise ValueError(f"Unsupported label_key={label_key}")

    def lbl_of(rec: dict[str, Any]) -> str:
        if label_key is None:
            return "all_vehicles"
        if label_key == "coarse_group":
            return rec.get("coarse_group") or coarse_mapping[rec["class_name"]]
        return rec["class_name"]

    # Attach coarse_group onto preds shallowly if needed
    op_tp = Counter()
    op_fp = Counter()
    op_fp_ignored = Counter()
    op_fp_raw = Counter()
    op_fn = Counter()
    op_tp_75 = Counter()
    op_fp_75 = Counter()
    op_fn_75 = Counter()
    gt_counts = Counter()
    ious_50: dict[str, list[float]] = defaultdict(list)

    per_frame_op: dict[str, Any] = {}

    for fk in frame_keys:
        gts = gts_by_frame[fk]
        igns = igns_by_frame[fk]
        preds = []
        for d in preds_by_frame.get(fk, []):
            dc = dict(d)
            if "coarse_group" not in dc:
                dc["coarse_group"] = coarse_mapping[dc["class_name"]]
            preds.append(dc)

        for g in gts:
            gt_counts[lbl_of(g)] += 1

        res = match_predictions_for_frame(preds, gts, igns, [0.50, 0.75], label_key=label_key)
        m50 = res["matches_by_thr"][0.50]
        m75 = res["matches_by_thr"][0.75]

        f_tp = f_fp = f_ign = f_fn = 0
        f_ious = []
        for pi, pred in enumerate(res["preds_sorted"]):
            lb = lbl_of(pred)
            if m50["pred_matched_gt"][pi] != -1:
                op_tp[lb] += 1
                f_tp += 1
                ious_50[lb].append(m50["pred_matched_iou"][pi])
                f_ious.append(m50["pred_matched_iou"][pi])
            else:
                op_fp_raw[lb] += 1
                if m50["pred_ignored"][pi]:
                    op_fp_ignored[lb] += 1
                    f_ign += 1
                else:
                    op_fp[lb] += 1
                    f_fp += 1

            if m75["pred_matched_gt"][pi] != -1:
                op_tp_75[lb] += 1
            elif not m75["pred_ignored"][pi]:
                op_fp_75[lb] += 1

        for gi, g in enumerate(gts):
            lb = lbl_of(g)
            if m50["gt_matched_by"][gi] == -1:
                op_fn[lb] += 1
                f_fn += 1
            if m75["gt_matched_by"][gi] == -1:
                op_fn_75[lb] += 1

        prec_f = f_tp / (f_tp + f_fp) if (f_tp + f_fp) > 0 else (1.0 if f_fn == 0 else 0.0)
        rec_f = f_tp / (f_tp + f_fn) if (f_tp + f_fn) > 0 else (1.0 if f_fp == 0 else 0.0)
        f1_f = (2 * prec_f * rec_f / (prec_f + rec_f)) if (prec_f + rec_f) > 0 else 0.0
        per_frame_op[fk] = {
            "gt_count": len(gts),
            "pred_count": len(preds),
            "tp": f_tp,
            "fp": f_fp,
            "fp_ignored": f_ign,
            "fn": f_fn,
            "precision": round(prec_f, 4),
            "recall": round(rec_f, 4),
            "f1": round(f1_f, 4),
            "mean_matched_iou": round(float(np.mean(f_ious)), 4) if f_ious else None,
        }

    # Ranked AP@50..95 across all IoU thresholds using ranked_preds_by_frame (or preds_by_frame if None)
    ap_source = ranked_preds_by_frame if ranked_preds_by_frame is not None else preds_by_frame
    # Structure: ap_records[label][thr] -> list of (score, is_tp)
    ap_records_ign: dict[str, dict[float, tuple[list[float], list[int]]]] = {
        lb: {thr: ([], []) for thr in iou_thrs} for lb in labels_list
    }
    ap_records_raw: dict[str, dict[float, tuple[list[float], list[int]]]] = {
        lb: {thr: ([], []) for thr in iou_thrs} for lb in labels_list
    }

    for fk in frame_keys:
        gts = gts_by_frame[fk]
        igns = igns_by_frame[fk]
        preds = []
        for d in ap_source.get(fk, []):
            dc = dict(d)
            if "coarse_group" not in dc:
                dc["coarse_group"] = coarse_mapping[dc["class_name"]]
            preds.append(dc)
        res = match_predictions_for_frame(preds, gts, igns, iou_thrs, label_key=label_key)
        for thr in iou_thrs:
            m = res["matches_by_thr"][thr]
            for pi, pred in enumerate(res["preds_sorted"]):
                lb = lbl_of(pred)
                if lb not in ap_records_ign:
                    continue
                is_tp = 1 if m["pred_matched_gt"][pi] != -1 else 0
                sc = float(pred["confidence"])
                ap_records_raw[lb][thr][0].append(sc)
                ap_records_raw[lb][thr][1].append(is_tp)
                if is_tp == 1 or not m["pred_ignored"][pi]:
                    ap_records_ign[lb][thr][0].append(sc)
                    ap_records_ign[lb][thr][1].append(is_tp)

    per_label: dict[str, Any] = {}
    for lb in labels_list:
        g_cnt = int(gt_counts[lb])
        tp = int(op_tp[lb])
        fp = int(op_fp[lb])
        fp_ign = int(op_fp_ignored[lb])
        fp_raw = int(op_fp_raw[lb])
        fn = int(op_fn[lb])

        if g_cnt == 0:
            per_label[lb] = {
                "gt_support": 0,
                "evaluated": False,
                "low_support": False,
                "status": "N/A_absent_in_gt",
                "tp": 0,
                "fp": fp,
                "fp_ignored": fp_ign,
                "fp_raw": fp_raw,
                "fn": 0,
                "precision": "N/A" if fp == 0 else 0.0,
                "recall": "N/A",
                "f1": "N/A",
                "ap50": "N/A",
                "ap75": "N/A",
                "ap50_95": "N/A",
                "ap50_all_points": "N/A",
                "ap50_95_raw_unignored": "N/A",
                "spurious_fp_on_absent_class": fp,
            }
            continue

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        prec_raw = tp / (tp + fp_raw) if (tp + fp_raw) > 0 else 0.0
        rec = tp / g_cnt
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        tp75, fp75, fn75 = int(op_tp_75[lb]), int(op_fp_75[lb]), int(op_fn_75[lb])
        prec75 = tp75 / (tp75 + fp75) if (tp75 + fp75) > 0 else 0.0
        rec75 = tp75 / g_cnt
        f1_75 = (2 * prec75 * rec75 / (prec75 + rec75)) if (prec75 + rec75) > 0 else 0.0

        aps_101 = []
        aps_all = []
        aps_raw_101 = []
        ap50_val = 0.0
        ap75_val = 0.0
        ap50_all_val = 0.0
        for thr in iou_thrs:
            sc_i, tp_i = ap_records_ign[lb][thr]
            r_i = compute_ap_from_pr(np.array(tp_i, dtype=np.int32), np.array(sc_i, dtype=np.float64), g_cnt)
            sc_r, tp_r = ap_records_raw[lb][thr]
            r_r = compute_ap_from_pr(np.array(tp_r, dtype=np.int32), np.array(sc_r, dtype=np.float64), g_cnt)
            aps_101.append(r_i["ap_coco_101"])
            aps_all.append(r_i["ap_all_points"])
            aps_raw_101.append(r_r["ap_coco_101"])
            if abs(thr - 0.50) < 1e-6:
                ap50_val = r_i["ap_coco_101"]
                ap50_all_val = r_i["ap_all_points"]
            if abs(thr - 0.75) < 1e-6:
                ap75_val = r_i["ap_coco_101"]

        per_label[lb] = {
            "gt_support": g_cnt,
            "evaluated": True,
            "low_support": g_cnt < LOW_SUPPORT_THRESHOLD,
            "status": "low_support" if g_cnt < LOW_SUPPORT_THRESHOLD else "evaluated",
            "tp": tp,
            "fp": fp,
            "fp_ignored": fp_ign,
            "fp_raw": fp_raw,
            "fn": fn,
            "precision": round(prec, 4),
            "precision_raw_unignored": round(prec_raw, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "iou75_tp": tp75,
            "iou75_fp": fp75,
            "iou75_fn": fn75,
            "iou75_precision": round(prec75, 4),
            "iou75_recall": round(rec75, 4),
            "iou75_f1": round(f1_75, 4),
            "mean_matched_iou": round(float(np.mean(ious_50[lb])), 4) if ious_50[lb] else None,
            "ap50": round(float(ap50_val), 4),
            "ap75": round(float(ap75_val), 4),
            "ap50_95": round(float(np.mean(aps_101)), 4),
            "ap50_all_points": round(float(ap50_all_val), 4),
            "ap50_95_all_points": round(float(np.mean(aps_all)), 4),
            "ap50_95_raw_unignored": round(float(np.mean(aps_raw_101)), 4),
            "ap_by_iou_thr": {f"{t:.2f}": round(float(v), 4) for t, v in zip(iou_thrs, aps_101)},
        }

    # Aggregate dataset summary
    tot_gt = sum(gt_counts.values())
    tot_tp = sum(op_tp.values())
    tot_fp = sum(op_fp.values())
    tot_ign = sum(op_fp_ignored.values())
    tot_fp_raw = sum(op_fp_raw.values())
    tot_fn = sum(op_fn.values())
    tot_tp75 = sum(op_tp_75.values())
    tot_fp75 = sum(op_fp_75.values())
    tot_fn75 = sum(op_fn_75.values())

    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_p_raw = tot_tp / (tot_tp + tot_fp_raw) if (tot_tp + tot_fp_raw) > 0 else 0.0
    micro_r = tot_tp / tot_gt if tot_gt > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    micro_f1_raw = (2 * micro_p_raw * micro_r / (micro_p_raw + micro_r)) if (micro_p_raw + micro_r) > 0 else 0.0

    micro_p75 = tot_tp75 / (tot_tp75 + tot_fp75) if (tot_tp75 + tot_fp75) > 0 else 0.0
    micro_r75 = tot_tp75 / tot_gt if tot_gt > 0 else 0.0
    micro_f1_75 = (2 * micro_p75 * micro_r75 / (micro_p75 + micro_r75)) if (micro_p75 + micro_r75) > 0 else 0.0

    supported = [v for v in per_label.values() if v["evaluated"]]
    well_supported = [v for v in supported if not v["low_support"]]

    def macro_avg(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [x[key] for x in items if isinstance(x[key], (int, float))]
        return round(float(np.mean(vals)), 4) if vals else None

    all_matched_ious = [v for lst in ious_50.values() for v in lst]
    return {
        "micro": {
            "gt_count": tot_gt,
            "pred_count_total": tot_tp + tot_fp_raw,
            "tp": tot_tp,
            "fp": tot_fp,
            "fp_ignored": tot_ign,
            "fp_raw_unignored": tot_fp_raw,
            "fn": tot_fn,
            "precision": round(micro_p, 4),
            "precision_raw_unignored": round(micro_p_raw, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
            "f1_raw_unignored": round(micro_f1_raw, 4),
            "mean_matched_iou_at_50": round(float(np.mean(all_matched_ious)), 4) if all_matched_ious else None,
            "iou75_tp": tot_tp75,
            "iou75_fp": tot_fp75,
            "iou75_fn": tot_fn75,
            "iou75_precision": round(micro_p75, 4),
            "iou75_recall": round(micro_r75, 4),
            "iou75_f1": round(micro_f1_75, 4),
        },
        "macro_supported_classes": {
            "supported_class_count": len(supported),
            "absent_classes_excluded": [k for k, v in per_label.items() if not v["evaluated"]],
            "macro_precision": macro_avg(supported, "precision"),
            "macro_recall": macro_avg(supported, "recall"),
            "macro_f1": macro_avg(supported, "f1"),
            "map50": macro_avg(supported, "ap50"),
            "map75": macro_avg(supported, "ap75"),
            "map50_95": macro_avg(supported, "ap50_95"),
            "map50_all_points": macro_avg(supported, "ap50_all_points"),
            "map50_95_raw_unignored": macro_avg(supported, "ap50_95_raw_unignored"),
        },
        "macro_well_supported_classes": {
            "min_support_threshold": LOW_SUPPORT_THRESHOLD,
            "well_supported_class_count": len(well_supported),
            "low_or_absent_excluded": [
                k for k, v in per_label.items() if (not v["evaluated"]) or v["low_support"]
            ],
            "map50": macro_avg(well_supported, "ap50"),
            "map50_95": macro_avg(well_supported, "ap50_95"),
            "macro_precision": macro_avg(well_supported, "precision"),
            "macro_recall": macro_avg(well_supported, "recall"),
            "macro_f1": macro_avg(well_supported, "f1"),
        },
        "per_label": per_label,
        "per_frame": per_frame_op,
    }


def decode_from_npz(
    npz_data: Any,
    frames_meta: dict[str, Any],
    class_names: list[str],
    conf_th: float,
    iou_th: float,
    agnostic_nms: bool,
    max_det: int = 3000,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Decode pre-saved candidate matrix `(N, 18)` across all 44 frames and return `(preds, nms_postproc_ms)`."""
    t0 = time.perf_counter()
    preds_by_frame: dict[str, list[dict[str, Any]]] = {}
    for fk, meta in frames_meta.items():
        arr = npz_data[fk]
        orig_hw = (meta["image_height"], meta["image_width"])
        cls_scores = arr[:, 4:]
        cls_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(arr)), cls_ids]
        mask = scores > conf_th
        if not np.any(mask):
            preds_by_frame[fk] = []
            continue
        arr_f = arr[mask]
        sc_f = scores[mask]
        cid_f = cls_ids[mask]
        offset = np.zeros_like(cid_f, dtype=np.float32) if agnostic_nms else (cid_f.astype(np.float32) * 4096.0)
        boxes_cv = np.column_stack([
            arr_f[:, 0] - arr_f[:, 2] * 0.5 + offset,
            arr_f[:, 1] - arr_f[:, 3] * 0.5 + offset,
            arr_f[:, 2],
            arr_f[:, 3],
        ]).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_cv, sc_f.tolist(), conf_th, iou_th)
        if len(idxs) == 0:
            preds_by_frame[fk] = []
            continue
        idxs = np.array(idxs).reshape(-1)
        order = np.argsort(-sc_f[idxs], kind="stable")[:max_det]
        idxs = idxs[order]
        sel = arr_f[idxs]
        xyxy_lb = np.column_stack([
            sel[:, 0] - sel[:, 2] * 0.5,
            sel[:, 1] - sel[:, 3] * 0.5,
            sel[:, 0] + sel[:, 2] * 0.5,
            sel[:, 1] + sel[:, 3] * 0.5,
        ]).astype(np.float32)
        xyxy = scale_boxes((640, 640), xyxy_lb, orig_hw)
        dets = []
        for k in range(len(idxs)):
            cid = int(cid_f[idxs[k]])
            dets.append({
                "index": k,
                "class_id": cid,
                "class_name": class_names[cid],
                "confidence": round(float(sc_f[idxs[k]]), 6),
                "bbox_xyxy": [round(float(v), 2) for v in xyxy[k]],
            })
        preds_by_frame[fk] = dets
    nms_ms = (time.perf_counter() - t0) * 1000.0
    return preds_by_frame, nms_ms


def run_evaluator_self_tests() -> None:
    """Strict unit tests for 1-to-1 matching, ignore IoA suppression, AP math, and N/A handling."""
    # Test 1: 1-to-1 matching with 2 overlapping predictions on 1 GT
    gts = [{"class_name": "Sedan", "coarse_group": "passenger_vehicle", "bbox_xyxy": [10, 10, 50, 50]}]
    preds = [
        {"class_name": "Sedan", "coarse_group": "passenger_vehicle", "confidence": 0.90, "bbox_xyxy": [10, 10, 50, 50]},
        {"class_name": "Sedan", "coarse_group": "passenger_vehicle", "confidence": 0.80, "bbox_xyxy": [11, 11, 51, 51]},
    ]
    res = match_predictions_for_frame(preds, gts, [], [0.50])
    m50 = res["matches_by_thr"][0.50]
    assert m50["pred_matched_gt"] == [0, -1], f"1-to-1 failed: {m50['pred_matched_gt']}"
    assert m50["gt_matched_by"] == [0]

    # Test 2: Ignore region suppresses unmatched FP when IoA >= 0.50, never masks GT FN or TP
    igns = [{"bbox_xyxy": [100, 100, 150, 150]}]
    preds2 = [
        {"class_name": "Sedan", "coarse_group": "passenger_vehicle", "confidence": 0.95, "bbox_xyxy": [10, 10, 50, 50]},
        {"class_name": "Sedan", "coarse_group": "passenger_vehicle", "confidence": 0.50, "bbox_xyxy": [105, 105, 145, 145]},  # IoA=1.0
        {"class_name": "Sedan", "coarse_group": "passenger_vehicle", "confidence": 0.40, "bbox_xyxy": [200, 200, 240, 240]},  # genuine FP
    ]
    res2 = match_predictions_for_frame(preds2, gts, igns, [0.50])
    assert res2["matches_by_thr"][0.50]["pred_matched_gt"] == [0, -1, -1]
    assert res2["matches_by_thr"][0.50]["pred_ignored"] == [False, True, False]

    # Test 3: AP calculation verification (2 GTs; TPs at ranks 1 and 3 -> precisions=[1, 0.5, 0.6667], recalls=[0.5, 0.5, 1.0])
    # Monotonic envelope -> [1.0, 0.6667, 0.6667]; mean across 101 pts = (51*1.0 + 50*(2/3)) / 101
    ap_res = compute_ap_from_pr(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7]), 2)
    expected_101 = (51 * 1.0 + 50 * (2.0 / 3.0)) / 101.0
    assert abs(ap_res["ap_coco_101"] - expected_101) < 1e-5, f"AP math mismatch: {ap_res}"

    # Test 4: Absent class yields N/A
    syn_gt = {
        "frames": {"F1": {"image_width": 960, "image_height": 540}},
        "annotations": [{"video_id": "V", "frame_index": 1, "class_name": "Hatchback", "coarse_group": "passenger_vehicle", "bbox_xyxy": [0, 0, 40, 40]}],
        "ignore_regions": [],
    }
    # Quick helper mismatch key fix for unit test:
    syn_gt["frames"] = {"V__F0001": {"image_width": 960, "image_height": 540}}
    syn_out = evaluate_dataset(
        syn_gt,
        {"V__F0001": [{"class_name": "Hatchback", "confidence": 0.9, "bbox_xyxy": [0, 0, 40, 40]}]},
        ["Hatchback", "tempo-traveller"],
        {"Hatchback": "passenger_vehicle", "tempo_traveller": "heavy_commercial", "tempo-traveller": "heavy_commercial"},
    )
    assert syn_out["per_label"]["tempo-traveller"]["ap50"] == "N/A"
    assert syn_out["macro_supported_classes"]["supported_class_count"] == 1
    assert syn_out["macro_supported_classes"]["map50"] == 1.0
    print("[SELF-TEST] All COCO matching, ignore-region, AP interpolation, and N/A tests PASSED.", flush=True)


def build_confusion_matrix(
    gt_data: dict[str, Any],
    preds_by_frame: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    coarse_mapping: dict[str, str],
    iou_th: float = 0.50,
) -> dict[str, Any]:
    """Compute class-agnostic 1-to-1 matched 14x14 confusion matrix plus background FP attribution."""
    n = len(class_names)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    mat = [[0] * n for _ in range(n)]
    missed_fn = [0] * n
    bg_fp_total = [0] * n
    bg_fp_dup_on_matched_gt = [0] * n
    bg_fp_ignored = [0] * n
    bg_fp_confounder = [0] * n
    bg_fp_other = [0] * n

    gts_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    confs_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in gt_data["annotations"]:
        gts_by_frame[frame_key_of(ann["video_id"], ann["frame_index"])].append(ann)
    for ig in gt_data["ignore_regions"]:
        igns_by_frame[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)
    for cf in gt_data["non_vehicle_confounders"]:
        confs_by_frame[frame_key_of(cf["video_id"], cf["frame_index"])].append(cf)

    off_diag_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for fk in gt_data["frames"].keys():
        gts = gts_by_frame[fk]
        igns = igns_by_frame[fk]
        confs = confs_by_frame[fk]
        preds = preds_by_frame.get(fk, [])
        # Class-agnostic 1-to-1 matching prioritizes matching exact label on exact same IoU tie, else highest IoU
        preds_sorted = sorted(preds, key=lambda d: -float(d["confidence"]))
        p_boxes = np.array([d["bbox_xyxy"] for d in preds_sorted], dtype=np.float64) if preds_sorted else np.zeros((0, 4))
        g_boxes = np.array([g["bbox_xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        i_boxes = np.array([ig["bbox_xyxy"] for ig in igns], dtype=np.float64) if igns else np.zeros((0, 4))
        c_boxes = np.array([c["bbox_xyxy"] for c in confs], dtype=np.float64) if confs else np.zeros((0, 4))

        iou_pg = compute_iou_matrix(p_boxes, g_boxes)
        ioa_pi = compute_ioa_first(p_boxes, i_boxes)
        iou_pc = compute_iou_matrix(p_boxes, c_boxes)
        ioa_pc = compute_ioa_first(p_boxes, c_boxes)
        max_ign = ioa_pi.max(axis=1) if len(igns) and len(preds_sorted) else np.zeros(len(preds_sorted))

        gt_matched = [-1] * len(gts)
        for pi, pred in enumerate(preds_sorted):
            p_idx = cls_to_idx[pred["class_name"]]
            best_gi = -1
            best_key = (-1.0, -1)
            for gi, gt in enumerate(gts):
                if gt_matched[gi] != -1:
                    continue
                v = float(iou_pg[pi, gi])
                if v >= iou_th:
                    same_lbl = 1 if pred["class_name"] == gt["class_name"] else 0
                    cand_key = (v + 0.001 * same_lbl, same_lbl)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_gi = gi
            if best_gi != -1:
                gt_matched[best_gi] = pi
                t_name = gts[best_gi]["class_name"]
                t_idx = cls_to_idx[t_name]
                mat[t_idx][p_idx] += 1
                if t_idx != p_idx:
                    pair_key = f"{t_name} -> {pred['class_name']}"
                    if len(off_diag_examples[pair_key]) < 8:
                        off_diag_examples[pair_key].append({
                            "frame_key": fk,
                            "annotation_id": gts[best_gi]["annotation_id"],
                            "confidence": pred["confidence"],
                            "iou": round(float(iou_pg[pi, best_gi]), 4),
                            "gt_bbox": gts[best_gi]["bbox_xyxy"],
                            "pred_bbox": pred["bbox_xyxy"],
                            "gt_distance_bin": gts[best_gi]["distance_bin"],
                            "gt_ambiguous": gts[best_gi]["ambiguous"],
                        })
            else:
                bg_fp_total[p_idx] += 1
                if max_ign[pi] >= 0.50:
                    bg_fp_ignored[p_idx] += 1
                elif len(gts) and float(iou_pg[pi].max()) >= 0.30:
                    bg_fp_dup_on_matched_gt[p_idx] += 1
                elif len(confs) and (float(iou_pc[pi].max()) >= 0.30 or float(ioa_pc[pi].max()) >= 0.50):
                    bg_fp_confounder[p_idx] += 1
                else:
                    bg_fp_other[p_idx] += 1

        for gi, gt in enumerate(gts):
            if gt_matched[gi] == -1:
                missed_fn[cls_to_idx[gt["class_name"]]] += 1

    # Extract ranked confusion hotspots
    hotspots = []
    for ti, tn in enumerate(class_names):
        for pi, pn in enumerate(class_names):
            if ti != pi and mat[ti][pi] > 0:
                hotspots.append({
                    "true_class": tn,
                    "predicted_class": pn,
                    "true_group": coarse_mapping[tn],
                    "pred_group": coarse_mapping[pn],
                    "same_coarse_group": coarse_mapping[tn] == coarse_mapping[pn],
                    "count": mat[ti][pi],
                    "examples": off_diag_examples.get(f"{tn} -> {pn}", []),
                })
    hotspots.sort(key=lambda x: -x["count"])

    total_matched_geom = sum(sum(row) for row in mat)
    exact_diag = sum(mat[i][i] for i in range(n))
    same_coarse_matched = sum(
        mat[ti][pi]
        for ti, tn in enumerate(class_names)
        for pi, pn in enumerate(class_names)
        if coarse_mapping[tn] == coarse_mapping[pn]
    )

    return {
        "iou_threshold_geometry": iou_th,
        "class_names": class_names,
        "matrix_14x14_rows_true_cols_pred": mat,
        "missed_fn_per_true_class": dict(zip(class_names, missed_fn)),
        "unmatched_fp_breakdown_per_pred_class": {
            cn: {
                "total_unmatched": bg_fp_total[i],
                "ignored_region": bg_fp_ignored[i],
                "duplicate_on_matched_gt_iou_ge_030": bg_fp_dup_on_matched_gt[i],
                "confounder_overlap": bg_fp_confounder[i],
                "background_other": bg_fp_other[i],
            }
            for i, cn in enumerate(class_names)
        },
        "summary": {
            "total_geometry_matched_gts": total_matched_geom,
            "exact_class_correct": exact_diag,
            "class_confused_on_matched_geometry": total_matched_geom - exact_diag,
            "classification_accuracy_given_localized": round(exact_diag / max(1, total_matched_geom), 4),
            "coarse_accuracy_given_localized": round(same_coarse_matched / max(1, total_matched_geom), 4),
            "cross_group_class_errors": total_matched_geom - same_coarse_matched,
            "within_group_class_errors": (same_coarse_matched - exact_diag),
            "total_completely_missed_fn": sum(missed_fn),
        },
        "top_confusion_pairs": hotspots,
    }


def compute_detailed_error_analysis(
    gt_data: dict[str, Any],
    base_preds: dict[str, list[dict[str, Any]]],
    class_aware_preds: dict[str, list[dict[str, Any]]],
    d4_preds: dict[str, list[dict[str, Any]]],
    npz_raw: Any,
    frames_meta: dict[str, Any],
    class_names: list[str],
    coarse_mapping: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Sections 4A-4F diagnostics + complete 44-frame breakdown."""
    # Decode low-conf candidate set >= 0.005 (iou=0.60, agnostic) for near-miss recovery check
    lowconf_preds, _ = decode_from_npz(npz_raw, frames_meta, class_names, 0.005, 0.60, True, 3000)

    gts_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    confs_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in gt_data["annotations"]:
        gts_by_frame[frame_key_of(ann["video_id"], ann["frame_index"])].append(ann)
    for ig in gt_data["ignore_regions"]:
        igns_by_frame[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)
    for cf in gt_data["non_vehicle_confounders"]:
        confs_by_frame[frame_key_of(cf["video_id"], cf["frame_index"])].append(cf)

    # Trackers for 4A..4F
    dist_stats = {k: {"gt": 0, "exact_tp": 0, "geom_tp": 0, "fn_exact": 0, "fn_geom": 0, "ious": [], "area_ratios": [], "recovered_below_010_exact": 0, "recovered_below_010_geom": 0} for k in ["near", "mid", "distant"]}
    area_sub_bins = [
        ("tiny_lt_400", 0, 400),
        ("small_400_1024", 400, 1024),
        ("mid_1024_2500", 1024, 2500),
        ("mid_2500_6400", 2500, 6400),
        ("near_ge_6400", 6400, 10**9),
    ]
    subbin_stats = {name: {"gt": 0, "exact_tp": 0, "geom_tp": 0} for name, _, _ in area_sub_bins}

    occ_stats = {k: {"gt": 0, "exact_tp": 0, "geom_tp": 0, "ious": []} for k in ["none", "partial", "heavy"]}
    trunc_stats = {"truncated": {"gt": 0, "exact_tp": 0, "geom_tp": 0, "ious": [], "area_ratios": []}, "non_truncated": {"gt": 0, "exact_tp": 0, "geom_tp": 0, "ious": [], "area_ratios": []}}
    ambig_stats = {"ambiguous_gt": 0, "exact_primary_match": 0, "candidate_class_match": 0, "other_class_match": 0, "geom_missed": 0, "examples": []}
    loc_quality = {"iou_ge_070": 0, "iou_050_070": 0, "weak_loc_030_050_missed_at_50": 0, "gt_total": 0}

    # Confounder & Ignore analysis
    confounder_type_gt_counts = Counter(cf["confounder_type"] for cf in gt_data["non_vehicle_confounders"])
    confounder_fp_counts = Counter()
    confounder_fp_pred_classes = Counter()
    confounder_fp_examples = []
    ignore_type_counts = Counter(ig["ignore_type"] for ig in gt_data["ignore_regions"])
    ignore_fp_by_type = Counter()
    ignore_fp_pred_classes = Counter()

    # Duplicate analysis (comparing base_preds vs class_aware vs d4)
    dup_gt_counts_base = 0
    dup_box_examples = []
    density_buckets = {"sparse_0_10": {"frames": 0, "gt": 0, "exact_tp": 0, "geom_tp": 0, "fp": 0, "dup_gts": 0}, "medium_11_30": {"frames": 0, "gt": 0, "exact_tp": 0, "geom_tp": 0, "fp": 0, "dup_gts": 0}, "dense_gt_30": {"frames": 0, "gt": 0, "exact_tp": 0, "geom_tp": 0, "fp": 0, "dup_gts": 0}}

    per_frame_details: dict[str, Any] = {}
    hardest_fn_examples: list[dict[str, Any]] = []

    for fk, meta in frames_meta.items():
        gts = gts_by_frame[fk]
        igns = igns_by_frame[fk]
        confs = confs_by_frame[fk]
        preds = base_preds[fk]
        preds_low = lowconf_preds[fk]
        preds_ca = class_aware_preds[fk]
        preds_d4 = d4_preds[fk]

        res_exact = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="class_name")
        res_geom = match_predictions_for_frame(preds, gts, igns, [0.50], label_key=None)
        m_ex = res_exact["matches_by_thr"][0.50]
        m_gm = res_geom["matches_by_thr"][0.50]

        g_boxes = np.array([g["bbox_xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        p_boxes = np.array([d["bbox_xyxy"] for d in res_geom["preds_sorted"]], dtype=np.float64) if res_geom["preds_sorted"] else np.zeros((0, 4))
        pl_boxes = np.array([d["bbox_xyxy"] for d in preds_low], dtype=np.float64) if preds_low else np.zeros((0, 4))
        i_boxes = np.array([ig["bbox_xyxy"] for ig in igns], dtype=np.float64) if igns else np.zeros((0, 4))
        c_boxes = np.array([cf["bbox_xyxy"] for cf in confs], dtype=np.float64) if confs else np.zeros((0, 4))

        iou_pg = compute_iou_matrix(p_boxes, g_boxes)
        iou_lg = compute_iou_matrix(pl_boxes, g_boxes)
        ioa_pi = compute_ioa_first(p_boxes, i_boxes)
        iou_pc = compute_iou_matrix(p_boxes, c_boxes)
        ioa_pc = compute_ioa_first(p_boxes, c_boxes)

        d_bucket = "sparse_0_10" if len(gts) <= 10 else ("medium_11_30" if len(gts) <= 30 else "dense_gt_30")
        density_buckets[d_bucket]["frames"] += 1
        density_buckets[d_bucket]["gt"] += len(gts)

        f_exact_tp = 0
        f_geom_tp = 0
        f_cls_err = 0
        f_conf_fp = 0
        dist_f = {k: {"gt": 0, "exact_tp": 0, "geom_tp": 0} for k in ["near", "mid", "distant"]}

        for gi, gt in enumerate(gts):
            loc_quality["gt_total"] += 1
            db = gt["distance_bin"]
            occ = gt["occlusion"]
            trk_key = "truncated" if gt["truncated"] else "non_truncated"
            area = float(gt["bbox_area"])
            dist_stats[db]["gt"] += 1
            dist_f[db]["gt"] += 1
            occ_stats[occ]["gt"] += 1
            trunc_stats[trk_key]["gt"] += 1
            for sname, lo, hi in area_sub_bins:
                if lo <= area < hi:
                    subbin_stats[sname]["gt"] += 1
                    break

            is_ex = m_ex["gt_matched_by"][gi] != -1
            pi_gm = m_gm["gt_matched_by"][gi]
            is_gm = pi_gm != -1

            if is_ex:
                f_exact_tp += 1
                density_buckets[d_bucket]["exact_tp"] += 1
                dist_stats[db]["exact_tp"] += 1
                dist_f[db]["exact_tp"] += 1
                occ_stats[occ]["exact_tp"] += 1
                trunc_stats[trk_key]["exact_tp"] += 1
                for sname, lo, hi in area_sub_bins:
                    if lo <= area < hi:
                        subbin_stats[sname]["exact_tp"] += 1
                        break
            else:
                dist_stats[db]["fn_exact"] += 1

            if is_gm:
                f_geom_tp += 1
                density_buckets[d_bucket]["geom_tp"] += 1
                matched_p = res_geom["preds_sorted"][pi_gm]
                iou_v = float(m_gm["pred_matched_iou"][pi_gm])
                p_area = max(1e-6, (matched_p["bbox_xyxy"][2] - matched_p["bbox_xyxy"][0]) * (matched_p["bbox_xyxy"][3] - matched_p["bbox_xyxy"][1]))
                aratio = p_area / max(1e-6, area)

                if matched_p["class_name"] != gt["class_name"]:
                    f_cls_err += 1
                if iou_v >= 0.70:
                    loc_quality["iou_ge_070"] += 1
                else:
                    loc_quality["iou_050_070"] += 1

                dist_stats[db]["geom_tp"] += 1
                dist_f[db]["geom_tp"] += 1
                dist_stats[db]["ious"].append(iou_v)
                dist_stats[db]["area_ratios"].append(aratio)
                occ_stats[occ]["geom_tp"] += 1
                occ_stats[occ]["ious"].append(iou_v)
                trunc_stats[trk_key]["geom_tp"] += 1
                trunc_stats[trk_key]["ious"].append(iou_v)
                trunc_stats[trk_key]["area_ratios"].append(aratio)
                for sname, lo, hi in area_sub_bins:
                    if lo <= area < hi:
                        subbin_stats[sname]["geom_tp"] += 1
                        break

                # Check overlapping extras on this GT at IoU >= 0.45 (duplicate box diagnostic)
                ov_preds = [idx for idx in range(len(res_geom["preds_sorted"])) if iou_pg[idx, gi] >= 0.45]
                if len(ov_preds) >= 2:
                    dup_gt_counts_base += 1
                    density_buckets[d_bucket]["dup_gts"] += 1
                    if len(dup_box_examples) < 12:
                        dup_box_examples.append({
                            "frame_key": fk,
                            "annotation_id": gt["annotation_id"],
                            "gt_class": gt["class_name"],
                            "preds": [{"class_name": res_geom["preds_sorted"][idx]["class_name"], "conf": res_geom["preds_sorted"][idx]["confidence"], "iou": round(float(iou_pg[idx, gi]), 3)} for idx in ov_preds],
                        })
            else:
                dist_stats[db]["fn_geom"] += 1
                # Check weak localization 0.30 <= IoU < 0.50
                if len(res_geom["preds_sorted"]) and float(iou_pg[:, gi].max()) >= 0.30:
                    loc_quality["weak_loc_030_050_missed_at_50"] += 1
                # Check near-miss candidate below conf=0.10
                if len(preds_low):
                    col_ious = iou_lg[:, gi]
                    ok_gm = np.where((col_ious >= 0.50) & np.array([d["confidence"] < 0.10 for d in preds_low]))[0]
                    if len(ok_gm) > 0:
                        dist_stats[db]["recovered_below_010_geom"] += 1
                    ok_ex = np.where((col_ious >= 0.50) & np.array([d["confidence"] < 0.10 and d["class_name"] == gt["class_name"] for d in preds_low]))[0]
                    if len(ok_ex) > 0:
                        dist_stats[db]["recovered_below_010_exact"] += 1
                if len(hardest_fn_examples) < 30 and area >= 1024:
                    hardest_fn_examples.append({
                        "frame_key": fk,
                        "annotation_id": gt["annotation_id"],
                        "class_name": gt["class_name"],
                        "distance_bin": db,
                        "area": area,
                        "occlusion": gt["occlusion"],
                        "truncated": gt["truncated"],
                        "bbox_xyxy": gt["bbox_xyxy"],
                        "best_pred_iou": round(float(iou_pg[:, gi].max()), 3) if len(res_geom["preds_sorted"]) else 0.0,
                        "best_sub010_iou": round(float(iou_lg[:, gi].max()), 3) if len(preds_low) else 0.0,
                    })

            # Ambiguous subset
            if gt.get("ambiguous"):
                ambig_stats["ambiguous_gt"] += 1
                if not is_gm:
                    ambig_stats["geom_missed"] += 1
                else:
                    pn = res_geom["preds_sorted"][pi_gm]["class_name"]
                    if pn == gt["class_name"]:
                        ambig_stats["exact_primary_match"] += 1
                    elif pn in gt.get("candidate_classes", []):
                        ambig_stats["candidate_class_match"] += 1
                    else:
                        ambig_stats["other_class_match"] += 1
                    if len(ambig_stats["examples"]) < 15:
                        ambig_stats["examples"].append({
                            "frame_key": fk,
                            "annotation_id": gt["annotation_id"],
                            "primary_gt": gt["class_name"],
                            "candidates": gt.get("candidate_classes", []),
                            "predicted": pn,
                            "conf": res_geom["preds_sorted"][pi_gm]["confidence"],
                        })

        # Unmatched FP audit (using exact match m_ex vs m_gm)
        f_exact_fp = f_exact_ign = 0
        for pi, pred in enumerate(res_exact["preds_sorted"]):
            if m_ex["pred_matched_gt"][pi] != -1:
                continue
            if m_ex["pred_ignored"][pi]:
                f_exact_ign += 1
                # Attribute ignore type
                if len(igns):
                    ig_idx = int(np.argmax(ioa_pi[pi]))
                    ignore_fp_by_type[igns[ig_idx]["ignore_type"]] += 1
                    ignore_fp_pred_classes[pred["class_name"]] += 1
                continue
            f_exact_fp += 1
            density_buckets[d_bucket]["fp"] += 1
            # Check confounder overlap for FPs that didn't match ANY GT object either
            # Re-find same pred inside res_geom or check directly via c_boxes / g_boxes
            max_gt_iou = float(compute_iou_matrix(np.array([pred["bbox_xyxy"]]), g_boxes).max()) if len(gts) else 0.0
            if max_gt_iou < 0.30 and len(confs):
                pi_c_iou = compute_iou_matrix(np.array([pred["bbox_xyxy"]]), c_boxes)[0]
                pi_c_ioa = compute_ioa_first(np.array([pred["bbox_xyxy"]]), c_boxes)[0]
                best_ci = int(np.argmax(pi_c_ioa))
                if pi_c_iou[best_ci] >= 0.30 or pi_c_ioa[best_ci] >= 0.40:
                    f_conf_fp += 1
                    ctype = confs[best_ci]["confounder_type"]
                    confounder_fp_counts[ctype] += 1
                    confounder_fp_pred_classes[pred["class_name"]] += 1
                    if len(confounder_fp_examples) < 20:
                        confounder_fp_examples.append({
                            "frame_key": fk,
                            "confounder_id": confs[best_ci]["confounder_id"],
                            "confounder_type": ctype,
                            "predicted_class": pred["class_name"],
                            "confidence": pred["confidence"],
                            "pred_bbox": pred["bbox_xyxy"],
                            "confounder_bbox": confs[best_ci]["bbox_xyxy"],
                            "iou": round(float(pi_c_iou[best_ci]), 3),
                            "ioa_pred": round(float(pi_c_ioa[best_ci]), 3),
                        })

        f_fn = len(gts) - f_exact_tp
        f_prec = f_exact_tp / (f_exact_tp + f_exact_fp) if (f_exact_tp + f_exact_fp) > 0 else (1.0 if f_fn == 0 else 0.0)
        f_rec = f_exact_tp / len(gts) if len(gts) > 0 else (1.0 if f_exact_fp == 0 else 0.0)
        f_f1 = (2 * f_prec * f_rec / (f_prec + f_rec)) if (f_prec + f_rec) > 0 else 0.0

        per_frame_details[fk] = {
            "frame_key": fk,
            "video_id": meta["video_id"],
            "frame_index": meta["frame_index"],
            "image_width": meta["image_width"],
            "image_height": meta["image_height"],
            "orientation": "portrait" if meta["image_height"] > meta["image_width"] else "landscape",
            "density_bucket": d_bucket,
            "gt_count": len(gts),
            "ignore_count": len(igns),
            "confounder_count": len(confs),
            "pred_count_baseline": len(preds),
            "pred_count_class_aware": len(preds_ca),
            "pred_count_d4_spatial": len(preds_d4),
            "d4_suppressed_count": len(preds) - len(preds_d4),
            "tp": f_exact_tp,
            "fp": f_exact_fp,
            "fp_ignored": f_exact_ign,
            "fn": f_fn,
            "precision": round(f_prec, 4),
            "recall": round(f_rec, 4),
            "f1": round(f_f1, 4),
            "geom_tp_any_class": f_geom_tp,
            "class_errors_on_localized": f_cls_err,
            "confounder_fp_count": f_conf_fp,
            "exact_recall_by_distance": {
                db: round(dist_f[db]["exact_tp"] / dist_f[db]["gt"], 4) if dist_f[db]["gt"] > 0 else "N/A"
                for db in ["near", "mid", "distant"]
            },
        }

    # Negative frame audit (V7_overhead_sparse_road__F0140)
    neg_fk = "V7_overhead_sparse_road__F0140"
    neg_audit = {}
    for c_test in [0.05, 0.10, 0.15, 0.25]:
        p_neg, _ = decode_from_npz(npz_raw, {neg_fk: frames_meta[neg_fk]}, class_names, c_test, 0.60, True, 1000)
        neg_audit[f"conf_{c_test:.2f}"] = {
            "fp_count": len(p_neg[neg_fk]),
            "detections": p_neg[neg_fk],
        }

    # Summarize cross-class duplicates comparing agnostic=False vs True vs D4
    ca_dup_pairs = 0
    for fk in frames_meta.keys():
        ps = class_aware_preds[fk]
        if len(ps) >= 2:
            pb = np.array([d["bbox_xyxy"] for d in ps])
            imat = compute_iou_matrix(pb, pb)
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    if imat[i, j] >= 0.60 and ps[i]["class_id"] != ps[j]["class_id"]:
                        ca_dup_pairs += 1

    def fmt_bin(b: dict[str, Any]) -> dict[str, Any]:
        g = max(1, b["gt"])
        out = {
            "gt_count": b["gt"],
            "exact_tp": b["exact_tp"],
            "geom_tp_any_class": b["geom_tp"],
            "exact_recall": round(b["exact_tp"] / g, 4),
            "geom_recall": round(b["geom_tp"] / g, 4),
            "mean_matched_iou": round(float(np.mean(b["ious"])), 4) if b["ious"] else None,
        }
        if "area_ratios" in b:
            out["mean_pred_gt_area_ratio"] = round(float(np.mean(b["area_ratios"])), 4) if b["area_ratios"] else None
            out["median_pred_gt_area_ratio"] = round(float(np.median(b["area_ratios"])), 4) if b["area_ratios"] else None
        if "recovered_below_010_geom" in b:
            out["fn_exact"] = b["fn_exact"]
            out["fn_geom"] = b["fn_geom"]
            out["near_miss_005_010_geom"] = b["recovered_below_010_geom"]
            out["near_miss_005_010_exact"] = b["recovered_below_010_exact"]
        return out

    err_report = {
        "operating_point": "OpenVINO FP16 GPU.0, conf=0.10, iou=0.60, agnostic_nms=True",
        "section_4A_small_and_distant": {
            "by_canonical_distance_bin": {k: fmt_bin(v) for k, v in dist_stats.items()},
            "by_fine_area_subbin": {
                k: {
                    "gt_count": v["gt"],
                    "exact_tp": v["exact_tp"],
                    "geom_tp": v["geom_tp"],
                    "exact_recall": round(v["exact_tp"] / max(1, v["gt"]), 4),
                    "geom_recall": round(v["geom_tp"] / max(1, v["gt"]), 4),
                }
                for k, v in subbin_stats.items()
            },
            "notable_non_distant_misses_sample": hardest_fn_examples,
        },
        "section_4B_dense_traffic_and_duplicates": {
            "by_frame_density": {
                k: {
                    "frame_count": v["frames"],
                    "gt_count": v["gt"],
                    "exact_tp": v["exact_tp"],
                    "geom_tp": v["geom_tp"],
                    "fp": v["fp"],
                    "exact_recall": round(v["exact_tp"] / max(1, v["gt"]), 4),
                    "geom_recall": round(v["geom_tp"] / max(1, v["gt"]), 4),
                    "gts_with_ge2_preds_iou45": v["dup_gts"],
                }
                for k, v in density_buckets.items()
            },
            "baseline_gts_with_duplicate_overlap_iou45": dup_gt_counts_base,
            "duplicate_overlap_examples": dup_box_examples,
            "class_aware_cross_class_dup_pairs_iou_ge_060": ca_dup_pairs,
            "total_preds_agnostic_nms_true": sum(len(v) for v in base_preds.values()),
            "total_preds_agnostic_nms_false": sum(len(v) for v in class_aware_preds.values()),
            "total_preds_d4_spatial": sum(len(v) for v in d4_preds.values()),
            "d4_suppressed_total": sum(len(base_preds[fk]) - len(d4_preds[fk]) for fk in frames_meta),
        },
        "section_4C_occlusion": {k: fmt_bin(v) for k, v in occ_stats.items()},
        "section_4D_truncation": {k: fmt_bin(v) for k, v in trunc_stats.items()},
        "section_4E_ambiguity_and_localization_quality": {
            "ambiguous_gt_analysis": ambig_stats,
            "localization_iou_distribution": loc_quality,
        },
        "section_4F_confounders_ignores_and_negative_frame": {
            "confounder_gt_counts": dict(confounder_type_gt_counts),
            "unmatched_confounder_fp_counts": dict(confounder_fp_counts),
            "total_confounder_fps": sum(confounder_fp_counts.values()),
            "confounder_fp_predicted_classes": dict(confounder_fp_pred_classes),
            "confounder_fp_examples": confounder_fp_examples,
            "ignore_region_gt_counts": dict(ignore_type_counts),
            "ignored_fp_by_type": dict(ignore_fp_by_type),
            "ignored_fp_predicted_classes": dict(ignore_fp_pred_classes),
            "negative_empty_frame_audit": {
                "frame_key": neg_fk,
                "gt_vehicle_count": len(gts_by_frame[neg_fk]),
                "confounder_count": len(confs_by_frame[neg_fk]),
                "threshold_results": neg_audit,
            },
        },
    }
    return err_report, per_frame_details


def main() -> None:
    run_evaluator_self_tests()

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_mapping = gt_data["coarse_mapping"]
    frames_meta = gt_data["frames"]

    npz_raw = np.load(PRED_DIR / "raw_ov_fp16_gpu_candidates_gt001.npz")
    parity_sum = json.loads((PRED_DIR / "inference_parity_summary.json").read_text(encoding="utf-8"))

    def load_preds(fname: str) -> dict[str, list[dict[str, Any]]]:
        p = json.loads((PRED_DIR / fname).read_text(encoding="utf-8"))
        return {fk: v["detections"] for fk, v in p["frames"].items()}

    base_preds = load_preds("baseline_uvh26_ov_fp16_gpu_conf010_iou060.json")
    conf015_preds = load_preds("uvh26_ov_fp16_gpu_conf015_iou060.json")
    conf025_preds = load_preds("uvh26_ov_fp16_gpu_conf025_iou045.json")
    ca_preds = load_preds("uvh26_ov_fp16_gpu_conf010_iou060_class_aware.json")
    d4_preds = load_preds("uvh26_ov_fp16_gpu_conf010_iou060_d4_spatial.json")
    pt_preds = load_preds("uvh26_pytorch_fp32_cpu_conf010_iou060.json")
    pt_ult_preds = load_preds("uvh26_pytorch_fp32_cpu_ultralytics_nms_conf010_iou060.json")

    # Decode full ranked AP curves at iou=0.60 and iou=0.45 with max_det=3000 & conf=0.005
    ranked_060_agn, _ = decode_from_npz(npz_raw, frames_meta, class_names, 0.005, 0.60, True, 3000)
    ranked_060_ca, _ = decode_from_npz(npz_raw, frames_meta, class_names, 0.005, 0.60, False, 3000)
    ranked_045_agn, _ = decode_from_npz(npz_raw, frames_meta, class_names, 0.005, 0.45, True, 3000)

    print("Evaluating primary baseline & comparison arms...", flush=True)
    eval_base = evaluate_dataset(gt_data, base_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_060_agn, label_key="class_name")
    eval_base_loc = evaluate_dataset(gt_data, base_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_060_agn, label_key=None)
    eval_015 = evaluate_dataset(gt_data, conf015_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_060_agn, label_key="class_name")
    eval_025 = evaluate_dataset(gt_data, conf025_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_045_agn, label_key="class_name")
    eval_ca = evaluate_dataset(gt_data, ca_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_060_ca, label_key="class_name")
    eval_d4 = evaluate_dataset(gt_data, d4_preds, class_names, coarse_mapping, ranked_preds_by_frame=None, label_key="class_name")
    eval_pt = evaluate_dataset(gt_data, pt_preds, class_names, coarse_mapping, ranked_preds_by_frame=None, label_key="class_name")
    eval_pt_ult = evaluate_dataset(gt_data, pt_ult_preds, class_names, coarse_mapping, ranked_preds_by_frame=None, label_key="class_name")

    # Coarse group evaluation (both group-level matching & exact-class aggregated by group)
    eval_coarse_base = evaluate_dataset(gt_data, base_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_060_agn, label_key="coarse_group")
    eval_coarse_015 = evaluate_dataset(gt_data, conf015_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_060_agn, label_key="coarse_group")
    eval_coarse_025 = evaluate_dataset(gt_data, conf025_preds, class_names, coarse_mapping, ranked_preds_by_frame=ranked_045_agn, label_key="coarse_group")

    # Exact-class aggregated by group helper
    agg_group: dict[str, Any] = {}
    for gname in ["passenger_vehicle", "two_wheeler", "three_wheeler", "heavy_commercial"]:
        members = [c for c, g in coarse_mapping.items() if g == gname]
        rows = [eval_base["per_label"][m] for m in members]
        gt_s = sum(r["gt_support"] for r in rows)
        tp_s = sum(r["tp"] for r in rows)
        fp_s = sum(r["fp"] for r in rows)
        fn_s = sum(r["fn"] for r in rows)
        pr = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
        rc = tp_s / gt_s if gt_s > 0 else 0.0
        f1_v = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        eval_rows = [r for r in rows if r["evaluated"]]
        agg_group[gname] = {
            "member_classes": members,
            "gt_support": gt_s,
            "exact_tp_sum": tp_s,
            "exact_fp_sum": fp_s,
            "exact_fn_sum": fn_s,
            "exact_aggregated_precision": round(pr, 4),
            "exact_aggregated_recall": round(rc, 4),
            "exact_aggregated_f1": round(f1_v, 4),
            "mean_exact_ap50_supported": round(float(np.mean([r["ap50"] for r in eval_rows])), 4),
            "mean_exact_ap50_95_supported": round(float(np.mean([r["ap50_95"] for r in eval_rows])), 4),
        }

    # Cross-runtime detection matching parity (OV FP16 vs PyTorch FP32)
    identical_det_counts = 0
    matched_ov_pt = 0
    total_ov = 0
    for fk in frames_meta.keys():
        op = base_preds[fk]
        pp = pt_preds[fk]
        total_ov += len(op)
        if len(op) == len(pp):
            identical_det_counts += 1
        # Greedy match by same class & IoU >= 0.99
        res_par = match_predictions_for_frame(op, pp, [], [0.99], label_key="class_name")
        matched_ov_pt += sum(1 for x in res_par["matches_by_thr"][0.99]["pred_matched_gt"] if x != -1)

    # 1. stage2_baseline_metrics.json
    baseline_json = {
        "dataset": "phase6_detection_gt_v1 (44 frames, 1285 vehicles, 58 ignore regions)",
        "primary_baseline": {
            "name": "Phase 5 G4 Baseline (OpenVINO FP16 GPU.0, conf=0.10, iou=0.60, agnostic_nms=True, max_det=1000)",
            "exact_class_micro": eval_base["micro"],
            "exact_class_macro_supported_12": eval_base["macro_supported_classes"],
            "exact_class_macro_well_supported_11": eval_base["macro_well_supported_classes"],
            "coarse_group_level": eval_coarse_base["micro"] | {"macro_groups": eval_coarse_base["macro_supported_classes"]},
            "class_agnostic_localization": eval_base_loc["micro"] | {"ap50": eval_base_loc["per_label"]["all_vehicles"]["ap50"], "ap50_95": eval_base_loc["per_label"]["all_vehicles"]["ap50_95"]},
        },
        "comparison_arms": {
            "conf015_iou060_agnostic": {
                "micro": eval_015["micro"],
                "macro_supported_12": eval_015["macro_supported_classes"],
                "coarse_micro": eval_coarse_015["micro"],
            },
            "conf025_iou045_agnostic": {
                "micro": eval_025["micro"],
                "macro_supported_12": eval_025["macro_supported_classes"],
                "coarse_micro": eval_coarse_025["micro"],
            },
            "conf010_iou060_class_aware_nms": {
                "micro": eval_ca["micro"],
                "macro_supported_12": eval_ca["macro_supported_classes"],
            },
            "conf010_iou060_d4_spatial_filtered": {
                "micro": eval_d4["micro"],
                "macro_supported_12": eval_d4["macro_supported_classes"],
                "note": "AP computed over thresholded operating detections (>=0.10) after D4 filter",
            },
            "pytorch_fp32_cpu_cv2nms": {
                "micro": eval_pt["micro"],
            },
            "pytorch_fp32_cpu_ultralytics_nms": {
                "micro": eval_pt_ult["micro"],
            },
        },
        "ov_fp16_vs_pytorch_fp32_parity": parity_sum | {
            "frames_with_exact_identical_det_count": identical_det_counts,
            "ov_detections_matched_within_iou099_same_class": matched_ov_pt,
            "ov_total_detections": total_ov,
            "detection_parity_rate": round(matched_ov_pt / max(1, total_ov), 4),
        },
    }
    (STAGE2_DIR / "stage2_baseline_metrics.json").write_text(json.dumps(baseline_json, indent=2), encoding="utf-8")

    # 2. stage2_per_class_metrics.json
    per_class_combined = {}
    for cn in class_names:
        b = dict(eval_base["per_label"][cn])
        b["coarse_group"] = coarse_mapping[cn]
        b["at_conf_015_iou_060"] = {k: eval_015["per_label"][cn].get(k) for k in ["tp", "fp", "fn", "precision", "recall", "f1"]}
        b["at_conf_025_iou_045"] = {k: eval_025["per_label"][cn].get(k) for k in ["tp", "fp", "fn", "precision", "recall", "f1"]}
        per_class_combined[cn] = b
    per_class_json = {
        "baseline_config": "OpenVINO FP16 GPU.0, conf=0.10, iou=0.60, agnostic_nms=True",
        "low_support_rule": f"gt_support < {LOW_SUPPORT_THRESHOLD} flagged as low_support=true (Mini-bus=8)",
        "absent_class_rule": "gt_support == 0 marked N/A and excluded from mAP denominators (tempo-traveller=0, Others=0)",
        "macro_supported_summary_12_classes": eval_base["macro_supported_classes"],
        "macro_well_supported_summary_11_classes": eval_base["macro_well_supported_classes"],
        "classes": per_class_combined,
    }
    (STAGE2_DIR / "stage2_per_class_metrics.json").write_text(json.dumps(per_class_json, indent=2), encoding="utf-8")

    # 3. stage2_coarse_group_metrics.json
    coarse_json = {
        "coarse_mapping": coarse_mapping,
        "evaluation_notes": (
            "Coarse-group evaluation is reported in two complementary ways: (1) group_level_1to1_matching maps predictions and GT "
            "into coarse groups before 1-to-1 greedy matching (tolerant of within-group label swaps like Sedan<->Hatchback); "
            "(2) exact_class_aggregated sums exact-class TP/FP/FN per group (preserving intra-group classification errors)."
        ),
        "at_conf010_iou060": {
            "group_level_1to1_matching": eval_coarse_base["per_label"],
            "group_level_macro": eval_coarse_base["macro_supported_classes"],
            "group_level_micro": eval_coarse_base["micro"],
            "exact_class_aggregated_by_group": agg_group,
        },
        "at_conf015_iou060": {
            "group_level_1to1_matching": eval_coarse_015["per_label"],
            "group_level_micro": eval_coarse_015["micro"],
        },
        "at_conf025_iou045": {
            "group_level_1to1_matching": eval_coarse_025["per_label"],
            "group_level_micro": eval_coarse_025["micro"],
        },
    }
    (STAGE2_DIR / "stage2_coarse_group_metrics.json").write_text(json.dumps(coarse_json, indent=2), encoding="utf-8")

    # 4. stage2_confusion_matrix.json
    cm_010 = build_confusion_matrix(gt_data, base_preds, class_names, coarse_mapping, iou_th=0.50)
    cm_025 = build_confusion_matrix(gt_data, conf025_preds, class_names, coarse_mapping, iou_th=0.50)
    (STAGE2_DIR / "stage2_confusion_matrix.json").write_text(
        json.dumps({"baseline_conf010_iou060": cm_010, "conf025_iou045_summary": cm_025["summary"], "conf025_top_confusion_pairs": cm_025["top_confusion_pairs"][:15]}, indent=2),
        encoding="utf-8",
    )

    # 5. stage2_error_analysis.json + stage2_frame_level_results.json
    err_json, frame_details = compute_detailed_error_analysis(
        gt_data, base_preds, ca_preds, d4_preds, npz_raw, frames_meta, class_names, coarse_mapping
    )
    (STAGE2_DIR / "stage2_error_analysis.json").write_text(json.dumps(err_json, indent=2), encoding="utf-8")
    (STAGE2_DIR / "stage2_frame_level_results.json").write_text(json.dumps({"frame_count": len(frame_details), "frames": frame_details}, indent=2), encoding="utf-8")

    # 6. stage2_threshold_experiments.json (7 conf x 6 iou x 2 agnostic + ranked mAP per iou)
    conf_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
    iou_grid = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    ranked_by_iou_agn: dict[tuple[float, bool], dict[str, list[dict[str, Any]]]] = {}
    ranked_map_summary = {}

    for agn in [True, False]:
        for i_th in iou_grid:
            rk, rk_ms = decode_from_npz(npz_raw, frames_meta, class_names, 0.005, i_th, agn, 3000)
            ranked_by_iou_agn[(i_th, agn)] = rk
            # Evaluate pure ranked mAP once per (iou, agn)
            ev_rk = evaluate_dataset(gt_data, rk, class_names, coarse_mapping, ranked_preds_by_frame=rk, label_key="class_name")
            ev_rk_c = evaluate_dataset(gt_data, rk, class_names, coarse_mapping, ranked_preds_by_frame=rk, label_key="coarse_group")
            key = f"iou_{i_th:.2f}_agn_{int(agn)}"
            ranked_map_summary[key] = {
                "iou_threshold": i_th,
                "agnostic_nms": agn,
                "exact_map50": ev_rk["macro_supported_classes"]["map50"],
                "exact_map50_95": ev_rk["macro_supported_classes"]["map50_95"],
                "exact_well_supported_map50": ev_rk["macro_well_supported_classes"]["map50"],
                "coarse_map50": ev_rk_c["macro_supported_classes"]["map50"],
                "coarse_map50_95": ev_rk_c["macro_supported_classes"]["map50_95"],
                "nms_time_44frames_ms": round(rk_ms, 2),
            }

    matrix_cells = []
    for agn in [True, False]:
        for c_th in conf_grid:
            for i_th in iou_grid:
                preds_cell, nms_ms = decode_from_npz(npz_raw, frames_meta, class_names, c_th, i_th, agn, 1000)
                ev_cell = evaluate_dataset(gt_data, preds_cell, class_names, coarse_mapping, iou_thrs=[0.50], ranked_preds_by_frame=None, label_key="class_name")
                ev_cell_c = evaluate_dataset(gt_data, preds_cell, class_names, coarse_mapping, iou_thrs=[0.50], ranked_preds_by_frame=None, label_key="coarse_group")
                rk_key = f"iou_{i_th:.2f}_agn_{int(agn)}"
                m = ev_cell["micro"]
                cm = ev_cell_c["micro"]
                matrix_cells.append({
                    "conf_threshold": c_th,
                    "iou_threshold": i_th,
                    "agnostic_nms": agn,
                    "exact_tp": m["tp"],
                    "exact_fp": m["fp"],
                    "exact_fp_ignored": m["fp_ignored"],
                    "exact_fn": m["fn"],
                    "exact_precision": m["precision"],
                    "exact_recall": m["recall"],
                    "exact_f1": m["f1"],
                    "macro_f1": ev_cell["macro_supported_classes"]["macro_f1"],
                    "coarse_precision": cm["precision"],
                    "coarse_recall": cm["recall"],
                    "coarse_f1": cm["f1"],
                    "ranked_exact_map50_at_iou": ranked_map_summary[rk_key]["exact_map50"],
                    "ranked_exact_map50_95_at_iou": ranked_map_summary[rk_key]["exact_map50_95"],
                    "nms_44frames_ms": round(nms_ms, 2),
                })

    best_f1_agn = max([x for x in matrix_cells if x["agnostic_nms"]], key=lambda x: x["exact_f1"])
    best_coarse_f1_agn = max([x for x in matrix_cells if x["agnostic_nms"]], key=lambda x: x["coarse_f1"])
    thresh_json = {
        "conf_grid": conf_grid,
        "iou_grid": iou_grid,
        "agnostic_modes": [True, False],
        "ranked_map_by_nms_iou": ranked_map_summary,
        "best_operating_point_exact_f1_agnostic": best_f1_agn,
        "best_operating_point_coarse_f1_agnostic": best_coarse_f1_agn,
        "baseline_conf010_iou060_agnostic": next(
            x for x in matrix_cells if x["conf_threshold"] == 0.10 and x["iou_threshold"] == 0.60 and x["agnostic_nms"]
        ),
        "matrix_results": matrix_cells,
    }
    (STAGE2_DIR / "stage2_threshold_experiments.json").write_text(json.dumps(thresh_json, indent=2), encoding="utf-8")

    print("STEP 3 COMPLETE!", flush=True)
    print("Baseline Micro (exact, ignore-aware):", json.dumps(baseline_json["primary_baseline"]["exact_class_micro"]), flush=True)
    print("Baseline Macro Supported 12:", json.dumps(baseline_json["primary_baseline"]["exact_class_macro_supported_12"]), flush=True)
    print("Baseline Coarse Group Micro:", json.dumps(eval_coarse_base["micro"]), flush=True)
    print("Baseline Class-Agnostic Loc:", json.dumps(baseline_json["primary_baseline"]["class_agnostic_localization"]), flush=True)
    print("Best Exact F1 Operating Point (Agnostic):", json.dumps(best_f1_agn), flush=True)


if __name__ == "__main__":
    main()
