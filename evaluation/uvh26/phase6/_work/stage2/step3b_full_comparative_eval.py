"""Phase 6 Stage 2 Step 3b: Complete UVH-26 vs YOLO26n Comparative Metrics & Analysis.

Produces all standardized Section 9 metric deliverables under `stage2/`:
- `detection_metrics.json` (10 IoU thresholds 0.50..0.95 for both detectors + 44-frame summary)
- `per_class_metrics.json` (UVH-26 14 classes with PR curve points + YOLO26n COCO breakdown)
- `coarse_group_metrics.json` (4 groups + 3 COCO-representable groups + class-agnostic localization)
- `difficulty_analysis.json` (distance, occlusion, truncation, ambiguous vs non-ambiguous, density, confounders, ignores, negative frame)
- `confidence_threshold_analysis.json` (controlled sweep [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50] x iou)
- `confusion_matrix.json` (UVH-26 14x14 + YOLO26n COCO-vs-Stage1 14-class cross-confusion matrix)
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics.utils.ops import scale_boxes

from step2b_audit_and_yolo26n_infer import (
    COCO_TO_COARSE,
    ROAD_VEHICLE_WITH_BIKE,
    VEHICLE_CLASS_IDS,
    log_event,
)
from step3_evaluate_metrics_and_errors import (
    IOU_THRS_COCO,
    REC_THRS_101,
    build_confusion_matrix,
    compute_ap_from_pr,
    compute_ioa_first,
    compute_iou_matrix,
    decode_from_npz,
    evaluate_dataset,
    frame_key_of,
    match_predictions_for_frame,
    run_evaluator_self_tests,
)

PROJ_ROOT = Path(__file__).resolve().parents[5]
STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
PRED_DIR = STAGE2_DIR / "predictions"
LOG_FILE = STAGE2_DIR / "logs" / "stage2_execution.log"


def decode_coco_from_npz(
    npz_data: Any,
    frames_meta: dict[str, Any],
    coco_names: dict[int, str],
    allowed_cids: set[int],
    conf_th: float,
    iou_th: float,
    agnostic_nms: bool = False,
    max_det: int = 3000,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    t0 = time.perf_counter()
    preds_by_frame: dict[str, list[dict[str, Any]]] = {}
    allowed_list = sorted(allowed_cids)
    for fk, meta in frames_meta.items():
        arr = npz_data[fk]
        orig_hw = (meta["image_height"], meta["image_width"])
        cls_scores = arr[:, 4:]
        cls_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(arr)), cls_ids]
        mask = (scores > conf_th) & np.isin(cls_ids, allowed_list)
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
            cname = coco_names[cid]
            dets.append({
                "index": k,
                "class_id": cid,
                "class_name": cname,
                "coarse_group": COCO_TO_COARSE.get(cname, "other_coco"),
                "confidence": round(float(sc_f[idxs[k]]), 6),
                "bbox_xyxy": [round(float(v), 2) for v in xyxy[k]],
            })
        preds_by_frame[fk] = dets
    return preds_by_frame, (time.perf_counter() - t0) * 1000.0


def evaluate_op_across_10_ious(
    gt_data: dict[str, Any],
    preds_by_frame: dict[str, list[dict[str, Any]]],
    ranked_by_frame: dict[str, list[dict[str, Any]]] | None,
    label_key: str | None,
    labels_vocab: list[str],
    coarse_mapping: dict[str, str],
) -> dict[str, Any]:
    """Compute TP/FP/FP_ignored/FN/P/R/F1 AND ranked AP across ALL 10 IoU thresholds 0.50..0.95."""
    gts_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gt_counts = Counter()

    def lbl_of(rec: dict[str, Any]) -> str:
        if label_key is None:
            return "all_vehicles"
        if label_key == "coarse_group":
            return rec.get("coarse_group") or coarse_mapping[rec["class_name"]]
        return rec["class_name"]

    for ann in gt_data["annotations"]:
        fk = frame_key_of(ann["video_id"], ann["frame_index"])
        gts_by_f[fk].append(ann)
        gt_counts[lbl_of(ann)] += 1
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)

    frame_keys = list(gt_data["frames"].keys())
    tot_gt = sum(gt_counts[lb] for lb in labels_vocab) if label_key is not None else len(gt_data["annotations"])

    op_tp = Counter()
    op_fp = Counter()
    op_ign = Counter()
    for fk in frame_keys:
        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        preds = []
        for d in preds_by_frame.get(fk, []):
            dc = dict(d)
            if label_key == "coarse_group" and "coarse_group" not in dc:
                dc["coarse_group"] = coarse_mapping[dc["class_name"]]
            preds.append(dc)
        # Filter GTs if evaluating subset like 3-group COCO subset
        if label_key == "coarse_group":
            gts_use = [g for g in gts if lbl_of(g) in labels_vocab]
            preds_use = [p for p in preds if lbl_of(p) in labels_vocab]
        else:
            gts_use, preds_use = gts, preds
        res = match_predictions_for_frame(preds_use, gts_use, igns, IOU_THRS_COCO, label_key=label_key)
        for thr in IOU_THRS_COCO:
            m = res["matches_by_thr"][thr]
            for pi in range(len(res["preds_sorted"])):
                if m["pred_matched_gt"][pi] != -1:
                    op_tp[thr] += 1
                elif m["pred_ignored"][pi]:
                    op_ign[thr] += 1
                else:
                    op_fp[thr] += 1

    # Ranked AP per IoU threshold & per label
    ap_source = ranked_by_frame if ranked_by_frame is not None else preds_by_frame
    ap_recs: dict[str, dict[float, tuple[list[float], list[int]]]] = {
        lb: {thr: ([], []) for thr in IOU_THRS_COCO} for lb in labels_vocab
    }
    for fk in frame_keys:
        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        preds = []
        for d in ap_source.get(fk, []):
            dc = dict(d)
            if label_key == "coarse_group" and "coarse_group" not in dc:
                dc["coarse_group"] = coarse_mapping[dc["class_name"]]
            preds.append(dc)
        if label_key == "coarse_group":
            gts_use = [g for g in gts if lbl_of(g) in labels_vocab]
            preds_use = [p for p in preds if lbl_of(p) in labels_vocab]
        else:
            gts_use, preds_use = gts, preds
        res = match_predictions_for_frame(preds_use, gts_use, igns, IOU_THRS_COCO, label_key=label_key)
        for thr in IOU_THRS_COCO:
            m = res["matches_by_thr"][thr]
            for pi, pred in enumerate(res["preds_sorted"]):
                lb = lbl_of(pred)
                if lb not in ap_recs:
                    continue
                is_tp = 1 if m["pred_matched_gt"][pi] != -1 else 0
                if is_tp == 1 or not m["pred_ignored"][pi]:
                    ap_recs[lb][thr][0].append(float(pred["confidence"]))
                    ap_recs[lb][thr][1].append(is_tp)

    supported_labels = [lb for lb in labels_vocab if gt_counts[lb] > 0] if label_key is not None else ["all_vehicles"]
    by_iou: dict[str, Any] = {}
    map_list = []
    for thr in IOU_THRS_COCO:
        tp = int(op_tp[thr])
        fp = int(op_fp[thr])
        ign = int(op_ign[thr])
        fn = tot_gt - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / tot_gt if tot_gt > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        aps = []
        for lb in supported_labels:
            g_cnt = tot_gt if label_key is None else int(gt_counts[lb])
            sc, tpf = ap_recs[lb][thr]
            aps.append(compute_ap_from_pr(np.array(tpf, dtype=np.int32), np.array(sc, dtype=np.float64), g_cnt)["ap_coco_101"])
        mean_ap = float(np.mean(aps)) if aps else 0.0
        map_list.append(mean_ap)
        by_iou[f"{thr:.2f}"] = {
            "tp": tp,
            "fp": fp,
            "fp_ignored": ign,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "map": round(mean_ap, 4),
        }

    return {
        "gt_count": tot_gt,
        "supported_label_count": len(supported_labels),
        "ap50": by_iou["0.50"]["map"],
        "ap75": by_iou["0.75"]["map"],
        "map50_95": round(float(np.mean(map_list)), 4),
        "by_iou_threshold": by_iou,
    }


def extract_101pt_pr_curve(
    gt_data: dict[str, Any],
    ranked_preds: dict[str, list[dict[str, Any]]],
    label_key: str | None,
    labels_vocab: list[str],
    coarse_mapping: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Compute exact 101-point COCO PR curve envelope at IoU=0.50 for plotting."""
    gts_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gt_counts = Counter()

    def lbl_of(rec: dict[str, Any]) -> str:
        if label_key is None:
            return "all_vehicles"
        if label_key == "coarse_group":
            return rec.get("coarse_group") or coarse_mapping[rec["class_name"]]
        return rec["class_name"]

    for ann in gt_data["annotations"]:
        gts_by_f[frame_key_of(ann["video_id"], ann["frame_index"])].append(ann)
        gt_counts[lbl_of(ann)] += 1
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)

    recs_per_lb: dict[str, tuple[list[float], list[int]]] = {lb: ([], []) for lb in labels_vocab}
    for fk in gt_data["frames"].keys():
        preds = []
        for d in ranked_preds.get(fk, []):
            dc = dict(d)
            if label_key == "coarse_group" and "coarse_group" not in dc:
                dc["coarse_group"] = coarse_mapping[dc["class_name"]]
            preds.append(dc)
        res = match_predictions_for_frame(preds, gts_by_f[fk], igns_by_f[fk], [0.50], label_key=label_key)
        m = res["matches_by_thr"][0.50]
        for pi, pred in enumerate(res["preds_sorted"]):
            lb = lbl_of(pred)
            if lb not in recs_per_lb:
                continue
            is_tp = 1 if m["pred_matched_gt"][pi] != -1 else 0
            if is_tp == 1 or not m["pred_ignored"][pi]:
                recs_per_lb[lb][0].append(float(pred["confidence"]))
                recs_per_lb[lb][1].append(is_tp)

    curves = {}
    for lb in labels_vocab:
        g_cnt = int(gt_counts[lb]) if label_key is not None else len(gt_data["annotations"])
        if g_cnt == 0:
            curves[lb] = {"gt_support": 0, "ap50": "N/A", "rec_grid": [], "prec_env": []}
            continue
        sc, tpf = recs_per_lb[lb]
        if not sc:
            curves[lb] = {"gt_support": g_cnt, "ap50": 0.0, "rec_grid": [round(float(r), 2) for r in REC_THRS_101], "prec_env": [0.0] * 101}
            continue
        order = np.argsort(-np.array(sc), kind="mergesort")
        tp = np.array(tpf)[order].astype(np.float64)
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(1.0 - tp)
        rec = tp_cum / float(g_cnt)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        env = prec.copy()
        for i in range(len(env) - 2, -1, -1):
            env[i] = max(env[i], env[i + 1])
        inds = np.searchsorted(rec, REC_THRS_101, side="left")
        q = [round(float(env[idx]), 4) if idx < len(env) else 0.0 for idx in inds]
        curves[lb] = {
            "gt_support": g_cnt,
            "ap50": round(float(np.mean(q)), 4),
            "rec_grid": [round(float(r), 2) for r in REC_THRS_101],
            "prec_env": q,
        }
    return curves


def evaluate_difficulty_for_detector(
    gt_data: dict[str, Any],
    preds_by_frame: dict[str, list[dict[str, Any]]],
    coarse_mapping: dict[str, str],
    mode_label: str,
    exact_match_supported: bool,
    all_road_preds_with_person: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Compute distance, occlusion, truncation, ambiguous vs non-ambiguous, confounders, ignores, negative frame."""
    gts_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    confs_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in gt_data["annotations"]:
        gts_by_f[frame_key_of(ann["video_id"], ann["frame_index"])].append(ann)
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)
    for cf in gt_data["non_vehicle_confounders"]:
        confs_by_f[frame_key_of(cf["video_id"], cf["frame_index"])].append(cf)

    dist_bins = {k: {"gt": 0, "exact_tp": 0, "coarse_tp": 0, "geom_tp": 0, "ious_geom": [], "pred_fp_in_size_bin": 0} for k in ["near", "mid", "distant"]}
    occ_bins = {k: {"gt": 0, "exact_tp": 0, "coarse_tp": 0, "geom_tp": 0, "ious_geom": []} for k in ["none", "partial", "heavy"]}
    trunc_bins = {k: {"gt": 0, "exact_tp": 0, "coarse_tp": 0, "geom_tp": 0, "ious_geom": []} for k in ["truncated", "non_truncated"]}
    ambig_bins = {k: {"gt": 0, "exact_tp": 0, "coarse_tp": 0, "geom_tp": 0, "candidate_tolerant_tp": 0, "ious_geom": []} for k in ["ambiguous", "non_ambiguous"]}

    dup_gt_ge2_iou45 = 0
    ign_fp_cnt = 0
    conf_fp_by_type = Counter()
    conf_fp_by_pred_cls = Counter()
    person_over_conf_cnt = 0

    for fk in gt_data["frames"].keys():
        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        confs = confs_by_f[fk]
        preds = []
        for d in preds_by_frame.get(fk, []):
            dc = dict(d)
            if "coarse_group" not in dc:
                dc["coarse_group"] = coarse_mapping[dc["class_name"]]
            preds.append(dc)

        res_ex = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="class_name") if exact_match_supported else None
        res_co = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="coarse_group")
        res_gm = match_predictions_for_frame(preds, gts, igns, [0.50], label_key=None)

        m_ex = res_ex["matches_by_thr"][0.50] if res_ex else None
        m_co = res_co["matches_by_thr"][0.50]
        m_gm = res_gm["matches_by_thr"][0.50]

        g_boxes = np.array([g["bbox_xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        p_boxes = np.array([p["bbox_xyxy"] for p in res_gm["preds_sorted"]], dtype=np.float64) if res_gm["preds_sorted"] else np.zeros((0, 4))
        c_boxes = np.array([c["bbox_xyxy"] for c in confs], dtype=np.float64) if confs else np.zeros((0, 4))
        iou_pg = compute_iou_matrix(p_boxes, g_boxes)

        for gi, g in enumerate(gts):
            db = g["distance_bin"]
            oc = g["occlusion"]
            tr = "truncated" if g["truncated"] else "non_truncated"
            am = "ambiguous" if g.get("ambiguous") else "non_ambiguous"

            hit_ex = 1 if (m_ex and m_ex["gt_matched_by"][gi] != -1) else 0
            hit_co = 1 if m_co["gt_matched_by"][gi] != -1 else 0
            pi_gm = m_gm["gt_matched_by"][gi]
            hit_gm = 1 if pi_gm != -1 else 0
            iou_v = float(m_gm["pred_matched_iou"][pi_gm]) if hit_gm else None

            if exact_match_supported and hit_gm:
                pname = res_gm["preds_sorted"][pi_gm]["class_name"]
                if pname == g["class_name"] or pname in g.get("candidate_classes", []):
                    ambig_bins[am]["candidate_tolerant_tp"] += 1

            for bmap, key in [(dist_bins, db), (occ_bins, oc), (trunc_bins, tr), (ambig_bins, am)]:
                bmap[key]["gt"] += 1
                bmap[key]["exact_tp"] += hit_ex
                bmap[key]["coarse_tp"] += hit_co
                bmap[key]["geom_tp"] += hit_gm
                if iou_v is not None:
                    bmap[key]["ious_geom"].append(iou_v)

            if hit_gm and sum(1 for pi in range(len(res_gm["preds_sorted"])) if iou_pg[pi, gi] >= 0.45) >= 2:
                dup_gt_ge2_iou45 += 1

        # Unmatched geom FPs & confounder / ignore / size-bin attribution
        for pi, p in enumerate(res_gm["preds_sorted"]):
            if m_gm["pred_matched_gt"][pi] != -1:
                continue
            if m_gm["pred_ignored"][pi]:
                ign_fp_cnt += 1
                continue
            area_p = (p["bbox_xyxy"][2] - p["bbox_xyxy"][0]) * (p["bbox_xyxy"][3] - p["bbox_xyxy"][1])
            pdb = "near" if area_p >= 6400 else ("mid" if area_p >= 1024 else "distant")
            dist_bins[pdb]["pred_fp_in_size_bin"] += 1
            if len(confs):
                p_arr = np.array([p["bbox_xyxy"]], dtype=np.float64)
                ci = compute_iou_matrix(p_arr, c_boxes)[0]
                ca = compute_ioa_first(p_arr, c_boxes)[0]
                bi = int(np.argmax(ca))
                if ci[bi] >= 0.30 or ca[bi] >= 0.40:
                    conf_fp_by_type[confs[bi]["confounder_type"]] += 1
                    conf_fp_by_pred_cls[p["class_name"]] += 1

        if all_road_preds_with_person is not None and len(confs):
            persons = [d for d in all_road_preds_with_person.get(fk, []) if d["class_name"] == "person"]
            if persons:
                pb = np.array([d["bbox_xyxy"] for d in persons], dtype=np.float64)
                ci = compute_iou_matrix(pb, c_boxes)
                ca = compute_ioa_first(pb, c_boxes)
                for pi in range(len(persons)):
                    if ci[pi].max() >= 0.30 or ca[pi].max() >= 0.40:
                        person_over_conf_cnt += 1

    def finalize_group(gdict: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in gdict.items():
            g = max(1, v["gt"])
            row = {
                "gt_count": v["gt"],
                "exact_recall": round(v["exact_tp"] / g, 4) if exact_match_supported else "N/A",
                "coarse_recall": round(v["coarse_tp"] / g, 4),
                "geom_recall": round(v["geom_tp"] / g, 4),
                "geom_fn": v["gt"] - v["geom_tp"],
                "mean_matched_iou_geom": round(float(np.mean(v["ious_geom"])), 4) if v["ious_geom"] else None,
            }
            if "pred_fp_in_size_bin" in v:
                row["unmatched_geom_fp_in_size_bin"] = v["pred_fp_in_size_bin"]
            if "candidate_tolerant_tp" in v and exact_match_supported:
                row["candidate_tolerant_recall"] = round(v["candidate_tolerant_tp"] / g, 4)
            out[k] = row
        return out

    neg_fk = "V7_overhead_sparse_road__F0140"
    return {
        "model_arm": mode_label,
        "by_distance_bin": finalize_group(dist_bins),
        "by_occlusion": finalize_group(occ_bins),
        "by_truncation": finalize_group(trunc_bins),
        "by_ambiguity": finalize_group(ambig_bins),
        "gts_with_ge2_overlapping_preds_iou45": dup_gt_ge2_iou45,
        "ignored_fps_within_58_ignore_regions": ign_fp_cnt,
        "confounder_triggered_fps": {
            "total_vehicle_fps_on_confounders": sum(conf_fp_by_type.values()),
            "by_confounder_type": dict(conf_fp_by_type),
            "by_predicted_class": dict(conf_fp_by_pred_cls),
            "person_class_detections_overlapping_confounders": person_over_conf_cnt if all_road_preds_with_person is not None else "N/A",
        },
        "negative_empty_frame_V7_F0140_fp_count": len(preds_by_frame.get(neg_fk, [])),
    }


def main() -> None:
    run_evaluator_self_tests()
    log_event(LOG_FILE, "=== STAGE 2 STEP 3B COMPARATIVE METRICS START ===")

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    uvh_classes = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_mapping = gt_data["coarse_mapping"]
    frames_meta = gt_data["frames"]

    uvh_all = json.loads((STAGE2_DIR / "uvh26_predictions.json").read_text(encoding="utf-8"))["arms"]
    y26_all = json.loads((STAGE2_DIR / "yolo26n_predictions.json").read_text(encoding="utf-8"))["arms"]
    audit = json.loads((STAGE2_DIR / "model_configuration_audit.json").read_text(encoding="utf-8"))
    coco_names = {int(k): v for k, v in enumerate(["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"])}  # Wait: load actual 80 names from npz or pt!
    # Load full 80 COCO names directly from ultralytics YOLO yaml / yolo26n.pt cleanly
    from ultralytics import YOLO
    y_tmp = YOLO(str(PROJ_ROOT / "models/object_detection/yolo26n.pt"), task="detect")
    coco_names = {int(k): str(v) for k, v in y_tmp.model.names.items()}
    del y_tmp

    uvh_npz = np.load(PRED_DIR / "raw_ov_fp16_gpu_candidates_gt001.npz")
    y26_npz = np.load(PRED_DIR / "raw_yolo26n_ov_gpu_candidates_gt002.npz")

    uvh_base = {fk: v["detections"] for fk, v in uvh_all["baseline_uvh26_ov_fp16_gpu_conf010_iou060"]["frames"].items()}
    uvh_025 = {fk: v["detections"] for fk, v in uvh_all["uvh26_ov_fp16_gpu_conf025_iou045"]["frames"].items()}
    uvh_ca = {fk: v["detections"] for fk, v in uvh_all["uvh26_ov_fp16_gpu_conf010_iou060_class_aware"]["frames"].items()}

    y26_prod = {fk: v["detections"] for fk, v in y26_all["yolo26n_prod_balanced_ov_gpu_conf025_iou045_veh"]["frames"].items()}
    y26_bike = {fk: v["detections"] for fk, v in y26_all["yolo26n_ov_gpu_conf025_iou045_veh_plus_bike"]["frames"].items()}
    y26_010 = {fk: v["detections"] for fk, v in y26_all["yolo26n_ov_gpu_conf010_iou060_veh_plus_bike"]["frames"].items()}
    y26_rect = {fk: v["detections"] for fk, v in y26_all["yolo26n_pytorch_fp32_rect_true_conf025_iou045_veh"]["frames"].items()}
    y26_person = {fk: v["detections"] for fk, v in y26_all["yolo26n_ov_gpu_conf025_iou045_all_road_incl_person"]["frames"].items()}

    uvh_rk_060, _ = decode_from_npz(uvh_npz, frames_meta, uvh_classes, 0.005, 0.60, True, 3000)
    uvh_rk_045, _ = decode_from_npz(uvh_npz, frames_meta, uvh_classes, 0.005, 0.45, True, 3000)
    uvh_rk_ca, _ = decode_from_npz(uvh_npz, frames_meta, uvh_classes, 0.005, 0.60, False, 3000)

    y26_rk_045_veh, _ = decode_coco_from_npz(y26_npz, frames_meta, coco_names, set(VEHICLE_CLASS_IDS.keys()), 0.005, 0.45, False, 3000)
    y26_rk_045_bike, _ = decode_coco_from_npz(y26_npz, frames_meta, coco_names, set(ROAD_VEHICLE_WITH_BIKE.keys()), 0.005, 0.45, False, 3000)
    y26_rk_060_bike, _ = decode_coco_from_npz(y26_npz, frames_meta, coco_names, set(ROAD_VEHICLE_WITH_BIKE.keys()), 0.005, 0.60, False, 3000)

    coarse_4 = ["passenger_vehicle", "two_wheeler", "three_wheeler", "heavy_commercial"]
    coarse_3_coco = ["passenger_vehicle", "two_wheeler", "heavy_commercial"]

    # 1. detection_metrics.json (ALL 10 IoU thresholds)
    log_event(LOG_FILE, "Computing 10-IoU-threshold detection_metrics.json...")
    det_metrics = {
        "iou_thresholds_evaluated": IOU_THRS_COCO,
        "uvh26": {
            "exact_14_class_baseline_conf010_iou060": evaluate_op_across_10_ious(gt_data, uvh_base, uvh_rk_060, "class_name", uvh_classes, coarse_mapping),
            "coarse_4_group_baseline_conf010_iou060": evaluate_op_across_10_ious(gt_data, uvh_base, uvh_rk_060, "coarse_group", coarse_4, coarse_mapping),
            "coarse_3_coco_subset_baseline_conf010_iou060": evaluate_op_across_10_ious(gt_data, uvh_base, uvh_rk_060, "coarse_group", coarse_3_coco, coarse_mapping),
            "class_agnostic_baseline_conf010_iou060": evaluate_op_across_10_ious(gt_data, uvh_base, uvh_rk_060, None, ["all_vehicles"], coarse_mapping),
            "exact_14_class_conf025_iou045": evaluate_op_across_10_ious(gt_data, uvh_025, uvh_rk_045, "class_name", uvh_classes, coarse_mapping),
            "coarse_4_group_conf025_iou045": evaluate_op_across_10_ious(gt_data, uvh_025, uvh_rk_045, "coarse_group", coarse_4, coarse_mapping),
            "exact_14_class_aware_nms_conf010_iou060": evaluate_op_across_10_ious(gt_data, uvh_ca, uvh_rk_ca, "class_name", uvh_classes, coarse_mapping),
        },
        "yolo26n": {
            "note_taxonomy": "COCO-80 has no 14 Indian fine vehicle classes or Three-wheeler; evaluated at 4-group, 3-COCO-group, and class-agnostic vehicle localization.",
            "prod_veh_ids_conf025_iou045": {
                "coarse_4_group": evaluate_op_across_10_ious(gt_data, y26_prod, y26_rk_045_veh, "coarse_group", coarse_4, coarse_mapping),
                "coarse_3_coco_subset": evaluate_op_across_10_ious(gt_data, y26_prod, y26_rk_045_veh, "coarse_group", coarse_3_coco, coarse_mapping),
                "class_agnostic": evaluate_op_across_10_ious(gt_data, y26_prod, y26_rk_045_veh, None, ["all_vehicles"], coarse_mapping),
            },
            "with_bicycle_conf025_iou045": {
                "coarse_4_group": evaluate_op_across_10_ious(gt_data, y26_bike, y26_rk_045_bike, "coarse_group", coarse_4, coarse_mapping),
                "coarse_3_coco_subset": evaluate_op_across_10_ious(gt_data, y26_bike, y26_rk_045_bike, "coarse_group", coarse_3_coco, coarse_mapping),
                "class_agnostic": evaluate_op_across_10_ious(gt_data, y26_bike, y26_rk_045_bike, None, ["all_vehicles"], coarse_mapping),
            },
            "matched_conf010_iou060_with_bike": {
                "coarse_4_group": evaluate_op_across_10_ious(gt_data, y26_010, y26_rk_060_bike, "coarse_group", coarse_4, coarse_mapping),
                "coarse_3_coco_subset": evaluate_op_across_10_ious(gt_data, y26_010, y26_rk_060_bike, "coarse_group", coarse_3_coco, coarse_mapping),
                "class_agnostic": evaluate_op_across_10_ious(gt_data, y26_010, y26_rk_060_bike, None, ["all_vehicles"], coarse_mapping),
            },
            "pytorch_rect_true_conf025_iou045_veh": {
                "coarse_4_group": evaluate_op_across_10_ious(gt_data, y26_rect, None, "coarse_group", coarse_4, coarse_mapping),
                "class_agnostic": evaluate_op_across_10_ious(gt_data, y26_rect, None, None, ["all_vehicles"], coarse_mapping),
            },
        },
    }

    # Per-frame comparative summary inside detection_metrics.json
    uvh_ex_res = evaluate_dataset(gt_data, uvh_base, uvh_classes, coarse_mapping, label_key="class_name")["per_frame"]
    uvh_co_res = evaluate_dataset(gt_data, uvh_base, uvh_classes, coarse_mapping, label_key="coarse_group")["per_frame"]
    y26_co_res = evaluate_dataset(gt_data, y26_prod, uvh_classes, coarse_mapping, label_key="coarse_group")["per_frame"]
    y26_gm_res = evaluate_dataset(gt_data, y26_prod, uvh_classes, coarse_mapping, label_key=None)["per_frame"]
    per_frame_comp = {}
    for fk in frames_meta.keys():
        per_frame_comp[fk] = {
            "gt_count": uvh_ex_res[fk]["gt_count"],
            "uvh26_exact": uvh_ex_res[fk],
            "uvh26_coarse": {k: uvh_co_res[fk][k] for k in ["tp", "fp", "fn", "precision", "recall", "f1"]},
            "yolo26n_prod_coarse": {k: y26_co_res[fk][k] for k in ["pred_count", "tp", "fp", "fn", "precision", "recall", "f1"]},
            "yolo26n_prod_class_agnostic": {k: y26_gm_res[fk][k] for k in ["tp", "fp", "fn", "precision", "recall", "f1"]},
        }
    det_metrics["per_frame_summary"] = per_frame_comp
    (STAGE2_DIR / "detection_metrics.json").write_text(json.dumps(det_metrics, indent=2), encoding="utf-8")

    # 2. per_class_metrics.json (UVH-26 PR curves + YOLO26n COCO class breakdown)
    existing_per_class = json.loads((STAGE2_DIR / "stage2_per_class_metrics.json").read_text(encoding="utf-8"))
    pr_uvh_exact = extract_101pt_pr_curve(gt_data, uvh_rk_060, "class_name", uvh_classes, coarse_mapping)
    existing_per_class["pr_curves_101pt_iou50"] = pr_uvh_exact
    # Compute YOLO26n per-COCO-class breakdown against Stage 1 GTs
    gts_by_f = defaultdict(list)
    igns_by_f = defaultdict(list)
    for a in gt_data["annotations"]:
        gts_by_f[frame_key_of(a["video_id"], a["frame_index"])].append(a)
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)

    y26_coco_stats: dict[str, Any] = {cname: {"pred_count": 0, "coarse_tp": 0, "geom_matched_gt_iou50": 0, "fp_ignored": 0, "unmatched_fp": 0, "matched_gt_classes": Counter()} for cname in ["car", "motorcycle", "bicycle", "bus", "truck"]}
    for fk in frames_meta.keys():
        preds_b = y26_bike[fk]
        gts = gts_by_f[fk]
        res_gm = match_predictions_for_frame(preds_b, gts, igns_by_f[fk], [0.50], label_key=None)
        m = res_gm["matches_by_thr"][0.50]
        for pi, p in enumerate(res_gm["preds_sorted"]):
            cn = p["class_name"]
            y26_coco_stats[cn]["pred_count"] += 1
            gi = m["pred_matched_gt"][pi]
            if gi != -1:
                y26_coco_stats[cn]["geom_matched_gt_iou50"] += 1
                gt_cls = gts[gi]["class_name"]
                y26_coco_stats[cn]["matched_gt_classes"][gt_cls] += 1
                if coarse_mapping[gt_cls] == p["coarse_group"]:
                    y26_coco_stats[cn]["coarse_tp"] += 1
            elif m["pred_ignored"][pi]:
                y26_coco_stats[cn]["fp_ignored"] += 1
            else:
                y26_coco_stats[cn]["unmatched_fp"] += 1
    for cn, st in y26_coco_stats.items():
        st["matched_gt_classes"] = dict(st["matched_gt_classes"].most_common())
        st["geom_precision"] = round(st["geom_matched_gt_iou50"] / max(1, st["pred_count"] - st["fp_ignored"]), 4)
        st["coarse_precision"] = round(st["coarse_tp"] / max(1, st["pred_count"] - st["fp_ignored"]), 4)

    existing_per_class["yolo26n_coco_class_breakdown_conf025_iou045_with_bike"] = y26_coco_stats
    (STAGE2_DIR / "per_class_metrics.json").write_text(json.dumps(existing_per_class, indent=2), encoding="utf-8")

    # 3. coarse_group_metrics.json
    uvh_coarse_base = evaluate_dataset(gt_data, uvh_base, uvh_classes, coarse_mapping, ranked_preds_by_frame=uvh_rk_060, label_key="coarse_group")
    uvh_coarse_025 = evaluate_dataset(gt_data, uvh_025, uvh_classes, coarse_mapping, ranked_preds_by_frame=uvh_rk_045, label_key="coarse_group")
    y26_coarse_prod = evaluate_dataset(gt_data, y26_prod, uvh_classes, coarse_mapping, ranked_preds_by_frame=y26_rk_045_veh, label_key="coarse_group")
    y26_coarse_bike = evaluate_dataset(gt_data, y26_bike, uvh_classes, coarse_mapping, ranked_preds_by_frame=y26_rk_045_bike, label_key="coarse_group")
    y26_coarse_010 = evaluate_dataset(gt_data, y26_010, uvh_classes, coarse_mapping, ranked_preds_by_frame=y26_rk_060_bike, label_key="coarse_group")

    pr_uvh_coarse = extract_101pt_pr_curve(gt_data, uvh_rk_060, "coarse_group", coarse_4, coarse_mapping)
    pr_y26_coarse = extract_101pt_pr_curve(gt_data, y26_rk_045_veh, "coarse_group", coarse_4, coarse_mapping)
    pr_uvh_agn = extract_101pt_pr_curve(gt_data, uvh_rk_060, None, ["all_vehicles"], coarse_mapping)
    pr_y26_agn = extract_101pt_pr_curve(gt_data, y26_rk_045_veh, None, ["all_vehicles"], coarse_mapping)

    coarse_out = {
        "coarse_mapping": coarse_mapping,
        "uvh26_conf010_iou060_baseline": {
            "per_group": uvh_coarse_base["per_label"],
            "macro_4_groups": uvh_coarse_base["macro_supported_classes"],
            "micro_4_groups": uvh_coarse_base["micro"],
            "coco_3_group_subset_metrics": det_metrics["uvh26"]["coarse_3_coco_subset_baseline_conf010_iou060"]["by_iou_threshold"]["0.50"] | {"map50": det_metrics["uvh26"]["coarse_3_coco_subset_baseline_conf010_iou060"]["ap50"], "map50_95": det_metrics["uvh26"]["coarse_3_coco_subset_baseline_conf010_iou060"]["map50_95"]},
        },
        "uvh26_conf025_iou045": {
            "per_group": uvh_coarse_025["per_label"],
            "micro_4_groups": uvh_coarse_025["micro"],
        },
        "yolo26n_prod_conf025_iou045_veh_ids": {
            "per_group": y26_coarse_prod["per_label"],
            "macro_4_groups": y26_coarse_prod["macro_supported_classes"],
            "micro_4_groups": y26_coarse_prod["micro"],
            "coco_3_group_subset_metrics": det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["coarse_3_coco_subset"]["by_iou_threshold"]["0.50"] | {"map50": det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["coarse_3_coco_subset"]["ap50"], "map50_95": det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["coarse_3_coco_subset"]["map50_95"]},
            "class_agnostic_localization_iou50": det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["class_agnostic"]["by_iou_threshold"]["0.50"] | {"ap50": det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["class_agnostic"]["ap50"], "ap50_95": det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["class_agnostic"]["map50_95"]},
        },
        "yolo26n_conf025_iou045_with_bicycle": {
            "per_group": y26_coarse_bike["per_label"],
            "micro_4_groups": y26_coarse_bike["micro"],
            "coco_3_group_subset_metrics": det_metrics["yolo26n"]["with_bicycle_conf025_iou045"]["coarse_3_coco_subset"]["by_iou_threshold"]["0.50"],
        },
        "yolo26n_conf010_iou060_with_bicycle": {
            "per_group": y26_coarse_010["per_label"],
            "micro_4_groups": y26_coarse_010["micro"],
            "coco_3_group_subset_metrics": det_metrics["yolo26n"]["matched_conf010_iou060_with_bike"]["coarse_3_coco_subset"]["by_iou_threshold"]["0.50"],
        },
        "pr_curves_101pt_iou50": {
            "uvh26_coarse": pr_uvh_coarse,
            "yolo26n_prod_coarse": pr_y26_coarse,
            "uvh26_class_agnostic": pr_uvh_agn,
            "yolo26n_prod_class_agnostic": pr_y26_agn,
        },
    }
    (STAGE2_DIR / "coarse_group_metrics.json").write_text(json.dumps(coarse_out, indent=2), encoding="utf-8")

    # 4. difficulty_analysis.json (UVH-26 & YOLO26n across distance/occlusion/truncation/ambiguity/confounders/negative frame)
    diff_uvh = evaluate_difficulty_for_detector(gt_data, uvh_base, coarse_mapping, "UVH-26 (conf=0.10, iou=0.60)", True)
    diff_uvh_25 = evaluate_difficulty_for_detector(gt_data, uvh_025, coarse_mapping, "UVH-26 (conf=0.25, iou=0.45)", True)
    diff_y26 = evaluate_difficulty_for_detector(gt_data, y26_prod, coarse_mapping, "YOLO26n Prod (conf=0.25, iou=0.45, {2,3,5,7})", False, all_road_preds_with_person=y26_person)
    diff_y26_10 = evaluate_difficulty_for_detector(gt_data, y26_010, coarse_mapping, "YOLO26n (conf=0.10, iou=0.60, {1,2,3,5,7})", False, all_road_preds_with_person=y26_person)

    # Include negative frame across all confs for YOLO26n too
    neg_fk = "V7_overhead_sparse_road__F0140"
    neg_y26 = {}
    for c_test in [0.05, 0.10, 0.15, 0.25]:
        p_n, _ = decode_coco_from_npz(y26_npz, {neg_fk: frames_meta[neg_fk]}, coco_names, set(VEHICLE_CLASS_IDS.keys()), c_test, 0.45, False, 300)
        neg_y26[f"conf_{c_test:.2f}"] = {"fp_count": len(p_n[neg_fk]), "detections": p_n[neg_fk]}

    diff_out = {
        "note_on_gt_subsets": (
            "Distance bins, occlusion, truncation, and ambiguity are ground-truth instance attributes. Exact/Coarse/Geom Recall and Mean Matched IoU "
            "are computed directly over those GT populations. Unmatched background FPs have no ambiguity/occlusion GT label; unmatched FPs are binned "
            "by predicted box area under by_distance_bin only."
        ),
        "uvh26_baseline_conf010_iou060": diff_uvh,
        "uvh26_conf025_iou045": diff_uvh_25,
        "yolo26n_prod_conf025_iou045": diff_y26,
        "yolo26n_conf010_iou060": diff_y26_10,
        "negative_frame_V7_F0140_yolo26n_sweep": neg_y26,
        "uvh26_deep_diagnostics": json.loads((STAGE2_DIR / "stage2_error_analysis.json").read_text(encoding="utf-8")),
    }
    (STAGE2_DIR / "difficulty_analysis.json").write_text(json.dumps(diff_out, indent=2), encoding="utf-8")

    # 5. confidence_threshold_analysis.json ([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50])
    conf_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    iou_grid = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    uvh_sweep = []
    for agn in [True, False]:
        for c_th in conf_grid:
            for i_th in iou_grid:
                pr_c, nms_ms = decode_from_npz(uvh_npz, frames_meta, uvh_classes, c_th, i_th, agn, 1000)
                ev_ex = evaluate_dataset(gt_data, pr_c, uvh_classes, coarse_mapping, iou_thrs=[0.50], label_key="class_name")
                ev_co = evaluate_dataset(gt_data, pr_c, uvh_classes, coarse_mapping, iou_thrs=[0.50], label_key="coarse_group")
                m = ev_ex["micro"]
                cm = ev_co["micro"]
                uvh_sweep.append({
                    "conf_threshold": c_th,
                    "iou_threshold": i_th,
                    "agnostic_nms": agn,
                    "is_predefined_baseline": (c_th == 0.10 and i_th == 0.60 and agn),
                    "pred_count": m["pred_count_total"],
                    "exact_tp": m["tp"],
                    "exact_fp": m["fp"],
                    "exact_fp_ignored": m["fp_ignored"],
                    "exact_fn": m["fn"],
                    "exact_precision": m["precision"],
                    "exact_recall": m["recall"],
                    "exact_f1": m["f1"],
                    "coarse_precision": cm["precision"],
                    "coarse_recall": cm["recall"],
                    "coarse_f1": cm["f1"],
                    "nms_44frames_ms": round(nms_ms, 2),
                })

    y26_sweep = []
    for c_th in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        for i_th in [0.45, 0.60]:
            for mode_lbl, cset in [("veh_ids_2357", set(VEHICLE_CLASS_IDS.keys())), ("with_bike_12357", set(ROAD_VEHICLE_WITH_BIKE.keys()))]:
                pr_y, _ = decode_coco_from_npz(y26_npz, frames_meta, coco_names, cset, c_th, i_th, False, 300)
                ev_yc = evaluate_dataset(gt_data, pr_y, uvh_classes, coarse_mapping, iou_thrs=[0.50], label_key="coarse_group")
                ev_yg = evaluate_dataset(gt_data, pr_y, uvh_classes, coarse_mapping, iou_thrs=[0.50], label_key=None)
                mc = ev_yc["micro"]
                mg = ev_yg["micro"]
                y26_sweep.append({
                    "class_subset": mode_lbl,
                    "conf_threshold": c_th,
                    "iou_threshold": i_th,
                    "is_predefined_baseline": (mode_lbl == "veh_ids_2357" and c_th == 0.25 and i_th == 0.45),
                    "pred_count": mc["pred_count_total"],
                    "coarse_tp": mc["tp"],
                    "coarse_fp": mc["fp"],
                    "coarse_fn": mc["fn"],
                    "coarse_precision": mc["precision"],
                    "coarse_recall": mc["recall"],
                    "coarse_f1": mc["f1"],
                    "geom_tp": mg["tp"],
                    "geom_precision": mg["precision"],
                    "geom_recall": mg["recall"],
                    "geom_f1": mg["f1"],
                })

    thresh_out = {
        "selection_disclosure": (
            "UVH-26 predefined baseline is (conf=0.10, iou=0.60, agnostic_nms=True). YOLO26n predefined production baseline is "
            "(conf=0.25, iou=0.45, classes={2,3,5,7}). All remaining grid rows are diagnostic threshold experiments; best post-hoc F1 is disclosed "
            "separately and never replaces the predefined primary baseline."
        ),
        "uvh26_predefined_baseline": next(x for x in uvh_sweep if x["is_predefined_baseline"]),
        "uvh26_best_posthoc_exact_f1_agnostic": max([x for x in uvh_sweep if x["agnostic_nms"]], key=lambda x: x["exact_f1"]),
        "yolo26n_predefined_baseline": next(x for x in y26_sweep if x["is_predefined_baseline"]),
        "yolo26n_best_posthoc_coarse_f1": max(y26_sweep, key=lambda x: x["coarse_f1"]),
        "uvh26_grid": uvh_sweep,
        "yolo26n_grid": y26_sweep,
    }
    (STAGE2_DIR / "confidence_threshold_analysis.json").write_text(json.dumps(thresh_out, indent=2), encoding="utf-8")

    # 6. confusion_matrix.json (UVH-26 14x14 + YOLO26n COCO-to-14-Class cross matrix)
    existing_cm = json.loads((STAGE2_DIR / "stage2_confusion_matrix.json").read_text(encoding="utf-8"))
    coco_labels = ["car", "motorcycle", "bicycle", "bus", "truck"]
    y26_mat = {gt_c: {c_c: 0 for c_c in coco_labels} for gt_c in uvh_classes}
    y26_missed_gt = Counter()
    y26_unmatched_fp = Counter()
    for fk in frames_meta.keys():
        gts = gts_by_f[fk]
        preds_b = y26_bike[fk]
        res_gm = match_predictions_for_frame(preds_b, gts, igns_by_f[fk], [0.50], label_key=None)
        m = res_gm["matches_by_thr"][0.50]
        for pi, p in enumerate(res_gm["preds_sorted"]):
            gi = m["pred_matched_gt"][pi]
            if gi != -1:
                y26_mat[gts[gi]["class_name"]][p["class_name"]] += 1
            elif not m["pred_ignored"][pi]:
                y26_unmatched_fp[p["class_name"]] += 1
        for gi, g in enumerate(gts):
            if m["gt_matched_by"][gi] == -1:
                y26_missed_gt[g["class_name"]] += 1

    existing_cm["yolo26n_with_bike_conf025_iou045_vs_14_gt_classes"] = {
        "row_labels_true_uvh26": uvh_classes,
        "col_labels_pred_coco": coco_labels,
        "counts_by_true_class_to_coco_pred": y26_mat,
        "missed_fn_per_true_class": {c: int(y26_missed_gt[c]) for c in uvh_classes},
        "unmatched_fp_per_coco_class": {c: int(y26_unmatched_fp[c]) for c in coco_labels},
    }
    (STAGE2_DIR / "confusion_matrix.json").write_text(json.dumps(existing_cm, indent=2), encoding="utf-8")

    log_event(LOG_FILE, "Saved detection_metrics.json, per_class_metrics.json, coarse_group_metrics.json, difficulty_analysis.json, confidence_threshold_analysis.json, confusion_matrix.json")
    print("STEP 3B COMPLETE!", flush=True)
    print("YOLO26n Prod (0.25/0.45 {2,3,5,7}) 4-Group Micro P/R/F1:", det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["coarse_4_group"]["by_iou_threshold"]["0.50"], flush=True)
    print("YOLO26n Prod 3-COCO-Group Micro P/R/F1:", det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["coarse_3_coco_subset"]["by_iou_threshold"]["0.50"], flush=True)
    print("YOLO26n Prod Class-Agnostic Micro P/R/F1:", det_metrics["yolo26n"]["prod_veh_ids_conf025_iou045"]["class_agnostic"]["by_iou_threshold"]["0.50"], flush=True)
    print("YOLO26n Three-wheeler GT -> COCO mapping:", y26_mat["Three-wheeler"], "Missed:", y26_missed_gt["Three-wheeler"], flush=True)


if __name__ == "__main__":
    main()
