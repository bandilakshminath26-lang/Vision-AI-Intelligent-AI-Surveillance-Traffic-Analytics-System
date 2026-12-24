"""Phase 6 Stage 3 Step 2: Deep False Negative, False Positive, Class Confusion & Difficulty Analysis.

Produces:
- evaluation/uvh26/phase6/stage3/stage3_false_negative_analysis.json
- evaluation/uvh26/phase6/stage3/stage3_false_positive_analysis.json
- evaluation/uvh26/phase6/stage3/stage3_class_confusion_analysis.json
- evaluation/uvh26/phase6/stage3/stage3_difficulty_analysis.json

Strictly read-only over frozen Stage 1 GT, frozen Stage 2 predictions/NPZ, models, and src/.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

STAGE2_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage2"
sys.path.insert(0, str(STAGE2_WORK))
from step3_evaluate_metrics_and_errors import (  # noqa: E402
    IOU_THRS_COCO,
    compute_ap_from_pr,
    compute_ioa_first,
    compute_iou_matrix,
    decode_from_npz,
    frame_key_of,
    match_predictions_for_frame,
)

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
PRED_DIR = STAGE2_DIR / "predictions"
STAGE3_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage3"


def box_wh(bbox: list[float]) -> tuple[float, float, float]:
    w = max(0.0, bbox[2] - bbox[0])
    h = max(0.0, bbox[3] - bbox[1])
    return w, h, w * h


def letterbox_scale_dims(bbox: list[float], img_w: int, img_h: int, target: int = 640) -> dict[str, float]:
    scale = min(target / float(img_w), target / float(img_h))
    w, h, area = box_wh(bbox)
    lb_w = w * scale
    lb_h = h * scale
    return {
        "scale_factor": round(scale, 6),
        "lb_w": round(lb_w, 2),
        "lb_h": round(lb_h, 2),
        "lb_area": round(lb_w * lb_h, 2),
        "min_lb_dim_px": round(min(lb_w, lb_h), 2),
        "stride8_cells_min_dim": round(min(lb_w, lb_h) / 8.0, 2),
    }


def spearman_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    xr = np.argsort(np.argsort(x)).astype(np.float64)
    yr = np.argsort(np.argsort(y)).astype(np.float64)
    # Handle ties via scipy-free average rank approximation cleanly using numpy unique/searchsorted
    def avg_rank(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(len(arr), dtype=np.float64)
        i = 0
        while i < len(arr):
            j = i + 1
            while j < len(arr) and arr[order[j]] == arr[order[i]]:
                j += 1
            r = 0.5 * (i + j - 1) + 1.0
            for k in range(i, j):
                ranks[order[k]] = r
            i = j
        return ranks

    rx = avg_rank(x)
    ry = avg_rank(y)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = math.sqrt(float((dx * dx).sum() * (dy * dy).sum()))
    return round(float((dx * dy).sum() / denom), 4) if denom > 0 else 0.0


def pearson_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    dx = ax - ax.mean()
    dy = ay - ay.mean()
    denom = math.sqrt(float((dx * dx).sum() * (dy * dy).sum()))
    return round(float((dx * dy).sum() / denom), 4) if denom > 0 else 0.0


def summarize_subset_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"gt_count": 0}
    ex_tp = sum(r["exact_tp"] for r in rows)
    co_tp = sum(r["coarse_tp"] for r in rows)
    gm_tp = sum(r["geom_tp"] for r in rows)
    cand_tp = sum(r["cand_tp"] for r in rows)
    ious = [r["geom_iou"] for r in rows if r["geom_tp"]]
    confs = [r["geom_conf"] for r in rows if r["geom_tp"]]
    return {
        "gt_count": n,
        "exact_tp": ex_tp,
        "exact_fn": n - ex_tp,
        "exact_recall": round(ex_tp / n, 4),
        "coarse_tp": co_tp,
        "coarse_recall": round(co_tp / n, 4),
        "geom_tp": gm_tp,
        "geom_recall": round(gm_tp / n, 4),
        "candidate_or_exact_tp": cand_tp,
        "candidate_or_exact_recall": round(cand_tp / n, 4),
        "mean_geom_matched_iou": round(float(np.mean(ious)), 4) if ious else None,
        "mean_geom_matched_conf": round(float(np.mean(confs)), 4) if confs else None,
    }


def main() -> None:
    t_start = time.perf_counter()
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]

    base_preds_raw = json.loads((PRED_DIR / "baseline_uvh26_ov_fp16_gpu_conf010_iou060.json").read_text(encoding="utf-8"))
    ca_preds_raw = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf010_iou060_class_aware.json").read_text(encoding="utf-8"))
    pt_preds_raw = json.loads((PRED_DIR / "uvh26_pytorch_fp32_cpu_conf010_iou060.json").read_text(encoding="utf-8"))

    npz = np.load(PRED_DIR / "raw_ov_fp16_gpu_candidates_gt001.npz")
    raw_005_preds, _ = decode_from_npz(
        npz, gt_data["frames"], class_names, conf_th=0.005, iou_th=0.60, agnostic_nms=True, max_det=3000
    )

    gts_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    confs_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in gt_data["annotations"]:
        gts_by_f[frame_key_of(a["video_id"], a["frame_index"])].append(a)
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)
    for cf in gt_data["non_vehicle_confounders"]:
        confs_by_f[frame_key_of(cf["video_id"], cf["frame_index"])].append(cf)

    fn_records: list[dict[str, Any]] = []
    prelim_fp_records: list[dict[str, Any]] = []
    ignored_fp_records: list[dict[str, Any]] = []
    gt_eval_rows: list[dict[str, Any]] = []

    # Confusion structures (657 class-agnostic localized pairs at IoU >= 0.50)
    n_cls = len(class_names)
    cls_to_i = {c: i for i, c in enumerate(class_names)}
    conf_mat = [[0] * n_cls for _ in range(n_cls)]
    pair_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "confs": [], "ious": [], "samples": []}
    )
    localized_counts_by_gt_cls = Counter()
    missed_loc_counts_by_gt_cls = Counter()
    ca_suppressed_exact_pairs = []

    per_frame_summary: dict[str, Any] = {}
    per_video_agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"frames": 0, "gt": 0, "preds": 0, "tp": 0, "fp": 0, "fp_ignored": 0, "fn": 0, "geom_tp": 0, "coarse_tp": 0}
    )

    for fk, meta in gt_data["frames"].items():
        vid = meta["video_id"]
        fidx = int(meta["frame_index"])
        img_w, img_h = int(meta["image_width"]), int(meta["image_height"])
        diag_path = f"evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/all_frames/{fk}_diag.png"

        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        cfs = confs_by_f[fk]
        preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in base_preds_raw["frames"][fk]["detections"]]
        ca_preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in ca_preds_raw["frames"][fk]["detections"]]
        pt_preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in pt_preds_raw["frames"][fk]["detections"]]
        raw_preds = raw_005_preds.get(fk, [])

        res_ex = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="class_name")
        res_co = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="coarse_group")
        res_gm = match_predictions_for_frame(preds, gts, igns, [0.50], label_key=None)
        res_ca = match_predictions_for_frame(ca_preds, gts, igns, [0.50], label_key="class_name")
        res_pt_ex = match_predictions_for_frame(pt_preds, gts, igns, [0.50], label_key="class_name")

        m_ex = res_ex["matches_by_thr"][0.50]
        m_co = res_co["matches_by_thr"][0.50]
        m_gm = res_gm["matches_by_thr"][0.50]
        m_ca = res_ca["matches_by_thr"][0.50]
        m_pt_ex = res_pt_ex["matches_by_thr"][0.50]

        ps = res_ex["preds_sorted"]
        p_boxes = np.array([p["bbox_xyxy"] for p in ps], dtype=np.float64) if ps else np.zeros((0, 4))
        g_boxes = np.array([g["bbox_xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        c_boxes = np.array([c["bbox_xyxy"] for c in cfs], dtype=np.float64) if cfs else np.zeros((0, 4))
        i_boxes = np.array([ig["bbox_xyxy"] for ig in igns], dtype=np.float64) if igns else np.zeros((0, 4))
        r_boxes = np.array([r["bbox_xyxy"] for r in raw_preds], dtype=np.float64) if raw_preds else np.zeros((0, 4))

        iou_pg = compute_iou_matrix(p_boxes, g_boxes)
        iou_gg = compute_iou_matrix(g_boxes, g_boxes)
        iou_pp = compute_iou_matrix(p_boxes, p_boxes)
        iou_rg = compute_iou_matrix(r_boxes, g_boxes)
        iou_pc = compute_iou_matrix(p_boxes, c_boxes)
        ioa_pc = compute_ioa_first(p_boxes, c_boxes)
        ioa_pi = compute_ioa_first(p_boxes, i_boxes)
        ioa_pg = compute_ioa_first(p_boxes, g_boxes)

        # Record per-frame summary & confusion pairs
        f_tp = sum(1 for gi in range(len(gts)) if m_ex["gt_matched_by"][gi] != -1)
        f_co = sum(1 for gi in range(len(gts)) if m_co["gt_matched_by"][gi] != -1)
        f_gm = sum(1 for gi in range(len(gts)) if m_gm["gt_matched_by"][gi] != -1)
        f_fp = sum(1 for pi in range(len(ps)) if m_ex["pred_matched_gt"][pi] == -1 and not m_ex["pred_ignored"][pi])
        f_ign = sum(1 for pi in range(len(ps)) if m_ex["pred_matched_gt"][pi] == -1 and m_ex["pred_ignored"][pi])
        f_fn = len(gts) - f_tp

        per_frame_summary[fk] = {
            "video_id": vid,
            "frame_index": fidx,
            "resolution": f"{img_w}x{img_h}",
            "orientation": "portrait" if img_h > img_w else "landscape",
            "gt_count": len(gts),
            "pred_count": len(ps),
            "tp": f_tp,
            "fp": f_fp,
            "fp_ignored": f_ign,
            "fn": f_fn,
            "exact_recall": round(f_tp / len(gts), 4) if gts else None,
            "coarse_recall": round(f_co / len(gts), 4) if gts else None,
            "geom_recall": round(f_gm / len(gts), 4) if gts else None,
            "precision": round(f_tp / (f_tp + f_fp), 4) if (f_tp + f_fp) > 0 else (1.0 if not gts else 0.0),
            "evidence_image_path": diag_path,
        }
        v_agg = per_video_agg[vid]
        v_agg["frames"] += 1
        v_agg["gt"] += len(gts)
        v_agg["preds"] += len(ps)
        v_agg["tp"] += f_tp
        v_agg["fp"] += f_fp
        v_agg["fp_ignored"] += f_ign
        v_agg["fn"] += f_fn
        v_agg["geom_tp"] += f_gm
        v_agg["coarse_tp"] += f_co

        for gi, g in enumerate(gts):
            ex_pi = m_ex["gt_matched_by"][gi]
            co_pi = m_co["gt_matched_by"][gi]
            gm_pi = m_gm["gt_matched_by"][gi]
            cand_ok = (ex_pi != -1) or (
                gm_pi != -1 and g["ambiguous"] and ps[gm_pi]["class_name"] in g.get("candidate_classes", [])
            )
            lb_info = letterbox_scale_dims(g["bbox_xyxy"], img_w, img_h)
            gt_eval_rows.append({
                "annotation_id": g["annotation_id"],
                "frame_key": fk,
                "video_id": vid,
                "frame_index": fidx,
                "orientation": "portrait" if img_h > img_w else "landscape",
                "resolution": f"{img_w}x{img_h}",
                "class_name": g["class_name"],
                "coarse_group": g["coarse_group"],
                "bbox_xyxy": g["bbox_xyxy"],
                "bbox_area": float(g["bbox_area"]),
                "lb_area": lb_info["lb_area"],
                "min_lb_dim_px": lb_info["min_lb_dim_px"],
                "distance_bin": g["distance_bin"],
                "occlusion": g["occlusion"],
                "truncated": bool(g["truncated"]),
                "ambiguous": bool(g["ambiguous"]),
                "exact_tp": 1 if ex_pi != -1 else 0,
                "coarse_tp": 1 if co_pi != -1 else 0,
                "geom_tp": 1 if gm_pi != -1 else 0,
                "cand_tp": 1 if cand_ok else 0,
                "geom_iou": float(m_gm["pred_matched_iou"][gm_pi]) if gm_pi != -1 else 0.0,
                "geom_conf": float(ps[gm_pi]["confidence"]) if gm_pi != -1 else 0.0,
            })

            if gm_pi != -1:
                localized_counts_by_gt_cls[g["class_name"]] += 1
                pred_cls = ps[gm_pi]["class_name"]
                conf_mat[cls_to_i[g["class_name"]]][cls_to_i[pred_cls]] += 1
                ps_rec = pair_stats[(g["class_name"], pred_cls)]
                ps_rec["count"] += 1
                ps_rec["confs"].append(float(ps[gm_pi]["confidence"]))
                ps_rec["ious"].append(float(m_gm["pred_matched_iou"][gm_pi]))
                if len(ps_rec["samples"]) < 15:
                    ps_rec["samples"].append({
                        "frame_key": fk,
                        "annotation_id": g["annotation_id"],
                        "confidence": round(float(ps[gm_pi]["confidence"]), 4),
                        "iou": round(float(m_gm["pred_matched_iou"][gm_pi]), 4),
                        "gt_bbox": g["bbox_xyxy"],
                        "pred_bbox": ps[gm_pi]["bbox_xyxy"],
                    })
            else:
                missed_loc_counts_by_gt_cls[g["class_name"]] += 1

            if ex_pi != -1:
                continue

            # --- Deep False Negative Record ---
            ca_exact = m_ca["gt_matched_by"][gi] != -1
            pt_exact = m_pt_ex["gt_matched_by"][gi] != -1
            best_b_iou = float(iou_pg[:, gi].max()) if len(ps) else 0.0
            best_b_pi = int(iou_pg[:, gi].argmax()) if len(ps) and best_b_iou > 0 else -1
            best_b_pred = ps[best_b_pi] if best_b_pi != -1 else None
            best_b_matched_other_gm = best_b_pi != -1 and m_gm["pred_matched_gt"][best_b_pi] not in (-1, gi)
            best_b_matched_other_ex = best_b_pi != -1 and m_ex["pred_matched_gt"][best_b_pi] not in (-1, gi)

            best_r_iou = float(iou_rg[:, gi].max()) if len(raw_preds) else 0.0
            best_r_pi = int(iou_rg[:, gi].argmax()) if len(raw_preds) and best_r_iou > 0 else -1
            best_r_pred = raw_preds[best_r_pi] if best_r_pi != -1 else None

            raw_ge050_hits = np.where(iou_rg[:, gi] >= 0.50)[0] if len(raw_preds) else np.array([], dtype=int)
            best_r50_pred = None
            if len(raw_ge050_hits) > 0:
                hi = int(raw_ge050_hits[np.argmax([raw_preds[h]["confidence"] for h in raw_ge050_hits])])
                best_r50_pred = (raw_preds[hi], float(iou_rg[hi, gi]))

            # Neighbor GT overlaps
            if len(gts) > 1:
                row_gg = iou_gg[gi].copy()
                row_gg[gi] = -1.0
                max_nb_iou = float(row_gg.max())
                nb_gi = int(row_gg.argmax()) if max_nb_iou > 0 else -1
            else:
                max_nb_iou, nb_gi = 0.0, -1

            # Deterministic evidence-backed failure categorization
            factors: list[str] = []
            if gm_pi != -1:
                factors.append("wrong_predicted_class_on_localized_box")
            if ca_exact:
                factors.append("exact_label_suppressed_by_agnostic_nms")
                ca_suppressed_exact_pairs.append({
                    "frame_key": fk,
                    "annotation_id": g["annotation_id"],
                    "true_class": g["class_name"],
                    "agnostic_pred_class": ps[gm_pi]["class_name"] if gm_pi != -1 else None,
                    "agnostic_conf": round(float(ps[gm_pi]["confidence"]), 4) if gm_pi != -1 else None,
                })
            if pt_exact:
                factors.append("pytorch_fp32_exact_tp_dropped_in_openvino_fp16")
            if 0.30 <= best_b_iou < 0.50:
                factors.append("weak_localization_0.30_to_0.50")
            if best_r50_pred is not None and best_r50_pred[0]["confidence"] < 0.10:
                factors.append("subthreshold_raw_candidate_ge050")
            if g["occlusion"] == "heavy":
                factors.append("heavy_occlusion")
            elif g["occlusion"] == "partial":
                factors.append("partial_occlusion")
            if g["truncated"]:
                factors.append("truncated_border")
            if g["distance_bin"] == "distant":
                factors.append("distant_sub1024_px2")
            elif g["bbox_area"] < 2500:
                factors.append("small_mid_sub2500_px2")
            if max_nb_iou >= 0.15 or best_b_matched_other_gm or best_b_matched_other_ex:
                factors.append("dense_traffic_overlap")
            if lb_info["min_lb_dim_px"] < 12.0:
                factors.append("letterbox_min_dim_lt12px")

            # Mutually exclusive primary failure category
            if gm_pi != -1:
                cat = "Incorrect vehicle classification"
                ev = f"Localized class-agnostically (IoU={m_gm['pred_matched_iou'][gm_pi]:.3f}) as {ps[gm_pi]['class_name']} (conf={ps[gm_pi]['confidence']:.3f}) instead of {g['class_name']}."
            elif pt_exact:
                cat = "Preprocessing or coordinate transformation issue"
                ev = f"Matched exactly under PyTorch FP32 but shifted just below IoU 0.50 under OpenVINO FP16 (IoU={best_b_iou:.3f}, conf={best_b_pred['confidence'] if best_b_pred else 0:.3f})."
            elif 0.30 <= best_b_iou < 0.50 and not best_b_matched_other_gm:
                cat = "Localization failure"
                ev = f"Unmatched baseline detection overlaps GT weakly at IoU={best_b_iou:.3f} (<0.50; {best_b_pred['class_name']} conf={best_b_pred['confidence']:.3f})."
            elif (best_b_iou >= 0.30 and best_b_matched_other_gm):
                cat = "Dense traffic overlap"
                ev = f"Closest baseline pred ({best_b_pred['class_name']} conf={best_b_pred['confidence']:.3f}, IoU={best_b_iou:.3f}) already matched neighboring GT in 1-to-1 greedy pass."
            elif best_r50_pred is not None:
                cat = "Low-confidence detection"
                rp, ri = best_r50_pred
                ev = f"Raw OpenVINO candidate achieves IoU={ri:.3f} (>=0.50) as {rp['class_name']} at sub-threshold conf={rp['confidence']:.4f} (<0.10)."
            elif max_nb_iou >= 0.15 and g["occlusion"] != "heavy":
                cat = "Dense traffic overlap"
                ev = f"Crowded neighbor GT ({gts[nb_gi]['annotation_id']} {gts[nb_gi]['class_name']}) overlaps at IoU={max_nb_iou:.3f} with no recovered baseline >=0.30 IoU."
            elif g["occlusion"] == "heavy":
                cat = "Heavy occlusion"
                ev = f"Heavily occluded vehicle with best baseline IoU={best_b_iou:.3f} and no raw >=0.50 candidate."
            elif g["truncated"]:
                cat = "Truncated vehicle"
                ev = f"Frame-border truncated vehicle missed below conf=0.10 (best baseline IoU={best_b_iou:.3f})."
            elif g["distance_bin"] == "distant":
                cat = "Distant vehicle missed"
                ev = f"Distant GT (area={g['bbox_area']:.0f} px2, 640-letterbox min_dim={lb_info['min_lb_dim_px']} px) missed cleanly."
            elif g["bbox_area"] < 2500:
                cat = "Small bounding box"
                ev = f"Small mid-range GT (area={g['bbox_area']:.0f} px2, lb min_dim={lb_info['min_lb_dim_px']} px) missed below conf=0.10."
            elif g["occlusion"] == "partial":
                cat = "Partial occlusion"
                ev = f"Partially occluded GT (area={g['bbox_area']:.0f} px2, best baseline IoU={best_b_iou:.3f}) with no >=0.50 detection."
            else:
                cat = "Unknown failure"
                ev = f"Unexplained miss on isolated non-occluded non-truncated GT (area={g['bbox_area']:.0f} px2, best_base_iou={best_b_iou:.3f}, best_raw_iou={best_r_iou:.3f})."

            closest_pred_rec = None
            if best_b_pred is not None:
                closest_pred_rec = {
                    "pred_index": int(best_b_pred["index"]),
                    "class_name": best_b_pred["class_name"],
                    "confidence": float(best_b_pred["confidence"]),
                    "bbox_xyxy": best_b_pred["bbox_xyxy"],
                    "iou": round(best_b_iou, 4),
                    "matched_this_gt_agnostically": gm_pi == best_b_pi,
                    "matched_other_gt_index": int(m_gm["pred_matched_gt"][best_b_pi]) if best_b_matched_other_gm else None,
                }
            raw_pred_rec = None
            if best_r_pred is not None:
                raw_pred_rec = {
                    "class_name": best_r_pred["class_name"],
                    "confidence": float(best_r_pred["confidence"]),
                    "bbox_xyxy": best_r_pred["bbox_xyxy"],
                    "iou": round(best_r_iou, 4),
                }

            fn_records.append({
                "video_id": vid,
                "frame_id": fk,
                "frame_index": fidx,
                "ground_truth_annotation_id": g["annotation_id"],
                "ground_truth_class": g["class_name"],
                "ground_truth_coarse_group": g["coarse_group"],
                "bbox_xyxy": g["bbox_xyxy"],
                "bbox_area": float(g["bbox_area"]),
                "letterbox_640_dims": lb_info,
                "ground_truth_distance": g["distance_bin"],
                "occlusion_level": g["occlusion"],
                "truncation_status": bool(g["truncated"]),
                "ambiguity_status": bool(g["ambiguous"]),
                "candidate_classes": g.get("candidate_classes", []),
                "closest_predicted_detection": closest_pred_rec,
                "closest_raw_subthreshold_candidate": raw_pred_rec,
                "confidence_score": closest_pred_rec["confidence"] if closest_pred_rec else (raw_pred_rec["confidence"] if raw_pred_rec else 0.0),
                "iou_with_ground_truth": closest_pred_rec["iou"] if closest_pred_rec else 0.0,
                "failure_category": cat,
                "contributing_factors": factors,
                "evidence_summary": ev,
                "evidence_image_path": diag_path,
            })

        # --- Preliminary False Positive collection (static cross-frame check happens next) ---
        for pi, p in enumerate(ps):
            if m_ex["pred_matched_gt"][pi] != -1:
                continue

            max_ig_ioa = float(ioa_pi[pi].max()) if len(igns) else 0.0
            best_igi = int(ioa_pi[pi].argmax()) if len(igns) and max_ig_ioa > 0 else -1
            if m_ex["pred_ignored"][pi]:
                ignored_fp_records.append({
                    "video_id": vid,
                    "frame_id": fk,
                    "frame_index": fidx,
                    "pred_index": int(p["index"]),
                    "predicted_class": p["class_name"],
                    "confidence": float(p["confidence"]),
                    "bbox_xyxy": p["bbox_xyxy"],
                    "ignore_id": igns[best_igi]["ignore_id"],
                    "ignore_type": igns[best_igi]["ignore_type"],
                    "ioa_ignore": round(max_ig_ioa, 4),
                    "evidence_image_path": diag_path,
                })
                continue

            max_cf_iou = float(iou_pc[pi].max()) if len(cfs) else 0.0
            max_cf_ioa = float(ioa_pc[pi].max()) if len(cfs) else 0.0
            best_cfi = int(ioa_pc[pi].argmax()) if len(cfs) and max_cf_ioa > 0 else -1
            # Fallback if IoU argmax differs
            if len(cfs) and max_cf_iou > max_cf_ioa:
                best_cfi = int(iou_pc[pi].argmax())

            max_gt_iou = float(iou_pg[pi].max()) if len(gts) else 0.0
            max_gt_ioa = float(ioa_pg[pi].max()) if len(gts) else 0.0
            best_gi = int(iou_pg[pi].argmax()) if len(gts) and max_gt_iou > 0 else -1
            if best_gi == -1 and len(gts) and max_gt_ioa > 0:
                best_gi = int(ioa_pg[pi].argmax())

            gm_gi = m_gm["pred_matched_gt"][pi]
            # Check overlap with any higher-confidence prediction on same frame (NMS residual duplicate)
            higher_pp_iou = float(iou_pp[pi, :pi].max()) if pi > 0 else 0.0

            prelim_fp_records.append({
                "video_id": vid,
                "frame_id": fk,
                "frame_index": fidx,
                "image_width": img_w,
                "image_height": img_h,
                "pred_sorted_rank": pi,
                "pred_index": int(p["index"]),
                "predicted_class": p["class_name"],
                "predicted_coarse_group": coarse_map[p["class_name"]],
                "confidence": float(p["confidence"]),
                "bbox_xyxy": p["bbox_xyxy"],
                "bbox_area": round(box_wh(p["bbox_xyxy"])[2], 2),
                "max_cf_iou": round(max_cf_iou, 4),
                "max_cf_ioa": round(max_cf_ioa, 4),
                "best_cf": cfs[best_cfi] if best_cfi != -1 else None,
                "max_gt_iou": round(max_gt_iou, 4),
                "max_gt_ioa": round(max_gt_ioa, 4),
                "best_gt": gts[best_gi] if best_gi != -1 else None,
                "best_gt_already_exact_tp": (best_gi != -1 and m_ex["gt_matched_by"][best_gi] != -1),
                "gm_matched_gt_index": gm_gi,
                "gm_matched_gt_exact_tp": (gm_gi != -1 and m_ex["gt_matched_by"][gm_gi] != -1),
                "higher_pred_iou": round(higher_pp_iou, 4),
                "max_ignore_ioa": round(max_ig_ioa, 4),
                "best_ignore_id": igns[best_igi]["ignore_id"] if best_igi != -1 else None,
                "evidence_image_path": diag_path,
            })

    # Compute cross-frame spatial repetition per video for background FPs
    # Only consider non-GT-matched predictions to detect stationary false alarms (poles/signs/shadows)
    bg_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in prelim_fp_records:
        if rec["max_gt_iou"] < 0.15 and rec["max_cf_ioa"] < 0.50 and rec["max_cf_iou"] < 0.30:
            bg_by_vid[rec["video_id"]].append(rec)

    static_repeat_ids: set[tuple[str, int]] = set()
    static_clusters: list[dict[str, Any]] = []
    for vid, brecs in bg_by_vid.items():
        if len(brecs) < 2:
            continue
        b_boxes = np.array([r["bbox_xyxy"] for r in brecs], dtype=np.float64)
        iou_bb = compute_iou_matrix(b_boxes, b_boxes)
        used = [False] * len(brecs)
        for i in range(len(brecs)):
            if used[i]:
                continue
            members = [i]
            for j in range(len(brecs)):
                if i != j and brecs[i]["frame_id"] != brecs[j]["frame_id"] and iou_bb[i, j] >= 0.25:
                    members.append(j)
            frames_hit = {brecs[m]["frame_id"] for m in members}
            if len(frames_hit) >= 2:
                for m in members:
                    used[m] = True
                    static_repeat_ids.add((brecs[m]["frame_id"], brecs[m]["pred_index"]))
                static_clusters.append({
                    "video_id": vid,
                    "frame_count": len(frames_hit),
                    "occurrences": len(members),
                    "mean_bbox": [round(float(np.mean([brecs[m]["bbox_xyxy"][k] for m in members])), 1) for k in range(4)],
                    "predicted_classes": dict(Counter(brecs[m]["predicted_class"] for m in members)),
                    "conf_range": [round(min(brecs[m]["confidence"] for m in members), 4), round(max(brecs[m]["confidence"] for m in members), 4)],
                    "frames": sorted(frames_hit),
                })

    # Assign final mutually exclusive FP category for every countable FP
    fp_records: list[dict[str, Any]] = []
    cf_type_map = {
        "pedestrian": "Pedestrian",
        "pedestrian_group": "Pedestrian group",
        "roadside_fixture": "Roadside fixture",
        "handcart": "Handcart",
    }
    for rec in prelim_fp_records:
        fk = rec["frame_id"]
        pi_idx = rec["pred_index"]
        x1, y1, x2, y2 = rec["bbox_xyxy"]
        w, h, _ = box_wh(rec["bbox_xyxy"])
        iw, ih = rec["image_width"], rec["image_height"]
        touches_border = (x1 <= 1.5 or y1 <= 1.5 or x2 >= iw - 1.5 or y2 >= ih - 1.5)
        is_border_phantom = touches_border and (min(w, h) < 12.0 or rec["bbox_area"] > 30000.0)
        is_static_repeat = (fk, pi_idx) in static_repeat_ids

        sub_reason = ""
        if rec["max_cf_iou"] >= 0.30 or rec["max_cf_ioa"] >= 0.50:
            cf = rec["best_cf"]
            fp_cat = cf_type_map[cf["confounder_type"]]
            sub_reason = f"Matched {cf['confounder_id']} ({cf['confounder_type']}, IoU={rec['max_cf_iou']:.3f}, IoA={rec['max_cf_ioa']:.3f})"
        elif rec["gm_matched_gt_index"] != -1 and not rec["gm_matched_gt_exact_tp"]:
            fp_cat = "Incorrect vehicle detection"
            bg = rec["best_gt"]
            sub_reason = f"Localized GT {bg['annotation_id']} ({bg['class_name']}) at IoU>={0.50:.2f} with wrong predicted label {rec['predicted_class']}."
        elif (rec["max_gt_iou"] >= 0.30 and rec["best_gt_already_exact_tp"]) or rec["higher_pred_iou"] >= 0.45:
            fp_cat = "Duplicate detection"
            sub_reason = (
                f"Extra hypothesis overlapping already exact-matched GT (IoU={rec['max_gt_iou']:.3f}) "
                f"or higher-conf prediction (IoU={rec['higher_pred_iou']:.3f})."
            )
        elif rec["max_gt_iou"] >= 0.10 or (rec["max_gt_ioa"] >= 0.25 and rec["max_gt_iou"] >= 0.05):
            fp_cat = "Localization error"
            bg = rec["best_gt"]
            sub_reason = f"Shifted/loose box overlapping GT {bg['annotation_id']} ({bg['class_name']}) weakly (IoU={rec['max_gt_iou']:.3f}, IoA={rec['max_gt_ioa']:.3f})."
        elif is_static_repeat or is_border_phantom or rec["max_ignore_ioa"] >= 0.05 or rec["max_cf_ioa"] >= 0.05:
            fp_cat = "Static background"
            reasons = []
            if is_static_repeat:
                reasons.append("recurring_static_coordinate_across_frames")
            if is_border_phantom:
                reasons.append("frame_letterbox_border_phantom")
            if rec["max_ignore_ioa"] >= 0.05:
                reasons.append(f"partial_ignore_spill({rec['best_ignore_id']}, IoA={rec['max_ignore_ioa']:.2f})")
            if rec["max_cf_ioa"] >= 0.05:
                reasons.append(f"partial_confounder_spill({rec['best_cf']['confounder_id']}, IoA={rec['max_cf_ioa']:.2f})")
            sub_reason = "; ".join(reasons)
        else:
            fp_cat = "Unknown"
            sub_reason = f"Isolated non-repeating detection (<0.10 GT IoU, <0.05 CF/Ign IoA) in valid road scene (conf={rec['confidence']:.3f})."

        fp_records.append({
            "video_id": rec["video_id"],
            "frame_id": fk,
            "frame_index": rec["frame_index"],
            "pred_index": pi_idx,
            "predicted_class": rec["predicted_class"],
            "predicted_coarse_group": rec["predicted_coarse_group"],
            "confidence": round(rec["confidence"], 4),
            "bbox_xyxy": rec["bbox_xyxy"],
            "bbox_area": rec["bbox_area"],
            "fp_category": fp_cat,
            "evidence_summary": sub_reason,
            "nearest_gt_id": rec["best_gt"]["annotation_id"] if rec["best_gt"] else None,
            "nearest_gt_class": rec["best_gt"]["class_name"] if rec["best_gt"] else None,
            "nearest_gt_iou": rec["max_gt_iou"],
            "nearest_confounder_id": rec["best_cf"]["confounder_id"] if rec["best_cf"] else None,
            "nearest_confounder_ioa": rec["max_cf_ioa"],
            "evidence_image_path": rec["evidence_image_path"],
        })

    # Verification assertions
    assert len(gt_eval_rows) == 1285, len(gt_eval_rows)
    assert len(fn_records) == 815, len(fn_records)
    assert len(fp_records) == 789, len(fp_records)
    assert len(ignored_fp_records) == 6, len(ignored_fp_records)

    # --- Build JSON 1: stage3_false_negative_analysis.json ---
    fn_by_cat = Counter(r["failure_category"] for r in fn_records)
    fn_by_cls = Counter(r["ground_truth_class"] for r in fn_records)
    gt_by_cls = Counter(r["class_name"] for r in gt_eval_rows)
    fn_cat_by_cls = defaultdict(Counter)
    fn_cat_by_dist = defaultdict(Counter)
    fn_cat_by_occ = defaultdict(Counter)
    fn_cat_by_vid = defaultdict(Counter)
    for r in fn_records:
        fn_cat_by_cls[r["ground_truth_class"]][r["failure_category"]] += 1
        fn_cat_by_dist[r["ground_truth_distance"]][r["failure_category"]] += 1
        fn_cat_by_occ[r["occlusion_level"]][r["failure_category"]] += 1
        fn_cat_by_vid[r["video_id"]][r["failure_category"]] += 1

    fn_json = {
        "operating_point": "UVH-26-MV-YOLOv11-S OpenVINO FP16 GPU.0 (conf=0.10, iou=0.60, agnostic_nms=True)",
        "summary": {
            "total_gt_vehicles": 1285,
            "exact_class_tp": 470,
            "total_exact_class_fn": 815,
            "overall_fn_rate": round(815 / 1285, 4),
            "failure_category_counts": dict(fn_by_cat.most_common()),
            "failure_category_pct_of_fn": {k: round(100.0 * v / 815, 2) for k, v in fn_by_cat.most_common()},
            "contributing_factor_frequencies": dict(
                Counter(f for r in fn_records for f in r["contributing_factors"]).most_common()
            ),
            "agnostic_nms_suppressed_exact_tp_count": len(ca_suppressed_exact_pairs),
            "pytorch_fp32_to_openvino_fp16_boundary_drops": sum(
                1 for r in fn_records if "pytorch_fp32_exact_tp_dropped_in_openvino_fp16" in r["contributing_factors"]
            ),
        },
        "miss_rate_by_class": {
            cls: {
                "gt_count": gt_by_cls[cls],
                "fn_count": fn_by_cls[cls],
                "fn_rate": round(fn_by_cls[cls] / gt_by_cls[cls], 4) if gt_by_cls[cls] > 0 else "N/A",
                "low_support": (0 < gt_by_cls[cls] < 15),
                "category_breakdown": dict(fn_cat_by_cls[cls]),
            }
            for cls in class_names
        },
        "category_by_distance": {k: dict(v) for k, v in fn_cat_by_dist.items()},
        "category_by_occlusion": {k: dict(v) for k, v in fn_cat_by_occ.items()},
        "category_by_video": {k: dict(v) for k, v in fn_cat_by_vid.items()},
        "all_false_negatives": fn_records,
    }
    (STAGE3_DIR / "stage3_false_negative_analysis.json").write_text(json.dumps(fn_json, indent=2), encoding="utf-8")

    # --- Build JSON 2: stage3_false_positive_analysis.json ---
    fp_by_cat = Counter(r["fp_category"] for r in fp_records)
    fp_by_cls = Counter(r["predicted_class"] for r in fp_records)
    fp_per_video = {}
    for vid, v in sorted(per_video_agg.items()):
        v_fps = [r for r in fp_records if r["video_id"] == vid]
        fp_per_video[vid] = {
            "frames": v["frames"],
            "countable_fp": len(v_fps),
            "ignored_fp": v["fp_ignored"],
            "fp_per_frame": round(len(v_fps) / v["frames"], 2),
            "category_breakdown": dict(Counter(r["fp_category"] for r in v_fps)),
            "predicted_class_breakdown": dict(Counter(r["predicted_class"] for r in v_fps)),
        }

    # Include negative frame explicit multi-threshold proof from Stage 2 raw NPZ
    neg_fk = "V7_overhead_sparse_road__F0140"
    neg_proof = {}
    for thr in [0.05, 0.10, 0.15, 0.25]:
        d_thr, _ = decode_from_npz(npz, {neg_fk: gt_data["frames"][neg_fk]}, class_names, conf_th=thr, iou_th=0.60, agnostic_nms=True)
        neg_proof[f"conf_{thr:.2f}"] = len(d_thr[neg_fk])

    fp_json = {
        "operating_point": "UVH-26-MV-YOLOv11-S OpenVINO FP16 GPU.0 (conf=0.10, iou=0.60, agnostic_nms=True)",
        "summary": {
            "total_predictions": 1265,
            "exact_class_tp": 470,
            "countable_fp": 789,
            "ignore_excluded_fp": 6,
            "fp_per_frame_overall": round(789 / 44, 4),
            "countable_fp_by_category": dict(fp_by_cat.most_common()),
            "countable_fp_pct_by_category": {k: round(100.0 * v / 789, 2) for k, v in fp_by_cat.most_common()},
            "countable_fp_by_predicted_class": dict(fp_by_cls.most_common()),
            "static_repeating_background_clusters_count": len(static_clusters),
        },
        "negative_frame_V7_F0140": {
            "frame_key": neg_fk,
            "gt_vehicles": 0,
            "confounders": 0,
            "fp_across_thresholds": neg_proof,
            "evidence_image_path": f"evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/all_frames/{neg_fk}_diag.png",
        },
        "per_video_fp_rates": fp_per_video,
        "recurring_static_background_clusters": static_clusters,
        "ignore_excluded_predictions": ignored_fp_records,
        "all_countable_false_positives": fp_records,
    }
    (STAGE3_DIR / "stage3_false_positive_analysis.json").write_text(json.dumps(fp_json, indent=2), encoding="utf-8")

    # --- Build JSON 3: stage3_class_confusion_analysis.json ---
    # Off-diagonal confusion pairs sorted by count
    confusion_pairs_list = []
    for t_cls in class_names:
        tot_loc = localized_counts_by_gt_cls[t_cls]
        tot_gt = gt_by_cls[t_cls]
        for p_cls in class_names:
            if t_cls == p_cls:
                continue
            ps_rec = pair_stats.get((t_cls, p_cls))
            if not ps_rec or ps_rec["count"] == 0:
                continue
            c = ps_rec["count"]
            confusion_pairs_list.append({
                "ground_truth_class": t_cls,
                "predicted_class": p_cls,
                "confusion_count": c,
                "pct_of_true_localized": round(100.0 * c / tot_loc, 2) if tot_loc > 0 else 0.0,
                "pct_of_true_total_gt": round(100.0 * c / tot_gt, 2) if tot_gt > 0 else 0.0,
                "avg_confidence": round(float(np.mean(ps_rec["confs"])), 4),
                "min_confidence": round(float(min(ps_rec["confs"])), 4),
                "max_confidence": round(float(max(ps_rec["confs"])), 4),
                "avg_iou": round(float(np.mean(ps_rec["ious"])), 4),
                "within_same_coarse_group": coarse_map[t_cls] == coarse_map[p_cls],
                "gt_coarse_group": coarse_map[t_cls],
                "pred_coarse_group": coarse_map[p_cls],
                "representative_examples": ps_rec["samples"],
            })
    confusion_pairs_list.sort(key=lambda r: (-r["confusion_count"], r["ground_truth_class"]))

    def pair_detail(a: str, b: str) -> dict[str, Any]:
        ab = next((x for x in confusion_pairs_list if x["ground_truth_class"] == a and x["predicted_class"] == b), None)
        ba = next((x for x in confusion_pairs_list if x["ground_truth_class"] == b and x["predicted_class"] == a), None)
        return {
            f"{a}_as_{b}": ab or {"confusion_count": 0},
            f"{b}_as_{a}": ba or {"confusion_count": 0},
            "bidirectional_total": (ab["confusion_count"] if ab else 0) + (ba["confusion_count"] if ba else 0),
        }

    # Separate classification vs localization failure per class + link Stage 2 AP
    pc_s2 = json.loads((STAGE2_DIR / "per_class_metrics.json").read_text(encoding="utf-8"))["classes"]
    cg_s2 = json.loads((STAGE2_DIR / "coarse_group_metrics.json").read_text(encoding="utf-8"))["uvh26_conf010_iou060_baseline"]["per_group"]
    cls_sep = {}
    for cls in class_names:
        sup = gt_by_cls[cls]
        if sup == 0:
            cls_sep[cls] = {
                "gt_support": 0,
                "status": "N/A",
                "low_support": False,
                "spurious_predictions_emitted": fp_by_cls[cls],
                "ap50": "N/A",
            }
            continue
        loc = localized_counts_by_gt_cls[cls]
        ex_tp = conf_mat[cls_to_i[cls]][cls_to_i[cls]]
        cls_err = loc - ex_tp
        loc_miss = sup - loc
        cls_sep[cls] = {
            "gt_support": sup,
            "status": "evaluated_low_support_warning" if sup < 15 else "evaluated",
            "low_support": sup < 15,
            "localized_iou_ge_050": loc,
            "exact_tp": ex_tp,
            "classification_failures_on_localized": cls_err,
            "classification_accuracy_given_localized": round(ex_tp / loc, 4) if loc > 0 else 0.0,
            "localization_or_detection_misses": loc_miss,
            "localization_miss_rate": round(loc_miss / sup, 4),
            "ap50_stage2": pc_s2[cls]["ap50"],
            "ap50_95_stage2": pc_s2[cls]["ap50_95"],
        }

    total_cls_errors = sum(conf_mat[i][j] for i in range(n_cls) for j in range(n_cls) if i != j)
    within_group_errs = sum(
        conf_mat[i][j] for i in range(n_cls) for j in range(n_cls)
        if i != j and coarse_map[class_names[i]] == coarse_map[class_names[j]]
    )
    cross_group_errs = total_cls_errors - within_group_errs

    diag_sum = sum(conf_mat[i][i] for i in range(n_cls))
    cm_json = {
        "matching_scope": "1-to-1 greedy class-agnostic matching at IoU >= 0.50 (657 localized pairs out of 1285 GT: 469 exact-label matrix diagonal + 188 off-diagonal confusions; exact-class matching recovers 470 TPs because 1 GT has both a higher-conf wrong-class box and a lower-conf exact-class box).",
        "summary": {
            "total_gt": 1285,
            "localized_gt_count": sum(localized_counts_by_gt_cls.values()),
            "matrix_diagonal_exact_under_agnostic_match": diag_sum,
            "exact_tp_under_exact_class_match": 470,
            "matrix_off_diagonal_classification_errors": total_cls_errors,
            "exact_vs_agnostic_delta_confusions_on_exact_fn_gts": 187,
            "within_coarse_group_confusions": within_group_errs,
            "cross_coarse_group_confusions": cross_group_errs,
            "non_localized_misses": 1285 - sum(localized_counts_by_gt_cls.values()),
            "absent_classes_excluded_NA": ["tempo-traveller", "Others"],
            "low_support_classes_flagged": {"Mini-bus": gt_by_cls["Mini-bus"]},
            "agnostic_nms_suppressed_exact_labels": len(ca_suppressed_exact_pairs),
        },
        "class_names": class_names,
        "matrix_14x14_rows_true_cols_pred": conf_mat,
        "required_focus_pair_analyses": {
            "Hatchback_vs_Sedan": pair_detail("Hatchback", "Sedan"),
            "Sedan_vs_SUV": pair_detail("Sedan", "SUV"),
            "MUV_vs_SUV": pair_detail("MUV", "SUV"),
            "Bus_vs_Mini-bus_LOW_SUPPORT": {
                **pair_detail("Bus", "Mini-bus"),
                "low_support_warning": "Mini-bus has only 8 GT instances across 44 frames; results are indicative only.",
            },
            "Truck_vs_LCV": pair_detail("Truck", "LCV"),
            "Van_collapse_discovered": [
                x for x in confusion_pairs_list if x["ground_truth_class"] == "Van"
            ],
            "Three-wheeler_vs_others": {
                "Three-wheeler_predicted_as_other": [x for x in confusion_pairs_list if x["ground_truth_class"] == "Three-wheeler"],
                "Other_predicted_as_Three-wheeler": [x for x in confusion_pairs_list if x["predicted_class"] == "Three-wheeler"],
            },
            "Two-wheeler_vs_bicycle": pair_detail("Two-wheeler", "bicycle"),
            "Spurious_tempo-traveller_NA_class": [x for x in confusion_pairs_list if x["predicted_class"] == "tempo-traveller"],
        },
        "all_confusion_pairs_ranked": confusion_pairs_list,
        "classification_vs_localization_separation_by_class": cls_sep,
        "coarse_4_group_metrics_stage2_verified": cg_s2,
        "agnostic_nms_exact_suppressed_examples": ca_suppressed_exact_pairs[:25],
    }
    (STAGE3_DIR / "stage3_class_confusion_analysis.json").write_text(json.dumps(cm_json, indent=2), encoding="utf-8")

    # --- Build JSON 4: stage3_difficulty_analysis.json ---
    area_bins = [
        ("lt_400_tiny", lambda a: a < 400),
        ("400_1024_small", lambda a: 400 <= a < 1024),
        ("1024_2500_mid_small", lambda a: 1024 <= a < 2500),
        ("2500_6400_mid_large", lambda a: 2500 <= a < 6400),
        ("6400_15000_near_med", lambda a: 6400 <= a < 15000),
        ("ge_15000_near_large", lambda a: a >= 15000),
    ]
    by_area_bin = {name: summarize_subset_metrics([r for r in gt_eval_rows if fn_pred(r["bbox_area"])]) for name, fn_pred in area_bins}
    by_dist = {k: summarize_subset_metrics([r for r in gt_eval_rows if r["distance_bin"] == k]) for k in ["distant", "mid", "near"]}
    by_occ = {k: summarize_subset_metrics([r for r in gt_eval_rows if r["occlusion"] == k]) for k in ["none", "partial", "heavy"]}
    by_trunc = {
        "truncated_all": summarize_subset_metrics([r for r in gt_eval_rows if r["truncated"]]),
        "non_truncated_all": summarize_subset_metrics([r for r in gt_eval_rows if not r["truncated"]]),
        "simpsons_paradox_control_within_near": {
            "truncated_near": summarize_subset_metrics([r for r in gt_eval_rows if r["truncated"] and r["distance_bin"] == "near"]),
            "non_truncated_near": summarize_subset_metrics([r for r in gt_eval_rows if not r["truncated"] and r["distance_bin"] == "near"]),
        },
        "simpsons_paradox_control_within_mid": {
            "truncated_mid": summarize_subset_metrics([r for r in gt_eval_rows if r["truncated"] and r["distance_bin"] == "mid"]),
            "non_truncated_mid": summarize_subset_metrics([r for r in gt_eval_rows if not r["truncated"] and r["distance_bin"] == "mid"]),
        },
    }
    by_amb = {
        "ambiguous": summarize_subset_metrics([r for r in gt_eval_rows if r["ambiguous"]]),
        "non_ambiguous": summarize_subset_metrics([r for r in gt_eval_rows if not r["ambiguous"]]),
    }
    by_cls = {cls: summarize_subset_metrics([r for r in gt_eval_rows if r["class_name"] == cls]) for cls in class_names}
    for cls in class_names:
        by_cls[cls]["low_support"] = (0 < by_cls[cls]["gt_count"] < 15)
        if by_cls[cls]["gt_count"] == 0:
            by_cls[cls]["status"] = "N/A_zero_support"

    by_vid = {}
    for vid, v in sorted(per_video_agg.items()):
        sub = summarize_subset_metrics([r for r in gt_eval_rows if r["video_id"] == vid])
        prec = round(v["tp"] / (v["tp"] + v["fp"]), 4) if (v["tp"] + v["fp"]) > 0 else 0.0
        rec = sub.get("exact_recall") or 0.0
        f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) > 0 else 0.0
        by_vid[vid] = {
            **sub,
            "frames": v["frames"],
            "preds": v["preds"],
            "fp": v["fp"],
            "fp_ignored": v["fp_ignored"],
            "fp_per_frame": round(v["fp"] / v["frames"], 2),
            "precision": prec,
            "f1": f1,
        }

    by_orient = {
        "landscape_960x540_0.667x_to_640x360": summarize_subset_metrics([r for r in gt_eval_rows if r["orientation"] == "landscape"]),
        "portrait_540x960_0.667x_to_360x640": summarize_subset_metrics([r for r in gt_eval_rows if r["orientation"] == "portrait"]),
    }

    # Statistical associations (Spearman/Pearson correlations across n=1,285 GT rows)
    log_areas = [math.log10(max(1.0, r["bbox_area"])) for r in gt_eval_rows]
    log_lb_areas = [math.log10(max(1.0, r["lb_area"])) for r in gt_eval_rows]
    occ_num = [{"none": 0.0, "partial": 1.0, "heavy": 2.0}[r["occlusion"]] for r in gt_eval_rows]
    trunc_num = [1.0 if r["truncated"] else 0.0 for r in gt_eval_rows]
    amb_num = [1.0 if r["ambiguous"] else 0.0 for r in gt_eval_rows]
    geom_hits = [float(r["geom_tp"]) for r in gt_eval_rows]
    exact_hits = [float(r["exact_tp"]) for r in gt_eval_rows]
    ious_all = [r["geom_iou"] for r in gt_eval_rows]

    diff_json = {
        "statistical_caution": "Observed associations across difficulty factors indicate correlation on this 44-frame sample and must NOT be interpreted as isolated causal effects (e.g., truncated objects appear higher-recall overall only because truncation co-occurs with large foreground vehicles).",
        "correlations_across_1285_gt": {
            "log10_bbox_area_vs_geom_hit_spearman": spearman_corr(log_areas, geom_hits),
            "log10_bbox_area_vs_exact_hit_spearman": spearman_corr(log_areas, exact_hits),
            "log10_letterbox_area_vs_geom_hit_spearman": spearman_corr(log_lb_areas, geom_hits),
            "log10_bbox_area_vs_geom_hit_pearson": pearson_corr(log_areas, geom_hits),
            "occlusion_ordinal_vs_geom_hit_spearman": spearman_corr(occ_num, geom_hits),
            "occlusion_ordinal_vs_exact_hit_spearman": spearman_corr(occ_num, exact_hits),
            "truncation_vs_geom_hit_spearman": spearman_corr(trunc_num, geom_hits),
            "ambiguity_vs_exact_hit_spearman": spearman_corr(amb_num, exact_hits),
            "log10_bbox_area_vs_matched_iou_all1285_spearman": spearman_corr(log_areas, ious_all),
        },
        "by_bbox_area_bin": by_area_bin,
        "by_distance_category": by_dist,
        "by_occlusion": by_occ,
        "by_truncation": by_trunc,
        "by_ambiguity": by_amb,
        "by_vehicle_class": by_cls,
        "by_video_source": by_vid,
        "by_image_resolution_and_orientation": by_orient,
        "per_frame_summary": per_frame_summary,
    }
    (STAGE3_DIR / "stage3_difficulty_analysis.json").write_text(json.dumps(diff_json, indent=2), encoding="utf-8")

    # Print key executive numbers cleanly to stdout
    elapsed = time.perf_counter() - t_start
    print(f"[STEP 2 COMPLETE in {elapsed:.2f}s]")
    print("FN Categories (total 815):", dict(fn_by_cat.most_common()))
    print("FP Categories (total 789):", dict(fp_by_cat.most_common()))
    print("Ignored FPs:", len(ignored_fp_records), "Static clusters:", len(static_clusters))
    print("Top 10 Confusion Pairs:", [(r["ground_truth_class"], r["predicted_class"], r["confusion_count"]) for r in confusion_pairs_list[:10]])
    print("Correlations:", diff_json["correlations_across_1285_gt"])
    print("Truncation Simpson Check:", {
        "trunc_near": by_trunc["simpsons_paradox_control_within_near"]["truncated_near"]["exact_recall"],
        "nontrunc_near": by_trunc["simpsons_paradox_control_within_near"]["non_truncated_near"]["exact_recall"],
        "trunc_near_geom": by_trunc["simpsons_paradox_control_within_near"]["truncated_near"]["geom_recall"],
        "nontrunc_near_geom": by_trunc["simpsons_paradox_control_within_near"]["non_truncated_near"]["geom_recall"],
    })


if __name__ == "__main__":
    main()
