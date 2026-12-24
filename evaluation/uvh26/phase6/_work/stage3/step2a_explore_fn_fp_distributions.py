"""Exploratory empirical analyzer for Stage 3 FN/FP/Confusion attribution rules."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[5]
STAGE2_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage2"
sys.path.insert(0, str(STAGE2_WORK))
from step3_evaluate_metrics_and_errors import (  # noqa: E402
    compute_ioa_first,
    compute_iou_matrix,
    decode_from_npz,
    frame_key_of,
    match_predictions_for_frame,
)

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
PRED_DIR = STAGE2_DIR / "predictions"


def main() -> None:
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]

    base_preds_raw = json.loads((PRED_DIR / "baseline_uvh26_ov_fp16_gpu_conf010_iou060.json").read_text(encoding="utf-8"))
    ca_preds_raw = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf010_iou060_class_aware.json").read_text(encoding="utf-8"))
    pt_preds_raw = json.loads((PRED_DIR / "uvh26_pytorch_fp32_cpu_conf010_iou060.json").read_text(encoding="utf-8"))

    npz = np.load(PRED_DIR / "raw_ov_fp16_gpu_candidates_gt001.npz")
    raw_005_preds, _ = decode_from_npz(npz, gt_data["frames"], class_names, conf_th=0.005, iou_th=0.60, agnostic_nms=True, max_det=3000)

    gts_by_f = defaultdict(list)
    igns_by_f = defaultdict(list)
    confs_by_f = defaultdict(list)
    for a in gt_data["annotations"]:
        gts_by_f[frame_key_of(a["video_id"], a["frame_index"])].append(a)
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)
    for cf in gt_data["non_vehicle_confounders"]:
        confs_by_f[frame_key_of(cf["video_id"], cf["frame_index"])].append(cf)

    fn_records = []
    fp_records = []
    pt_diff_exact_tp = 0
    pt_diff_geom_tp = 0
    ca_recovered_exact_tp = 0

    for fk, meta in gt_data["frames"].items():
        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        cfs = confs_by_f[fk]
        preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in base_preds_raw["frames"][fk]["detections"]]
        ca_preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in ca_preds_raw["frames"][fk]["detections"]]
        pt_preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in pt_preds_raw["frames"][fk]["detections"]]
        raw_preds = raw_005_preds.get(fk, [])

        res_exact = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="class_name")
        res_geom = match_predictions_for_frame(preds, gts, igns, [0.50], label_key=None)
        res_ca = match_predictions_for_frame(ca_preds, gts, igns, [0.50], label_key="class_name")
        res_pt_ex = match_predictions_for_frame(pt_preds, gts, igns, [0.50], label_key="class_name")
        res_pt_gm = match_predictions_for_frame(pt_preds, gts, igns, [0.50], label_key=None)

        m_ex = res_exact["matches_by_thr"][0.50]
        m_gm = res_geom["matches_by_thr"][0.50]
        m_ca = res_ca["matches_by_thr"][0.50]
        m_pt_ex = res_pt_ex["matches_by_thr"][0.50]
        m_pt_gm = res_pt_gm["matches_by_thr"][0.50]

        ps_sorted = res_exact["preds_sorted"]
        p_boxes = np.array([p["bbox_xyxy"] for p in ps_sorted], dtype=np.float64) if ps_sorted else np.zeros((0, 4))
        g_boxes = np.array([g["bbox_xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        c_boxes = np.array([c["bbox_xyxy"] for c in cfs], dtype=np.float64) if cfs else np.zeros((0, 4))
        r_boxes = np.array([r["bbox_xyxy"] for r in raw_preds], dtype=np.float64) if raw_preds else np.zeros((0, 4))

        iou_pg = compute_iou_matrix(p_boxes, g_boxes)
        iou_gg = compute_iou_matrix(g_boxes, g_boxes)
        iou_rg = compute_iou_matrix(r_boxes, g_boxes)
        iou_pc = compute_iou_matrix(p_boxes, c_boxes)
        ioa_pc = compute_ioa_first(p_boxes, c_boxes)

        for gi, g in enumerate(gts):
            if m_ex["gt_matched_by"][gi] != -1:
                continue
            geom_pi = m_gm["gt_matched_by"][gi]
            ca_ok = m_ca["gt_matched_by"][gi] != -1
            pt_ex_ok = m_pt_ex["gt_matched_by"][gi] != -1
            pt_gm_ok = m_pt_gm["gt_matched_by"][gi] != -1
            if ca_ok:
                ca_recovered_exact_tp += 1
            if pt_ex_ok:
                pt_diff_exact_tp += 1
            if pt_gm_ok and geom_pi == -1:
                pt_diff_geom_tp += 1

            best_base_iou = float(iou_pg[:, gi].max()) if len(ps_sorted) else 0.0
            best_base_pi = int(iou_pg[:, gi].argmax()) if len(ps_sorted) and best_base_iou > 0 else -1
            best_base_matched_other = (
                best_base_pi != -1 and m_ex["pred_matched_gt"][best_base_pi] not in (-1, gi)
            )
            best_base_gm_other = (
                best_base_pi != -1 and m_gm["pred_matched_gt"][best_base_pi] not in (-1, gi)
            )

            best_raw_iou = float(iou_rg[:, gi].max()) if len(raw_preds) else 0.0
            best_raw_iou_ge050_idx = None
            raw_ge050_conf = 0.0
            if len(raw_preds):
                hits = np.where(iou_rg[:, gi] >= 0.50)[0]
                if len(hits):
                    best_raw_iou_ge050_idx = int(hits[np.argmax([raw_preds[h]["confidence"] for h in hits])])
                    raw_ge050_conf = raw_preds[best_raw_iou_ge050_idx]["confidence"]

            max_neighbor_gt_iou = float(np.max(np.delete(iou_gg[gi], gi))) if len(gts) > 1 else 0.0

            fn_records.append({
                "frame_key": fk,
                "annotation_id": g["annotation_id"],
                "class_name": g["class_name"],
                "distance_bin": g["distance_bin"],
                "area": g["bbox_area"],
                "occlusion": g["occlusion"],
                "truncated": g["truncated"],
                "geom_matched": geom_pi != -1,
                "ca_exact_matched": ca_ok,
                "pt_exact_matched": pt_ex_ok,
                "pt_geom_matched": pt_gm_ok,
                "best_base_iou": round(best_base_iou, 4),
                "best_base_matched_other_exact": best_base_matched_other,
                "best_base_matched_other_geom": best_base_gm_other,
                "best_raw_iou": round(best_raw_iou, 4),
                "has_raw_ge050": best_raw_iou_ge050_idx is not None,
                "raw_ge050_conf": raw_ge050_conf,
                "max_neighbor_gt_iou": round(max_neighbor_gt_iou, 4),
            })

        # Unmatched baseline predictions
        for pi, p in enumerate(ps_sorted):
            if m_ex["pred_matched_gt"][pi] != -1:
                continue
            max_gt_iou = float(iou_pg[pi].max()) if len(gts) else 0.0
            best_gi = int(iou_pg[pi].argmax()) if len(gts) and max_gt_iou > 0 else -1
            best_gt_matched_exact = best_gi != -1 and m_ex["gt_matched_by"][best_gi] != -1
            max_cf_iou = float(iou_pc[pi].max()) if len(cfs) else 0.0
            max_cf_ioa = float(ioa_pc[pi].max()) if len(cfs) else 0.0
            best_cf_i = int(ioa_pc[pi].argmax()) if len(cfs) and max_cf_ioa > 0 else -1
            fp_records.append({
                "frame_key": fk,
                "class_name": p["class_name"],
                "conf": p["confidence"],
                "ignored": bool(m_ex["pred_ignored"][pi]),
                "geom_matched": m_gm["pred_matched_gt"][pi] != -1,
                "max_gt_iou": round(max_gt_iou, 4),
                "best_gt_matched_exact": best_gt_matched_exact,
                "max_cf_iou": round(max_cf_iou, 4),
                "max_cf_ioa": round(max_cf_ioa, 4),
                "cf_type": cfs[best_cf_i]["confounder_type"] if best_cf_i != -1 else None,
            })

    print(f"Total FNs: {len(fn_records)} | geom_matched (Incorrect class): {sum(r['geom_matched'] for r in fn_records)}")
    print(f"CA recovered exact TP on FNs: {ca_recovered_exact_tp} | PT exact matched on FNs: {pt_diff_exact_tp} | PT geom matched when OV missed geom: {pt_diff_geom_tp}")

    rem_fn = [r for r in fn_records if not r["geom_matched"]]
    print(f"Remaining non-geom FNs: {len(rem_fn)}")
    print("  best_base_iou >= 0.50 (already claimed by other pred?):", sum(r["best_base_iou"] >= 0.50 for r in rem_fn))
    print("  best_base_iou in [0.30, 0.50):", sum(0.30 <= r["best_base_iou"] < 0.50 for r in rem_fn))
    print("    of which best pred matched OTHER GT (geom):", sum(0.30 <= r["best_base_iou"] < 0.50 and r["best_base_matched_other_geom"] for r in rem_fn))
    print("    of which best pred is UNMATCHED FP:", sum(0.30 <= r["best_base_iou"] < 0.50 and not r["best_base_matched_other_geom"] for r in rem_fn))
    print("  has_raw_ge050 (<0.10):", sum(r["has_raw_ge050"] for r in rem_fn))
    rem2 = [r for r in rem_fn if not (0.30 <= r["best_base_iou"] < 0.50 or r["best_base_iou"] >= 0.50 or r["has_raw_ge050"])]
    print(f"  After local/raw_ge050, remaining completely missed: {len(rem2)}")
    print("    heavy occlusion:", sum(r["occlusion"] == "heavy" for r in rem2))
    print("    distant (<1024 px2):", sum(r["distance_bin"] == "distant" for r in rem2))
    print("    small (<2500 px2):", sum(r["area"] < 2500 for r in rem2))
    print("    truncated:", sum(r["truncated"] for r in rem2))
    print("    partial occlusion:", sum(r["occlusion"] == "partial" for r in rem2))
    print("    neighbor_gt_iou >= 0.15:", sum(r["max_neighbor_gt_iou"] >= 0.15 for r in rem2))
    clean_unknown = [
        r for r in rem2
        if r["occlusion"] == "none" and not r["truncated"] and r["area"] >= 2500 and r["max_neighbor_gt_iou"] < 0.15
    ]
    print(f"    Clean non-occluded, non-trunc, area>=2500, isolated (candidates for Unknown/Preproc): {len(clean_unknown)}")
    for r in clean_unknown[:15]:
        print("     CLEAN MISS:", r)

    print(f"\nTotal non-TP preds: {len(fp_records)} | ignored: {sum(r['ignored'] for r in fp_records)} | countable FP: {sum(not r['ignored'] for r in fp_records)}")
    cnt_fp = [r for r in fp_records if not r["ignored"]]
    print("  geom_matched (Wrong class on GT):", sum(r["geom_matched"] for r in cnt_fp))
    non_geom_fp = [r for r in cnt_fp if not r["geom_matched"]]
    print(f"  non_geom countable FPs: {len(non_geom_fp)}")
    print("    max_cf_ioa >= 0.50 or max_cf_iou >= 0.30:", sum(r["max_cf_ioa"] >= 0.50 or r["max_cf_iou"] >= 0.30 for r in non_geom_fp))
    print("    overlap matched GT max_gt_iou >= 0.30:", sum(r["max_gt_iou"] >= 0.30 and r["best_gt_matched_exact"] for r in non_geom_fp))
    print("    overlap ANY GT max_gt_iou in [0.15, 0.50):", sum(0.15 <= r["max_gt_iou"] < 0.50 for r in non_geom_fp))
    print("    overlap ANY GT max_gt_iou >= 0.50:", sum(r["max_gt_iou"] >= 0.50 for r in non_geom_fp))
    bg = [r for r in non_geom_fp if r["max_cf_ioa"] < 0.50 and r["max_cf_iou"] < 0.30 and r["max_gt_iou"] < 0.15]
    print(f"    pure background (<0.15 any GT, <confounder): {len(bg)}")


if __name__ == "__main__":
    main()
