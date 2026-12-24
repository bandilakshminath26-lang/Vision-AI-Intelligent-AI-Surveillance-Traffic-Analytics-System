"""Inspect edge cases for FN and FP categories before finalizing Stage 3 attribution."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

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
    pt_preds_raw = json.loads((PRED_DIR / "uvh26_pytorch_fp32_cpu_conf010_iou060.json").read_text(encoding="utf-8"))
    ca_preds_raw = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf010_iou060_class_aware.json").read_text(encoding="utf-8"))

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

    print("=== 1. PT-VS-OV DIFFERENCES & BASE_IOU>=0.50 IN NON-GEOM FNs ===")
    clean_targets = {"V1_F0030_A039", "V1_F0300_A011", "V1_F0300_A039", "V5_F0015_A021", "V5_F0065_A007"}
    pure_bg_fps = []
    cf_all_matches = []

    for fk, meta in gt_data["frames"].items():
        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        cfs = confs_by_f[fk]
        preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in base_preds_raw["frames"][fk]["detections"]]
        pt_preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in pt_preds_raw["frames"][fk]["detections"]]
        ca_preds = [dict(d, coarse_group=coarse_map[d["class_name"]]) for d in ca_preds_raw["frames"][fk]["detections"]]
        raw_preds = raw_005_preds.get(fk, [])

        m_ex = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="class_name")["matches_by_thr"][0.50]
        ps_sorted = match_predictions_for_frame(preds, gts, igns, [0.50], label_key="class_name")["preds_sorted"]
        m_gm = match_predictions_for_frame(preds, gts, igns, [0.50], label_key=None)["matches_by_thr"][0.50]
        m_pt_ex = match_predictions_for_frame(pt_preds, gts, igns, [0.50], label_key="class_name")["matches_by_thr"][0.50]
        m_ca = match_predictions_for_frame(ca_preds, gts, igns, [0.50], label_key="class_name")["matches_by_thr"][0.50]

        p_boxes = np.array([p["bbox_xyxy"] for p in ps_sorted], dtype=np.float64) if ps_sorted else np.zeros((0, 4))
        g_boxes = np.array([g["bbox_xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        c_boxes = np.array([c["bbox_xyxy"] for c in cfs], dtype=np.float64) if cfs else np.zeros((0, 4))
        r_boxes = np.array([r["bbox_xyxy"] for r in raw_preds], dtype=np.float64) if raw_preds else np.zeros((0, 4))

        iou_pg = compute_iou_matrix(p_boxes, g_boxes)
        iou_rg = compute_iou_matrix(r_boxes, g_boxes)
        iou_pc = compute_iou_matrix(p_boxes, c_boxes)
        ioa_pc = compute_ioa_first(p_boxes, c_boxes)

        for gi, g in enumerate(gts):
            if m_ex["gt_matched_by"][gi] != -1:
                continue
            gm_pi = m_gm["gt_matched_by"][gi]
            best_b_iou = float(iou_pg[:, gi].max()) if len(ps_sorted) else 0.0
            best_b_pi = int(iou_pg[:, gi].argmax()) if len(ps_sorted) and best_b_iou > 0 else -1
            if (gm_pi == -1 and best_b_iou >= 0.50) or (m_pt_ex["gt_matched_by"][gi] != -1) or (g["annotation_id"] in clean_targets):
                raw_best_pi = int(iou_rg[:, gi].argmax()) if len(raw_preds) else -1
                print(
                    g["annotation_id"],
                    g["class_name"],
                    g["bbox_xyxy"],
                    f"gm_pi={gm_pi}",
                    f"pt_ex={m_pt_ex['gt_matched_by'][gi] != -1}",
                    f"ca_ex={m_ca['gt_matched_by'][gi] != -1}",
                    f"best_base=({ps_sorted[best_b_pi]['class_name']} {ps_sorted[best_b_pi]['confidence']:.3f} IoU={best_b_iou:.3f} gm_gt={m_gm['pred_matched_gt'][best_b_pi]})" if best_b_pi != -1 else "None",
                    f"best_raw=({raw_preds[raw_best_pi]['class_name']} {raw_preds[raw_best_pi]['confidence']:.3f} IoU={iou_rg[raw_best_pi, gi]:.3f})" if raw_best_pi != -1 else "None",
                )

        # Check all countable FPs against confounders
        for pi, p in enumerate(ps_sorted):
            if m_ex["pred_matched_gt"][pi] != -1 or m_ex["pred_ignored"][pi]:
                continue
            max_cf_iou = float(iou_pc[pi].max()) if len(cfs) else 0.0
            max_cf_ioa = float(ioa_pc[pi].max()) if len(cfs) else 0.0
            if max_cf_iou >= 0.30 or max_cf_ioa >= 0.50:
                ci = int(ioa_pc[pi].argmax())
                cf_all_matches.append((fk, p["class_name"], round(p["confidence"], 3), cfs[ci]["confounder_id"], cfs[ci]["confounder_type"], m_gm["pred_matched_gt"][pi] != -1, round(max_cf_iou, 3), round(max_cf_ioa, 3)))
            elif (float(iou_pg[pi].max()) if len(gts) else 0.0) < 0.15 and m_gm["pred_matched_gt"][pi] == -1:
                max_gt_i = float(iou_pg[pi].max()) if len(gts) else 0.0
                pure_bg_fps.append((fk, p["class_name"], round(p["confidence"], 3), p["bbox_xyxy"], round(max_gt_i, 3), round(max_cf_ioa, 3)))

    print(f"\n=== 2. ALL CONFOUNDER FPs ({len(cf_all_matches)}) ===")
    for row in cf_all_matches:
        if row[5]:  # geom_matched == True!
            print("  ALSO GEOM_MATCHED:", row)
    print("Total confounder matches on countable FPs:", len(cf_all_matches))

    print(f"\n=== 3. PURE BACKGROUND FPs (<0.15 any GT, <confounder): {len(pure_bg_fps)} ===")
    by_vid = Counter(r[0].split("__")[0] for r in pure_bg_fps)
    by_cls = Counter(r[1] for r in pure_bg_fps)
    print("  By video:", dict(by_vid))
    print("  By pred class:", dict(by_cls))
    for r in pure_bg_fps[:40]:
        print(" ", r)


if __name__ == "__main__":
    main()
