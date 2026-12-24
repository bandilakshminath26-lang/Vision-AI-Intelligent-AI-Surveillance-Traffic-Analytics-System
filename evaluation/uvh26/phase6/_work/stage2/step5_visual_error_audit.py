"""Phase 6 Stage 2 Step 5: Generate Diagnostic Visual QA Overlays for Error Inspection.

Reads frozen Stage 1 GT, baseline/comparison predictions, and Step 3 error analysis JSONs.
Generates high-resolution annotated PNG panels in `stage2/visualizations/` covering:
1. Small & distant missed vehicles (4A)
2. Dense traffic misses & class-aware vs class-agnostic duplicates (4B)
3. Occluded vehicle failures (4C)
4. Truncated boundary vehicle failures (4D)
5. Exact-class & coarse-group confusion crops (4E)
6. Non-vehicle confounder & ignore-region FPs (4F)
7. Weak/loose localization (`0.30<=IoU<0.70`) crops
8. Negative empty frame `V7_overhead_sparse_road__F0140` multi-threshold comparison

Also saves `stage2/visualizations/visual_qa_manifest.json`.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from step3_evaluate_metrics_and_errors import (
    compute_ioa_first,
    compute_iou_matrix,
    frame_key_of,
    match_predictions_for_frame,
)

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir(), f"Unexpected PROJ_ROOT: {PROJ_ROOT}"

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
PRED_DIR = STAGE2_DIR / "predictions"
VIS_DIR = STAGE2_DIR / "visualizations"

COLOR_TP = (40, 200, 40)        # Green
COLOR_CLS_ERR = (0, 165, 255)   # Orange
COLOR_FN = (30, 30, 240)        # Red
COLOR_FP = (220, 40, 220)       # Magenta
COLOR_CONF_FP = (255, 255, 0)   # Cyan
COLOR_IGN = (160, 160, 160)     # Gray


def draw_dashed_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2, dash: int = 8) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for sx, sy, ex, ey in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        dist = max(1, int(np.hypot(ex - sx, ey - sy)))
        for s in range(0, dist, dash * 2):
            t0 = s / dist
            t1 = min(1.0, (s + dash) / dist)
            p0 = (int(sx + (ex - sx) * t0), int(sy + (ey - sy) * t0))
            p1 = (int(sx + (ex - sx) * t1), int(sy + (ey - sy) * t1))
            cv2.line(img, p0, p1, color, thickness)


def draw_label(img: np.ndarray, text: str, x: int, y: int, bg_color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.38
    th = 1
    (tw, th_px), _ = cv2.getTextSize(text, font, scale, th)
    y_top = max(0, y - th_px - 4)
    cv2.rectangle(img, (max(0, x), y_top), (min(img.shape[1] - 1, x + tw + 4), y_top + th_px + 4), bg_color, -1)
    cv2.putText(img, text, (max(0, x) + 2, y_top + th_px + 1), font, scale, (255, 255, 255), th, cv2.LINE_AA)


def add_banner(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    h, w = img.shape[:2]
    bar = np.zeros((46, w, 3), dtype=np.uint8)
    bar[:] = (28, 28, 32)
    cv2.putText(bar, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, subtitle, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def render_unified_error_frame(
    im: np.ndarray,
    gts: list[dict[str, Any]],
    igns: list[dict[str, Any]],
    confs: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    title: str,
) -> tuple[np.ndarray, dict[str, int]]:
    canvas = im.copy()
    # Draw ignore regions subtly
    for ig in igns:
        x1, y1, x2, y2 = [int(round(v)) for v in ig["bbox_xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_IGN, 1)
    # Draw confounders dashed thin cyan
    for cf in confs:
        x1, y1, x2, y2 = [int(round(v)) for v in cf["bbox_xyxy"]]
        draw_dashed_rect(canvas, (x1, y1), (x2, y2), (180, 180, 60), 1, dash=5)

    res_geom = match_predictions_for_frame(preds, gts, igns, [0.50], label_key=None)
    m = res_geom["matches_by_thr"][0.50]
    preds_s = res_geom["preds_sorted"]

    c_boxes = np.array([cf["bbox_xyxy"] for cf in confs], dtype=np.float64) if confs else np.zeros((0, 4))
    counts = {"tp_exact": 0, "cls_err": 0, "fn": 0, "fp": 0, "fp_conf": 0, "fp_ign": 0}

    # Draw predictions matched / unmatched
    for pi, p in enumerate(preds_s):
        x1, y1, x2, y2 = [int(round(v)) for v in p["bbox_xyxy"]]
        gi = m["pred_matched_gt"][pi]
        if gi != -1:
            gt = gts[gi]
            iou_v = m["pred_matched_iou"][pi]
            if gt["class_name"] == p["class_name"]:
                counts["tp_exact"] += 1
                cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_TP, 1)
            else:
                counts["cls_err"] += 1
                cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_CLS_ERR, 2)
                draw_label(canvas, f"ERR:{p['class_name']}({p['confidence']:.2f})!=T:{gt['class_name']}", x1, y1, COLOR_CLS_ERR)
        else:
            if m["pred_ignored"][pi]:
                counts["fp_ign"] += 1
                cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_IGN, 1)
            else:
                p_arr = np.array([p["bbox_xyxy"]], dtype=np.float64)
                is_cf = len(confs) and (float(compute_iou_matrix(p_arr, c_boxes).max()) >= 0.30 or float(compute_ioa_first(p_arr, c_boxes).max()) >= 0.40)
                if is_cf:
                    counts["fp_conf"] += 1
                    counts["fp"] += 1
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_CONF_FP, 2)
                    draw_label(canvas, f"CF-FP:{p['class_name']} {p['confidence']:.2f}", x1, y1, (140, 140, 0))
                else:
                    counts["fp"] += 1
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_FP, 2)
                    draw_label(canvas, f"FP:{p['class_name']} {p['confidence']:.2f}", x1, y1, COLOR_FP)

    # Draw missed GTs (FN)
    for gi, gt in enumerate(gts):
        if m["gt_matched_by"][gi] == -1:
            counts["fn"] += 1
            x1, y1, x2, y2 = [int(round(v)) for v in gt["bbox_xyxy"]]
            draw_dashed_rect(canvas, (x1, y1), (x2, y2), COLOR_FN, 2, dash=6)
            draw_label(canvas, f"FN:{gt['class_name']}({gt['distance_bin'][0].upper()},{gt['occlusion'][0].upper()})", x1, max(12, y2), COLOR_FN)

    sub = f"TP={counts['tp_exact']} ClsErr={counts['cls_err']} FN(RedDash)={counts['fn']} FP(Mag)={counts['fp']} ConfFP(Cyan)={counts['fp_conf']} Ign={counts['fp_ign']}"
    return add_banner(canvas, title, sub), counts


def make_crop_grid(
    crops: list[tuple[np.ndarray, str, str]],
    cell_w: int = 320,
    cell_h: int = 240,
    cols: int = 3,
    main_title: str = "",
) -> np.ndarray:
    rows = max(1, (len(crops) + cols - 1) // cols)
    grid = np.full((rows * (cell_h + 44), cols * cell_w, 3), 24, dtype=np.uint8)
    for idx, (patch, cap1, cap2) in enumerate(crops[: rows * cols]):
        r, c = divmod(idx, cols)
        ph, pw = patch.shape[:2]
        scale = min(cell_w / max(1, pw), cell_h / max(1, ph))
        nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
        resized = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_NEAREST if nw > pw else cv2.INTER_AREA)
        x0 = c * cell_w + (cell_w - nw) // 2
        y0 = r * (cell_h + 44) + 44 + (cell_h - nh) // 2
        grid[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(grid, cap1[:46], (c * cell_w + 6, r * (cell_h + 44) + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(grid, cap2[:52], (c * cell_w + 6, r * (cell_h + 44) + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 220, 255), 1, cv2.LINE_AA)
    return add_banner(grid, main_title, f"Cells: {min(len(crops), rows * cols)} | Red=GT Orange/Green=Pred Cyan=Confounder")


def crop_context(im: np.ndarray, box_a: list[float], box_b: list[float] | None = None, pad: int = 24) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = im.shape[:2]
    all_b = [box_a] + ([box_b] if box_b is not None else [])
    x1 = max(0, int(min(b[0] for b in all_b)) - pad)
    y1 = max(0, int(min(b[1] for b in all_b)) - pad)
    x2 = min(w, int(max(b[2] for b in all_b)) + pad)
    y2 = min(h, int(max(b[3] for b in all_b)) + pad)
    return im[y1:y2, x1:x2].copy(), (x1, y1)


def main() -> None:
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    base_pred = json.loads((PRED_DIR / "baseline_uvh26_ov_fp16_gpu_conf010_iou060.json").read_text(encoding="utf-8"))["frames"]
    ca_pred = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf010_iou060_class_aware.json").read_text(encoding="utf-8"))["frames"]
    conf015_pred = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf015_iou060.json").read_text(encoding="utf-8"))["frames"]
    conf025_pred = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf025_iou045.json").read_text(encoding="utf-8"))["frames"]
    d4_pred = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf010_iou060_d4_spatial.json").read_text(encoding="utf-8"))["frames"]
    frame_res = json.loads((STAGE2_DIR / "stage2_frame_level_results.json").read_text(encoding="utf-8"))["frames"]
    err_data = json.loads((STAGE2_DIR / "stage2_error_analysis.json").read_text(encoding="utf-8"))
    cm_data = json.loads((STAGE2_DIR / "stage2_confusion_matrix.json").read_text(encoding="utf-8"))["baseline_conf010_iou060"]

    frames_meta = gt_data["frames"]
    gts_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    igns_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    confs_by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in gt_data["annotations"]:
        gts_by_f[frame_key_of(a["video_id"], a["frame_index"])].append(a)
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)
    for cf in gt_data["non_vehicle_confounders"]:
        confs_by_f[frame_key_of(cf["video_id"], cf["frame_index"])].append(cf)

    imgs = {fk: cv2.imread(str(PROJ_ROOT / meta["source_bmp_path"])) for fk, meta in frames_meta.items()}
    manifest: dict[str, Any] = {"visualizations": []}

    # 1. Worst Distant / Small Vehicle Misses (pick landscape frame with lowest F1 / high distant FNs)
    distant_fn_counts = []
    for fk, gts in gts_by_f.items():
        res_gm = match_predictions_for_frame(base_pred[fk]["detections"], gts, igns_by_f[fk], [0.50], label_key=None)
        m = res_gm["matches_by_thr"][0.50]
        dist_fn = sum(1 for gi, g in enumerate(gts) if g["distance_bin"] == "distant" and m["gt_matched_by"][gi] == -1)
        if imgs[fk].shape[1] > imgs[fk].shape[0]:
            distant_fn_counts.append((dist_fn, fk))
    distant_fn_counts.sort(reverse=True)
    fk_dist = distant_fn_counts[0][1]
    vis1, c1 = render_unified_error_frame(
        imgs[fk_dist], gts_by_f[fk_dist], igns_by_f[fk_dist], confs_by_f[fk_dist], base_pred[fk_dist]["detections"],
        f"Visual 1 (Small/Distant Misses): {fk_dist} (distant FN={distant_fn_counts[0][0]})",
    )
    p1 = VIS_DIR / "visual_01_worst_distant_small_miss.png"
    cv2.imwrite(str(p1), vis1)
    manifest["visualizations"].append({"file": p1.name, "frame_key": fk_dist, "category": "4A_small_and_distant", "counts": c1})

    # 2. Dense Traffic & Class-Aware Duplicates vs Agnostic Baseline
    fk_dense = max(
        [fk for fk in frames_meta if imgs[fk].shape[1] > imgs[fk].shape[0]],
        key=lambda fk: len(gts_by_f[fk]) + (len(ca_pred[fk]["detections"]) - len(base_pred[fk]["detections"])),
    )
    panel_ca, c2a = render_unified_error_frame(
        imgs[fk_dense], gts_by_f[fk_dense], igns_by_f[fk_dense], confs_by_f[fk_dense], ca_pred[fk_dense]["detections"],
        f"Class-Aware NMS (agnostic=False): {fk_dense} ({len(ca_pred[fk_dense]['detections'])} preds)",
    )
    panel_ag, c2b = render_unified_error_frame(
        imgs[fk_dense], gts_by_f[fk_dense], igns_by_f[fk_dense], confs_by_f[fk_dense], base_pred[fk_dense]["detections"],
        f"Baseline Class-Agnostic NMS (agnostic=True): {fk_dense} ({len(base_pred[fk_dense]['detections'])} preds)",
    )
    vis2 = np.hstack([panel_ca, panel_ag])
    p2 = VIS_DIR / "visual_02_dense_traffic_and_duplicates.png"
    cv2.imwrite(str(p2), vis2)
    manifest["visualizations"].append({"file": p2.name, "frame_key": fk_dense, "category": "4B_dense_and_duplicates", "ca_counts": c2a, "agnostic_counts": c2b})

    # 3. Occlusion Failures (frame with highest partial+heavy occluded FNs)
    occ_fn_counts = []
    for fk, gts in gts_by_f.items():
        res_gm = match_predictions_for_frame(base_pred[fk]["detections"], gts, igns_by_f[fk], [0.50], label_key=None)
        m = res_gm["matches_by_thr"][0.50]
        ofn = sum(1 for gi, g in enumerate(gts) if g["occlusion"] in ("partial", "heavy") and m["gt_matched_by"][gi] == -1)
        occ_fn_counts.append((ofn, fk))
    occ_fn_counts.sort(reverse=True)
    fk_occ = occ_fn_counts[0][1]
    vis3, c3 = render_unified_error_frame(
        imgs[fk_occ], gts_by_f[fk_occ], igns_by_f[fk_occ], confs_by_f[fk_occ], base_pred[fk_occ]["detections"],
        f"Visual 3 (Occlusion Failures): {fk_occ} (occluded FN={occ_fn_counts[0][0]})",
    )
    p3 = VIS_DIR / "visual_03_occlusion_failures.png"
    cv2.imwrite(str(p3), vis3)
    manifest["visualizations"].append({"file": p3.name, "frame_key": fk_occ, "category": "4C_occlusion", "counts": c3})

    # 4. Truncated Boundary Crops Grid
    trunc_crops = []
    for fk, gts in gts_by_f.items():
        res_gm = match_predictions_for_frame(base_pred[fk]["detections"], gts, igns_by_f[fk], [0.50], label_key=None)
        m = res_gm["matches_by_thr"][0.50]
        preds_s = res_gm["preds_sorted"]
        for gi, gt in enumerate(gts):
            if not gt["truncated"]:
                continue
            pi = m["gt_matched_by"][gi]
            pbox = preds_s[pi]["bbox_xyxy"] if pi != -1 else None
            patch, (ox, oy) = crop_context(imgs[fk], gt["bbox_xyxy"], pbox, pad=20)
            gx1, gy1, gx2, gy2 = [int(round(v)) for v in gt["bbox_xyxy"]]
            cv2.rectangle(patch, (gx1 - ox, gy1 - oy), (gx2 - ox, gy2 - oy), COLOR_FN if pi == -1 else COLOR_TP, 2)
            if pbox is not None:
                px1, py1, px2, py2 = [int(round(v)) for v in pbox]
                draw_dashed_rect(patch, (px1 - ox, py1 - oy), (px2 - ox, py2 - oy), (0, 220, 255), 2, 5)
                cap2 = f"Pred:{preds_s[pi]['class_name']} c={preds_s[pi]['confidence']:.2f} IoU={m['pred_matched_iou'][pi]:.2f}"
            else:
                cap2 = "MISSED (FN)"
            trunc_crops.append((0 if pi == -1 else 1, patch, f"{fk} {gt['class_name']} TRUNC", cap2))
    trunc_crops.sort(key=lambda x: x[0])
    vis4 = make_crop_grid([(p, c1_, c2_) for _, p, c1_, c2_ in trunc_crops[:9]], main_title="Visual 4: Truncated Boundary Vehicles (Red=GT Missed, Green/Yellow=Matched)")
    p4 = VIS_DIR / "visual_04_truncated_edge_clipping.png"
    cv2.imwrite(str(p4), vis4)
    manifest["visualizations"].append({"file": p4.name, "category": "4D_truncation", "crop_count": min(9, len(trunc_crops))})

    # 5. Top Class Confusion Pairs Crops Grid
    conf_crops = []
    for pair in cm_data["top_confusion_pairs"][:6]:
        for ex in pair["examples"][:2]:
            fk = ex["frame_key"]
            patch, (ox, oy) = crop_context(imgs[fk], ex["gt_bbox"], ex["pred_bbox"], pad=22)
            gx1, gy1, gx2, gy2 = [int(round(v)) for v in ex["gt_bbox"]]
            px1, py1, px2, py2 = [int(round(v)) for v in ex["pred_bbox"]]
            cv2.rectangle(patch, (gx1 - ox, gy1 - oy), (gx2 - ox, gy2 - oy), (0, 255, 0), 2)
            cv2.rectangle(patch, (px1 - ox, py1 - oy), (px2 - ox, py2 - oy), COLOR_CLS_ERR, 2)
            conf_crops.append((patch, f"{fk} GT:{pair['true_class']}", f"Pred:{pair['predicted_class']} c={ex['confidence']:.2f} IoU={ex['iou']:.2f}"))
    vis5 = make_crop_grid(conf_crops[:9], main_title="Visual 5: Top Class Confusion Hotspots (Green=GT, Orange=Pred Class)")
    p5 = VIS_DIR / "visual_05_class_confusion_hotspots.png"
    cv2.imwrite(str(p5), vis5)
    manifest["visualizations"].append({"file": p5.name, "category": "4E_class_confusion", "crop_count": min(9, len(conf_crops))})

    # 6. Confounder False Positives Crops Grid
    cf_crops = []
    for ex in err_data["section_4F_confounders_ignores_and_negative_frame"]["confounder_fp_examples"][:9]:
        fk = ex["frame_key"]
        patch, (ox, oy) = crop_context(imgs[fk], ex["confounder_bbox"], ex["pred_bbox"], pad=24)
        cx1, cy1, cx2, cy2 = [int(round(v)) for v in ex["confounder_bbox"]]
        px1, py1, px2, py2 = [int(round(v)) for v in ex["pred_bbox"]]
        cv2.rectangle(patch, (cx1 - ox, cy1 - oy), (cx2 - ox, cy2 - oy), COLOR_CONF_FP, 2)
        cv2.rectangle(patch, (px1 - ox, py1 - oy), (px2 - ox, py2 - oy), COLOR_FP, 2)
        cf_crops.append((patch, f"{fk} GT:{ex['confounder_type']}", f"FP:{ex['predicted_class']} c={ex['confidence']:.2f} IoU={ex['iou']:.2f}"))
    if cf_crops:
        vis6 = make_crop_grid(cf_crops, main_title="Visual 6: Non-Vehicle Confounder False Positives (Cyan=Confounder, Magenta=Vehicle FP)")
        p6 = VIS_DIR / "visual_06_confounder_fps.png"
        cv2.imwrite(str(p6), vis6)
        manifest["visualizations"].append({"file": p6.name, "category": "4F_confounders", "crop_count": len(cf_crops)})

    # 7. Weak/Loose Localization (0.30 <= IoU < 0.70) Crops Grid
    loc_crops = []
    for fk, gts in gts_by_f.items():
        res_gm = match_predictions_for_frame(base_pred[fk]["detections"], gts, igns_by_f[fk], [0.50], label_key=None)
        m = res_gm["matches_by_thr"][0.50]
        preds_s = res_gm["preds_sorted"]
        for pi, p in enumerate(preds_s):
            gi = m["pred_matched_gt"][pi]
            if gi != -1 and 0.50 <= m["pred_matched_iou"][pi] < 0.65:
                gt = gts[gi]
                if gt["bbox_area"] >= 900:
                    patch, (ox, oy) = crop_context(imgs[fk], gt["bbox_xyxy"], p["bbox_xyxy"], pad=20)
                    gx1, gy1, gx2, gy2 = [int(round(v)) for v in gt["bbox_xyxy"]]
                    px1, py1, px2, py2 = [int(round(v)) for v in p["bbox_xyxy"]]
                    cv2.rectangle(patch, (gx1 - ox, gy1 - oy), (gx2 - ox, gy2 - oy), (0, 255, 0), 2)
                    cv2.rectangle(patch, (px1 - ox, py1 - oy), (px2 - ox, py2 - oy), COLOR_CLS_ERR, 2)
                    loc_crops.append((m["pred_matched_iou"][pi], patch, f"{fk} {gt['class_name']}", f"IoU={m['pred_matched_iou'][pi]:.2f} conf={p['confidence']:.2f}"))
    loc_crops.sort(key=lambda x: x[0])
    if loc_crops:
        vis7 = make_crop_grid([(p, c1_, c2_) for _, p, c1_, c2_ in loc_crops[:9]], main_title="Visual 7: Loose Localization Matches (0.50 <= IoU < 0.65 | Green=GT, Orange=Pred)")
        p7 = VIS_DIR / "visual_07_low_iou_localization.png"
        cv2.imwrite(str(p7), vis7)
        manifest["visualizations"].append({"file": p7.name, "category": "4E_localization_quality", "crop_count": min(9, len(loc_crops))})

    # 8. Negative Frame V7_overhead_sparse_road__F0140 Comparison (conf 0.10 vs 0.15 vs 0.25)
    fk_neg = "V7_overhead_sparse_road__F0140"
    p_n10, cn10 = render_unified_error_frame(imgs[fk_neg], [], igns_by_f[fk_neg], confs_by_f[fk_neg], base_pred[fk_neg]["detections"], f"Negative Frame {fk_neg} conf=0.10")
    p_n25, cn25 = render_unified_error_frame(imgs[fk_neg], [], igns_by_f[fk_neg], confs_by_f[fk_neg], conf025_pred[fk_neg]["detections"], f"Negative Frame {fk_neg} conf=0.25")
    vis8 = np.hstack([p_n10, p_n25])
    p8 = VIS_DIR / "visual_08_negative_frame_V7_F0140.png"
    cv2.imwrite(str(p8), vis8)
    manifest["visualizations"].append({"file": p8.name, "frame_key": fk_neg, "category": "4F_negative_frame", "conf010": cn10, "conf025": cn25})

    # 9. Bonus Overview Montage: Best Portrait Frame (V5 or V4) + Best Highway Frame (V2)
    fk_p = max([fk for fk in frames_meta if imgs[fk].shape[0] > imgs[fk].shape[1]], key=lambda fk: len(gts_by_f[fk]))
    vis9, c9 = render_unified_error_frame(imgs[fk_p], gts_by_f[fk_p], igns_by_f[fk_p], confs_by_f[fk_p], base_pred[fk_p]["detections"], f"Visual 9 (Portrait Dense Scene): {fk_p} (GT={len(gts_by_f[fk_p])})")
    p9 = VIS_DIR / "visual_09_portrait_dense_market_audit.png"
    cv2.imwrite(str(p9), vis9)
    manifest["visualizations"].append({"file": p9.name, "frame_key": fk_p, "category": "portrait_scene_qa", "counts": c9})

    (VIS_DIR / "visual_qa_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest['visualizations'])} diagnostic visualization overlays in {VIS_DIR}", flush=True)


if __name__ == "__main__":
    main()
