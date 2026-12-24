"""Phase 6 Stage 2 Step 5b: Generate Section 4/6/7 Evaluation Charts & GT-vs-UVH26-vs-YOLO26n Overlays.

Outputs all visual deliverables into `stage2/evaluation_visualizations/`:
- 6 Matplotlib charts: PR curves, per-class AP bars, confusion matrix heatmaps,
  IoU 0.50..0.95 curves, 44-frame per-frame comparison, confidence sweep curves.
- 5 high-res 3-panel `GT | UVH-26 | YOLO26n` frame comparisons prioritizing V1, V2, V3, V5, and negative V7_F0140.
- Copied zoom crop diagnostics for truncated, confusion, confounder, and poor-localization examples.
"""
from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from step3_evaluate_metrics_and_errors import frame_key_of

PROJ_ROOT = Path(__file__).resolve().parents[5]
STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
OLD_VIS_DIR = STAGE2_DIR / "visualizations"
OUT_DIR = STAGE2_DIR / "evaluation_visualizations"


def plot_pr_curves(per_cls: dict[str, Any], coarse: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160)
    # Left: UVH-26 Top / Well-supported Per-Class PR curves
    ax = axes[0]
    curves = per_cls["pr_curves_101pt_iou50"]
    palette = plt.cm.tab20(np.linspace(0, 1, 14))
    idx = 0
    for cname, rec in curves.items():
        if rec["gt_support"] == 0:
            continue
        ax.plot(rec["rec_grid"], rec["prec_env"], label=f"{cname} (n={rec['gt_support']}, AP50={rec['ap50']:.3f})", lw=1.8, color=palette[idx])
        idx += 1
    ax.set_title("UVH-26 Exact-Class PR Curves (IoU >= 0.50)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Interpolated Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper right", ncol=1)

    # Right: UVH-26 vs YOLO26n Coarse-Group & Class-Agnostic
    ax2 = axes[1]
    pr_c = coarse["pr_curves_101pt_iou50"]
    # Class-agnostic
    ua = pr_c["uvh26_class_agnostic"]["all_vehicles"]
    ya = pr_c["yolo26n_prod_class_agnostic"]["all_vehicles"]
    ax2.plot(ua["rec_grid"], ua["prec_env"], lw=2.3, color="#1f77b4", label=f"UVH-26 Class-Agnostic (AP50={ua['ap50']:.3f})")
    ax2.plot(ya["rec_grid"], ya["prec_env"], lw=2.3, ls="--", color="#ff7f0e", label=f"YOLO26n Class-Agnostic (AP50={ya['ap50']:.3f})")
    for grp, col in [("passenger_vehicle", "#2ca02c"), ("two_wheeler", "#9467bd"), ("three_wheeler", "#d62728"), ("heavy_commercial", "#8c564b")]:
        ug = pr_c["uvh26_coarse"][grp]
        yg = pr_c["yolo26n_prod_coarse"][grp]
        ax2.plot(ug["rec_grid"], ug["prec_env"], lw=1.6, color=col, label=f"UVH26 {grp} (AP50={ug['ap50']:.3f})")
        ax2.plot(yg["rec_grid"], yg["prec_env"], lw=1.6, ls=":", color=col, label=f"Y26n {grp} (AP50={yg['ap50']:.3f})")
    ax2.set_title("UVH-26 vs YOLO26n: Coarse Groups & Class-Agnostic PR (IoU >= 0.50)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Interpolated Precision")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.02)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "chart_01_pr_curves.png")
    plt.close(fig)


def plot_per_class_ap(per_cls: dict[str, Any]) -> None:
    classes = per_cls["classes"]
    rows = []
    for cname, info in classes.items():
        if not info["evaluated"]:
            rows.append((cname, info["gt_support"], 0.0, 0.0, 0.0, "N/A"))
        else:
            lbl_tag = " [LOW SUP]" if info["low_support"] else ""
            rows.append((f"{cname}{lbl_tag}", info["gt_support"], info["ap50"], info["ap75"], info["ap50_95"], "OK"))
    rows.sort(key=lambda r: (0 if r[5] == "N/A" else 1, r[2]))

    labels = [f"{r[0]} (n={r[1]})" for r in rows]
    ap50 = [r[2] for r in rows]
    ap75 = [r[3] for r in rows]
    ap50_95 = [r[4] for r in rows]
    y = np.arange(len(rows))
    h = 0.26

    fig, ax = plt.subplots(figsize=(11, 7.2), dpi=160)
    ax.barh(y + h, ap50, height=h, color="#1f77b4", label="AP@50")
    ax.barh(y, ap50_95, height=h, color="#2ca02c", label="AP@50:95")
    ax.barh(y - h, ap75, height=h, color="#ff7f0e", label="AP@75")

    for i, r in enumerate(rows):
        if r[5] == "N/A":
            ax.text(0.008, y[i], "N/A (0 GT — Excluded from mAP)", va="center", fontsize=8.5, color="#b00020", fontweight="bold")
        else:
            ax.text(r[2] + 0.006, y[i] + h, f"{r[2]:.3f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(ap50 + [0.42]) * 1.18)
    ax.set_xlabel("Average Precision (COCO 101-pt)")
    ax.set_title("UVH-26 Per-Class AP@50, AP@50:95, and AP@75 (Frozen Stage 1 GT, n=1,285)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "chart_02_per_class_ap.png")
    plt.close(fig)


def plot_confusion_matrices(cm_data: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.2), dpi=160, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: UVH-26 14x14 + Missed FN col
    u_cm = cm_data["baseline_conf010_iou060"]
    cnames = u_cm["class_names"]
    mat = np.array(u_cm["matrix_14x14_rows_true_cols_pred"], dtype=np.float64)
    fn_col = np.array([[u_cm["missed_fn_per_true_class"][c]] for c in cnames], dtype=np.float64)
    full = np.hstack([mat, fn_col])
    row_sums = np.maximum(full.sum(axis=1, keepdims=True), 1.0)
    norm = full / row_sums

    ax = axes[0]
    ax.imshow(norm, cmap="Blues", aspect="auto", vmin=0.0, vmax=1.0)
    for i in range(len(cnames)):
        for j in range(len(cnames) + 1):
            val = int(full[i, j])
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=7.5, color="white" if norm[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(cnames) + 1))
    ax.set_xticklabels(cnames + ["MISSED(FN)"], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cnames)))
    ax.set_yticklabels(cnames, fontsize=8)
    ax.set_xlabel("UVH-26 Predicted Class (or Missed)")
    ax.set_ylabel("Ground-Truth Class (IoU >= 0.50 Geom Match)")
    ax.set_title("UVH-26 14-Class Confusion + Misses (n=1,285 GT)", fontsize=10.5, fontweight="bold")

    # Right: YOLO26n COCO vs 14 True Classes + Missed FN
    y_cm = cm_data["yolo26n_with_bike_conf025_iou045_vs_14_gt_classes"]
    cols_y = y_cm["col_labels_pred_coco"] + ["MISSED(FN)"]
    ymat = np.zeros((len(cnames), len(cols_y)), dtype=np.float64)
    for i, tc in enumerate(cnames):
        for j, cc in enumerate(y_cm["col_labels_pred_coco"]):
            ymat[i, j] = y_cm["counts_by_true_class_to_coco_pred"][tc][cc]
        ymat[i, -1] = y_cm["missed_fn_per_true_class"][tc]
    ynorm = ymat / np.maximum(ymat.sum(axis=1, keepdims=True), 1.0)

    ax2 = axes[1]
    ax2.imshow(ynorm, cmap="Oranges", aspect="auto", vmin=0.0, vmax=1.0)
    for i in range(len(cnames)):
        for j in range(len(cols_y)):
            val = int(ymat[i, j])
            if val > 0:
                ax2.text(j, i, str(val), ha="center", va="center", fontsize=8, color="white" if ynorm[i, j] > 0.55 else "black")
    ax2.set_xticks(range(len(cols_y)))
    ax2.set_xticklabels(cols_y, rotation=35, ha="right", fontsize=8.5)
    ax2.set_yticks(range(len(cnames)))
    ax2.set_yticklabels(cnames, fontsize=8)
    ax2.set_xlabel("YOLO26n Predicted COCO Class (conf=0.25, iou=0.45)")
    ax2.set_title("YOLO26n Cross-Taxonomy Mapping vs Stage 1 GT", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "chart_03_confusion_matrix_heatmap.png")
    plt.close(fig)


def plot_iou_threshold_curves(det: dict[str, Any]) -> None:
    ious = det["iou_thresholds_evaluated"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)

    series = [
        ("UVH-26 Exact 14-Class (0.10/0.60)", det["uvh26"]["exact_14_class_baseline_conf010_iou060"], "#1f77b4", "-"),
        ("UVH-26 Coarse 4-Group (0.10/0.60)", det["uvh26"]["coarse_4_group_baseline_conf010_iou060"], "#2ca02c", "-"),
        ("UVH-26 Class-Agnostic (0.10/0.60)", det["uvh26"]["class_agnostic_baseline_conf010_iou060"], "#9467bd", "-"),
        ("YOLO26n Prod Coarse 4-Group (0.25/0.45)", det["yolo26n"]["prod_veh_ids_conf025_iou045"]["coarse_4_group"], "#d62728", "--"),
        ("YOLO26n Prod Class-Agnostic (0.25/0.45)", det["yolo26n"]["prod_veh_ids_conf025_iou045"]["class_agnostic"], "#ff7f0e", "--"),
    ]
    for lbl, obj, col, ls in series:
        aps = [obj["by_iou_threshold"][f"{t:.2f}"]["map"] for t in ious]
        f1s = [obj["by_iou_threshold"][f"{t:.2f}"]["f1"] for t in ious]
        axes[0].plot(ious, aps, marker="o", ms=4, lw=2.0, color=col, ls=ls, label=f"{lbl} (mAP50:95={obj['map50_95']:.3f})")
        axes[1].plot(ious, f1s, marker="s", ms=4, lw=2.0, color=col, ls=ls, label=lbl)

    axes[0].set_title("Ranked AP Across IoU Thresholds 0.50 -> 0.95", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Matching IoU Threshold")
    axes[0].set_ylabel("Mean AP / AP")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.6, loc="upper right")

    axes[1].set_title("Operating-Point F1 Across IoU Thresholds 0.50 -> 0.95", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Matching IoU Threshold")
    axes[1].set_ylabel("Micro F1-score")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.6, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "chart_04_iou_threshold_performance.png")
    plt.close(fig)


def plot_per_frame_summary(det: dict[str, Any]) -> None:
    pf = det["per_frame_summary"]
    fks = list(pf.keys())
    gt_c = [pf[k]["gt_count"] for k in fks]
    u_ex = [pf[k]["uvh26_exact"]["tp"] for k in fks]
    u_co = [pf[k]["uvh26_coarse"]["tp"] for k in fks]
    y_co = [pf[k]["yolo26n_prod_coarse"]["tp"] for k in fks]

    x = np.arange(len(fks))
    fig, ax = plt.subplots(figsize=(16.5, 6.2), dpi=160)
    ax.bar(x - 0.27, gt_c, width=0.26, color="#7f7f7f", alpha=0.55, label="Frozen GT Vehicles")
    ax.bar(x, u_co, width=0.26, color="#2ca02c", label="UVH-26 Coarse TP")
    ax.bar(x, u_ex, width=0.26, color="#1f77b4", label="UVH-26 Exact TP")
    ax.bar(x + 0.27, y_co, width=0.26, color="#ff7f0e", label="YOLO26n Prod Coarse TP")

    short_lbl = [k.replace("_urban_gantry", "").replace("_highway_street_60fps", "").replace("_dense_auto_junction", "").replace("_portrait_highway", "").replace("_portrait_dense_market", "").replace("_indian_street_closeup", "").replace("_overhead_sparse_road", "") for k in fks]
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, rotation=55, ha="right", fontsize=7.5)
    ax.set_ylabel("Object Count per Frame")
    ax.set_title("Per-Frame Detection Summary Across All 44 Stage 1 Frames (V1–V7): GT vs UVH-26 vs YOLO26n", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "chart_05_per_frame_summary.png")
    plt.close(fig)


def plot_confidence_sweep(thr: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)
    u_grid = [r for r in thr["uvh26_grid"] if r["agnostic_nms"] and r["iou_threshold"] == 0.60]
    u_grid45 = [r for r in thr["uvh26_grid"] if r["agnostic_nms"] and r["iou_threshold"] == 0.45]
    y_grid = [r for r in thr["yolo26n_grid"] if r["class_subset"] == "veh_ids_2357" and r["iou_threshold"] == 0.45]

    c_u = [r["conf_threshold"] for r in u_grid]
    axes[0].plot(c_u, [r["exact_precision"] for r in u_grid], marker="o", lw=2, label="UVH26 Exact Prec (iou=0.60)")
    axes[0].plot(c_u, [r["exact_recall"] for r in u_grid], marker="s", lw=2, label="UVH26 Exact Recall (iou=0.60)")
    axes[0].plot(c_u, [r["exact_f1"] for r in u_grid], marker="^", lw=2.2, label="UVH26 Exact F1 (iou=0.60)")
    axes[0].plot(c_u, [r["coarse_f1"] for r in u_grid], marker="d", lw=2, ls="--", label="UVH26 Coarse F1 (iou=0.60)")
    axes[0].plot([r["conf_threshold"] for r in u_grid45], [r["exact_f1"] for r in u_grid45], lw=1.6, ls=":", color="black", label="UVH26 Exact F1 (iou=0.45)")
    axes[0].axvline(0.10, color="gray", ls="--", alpha=0.7, label="UVH26 Primary (0.10)")
    axes[0].set_title("UVH-26 Confidence Sweep (agnostic_nms=True)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Confidence Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 0.75)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.6)

    c_y = [r["conf_threshold"] for r in y_grid]
    axes[1].plot(c_y, [r["coarse_precision"] for r in y_grid], marker="o", lw=2, label="YOLO26n Coarse Prec (iou=0.45)")
    axes[1].plot(c_y, [r["coarse_recall"] for r in y_grid], marker="s", lw=2, label="YOLO26n Coarse Recall (iou=0.45)")
    axes[1].plot(c_y, [r["coarse_f1"] for r in y_grid], marker="^", lw=2.2, label="YOLO26n Coarse F1 (iou=0.45)")
    axes[1].plot(c_y, [r["geom_f1"] for r in y_grid], marker="d", lw=2, ls="--", label="YOLO26n Agnostic F1 (iou=0.45)")
    axes[1].axvline(0.25, color="gray", ls="--", alpha=0.7, label="YOLO26n Prod (0.25)")
    axes[1].set_title("YOLO26n VEHICLE_CLASS_IDS {2,3,5,7} Confidence Sweep", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Confidence Threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 0.75)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "chart_06_confidence_threshold_sweep.png")
    plt.close(fig)


def draw_panel(im: np.ndarray, boxes: list[dict[str, Any]], title: str, color: tuple[int, int, int], is_gt: bool = False, ignores: list[dict[str, Any]] | None = None) -> np.ndarray:
    canvas = im.copy()
    if ignores:
        for ig in ignores:
            x1, y1, x2, y2 = [int(round(v)) for v in ig["bbox_xyxy"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (160, 160, 160), 1)
    for b in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b["bbox_xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if (x2 - x1) * (y2 - y1) >= 2500 else 1)
        lbl = b["class_name"] if is_gt else f"{b['class_name']} {b['confidence']:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(lbl, font, 0.35, 1)
        yt = max(0, y1 - th - 3)
        cv2.rectangle(canvas, (max(0, x1), yt), (min(canvas.shape[1] - 1, x1 + tw + 3), yt + th + 3), color, -1)
        cv2.putText(canvas, lbl, (max(0, x1) + 1, yt + th + 1), font, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    bar = np.full((34, canvas.shape[1], 3), 26, dtype=np.uint8)
    cv2.putText(bar, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def render_three_panel_comparisons(gt_data: dict[str, Any], uvh_preds: dict[str, Any], y26_preds: dict[str, Any]) -> None:
    gts_by_f = defaultdict(list)
    igns_by_f = defaultdict(list)
    for a in gt_data["annotations"]:
        gts_by_f[frame_key_of(a["video_id"], a["frame_index"])].append(a)
    for ig in gt_data["ignore_regions"]:
        igns_by_f[frame_key_of(ig["video_id"], ig["frame_index"])].append(ig)

    targets = [
        ("V1_urban_gantry__F0240", "vis_01_V1_urban_gantry_F0240_gt_vs_uvh26_vs_yolo26n.png"),
        ("V2_highway_street_60fps__F0290", "vis_02_V2_highway_street_F0290_gt_vs_uvh26_vs_yolo26n.png"),
        ("V3_dense_auto_junction__F0260", "vis_03_V3_dense_auto_junction_F0260_gt_vs_uvh26_vs_yolo26n.png"),
        ("V5_portrait_dense_market__F0145", "vis_04_V5_portrait_dense_market_F0145_gt_vs_uvh26_vs_yolo26n.png"),
        ("V7_overhead_sparse_road__F0140", "vis_05_V7_negative_F0140_gt_vs_uvh26_vs_yolo26n.png"),
    ]
    u_frames = uvh_preds["arms"]["baseline_uvh26_ov_fp16_gpu_conf010_iou060"]["frames"]
    y_frames = y26_preds["arms"]["yolo26n_prod_balanced_ov_gpu_conf025_iou045_veh"]["frames"]

    for fk, out_name in targets:
        meta = gt_data["frames"][fk]
        im = cv2.imread(str(PROJ_ROOT / meta["source_bmp_path"]))
        gts = gts_by_f[fk]
        igns = igns_by_f[fk]
        up = u_frames[fk]["detections"]
        yp = y_frames[fk]["detections"]
        p_gt = draw_panel(im, gts, f"Stage 1 GT: {fk} (n={len(gts)}, ign={len(igns)})", (30, 180, 30), is_gt=True, ignores=igns)
        p_u = draw_panel(im, up, f"UVH-26 (conf=0.10, iou=0.60, n={len(up)})", (200, 100, 10), is_gt=False)
        p_y = draw_panel(im, yp, f"YOLO26n Prod (conf=0.25, iou=0.45, n={len(yp)})", (180, 30, 180), is_gt=False)
        combined = np.hstack([p_gt, p_u, p_y])
        cv2.imwrite(str(OUT_DIR / out_name), combined)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    det = json.loads((STAGE2_DIR / "detection_metrics.json").read_text(encoding="utf-8"))
    per_cls = json.loads((STAGE2_DIR / "per_class_metrics.json").read_text(encoding="utf-8"))
    coarse = json.loads((STAGE2_DIR / "coarse_group_metrics.json").read_text(encoding="utf-8"))
    thr = json.loads((STAGE2_DIR / "confidence_threshold_analysis.json").read_text(encoding="utf-8"))
    cm = json.loads((STAGE2_DIR / "confusion_matrix.json").read_text(encoding="utf-8"))
    uvh_p = json.loads((STAGE2_DIR / "uvh26_predictions.json").read_text(encoding="utf-8"))
    y26_p = json.loads((STAGE2_DIR / "yolo26n_predictions.json").read_text(encoding="utf-8"))

    plot_pr_curves(per_cls, coarse)
    plot_per_class_ap(per_cls)
    plot_confusion_matrices(cm)
    plot_iou_threshold_curves(det)
    plot_per_frame_summary(det)
    plot_confidence_sweep(thr)
    render_three_panel_comparisons(gt_data, uvh_p, y26_p)

    # Copy detailed error diagnostic overlays cleanly into evaluation_visualizations/
    for fname in [
        "visual_01_worst_distant_small_miss.png",
        "visual_02_dense_traffic_and_duplicates.png",
        "visual_03_occlusion_failures.png",
        "visual_04_truncated_edge_clipping.png",
        "visual_05_class_confusion_hotspots.png",
        "visual_06_confounder_fps.png",
        "visual_07_low_iou_localization.png",
        "visual_08_negative_frame_V7_F0140.png",
        "visual_09_portrait_dense_market_audit.png",
    ]:
        src = OLD_VIS_DIR / fname
        if src.exists():
            shutil.copy2(src, OUT_DIR / fname)

    print(f"Generated 6 charts + 5 3-panel comparisons + error overlays inside {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
