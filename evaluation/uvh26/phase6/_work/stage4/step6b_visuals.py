"""Phase 6 Stage 4 Step 6b: Generate High-Resolution Experimental Diagnostic Visualizations.

Outputs PNG plates inside evaluation/uvh26/phase6/stage4/experimental_visualizations/:
1. 01_pareto_accuracy_vs_fps.png
2. 02_nms_duplicate_suppression_V4_F0020_V2_F0290.png
3. 03_resolution_tiling_distant_horizon_V1_F0240.png
4. 04_temporal_stability_and_per_class_ap.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE4_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage4"
PREDS_DIR = STAGE4_DIR / "predictions"
VIS_DIR = STAGE4_DIR / "experimental_visualizations"
VIS_DIR.mkdir(parents=True, exist_ok=True)


def draw_boxes_on_crop(
    img_bgr: np.ndarray,
    dets: list[dict[str, Any]],
    gts: list[dict[str, Any]] | None = None,
    roi: tuple[int, int, int, int] | None = None,
    title: str = "",
) -> np.ndarray:
    canvas = img_bgr.copy()
    if gts:
        for g in gts:
            x1, y1, x2, y2 = [int(round(v)) for v in g["bbox_xyxy"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (30, 80, 255), 2)
        lbl = f"{d['class_name'][:5]}:{d['confidence']:.2f}"
        cv2.putText(canvas, lbl, (x1, max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        canvas = canvas[ry1:ry2, rx1:rx2]
    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (15, 15, 15), -1)
        cv2.putText(canvas, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_pareto_chart(tradeoff: dict[str, Any], b_res: dict[str, Any], c_res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=160)
    rows = tradeoff["section10_comparison_table"]
    short_names = [
        ("0_Original_Baseline_640_Agnostic", "Baseline 640 (Agnostic)", "#555555", "o"),
        ("1_ClassAware_CTRL_D4Fix_640", "A1-4 CTRL D4Fix 640", "#1f77b4", "s"),
        ("2_Resolution_DualAspect_960x544", "B3 Dual-Aspect (Agnostic)", "#ff7f0e", "^"),
        ("3_Targeted_Tiling_C2_HalfOverlap", "C2 Half-Overlap (2-pass)", "#9467bd", "D"),
        ("4_Best_SinglePass_COMB1_B3_D4_Sliver", "COMB1 DualAspect+D4+Sliver", "#d62728", "*"),
        ("4b_HighRes_COMB2_800_D4_Sliver", "COMB2 800x800+D4+Sliver", "#8c564b", "P"),
        ("5_Combined_With_Temporal_E3_Tracked", "COMB1 + E3 ByteTrack (Stream)", "#2ca02c", "*"),
    ]
    rmap = {r["config_id"]: r for r in rows}

    # Add B1 & C3 extra Pareto points for complete curve
    b1_g = b_res["experiments"]["EXP-B1_800x800"]
    c3_p = c_res["experiments"]["EXP-C3_FULL_SAHI_5PASS"]

    ax1, ax2 = axes
    for cid, lbl, col, mk in short_names:
        r = rmap[cid]
        ms = 14 if mk == "*" else 8
        ax1.scatter(r["e2e_gpu_fps"], r["map50"], c=col, marker=mk, s=ms**2, label=lbl, zorder=4)
        ax2.scatter(r["e2e_gpu_fps"], r["f1"], c=col, marker=mk, s=ms**2, label=lbl, zorder=4)

    ax1.scatter(c3_p["performance_ac_gpu"]["end_to_end_fps"], c3_p["accuracy"]["exact_14_class"]["map50_12supp"], c="#17becf", marker="X", s=95, label="C3 Full SAHI (5-pass ceiling)", zorder=4)
    ax2.scatter(c3_p["performance_ac_gpu"]["end_to_end_fps"], c3_p["accuracy"]["exact_14_class"]["f1"], c="#17becf", marker="X", s=95, label="C3 Full SAHI (5-pass ceiling)", zorder=4)

    ax1.set_title("Exact-14 mAP@50 vs Live E2E Intel GPU.0 FPS", fontsize=11, fontweight="bold")
    ax1.set_xlabel("End-to-End Throughput on Intel UHD GPU.0 (FPS)", fontsize=10)
    ax1.set_ylabel("Exact-14 Class mAP@50", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.set_xlim(1.5, 20.5)
    ax1.set_ylim(0.175, 0.250)

    ax2.set_title("Exact-14 F1 vs Live E2E Intel GPU.0 FPS", fontsize=11, fontweight="bold")
    ax2.set_xlabel("End-to-End Throughput on Intel UHD GPU.0 (FPS)", fontsize=10)
    ax2.set_ylabel("Exact-14 Class F1 Score", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.set_xlim(1.5, 20.5)
    ax2.set_ylim(0.355, 0.404)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.94)

    fig.suptitle("Phase 6 Stage 4 — Accuracy vs Inference Speed Pareto Trade-off (AC Power, Intel UHD GPU.0)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(VIS_DIR / "01_pareto_accuracy_vs_fps.png")
    plt.close(fig)


def build_nms_duplicate_plate(gt_data: dict[str, Any]) -> None:
    p_base = json.loads((PREDS_DIR / "EXP-A1-0_BASE_AGNOSTIC.json").read_text(encoding="utf-8"))
    p_ca = json.loads((PREDS_DIR / "EXP-A1-1_CLASS_AWARE.json").read_text(encoding="utf-8"))
    p_d4 = json.loads((PREDS_DIR / "EXP-A1-4_CTRL_INTRA_D4FIX.json").read_text(encoding="utf-8"))
    p_c1 = json.loads((PREDS_DIR / "EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER.json").read_text(encoding="utf-8"))

    gts_by_f: dict[str, list[dict[str, Any]]] = {}
    for a in gt_data["annotations"]:
        fk = f"{a['video_id']}__F{a['frame_index']:04d}"
        gts_by_f.setdefault(fk, []).append(a)

    # Compare V4_F0020 (stacked portrait bridge ties) & V2_F0290 (dup clusters) side by side
    targets = [
        ("V4_portrait_highway__F0020", (20, 260, 520, 760)),
        ("V2_highway_street_60fps__F0290", (180, 120, 780, 480)),
    ]
    rows_imgs = []
    for fk, roi in targets:
        img = cv2.imread(str(PROJ_ROOT / gt_data["frames"][fk]["source_bmp_path"]))
        gts = gts_by_f.get(fk, [])
        c_b = draw_boxes_on_crop(img, p_base[fk], gts, roi, f"{fk[:14]} A1-0 Base Agnostic ({len(p_base[fk])}d)")
        c_ca = draw_boxes_on_crop(img, p_ca[fk], gts, roi, f"A1-1 Raw ClassAware ({len(p_ca[fk])}d)")
        c_d4 = draw_boxes_on_crop(img, p_d4[fk], gts, roi, f"A1-4 CTRL D4Fix ({len(p_d4[fk])}d)")
        c_c1 = draw_boxes_on_crop(img, p_c1[fk], gts, roi, f"COMB1 Dual+D4Fix ({len(p_c1[fk])}d)")
        # Resize all tiles to equal width=440 so rows align edge-to-edge without blank space
        panels = []
        for p in (c_b, c_ca, c_d4, c_c1):
            h, w = p.shape[:2]
            nh = int(round(h * (440.0 / w)))
            panels.append(cv2.resize(p, (440, nh), interpolation=cv2.INTER_AREA))
        rows_imgs.append(np.hstack(panels))

    grid = np.vstack([cv2.copyMakeBorder(r, 4, 4, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)) for r in rows_imgs])
    cv2.imwrite(str(VIS_DIR / "02_nms_duplicate_suppression_V4_F0020_V2_F0290.png"), grid)


def build_horizon_resolution_plate(gt_data: dict[str, Any]) -> None:
    p_base = json.loads((PREDS_DIR / "EXP-A1-0_BASE_AGNOSTIC.json").read_text(encoding="utf-8"))
    p_c1 = json.loads((PREDS_DIR / "EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER.json").read_text(encoding="utf-8"))
    p_c2 = json.loads((PREDS_DIR / "EXP-C2_HALF_OVERLAP_2PASS.json").read_text(encoding="utf-8"))
    p_sahi = json.loads((PREDS_DIR / "EXP-C3_FULL_SAHI_5PASS.json").read_text(encoding="utf-8"))

    gts_by_f: dict[str, list[dict[str, Any]]] = {}
    for a in gt_data["annotations"]:
        fk = f"{a['video_id']}__F{a['frame_index']:04d}"
        gts_by_f.setdefault(fk, []).append(a)

    targets = [
        ("V1_urban_gantry__F0240", (120, 90, 840, 390)),
        ("V4_portrait_highway__F0020", (40, 220, 500, 560)),
    ]
    rows_imgs = []
    for fk, roi in targets:
        img = cv2.imread(str(PROJ_ROOT / gt_data["frames"][fk]["source_bmp_path"]))
        gts = gts_by_f.get(fk, [])
        p0 = draw_boxes_on_crop(img, p_base[fk], gts, roi, f"{fk[:14]} Baseline 640 (Dist R=0.168)")
        p1 = draw_boxes_on_crop(img, p_c1[fk], gts, roi, f"COMB1 DualAspect+D4 (Dist R=0.189)")
        p2 = draw_boxes_on_crop(img, p_c2[fk], gts, roi, f"C2 HalfOverlap 2x (mAP50=0.217)")
        p3 = draw_boxes_on_crop(img, p_sahi[fk], gts, roi, f"C3 SAHI 5x Ceiling (Dist R=0.195)")
        panels = []
        for p in (p0, p1, p2, p3):
            h, w = p.shape[:2]
            nh = int(round(h * (440.0 / w)))
            panels.append(cv2.resize(p, (440, nh), interpolation=cv2.INTER_AREA))
        rows_imgs.append(np.hstack(panels))

    grid = np.vstack([cv2.copyMakeBorder(r, 4, 4, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)) for r in rows_imgs])
    cv2.imwrite(str(VIS_DIR / "03_resolution_tiling_distant_horizon_V1_F0240.png"), grid)


def build_class_and_temporal_chart(tradeoff: dict[str, Any], a1_res: dict[str, Any], e_res: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)
    ax1, ax2 = axes

    base_cls = a1_res["experiments"]["EXP-A1-0_BASE_AGNOSTIC"]["metrics"]["exact_14_class"]["per_class_ap50"]
    comb1_cls = tradeoff["combined_experiments"]["EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER"]["accuracy"]["exact_14_class"]["per_class_ap50"]
    classes = [c for c in base_cls if base_cls[c] != "N/A"]
    b_vals = [float(base_cls[c]) for c in classes]
    c_vals = [float(comb1_cls[c]) for c in classes]

    x = np.arange(len(classes))
    w = 0.36
    ax1.bar(x - w / 2, b_vals, width=w, color="#666666", label="Baseline 640 Agnostic (mAP50=0.1865)")
    ax1.bar(x + w / 2, c_vals, width=w, color="#d62728", label="COMB1 Dual-Aspect + D4Fix (mAP50=0.2114)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, rotation=38, ha="right", fontsize=8.5)
    ax1.set_ylabel("Per-Class AP@50")
    ax1.set_title("Per-Class AP@50: Baseline vs COMB1 (12 Supported Classes)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    # Panel 2: Temporal Class Switches / 100 obs and Tracked Overlap Pairs across E0..E3 + COMB1_E3
    e_exps = e_res["experiments"]
    labels = ["E0\nBase", "E1\nD4Fix", "E2\nConf2+Top2", "E3\nDupPrune", "COMB1+E3\nDualAspect"]
    sw = [
        e_exps["EXP-E0_BASE_BYTETRACK"]["aggregate_stream_metrics_3334_frames"]["class_switches_per_100_obs"],
        e_exps["EXP-E1_CONF_AWARE_D4FIX"]["aggregate_stream_metrics_3334_frames"]["class_switches_per_100_obs"],
        e_exps["EXP-E2_CONF2_AREA_TOP2_SMOOTH"]["aggregate_stream_metrics_3334_frames"]["class_switches_per_100_obs"],
        e_exps["EXP-E3_DUP_ORPHAN_SUPPRESS"]["aggregate_stream_metrics_3334_frames"]["class_switches_per_100_obs"],
        tradeoff["combined_experiments"]["EXP-COMB_TEMPORAL_B3_E3"]["aggregate_stream_metrics_3334_frames"]["class_switches_per_100_obs"],
    ]
    tf1 = [
        e_exps["EXP-E0_BASE_BYTETRACK"]["stage1_separation_audit_exploratory"]["2_tracked_smoothed_pruned_postproc_metrics"]["f1"],
        e_exps["EXP-E1_CONF_AWARE_D4FIX"]["stage1_separation_audit_exploratory"]["2_tracked_smoothed_pruned_postproc_metrics"]["f1"],
        e_exps["EXP-E2_CONF2_AREA_TOP2_SMOOTH"]["stage1_separation_audit_exploratory"]["2_tracked_smoothed_pruned_postproc_metrics"]["f1"],
        e_exps["EXP-E3_DUP_ORPHAN_SUPPRESS"]["stage1_separation_audit_exploratory"]["2_tracked_smoothed_pruned_postproc_metrics"]["f1"],
        tradeoff["combined_experiments"]["EXP-COMB_TEMPORAL_B3_E3"]["stage1_tracked_metrics_exploratory"]["exact_14_class"]["f1"],
    ]

    bars = ax2.bar(labels, sw, color=["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"], width=0.52)
    ax2.set_ylabel("Intra-Track Class Switches / 100 Obs (Lower = Better)")
    ax2.set_title("3,334-Frame Temporal Stability & Tracked F1 Progression", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2b = ax2.twinx()
    ax2b.plot(labels, tf1, color="#111111", marker="o", linewidth=2.2, label="Tracked Exact-14 F1")
    ax2b.set_ylabel("Tracked Exact-14 F1 Score", fontsize=9.5)
    ax2b.set_ylim(0.36, 0.405)
    ax2b.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    for b, val in zip(bars, sw):
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(VIS_DIR / "04_temporal_stability_and_per_class_ap.png")
    plt.close(fig)


def main() -> None:
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    tradeoff = json.loads((STAGE4_DIR / "accuracy_latency_tradeoff.json").read_text(encoding="utf-8"))
    a1_res = json.loads((STAGE4_DIR / "nms_optimization_results.json").read_text(encoding="utf-8"))
    b_res = json.loads((STAGE4_DIR / "resolution_experiments.json").read_text(encoding="utf-8"))
    c_res = json.loads((STAGE4_DIR / "tiling_experiments.json").read_text(encoding="utf-8"))
    e_res = json.loads((STAGE4_DIR / "temporal_experiments.json").read_text(encoding="utf-8"))

    build_pareto_chart(tradeoff, b_res, c_res)
    build_nms_duplicate_plate(gt_data)
    build_horizon_resolution_plate(gt_data)
    build_class_and_temporal_chart(tradeoff, a1_res, e_res)
    print("Generated visualizations:", sorted(p.name for p in VIS_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
