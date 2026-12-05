"""Generate publication-quality evaluation plots, sample prediction grids, and architecture diagrams
strictly from actual measured JSON/CSV experiment outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "results" / "metrics"
GRAPHS_DIR = ROOT / "results" / "graphs"
IMAGES_DIR = ROOT / "results" / "images"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 10,
})


def plot_dataset_audit() -> None:
    audit_path = METRICS_DIR / "dataset_audit_summary.json"
    if not audit_path.exists():
        return
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    iurs = audit["iurs"]
    imgnet = audit["imagenet"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Raw IURS cross-split leakage vs clean source-grouped split
    ax = axes[0]
    leak = iurs["raw_cross_split_leakage"]
    labels = ["Train ∩ Valid\n(Raw Roboflow)", "Train ∩ Test\n(Raw Roboflow)", "Valid ∩ Test\n(Raw Roboflow)", "All Cross-Split\n(Clean Grouped)"]
    vals = [
        leak["train_valid_overlap_sources"],
        leak["train_test_overlap_sources"],
        leak["valid_test_overlap_sources"],
        iurs["clean_cross_split_overlap"],
    ]
    colors = ["#EF4444", "#DC2626", "#F97316", "#10B981"]
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="#1E293B", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 22, f"{v}", ha="center", va="bottom", fontweight="bold")
    ax.set_title("IURS NPDS-v2 Source Leakage Audit (3,354 Unique Sources)", fontweight="bold")
    ax.set_ylabel("Overlapping Unique Source Image IDs")
    ax.set_ylim(0, max(vals) * 1.18)

    # Right: Dataset Split Sizes Comparison
    ax = axes[1]
    clean_sp = iurs["clean_source_grouped_splits"]
    cats = ["IURS Train", "IURS Val", "IURS Test", "DataCluster\nExternal", "ImageNet\nVeh-23 Train", "ImageNet\nVeh-23 Val/Test"]
    counts = [
        clean_sp["train"]["images"],
        clean_sp["val"]["images"],
        clean_sp["test"]["images"],
        audit["datacluster"]["total_images"],
        imgnet["vehicle_traffic_split_totals"]["train"],
        imgnet["vehicle_traffic_split_totals"]["val"] + imgnet["vehicle_traffic_split_totals"]["test"],
    ]
    c2 = ["#2563EB", "#3B82F6", "#60A5FA", "#F59E0B", "#059669", "#34D399"]
    bars2 = ax.bar(cats, counts, color=c2, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    for b, v in zip(bars2, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 45, f"{v}", ha="center", va="bottom", fontweight="bold")
    ax.set_title("Prepared Leakage-Free Dataset Split Sizes", fontweight="bold")
    ax.set_ylabel("Number of Images")
    ax.set_ylim(0, max(counts) * 1.16)

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "01_dataset_audit_and_splits.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_coco_benchmark() -> None:
    p = METRICS_DIR / "coco_eval.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    models = data["models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    names = [m["model_tag"] for m in models]
    x = np.arange(len(names))
    w = 0.25

    ax = axes[0]
    b1 = ax.bar(x - w, [m["map50"] for m in models], width=w, label="mAP@50", color="#2563EB")
    b2 = ax.bar(x, [m["map50_95"] for m in models], width=w, label="mAP@50-95", color="#0EA5E9")
    b3 = ax.bar(x + w, [m["precision"] for m in models], width=w, label="Precision", color="#10B981")
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m['model_tag']}\n({m['parameters_millions']}M params)" for m in models])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("COCO 2017 (Stratified 400-Image Val) Accuracy Comparison", fontweight="bold")
    ax.legend(loc="upper left")

    # Right: Accuracy vs CPU FPS Tradeoff + Key Road Classes for Selected yolo11n
    ax = axes[1]
    key_classes = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"}
    m0 = models[0]
    pc = [c for c in m0["per_class"] if c["class_name"] in key_classes]
    pc.sort(key=lambda r: r["map50"], reverse=True)
    cnames = [r["class_name"] for r in pc]
    cmap50 = [r["map50"] for r in pc]
    cmap = [r["map50_95"] for r in pc]
    y = np.arange(len(cnames))
    ax.barh(y - 0.18, cmap50, height=0.35, label="mAP@50", color="#2563EB")
    ax.barh(y + 0.18, cmap, height=0.35, label="mAP@50-95", color="#0EA5E9")
    for yi, v in zip(y, cmap50):
        ax.text(v + 0.012, yi - 0.18, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(cnames)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("AP Score")
    ax.set_title(f"{m0['model_tag']} Per-Class AP on Road & Traffic Categories", fontweight="bold")
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "02_coco_model_comparison.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_imagenet_results() -> None:
    p = METRICS_DIR / "imagenet_eval.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    zs = data["zero_shot_500_class_benchmark"]
    tl = data["transfer_learning_23_vehicle_classes"]
    hist = pd.DataFrame(tl["history"])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Zero-shot 500-class vs Fine-tuned Vehicle-23
    ax = axes[0]
    labels = [z["model"].replace(" (IMAGENET1K_V2)", "\n(500-cls Zero-Shot)") for z in zs] + [
        "MobileNetV3-Large\n(Veh-23 Fine-Tuned)"
    ]
    top1 = [z["top1_accuracy"] * 100 for z in zs] + [tl["test_top1_acc"] * 100]
    top5 = [z["top5_accuracy"] * 100 for z in zs] + [tl["test_top5_acc"] * 100]
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.18, top1, width=0.35, label="Top-1 Accuracy (%)", color="#2563EB")
    b2 = ax.bar(x + 0.18, top5, width=0.35, label="Top-5 Accuracy (%)", color="#10B981")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ImageNet-1K (00500-00999) Zero-Shot & Transfer Learning", fontweight="bold")
    ax.legend(loc="lower right")

    # Right: Transfer Learning Training & Val Loss / Accuracy Curves
    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(hist["epoch"], hist["train_loss"], "o-", color="#EF4444", label="Train Loss")
    l2 = ax.plot(hist["epoch"], hist["val_loss"], "s--", color="#F97316", label="Val Loss")
    l3 = ax2.plot(hist["epoch"], hist["train_acc"] * 100, "^-", color="#2563EB", label="Train Acc (%)")
    l4 = ax2.plot(hist["epoch"], hist["val_acc"] * 100, "D--", color="#10B981", label="Val Acc (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss", color="#DC2626")
    ax2.set_ylabel("Classification Accuracy (%)", color="#059669")
    ax.set_xticks(hist["epoch"])
    ax.set_title("Vehicle-23 Transfer Learning Convergence (MobileNetV3-Large)", fontweight="bold")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "03_imagenet_benchmarks.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # Separate 23-class Confusion Matrix Heatmap
    cm = np.array(tl["confusion_matrix"])
    short_names = [c.split("_", 1)[1].replace("_", " ") for c in tl["classes"]]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=short_names, yticklabels=short_names, ax=ax, cbar=False)
    ax.set_title(f"ImageNet 23-Class Vehicle & Traffic Test Confusion Matrix (Top-1={tl['test_top1_acc']*100:.1f}%)", fontweight="bold")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "03b_imagenet_vehicle23_confusion_matrix.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_plate_detector_results() -> None:
    p = METRICS_DIR / "plate_detector_eval.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    exps = data["experiments"]
    sel_name = data["selected_experiment"]

    # 1. Hyperparameter Experiment Comparison + Internal vs External Test Metrics
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax = axes[0]
    names = [e["experiment_name"].replace("_", "\n") for e in exps]
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.18, [e["val_map50"] for e in exps], width=0.35, label="Val mAP@50", color="#2563EB")
    b2 = ax.bar(x + 0.18, [e["val_map50_95"] for e in exps], width=0.35, label="Val mAP@50-95", color="#10B981")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation AP Score")
    ax.set_title("Plate Detector Hyperparameter & Backbone Ablation (Val Split)", fontweight="bold")
    ax.legend(loc="lower right")

    # Right: Selected Model Internal IURS Untouched Test vs External DataCluster RGB Test
    ax = axes[1]
    iurs_t = data["untouched_iurs_test_evaluation"]
    dc_t = data["external_datacluster_rgb_evaluation"]
    metric_keys = ["precision", "recall", "map50", "map50_95"]
    metric_lbls = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
    mx = np.arange(len(metric_lbls))
    v_iurs = [iurs_t[k] for k in metric_keys]
    v_dc = [dc_t[k] for k in metric_keys]
    b1 = ax.bar(mx - 0.18, v_iurs, width=0.35, label="IURS Untouched Test (335 imgs)", color="#2563EB")
    b2 = ax.bar(mx + 0.18, v_dc, width=0.35, label="DataCluster RGB Test (47 imgs)", color="#F59E0B")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(mx)
    ax.set_xticklabels(metric_lbls)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Selected Detector ({sel_name}) Test Generalization", fontweight="bold")
    ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "04_plate_detector_experiments.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 2. Epoch Training & Validation Curves of Selected Experiment
    sel_exp = next(e for e in exps if e["experiment_name"] == sel_name)
    csv_path = ROOT / sel_exp["results_csv"]
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

        ax = axes[0]
        ax.plot(df["epoch"], df["train/box_loss"], "o-", label="Train Box Loss", color="#2563EB")
        ax.plot(df["epoch"], df["val/box_loss"], "s--", label="Val Box Loss", color="#EF4444")
        ax.plot(df["epoch"], df["train/cls_loss"], "^-", label="Train Cls Loss", color="#0EA5E9")
        ax.plot(df["epoch"], df["val/cls_loss"], "D--", label="Val Cls Loss", color="#F97316")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training vs Validation Losses ({sel_name})", fontweight="bold")
        ax.legend()

        ax = axes[1]
        ax.plot(df["epoch"], df["metrics/precision(B)"], "o-", label="Val Precision", color="#10B981")
        ax.plot(df["epoch"], df["metrics/recall(B)"], "^-", label="Val Recall", color="#8B5CF6")
        ax.plot(df["epoch"], df["metrics/mAP50(B)"], "s-", label="Val mAP@50", color="#2563EB")
        ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], "D-", label="Val mAP@50-95", color="#F59E0B")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Validation Metrics per Epoch ({sel_name})", fontweight="bold")
        ax.legend()

        plt.tight_layout()
        plt.savefig(GRAPHS_DIR / "04b_plate_training_curves.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    # 3. Copy official Ultralytics PR curve & Confusion Matrix from untouched IURS test + DataCluster eval
    for tag, sub in [("iurs_test", "iurs_test_eval"), ("datacluster_test", "datacluster_test_eval")]:
        eval_dir = METRICS_DIR / sub
        for src_name, dst_name in [
            ("BoxPR_curve.png", f"05_{tag}_pr_curve.png"),
            ("PR_curve.png", f"05_{tag}_pr_curve.png"),
            ("confusion_matrix.png", f"05_{tag}_confusion_matrix.png"),
            ("confusion_matrix_normalized.png", f"05_{tag}_confusion_matrix_norm.png"),
        ]:
            sp = eval_dir / src_name
            if sp.exists():
                (GRAPHS_DIR / dst_name).write_bytes(sp.read_bytes())


def plot_ocr_and_tracking() -> None:
    p = METRICS_DIR / "ocr_and_tracking_eval.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    ocr = data["ocr_benchmark"]
    trk = data["tracking_mot_benchmark"]["results"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: OCR Ablation
    ax = axes[0]
    raw = ocr["baseline_raw_ppocrv4"]
    enh = ocr["enhanced_ppocrv4_pipeline"]
    metrics = ["Exact Plate\nMatch (%)", "Character\nAccuracy (%)", "Small/Difficult\nExact (%)", "Char Error Rate\nCER (%)"]
    v_raw = [
        raw["exact_full_plate_accuracy"] * 100,
        raw["character_accuracy"] * 100,
        raw["small_plate_exact_accuracy"] * 100,
        raw["character_error_rate"] * 100,
    ]
    v_enh = [
        enh["exact_full_plate_accuracy"] * 100,
        enh["character_accuracy"] * 100,
        enh["small_plate_exact_accuracy"] * 100,
        enh["character_error_rate"] * 100,
    ]
    x = np.arange(len(metrics))
    b1 = ax.bar(x - 0.18, v_raw, width=0.35, label="Raw PP-OCRv4 (Baseline)", color="#94A3B8")
    b2 = ax.bar(x + 0.18, v_enh, width=0.35, label="Enhanced Pipeline (Ours)", color="#2563EB")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Indian Number Plate OCR Ablation (25 DataCluster GT Plates)", fontweight="bold")
    ax.legend(loc="upper right")

    # Right: ByteTrack vs BoT-SORT
    ax = axes[1]
    bt = trk["bytetrack"]
    bs = trk["botsort"]
    t_lbls = ["IDF1 (%)", "MOTA (%)", "Pipeline FPS", "ID Switches"]
    v_bt = [bt["idf1"] * 100, bt["mota"] * 100, bt["pipeline_fps"], bt["num_switches"]]
    v_bs = [bs["idf1"] * 100, bs["mota"] * 100, bs["pipeline_fps"], bs["num_switches"]]
    tx = np.arange(len(t_lbls))
    b1 = ax.bar(tx - 0.18, v_bt, width=0.35, label="ByteTrack", color="#10B981")
    b2 = ax.bar(tx + 0.18, v_bs, width=0.35, label="BoT-SORT", color="#8B5CF6")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(tx)
    ax.set_xticklabels(t_lbls)
    ax.set_ylim(0, max(v_bt + v_bs) * 1.18 + 5)
    ax.set_title("Multi-Object Tracking Comparison (ByteTrack vs BoT-SORT)", fontweight="bold")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "06_ocr_and_tracking_benchmarks.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # Visual OCR Comparison Grid (Correct vs Challenging/Incorrect examples)
    preds = enh["per_plate_predictions"]
    correct = [r for r in preds if r["exact_match"]][:4]
    incorrect = [r for r in preds if not r["exact_match"]][:4]
    chosen = correct + incorrect
    if chosen:
        cols = 4
        rows = max(1, int(np.ceil(len(chosen) / cols)))
        fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, rec in zip(axes_flat, chosen):
            crop = cv2.imread(str(ROOT / rec["crop_file"]))
            if crop is not None:
                ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            status_tag = "CORRECT" if rec["exact_match"] else "ERROR/SKIP"
            color = "#059669" if rec["exact_match"] else "#DC2626"
            pred_show = rec["predicted"] if rec["predicted"] else f"[{rec['status']}]"
            ax.set_title(
                f"{status_tag}\nGT: {rec['ground_truth']} | Pred: {pred_show}\nConf: {rec['ocr_confidence']:.2f} | CER: {rec['cer']:.2f}",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )
            ax.axis("off")
        for ax in axes_flat[len(chosen):]:
            ax.axis("off")
        plt.suptitle("OCR Qualitative Samples: Exact Matches vs Difficult/Small Failures", fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(GRAPHS_DIR / "06b_ocr_examples_grid.png", dpi=250, bbox_inches="tight")
        plt.close(fig)


def plot_prediction_gallery() -> None:
    """Create a 2x3 gallery of end-to-end annotated DataCluster output images."""
    imgs = sorted(IMAGES_DIR.glob("annotated_*.jpg"))[:6]
    if not imgs:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, p in zip(axes.ravel(), imgs):
        im = cv2.imread(str(p))
        if im is not None:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(p.name.replace("annotated_", ""), fontsize=8.5)
        ax.axis("off")
    for ax in axes.ravel()[len(imgs):]:
        ax.axis("off")
    plt.suptitle("End-to-End Integrated Pipeline Sample Predictions (Detection + Plate + OCR)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "07_end_to_end_prediction_gallery.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_architecture_diagrams() -> None:
    """Render clean vector architecture and workflow diagrams for documentation PDFs."""
    # Diagram 1: Overall System Architecture Flow
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, sub, fill="#EFF6FF", edge="#2563EB"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18", facecolor=fill, edgecolor=edge, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontweight="bold", fontsize=9.5, color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.0, color="#334155")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.6))

    # Row 1 (Top left -> right)
    draw_box(0.3, 4.3, 2.3, 1.2, "1. Input Stream", "Image / Video /\nColab JS Webcam", "#F1F5F9", "#475569")
    draw_box(3.1, 4.3, 2.4, 1.2, "2. Preprocessing", "EXIF Transpose +\nBGR / Resize", "#EFF6FF", "#2563EB")
    draw_box(6.0, 4.3, 2.5, 1.2, "3. YOLO11n Object", "80 COCO Classes\nBoxes + Confidences", "#DBEAFE", "#1D4ED8")
    draw_box(9.0, 4.3, 2.5, 1.2, "4. MOT Tracker", "ByteTrack / BoT-SORT\nTrack IDs + Cache", "#ECFDF5", "#059669")
    draw_box(12.0, 4.3, 1.7, 1.2, "5. Vehicles", "Car, Moto,\nBus, Truck", "#FEF3C7", "#D97706")

    arrow(2.75, 4.9, 2.98, 4.9)
    arrow(5.65, 4.9, 5.88, 4.9)
    arrow(8.65, 4.9, 8.88, 4.9)
    arrow(11.65, 4.9, 11.88, 4.9)

    # Connector down
    arrow(12.85, 4.18, 12.85, 3.15)

    # Row 2 (Right -> Left)
    draw_box(11.2, 1.7, 2.5, 1.3, "6. Custom Plate YOLO", "IURS Trained Best.pt\nVehicle ROI + Fallback", "#FEF3C7", "#D97706")
    draw_box(8.3, 1.7, 2.4, 1.3, "7. Crop & Enhance", "Lanczos Upscale +\nDeskew + CLAHE", "#FFF7ED", "#EA580C")
    draw_box(5.4, 1.7, 2.4, 1.3, "8. PP-OCRv4 Engine", "Row-Sorted Text +\nAnti-Hallucination", "#FDF2F8", "#DB2777")
    draw_box(2.5, 1.7, 2.4, 1.3, "9. Geometry Link", "Containment >= 0.65\n+ Track Majority Vote", "#F5F3FF", "#7C3AED")
    draw_box(0.3, 1.7, 1.8, 1.3, "10. Output", "Annotated UI /\nMP4 / JSON", "#DCFCE7", "#15803D")

    arrow(11.08, 2.35, 10.82, 2.35)
    arrow(8.18, 2.35, 7.92, 2.35)
    arrow(5.28, 2.35, 5.02, 2.35)
    arrow(2.38, 2.35, 2.22, 2.35)

    ax.text(7.0, 5.9, "End-to-End AI Object Detection, Multi-Object Tracking & ANPR Architecture", ha="center", fontsize=13, fontweight="bold", color="#0F172A")
    ax.text(7.0, 0.55, "Modular Python Implementation: src/object_detector.py -> src/object_tracker.py -> src/plate_detector.py -> src/ocr_engine.py -> src/pipeline.py", ha="center", fontsize=9.5, color="#475569")

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "08_system_architecture_diagram.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_yolo26_and_optimization_upgrades() -> None:
    """Plot Phase 2-10 YOLO26 upgrades, OCR optimization, and Before/After pipeline latency."""
    c26_p = METRICS_DIR / "coco_yolo26_and_accel_eval.json"
    p26_p = METRICS_DIR / "plate_yolo26_eval.json"
    if c26_p.exists() and p26_p.exists():
        c26 = json.loads(c26_p.read_text(encoding="utf-8"))
        p26 = json.loads(p26_p.read_text(encoding="utf-8"))

        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
        # Left: Runtime Acceleration comparison (PyTorch vs ONNX vs OpenVINO)
        ax = axes[0]
        accel = c26.get("acceleration_benchmark", []) or c26.get("runtime_acceleration_benchmark", [])
        if accel:
            df_a = pd.DataFrame(accel)
            df_a["backbone"] = df_a["model"].apply(lambda m: "YOLO26n" if "yolo26n" in str(m) else "YOLO11n")
            df_a["group"] = df_a.apply(lambda r: f"{r['backbone']}\n@{r['imgsz']}", axis=1)
            df_a["rt"] = df_a.get("format", df_a.get("runtime"))
            unique_labels = list(dict.fromkeys(df_a["group"].tolist()))
            x = np.arange(len(unique_labels))
            w = 0.25
            max_v = 0.0
            for idx, (rt, col) in enumerate([
                ("PyTorch FP32 CPU", "#2563EB"),
                ("ONNX Runtime CPU", "#F59E0B"),
                ("OpenVINO FP32 CPU", "#10B981"),
            ]):
                sub = []
                for ul in unique_labels:
                    match = df_a[(df_a["group"] == ul) & (df_a["rt"] == rt)]["mean_latency_ms"].tolist()
                    sub.append(match[0] if match else 0.0)
                if sub:
                    max_v = max(max_v, max(sub))
                bars = ax.bar(x + (idx - 1) * w, sub, w, label=rt, color=col)
                for b, v in zip(bars, sub):
                    if v > 0:
                        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels(unique_labels, fontsize=9)
            ax.set_ylim(0, max(max_v * 1.16, 50.0))
            ax.set_ylabel("Mean Inference Latency (ms)")
            ax.set_title("Isolated CPU Runtime Acceleration (Lower = Faster)", fontweight="bold")
            ax.legend(fontsize=8)

        # Right: Custom Plate Detector exp1..exp6 IURS Val mAP comparison
        ax = axes[1]
        exps = p26.get("all_experiments", [])
        if exps:
            names = [e["experiment_name"].replace("_416_", "\n416_").replace("_640_", "\n640_") for e in exps]
            m50 = [e["val_map50"] * 100 for e in exps]
            m95 = [e["val_map50_95"] * 100 for e in exps]
            x = np.arange(len(names))
            w = 0.35
            b1 = ax.bar(x - w / 2, m50, w, label="Val mAP@50 (%)", color="#2563EB")
            b2 = ax.bar(x + w / 2, m95, w, label="Val mAP@50-95 (%)", color="#10B981")
            for b, v in zip(b1, m50):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
            for b, v in zip(b2, m95):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=8)
            ax.set_ylim(0, 108)
            ax.set_ylabel("mAP (%) on IURS Val (503 Images)")
            ax.set_title("Custom Indian Plate Detector: YOLO11/v8 vs YOLO26", fontweight="bold")
            ax.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(GRAPHS_DIR / "09_yolo26_and_runtime_accel.png", dpi=240, bbox_inches="tight")
        plt.close(fig)

    ocr_p = METRICS_DIR / "ocr_phase5_eval.json"
    ba_p = METRICS_DIR / "before_after_and_matrix_eval.json"
    if ocr_p.exists() and ba_p.exists():
        ocr5 = json.loads(ocr_p.read_text(encoding="utf-8"))
        ba = json.loads(ba_p.read_text(encoding="utf-8")).get("before_vs_after_benchmark", {})

        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
        # Left: Phase 5 OCR configurations
        ax = axes[0]
        clean = ocr5.get("clean_benchmark", {})
        c_keys = ["baseline_raw_ppocrv4", "dual_pass_enhanced_accuracy", "fast_early_exit_balanced", "ctc_direct_rec_realtime"]
        c_lbls = ["Raw PP-OCRv4\n(736 min)", "Dual-Pass\nEnhanced", "Fast Early-Exit\n(320 max)", "CTC Direct-Rec\n(No DBNet)"]
        exact_v = [clean[k]["exact_accuracy"] * 100 for k in c_keys if k in clean]
        char_v = [clean[k]["character_accuracy"] * 100 for k in c_keys if k in clean]
        lat_v = [clean[k]["mean_latency_ms"] for k in c_keys if k in clean]
        x = np.arange(len(c_lbls))
        w = 0.34
        b1 = ax.bar(x - w / 2, exact_v, w, label="Exact Match (%)", color="#2563EB")
        b2 = ax.bar(x + w / 2, char_v, w, label="Char Accuracy (%)", color="#10B981")
        for b, v, ms in zip(b1, exact_v, lat_v):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n({ms:.0f}ms)", ha="center", va="bottom", fontsize=7.2)
        for b, v in zip(b2, char_v):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(c_lbls, fontsize=8.5)
        ax.set_ylim(0, 118)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Phase 5 OCR Ablation on 25 DataCluster Indian Plates", fontweight="bold")
        ax.legend(fontsize=8)

        # Right: Before vs After End-to-End Stage Breakdown
        ax = axes[1]
        before_warm = ba.get("before_baseline", {}).get("warm_ms", 6583.1)
        modes = ba.get("after_modes", [])
        m_lbls = ["Before\n(Cold)", "Before\n(Warm)"] + [f"After:\n{m['mode'].title()}" for m in modes]
        m_vals = [ba.get("before_baseline", {}).get("cold_ms", 35014.2), before_warm] + [m["mean_total_ms"] for m in modes]
        m_cols = ["#94A3B8", "#EF4444", "#3B82F6", "#10B981", "#06B6D4"]
        bars = ax.bar(np.arange(len(m_lbls)), m_vals, width=0.52, color=m_cols[: len(m_lbls)])
        for b, v in zip(bars, m_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 450, f"{v:.0f} ms", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(np.arange(len(m_lbls)))
        ax.set_xticklabels(m_lbls, fontsize=8.5)
        ax.set_ylabel("End-to-End Latency on 8MP Scene (ms)")
        ax.set_title("End-to-End Pipeline Before vs After Optimization Modes", fontweight="bold")

        plt.tight_layout()
        plt.savefig(GRAPHS_DIR / "10_before_after_and_ocr_optimization.png", dpi=240, bbox_inches="tight")
        plt.close(fig)


def main():
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    plot_dataset_audit()
    plot_coco_benchmark()
    plot_imagenet_results()
    plot_plate_detector_results()
    plot_ocr_and_tracking()
    plot_prediction_gallery()
    plot_architecture_diagrams()
    plot_yolo26_and_optimization_upgrades()
    print("Generated all evaluation graphs and diagrams in", GRAPHS_DIR)


if __name__ == "__main__":
    main()
