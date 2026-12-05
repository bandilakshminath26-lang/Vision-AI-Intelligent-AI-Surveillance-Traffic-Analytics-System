"""Custom Number Plate Detector Training, Hyperparameter Experiments, and Untouched Test Evaluation."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.plate_detector import PlateDetector  # noqa: E402


IURS_YAML = ROOT / "datasets" / "indian_number_plates" / "iurs_clean" / "data.yaml"
DATACLUSTER_YAML = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "data.yaml"
RUNS_DIR = ROOT / "models" / "number_plate" / "experiments"
MODELS_PLATE_DIR = ROOT / "models" / "number_plate"
METRICS_DIR = ROOT / "results" / "metrics"


def run_single_experiment(cfg: dict) -> dict:
    """Train one plate-detector experiment and record val metrics + training curves."""
    run_name = cfg["name"]
    run_dir = RUNS_DIR / run_name
    ckpt_summary = run_dir / "exp_summary.json"
    if ckpt_summary.exists() and (run_dir / "weights" / "best.pt").exists():
        print(f"\n--- Plate Detector Experiment: {run_name} (resuming cached summary) ---")
        return json.loads(ckpt_summary.read_text(encoding="utf-8"))

    print(f"\n--- Plate Detector Experiment: {run_name} ---")
    print("  Config:", cfg)

    t0 = time.perf_counter()
    PlateDetector.train_custom_model(
        base_weights=cfg["weights"],
        data_yaml=IURS_YAML,
        project_dir=RUNS_DIR,
        run_name=run_name,
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        lr0=cfg["lr0"],
        optimizer=cfg["optimizer"],
        patience=cfg["patience"],
        augment_hsv_s=cfg.get("hsv_s", 0.7),
        degrees=cfg.get("degrees", 10.0),
        mosaic=cfg.get("mosaic", 0.8),
        fraction=cfg.get("fraction", 1.0),
        workers=cfg.get("workers", 0),
        seed=42,
    )
    elapsed_sec = time.perf_counter() - t0

    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    chosen_pt = best_pt if best_pt.exists() else last_pt

    # Parse epoch-by-epoch training & validation losses and mAP
    history_df = pd.read_csv(results_csv)
    history_df.columns = [c.strip() for c in history_df.columns]
    history = history_df.to_dict(orient="records")

    # Official validation metrics (model selection strictly on VAL split, NEVER test!)
    is_gpu = torch.cuda.is_available()
    eval_batch = 16 if is_gpu else 4
    det = PlateDetector(model_path=chosen_pt, imgsz=cfg["imgsz"])
    val_eval = det.evaluate(
        data_yaml=IURS_YAML,
        split="val",
        imgsz=cfg["imgsz"],
        batch=eval_batch,
        plots=True,
        save_dir=run_dir / "val_eval",
    )

    train_img_count = len(list((ROOT / "datasets" / "indian_number_plates" / "iurs_clean" / "images" / "train").glob("*")))
    summary = {
        "experiment_name": run_name,
        "execution_hardware": f"CUDA ({torch.cuda.get_device_name(0)})" if is_gpu else "CPU (Intel workstation)",
        "config": cfg,
        "train_fraction": cfg.get("fraction", 1.0),
        "train_split_total_images": train_img_count,
        "train_images_per_epoch": int(round(train_img_count * cfg.get("fraction", 1.0))),
        "train_elapsed_sec": round(elapsed_sec, 2),
        "best_weights": str(chosen_pt.relative_to(ROOT)),
        "val_precision": round(val_eval["precision"], 4),
        "val_recall": round(val_eval["recall"], 4),
        "val_map50": round(val_eval["map50"], 4),
        "val_map50_95": round(val_eval["map50_95"], 4),
        "val_speed_ms": val_eval["speed_ms"],
        "epochs_completed": len(history),
        "results_csv": str(results_csv.relative_to(ROOT)),
    }
    print(
        f"  [{run_name}] Val Precision={summary['val_precision']:.4f}, "
        f"Recall={summary['val_recall']:.4f}, mAP@50={summary['val_map50']:.4f}, "
        f"mAP@50-95={summary['val_map50_95']:.4f} ({elapsed_sec:.1f}s)"
    )
    ckpt_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    MODELS_PLATE_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    is_gpu = torch.cuda.is_available()
    print(f"Running Custom Plate Detector Training (CUDA GPU={is_gpu})")
    if not is_gpu:
        torch.set_num_threads(min(8, max(1, (torch.get_num_threads() or 8))))

    # Calibrated experiment grid: compares model size, image resolution, optimizer/LR, and epochs
    # When running on Colab GPU, scales automatically to fraction=1.0, mosaic=0.8, 15-25 epochs.
    # On local CPU (no CUDA GPU, OneDrive disk I/O), uses equal fraction=0.25 (629 imgs/epoch),
    # mosaic=0.0 to prevent 4x disk-read thrashing, and workers=0 while still evaluating all runs on full splits.
    base_epochs = 25 if is_gpu else 4
    ablation_epochs = 15 if is_gpu else 3
    cpu_workers = 4 if is_gpu else 0
    n_batch = 16 if is_gpu else 8
    s_batch = 8 if is_gpu else 4
    train_fraction = 1.0 if is_gpu else 0.25
    mosaic_prob = 0.8 if is_gpu else 0.0

    experiments = [
        {
            "name": "exp1_yolo11n_416_sgd",
            "weights": "yolo11n.pt",
            "imgsz": 416,
            "batch": n_batch,
            "epochs": ablation_epochs,
            "lr0": 0.01,
            "optimizer": "SGD",
            "patience": 4,
            "degrees": 10.0,
            "hsv_s": 0.7,
            "mosaic": mosaic_prob,
            "fraction": train_fraction,
            "workers": cpu_workers,
        },
        {
            "name": "exp2_yolo11n_640_adamw",
            "weights": "yolo11n.pt",
            "imgsz": 640,
            "batch": n_batch,
            "epochs": base_epochs,
            "lr0": 0.002,
            "optimizer": "AdamW",
            "patience": 5,
            "degrees": 12.0,
            "hsv_s": 0.7,
            "mosaic": mosaic_prob,
            "fraction": train_fraction,
            "workers": cpu_workers,
        },
        {
            "name": "exp3_yolov8n_416_adamw",
            "weights": "yolov8n.pt",
            "imgsz": 416,
            "batch": n_batch,
            "epochs": ablation_epochs,
            "lr0": 0.002,
            "optimizer": "AdamW",
            "patience": 4,
            "degrees": 12.0,
            "hsv_s": 0.7,
            "mosaic": mosaic_prob,
            "fraction": train_fraction,
            "workers": cpu_workers,
        },
        {
            "name": "exp4_yolo11s_416_adamw",
            "weights": "yolo11s.pt",
            "imgsz": 416,
            "batch": s_batch,
            "epochs": ablation_epochs,
            "lr0": 0.0015,
            "optimizer": "AdamW",
            "patience": 4,
            "degrees": 12.0,
            "hsv_s": 0.7,
            "mosaic": mosaic_prob,
            "fraction": train_fraction,
            "workers": cpu_workers,
        },
    ]

    exp_summaries = []
    for cfg in experiments:
        exp_summaries.append(run_single_experiment(cfg))

    # Select best model strictly on validation mAP@50-95 (never on test!)
    best_exp = max(exp_summaries, key=lambda r: (r["val_map50_95"], r["val_map50"]))
    best_src = ROOT / best_exp["best_weights"]
    final_best_pt = MODELS_PLATE_DIR / "best.pt"
    shutil.copy2(best_src, final_best_pt)
    print(f"\n=== Selected Best Model (strictly by VAL mAP@50-95): {best_exp['experiment_name']} -> {final_best_pt} ===")

    # Evaluate final selected model on:
    # 1. Untouched IURS Clean Test Split (336 unseen sources)
    best_imgsz = best_exp["config"]["imgsz"]
    final_det = PlateDetector(model_path=final_best_pt, imgsz=best_imgsz)

    is_gpu = torch.cuda.is_available()
    eval_batch = 16 if is_gpu else 4
    iurs_test_eval = final_det.evaluate(
        data_yaml=IURS_YAML,
        split="test",
        imgsz=best_imgsz,
        batch=eval_batch,
        plots=True,
        save_dir=ROOT / "results" / "metrics" / "iurs_test_eval",
    )
    print(
        f"  Untouched IURS Test: P={iurs_test_eval['precision']:.4f}, R={iurs_test_eval['recall']:.4f}, "
        f"mAP@50={iurs_test_eval['map50']:.4f}, mAP@50-95={iurs_test_eval['map50_95']:.4f}"
    )

    # 2. Untouched External Cross-Domain DataCluster High-Res RGB Benchmark (47 images, 52 plates)
    dc_test_eval = final_det.evaluate(
        data_yaml=DATACLUSTER_YAML,
        split="test",
        imgsz=best_imgsz,
        batch=min(8, eval_batch),
        plots=True,
        save_dir=ROOT / "results" / "metrics" / "datacluster_test_eval",
    )
    print(
        f"  External DataCluster RGB Test: P={dc_test_eval['precision']:.4f}, R={dc_test_eval['recall']:.4f}, "
        f"mAP@50={dc_test_eval['map50']:.4f}, mAP@50-95={dc_test_eval['map50_95']:.4f}"
    )

    report = {
        "selection_criterion": "val_map50_95 (test sets strictly untouched until final model selection)",
        "experiments": exp_summaries,
        "selected_experiment": best_exp["experiment_name"],
        "final_weights_path": str(final_best_pt.relative_to(ROOT)),
        "untouched_iurs_test_evaluation": iurs_test_eval,
        "external_datacluster_rgb_evaluation": dc_test_eval,
    }
    (METRICS_DIR / "plate_detector_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved plate detector evaluation report to results/metrics/plate_detector_eval.json")


if __name__ == "__main__":
    main()
