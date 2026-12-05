"""Phase 4: Train/evaluate YOLO26 plate candidates vs YOLO11/YOLOv8, export OpenVINO/ONNX, and run stress evals."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.plate_detector import PlateDetector  # noqa: E402


IURS_ROOT = ROOT / "datasets" / "indian_number_plates" / "iurs_clean"
IURS_YAML = IURS_ROOT / "data.yaml"
DC_ROOT = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval"
DC_YAML = DC_ROOT / "data.yaml"

RUNS_DIR = ROOT / "models" / "number_plate" / "experiments"
MODELS_PLATE_DIR = ROOT / "models" / "number_plate"
MODELS_OBJ_DIR = ROOT / "models" / "object_detection"
METRICS_DIR = ROOT / "results" / "metrics"
PREV_EVAL_JSON = METRICS_DIR / "plate_detector_eval.json"


def _set_cpu_threads() -> None:
    if not torch.cuda.is_available():
        torch.set_num_threads(6)
        os.environ.setdefault("OMP_NUM_THREADS", "6")
        os.environ.setdefault("MKL_NUM_THREADS", "6")


def run_plate_experiment(cfg: dict) -> dict:
    run_name = cfg["name"]
    run_dir = RUNS_DIR / run_name
    ckpt_summary = run_dir / "exp_summary.json"
    if ckpt_summary.exists() and (run_dir / "weights" / "best.pt").exists():
        print(f"\n--- Plate Detector Experiment: {run_name} (resuming cached summary) ---")
        return json.loads(ckpt_summary.read_text(encoding="utf-8"))

    print(f"\n--- Plate Detector Experiment: {run_name} ---")
    print("  Config:", cfg)
    last_pt_existing = run_dir / "weights" / "last.pt"
    t0 = time.perf_counter()
    resumed = False
    if last_pt_existing.exists() and (run_dir / "results.csv").exists():
        print(f"  Resuming interrupted training from checkpoint: {last_pt_existing}")
        resumed = True
        YOLO(str(last_pt_existing)).train(resume=True)
    else:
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
            mosaic=cfg.get("mosaic", 0.0),
            fraction=cfg.get("fraction", 1.0),
            workers=cfg.get("workers", 0),
            seed=42,
        )
    elapsed_sec = time.perf_counter() - t0

    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    chosen_pt = best_pt if best_pt.exists() else last_pt

    history_df = pd.read_csv(results_csv)
    history_df.columns = [c.strip() for c in history_df.columns]
    history = history_df.to_dict(orient="records")
    if resumed and "time" in history_df.columns and len(history_df) > 0:
        elapsed_sec = float(history_df["time"].iloc[-1])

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

    train_img_count = len(list((IURS_ROOT / "images" / "train").glob("*")))
    summary = {
        "experiment_name": run_name,
        "execution_hardware": f"CUDA ({torch.cuda.get_device_name(0)})" if is_gpu else "CPU (6 threads optimal)",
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
    ckpt_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_plate_runtimes(best_pt: Path, imgsz: int = 416) -> dict:
    """Export best plate detector to ONNX and OpenVINO and benchmark PyTorch vs ONNX vs OpenVINO."""
    onnx_target = MODELS_PLATE_DIR / f"best_{imgsz}.onnx"
    ov_target = MODELS_PLATE_DIR / f"best_{imgsz}_openvino_model"

    # Export in a temp staging copy if needed so target paths stay clean
    stage_dir = METRICS_DIR / "_tmp_plate_export"
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_pt = stage_dir / best_pt.name
    shutil.copy2(best_pt, stage_pt)

    model = YOLO(str(stage_pt), task="detect")
    if not onnx_target.exists():
        exported_onnx = Path(model.export(format="onnx", imgsz=imgsz, simplify=True))
        shutil.copy2(exported_onnx, onnx_target)

    if not ov_target.exists():
        exported_ov = Path(model.export(format="openvino", imgsz=imgsz))
        shutil.copytree(exported_ov, ov_target)

    shutil.rmtree(stage_dir, ignore_errors=True)

    # Benchmark PyTorch vs ONNX vs OpenVINO on realistic vehicle ROI + full frame
    dc_imgs = sorted((DC_ROOT / "images" / "test").glob("*"))
    sample_img = cv2.imread(str(dc_imgs[0])) if dc_imgs else np.zeros((720, 960, 3), dtype=np.uint8)
    roi_sample = cv2.resize(sample_img, (260, 180))
    frame_sample = cv2.resize(sample_img, (960, 720))

    backends = [
        ("PyTorch FP32 (.pt)", best_pt),
        ("ONNX Runtime CPU (.onnx)", onnx_target),
        ("OpenVINO FP32 (CPU)", ov_target),
    ]
    bench_rows = []
    for label, w_path in backends:
        det = PlateDetector(model_path=w_path, imgsz=imgsz)
        det.warmup(imgsz=imgsz)

        roi_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            det.detect(roi_sample, imgsz=imgsz, include_crops=False)
            roi_times.append((time.perf_counter() - t0) * 1000.0)

        frame_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            det.detect(frame_sample, imgsz=imgsz, include_crops=False)
            frame_times.append((time.perf_counter() - t0) * 1000.0)

        bench_rows.append(
            {
                "runtime": label,
                "weights": str(w_path.relative_to(ROOT)),
                "roi_mean_ms": round(float(np.mean(roi_times)), 2),
                "roi_p50_ms": round(float(np.median(roi_times)), 2),
                "frame_mean_ms": round(float(np.mean(frame_times)), 2),
                "frame_fps": round(1000.0 / max(1e-6, float(np.mean(frame_times))), 2),
            }
        )
    return {
        "onnx_path": str(onnx_target.relative_to(ROOT)),
        "openvino_path": str(ov_target.relative_to(ROOT)),
        "runtime_benchmark": bench_rows,
    }


def _build_subset_yaml(
    subset_dir: Path,
    src_img_dir: Path,
    src_lbl_dir: Path,
    filter_fn=None,
    transform_fn=None,
) -> tuple[Path, int, int]:
    """Create a temporary YOLO test subset on disk for reproducible small-plate or stress eval."""
    if subset_dir.exists():
        shutil.rmtree(subset_dir, ignore_errors=True)
    img_out = subset_dir / "images" / "test"
    lbl_out = subset_dir / "labels" / "test"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    kept_imgs = 0
    kept_boxes = 0
    for lbl_file in sorted(src_lbl_dir.glob("*.txt")):
        lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        if filter_fn is not None:
            lines = filter_fn(lines)
            if not lines:
                continue

        # Find matching image
        img_file = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            cand = src_img_dir / f"{lbl_file.stem}{ext}"
            if cand.exists():
                img_file = cand
                break
        if img_file is None:
            continue

        if transform_fn is not None:
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            out_img = transform_fn(img)
            cv2.imwrite(str(img_out / f"{lbl_file.stem}.jpg"), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            shutil.copy2(img_file, img_out / img_file.name)

        (lbl_out / lbl_file.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        kept_imgs += 1
        kept_boxes += len(lines)

    yaml_path = subset_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {subset_dir}\ntrain: images/test\nval: images/test\ntest: images/test\nnc: 1\nnames:\n  0: number_plate\n",
        encoding="utf-8",
    )
    return yaml_path, kept_imgs, kept_boxes


def _apply_low_light(img: np.ndarray) -> np.ndarray:
    """Deterministic gamma darken + gain reduction + subtle sensor read noise."""
    norm = img.astype(np.float32) / 255.0
    dark = np.power(norm, 2.15) * 0.52
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.015, size=dark.shape).astype(np.float32)
    out = np.clip((dark + noise) * 255.0, 0, 255).astype(np.uint8)
    return out


def _apply_motion_blur(img: np.ndarray) -> np.ndarray:
    """Deterministic 7-px horizontal camera/vehicle motion blur."""
    kernel = np.zeros((7, 7), dtype=np.float32)
    kernel[3, :] = 1.0 / 7.0
    return cv2.filter2D(img, -1, kernel)


def run_stress_evaluations(best_pt: Path, imgsz: int = 416) -> dict:
    """Evaluate selected model across IURS test, small plates, DataCluster RGB, low light & blur."""
    det = PlateDetector(model_path=best_pt, imgsz=imgsz)
    batch = 16 if torch.cuda.is_available() else 4

    iurs_full = det.evaluate(IURS_YAML, split="test", imgsz=imgsz, batch=batch, plots=False)
    dc_full = det.evaluate(DC_YAML, split="test", imgsz=imgsz, batch=batch, plots=False)

    tmp_root = METRICS_DIR / "_tmp_stress_subsets"
    results = {
        "untouched_iurs_test": {
            "images": len(list((IURS_ROOT / "images" / "test").glob("*"))),
            "precision": round(iurs_full["precision"], 4),
            "recall": round(iurs_full["recall"], 4),
            "map50": round(iurs_full["map50"], 4),
            "map50_95": round(iurs_full["map50_95"], 4),
        },
        "external_datacluster_rgb": {
            "images": len(list((DC_ROOT / "images" / "test").glob("*"))),
            "precision": round(dc_full["precision"], 4),
            "recall": round(dc_full["recall"], 4),
            "map50": round(dc_full["map50"], 4),
            "map50_95": round(dc_full["map50_95"], 4),
        },
    }

    # 1. Small plate subset from IURS test (rel_area < 0.02)
    def _small_plate_filter(lines):
        kept = []
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 5 and float(parts[3]) * float(parts[4]) < 0.02:
                kept.append(ln)
        return kept

    small_yaml, sm_imgs, sm_boxes = _build_subset_yaml(
        tmp_root / "iurs_small",
        IURS_ROOT / "images" / "test",
        IURS_ROOT / "labels" / "test",
        filter_fn=_small_plate_filter,
    )
    sm_eval = det.evaluate(small_yaml, split="test", imgsz=imgsz, batch=batch, plots=False)
    results["iurs_small_plates_rel_area_lt_0.02"] = {
        "images": sm_imgs,
        "boxes": sm_boxes,
        "precision": round(sm_eval["precision"], 4),
        "recall": round(sm_eval["recall"], 4),
        "map50": round(sm_eval["map50"], 4),
        "map50_95": round(sm_eval["map50_95"], 4),
    }

    # 2. Low-light stress test on DataCluster real road images
    low_yaml, ll_imgs, ll_boxes = _build_subset_yaml(
        tmp_root / "dc_low_light",
        DC_ROOT / "images" / "test",
        DC_ROOT / "labels" / "test",
        transform_fn=_apply_low_light,
    )
    ll_eval = det.evaluate(low_yaml, split="test", imgsz=imgsz, batch=batch, plots=False)
    results["stress_low_light_datacluster"] = {
        "images": ll_imgs,
        "boxes": ll_boxes,
        "condition": "gamma=2.15, gain=0.52, sigma=0.015 Gaussian noise",
        "precision": round(ll_eval["precision"], 4),
        "recall": round(ll_eval["recall"], 4),
        "map50": round(ll_eval["map50"], 4),
        "map50_95": round(ll_eval["map50_95"], 4),
    }

    # 3. Motion-blur stress test on DataCluster real road images
    blur_yaml, bl_imgs, bl_boxes = _build_subset_yaml(
        tmp_root / "dc_motion_blur",
        DC_ROOT / "images" / "test",
        DC_ROOT / "labels" / "test",
        transform_fn=_apply_motion_blur,
    )
    bl_eval = det.evaluate(blur_yaml, split="test", imgsz=imgsz, batch=batch, plots=False)
    results["stress_motion_blur_datacluster"] = {
        "images": bl_imgs,
        "boxes": bl_boxes,
        "condition": "7px horizontal linear motion blur kernel",
        "precision": round(bl_eval["precision"], 4),
        "recall": round(bl_eval["recall"], 4),
        "map50": round(bl_eval["map50"], 4),
        "map50_95": round(bl_eval["map50_95"], 4),
    }

    shutil.rmtree(tmp_root, ignore_errors=True)
    return results


def main() -> None:
    _set_cpu_threads()
    is_gpu = torch.cuda.is_available()
    frac = 1.0 if is_gpu else 0.25
    epochs = 25 if is_gpu else 3
    mosaic = 0.7 if is_gpu else 0.0

    baseline_experiments = []
    if PREV_EVAL_JSON.exists():
        prev_data = json.loads(PREV_EVAL_JSON.read_text(encoding="utf-8"))
        baseline_experiments = prev_data.get("experiments", [])

    new_configs = [
        {
            "name": "exp5_yolo26n_416_sgd",
            "weights": str(MODELS_OBJ_DIR / "yolo26n.pt"),
            "imgsz": 416,
            "batch": 16 if is_gpu else 8,
            "epochs": epochs,
            "lr0": 0.01,
            "optimizer": "SGD",
            "patience": 6,
            "degrees": 10.0,
            "hsv_s": 0.7,
            "mosaic": mosaic,
            "fraction": frac,
            "workers": 2 if is_gpu else 0,
        },
        {
            "name": "exp6_yolo26s_416_sgd",
            "weights": str(MODELS_OBJ_DIR / "yolo26s.pt"),
            "imgsz": 416,
            "batch": 12 if is_gpu else 4,
            "epochs": epochs,
            "lr0": 0.01,
            "optimizer": "SGD",
            "patience": 6,
            "degrees": 10.0,
            "hsv_s": 0.7,
            "mosaic": mosaic,
            "fraction": frac,
            "workers": 2 if is_gpu else 0,
        },
    ]

    new_summaries = [run_plate_experiment(cfg) for cfg in new_configs]
    all_experiments = baseline_experiments + new_summaries

    best_exp = max(all_experiments, key=lambda x: x["val_map50_95"])
    winner_pt = ROOT / best_exp["best_weights"]
    final_best_pt = MODELS_PLATE_DIR / "best.pt"
    promoted = False
    if best_exp["experiment_name"] not in ("exp1_yolo11n_416_sgd",):
        shutil.copy2(winner_pt, final_best_pt)
        # Re-export runtime artifacts when winner changes
        for old_art in (MODELS_PLATE_DIR / "best_416.onnx", MODELS_PLATE_DIR / "best_416_openvino_model"):
            if old_art.is_dir():
                shutil.rmtree(old_art, ignore_errors=True)
            elif old_art.exists():
                old_art.unlink()
        promoted = True
    elif not final_best_pt.exists():
        shutil.copy2(winner_pt, final_best_pt)

    print(
        f"\n[Selection] Strict val_map50_95 winner: {best_exp['experiment_name']} "
        f"(val mAP@50-95={best_exp['val_map50_95']}, val mAP@50={best_exp['val_map50']}, promoted={promoted})"
    )

    export_info = export_plate_runtimes(final_best_pt, imgsz=416)
    stress_selected = run_stress_evaluations(final_best_pt, imgsz=416)

    # Also measure untouched IURS test + DataCluster on top YOLO26 candidate if different from winner, for honest table comparison
    best_yolo26_exp = max(new_summaries, key=lambda x: x["val_map50_95"])
    yolo26_test_comparison = None
    if best_yolo26_exp["experiment_name"] != best_exp["experiment_name"]:
        y26_pt = ROOT / best_yolo26_exp["best_weights"]
        det_y26 = PlateDetector(model_path=y26_pt, imgsz=416)
        b_sz = 16 if is_gpu else 4
        y26_iurs = det_y26.evaluate(IURS_YAML, split="test", imgsz=416, batch=b_sz, plots=False)
        y26_dc = det_y26.evaluate(DC_YAML, split="test", imgsz=416, batch=b_sz, plots=False)
        yolo26_test_comparison = {
            "experiment_name": best_yolo26_exp["experiment_name"],
            "iurs_test": {
                "precision": round(y26_iurs["precision"], 4),
                "recall": round(y26_iurs["recall"], 4),
                "map50": round(y26_iurs["map50"], 4),
                "map50_95": round(y26_iurs["map50_95"], 4),
            },
            "datacluster_test": {
                "precision": round(y26_dc["precision"], 4),
                "recall": round(y26_dc["recall"], 4),
                "map50": round(y26_dc["map50"], 4),
                "map50_95": round(y26_dc["map50_95"], 4),
            },
        }

    report = {
        "selection_criterion": "val_map50_95 (IURS val=503 images; test splits untouched during model selection)",
        "all_experiments": all_experiments,
        "selected_experiment": best_exp["experiment_name"],
        "promoted_new_weights": promoted,
        "final_weights_path": str(final_best_pt.relative_to(ROOT)),
        "runtime_exports_and_speed": export_info,
        "stress_and_test_evaluations": stress_selected,
        "top_yolo26_candidate_post_hoc_comparison": yolo26_test_comparison,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = METRICS_DIR / "plate_yolo26_eval.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 4 report -> {out_json}")


if __name__ == "__main__":
    main()
