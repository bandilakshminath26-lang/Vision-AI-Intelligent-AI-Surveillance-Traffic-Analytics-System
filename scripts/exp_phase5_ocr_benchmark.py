"""Phase 5: Benchmark & stress-test OCR configurations across 25 DataCluster Indian GT plates."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ocr_engine import NumberPlateOCR, compute_cer, levenshtein_distance  # noqa: E402


DATACLUSTER_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval"
METRICS_DIR = ROOT / "results" / "metrics"


def _apply_low_light(img: np.ndarray) -> np.ndarray:
    norm = img.astype(np.float32) / 255.0
    dark = np.power(norm, 2.15) * 0.52
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.015, size=dark.shape).astype(np.float32)
    return np.clip((dark + noise) * 255.0, 0, 255).astype(np.uint8)


def _apply_motion_blur(img: np.ndarray) -> np.ndarray:
    kernel = np.zeros((5, 5), dtype=np.float32)
    kernel[2, :] = 1.0 / 5.0
    return cv2.filter2D(img, -1, kernel)


def _eval_engine(name: str, engine: NumberPlateOCR, gt_records: List[dict], transform_fn=None) -> dict:
    engine.warmup()

    per_plate = []
    total_chars = 0
    total_edits = 0
    exact_matches = 0
    small_total = 0
    small_exact = 0
    small_chars = 0
    small_edits = 0
    latencies = []
    status_counts = {"Confirmed": 0, "Uncertain": 0, "Unreadable": 0}
    blur_scores = []

    for rec in gt_records:
        crop_bgr = cv2.imread(str(ROOT / rec["padded_crop_file"]))
        if transform_fn is not None:
            crop_bgr = transform_fn(crop_bgr)
        gt_txt = rec["ground_truth_text"].strip().upper()

        t0 = time.perf_counter()
        res = engine.recognize(crop_bgr)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        blur_scores.append(float(res.blur_score))
        status_counts[res.recognition_status] = status_counts.get(res.recognition_status, 0) + 1

        pred = res.text if res.text else ""
        edits = levenshtein_distance(gt_txt, pred)
        cer = compute_cer(gt_txt, pred)
        exact = pred == gt_txt
        is_small = rec["crop_height"] < 60 or rec["crop_width"] < 140

        total_chars += len(gt_txt)
        total_edits += edits
        if exact:
            exact_matches += 1
        if is_small:
            small_total += 1
            small_chars += len(gt_txt)
            small_edits += edits
            if exact:
                small_exact += 1

        per_plate.append(
            {
                "source_xml": rec["source_xml"],
                "crop_wh": [rec["crop_width"], rec["crop_height"]],
                "blur_score": round(float(res.blur_score), 2),
                "ground_truth": gt_txt,
                "predicted": pred,
                "raw_ocr": res.raw_text,
                "confidence": round(res.confidence, 4),
                "recognition_status": res.recognition_status,
                "exact_match": exact,
                "cer": round(cer, 4),
                "latency_ms": round(lat_ms, 2),
                "steps": res.preprocessing_applied,
            }
        )

    overall_cer = total_edits / max(total_chars, 1)
    small_cer = small_edits / max(small_chars, 1)
    summary = {
        "mode_name": name,
        "total_plates": len(gt_records),
        "exact_matches": exact_matches,
        "exact_accuracy": round(exact_matches / max(len(gt_records), 1), 4),
        "character_error_rate": round(overall_cer, 4),
        "character_accuracy": round(max(0.0, 1.0 - overall_cer), 4),
        "small_plates_total": small_total,
        "small_plate_exact_matches": small_exact,
        "small_plate_exact_accuracy": round(small_exact / max(small_total, 1), 4),
        "small_plate_cer": round(small_cer, 4),
        "status_counts": status_counts,
        "min_blur_score": round(float(min(blur_scores)), 2) if blur_scores else 0.0,
        "median_blur_score": round(float(np.median(blur_scores)), 2) if blur_scores else 0.0,
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(np.median(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "per_plate": per_plate,
    }
    print(
        f"  [{name}] Exact={exact_matches}/{len(gt_records)} ({summary['exact_accuracy']*100:.1f}%), "
        f"CharAcc={summary['character_accuracy']*100:.1f}%, CER={overall_cer:.4f}, "
        f"Mean={summary['mean_latency_ms']} ms (P50={summary['p50_latency_ms']} ms), Status={status_counts}",
        flush=True,
    )
    return summary


def main() -> None:
    import gc

    gt_records = json.loads((DATACLUSTER_DIR / "ocr_ground_truth.json").read_text(encoding="utf-8"))

    engine_factories = [
        (
            "baseline_raw_ppocrv4",
            lambda: NumberPlateOCR(
                enable_enhancement=False,
                enable_deskew=False,
                target_min_height=0,
                max_plate_height=0,
                fast_mode=False,
                use_cls=True,
                det_limit_side_len=736,
                det_limit_type="min",
                intra_op_threads=-1,
                min_confidence=0.35,
            ),
        ),
        (
            "dual_pass_enhanced_accuracy",
            lambda: NumberPlateOCR(
                enable_enhancement=True,
                enable_deskew=True,
                target_min_height=112,
                max_plate_height=200,
                fast_mode=False,
                use_cls=True,
                det_limit_side_len=384,
                det_limit_type="max",
                intra_op_threads=4,
                min_confidence=0.40,
            ),
        ),
        (
            "fast_early_exit_balanced",
            lambda: NumberPlateOCR(
                enable_enhancement=True,
                enable_deskew=True,
                target_min_height=112,
                max_plate_height=180,
                fast_mode=True,
                early_exit_conf=0.86,
                use_cls=False,
                det_limit_side_len=320,
                det_limit_type="max",
                intra_op_threads=4,
                min_confidence=0.40,
            ),
        ),
        (
            "ctc_direct_rec_realtime",
            lambda: NumberPlateOCR(
                enable_enhancement=True,
                enable_deskew=False,
                target_min_height=96,
                max_plate_height=160,
                fast_mode=True,
                direct_rec_only=True,
                use_cls=False,
                intra_op_threads=4,
                min_confidence=0.35,
            ),
        ),
    ]

    print("=== Phase 5 OCR Clean Benchmark (25 DataCluster Ground-Truth Plates) ===", flush=True)
    clean_runs: Dict[str, dict] = {}
    for cfg_name, factory in engine_factories:
        eng = factory()
        clean_runs[cfg_name] = _eval_engine(cfg_name, eng, gt_records)
        del eng
        gc.collect()

    print("\n=== Phase 5 OCR Stress Evaluation (Low-Light & Motion Blur on 25 Plates) ===", flush=True)
    fast_eng = engine_factories[2][1]()
    stress_runs = {
        "fast_early_exit_low_light": _eval_engine("fast_early_exit_low_light", fast_eng, gt_records, _apply_low_light),
        "fast_early_exit_motion_blur": _eval_engine("fast_early_exit_motion_blur", fast_eng, gt_records, _apply_motion_blur),
    }
    del fast_eng
    gc.collect()

    acc_eng = engine_factories[1][1]()
    stress_runs["dual_pass_enhanced_low_light"] = _eval_engine(
        "dual_pass_enhanced_low_light", acc_eng, gt_records, _apply_low_light
    )
    stress_runs["dual_pass_enhanced_motion_blur"] = _eval_engine(
        "dual_pass_enhanced_motion_blur", acc_eng, gt_records, _apply_motion_blur
    )
    del acc_eng
    gc.collect()

    report = {
        "dataset": "DataCluster Labs Indian Number Plates OCR GT (25 crops)",
        "clean_benchmark": clean_runs,
        "stress_benchmark": stress_runs,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METRICS_DIR / "ocr_phase5_eval.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 5 OCR benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
