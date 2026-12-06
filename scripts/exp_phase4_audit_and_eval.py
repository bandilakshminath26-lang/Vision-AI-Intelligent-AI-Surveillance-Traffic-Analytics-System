"""Phase 4 Audit & Baseline Evaluation: separate IURS val/test vs DataCluster external error analysis.

Preserves all existing production weights and presets; evaluates candidates in isolated workers or
clean sequential calls while recording Precision, Recall, mAP@50, mAP@50-95, TP/FP/FN @ conf=0.25,
latency (mean/P95), FPS, Peak RSS, condition-level breakdown, and real TP/FP/FN visual montages.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.object_detector import load_image_bgr  # noqa: E402
from src.object_tracker import compute_iou  # noqa: E402
from src.plate_detector import PlateDetector  # noqa: E402


IURS_ROOT = ROOT / "datasets" / "indian_number_plates" / "iurs_clean"
IURS_YAML = IURS_ROOT / "data.yaml"
DC_ROOT = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval"
DC_YAML = DC_ROOT / "data.yaml"
METRICS_DIR = ROOT / "results" / "metrics"
PLOTS_DIR = ROOT / "results" / "plots"
MODELS_PLATE_DIR = ROOT / "models" / "number_plate"
EXPS_DIR = MODELS_PLATE_DIR / "experiments"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> Tuple[float, float]:
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    hproc = ctypes.windll.kernel32.GetCurrentProcess()
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(hproc), ctypes.byref(pmc), pmc.cb):
        return 0.0, 0.0
    return round(pmc.WorkingSetSize / (1024 * 1024), 1), round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def _dir_or_file_size_mb(p: Path) -> float:
    if p.is_file():
        return round(p.stat().st_size / (1024 * 1024), 2)
    if p.is_dir():
        total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return round(total / (1024 * 1024), 2)
    return 0.0


def _load_yolo_gt_boxes(lbl_path: Path, img_w: int, img_h: int) -> List[Tuple[float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes: List[Tuple[float, float, float, float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, nw, nh = map(float, parts[1:5])
        x1 = max(0.0, (cx - nw * 0.5) * img_w)
        y1 = max(0.0, (cy - nh * 0.5) * img_h)
        x2 = min(float(img_w), (cx + nw * 0.5) * img_w)
        y2 = min(float(img_h), (cy + nh * 0.5) * img_h)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def _match_predictions(
    preds: List[Tuple[Tuple[float, float, float, float], float]],
    gts: List[Tuple[float, float, float, float]],
    iou_thresh: float = 0.50,
) -> Tuple[List[int], List[int], List[int], Dict[int, Tuple[float, float]]]:
    """Greedy confidence-ordered 1-to-1 matching between predictions and GT boxes.

    Returns (matched_gt_indices, fp_pred_indices, fn_gt_indices, gt_best_iou_conf).
    """
    preds_sorted = sorted(enumerate(preds), key=lambda x: x[1][1], reverse=True)
    matched_gts: set[int] = set()
    fp_preds: List[int] = []
    gt_best: Dict[int, Tuple[float, float]] = {gi: (0.0, 0.0) for gi in range(len(gts))}

    for gi, gt_box in enumerate(gts):
        best_iou = 0.0
        best_conf = 0.0
        for p_box, p_conf in preds:
            v = compute_iou(p_box, gt_box)
            if v > best_iou or (abs(v - best_iou) < 1e-6 and p_conf > best_conf):
                best_iou = v
                best_conf = p_conf
        gt_best[gi] = (round(best_iou, 4), round(best_conf, 4))

    for orig_pi, (p_box, _) in preds_sorted:
        best_gi = -1
        best_iou = 0.0
        for gi, gt_box in enumerate(gts):
            if gi in matched_gts:
                continue
            v = compute_iou(p_box, gt_box)
            if v >= iou_thresh and v > best_iou:
                best_iou = v
                best_gi = gi
        if best_gi >= 0:
            matched_gts.add(best_gi)
        else:
            fp_preds.append(orig_pi)

    fn_gts = [gi for gi in range(len(gts)) if gi not in matched_gts]
    return sorted(matched_gts), fp_preds, fn_gts, gt_best


def evaluate_operational_counts(
    det: PlateDetector,
    img_dir: Path,
    lbl_dir: Path,
    imgsz: int,
    conf: float = 0.25,
    iou: float = 0.45,
) -> Dict[str, Any]:
    """Evaluate exact TP/FP/FN counts, precision, recall, and per-image latency."""
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}])
    tp_total = 0
    fp_total = 0
    fn_total = 0
    lats: List[float] = []
    det.warmup(imgsz=imgsz)

    for ip in imgs:
        im = load_image_bgr(ip)
        h, w = im.shape[:2]
        gts = _load_yolo_gt_boxes(lbl_dir / f"{ip.stem}.txt", w, h)
        t0 = time.perf_counter()
        plates = det.detect(im, conf=conf, iou=iou, imgsz=imgsz, include_crops=False)
        lats.append((time.perf_counter() - t0) * 1000.0)
        preds = [(p.bbox_xyxy, p.confidence) for p in plates]
        matched, fps, fns, _ = _match_predictions(preds, gts, iou_thresh=0.50)
        tp_total += len(matched)
        fp_total += len(fps)
        fn_total += len(fns)

    prec = tp_total / max(1, tp_total + fp_total)
    rec = tp_total / max(1, tp_total + fn_total)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    mean_ms = float(np.mean(lats)) if lats else 0.0
    p95_ms = float(np.percentile(lats, 95)) if lats else 0.0
    return {
        "images": len(imgs),
        "gt_boxes": tp_total + fn_total,
        "conf": conf,
        "iou_nms": iou,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
    }


def worker_eval(
    model_path: str,
    model_tag: str,
    runtime_label: str,
    imgsz: int,
    conf: float,
    split_mode: str,
) -> Dict[str, Any]:
    torch.set_num_threads(6)
    p = Path(model_path)
    det = PlateDetector(model_path=p, imgsz=imgsz, conf_threshold=conf)
    batch = 1 if det._is_static_batch else (16 if torch.cuda.is_available() else 4)
    val_rect = False if det._is_static_batch else True

    def _run_val(data_yaml: Path, split: str) -> Dict[str, Any]:
        metrics = det.model.val(
            data=str(data_yaml),
            split=split,
            imgsz=imgsz,
            batch=batch,
            rect=val_rect,
            device=det.device,
            plots=False,
            verbose=False,
        )
        box = metrics.box
        return {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "speed_ms": {k: float(v) for k, v in metrics.speed.items()},
        }

    result: Dict[str, Any] = {
        "model_tag": model_tag,
        "runtime": runtime_label,
        "weights": str(p.relative_to(ROOT)) if ROOT in p.parents or p == ROOT else str(p),
        "size_mb": _dir_or_file_size_mb(p),
        "imgsz": imgsz,
        "eval_conf": conf,
    }

    if split_mode in ("all", "iurs_val"):
        val_m = _run_val(IURS_YAML, "val")
        op_val = evaluate_operational_counts(
            det, IURS_ROOT / "images" / "val", IURS_ROOT / "labels" / "val", imgsz=imgsz, conf=conf
        )
        result["iurs_val"] = {
            "images": 503,
            "precision_pr": round(val_m["precision"], 4),
            "recall_pr": round(val_m["recall"], 4),
            "map50": round(val_m["map50"], 4),
            "map50_95": round(val_m["map50_95"], 4),
            "val_speed_ms": {k: round(v, 2) for k, v in val_m["speed_ms"].items()},
            "operational": op_val,
        }
    if split_mode in ("all", "iurs_test"):
        test_m = _run_val(IURS_YAML, "test")
        op = evaluate_operational_counts(
            det, IURS_ROOT / "images" / "test", IURS_ROOT / "labels" / "test", imgsz=imgsz, conf=conf
        )
        result["iurs_test"] = {
            "images": 335,
            "precision_pr": round(test_m["precision"], 4),
            "recall_pr": round(test_m["recall"], 4),
            "map50": round(test_m["map50"], 4),
            "map50_95": round(test_m["map50_95"], 4),
            "operational": op,
        }
    if split_mode in ("all", "datacluster"):
        dc_m = _run_val(DC_YAML, "test")
        op_dc = evaluate_operational_counts(
            det, DC_ROOT / "images" / "test", DC_ROOT / "labels" / "test", imgsz=imgsz, conf=conf
        )
        result["datacluster_test"] = {
            "images": 47,
            "precision_pr": round(dc_m["precision"], 4),
            "recall_pr": round(dc_m["recall"], 4),
            "map50": round(dc_m["map50"], 4),
            "map50_95": round(dc_m["map50_95"], 4),
            "operational": op_dc,
        }

    rss, peak = get_rss_mb()
    result["rss_mb"] = rss
    result["peak_rss_mb"] = peak
    return result


def analyze_datacluster_root_causes(
    prod_pt: Path,
    nano_pt: Path,
) -> Dict[str, Any]:
    """Deep per-box and per-condition analysis across all 47 DataCluster images (52 GT plates)."""
    torch.set_num_threads(6)
    det_prod = PlateDetector(model_path=prod_pt, imgsz=416, conf_threshold=0.25)
    det_nano = PlateDetector(model_path=nano_pt, imgsz=416, conf_threshold=0.25)

    img_dir = DC_ROOT / "images" / "test"
    lbl_dir = DC_ROOT / "labels" / "test"
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    per_box_rows: List[Dict[str, Any]] = []
    fp_examples: List[Dict[str, Any]] = []
    tp_examples: List[Dict[str, Any]] = []
    fn_examples: List[Dict[str, Any]] = []

    for ip in imgs:
        im = load_image_bgr(ip)
        h, w = im.shape[:2]
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        img_lum = float(np.mean(gray))
        img_blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        subset = "ocr_labeled" if ip.stem.startswith("Datacluster") else "detection_only"
        orientation = "portrait" if h > w else "landscape"

        gts = _load_yolo_gt_boxes(lbl_dir / f"{ip.stem}.txt", w, h)

        # Evaluate production model at @416 conf=0.25, @416 low-conf=0.05, @640 conf=0.25, @960 conf=0.25
        p416_25 = [(p.bbox_xyxy, p.confidence) for p in det_prod.detect(im, conf=0.25, imgsz=416, include_crops=False)]
        p416_05 = [(p.bbox_xyxy, p.confidence) for p in det_prod.detect(im, conf=0.05, imgsz=416, include_crops=False)]
        p640_25 = [(p.bbox_xyxy, p.confidence) for p in det_prod.detect(im, conf=0.25, imgsz=640, include_crops=False)]
        p960_25 = [(p.bbox_xyxy, p.confidence) for p in det_prod.detect(im, conf=0.25, imgsz=960, include_crops=False)]
        pnano_25 = [(p.bbox_xyxy, p.confidence) for p in det_nano.detect(im, conf=0.25, imgsz=640, include_crops=False)]

        m416, fps416, fns416, best416 = _match_predictions(p416_25, gts, 0.50)
        _, _, _, best416_low = _match_predictions(p416_05, gts, 0.50)
        m640, _, _, best640 = _match_predictions(p640_25, gts, 0.50)
        m960, _, _, best960 = _match_predictions(p960_25, gts, 0.50)
        mnano, _, _, _ = _match_predictions(pnano_25, gts, 0.50)

        for fi in fps416:
            fp_box, fp_conf = p416_25[fi]
            fp_examples.append({
                "file": ip.name,
                "bbox": [round(v, 1) for v in fp_box],
                "conf": round(fp_conf, 4),
            })

        for gi, gbox in enumerate(gts):
            x1, y1, x2, y2 = gbox
            pw, ph = x2 - x1, y2 - y1
            rel_area = (pw * ph) / float(w * h)
            ar = pw / max(1.0, ph)
            scaled416_w = pw * (416.0 / max(w, h))
            scaled416_h = ph * (416.0 / max(w, h))

            roi = gray[int(y1):int(y2), int(x1):int(x2)]
            plate_blur = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size > 0 else 0.0
            plate_lum = float(np.mean(roi)) if roi.size > 0 else img_lum

            scale_bucket = (
                "tiny_lt_0.005" if rel_area < 0.005
                else "small_0.005_0.02" if rel_area < 0.02
                else "medium_0.02_0.10" if rel_area < 0.10
                else "closeup_ge_0.10"
            )
            lighting_bucket = "low_light" if img_lum < 75.0 else "daylight"
            blur_bucket = "blurry" if img_blur < 60.0 or plate_blur < 80.0 else "sharp"
            ar_bucket = "two_line_lt_1.6" if ar < 1.6 else "wide_gt_3.2" if ar > 3.2 else "standard_rect"

            hit416 = gi in m416
            hit640 = gi in m640
            hit960 = gi in m960
            hit_nano = gi in mnano
            low_iou, low_conf = best416_low[gi]

            if hit416:
                miss_reason = "TP_detected_416"
            elif low_conf >= 0.05 and low_iou >= 0.50:
                miss_reason = "low_confidence_below_0.25"
            elif hit640 or hit960:
                miss_reason = "scale_resolution_loss_at_416"
            elif hit_nano:
                miss_reason = "conservative_head_undertrained_yolo26s"
            elif scale_bucket == "tiny_lt_0.005":
                miss_reason = "extreme_tiny_distant_plate"
            elif ar < 1.6:
                miss_reason = "skewed_or_two_line_format"
            elif scale_bucket == "closeup_ge_0.10":
                miss_reason = "extreme_closeup_scale_mismatch"
            else:
                miss_reason = "domain_appearance_or_blur"

            row = {
                "file": ip.name,
                "gt_idx": gi,
                "img_wh": [w, h],
                "subset": subset,
                "orientation": orientation,
                "plate_wh": [round(pw, 1), round(ph, 1)],
                "scaled416_wh": [round(scaled416_w, 1), round(scaled416_h, 1)],
                "rel_area": round(rel_area, 6),
                "aspect_ratio": round(ar, 2),
                "img_lum": round(img_lum, 1),
                "img_blur": round(img_blur, 1),
                "plate_blur": round(plate_blur, 1),
                "scale_bucket": scale_bucket,
                "lighting_bucket": lighting_bucket,
                "blur_bucket": blur_bucket,
                "ar_bucket": ar_bucket,
                "hit_prod_416": hit416,
                "hit_prod_640": hit640,
                "hit_prod_960": hit960,
                "hit_nano_640": hit_nano,
                "lowconf05_iou": low_iou,
                "lowconf05_conf": low_conf,
                "miss_reason": miss_reason,
                "gt_bbox": [round(v, 1) for v in gbox],
            }
            per_box_rows.append(row)
            if hit416:
                tp_examples.append(row)
            else:
                fn_examples.append(row)

    def _bucket_summary(key: str) -> Dict[str, Dict[str, Any]]:
        buckets: Dict[str, Dict[str, Any]] = {}
        for r in per_box_rows:
            val = str(r[key])
            b = buckets.setdefault(val, {"total": 0, "tp_416": 0, "tp_640": 0, "tp_960": 0})
            b["total"] += 1
            b["tp_416"] += int(r["hit_prod_416"])
            b["tp_640"] += int(r["hit_prod_640"])
            b["tp_960"] += int(r["hit_prod_960"])
        for val, b in buckets.items():
            b["recall_416"] = round(b["tp_416"] / max(1, b["total"]), 4)
            b["recall_640"] = round(b["tp_640"] / max(1, b["total"]), 4)
            b["recall_960"] = round(b["tp_960"] / max(1, b["total"]), 4)
        return buckets

    miss_reasons: Dict[str, int] = {}
    for r in fn_examples:
        miss_reasons[r["miss_reason"]] = miss_reasons.get(r["miss_reason"], 0) + 1

    # Generate visual montage PNG with real TP, FP, FN samples from DataCluster
    _render_tp_fp_fn_montage(
        img_dir=img_dir,
        tp_rows=tp_examples[:4],
        fn_rows=sorted(fn_examples, key=lambda x: x["rel_area"])[:4],
        fp_rows=fp_examples[:4],
        det_prod=det_prod,
        out_path=PLOTS_DIR / "11_phase4_baseline_tp_fp_fn_examples.png",
    )

    return {
        "total_images": len(imgs),
        "total_gt_boxes": len(per_box_rows),
        "tp_at_416_conf025": len(tp_examples),
        "fn_at_416_conf025": len(fn_examples),
        "fp_at_416_conf025": len(fp_examples),
        "fp_details": fp_examples,
        "recall_at_416_conf025": round(len(tp_examples) / max(1, len(per_box_rows)), 4),
        "recall_at_640_conf025": round(sum(r["hit_prod_640"] for r in per_box_rows) / max(1, len(per_box_rows)), 4),
        "recall_at_960_conf025": round(sum(r["hit_prod_960"] for r in per_box_rows) / max(1, len(per_box_rows)), 4),
        "recall_yolo26n_640_conf025": round(sum(r["hit_nano_640"] for r in per_box_rows) / max(1, len(per_box_rows)), 4),
        "miss_reason_breakdown": miss_reasons,
        "by_scale": _bucket_summary("scale_bucket"),
        "by_lighting": _bucket_summary("lighting_bucket"),
        "by_blur": _bucket_summary("blur_bucket"),
        "by_aspect_ratio": _bucket_summary("ar_bucket"),
        "by_subset": _bucket_summary("subset"),
        "by_orientation": _bucket_summary("orientation"),
        "per_box": per_box_rows,
    }


def _render_tp_fp_fn_montage(
    img_dir: Path,
    tp_rows: List[Dict[str, Any]],
    fn_rows: List[Dict[str, Any]],
    fp_rows: List[Dict[str, Any]],
    det_prod: PlateDetector,
    out_path: Path,
) -> None:
    """Create a factual 3-row visual inspection grid showing real DataCluster TP, FN, and FP examples."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 360, 260
    rows_spec = [
        ("TRUE POSITIVES (prod best.pt @416, conf>=0.25)", tp_rows, (34, 197, 94)),
        ("FALSE NEGATIVES (missed plates @416; dashed=GT)", fn_rows, (68, 68, 239)),
        ("FALSE POSITIVES (or all-missed if 0 FPs @conf>=0.25)", fp_rows, (11, 158, 245)),
    ]
    canvas = np.full((len(rows_spec) * (cell_h + 44) + 20, 4 * cell_w + 30, 3), 18, dtype=np.uint8)
    for r_i, (title, items, color) in enumerate(rows_spec):
        y0 = r_i * (cell_h + 44) + 12
        cv2.putText(canvas, title, (14, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        for c_i in range(4):
            x0 = 14 + c_i * (cell_w + 4)
            yc = y0 + 32
            if c_i >= len(items):
                cv2.rectangle(canvas, (x0, yc), (x0 + cell_w - 6, yc + cell_h - 6), (40, 48, 62), 1)
                cv2.putText(canvas, "No sample in category", (x0 + 60, yc + cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (148, 163, 184), 1, cv2.LINE_AA)
                continue
            item = items[c_i]
            im = load_image_bgr(img_dir / item["file"]).copy()
            ih, iw = im.shape[:2]
            bx1, by1, bx2, by2 = item.get("gt_bbox", item.get("bbox"))
            # Crop a contextual region around box so small plates are readable
            bw, bh = max(20.0, bx2 - bx1), max(20.0, by2 - by1)
            pad_w, pad_h = max(bw * 1.8, iw * 0.22), max(bh * 2.2, ih * 0.22)
            cx1 = max(0, int((bx1 + bx2) * 0.5 - pad_w))
            cy1 = max(0, int((by1 + by2) * 0.5 - pad_h))
            cx2 = min(iw, int((bx1 + bx2) * 0.5 + pad_w))
            cy2 = min(ih, int((by1 + by2) * 0.5 + pad_h))
            crop = im[cy1:cy2, cx1:cx2]
            ch, cw = crop.shape[:2]
            sx, sy = (cell_w - 8) / max(1, cw), (cell_h - 32) / max(1, ch)
            resized = cv2.resize(crop, (cell_w - 8, cell_h - 32), interpolation=cv2.INTER_AREA)
            rx1 = int((bx1 - cx1) * sx)
            ry1 = int((by1 - cy1) * sy)
            rx2 = int((bx2 - cx1) * sx)
            ry2 = int((by2 - cy1) * sy)
            cv2.rectangle(resized, (rx1, ry1), (rx2, ry2), color, 2)
            canvas[yc:yc + cell_h - 32, x0:x0 + cell_w - 8] = resized
            if "miss_reason" in item:
                cap = f"{item['file'][:16]} | rel={item['rel_area']:.4f} | {item['miss_reason'][:18]}"
            else:
                cap = f"{item['file'][:18]} | conf={item.get('conf', 0):.2f}"
            cv2.putText(canvas, cap, (x0 + 4, yc + cell_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (226, 232, 240), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def _spawn_eval(model_path: Path, model_tag: str, runtime_label: str, imgsz: int, conf: float, split_mode: str) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-eval",
        str(model_path),
        "--tag",
        model_tag,
        "--runtime",
        runtime_label,
        "--imgsz",
        str(imgsz),
        "--conf",
        str(conf),
        "--split-mode",
        split_mode,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Eval failed for {model_tag}:\n{res.stderr}\n{res.stdout}")
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("WORKER_JSON="):
            return json.loads(line[len("WORKER_JSON="):])
    raise RuntimeError(f"Missing WORKER_JSON for {model_tag}:\n{res.stdout}\n{res.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-eval", default=None)
    parser.add_argument("--tag", default="model")
    parser.add_argument("--runtime", default="PyTorch FP32 CPU")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--split-mode", choices=["all", "iurs_val", "iurs_test", "datacluster"], default="all")
    args = parser.parse_args()

    if args.worker_eval is not None:
        out = worker_eval(args.worker_eval, args.tag, args.runtime, args.imgsz, args.conf, args.split_mode)
        print("WORKER_JSON=" + json.dumps(out))
        return

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    prod_pt = MODELS_PLATE_DIR / "best.pt"
    ov_dir = MODELS_PLATE_DIR / "best_416_openvino_model"
    onnx_path = MODELS_PLATE_DIR / "best_416.onnx"
    exp5_pt = EXPS_DIR / "exp5_yolo26n_416_sgd" / "weights" / "best.pt"
    exp1_pt = EXPS_DIR / "exp1_yolo11n_416_sgd" / "weights" / "best.pt"

    print("[1/2] Reproducing baseline evaluations in isolated subprocesses...", flush=True)
    eval_jobs = [
        (prod_pt, "prod_yolo26s_416", "PyTorch FP32 CPU", 416, 0.25, "all"),
        (exp5_pt, "exp5_yolo26n_416", "PyTorch FP32 CPU", 416, 0.25, "all"),
        (exp1_pt, "exp1_yolo11n_416", "PyTorch FP32 CPU", 416, 0.25, "all"),
        (ov_dir, "prod_yolo26s_ov416", "OpenVINO FP32 CPU", 416, 0.25, "datacluster"),
        (onnx_path, "prod_yolo26s_onnx416", "ONNX Runtime CPU", 416, 0.25, "datacluster"),
    ]
    baseline_rows = []
    for mp, tag, rt, sz, cf, sm in eval_jobs:
        if not mp.exists():
            continue
        print(f"  Running {tag} ({rt} @ {sz}px, split={sm})...", flush=True)
        row = _spawn_eval(mp, tag, rt, sz, cf, sm)
        baseline_rows.append(row)
        print(f"    -> Done peak_rss={row['peak_rss_mb']} MB", flush=True)

    print("[2/2] Deep root-cause error audit on external DataCluster (47 images, 52 plates)...", flush=True)
    dc_audit = analyze_datacluster_root_causes(prod_pt=prod_pt, nano_pt=exp5_pt)

    out_payload = {
        "baselines": baseline_rows,
        "datacluster_error_audit": dc_audit,
        "tp_fp_fn_montage_path": str((PLOTS_DIR / "11_phase4_baseline_tp_fp_fn_examples.png").relative_to(ROOT)),
    }
    out_file = METRICS_DIR / "phase4_baseline_and_error_audit.json"
    out_file.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved Phase 4 baseline & root-cause audit -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
