"""Phase 3: General Object Detection Evaluation — Ultralytics YOLO11/YOLO26 vs Transformer RT-DETR.

Evaluates on the exact same COCO 2017 stratified validation set (datasets/coco/coco2017_val_stratified/data.yaml)
and identical road-frame latency benchmark in isolated subprocesses so RSS measurements remain uncontaminated.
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
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.object_detector import load_image_bgr  # noqa: E402

MODELS_OBJ_DIR = ROOT / "models" / "object_detection"
METRICS_DIR = ROOT / "results" / "metrics"
COCO_YAML = ROOT / "datasets" / "coco" / "coco2017_val_stratified" / "data.yaml"
BENCH_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
OUT_JSON = METRICS_DIR / "coco_rtdetr_vs_yolo_eval.json"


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


def get_rss_mb() -> tuple[float, float]:
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    hproc = ctypes.windll.kernel32.GetCurrentProcess()
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(hproc), ctypes.byref(pmc), pmc.cb)
    if not ok:
        return 0.0, 0.0
    return round(pmc.WorkingSetSize / (1024 * 1024), 1), round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def _load_model(model_tag: str):
    MODELS_OBJ_DIR.mkdir(parents=True, exist_ok=True)
    pt_path = MODELS_OBJ_DIR / f"{model_tag}.pt"
    is_tr = model_tag.startswith("rtdetr")
    cls = RTDETR if is_tr else YOLO
    if pt_path.exists():
        return cls(str(pt_path)), pt_path
    m = cls(f"{model_tag}.pt")
    for cand in (Path.cwd() / f"{model_tag}.pt", ROOT.parent / f"{model_tag}.pt", ROOT / f"{model_tag}.pt"):
        if cand.exists() and not pt_path.exists():
            cand.replace(pt_path)
            break
    if pt_path.exists():
        m = cls(str(pt_path))
    return m, pt_path


def worker_latency(model_tag: str, imgsz: int = 640, repeats: int = 6) -> Dict[str, Any]:
    torch.set_num_threads(6)
    t_load0 = time.perf_counter()
    model, pt_path = _load_model(model_tag)
    load_sec = time.perf_counter() - t_load0

    bgr = load_image_bgr(BENCH_IMG)
    bench_frame = cv2.resize(bgr, (720, 960), interpolation=cv2.INTER_AREA)

    # Cold run 0
    t_c0 = time.perf_counter()
    _ = model.predict(bench_frame, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
    cold_ms = (time.perf_counter() - t_c0) * 1000.0

    # Warm runs
    lats = []
    det_count = 0
    for _ in range(repeats):
        s0 = time.perf_counter()
        res = model.predict(bench_frame, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)[0]
        lats.append((time.perf_counter() - s0) * 1000.0)
        det_count = len(res.boxes) if res.boxes is not None else 0

    rss, peak = get_rss_mb()
    params_m = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
    size_mb = round(pt_path.stat().st_size / (1024 * 1024), 2) if pt_path.exists() else 0.0
    mean_ms = float(np.mean(lats))
    return {
        "model_tag": model_tag,
        "architecture": "Transformer (RT-DETR)" if model_tag.startswith("rtdetr") else "CNN (YOLO)",
        "imgsz": imgsz,
        "parameters_millions": params_m,
        "weights_size_mb": size_mb,
        "load_sec": round(load_sec, 2),
        "cold_ms": round(cold_ms, 1),
        "mean_latency_ms": round(mean_ms, 2),
        "p50_latency_ms": round(float(np.median(lats)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        "detections_sample": det_count,
        "rss_mb": rss,
        "peak_rss_mb": peak,
    }


def worker_coco_val(model_tag: str, imgsz: int = 640, batch: int = 2) -> Dict[str, Any]:
    torch.set_num_threads(6)
    model, pt_path = _load_model(model_tag)
    params_m = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
    size_mb = round(pt_path.stat().st_size / (1024 * 1024), 2) if pt_path.exists() else 0.0

    t0 = time.perf_counter()
    metrics = model.val(
        data=str(COCO_YAML),
        split="val",
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        plots=False,
        verbose=False,
    )
    wall_sec = time.perf_counter() - t0
    box = metrics.box
    spd = metrics.speed
    inf_ms = float(spd["preprocess"] + spd["inference"] + spd["postprocess"])
    names_map = getattr(metrics, "names", model.names)
    road_ids = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    road_per_class = []
    if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
        for i_cls, cid in enumerate(box.ap_class_index):
            cid_int = int(cid)
            if cid_int in road_ids:
                p_c, r_c, ap50_c, ap_c = box.class_result(i_cls)
                road_per_class.append({
                    "class_id": cid_int,
                    "class_name": str(names_map.get(cid_int, road_ids[cid_int])),
                    "precision": round(float(p_c), 4),
                    "recall": round(float(r_c), 4),
                    "map50": round(float(ap50_c), 4),
                    "map50_95": round(float(ap_c), 4),
                })
    rss, peak_rss = get_rss_mb()
    return {
        "model_tag": model_tag,
        "architecture": "Transformer (RT-DETR)" if model_tag.startswith("rtdetr") else "CNN (YOLO)",
        "parameters_millions": params_m,
        "weights_size_mb": size_mb,
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "val_latency_ms": round(inf_ms, 2),
        "val_fps": round(1000.0 / max(inf_ms, 1e-6), 2),
        "val_wall_sec": round(wall_sec, 1),
        "rss_mb": rss,
        "peak_rss_mb": peak_rss,
        "road_per_class": road_per_class,
    }


def _spawn(mode: str, model_tag: str, imgsz: int = 640, batch: int = 2, repeats: int = 6) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        "--model",
        model_tag,
        "--imgsz",
        str(imgsz),
        "--batch",
        str(batch),
        "--repeats",
        str(repeats),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Worker {mode} {model_tag} failed:\n{res.stderr}\n{res.stdout}")
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("WORKER_JSON="):
            return json.loads(line[len("WORKER_JSON="):])
    raise RuntimeError(f"Missing WORKER_JSON:\n{res.stdout}\n{res.stderr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["precheck", "full"], default="precheck")
    parser.add_argument("--worker", choices=["latency", "coco_val"], default=None)
    parser.add_argument("--model", default="rtdetr-l")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()

    if args.worker == "latency":
        print("WORKER_JSON=" + json.dumps(worker_latency(args.model, imgsz=args.imgsz, repeats=args.repeats)))
        return
    if args.worker == "coco_val":
        print("WORKER_JSON=" + json.dumps(worker_coco_val(args.model, imgsz=args.imgsz, batch=args.batch)))
        return

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    tags = ["yolo11n", "yolo11s", "yolo11m", "yolo26n", "yolo26s", "yolo26m", "rtdetr-l"]
    n_coco = len(list((COCO_YAML.parent / "images" / "val").glob("*.jpg"))) if COCO_YAML.exists() else 0
    print(f"COCO stratified val images available: {n_coco}", flush=True)

    lat_rows = []
    for t in tags:
        print(f"  [Latency Benchmark] Running {t} @640px (isolated subprocess)...", flush=True)
        row = _spawn("latency", t, imgsz=640, repeats=6)
        lat_rows.append(row)
        print(f"    -> mean={row['mean_latency_ms']} ms ({row['fps']} FPS), peak_rss={row['peak_rss_mb']} MB", flush=True)

    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    existing["coco_num_images"] = n_coco
    existing["road_frame_latency_comparison"] = lat_rows

    if args.stage == "full":
        print(f"\n=== Running Full COCO {n_coco}-Image Validation for rtdetr-l (and linking YOLO11/YOLO26 COCO baselines) ===", flush=True)
        rtdetr_coco = _spawn("coco_val", "rtdetr-l", imgsz=640, batch=2)
        existing["rtdetr_coco_eval"] = rtdetr_coco

        # Load verified identical-dataset baselines from coco_eval.json and coco_yolo26_and_accel_eval.json
        c11 = json.loads((METRICS_DIR / "coco_eval.json").read_text(encoding="utf-8")) if (METRICS_DIR / "coco_eval.json").exists() else {}
        c26 = json.loads((METRICS_DIR / "coco_yolo26_and_accel_eval.json").read_text(encoding="utf-8")) if (METRICS_DIR / "coco_yolo26_and_accel_eval.json").exists() else {}
        existing["yolo11_coco_baselines"] = c11.get("models", [])
        existing["yolo26_coco_baselines"] = c26.get("coco_yolo26_comparison", [])
        print(
            f"  [rtdetr-l COCO] P={rtdetr_coco['precision']:.4f}, R={rtdetr_coco['recall']:.4f}, "
            f"mAP50={rtdetr_coco['map50']:.4f}, mAP50-95={rtdetr_coco['map50_95']:.4f}, "
            f"val_ms={rtdetr_coco['val_latency_ms']}ms, peak_rss={rtdetr_coco['peak_rss_mb']}MB",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("Saved Phase 3 evaluation ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
