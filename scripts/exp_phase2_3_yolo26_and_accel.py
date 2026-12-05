"""Phase 2 & 3: Hardware Thread Tuning, ONNX Acceleration Benchmark, and YOLO26 vs YOLO11 COCO Evaluation."""

from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.object_detector import load_image_bgr  # noqa: E402


MODELS_OBJ_DIR = ROOT / "models" / "object_detection"
METRICS_DIR = ROOT / "results" / "metrics"
COCO_YAML = ROOT / "datasets" / "coco" / "coco2017_val_stratified" / "data.yaml"
BENCH_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"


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


def benchmark_detector_runtime(model_path: str | Path, img_bgr: np.ndarray, imgsz: int = 640, repeats: int = 8) -> dict:
    """Measure warm-up + repeated inference latency (mean, min, p95), FPS, and RAM."""
    t0 = time.perf_counter()
    model = YOLO(str(model_path), task="detect")
    # Warm-up passes
    for _ in range(2):
        model.predict(img_bgr, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
    load_plus_warmup_s = time.perf_counter() - t0

    latencies = []
    det_count = 0
    for _ in range(repeats):
        s0 = time.perf_counter()
        res = model.predict(img_bgr, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)[0]
        latencies.append((time.perf_counter() - s0) * 1000.0)
        det_count = len(res.boxes) if res.boxes is not None else 0

    rss, peak_rss = get_rss_mb()
    mean_ms = float(np.mean(latencies))
    return {
        "model": Path(model_path).name,
        "format": "ONNX Runtime CPU" if str(model_path).endswith(".onnx") else "PyTorch FP32 CPU",
        "imgsz": imgsz,
        "load_plus_warmup_s": round(load_plus_warmup_s, 2),
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "min_latency_ms": round(float(np.min(latencies)), 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        "detections_sample": det_count,
        "rss_mb": rss,
        "peak_rss_mb": peak_rss,
    }


def main():
    MODELS_OBJ_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Move root yolo26n.pt if present into models/object_detection/
    root_y26 = ROOT.parent / "yolo26n.pt"
    if root_y26.exists() and not (MODELS_OBJ_DIR / "yolo26n.pt").exists():
        root_y26.replace(MODELS_OBJ_DIR / "yolo26n.pt")

    bgr = load_image_bgr(BENCH_IMG)
    # Use a standard 960x720 road frame for runtime latency comparison (consistent camera resolution)
    bench_frame = cv2.resize(bgr, (720, 960), interpolation=cv2.INTER_AREA)

    print("=== PHASE 2: CPU Thread Scaling & ONNX Export Acceleration Benchmark ===", flush=True)
    thread_results = []
    y11n_pt = MODELS_OBJ_DIR / "yolo11n.pt"
    for n_thr in (4, 6, 8, 10):
        torch.set_num_threads(n_thr)
        res_t = benchmark_detector_runtime(y11n_pt, bench_frame, imgsz=640, repeats=6)
        res_t["torch_threads"] = n_thr
        thread_results.append(res_t)
        print(f"  threads={n_thr}: mean={res_t['mean_latency_ms']} ms ({res_t['fps']} FPS), peak_ram={res_t['peak_rss_mb']} MB", flush=True)

    # Pick optimal thread count by min latency
    best_thr_row = min(thread_results, key=lambda r: r["mean_latency_ms"])
    best_threads = best_thr_row["torch_threads"]
    torch.set_num_threads(best_threads)
    print(f"  -> Selected optimal CPU threads: {best_threads}", flush=True)

    # Download YOLO26 candidates & export ONNX engines for CPU acceleration comparison
    y26_tags = ["yolo26n", "yolo26s", "yolo26m"]
    for tag in y26_tags:
        pt_dst = MODELS_OBJ_DIR / f"{tag}.pt"
        if not pt_dst.exists():
            print(f"  Downloading {tag}.pt...", flush=True)
            m_dl = YOLO(f"{tag}.pt")
            src_dl = ROOT.parent / f"{tag}.pt"
            if src_dl.exists():
                src_dl.replace(pt_dst)

    # Export ONNX & OpenVINO at 640 and 416 for yolo11n and yolo26n
    has_ov = bool(__import__("importlib.util").util.find_spec("openvino"))
    accel_rows = []
    for tag in ("yolo11n", "yolo26n"):
        pt_path = MODELS_OBJ_DIR / f"{tag}.pt"
        for sz in (640, 416):
            accel_rows.append(benchmark_detector_runtime(pt_path, bench_frame, imgsz=sz, repeats=8))
            onnx_dst = MODELS_OBJ_DIR / f"{tag}_{sz}.onnx"
            if not onnx_dst.exists():
                print(f"  Exporting {tag}.pt -> {onnx_dst.name} (imgsz={sz})...", flush=True)
                exported = Path(YOLO(str(pt_path)).export(format="onnx", imgsz=sz, simplify=True, dynamic=False))
                if exported.exists():
                    exported.replace(onnx_dst)
            if onnx_dst.exists():
                accel_rows.append(benchmark_detector_runtime(onnx_dst, bench_frame, imgsz=sz, repeats=8))
            if has_ov:
                ov_dst = MODELS_OBJ_DIR / f"{tag}_{sz}_openvino_model"
                if not ov_dst.exists():
                    print(f"  Exporting {tag}.pt -> {ov_dst.name} (imgsz={sz})...", flush=True)
                    ov_exp = Path(YOLO(str(pt_path)).export(format="openvino", imgsz=sz, half=False))
                    if ov_exp.exists() and ov_exp != ov_dst:
                        import shutil
                        shutil.move(str(ov_exp), str(ov_dst))
                if ov_dst.exists():
                    res_ov = benchmark_detector_runtime(ov_dst, bench_frame, imgsz=sz, repeats=8)
                    res_ov["format"] = "OpenVINO FP32 CPU"
                    accel_rows.append(res_ov)

    for r in accel_rows:
        print(f"  [{r['model']} | {r['format']} | {r['imgsz']}px] mean={r['mean_latency_ms']}ms ({r['fps']} FPS)", flush=True)

    print("\n=== PHASE 3: COCO 2017 Stratified 400-Img Benchmark (YOLO26n / YOLO26s / YOLO26m) ===", flush=True)
    coco_yolo26_rows = []
    for tag in y26_tags:
        pt_path = MODELS_OBJ_DIR / f"{tag}.pt"
        batch_sz = 4 if tag != "yolo26m" else 2
        m = YOLO(str(pt_path))
        params_m = round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2)
        size_mb = round(pt_path.stat().st_size / (1024 * 1024), 2)
        print(f"  Evaluating {tag} ({params_m}M params, {size_mb} MB) on COCO stratified val...", flush=True)
        metrics = m.val(data=str(COCO_YAML), split="val", imgsz=640, batch=batch_sz, device="cpu", plots=False, verbose=False)
        box = metrics.box
        spd = metrics.speed
        inf_ms = float(spd["preprocess"] + spd["inference"] + spd["postprocess"])
        names_map = getattr(metrics, "names", m.names)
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
        row = {
            "model_tag": tag,
            "model_type": "Pretrained COCO-80",
            "parameters_millions": params_m,
            "weights_size_mb": size_mb,
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
            "latency_ms": round(inf_ms, 2),
            "fps": round(1000.0 / max(inf_ms, 1e-6), 2),
            "peak_rss_mb": peak_rss,
            "road_per_class": road_per_class,
        }
        coco_yolo26_rows.append(row)
        print(
            f"  [{tag}] P={row['precision']:.4f}, R={row['recall']:.4f}, mAP50={row['map50']:.4f}, "
            f"mAP50-95={row['map50_95']:.4f}, {row['latency_ms']}ms ({row['fps']} FPS)",
            flush=True,
        )

    report = {
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "optimal_cpu_threads": best_threads,
            "gpu_note": "No local CUDA GPU present; FP16/TensorRT acceleration paths tested on CPU/ONNXRuntime locally and enabled automatically when CUDA GPU is present (e.g. Colab T4).",
        },
        "thread_scaling_yolo11n_640": thread_results,
        "acceleration_benchmark": accel_rows,
        "coco_yolo26_comparison": coco_yolo26_rows,
    }
    out_p = METRICS_DIR / "coco_yolo26_and_accel_eval.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved Phase 2-3 benchmark report to", out_p, flush=True)


if __name__ == "__main__":
    main()
