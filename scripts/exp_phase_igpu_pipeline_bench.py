"""Phase E Complete Application Benchmark: CPU vs OpenVINO CPU vs OpenVINO Intel GPU.

Evaluates end-to-end Image, Recorded Video (full 75 frames), and Live Camera Burst workloads
across:
  1. PyTorch CPU (production balanced baseline)
  2. OpenVINO CPU (640 obj + 416 plate OV CPU)
  3. Intel GPU Hybrid (640 obj OV GPU.0 + PyTorch CPU plate + RapidOCR CPU)
  4. Intel GPU Full Detectors (640 obj OV GPU.0 + 416 plate OV GPU.0 + RapidOCR CPU)

Measures component timings, Detector FPS vs Analyzed-Frame FPS vs End-to-End Application FPS,
Peak RSS, memory delta over sustained load, Windows CPU/GPU utilization, and accuracy/OCR parity.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import openvino as ov
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.object_detector import load_image_bgr  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402


MODELS_OBJ_DIR = ROOT / "models" / "object_detection"
MODELS_PLATE_DIR = ROOT / "models" / "number_plate"
SAMPLE_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
SAMPLE_VIDEO = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
METRICS_DIR = ROOT / "results" / "metrics"
OUT_JSON = METRICS_DIR / "intel_gpu_e2e_app_eval.json"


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


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def _get_process_cpu_times() -> Tuple[int, int]:
    """Return (wall_100ns, proc_cpu_100ns) using native Win32 API (zero subprocess overhead)."""
    c, e, k, u = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    hp = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(hp), ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
    wall = int(time.perf_counter() * 1e7)
    return wall, _ft_to_int(k) + _ft_to_int(u)


def measure_active_gpu_and_cpu_util(pipe: AIVisionPipeline, frame_bgr: np.ndarray, duration_sec: float = 5.0) -> Dict[str, Any]:
    """Measure sustained Intel GPU & process/system CPU% in a dedicated post-timing window (uncontaminated latency)."""
    proc = subprocess.Popen(
        ["typeperf", r"\GPU Engine(*)\Utilization Percentage", "-si", "1", "-sc", "5"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    t_w0, p_c0 = _get_process_cpu_times()
    n_iters = 0
    t_end = time.perf_counter() + duration_sec
    while time.perf_counter() < t_end:
        _ = pipe.process_frame(frame_bgr, frame_idx=0, track=False)
        n_iters += 1
    t_w1, p_c1 = _get_process_cpu_times()

    out_txt, _ = proc.communicate(timeout=10)
    dw = max(1, t_w1 - t_w0)
    logical_cpus = max(1, os.cpu_count() or 1)
    proc_cpu_pct = round(100.0 * (p_c1 - p_c0) / (dw * logical_cpus), 1)
    proc_cores_used = round((p_c1 - p_c0) / dw, 2)

    gpu_3d_compute_totals: List[float] = []
    lines = [ln for ln in out_txt.splitlines() if ln.strip()]
    hdr_idx = next((i for i, l in enumerate(lines) if "PDH-CSV" in l), -1)
    if hdr_idx >= 0:
        cols = [c.strip('"') for c in lines[hdr_idx].split(",")]
        eng_cols = [i for i, c in enumerate(cols) if ("engtype_3D" in c or "engtype_Compute" in c)]
        for row_ln in lines[hdr_idx + 1:]:
            if not row_ln.startswith('"'):
                continue
            vals = [v.strip('"') for v in row_ln.split(",")]
            if len(vals) < len(cols):
                continue
            s = 0.0
            for ci in eng_cols:
                try:
                    s += float(vals[ci])
                except ValueError:
                    pass
            gpu_3d_compute_totals.append(s)

    return {
        "process_cpu_pct_total": proc_cpu_pct,
        "process_active_cores": proc_cores_used,
        "gpu_mean_pct": round(float(np.mean(gpu_3d_compute_totals)), 1) if gpu_3d_compute_totals else None,
        "gpu_max_pct": round(float(np.max(gpu_3d_compute_totals)), 1) if gpu_3d_compute_totals else None,
        "telemetry_iters": n_iters,
    }


def _compiled_devs(detector) -> List[str]:
    pred = getattr(detector.model, "predictor", None)
    mdl = getattr(pred, "model", None) if pred else None
    ovc = getattr(mdl, "ov_compiled_model", None) if mdl else None
    if ovc is not None:
        return [str(d) for d in np.atleast_1d(ovc.get_property("EXECUTION_DEVICES"))]
    return [str(detector.device).upper()]


def run_profile(profile_name: str) -> Dict[str, Any]:
    torch.set_num_threads(6)
    configs = {
        "pytorch_cpu": {
            "label": "PyTorch CPU (Balanced Default: YOLO26n + YOLO26n Plate)",
            "obj_path": MODELS_OBJ_DIR / "yolo26n.pt",
            "plate_path": MODELS_PLATE_DIR / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best.pt",
            "obj_dev": "cpu",
            "plate_dev": "cpu",
        },
        "pytorch_cpu_y26s_plate": {
            "label": "PyTorch CPU (YOLO26n Obj + YOLO26s Plate best.pt)",
            "obj_path": MODELS_OBJ_DIR / "yolo26n.pt",
            "plate_path": MODELS_PLATE_DIR / "best.pt",
            "obj_dev": "cpu",
            "plate_dev": "cpu",
        },
        "ov_cpu_y26s_plate": {
            "label": "OpenVINO CPU (YOLO26n 640 + YOLO26s Plate best_416_ov)",
            "obj_path": MODELS_OBJ_DIR / "yolo26n_640_openvino_model",
            "plate_path": MODELS_PLATE_DIR / "best_416_openvino_model",
            "obj_dev": "cpu",
            "plate_dev": "cpu",
        },
        "igpu_obj_only": {
            "label": "Intel GPU Hybrid (YOLO26n 640 GPU.0 + YOLO26n Plate PyTorch CPU)",
            "obj_path": MODELS_OBJ_DIR / "yolo26n_640_openvino_model",
            "plate_path": MODELS_PLATE_DIR / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best.pt",
            "obj_dev": "xpu",
            "plate_dev": "cpu",
        },
        "igpu_y26n_plate": {
            "label": "Intel GPU Full Balanced (YOLO26n 640 GPU.0 + YOLO26n Plate GPU.0)",
            "obj_path": MODELS_OBJ_DIR / "yolo26n_640_openvino_model",
            "plate_path": ROOT / "models" / "benchmarks" / "igpu_eval" / "plate_yolo26n_416_fp32_openvino_model",
            "obj_dev": "xpu",
            "plate_dev": "xpu",
        },
        "igpu_full_y26s_plate": {
            "label": "Intel GPU Full Accuracy-Plate (YOLO26n 640 GPU.0 + YOLO26s Plate best_416_ov GPU.0)",
            "obj_path": MODELS_OBJ_DIR / "yolo26n_640_openvino_model",
            "plate_path": MODELS_PLATE_DIR / "best_416_openvino_model",
            "obj_dev": "xpu",
            "plate_dev": "xpu",
        },
    }
    cfg = configs[profile_name]

    t_init0 = time.perf_counter()
    pipe = AIVisionPipeline(
        object_model_path=str(cfg["obj_path"]),
        plate_model_path=str(cfg["plate_path"]),
        processing_mode="balanced",
        tracker_type="bytetrack",
        object_device=cfg["obj_dev"],
        plate_device=cfg["plate_dev"],
        imgsz=640,
        plate_imgsz=416,
    )
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    warm_info = pipe.warmup()

    # Run 1 real image frame so OpenVINO AutoBackend initializes predictor.ov_compiled_model if lazy
    img_bgr = load_image_bgr(SAMPLE_IMG)
    t_cold0 = time.perf_counter()
    cold_res = pipe.image_processor.process(img_bgr)
    cold_image_ms = (time.perf_counter() - t_cold0) * 1000.0

    obj_exec_devs = _compiled_devs(pipe.object_detector)
    plate_exec_devs = _compiled_devs(pipe.plate_detector)
    rss_after_warmup, _ = get_rss_mb()

    t_main_w0, p_main_c0 = _get_process_cpu_times()

    # 1. Single-Image Warm Benchmark (10 passes)
    img_totals, img_objs, img_plates, img_ocrs, img_others = [], [], [], [], []
    last_img_res = cold_res
    for _ in range(10):
        t0 = time.perf_counter()
        fr = pipe.process_frame(img_bgr, frame_idx=0, track=False)
        tot = (time.perf_counter() - t0) * 1000.0
        img_totals.append(tot)
        img_objs.append(fr.obj_det_ms)
        img_plates.append(fr.plate_det_ms)
        img_ocrs.append(fr.ocr_ms)
        img_others.append(max(0.0, fr.latency_ms - fr.obj_det_ms - fr.plate_det_ms - fr.ocr_ms))
        last_img_res = fr

    # 2. Recorded Video Benchmark (full 75-frame street video, stride=1, ByteTrack)
    pipe.reset_tracking()
    with tempfile.TemporaryDirectory() as td:
        out_mp4 = Path(td) / f"{profile_name}_out.mp4"
        t_v0 = time.perf_counter()
        vres = pipe.process_video(SAMPLE_VIDEO, out_mp4, frame_stride=1)
        vid_wall_sec = time.perf_counter() - t_v0
        mp4_kb = round(out_mp4.stat().st_size / 1024.0, 1) if out_mp4.exists() else 0.0
        vcap = cv2.VideoCapture(str(out_mp4))
        ok_read, _ = vcap.read()
        vcap.release()

    # 3. Simulated Live Camera Burst (35 frames from street video, simulating latest-frame queue + tracking)
    cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
    cam_frames = []
    while len(cam_frames) < 35:
        ret, frm = cap.read()
        if not ret:
            break
        cam_frames.append(frm)
    cap.release()

    pipe.reset_tracking()
    cam_lats, cam_objs, cam_pls, cam_ocrs = [], [], [], []
    t_cam0 = time.perf_counter()
    for fi, cf in enumerate(cam_frames):
        fr = pipe.process_frame(cf, frame_idx=fi, track=True)
        cam_lats.append(fr.latency_ms)
        cam_objs.append(fr.obj_det_ms)
        cam_pls.append(fr.plate_det_ms)
        cam_ocrs.append(fr.ocr_ms)
    cam_wall_sec = time.perf_counter() - t_cam0
    cam_tracks = {
        str(tid): {
            "text": st.best_text,
            "status": st.best_status,
            "conf": round(float(st.best_confidence), 4),
        }
        for tid, st in pipe.tracker.track_plate_cache.items()
        if st.best_text
    }

    t_main_w1, p_main_c1 = _get_process_cpu_times()
    rss_end, peak_rss = get_rss_mb()
    logical_cpus = max(1, os.cpu_count() or 1)
    main_dw = max(1, t_main_w1 - t_main_w0)
    util_stats = measure_active_gpu_and_cpu_util(pipe, img_bgr, duration_sec=5.0)
    util_stats["workload_process_cpu_pct"] = round(100.0 * (p_main_c1 - p_main_c0) / (main_dw * logical_cpus), 1)
    util_stats["workload_active_cores"] = round((p_main_c1 - p_main_c0) / main_dw, 2)

    img_mean = float(np.mean(img_totals))
    img_obj_mean = float(np.mean(img_objs))
    cam_mean = float(np.mean(cam_lats))
    return {
        "profile": profile_name,
        "label": cfg["label"],
        "object_model": str(cfg["obj_path"].name),
        "plate_model": str(cfg["plate_path"].name),
        "actual_object_devices": obj_exec_devs,
        "actual_plate_devices": plate_exec_devs,
        "ocr_device": "CPU (ONNX Runtime CPUExecutionProvider)",
        "init_ms": round(init_ms, 1),
        "warmup_ms": warm_info["total_warmup_ms"],
        "cold_image_ms": round(cold_image_ms, 1),
        "image_benchmark": {
            "runs": 10,
            "mean_total_ms": round(img_mean, 2),
            "p50_total_ms": round(float(np.median(img_totals)), 2),
            "p95_total_ms": round(float(np.percentile(img_totals, 95)), 2),
            "mean_obj_det_ms": round(img_obj_mean, 2),
            "mean_plate_det_ms": round(float(np.mean(img_plates)), 2),
            "mean_ocr_ms": round(float(np.mean(img_ocrs)), 2),
            "mean_other_ms": round(float(np.mean(img_others)), 2),
            "detector_fps": round(1000.0 / max(1e-6, img_obj_mean), 2),
            "end_to_end_image_fps": round(1000.0 / max(1e-6, img_mean), 2),
            "detected_objects": len(last_img_res.objects),
            "detected_plates": [
                {"text": p.ocr.text, "status": p.ocr.recognition_status, "conf": round(p.ocr.confidence, 3), "veh_id": p.plate.vehicle_index}
                for p in last_img_res.plates
            ],
        },
        "video_benchmark": {
            "total_frames": vres.total_frames,
            "analyzed_frames": vres.processed_frames,
            "skipped_frames": vres.skipped_frames,
            "wall_sec": round(vid_wall_sec, 2),
            "mean_frame_ms": round(vres.mean_frame_latency_ms, 2),
            "mean_obj_det_ms": round(vres.mean_obj_det_ms, 2),
            "mean_plate_det_ms": round(vres.mean_plate_det_ms, 2),
            "mean_ocr_ms": round(vres.mean_ocr_ms, 2),
            "detector_fps": round(1000.0 / max(1e-6, vres.mean_obj_det_ms), 2),
            "analyzed_frame_fps": round(1000.0 / max(1e-6, vres.mean_frame_latency_ms), 2),
            "end_to_end_app_fps": round(vres.processed_frames / max(1e-6, vid_wall_sec), 2),
            "unique_track_ids": int(vres.unique_track_ids),
            "ocr_calls_made": vres.total_ocr_calls,
            "ocr_calls_saved": vres.ocr_calls_saved_by_cache,
            "recognized_plates": {
                str(tid): {
                    "text": st["plate_text"],
                    "status": st["recognition_status"],
                    "conf": st["confidence"],
                }
                for tid, st in vres.recognized_plates.items()
            },
            "mp4_readable": bool(ok_read),
            "mp4_size_kb": mp4_kb,
        },
        "live_camera_simulation": {
            "frames": len(cam_frames),
            "wall_sec": round(cam_wall_sec, 2),
            "mean_frame_ms": round(cam_mean, 2),
            "p95_frame_ms": round(float(np.percentile(cam_lats, 95)), 2),
            "mean_obj_det_ms": round(float(np.mean(cam_objs)), 2),
            "mean_plate_det_ms": round(float(np.mean(cam_pls)), 2),
            "mean_ocr_ms": round(float(np.mean(cam_ocrs)), 2),
            "detector_fps": round(1000.0 / max(1e-6, float(np.mean(cam_objs))), 2),
            "analyzed_frame_fps": round(1000.0 / max(1e-6, cam_mean), 2),
            "end_to_end_app_fps": round(len(cam_frames) / max(1e-6, cam_wall_sec), 2),
            "recognized_tracks": cam_tracks,
        },
        "memory_and_utilization": {
            "rss_after_warmup_mb": rss_after_warmup,
            "rss_end_mb": rss_end,
            "rss_growth_mb": round(rss_end - rss_after_warmup, 1),
            "peak_rss_mb": peak_rss,
            **util_stats,
        },
    }


def _spawn(profile: str) -> Dict[str, Any]:
    res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", profile],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Profile {profile} failed:\n{res.stderr}\n{res.stdout}")
    for ln in reversed(res.stdout.splitlines()):
        if ln.startswith("WORKER_JSON="):
            return json.loads(ln[len("WORKER_JSON="):])
    raise RuntimeError(f"Missing WORKER_JSON for {profile}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default=None)
    args = parser.parse_args()
    if args.worker:
        print("WORKER_JSON=" + json.dumps(run_profile(args.worker)))
        return

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    profiles = [
        "pytorch_cpu",
        "pytorch_cpu_y26s_plate",
        "ov_cpu_y26s_plate",
        "igpu_obj_only",
        "igpu_y26n_plate",
        "igpu_full_y26s_plate",
    ]
    results = []
    for p in profiles:
        print(f"Running E2E application profile: {p}...", flush=True)
        row = _spawn(p)
        results.append(row)
        print(
            f"  obj_dev={row['actual_object_devices']} plate_dev={row['actual_plate_devices']} | "
            f"Image={row['image_benchmark']['mean_total_ms']}ms ({row['image_benchmark']['end_to_end_image_fps']} FPS) | "
            f"Video={row['video_benchmark']['end_to_end_app_fps']} appFPS ({row['video_benchmark']['wall_sec']}s) | "
            f"PeakRSS={row['memory_and_utilization']['peak_rss_mb']}MB",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps({"profiles": results}, indent=2), encoding="utf-8")
    print(f"Saved E2E pipeline comparison -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
