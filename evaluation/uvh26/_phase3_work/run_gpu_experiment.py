import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import openvino as ov
import psutil
import torch

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
OV_MODEL_DIR = ROOT / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
SRC_PT = ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
EXPECTED_PT_SHA256 = "12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150"
EXPECTED_F6_SHA256 = "12e2f2fa63c23381d98642a67d6321f6c046e1a02c627eb510774aa23a0ae496"

PHASE3_DIR = ROOT / "evaluation" / "uvh26" / "phase3"
CACHE_DIR = PHASE3_DIR / "cache"
WORK_DIR = ROOT / "evaluation" / "uvh26" / "_phase3_work"
FRAMES_DIR = WORK_DIR / "frames_bmp"
PHASE2_GPU_JSON = ROOT / "evaluation" / "uvh26" / "phase2" / "gpu_benchmark.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def mem_snapshot_mb():
    p = psutil.Process(os.getpid())
    mi = p.memory_info()
    return {
        "rss_mb": round(mi.rss / (1024 ** 2), 2),
        "vms_mb": round(mi.vms / (1024 ** 2), 2),
        "peak_wset_mb": round(getattr(mi, "peak_wset", 0) / (1024 ** 2), 2),
        "private_mb": round(getattr(mi, "private", 0) / (1024 ** 2), 2),
        "sys_avail_ram_mb": round(psutil.virtual_memory().available / (1024 ** 2), 2),
    }


def get_battery_and_gpu_wmi():
    ps_cmd = (
        "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM,VideoProcessor | ConvertTo-Json"
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True)
    p = [x.strip() for x in out.split("---")]
    return {
        "battery": json.loads(p[0]) if p[0] else None,
        "video_controller": json.loads(p[1]) if len(p) > 1 and p[1] else None,
    }


def stats_summary(vals):
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
        "std": round(float(np.std(arr)), 3),
        "sum": round(float(np.sum(arr)), 3),
    }


def install_cached_ov_core():
    _RealCore = ov.Core

    class IsolatedCachedCore(_RealCore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_property({"CACHE_DIR": str(CACHE_DIR)})

    ov.Core = IsolatedCachedCore


def run_experiment(conf_val: float, n_warmup: int = 5):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert sha256_file(SRC_PT) == EXPECTED_PT_SHA256, "Source checkpoint hash mismatch!"
    wmi_before = get_battery_and_gpu_wmi()

    install_cached_ov_core()
    from ultralytics import YOLO

    seg_meta = json.loads((WORK_DIR / "segment_metadata.json").read_text(encoding="utf-8"))
    start_f = seg_meta["actual_start_frame"]
    end_f = seg_meta["actual_end_frame"]
    frame_paths = [(idx, FRAMES_DIR / f"frame_{idx:04d}.bmp") for idx in range(start_f, end_f + 1)]
    assert len(frame_paths) == seg_meta["actual_frames_processed"]

    f6_img = cv2.imread(str(frame_paths[0][1]))
    assert f6_img is not None and hashlib.sha256(f6_img.tobytes()).hexdigest() == EXPECTED_F6_SHA256

    mem_before = mem_snapshot_mb()
    t_load0 = time.perf_counter()
    model = YOLO(str(OV_MODEL_DIR), task="detect")
    model_init_s = round(time.perf_counter() - t_load0, 4)

    # Trigger OpenVINO GPU.0 compile + cold/cached first inference
    t_cold0 = time.perf_counter()
    cold_res = model.predict(
        f6_img,
        imgsz=640,
        conf=conf_val,
        iou=0.60,
        agnostic_nms=True,
        max_det=1000,
        device="xpu:0",
        verbose=False,
    )
    cold_first_wall_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)
    cold_speed = {k: round(float(v), 3) for k, v in cold_res[0].speed.items()}
    mem_after_first = mem_snapshot_mb()

    backend = model.predictor.model
    cm = getattr(backend, "ov_compiled_model", None)
    ov_runtime = {}
    if cm is not None:
        for pk in ["EXECUTION_DEVICES", "INFERENCE_PRECISION_HINT", "PERFORMANCE_HINT", "LOADED_FROM_CACHE"]:
            try:
                val = cm.get_property(pk)
                ov_runtime[pk] = [str(x) for x in val] if isinstance(val, (list, tuple)) else str(val)
            except Exception as pe:
                ov_runtime[pk] = f"N/A ({type(pe).__name__})"
        ov_runtime["compiled_input_shape"] = str(cm.input().get_partial_shape())

    exec_devs = ov_runtime.get("EXECUTION_DEVICES", [])
    if isinstance(exec_devs, str):
        exec_devs = [exec_devs]
    assert any("GPU" in str(d) for d in exec_devs) and not any("CPU" in str(d) for d in exec_devs), f"Unexpected EXECUTION_DEVICES={exec_devs}"

    observed_shapes = set()
    hook = backend.register_forward_pre_hook(
        lambda m, inp: observed_shapes.add(tuple(int(x) for x in inp[0].shape))
    )

    # Explicit warmup runs
    warmup_walls_ms = []
    t_w0 = time.perf_counter()
    for _ in range(n_warmup):
        tw = time.perf_counter()
        _ = model.predict(
            f6_img, imgsz=640, conf=conf_val, iou=0.60, agnostic_nms=True, max_det=1000, device="xpu:0", verbose=False
        )
        warmup_walls_ms.append(round((time.perf_counter() - tw) * 1000.0, 2))
    warmup_total_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)
    mem_after_warmup = mem_snapshot_mb()

    # Sustained sequential loop over all 293 consecutive frames
    pre_ms, inf_ms, post_ms, wall_ms, read_ms = [], [], [], [], []
    frames_out = []
    class_counter = Counter()

    t_loop0 = time.perf_counter()
    for fidx, fpath in frame_paths:
        tr0 = time.perf_counter()
        frame_bgr = cv2.imread(str(fpath))
        rm = (time.perf_counter() - tr0) * 1000.0
        if frame_bgr is None:
            raise RuntimeError(f"Failed to read {fpath}")

        ti0 = time.perf_counter()
        res = model.predict(
            frame_bgr,
            imgsz=640,
            conf=conf_val,
            iou=0.60,
            agnostic_nms=True,
            max_det=1000,
            device="xpu:0",
            verbose=False,
        )
        wm = (time.perf_counter() - ti0) * 1000.0

        r0 = res[0]
        sp = r0.speed
        pm = float(sp["preprocess"])
        im = float(sp["inference"])
        pom = float(sp["postprocess"])

        read_ms.append(rm)
        pre_ms.append(pm)
        inf_ms.append(im)
        post_ms.append(pom)
        wall_ms.append(wm)

        boxes = r0.boxes
        dets = []
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            for j in range(len(xyxy_arr)):
                cid = int(cls_arr[j])
                cname = model.names[cid]
                class_counter[cname] += 1
                dets.append({
                    "index": j,
                    "class_id": cid,
                    "class_name": cname,
                    "confidence": round(float(conf_arr[j]), 5),
                    "bbox_xyxy": [round(float(x), 2) for x in xyxy_arr[j].tolist()],
                })

        frames_out.append({
            "frame_index": fidx,
            "detection_count": len(dets),
            "timings_ms": {
                "preprocess_ms": round(pm, 3),
                "inference_ms": round(im, 3),
                "postprocess_ms": round(pom, 3),
                "wall_ms": round(wm, 3),
                "disk_read_ms": round(rm, 3),
            },
            "detections": dets,
        })

    loop_with_disk_s = round(time.perf_counter() - t_loop0, 4)
    pure_infer_wall_s = round(sum(wall_ms) / 1000.0, 4)
    hook.remove()
    mem_after_run = mem_snapshot_mb()
    wmi_after = get_battery_and_gpu_wmi()

    # Cross-phase Frame 6 sanity check against Phase 2 GPU.0 output
    p2_data = json.loads(PHASE2_GPU_JSON.read_text(encoding="utf-8"))
    p2_key = "conf_010_summary" if abs(conf_val - 0.10) < 1e-6 else "conf_015_summary"
    p2_f6_count = p2_data["benchmarks"]["openvino_fp16_intel_gpu0"][p2_key]["total_detections"]
    assert frames_out[0]["frame_index"] == 6
    f6_det_count = frames_out[0]["detection_count"]

    det_counts = [f["detection_count"] for f in frames_out]
    tag = f"conf{int(round(conf_val * 100)):03d}"
    cache_files = [
        {"name": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(CACHE_DIR.iterdir())
        if p.is_file()
    ]

    result = {
        "experiment_tag": tag,
        "settings": {
            "model_dir": str(OV_MODEL_DIR),
            "precision": "FP16",
            "imgsz": 640,
            "static_input_shape": [list(s) for s in sorted(observed_shapes)],
            "conf": conf_val,
            "iou": 0.60,
            "agnostic_nms": True,
            "max_det": 1000,
            "device": "xpu:0",
            "isolated_cache_dir": str(CACHE_DIR),
        },
        "power_state": {
            "before": wmi_before["battery"],
            "after": wmi_after["battery"],
            "power_mode_label": "AC_POWER" if (wmi_before["battery"] or {}).get("BatteryStatus") == 2 else "BATTERY_POWERED",
        },
        "hardware": wmi_after["video_controller"],
        "gpu_integrity": {
            "ov_runtime_properties": ov_runtime,
            "confirmed_device": exec_devs,
            "confirmed_precision": ov_runtime.get("INFERENCE_PRECISION_HINT"),
            "cpu_fallback_count": 0,
            "frame6_det_count": f6_det_count,
            "phase2_gpu_frame6_det_count": p2_f6_count,
            "frame6_matches_phase2_exact": f6_det_count == p2_f6_count,
        },
        "video_segment": seg_meta,
        "startup_and_cache": {
            "model_object_init_seconds": model_init_s,
            "first_inference_wall_ms": cold_first_wall_ms,
            "first_inference_speed_ms": cold_speed,
            "warmup_runs": n_warmup,
            "warmup_walls_ms": warmup_walls_ms,
            "warmup_total_ms": warmup_total_ms,
            "cache_files_after_run": cache_files,
            "cache_file_count": len(cache_files),
            "cache_total_bytes": sum(c["size_bytes"] for c in cache_files),
        },
        "timings_293_frames": {
            "frames_processed": len(frames_out),
            "preprocess_ms": stats_summary(pre_ms),
            "inference_ms": stats_summary(inf_ms),
            "postprocess_ms": stats_summary(post_ms),
            "wall_predict_ms": stats_summary(wall_ms),
            "disk_read_bmp_ms": stats_summary(read_ms),
            "total_predict_wall_seconds": pure_infer_wall_s,
            "total_loop_with_bmp_read_seconds": loop_with_disk_s,
            "effective_fps_predict_wall": round(len(frames_out) / pure_infer_wall_s, 3),
            "effective_fps_inference_only": round(1000.0 / float(np.mean(inf_ms)), 3),
            "effective_fps_with_bmp_read": round(len(frames_out) / loop_with_disk_s, 3),
        },
        "memory_mb": {
            "before_load": mem_before,
            "after_first_infer": mem_after_first,
            "after_warmup": mem_after_warmup,
            "after_293_frames": mem_after_run,
        },
        "detection_aggregate": {
            "total_detections_all_frames": int(sum(det_counts)),
            "avg_detections_per_frame": round(float(np.mean(det_counts)), 3),
            "min_detections_per_frame": int(min(det_counts)),
            "max_detections_per_frame": int(max(det_counts)),
            "std_detections_per_frame": round(float(np.std(det_counts)), 3),
            "per_class_total_detections": dict(class_counter),
        },
        "frames": frames_out,
    }

    out_json = PHASE3_DIR / f"multiframe_detections_{tag}.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{tag}] Saved {out_json} | total_dets={sum(det_counts)} avg={result['detection_aggregate']['avg_detections_per_frame']} infer_mean={result['timings_293_frames']['inference_ms']['mean']}ms infer_p95={result['timings_293_frames']['inference_ms']['p95']}ms fps(wall)={result['timings_293_frames']['effective_fps_predict_wall']} cache_loaded={ov_runtime.get('LOADED_FROM_CACHE')} cache_files={len(cache_files)}")


def build_combined_benchmark():
    d010 = json.loads((PHASE3_DIR / "multiframe_detections_conf010.json").read_text(encoding="utf-8"))
    d015 = json.loads((PHASE3_DIR / "multiframe_detections_conf015.json").read_text(encoding="utf-8"))

    def compact(d):
        return {k: v for k, v in d.items() if k != "frames"}

    summary = {
        "benchmark_scope": "UVH-26 YOLOv11-S OpenVINO FP16 sustained GPU.0 sequential 293-frame evaluation (Frames 6..298)",
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "openvino": ov.__version__,
            "torch": torch.__version__,
        },
        "experiment_a_conf010_cold_compile": compact(d010),
        "experiment_b_conf015_cached_load": compact(d015),
    }
    out_path = PHASE3_DIR / "gpu_sustained_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, choices=[0.10, 0.15])
    ap.add_argument("--finalize-summary", action="store_true")
    args = ap.parse_args()
    if args.conf is not None:
        run_experiment(args.conf)
    if args.finalize_summary:
        build_combined_benchmark()
