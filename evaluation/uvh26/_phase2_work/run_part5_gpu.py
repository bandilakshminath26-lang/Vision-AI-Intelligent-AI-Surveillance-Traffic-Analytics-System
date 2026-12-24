import hashlib
import json
import os
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import platform
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import psutil
import torch
from ultralytics import YOLO

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
SRC_PT = ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
EXPECTED_PT_SHA256 = "12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150"
VIDEO_PATH = ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"
EXPECTED_FRAME6_SHA256 = "12e2f2fa63c23381d98642a67d6321f6c046e1a02c627eb510774aa23a0ae496"

GPU_DIR = ROOT / "evaluation" / "uvh26" / "intel_gpu"
ISOLATED_PT = GPU_DIR / "UVH-26-MV-YOLOv11-S.pt"
OUT_JSON = ROOT / "evaluation" / "uvh26" / "phase2" / "gpu_benchmark.json"
WORK_DIR = ROOT / "evaluation" / "uvh26" / "_phase2_work"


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


def get_wmi_info():
    ps_cmd = (
        "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM,VideoProcessor | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json"
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True)
    parts = [p.strip() for p in out.split("---")]
    return {
        "video_controller": json.loads(parts[0]) if parts[0] else None,
        "battery": json.loads(parts[1]) if len(parts) > 1 and parts[1] else None,
        "cpu": json.loads(parts[2]) if len(parts) > 2 and parts[2] else None,
    }


def extract_frame6():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO_PATH}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 6)
    ok, frame4k = cap.read()
    cap.release()
    if not ok or frame4k is None:
        raise RuntimeError("Failed to read Frame 6")
    resized = cv2.resize(frame4k, (960, 540), interpolation=cv2.INTER_AREA)
    h = hashlib.sha256(resized.tobytes()).hexdigest()
    assert h == EXPECTED_FRAME6_SHA256, f"Frame 6 hash mismatch: {h}"
    return resized


def extract_detections(res, names):
    dets = []
    boxes = res.boxes
    for i in range(len(boxes)):
        xyxy = [round(float(x), 2) for x in boxes.xyxy[i].tolist()]
        cid = int(boxes.cls[i].item())
        conf = round(float(boxes.conf[i].item()), 5)
        w = round(xyxy[2] - xyxy[0], 2)
        h = round(xyxy[3] - xyxy[1], 2)
        dets.append({
            "index": i,
            "class_id": cid,
            "class_name": names[cid],
            "confidence": conf,
            "bbox_xyxy": xyxy,
            "width_px": w,
            "height_px": h,
            "area_px2": round(w * h, 1),
            "center_y": round((xyxy[1] + xyxy[3]) / 2.0, 1),
        })
    return dets


def draw_annotated(frame_bgr, dets, header_text):
    img = frame_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
        col = (50, 255, 50) if d["class_id"] == 6 else ((255, 255, 0) if d["class_id"] == 7 else (0, 210, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
        label = f"#{d['index']} {d['class_name'][:5]} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        ty = max(th + 2, y1)
        cv2.rectangle(img, (x1, ty - th - 2), (min(img.shape[1] - 1, x1 + tw + 2), ty), col, -1)
        cv2.putText(img, label, (x1 + 1, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 1, cv2.LINE_AA)
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, header_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def stats_summary(vals):
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "std": round(float(np.std(arr)), 2),
    }


def benchmark_yolo(model_path, device, frame960, conf_main=0.15, n_warmup=3, n_runs=15, is_ov=False):
    mem_before = mem_snapshot_mb()
    t0 = time.perf_counter()
    model = YOLO(str(model_path), task="detect")
    # Trigger predictor & OpenVINO compilation cleanly on first inference
    t_first0 = time.perf_counter()
    r0 = model.predict(
        frame960,
        imgsz=640,
        conf=conf_main,
        iou=0.60,
        agnostic_nms=True,
        max_det=1000,
        device=device,
        verbose=False,
    )
    first_wall_ms = round((time.perf_counter() - t_first0) * 1000.0, 2)
    load_plus_first_s = round(time.perf_counter() - t0, 4)
    mem_after_first = mem_snapshot_mb()

    ov_runtime = {}
    if is_ov:
        try:
            backend = model.predictor.model
            cm = getattr(backend, "ov_compiled_model", None)
            if cm is not None:
                for pkey in ["EXECUTION_DEVICES", "INFERENCE_PRECISION_HINT", "PERFORMANCE_HINT", "LOADED_FROM_CACHE"]:
                    try:
                        val = cm.get_property(pkey)
                        ov_runtime[pkey] = [str(v) for v in val] if isinstance(val, (list, tuple)) else str(val)
                    except Exception as pe:
                        ov_runtime[pkey] = f"N/A ({type(pe).__name__})"
                ov_runtime["compiled_input_shape"] = str(cm.input().get_partial_shape())
        except Exception as e:
            ov_runtime["inspect_error"] = repr(e)

    # Explicit warmups + record exact forward input tensor shape
    observed_shapes = set()
    hook_handle = model.predictor.model.register_forward_pre_hook(
        lambda m, inp: observed_shapes.add(tuple(int(x) for x in inp[0].shape))
    )
    warmup_walls = []
    for _ in range(n_warmup):
        tw = time.perf_counter()
        _ = model.predict(
            frame960, imgsz=640, conf=conf_main, iou=0.60, agnostic_nms=True, max_det=1000, device=device, verbose=False
        )
        warmup_walls.append(round((time.perf_counter() - tw) * 1000.0, 2))

    # Timed runs at conf_main
    pre_ms, inf_ms, post_ms, wall_ms = [], [], [], []
    last_r = None
    for _ in range(n_runs):
        tw = time.perf_counter()
        res = model.predict(
            frame960, imgsz=640, conf=conf_main, iou=0.60, agnostic_nms=True, max_det=1000, device=device, verbose=False
        )
        wall_ms.append((time.perf_counter() - tw) * 1000.0)
        sp = res[0].speed
        pre_ms.append(float(sp["preprocess"]))
        inf_ms.append(float(sp["inference"]))
        post_ms.append(float(sp["postprocess"]))
        last_r = res[0]

    mem_after_runs = mem_snapshot_mb()
    dets_main = extract_detections(last_r, model.names)
    counts_main = dict(Counter(d["class_name"] for d in dets_main))

    # Also capture conf=0.10 detection parity & 5-run timing
    c10_inf, c10_wall = [], []
    last_r10 = None
    for _ in range(5):
        tw = time.perf_counter()
        res10 = model.predict(
            frame960, imgsz=640, conf=0.10, iou=0.60, agnostic_nms=True, max_det=1000, device=device, verbose=False
        )
        c10_wall.append((time.perf_counter() - tw) * 1000.0)
        c10_inf.append(float(res10[0].speed["inference"]))
        last_r10 = res10[0]
    dets_010 = extract_detections(last_r10, model.names)
    counts_010 = dict(Counter(d["class_name"] for d in dets_010))
    hook_handle.remove()

    inf_stats = stats_summary(inf_ms)
    wall_stats = stats_summary(wall_ms)
    return {
        "device_arg": device,
        "observed_input_shapes": [list(s) for s in sorted(observed_shapes)],
        "ov_runtime_properties": ov_runtime,
        "load_plus_first_infer_seconds": load_plus_first_s,
        "first_inference_wall_ms": first_wall_ms,
        "first_inference_speed_ms": {k: round(float(v), 2) for k, v in r0[0].speed.items()},
        "warmup_runs": n_warmup,
        "warmup_wall_ms": warmup_walls,
        "timed_runs": n_runs,
        "preprocess_ms": stats_summary(pre_ms),
        "inference_ms": inf_stats,
        "postprocess_ms": stats_summary(post_ms),
        "wall_ms": wall_stats,
        "approx_fps_from_inference_mean": round(1000.0 / inf_stats["mean"], 2) if inf_stats["mean"] > 0 else None,
        "approx_fps_from_wall_mean": round(1000.0 / wall_stats["mean"], 2) if wall_stats["mean"] > 0 else None,
        "memory_mb": {
            "before_load": mem_before,
            "after_first_infer": mem_after_first,
            "after_timed_runs": mem_after_runs,
        },
        "conf_015_summary": {
            "total_detections": len(dets_main),
            "per_class_counts": counts_main,
            "three_wheeler_count": counts_main.get("Three-wheeler", 0),
            "two_wheeler_count": counts_main.get("Two-wheeler", 0),
            "detections": dets_main,
        },
        "conf_010_summary": {
            "repeats": 5,
            "inference_ms": stats_summary(c10_inf),
            "wall_ms": stats_summary(c10_wall),
            "total_detections": len(dets_010),
            "per_class_counts": counts_010,
            "three_wheeler_count": counts_010.get("Three-wheeler", 0),
            "two_wheeler_count": counts_010.get("Two-wheeler", 0),
            "detections": dets_010,
        },
    }


def main():
    GPU_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # 1. Verify source model before anything
    src_hash = sha256_file(SRC_PT)
    assert src_hash == EXPECTED_PT_SHA256, f"Source PT hash mismatch: {src_hash}"
    print(f"Verified source PT SHA-256: {src_hash}")

    wmi = get_wmi_info()
    print("WMI Battery:", wmi["battery"])
    print("WMI VideoController:", wmi["video_controller"])

    core = ov.Core()
    ov_devices = {}
    for dev in list(core.available_devices) + (["GPU.0"] if "GPU" in core.available_devices else []):
        props = {}
        for k in ["FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "DEVICE_TYPE", "GPU_DEVICE_TOTAL_MEM_SIZE", "OPTIMIZATION_CAPABILITIES", "GPU_EXECUTION_UNITS_COUNT"]:
            try:
                v = core.get_property(dev, k)
                props[k] = [str(x) for x in v] if isinstance(v, (list, tuple)) else (int(v) if isinstance(v, int) else str(v))
            except Exception:
                pass
        ov_devices[dev] = props

    # 2. Isolated copy + OpenVINO FP16 export ONLY inside evaluation/uvh26/intel_gpu/
    shutil.copy2(SRC_PT, ISOLATED_PT)
    assert sha256_file(ISOLATED_PT) == EXPECTED_PT_SHA256
    ov_export_dir = GPU_DIR / "UVH-26-MV-YOLOv11-S_openvino_model"
    export_info = {"export_dir": str(ov_export_dir), "precision": "FP16", "imgsz": 640, "dynamic": False}

    if not (ov_export_dir / "UVH-26-MV-YOLOv11-S.xml").exists():
        print("Exporting isolated copy to OpenVINO FP16 IR inside evaluation/uvh26/intel_gpu/ ...")
        t_exp0 = time.perf_counter()
        exp_model = YOLO(str(ISOLATED_PT))
        exported_path = exp_model.export(format="openvino", imgsz=640, half=True, dynamic=False)
        export_info["export_seconds"] = round(time.perf_counter() - t_exp0, 3)
        export_info["exported_path_returned"] = str(exported_path)
    else:
        export_info["export_seconds"] = "already_present"

    xml_path = ov_export_dir / "UVH-26-MV-YOLOv11-S.xml"
    bin_path = ov_export_dir / "UVH-26-MV-YOLOv11-S.bin"
    export_info["xml_size_bytes"] = xml_path.stat().st_size
    export_info["bin_size_bytes"] = bin_path.stat().st_size
    export_info["xml_sha256"] = sha256_file(xml_path)
    export_info["bin_sha256"] = sha256_file(bin_path)
    print(f"Exported OpenVINO FP16 IR: xml={export_info['xml_size_bytes']} B, bin={export_info['bin_size_bytes']} B")

    frame960 = extract_frame6()

    # 3. Benchmarks
    benchmarks = {}

    print("\n--- Benchmarking PyTorch CPU (.pt, default imgsz=640) ---")
    benchmarks["pytorch_cpu_pt"] = benchmark_yolo(ISOLATED_PT, "cpu", frame960, conf_main=0.15, n_warmup=3, n_runs=15, is_ov=False)
    print("PyTorch CPU summary:", benchmarks["pytorch_cpu_pt"]["inference_ms"], "FPS(wall):", benchmarks["pytorch_cpu_pt"]["approx_fps_from_wall_mean"])

    print("\n--- Benchmarking OpenVINO FP16 on CPU ---")
    benchmarks["openvino_fp16_cpu"] = benchmark_yolo(ov_export_dir, "cpu", frame960, conf_main=0.15, n_warmup=3, n_runs=15, is_ov=True)
    print("OV CPU summary:", benchmarks["openvino_fp16_cpu"]["inference_ms"], "FPS(wall):", benchmarks["openvino_fp16_cpu"]["approx_fps_from_wall_mean"], "exec:", benchmarks["openvino_fp16_cpu"]["ov_runtime_properties"])

    print("\n--- Benchmarking OpenVINO FP16 on Intel GPU.0 (device='xpu:0') ---")
    try:
        benchmarks["openvino_fp16_intel_gpu0"] = benchmark_yolo(ov_export_dir, "xpu:0", frame960, conf_main=0.15, n_warmup=3, n_runs=15, is_ov=True)
        print("OV GPU.0 summary:", benchmarks["openvino_fp16_intel_gpu0"]["inference_ms"], "FPS(wall):", benchmarks["openvino_fp16_intel_gpu0"]["approx_fps_from_wall_mean"], "exec:", benchmarks["openvino_fp16_intel_gpu0"]["ov_runtime_properties"])

        # Save visual inspection images for GPU output
        cv2.imwrite(
            str(GPU_DIR / "gpu_fp16_conf015.jpg"),
            draw_annotated(
                frame960,
                benchmarks["openvino_fp16_intel_gpu0"]["conf_015_summary"]["detections"],
                f"UVH-26 OpenVINO FP16 GPU.0 | conf=0.15 iou=0.60 agnostic=True | total={benchmarks['openvino_fp16_intel_gpu0']['conf_015_summary']['total_detections']}",
            ),
        )
        cv2.imwrite(
            str(GPU_DIR / "gpu_fp16_conf010.jpg"),
            draw_annotated(
                frame960,
                benchmarks["openvino_fp16_intel_gpu0"]["conf_010_summary"]["detections"],
                f"UVH-26 OpenVINO FP16 GPU.0 | conf=0.10 iou=0.60 agnostic=True | total={benchmarks['openvino_fp16_intel_gpu0']['conf_010_summary']['total_detections']}",
            ),
        )
    except Exception as e:
        benchmarks["openvino_fp16_intel_gpu0"] = {
            "status": "FAILED",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        print("OV GPU.0 FAILED:", e)

    # Confirm models/uvh26 directory contains only original .pt untouched
    uvh_dir_files = sorted(p.name for p in SRC_PT.parent.iterdir())
    assert uvh_dir_files == ["UVH-26-MV-YOLOv11-S.pt"], f"Unexpected files in models/uvh26: {uvh_dir_files}"
    assert sha256_file(SRC_PT) == EXPECTED_PT_SHA256

    payload = {
        "frame_index": 6,
        "frame_sha256": EXPECTED_FRAME6_SHA256,
        "image_dimensions": "960x540",
        "hardware": wmi,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_xpu_available": hasattr(torch, "xpu") and torch.xpu.is_available(),
            "openvino": ov.__version__,
        },
        "openvino_devices": ov_devices,
        "export_info": export_info,
        "benchmarks": benchmarks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
