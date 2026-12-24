"""Phase 6 Stage 2 Step 4b: Sequential Hardware Benchmark for YOLO26n & Comparative Summary.

Benchmarks YOLO26n in isolated sequential subprocess workers (to match UVH-26 isolation and
prevent Windows OpenVINO C++ teardown races) across:
- OpenVINO GPU.0 (`yolo26n_640_openvino_model`, EXECUTION_DEVICES verified == ['GPU.0'])
- OpenVINO CPU
- OpenVINO AUTO
- PyTorch FP32 CPU (`yolo26n.pt` raw model vs full Ultralytics `predict()` pipeline)

Merges verified UVH-26 metrics from `stage2_hardware_benchmarks.json` cleanly and saves
`stage2/performance_benchmark.json`.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"

import cv2
import numpy as np
import openvino as ov
import psutil
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

from step4_hardware_benchmarks import get_battery_state, load_images, stats_ms

PROJ_ROOT = Path(__file__).resolve().parents[5]
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
OV_CACHE_DIR = STAGE2_DIR / "ov_cache"
LOG_FILE = STAGE2_DIR / "logs" / "stage2_execution.log"

YOLO26N_PT = PROJ_ROOT / "models" / "object_detection" / "yolo26n.pt"
YOLO26N_OV_DIR = PROJ_ROOT / "models" / "object_detection" / "yolo26n_640_openvino_model"
YOLO26N_OV_XML = YOLO26N_OV_DIR / "yolo26n.xml"
YOLO26N_OV_BIN = YOLO26N_OV_DIR / "yolo26n.bin"
VEH_CIDS_ARR = np.array([2, 3, 5, 7], dtype=np.int32)


def decode_y26_fast(raw_out: np.ndarray, orig_hw: tuple[int, int], conf_th: float = 0.25, iou_th: float = 0.45, max_det: int = 300) -> int:
    arr = raw_out[0].T
    cls_scores = arr[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(arr)), cls_ids]
    mask = (scores > conf_th) & np.isin(cls_ids, VEH_CIDS_ARR)
    if not np.any(mask):
        return 0
    arr_f = arr[mask]
    sc_f = scores[mask]
    cid_f = cls_ids[mask].astype(np.float32) * 4096.0
    boxes_cv = np.column_stack([
        arr_f[:, 0] - arr_f[:, 2] * 0.5 + cid_f,
        arr_f[:, 1] - arr_f[:, 3] * 0.5 + cid_f,
        arr_f[:, 2],
        arr_f[:, 3],
    ]).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes_cv, sc_f.tolist(), conf_th, iou_th)
    if len(idxs) == 0:
        return 0
    idxs = np.array(idxs).reshape(-1)
    order = np.argsort(-sc_f[idxs], kind="stable")[:max_det]
    sel = arr_f[idxs[order]]
    xyxy_lb = np.column_stack([
        sel[:, 0] - sel[:, 2] * 0.5,
        sel[:, 1] - sel[:, 3] * 0.5,
        sel[:, 0] + sel[:, 2] * 0.5,
        sel[:, 1] + sel[:, 3] * 0.5,
    ]).astype(np.float32)
    _ = scale_boxes((640, 640), xyxy_lb, orig_hw)
    return int(len(sel))


def run_y26_ov(device_name: str, images: list[tuple[str, np.ndarray]], n_passes: int = 3, n_sustained: int = 50) -> tuple[dict[str, Any], tuple[Any, ...]]:
    bat_before = get_battery_state()
    proc = psutil.Process(os.getpid())
    rss_before = round(proc.memory_info().rss / 1024**2, 2)
    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    t_l0 = time.perf_counter()
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    ov_m = core.read_model(model=str(YOLO26N_OV_XML), weights=str(YOLO26N_OV_BIN))
    cfg: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
    if "GPU" in device_name or device_name == "AUTO":
        cfg["GPU_HOST_TASK_PRIORITY"] = "HIGH"
        cfg["GPU_QUEUE_PRIORITY"] = "HIGH"
    cm = core.compile_model(ov_m, device_name=device_name, config=cfg)
    req = cm.create_infer_request()
    load_ms = round((time.perf_counter() - t_l0) * 1000.0, 2)

    exec_devs = list(cm.get_property("EXECUTION_DEVICES"))
    try:
        prec = str(cm.get_property("INFERENCE_PRECISION_HINT"))
    except Exception:
        prec = "unavailable"
    try:
        from_cache = str(cm.get_property("LOADED_FROM_CACHE"))
    except Exception:
        from_cache = "unavailable"

    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    inp = np.empty((1, 3, 640, 640), dtype=np.float32)

    _, im0 = images[0]
    t_c0 = time.perf_counter()
    limg = lb(image=im0)
    rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
    np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
    r0 = next(iter(req.infer({0: inp}).values()))
    _ = decode_y26_fast(r0, im0.shape[:2])
    cold_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)

    for _ in range(10):
        _ = req.infer({0: inp})

    pre_l, inf_l, post_l, tot_l = [], [], [], []
    det_total = 0
    for _ in range(n_passes):
        for _fk, im in images:
            t0 = time.perf_counter()
            tp0 = time.perf_counter()
            limg = lb(image=im)
            rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
            np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
            pre_ms = (time.perf_counter() - tp0) * 1000.0

            ti0 = time.perf_counter()
            raw = next(iter(req.infer({0: inp}).values()))
            inf_ms = (time.perf_counter() - ti0) * 1000.0

            tpo0 = time.perf_counter()
            det_total += decode_y26_fast(raw, im.shape[:2])
            post_ms = (time.perf_counter() - tpo0) * 1000.0

            tot_ms = (time.perf_counter() - t0) * 1000.0
            pre_l.append(pre_ms)
            inf_l.append(inf_ms)
            post_l.append(post_ms)
            tot_l.append(tot_ms)

    sust = []
    for _ in range(n_sustained):
        ti0 = time.perf_counter()
        _ = req.infer({0: inp})
        sust.append((time.perf_counter() - ti0) * 1000.0)

    gpu_mem = None
    if any("GPU" in d for d in exec_devs):
        try:
            gpu_mem = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
        except Exception:
            pass

    rss_after = round(proc.memory_info().rss / 1024**2, 2)
    peak_wset = round(getattr(proc.memory_info(), "peak_wset", 0) / 1024**2, 2)
    bat_after = get_battery_state()

    res = {
        "backend": f"YOLO26n_OpenVINO_{device_name}",
        "requested_device": device_name,
        "execution_devices": exec_devs,
        "cpu_fallback": ("GPU" in device_name and not any("GPU" in d for d in exec_devs)),
        "loaded_from_cache": from_cache,
        "precision_hint": prec,
        "battery_before": bat_before,
        "battery_after": bat_after,
        "load_compile_ms": load_ms,
        "cold_first_infer_ms": cold_ms,
        "passes": n_passes,
        "frames_per_pass": len(images),
        "total_iterations": len(tot_l),
        "total_detections": det_total,
        "preprocess_ms": stats_ms(pre_l),
        "inference_ms": stats_ms(inf_l),
        "postprocess_ms": stats_ms(post_l),
        "end_to_end_ms": stats_ms(tot_l),
        "effective_end_to_end_fps": round(1000.0 / float(np.mean(tot_l)), 3),
        "pure_inference_fps": round(1000.0 / float(np.mean(inf_l)), 3),
        "sustained_50iter_infer_ms": stats_ms(sust),
        "sustained_single_frame_infer_fps": round(1000.0 / float(np.mean(sust)), 3),
        "memory": {
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "peak_wset_mb": peak_wset,
            "gpu_memory_after": gpu_mem,
        },
    }
    return res, (req, cm, ov_m, core)


def run_y26_pytorch_cpu(images: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    bat_before = get_battery_state()
    proc = psutil.Process(os.getpid())
    rss_before = round(proc.memory_info().rss / 1024**2, 2)

    t_l0 = time.perf_counter()
    y = YOLO(str(YOLO26N_PT), task="detect")
    m = y.model.cpu().eval()
    load_ms = round((time.perf_counter() - t_l0) * 1000.0, 2)

    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    inp = np.empty((1, 3, 640, 640), dtype=np.float32)

    # Warmup 3x on raw and predict
    _, im0 = images[0]
    with torch.no_grad():
        for _ in range(3):
            _ = y.predict(im0, conf=0.25, iou=0.45, imgsz=640, classes=[2, 3, 5, 7], device="cpu", verbose=False)

        pre_l, inf_l, post_l, tot_l = [], [], [], []
        full_pipe_l = []
        for _fk, im in images:
            t0 = time.perf_counter()
            tp0 = time.perf_counter()
            limg = lb(image=im)
            rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
            np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
            t_in = torch.from_numpy(inp)
            pre_ms = (time.perf_counter() - tp0) * 1000.0

            ti0 = time.perf_counter()
            out = m(t_in)
            raw = (out[0] if isinstance(out, (tuple, list)) else out).cpu().numpy()
            inf_ms = (time.perf_counter() - ti0) * 1000.0

            tpo0 = time.perf_counter()
            _ = decode_y26_fast(raw, im.shape[:2])
            post_ms = (time.perf_counter() - tpo0) * 1000.0
            tot_ms = (time.perf_counter() - t0) * 1000.0
            pre_l.append(pre_ms)
            inf_l.append(inf_ms)
            post_l.append(post_ms)
            tot_l.append(tot_ms)

            tf0 = time.perf_counter()
            _ = y.predict(im, conf=0.25, iou=0.45, imgsz=640, classes=[2, 3, 5, 7], device="cpu", verbose=False)
            full_pipe_l.append((time.perf_counter() - tf0) * 1000.0)

    rss_after = round(proc.memory_info().rss / 1024**2, 2)
    peak_wset = round(getattr(proc.memory_info(), "peak_wset", 0) / 1024**2, 2)
    bat_after = get_battery_state()
    return {
        "backend": "YOLO26n_PyTorch_FP32_CPU",
        "requested_device": "cpu",
        "execution_devices": ["CPU (PyTorch)"],
        "battery_before": bat_before,
        "battery_after": bat_after,
        "load_compile_ms": load_ms,
        "passes": 1,
        "frames_per_pass": len(images),
        "preprocess_ms": stats_ms(pre_l),
        "inference_ms": stats_ms(inf_l),
        "postprocess_ms": stats_ms(post_l),
        "end_to_end_static640_ms": stats_ms(tot_l),
        "effective_end_to_end_static640_fps": round(1000.0 / float(np.mean(tot_l)), 3),
        "pure_inference_fps": round(1000.0 / float(np.mean(inf_l)), 3),
        "ultralytics_predict_rect_true_full_pipeline_ms": stats_ms(full_pipe_l),
        "ultralytics_predict_rect_true_fps": round(1000.0 / float(np.mean(full_pipe_l)), 3),
        "memory": {
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "peak_wset_mb": peak_wset,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:
        pass

    if args.worker:
        images = load_images()
        ov_handles = None
        if args.worker == "gpu0":
            res, ov_handles = run_y26_ov("GPU.0", images)
        elif args.worker == "cpu":
            res, ov_handles = run_y26_ov("CPU", images)
        elif args.worker == "auto":
            res, ov_handles = run_y26_ov("AUTO", images)
        elif args.worker == "pytorch_cpu":
            res = run_y26_pytorch_cpu(images)
        else:
            raise ValueError(args.worker)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[Y26 WORKER {args.worker}] devs={res['execution_devices']} inf_mean={res['inference_ms']['mean']}ms", flush=True)
        if ov_handles is not None:
            req, cm, ov_m, core = ov_handles
            ov_handles = None
            del req
            gc.collect()
            del cm
            gc.collect()
            del ov_m
            gc.collect()
            del core
            gc.collect()
        return

    work_tmp = Path(__file__).resolve().parent / "_bench_y26_tmp"
    work_tmp.mkdir(parents=True, exist_ok=True)
    bat_init = get_battery_state()
    env = os.environ.copy()
    env["OPENVINO_TELEMETRY_ENABLED"] = "0"

    y26_res: dict[str, Any] = {}
    for bkey in ["gpu0", "cpu", "auto", "pytorch_cpu"]:
        out_p = work_tmp / f"y26_{bkey}.json"
        if out_p.exists():
            out_p.unlink()
        print(f"-> Launching YOLO26n isolated worker: {bkey}...", flush=True)
        cp = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", bkey, "--out", str(out_p)], env=env, check=False)
        if not out_p.exists():
            raise RuntimeError(f"YOLO26n worker {bkey} failed exit={cp.returncode}")
        y26_res[bkey] = json.loads(out_p.read_text(encoding="utf-8"))

    uvh_bench = json.loads((STAGE2_DIR / "stage2_hardware_benchmarks.json").read_text(encoding="utf-8"))
    perf_out = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "power_condition_note": uvh_bench["power_condition_note"],
        "system_info": {
            "cpu_physical_cores": uvh_bench["cpu_physical_cores"],
            "cpu_logical_cores": uvh_bench["cpu_logical_cores"],
            "total_system_ram_gb": uvh_bench["total_system_ram_gb"],
            "uvh26_battery": uvh_bench["initial_battery_state"],
            "yolo26n_battery": bat_init,
        },
        "uvh26": uvh_bench["backends"],
        "yolo26n": {
            "openvino_gpu0": y26_res["gpu0"],
            "openvino_cpu": y26_res["cpu"],
            "openvino_auto": y26_res["auto"],
            "pytorch_fp32_cpu": y26_res["pytorch_cpu"],
        },
        "comparative_summary": {
            "uvh26_gpu0_end2end_ms_mean": uvh_bench["backends"]["openvino_fp16_gpu0"]["end_to_end_ms"]["mean"],
            "uvh26_gpu0_end2end_fps": uvh_bench["backends"]["openvino_fp16_gpu0"]["effective_end_to_end_fps"],
            "uvh26_ov_cpu_end2end_fps": uvh_bench["backends"]["openvino_fp16_cpu"]["effective_end_to_end_fps"],
            "uvh26_pt_cpu_end2end_fps": uvh_bench["backends"]["pytorch_fp32_cpu"]["effective_end_to_end_fps"],
            "yolo26n_gpu0_end2end_ms_mean": y26_res["gpu0"]["end_to_end_ms"]["mean"],
            "yolo26n_gpu0_end2end_fps": y26_res["gpu0"]["effective_end_to_end_fps"],
            "yolo26n_ov_cpu_end2end_fps": y26_res["cpu"]["effective_end_to_end_fps"],
            "yolo26n_pt_cpu_rect_true_fps": y26_res["pytorch_cpu"]["ultralytics_predict_rect_true_fps"],
            "yolo26n_vs_uvh26_gpu0_latency_ratio": round(
                uvh_bench["backends"]["openvino_fp16_gpu0"]["inference_ms"]["mean"] / max(1e-6, y26_res["gpu0"]["inference_ms"]["mean"]), 2
            ),
        },
    }
    (STAGE2_DIR / "performance_benchmark.json").write_text(json.dumps(perf_out, indent=2), encoding="utf-8")
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] Saved performance_benchmark.json | YOLO26n GPU0={y26_res['gpu0']['effective_end_to_end_fps']} FPS | OV CPU={y26_res['cpu']['effective_end_to_end_fps']} FPS\n")
    print("Saved stage2/performance_benchmark.json cleanly!", flush=True)


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable(file=sys.stdout)
    main()
