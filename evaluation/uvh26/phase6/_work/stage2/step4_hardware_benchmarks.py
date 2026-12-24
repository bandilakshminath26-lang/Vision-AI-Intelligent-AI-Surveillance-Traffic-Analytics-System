"""Phase 6 Stage 2 Step 4: Sequential Hardware & Runtime Benchmarks.

Benchmarks UVH-26 (YOLOv11-S) sequentially on:
1. OpenVINO FP16 on Intel GPU (GPU.0)
2. OpenVINO FP16 on CPU
3. OpenVINO FP16 with AUTO device selection
4. PyTorch FP32 on CPU (.pt)

Records Win32_Battery power state before/after each run, load/compile time,
cold first inference, warmup, 3x44-frame (132 iter) passes for OpenVINO (1x44 for PyTorch CPU),
sustained 50-iter GPU.0 / CPU pass, pre/infer/post ms statistics (mean/median/p90/p95/min/max),
effective FPS, peak working-set RAM, EXECUTION_DEVICES, and GPU memory statistics.

Saves `stage2/stage2_hardware_benchmarks.json`.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openvino as ov
import psutil
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir(), f"Unexpected PROJ_ROOT: {PROJ_ROOT}"

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
OV_CACHE_DIR = STAGE2_DIR / "ov_cache"
OV_MODEL_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
OV_XML = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.xml"
OV_BIN = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.bin"
PT_MODEL_PATH = PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"


def get_battery_state() -> dict[str, Any]:
    """Query Win32_Battery status cleanly on Windows."""
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress",
            ],
            text=True,
            timeout=10,
        ).strip()
        if out:
            data = json.loads(out)
            if isinstance(data, list):
                data = data[0]
            status = int(data.get("BatteryStatus", 0))
            return {
                "BatteryStatus": status,
                "power_source": "AC" if status == 2 else ("Battery" if status == 1 else f"Other({status})"),
                "EstimatedChargeRemaining": int(data.get("EstimatedChargeRemaining", -1)),
            }
    except Exception as exc:
        return {"error": str(exc)}
    return {"error": "No battery info"}


def stats_ms(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "std": round(float(np.std(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def decode_fast(raw_out: np.ndarray, orig_hw: tuple[int, int], conf_th: float = 0.10, iou_th: float = 0.60, max_det: int = 1000) -> int:
    arr = raw_out[0].T
    cls_scores = arr[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(arr)), cls_ids]
    mask = scores > conf_th
    if not np.any(mask):
        return 0
    arr_f = arr[mask]
    sc_f = scores[mask]
    boxes_cv = np.column_stack([
        arr_f[:, 0] - arr_f[:, 2] * 0.5,
        arr_f[:, 1] - arr_f[:, 3] * 0.5,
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


def bench_openvino_device(
    device_name: str,
    images: list[tuple[str, np.ndarray]],
    n_passes: int = 3,
    n_sustained: int = 50,
) -> dict[str, Any]:
    bat_before = get_battery_state()
    proc = psutil.Process(os.getpid())
    rss_before_mb = round(proc.memory_info().rss / 1024**2, 2)

    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    ov_model = core.read_model(model=str(OV_XML), weights=str(OV_BIN))
    cfg: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
    if "GPU" in device_name or device_name == "AUTO":
        cfg["GPU_HOST_TASK_PRIORITY"] = "HIGH"
        cfg["GPU_QUEUE_PRIORITY"] = "HIGH"
    print(f"  [{device_name}] compiling...", flush=True)
    cm = core.compile_model(ov_model, device_name=device_name, config=cfg)
    req = cm.create_infer_request()
    load_compile_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    print(f"  [{device_name}] compiled in {load_compile_ms}ms, devs={list(cm.get_property('EXECUTION_DEVICES'))}", flush=True)

    exec_devs = list(cm.get_property("EXECUTION_DEVICES"))
    try:
        loaded_from_cache = str(cm.get_property("LOADED_FROM_CACHE"))
    except Exception:
        loaded_from_cache = "unavailable"
    try:
        prec_hint = str(cm.get_property("INFERENCE_PRECISION_HINT"))
    except Exception:
        prec_hint = "unavailable"

    try:
        gpu_mem_before = core.get_property("GPU", "GPU_MEMORY_STATISTICS") if any("GPU" in d for d in exec_devs) else None
    except Exception as exc:
        gpu_mem_before = {"error": str(exc)}

    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    inp = np.empty((1, 3, 640, 640), dtype=np.float32)

    # Cold first inference
    _, im0 = images[0]
    t_c0 = time.perf_counter()
    limg = lb(image=im0)
    rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
    np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
    raw0 = next(iter(req.infer({0: inp}).values()))
    _ = decode_fast(raw0, im0.shape[:2])
    cold_first_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
    print(f"  [{device_name}] cold_first={cold_first_ms}ms, warming up 10x...", flush=True)

    # 10 warmups
    t_w0 = time.perf_counter()
    for _ in range(10):
        _ = req.infer({0: inp})
    warmup_10_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)

    print(f"  [{device_name}] running {n_passes} passes x {len(images)} frames...", flush=True)
    pre_list, inf_list, post_list, tot_list = [], [], [], []
    det_total = 0
    for _pass in range(n_passes):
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
            det_total += decode_fast(raw, im.shape[:2])
            post_ms = (time.perf_counter() - tpo0) * 1000.0

            tot_ms = (time.perf_counter() - t0) * 1000.0
            pre_list.append(pre_ms)
            inf_list.append(inf_ms)
            post_list.append(post_ms)
            tot_list.append(tot_ms)

    print(f"  [{device_name}] passes done, running {n_sustained} sustained iters...", flush=True)
    # Sustained single-frame pass (no image switching)
    sust_inf = []
    for _ in range(n_sustained):
        ti0 = time.perf_counter()
        _ = req.infer({0: inp})
        sust_inf.append((time.perf_counter() - ti0) * 1000.0)

    print(f"  [{device_name}] collecting stats & releasing...", flush=True)

    gpu_mem_after = None
    if any("GPU" in d for d in exec_devs):
        try:
            gpu_mem_after = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
            print(f"  [{device_name}] got gpu_mem_after", flush=True)
        except Exception:
            pass

    rss_after_mb = round(proc.memory_info().rss / 1024**2, 2)
    peak_wset_mb = round(getattr(proc.memory_info(), "peak_wset", 0) / 1024**2, 2)
    bat_after = get_battery_state()
    print(f"  [{device_name}] got bat_after, building dict...", flush=True)

    res = {
        "backend": f"OpenVINO_FP16_{device_name}",
        "requested_device": device_name,
        "execution_devices": exec_devs,
        "cpu_fallback": not any("GPU" in d for d in exec_devs) if "GPU" in device_name else False,
        "loaded_from_cache": loaded_from_cache,
        "precision_hint": prec_hint,
        "battery_before": bat_before,
        "battery_after": bat_after,
        "load_compile_ms": load_compile_ms,
        "cold_first_infer_ms": cold_first_ms,
        "warmup_10_iters_ms": warmup_10_ms,
        "passes": n_passes,
        "frames_per_pass": len(images),
        "total_iterations": len(tot_list),
        "total_detections_across_passes": det_total,
        "preprocess_ms": stats_ms(pre_list),
        "inference_ms": stats_ms(inf_list),
        "postprocess_ms": stats_ms(post_list),
        "end_to_end_ms": stats_ms(tot_list),
        "effective_end_to_end_fps": round(1000.0 / float(np.mean(tot_list)), 3),
        "pure_inference_fps": round(1000.0 / float(np.mean(inf_list)), 3),
        "sustained_50iter_single_frame_infer_ms": stats_ms(sust_inf),
        "sustained_single_frame_infer_fps": round(1000.0 / float(np.mean(sust_inf)), 3),
        "memory": {
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": rss_after_mb,
            "peak_wset_mb": peak_wset_mb,
            "avail_system_ram_mb": round(psutil.virtual_memory().available / 1024**2, 1),
            "gpu_memory_before": gpu_mem_before,
            "gpu_memory_after": gpu_mem_after,
        },
    }
    return res, (req, cm, ov_model, core)


def bench_pytorch_cpu(images: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    bat_before = get_battery_state()
    proc = psutil.Process(os.getpid())
    rss_before_mb = round(proc.memory_info().rss / 1024**2, 2)

    t_load0 = time.perf_counter()
    yolo_pt = YOLO(str(PT_MODEL_PATH), task="detect")
    pt_model = yolo_pt.model.cpu().eval()
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    inp = np.empty((1, 3, 640, 640), dtype=np.float32)

    _, im0 = images[0]
    with torch.no_grad():
        t_c0 = time.perf_counter()
        limg = lb(image=im0)
        rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
        np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
        out0 = pt_model(torch.from_numpy(inp))
        raw0 = (out0[0] if isinstance(out0, (tuple, list)) else out0).cpu().numpy()
        _ = decode_fast(raw0, im0.shape[:2])
        cold_first_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)

        # 3 warmups
        t_w0 = time.perf_counter()
        for _ in range(3):
            _ = pt_model(torch.from_numpy(inp))
        warmup_3_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)

        pre_list, inf_list, post_list, tot_list = [], [], [], []
        det_total = 0
        for _fk, im in images:
            t0 = time.perf_counter()
            tp0 = time.perf_counter()
            limg = lb(image=im)
            rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
            np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
            t_in = torch.from_numpy(inp)
            pre_ms = (time.perf_counter() - tp0) * 1000.0

            ti0 = time.perf_counter()
            out = pt_model(t_in)
            raw = (out[0] if isinstance(out, (tuple, list)) else out).cpu().numpy()
            inf_ms = (time.perf_counter() - ti0) * 1000.0

            tpo0 = time.perf_counter()
            det_total += decode_fast(raw, im.shape[:2])
            post_ms = (time.perf_counter() - tpo0) * 1000.0

            tot_ms = (time.perf_counter() - t0) * 1000.0
            pre_list.append(pre_ms)
            inf_list.append(inf_ms)
            post_list.append(post_ms)
            tot_list.append(tot_ms)

    rss_after_mb = round(proc.memory_info().rss / 1024**2, 2)
    peak_wset_mb = round(getattr(proc.memory_info(), "peak_wset", 0) / 1024**2, 2)
    bat_after = get_battery_state()

    res = {
        "backend": "PyTorch_FP32_CPU",
        "requested_device": "cpu",
        "execution_devices": ["CPU (PyTorch)"],
        "battery_before": bat_before,
        "battery_after": bat_after,
        "load_compile_ms": load_ms,
        "cold_first_infer_ms": cold_first_ms,
        "warmup_3_iters_ms": warmup_3_ms,
        "passes": 1,
        "frames_per_pass": len(images),
        "total_iterations": len(tot_list),
        "total_detections_across_passes": det_total,
        "preprocess_ms": stats_ms(pre_list),
        "inference_ms": stats_ms(inf_list),
        "postprocess_ms": stats_ms(post_list),
        "end_to_end_ms": stats_ms(tot_list),
        "effective_end_to_end_fps": round(1000.0 / float(np.mean(tot_list)), 3),
        "pure_inference_fps": round(1000.0 / float(np.mean(inf_list)), 3),
        "memory": {
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": rss_after_mb,
            "peak_wset_mb": peak_wset_mb,
            "avail_system_ram_mb": round(psutil.virtual_memory().available / 1024**2, 1),
        },
    }
    del pt_model, yolo_pt
    gc.collect()
    return res


def load_images() -> list[tuple[str, np.ndarray]]:
    gt = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    images: list[tuple[str, np.ndarray]] = []
    for fk, meta in gt["frames"].items():
        im = cv2.imread(str(PROJ_ROOT / meta["source_bmp_path"]))
        assert im is not None
        images.append((fk, im))
    return images


def run_worker(backend_key: str, out_file: Path) -> None:
    images = load_images()
    ov_handles = None
    if backend_key == "gpu0":
        res, ov_handles = bench_openvino_device("GPU.0", images, n_passes=3, n_sustained=50)
    elif backend_key == "cpu":
        res, ov_handles = bench_openvino_device("CPU", images, n_passes=3, n_sustained=50)
    elif backend_key == "auto":
        res, ov_handles = bench_openvino_device("AUTO", images, n_passes=3, n_sustained=50)
    elif backend_key == "pytorch_cpu":
        res = bench_pytorch_cpu(images)
    else:
        raise ValueError(f"Unknown backend_key={backend_key}")
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[WORKER {backend_key}] saved {out_file.name}: end2end mean={res['end_to_end_ms']['mean']}ms ({res['effective_end_to_end_fps']} FPS) | infer mean={res['inference_ms']['mean']}ms | devs={res['execution_devices']}", flush=True)
    if ov_handles is not None:
        req, cm, ov_model, core = ov_handles
        ov_handles = None
        del req
        gc.collect()
        del cm
        gc.collect()
        del ov_model
        gc.collect()
        del core
        gc.collect()


def main() -> None:
    import argparse
    import ctypes
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--only", type=str, default=None, help="Re-run only one backend key and merge existing _bench_tmp JSONs.")
    args = parser.parse_args()

    # Prevent Windows Modern Standby sleep during active benchmarking
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:
        pass

    if args.worker:
        run_worker(args.worker, Path(args.out))
        return

    work_tmp = Path(__file__).resolve().parent / "_bench_tmp"
    work_tmp.mkdir(parents=True, exist_ok=True)
    bat_init = get_battery_state()
    print(f"Initial power state: {bat_init}", flush=True)

    results: dict[str, Any] = {}
    env = os.environ.copy()
    env["OPENVINO_TELEMETRY_ENABLED"] = "0"
    to_run = [args.only] if args.only else ["gpu0", "cpu", "auto", "pytorch_cpu"]
    for bkey in ["gpu0", "cpu", "auto", "pytorch_cpu"]:
        out_p = work_tmp / f"bench_{bkey}.json"
        if bkey in to_run:
            if out_p.exists():
                out_p.unlink()
            print(f"-> Launching isolated worker: {bkey}...", flush=True)
            cp = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", bkey, "--out", str(out_p)], env=env, check=False)
            if not out_p.exists():
                raise RuntimeError(f"Worker {bkey} exited with code {cp.returncode} and produced no JSON output!")
            results[bkey] = json.loads(out_p.read_text(encoding="utf-8"))
            print(f"   Completed {bkey} (exit={cp.returncode}): {results[bkey]['effective_end_to_end_fps']} FPS", flush=True)
        else:
            assert out_p.exists(), f"Missing existing tmp JSON for {bkey}: {out_p}"
            results[bkey] = json.loads(out_p.read_text(encoding="utf-8"))

    gpu_res = results["gpu0"]
    cpu_res = results["cpu"]
    auto_res = results["auto"]
    pt_res = results["pytorch_cpu"]

    payload = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "power_condition_note": (
            "WARNING: Laptop ran on Battery power (BatteryStatus=1) rather than AC mains (BatteryStatus=2) during Stage 2; "
            "all runtimes were executed sequentially under matched battery conditions, so relative backend comparisons are controlled "
            "while absolute wall latencies may reflect battery power-limit throttling vs AC mains."
            if bat_init.get("BatteryStatus") == 1 else "Executed sequentially on AC power."
        ),
        "initial_battery_state": bat_init,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "total_system_ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "backends": {
            "openvino_fp16_gpu0": gpu_res,
            "openvino_fp16_cpu": cpu_res,
            "openvino_fp16_auto": auto_res,
            "pytorch_fp32_cpu": pt_res,
        },
        "gpu0_speedup_vs_ov_cpu_mean": round(cpu_res["end_to_end_ms"]["mean"] / gpu_res["end_to_end_ms"]["mean"], 2),
        "gpu0_speedup_vs_ov_cpu_median": round(cpu_res["end_to_end_ms"]["median"] / gpu_res["end_to_end_ms"]["median"], 2),
        "gpu0_speedup_vs_pytorch_cpu_mean": round(pt_res["end_to_end_ms"]["mean"] / gpu_res["end_to_end_ms"]["mean"], 2),
        "gpu0_speedup_vs_pytorch_cpu_median": round(pt_res["end_to_end_ms"]["median"] / gpu_res["end_to_end_ms"]["median"], 2),
    }
    (STAGE2_DIR / "stage2_hardware_benchmarks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved stage2_hardware_benchmarks.json", flush=True)


if __name__ == "__main__":
    import faulthandler, sys, traceback
    os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"
    faulthandler.enable(file=sys.stdout)
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise
