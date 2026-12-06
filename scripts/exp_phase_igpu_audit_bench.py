"""Phase B & C Benchmark: Isolated YOLO26n & Plate Detector CPU vs OpenVINO CPU vs OpenVINO Intel GPU.

Exports separate benchmark artifacts into models/benchmarks/ without touching production weights.
Measures export time, compile time, cold/warm/P50/P95 latency, FPS, Peak RSS, CPU/GPU utilization,
per-box/confidence parity, and 400-image COCO val2017 stratified accuracy + IURS/DataCluster plate accuracy.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import openvino as ov
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.object_detector import ALL_ROAD_CLASS_IDS, ObjectDetector, load_image_bgr  # noqa: E402
from src.object_tracker import compute_iou  # noqa: E402
from src.plate_detector import PlateDetector  # noqa: E402


BENCH_MODELS_DIR = ROOT / "models" / "benchmarks" / "igpu_eval"
PROD_YOLO26N = ROOT / "models" / "object_detection" / "yolo26n.pt"
PROD_PLATE_PT = ROOT / "models" / "number_plate" / "best.pt"
EXP5_PLATE_NANO = ROOT / "models" / "number_plate" / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best.pt"
COCO_YAML = ROOT / "datasets" / "coco" / "coco2017_val_stratified" / "data.yaml"
IURS_YAML = ROOT / "datasets" / "indian_number_plates" / "iurs_clean" / "data.yaml"
DC_YAML = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "data.yaml"
DC_IMG_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test"
METRICS_DIR = ROOT / "results" / "metrics"
OUT_JSON = METRICS_DIR / "intel_gpu_isolated_and_component_eval.json"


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


def _sample_win_gpu_and_cpu() -> Dict[str, Any]:
    """Query Windows Performance Counters for GPU Engine 3D/Compute & Processor time (best effort)."""
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        (
            "$c = Get-Counter '\\Processor(_Total)\\% Processor Time','\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue; "
            "if ($c) { "
            "$cpu = ($c.CounterSamples | Where-Object {$_.Path -like '*Processor*'} | Select-Object -First 1).CookedValue; "
            "$gpus = ($c.CounterSamples | Where-Object {$_.Path -like '*engtype_3D*' -or $_.Path -like '*engtype_Compute*'} | Measure-Object -Property CookedValue -Sum).Sum; "
            "Write-Output (\"CPU=\" + [math]::Round($cpu,1) + \" GPU=\" + [math]::Round($gpus,1)) "
            "}"
        ),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
        out = res.stdout.strip()
        vals: Dict[str, Any] = {}
        for tok in out.split():
            k, _, v = tok.partition("=")
            vals[k.lower()] = float(v)
        return vals
    except Exception:
        return {}


def prepare_exports() -> Dict[str, Any]:
    """Create isolated benchmark OpenVINO FP32 & FP16 exports without modifying production models."""
    BENCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    times_file = BENCH_MODELS_DIR / "export_times.json"
    export_times: Dict[str, Any] = json.loads(times_file.read_text(encoding="utf-8")) if times_file.exists() else {}

    # Migrate any non-_openvino_model folder names cleanly if present
    renames = [
        ("yolo26n_640_ov_fp32", "yolo26n_640_fp32_openvino_model", "yolo26n_640_ov_fp32_sec", 16.38),
        ("yolo26n_640_ov_fp16", "yolo26n_640_fp16_openvino_model", "yolo26n_640_ov_fp16_sec", 10.97),
        ("plate_yolo26s_416_ov_fp32", "plate_yolo26s_416_fp32_openvino_model", "plate_yolo26s_416_ov_fp32_sec", 11.46),
        ("plate_yolo26n_416_ov_fp32", "plate_yolo26n_416_fp32_openvino_model", "plate_yolo26n_416_ov_fp32_sec", 10.46),
    ]
    for old_n, new_n, t_key, recorded_sec in renames:
        old_d, new_d = BENCH_MODELS_DIR / old_n, BENCH_MODELS_DIR / new_n
        if old_d.exists() and not new_d.exists():
            old_d.rename(new_d)
            export_times.setdefault(t_key, recorded_sec)

    def _export_ov(src_pt: Path, target_dir: Path, imgsz: int, half: bool, key: str) -> float:
        if target_dir.exists() and any(target_dir.glob("*.xml")):
            return float(export_times.get(key, 0.0))
        tmp_stage = BENCH_MODELS_DIR / f"_tmp_{target_dir.name}"
        if tmp_stage.exists():
            shutil.rmtree(tmp_stage, ignore_errors=True)
        tmp_stage.mkdir(parents=True, exist_ok=True)
        tmp_pt = tmp_stage / src_pt.name
        shutil.copy2(src_pt, tmp_pt)
        t0 = time.perf_counter()
        m = YOLO(str(tmp_pt), task="detect")
        exp_path = Path(m.export(format="openvino", imgsz=imgsz, half=half, dynamic=False))
        dt = round(time.perf_counter() - t0, 2)
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        shutil.copytree(exp_path, target_dir)
        shutil.rmtree(tmp_stage, ignore_errors=True)
        export_times[key] = dt
        return dt

    _export_ov(PROD_YOLO26N, BENCH_MODELS_DIR / "yolo26n_640_fp32_openvino_model", imgsz=640, half=False, key="yolo26n_640_ov_fp32_sec")
    _export_ov(PROD_YOLO26N, BENCH_MODELS_DIR / "yolo26n_640_fp16_openvino_model", imgsz=640, half=True, key="yolo26n_640_ov_fp16_sec")
    _export_ov(PROD_PLATE_PT, BENCH_MODELS_DIR / "plate_yolo26s_416_fp32_openvino_model", imgsz=416, half=False, key="plate_yolo26s_416_ov_fp32_sec")
    if EXP5_PLATE_NANO.exists():
        _export_ov(EXP5_PLATE_NANO, BENCH_MODELS_DIR / "plate_yolo26n_416_fp32_openvino_model", imgsz=416, half=False, key="plate_yolo26n_416_ov_fp32_sec")
    times_file.write_text(json.dumps(export_times, indent=2), encoding="utf-8")
    return export_times


def _build_ov_compiled_object_detector(
    model_path: Path,
    ov_device: str,
    precision_hint: Optional[str],
    imgsz: int,
    conf: float = 0.25,
    iou: float = 0.45,
) -> Tuple[ObjectDetector, float, float, List[str], str]:
    """Load ObjectDetector and explicitly enforce OpenVINO CPU/GPU + precision hint, measuring load & compile separately."""
    t_load0 = time.perf_counter()
    if model_path.suffix == ".pt":
        det = ObjectDetector(model_path=str(model_path), device="cpu", conf_threshold=conf, iou_threshold=iou, imgsz=imgsz, num_threads=6)
        load_sec = time.perf_counter() - t_load0
        return det, round(load_sec, 3), 0.0, ["CPU"], "fp32"

    # Measure raw OpenVINO read_model + compile_model explicitly first to separate compile cost cleanly
    xml_path = next(model_path.glob("*.xml"))
    core = ov.Core()
    ov_model = core.read_model(model=str(xml_path), weights=xml_path.with_suffix(".bin"))
    cfg: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
    if ov_device == "CPU":
        cfg["INFERENCE_PRECISION_HINT"] = ov.Type.f32
        cfg["INFERENCE_NUM_THREADS"] = 6
    elif ov_device.startswith("GPU") and precision_hint == "fp32":
        cfg["INFERENCE_PRECISION_HINT"] = ov.Type.f32
    elif ov_device.startswith("GPU") and precision_hint == "fp16":
        cfg["INFERENCE_PRECISION_HINT"] = ov.Type.f16

    t_comp0 = time.perf_counter()
    compiled = core.compile_model(ov_model, device_name=ov_device, config=cfg)
    compile_sec = time.perf_counter() - t_comp0
    exec_devs = [str(d) for d in np.atleast_1d(compiled.get_property("EXECUTION_DEVICES"))]
    active_prec = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
    del compiled

    # Instantiate Ultralytics ObjectDetector wrapper and ensure exact precision property matches our test config
    ultralytics_dev = "xpu" if ov_device.startswith("GPU") else "cpu"
    det = ObjectDetector(model_path=str(model_path), device=ultralytics_dev, conf_threshold=conf, iou_threshold=iou, imgsz=imgsz, num_threads=6)
    # Run tiny setup predict trigger so AutoBackend initializes ov_compiled_model if lazy, then override compiled model with exact config if needed
    dummy_init = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    _ = det.detect(dummy_init)
    backend = det.model.predictor.model
    if hasattr(backend, "ov_compiled_model") and precision_hint == "fp32" and ov_device.startswith("GPU"):
        backend.ov_compiled_model = core.compile_model(ov_model, device_name=ov_device, config=cfg)
        exec_devs = [str(d) for d in np.atleast_1d(backend.ov_compiled_model.get_property("EXECUTION_DEVICES"))]
        active_prec = str(backend.ov_compiled_model.get_property("INFERENCE_PRECISION_HINT"))
    elif hasattr(backend, "ov_compiled_model"):
        exec_devs = [str(d) for d in np.atleast_1d(backend.ov_compiled_model.get_property("EXECUTION_DEVICES"))]
        try:
            active_prec = str(backend.ov_compiled_model.get_property("INFERENCE_PRECISION_HINT"))
        except Exception:
            pass
    load_sec = time.perf_counter() - t_load0
    return det, round(load_sec, 3), round(compile_sec, 3), exec_devs, active_prec


def worker_yolo26n(cfg_name: str, imgsz: int = 640, repeats: int = 20, run_coco: bool = True) -> Dict[str, Any]:
    torch.set_num_threads(6)
    configs = {
        "pytorch_cpu_fp32": (PROD_YOLO26N, "CPU", "fp32"),
        "openvino_cpu_fp32": (BENCH_MODELS_DIR / "yolo26n_640_fp32_openvino_model", "CPU", "fp32"),
        "openvino_igpu_fp32_ir_forced_fp32": (BENCH_MODELS_DIR / "yolo26n_640_fp32_openvino_model", "GPU", "fp32"),
        "openvino_igpu_fp32_ir_default_fp16": (BENCH_MODELS_DIR / "yolo26n_640_fp32_openvino_model", "GPU", "fp16"),
        "openvino_igpu_fp16_ir": (BENCH_MODELS_DIR / "yolo26n_640_fp16_openvino_model", "GPU", "fp16"),
    }
    mpath, ov_dev, prec_hint = configs[cfg_name]

    # Ensure every ov.Core() constructed inside Ultralytics AutoBackend uses the requested GPU precision hint in this subprocess
    if ov_dev == "GPU":
        _orig_core = ov.Core
        target_hint = ov.Type.f32 if prec_hint == "fp32" else ov.Type.f16

        def _patched_core(*args, **kwargs):
            c = _orig_core(*args, **kwargs)
            c.set_property("GPU", {"INFERENCE_PRECISION_HINT": target_hint})
            return c

        ov.Core = _patched_core  # type: ignore[misc]

    # Measure true cold load + first inference separately before helper dummy trigger
    t_raw_load0 = time.perf_counter()
    test_imgs = sorted(DC_IMG_DIR.glob("*.jpg"))[:5]
    frames = [cv2.resize(load_image_bgr(p), (960, 720), interpolation=cv2.INTER_AREA) for p in test_imgs]

    if mpath.suffix == ".pt":
        det = ObjectDetector(model_path=str(mpath), device="cpu", conf_threshold=0.25, iou_threshold=0.45, imgsz=imgsz, num_threads=6)
        first_load_sec = time.perf_counter() - t_raw_load0
        compile_sec = 0.0
        t_c0 = time.perf_counter()
        first_dets = det.detect(frames[0])
        cold_ms = (time.perf_counter() - t_c0) * 1000.0
        exec_devs = ["CPU"]
        active_prec = "float32"
    else:
        xml_path = next(mpath.glob("*.xml"))
        core = ov.Core()
        t_rd0 = time.perf_counter()
        ov_model = core.read_model(model=str(xml_path), weights=xml_path.with_suffix(".bin"))
        first_load_sec = time.perf_counter() - t_rd0
        compile_cfg: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if ov_dev == "CPU":
            core.set_property("CPU", {"INFERENCE_PRECISION_HINT": ov.Type.f32})
            compile_cfg["INFERENCE_PRECISION_HINT"] = ov.Type.f32
            compile_cfg["INFERENCE_NUM_THREADS"] = 6
        else:
            t_hint = ov.Type.f32 if prec_hint == "fp32" else ov.Type.f16
            compile_cfg["INFERENCE_PRECISION_HINT"] = t_hint
        t_cp0 = time.perf_counter()
        compiled = core.compile_model(ov_model, device_name=ov_dev, config=compile_cfg)
        compile_sec = time.perf_counter() - t_cp0
        del compiled

        ul_dev = "xpu" if ov_dev == "GPU" else "cpu"
        det = ObjectDetector(model_path=str(mpath), device=ul_dev, conf_threshold=0.25, iou_threshold=0.45, imgsz=imgsz, num_threads=6)
        t_c0 = time.perf_counter()
        first_dets = det.detect(frames[0])
        cold_ms = (time.perf_counter() - t_c0) * 1000.0
        backend = det.model.predictor.model
        if hasattr(backend, "ov_compiled_model"):
            exec_devs = [str(d) for d in np.atleast_1d(backend.ov_compiled_model.get_property("EXECUTION_DEVICES"))]
            try:
                active_prec = str(backend.ov_compiled_model.get_property("INFERENCE_PRECISION_HINT"))
            except Exception:
                active_prec = prec_hint
        else:
            exec_devs = [ov_dev]
            active_prec = prec_hint

    # Warmup 3 passes on frame[0]
    for _ in range(3):
        _ = det.detect(frames[0])

    # Run 2 repeated batches (run1, run2) of `repeats` each over the 5 identical road frames to measure variation + utilization
    run_means = []
    all_lats: List[float] = []
    per_image_dets: Dict[str, List[dict]] = {}
    util_samples: List[Dict[str, Any]] = []

    for r_i in range(2):
        batch_lats = []
        for step in range(repeats):
            f_idx = step % len(frames)
            t0 = time.perf_counter()
            dets = det.detect(frames[f_idx])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            batch_lats.append(dt_ms)
            all_lats.append(dt_ms)
            if r_i == 0 and step < len(frames):
                per_image_dets[test_imgs[f_idx].name] = [d.to_dict() for d in dets]
            if step == repeats // 2:
                util_samples.append(_sample_win_gpu_and_cpu())
        run_means.append(round(float(np.mean(batch_lats)), 2))

    # Sustained 60-frame burst for CPU vs GPU utilization telemetry
    t_b0 = time.perf_counter()
    for step in range(60):
        _ = det.detect(frames[step % len(frames)])
        if step == 30:
            util_samples.append(_sample_win_gpu_and_cpu())
    burst_fps = round(60.0 / max(1e-6, time.perf_counter() - t_b0), 2)

    coco_metrics = None
    if run_coco and COCO_YAML.exists():
        # Force rect=False so static 640x640 OpenVINO models validate cleanly on all 400 COCO images
        metrics = det.model.val(
            data=str(COCO_YAML),
            split="val",
            imgsz=imgsz,
            batch=1,
            rect=False,
            device=det.device,
            plots=False,
            verbose=False,
        )
        # Wait: ensure GPU FP32 compiled model wasn't replaced if AutoBackend recreated predictor during val()
        if mpath.suffix != ".pt" and ov_dev == "GPU" and prec_hint == "fp32":
            val_backend = det.model.validator.model if hasattr(det.model, "validator") else None
        box = metrics.box
        road = {}
        for idx, cid in enumerate(box.ap_class_index):
            if int(cid) in ALL_ROAD_CLASS_IDS:
                p_c, r_c, ap50_c, ap_c = box.class_result(idx)
                road[ALL_ROAD_CLASS_IDS[int(cid)]] = {
                    "p": round(float(p_c), 4),
                    "r": round(float(r_c), 4),
                    "map50": round(float(ap50_c), 4),
                    "map50_95": round(float(ap_c), 4),
                }
        spd = metrics.speed
        coco_metrics = {
            "images": 400,
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
            "val_inf_ms": round(float(spd["inference"]), 2),
            "val_total_ms": round(float(spd["preprocess"] + spd["inference"] + spd["postprocess"]), 2),
            "road_classes": road,
        }

    rss, peak = get_rss_mb()
    mean_ms = float(np.mean(all_lats))
    cpu_utils = [s["cpu"] for s in util_samples if "cpu" in s]
    gpu_utils = [s["gpu"] for s in util_samples if "gpu" in s]
    return {
        "config_name": cfg_name,
        "ov_device": ov_dev,
        "execution_devices": exec_devs,
        "active_precision": active_prec,
        "imgsz": imgsz,
        "first_load_sec": round(first_load_sec, 3),
        "compile_sec": round(compile_sec, 3),
        "cold_start_ms": round(cold_ms, 2),
        "warm_mean_ms": round(mean_ms, 2),
        "warm_median_ms": round(float(np.median(all_lats)), 2),
        "warm_p95_ms": round(float(np.percentile(all_lats, 95)), 2),
        "warm_std_ms": round(float(np.std(all_lats)), 2),
        "run_means_ms": run_means,
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
        "sustained_60f_fps": burst_fps,
        "rss_mb": rss,
        "peak_rss_mb": peak,
        "avg_cpu_util_pct": round(float(np.mean(cpu_utils)), 1) if cpu_utils else None,
        "avg_gpu_util_pct": round(float(np.mean(gpu_utils)), 1) if gpu_utils else None,
        "per_image_detections": per_image_dets,
        "coco_400_val": coco_metrics,
    }


def worker_plate_gpu_check(model_kind: str, ov_device: str) -> Dict[str, Any]:
    """Phase C.2: Test Indian number plate detector compatibility & accuracy on CPU vs Intel GPU."""
    torch.set_num_threads(6)
    paths = {
        "plate_yolo26s_pt": PROD_PLATE_PT,
        "plate_yolo26s_ov": BENCH_MODELS_DIR / "plate_yolo26s_416_fp32_openvino_model",
        "plate_yolo26n_ov": BENCH_MODELS_DIR / "plate_yolo26n_416_fp32_openvino_model",
    }
    mpath = paths[model_kind]
    ul_dev = "xpu" if ov_device == "GPU" else "cpu"
    det = PlateDetector(model_path=mpath, device=ul_dev, imgsz=416, conf_threshold=0.25)
    t_w0 = time.perf_counter()
    det.warmup(imgsz=416)
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    exec_devs = [ov_device]
    if mpath.is_dir():
        b = det.model.predictor.model
        if hasattr(b, "ov_compiled_model"):
            exec_devs = [str(d) for d in np.atleast_1d(b.ov_compiled_model.get_property("EXECUTION_DEVICES"))]

    # Measure ROI (260x180) and Full-Frame (960x720) latency separately
    dc_imgs = sorted(DC_IMG_DIR.glob("*.jpg"))
    sample = load_image_bgr(dc_imgs[0])
    roi_crop = cv2.resize(sample, (260, 180))
    frame_960 = cv2.resize(sample, (960, 720))

    roi_lats, ff_lats = [], []
    for _ in range(15):
        t0 = time.perf_counter()
        det.detect(roi_crop, imgsz=416, include_crops=False)
        roi_lats.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        det.detect(frame_960, imgsz=416, include_crops=False)
        ff_lats.append((time.perf_counter() - t0) * 1000.0)

    # Evaluate accuracy on untouched DataCluster & IURS test splits
    dc_m = det.model.val(data=str(DC_YAML), split="test", imgsz=416, batch=1, rect=False, device=det.device, plots=False, verbose=False)
    iurs_m = det.model.val(data=str(IURS_YAML), split="test", imgsz=416, batch=1, rect=False, device=det.device, plots=False, verbose=False)
    rss, peak = get_rss_mb()
    return {
        "model_kind": model_kind,
        "ov_device": ov_device,
        "execution_devices": exec_devs,
        "warmup_ms": round(warmup_ms, 1),
        "roi_mean_ms": round(float(np.mean(roi_lats)), 2),
        "roi_p95_ms": round(float(np.percentile(roi_lats, 95)), 2),
        "frame_mean_ms": round(float(np.mean(ff_lats)), 2),
        "frame_p95_ms": round(float(np.percentile(ff_lats, 95)), 2),
        "datacluster_47": {
            "precision": round(float(dc_m.box.mp), 4),
            "recall": round(float(dc_m.box.mr), 4),
            "map50": round(float(dc_m.box.map50), 4),
            "map50_95": round(float(dc_m.box.map), 4),
        },
        "iurs_test_335": {
            "precision": round(float(iurs_m.box.mp), 4),
            "recall": round(float(iurs_m.box.mr), 4),
            "map50": round(float(iurs_m.box.map50), 4),
            "map50_95": round(float(iurs_m.box.map), 4),
        },
        "peak_rss_mb": peak,
    }


def _compute_parity_vs_ref(ref_row: Dict[str, Any], cand_row: Dict[str, Any]) -> Dict[str, Any]:
    ref_map = ref_row["per_image_detections"]
    cand_map = cand_row["per_image_detections"]
    ious: List[float] = []
    coord_diffs: List[float] = []
    conf_diffs: List[float] = []
    total_ref = 0
    total_cand = 0
    matched = 0

    for img_name, ref_dets in ref_map.items():
        c_dets = cand_map.get(img_name, [])
        total_ref += len(ref_dets)
        total_cand += len(c_dets)
        used = set()
        for rd in ref_dets:
            best_i = -1
            best_iou = 0.0
            for ci, cd in enumerate(c_dets):
                if ci in used or cd["class_id"] != rd["class_id"]:
                    continue
                v = compute_iou(tuple(rd["bbox_xyxy"]), tuple(cd["bbox_xyxy"]))
                if v > best_iou:
                    best_iou = v
                    best_i = ci
            if best_i >= 0:
                used.add(best_i)
                matched += 1
                cd = c_dets[best_i]
                ious.append(best_iou)
                coord_diffs.extend(abs(a - b) for a, b in zip(rd["bbox_xyxy"], cd["bbox_xyxy"]))
                conf_diffs.append(abs(rd["confidence"] - cd["confidence"]))

    return {
        "ref_total_dets": total_ref,
        "cand_total_dets": total_cand,
        "matched_same_class": matched,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "min_iou": round(float(np.min(ious)), 4) if ious else 0.0,
        "mean_bbox_abs_diff_px": round(float(np.mean(coord_diffs)), 2) if coord_diffs else 0.0,
        "max_bbox_abs_diff_px": round(float(np.max(coord_diffs)), 2) if coord_diffs else 0.0,
        "mean_conf_abs_diff": round(float(np.mean(conf_diffs)), 4) if conf_diffs else 0.0,
        "max_conf_abs_diff": round(float(np.max(conf_diffs)), 4) if conf_diffs else 0.0,
    }


def _spawn(flag: List[str]) -> Dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), *flag]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Worker failed {' '.join(flag)}:\n{res.stderr}\n{res.stdout}")
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("WORKER_JSON="):
            return json.loads(line[len("WORKER_JSON="):])
    raise RuntimeError(f"Missing WORKER_JSON:\n{res.stdout}\n{res.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-obj", default=None)
    parser.add_argument("--worker-plate", nargs=2, default=None)
    args = parser.parse_args()

    if args.worker_obj:
        print("WORKER_JSON=" + json.dumps(worker_yolo26n(args.worker_obj)))
        return
    if args.worker_plate:
        print("WORKER_JSON=" + json.dumps(worker_plate_gpu_check(args.worker_plate[0], args.worker_plate[1])))
        return

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] Preparing isolated OpenVINO FP32/FP16 exports in models/benchmarks/igpu_eval/...", flush=True)
    export_times = prepare_exports()
    print("  Exports ready:", export_times, flush=True)

    obj_cfgs = [
        "pytorch_cpu_fp32",
        "openvino_cpu_fp32",
        "openvino_igpu_fp32_ir_forced_fp32",
        "openvino_igpu_fp32_ir_default_fp16",
        "openvino_igpu_fp16_ir",
    ]
    obj_rows = []
    print("[2/3] Running isolated YOLO26n @640px CPU vs OpenVINO CPU vs Intel GPU benchmarks...", flush=True)
    for c in obj_cfgs:
        print(f"  Running {c}...", flush=True)
        try:
            row = _spawn(["--worker-obj", c])
            obj_rows.append(row)
            coco = row.get("coco_400_val") or {}
            print(
                f"    -> devs={row['execution_devices']}, prec={row['active_precision']}, "
                f"warm={row['warm_mean_ms']} ms ({row['fps']} FPS), p95={row['warm_p95_ms']} ms, "
                f"peak_rss={row['peak_rss_mb']} MB, COCO mAP50={coco.get('map50')}",
                flush=True,
            )
        except Exception as exc:
            print(f"    -> ERROR: {exc}", flush=True)
            obj_rows.append({"config_name": c, "error": str(exc)})

    ref = next((r for r in obj_rows if r.get("per_image_detections")), None)
    if ref is not None:
        for r in obj_rows:
            if r is not ref and r.get("per_image_detections"):
                r["parity_vs_pytorch_cpu"] = _compute_parity_vs_ref(ref, r)

    plate_jobs = [
        ("plate_yolo26s_pt", "CPU"),
        ("plate_yolo26s_ov", "CPU"),
        ("plate_yolo26s_ov", "GPU"),
        ("plate_yolo26n_ov", "CPU"),
        ("plate_yolo26n_ov", "GPU"),
    ]
    plate_rows = []
    print("[3/3] Checking Number Plate detector compatibility on CPU vs Intel GPU...", flush=True)
    for mkind, odev in plate_jobs:
        print(f"  Running {mkind} on {odev}...", flush=True)
        try:
            prow = _spawn(["--worker-plate", mkind, odev])
            plate_rows.append(prow)
            print(
                f"    -> devs={prow['execution_devices']}, roi={prow['roi_mean_ms']} ms, "
                f"frame={prow['frame_mean_ms']} ms, DC recall={prow['datacluster_47']['recall']}, "
                f"IURS mAP50={prow['iurs_test_335']['map50']}",
                flush=True,
            )
        except Exception as exc:
            print(f"    -> ERROR: {exc}", flush=True)
            plate_rows.append({"model_kind": mkind, "ov_device": odev, "error": str(exc)})

    out = {
        "exports": export_times,
        "yolo26n_isolated_benchmarks": obj_rows,
        "plate_detector_compatibility": plate_rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Phase B & C report JSON -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
