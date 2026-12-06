"""Phase D Validation & 10-Minute Sustained Stability Suite for Intel GPU Conditional Default Activation.

Validates:
  - Phase 4: Multi-run (3x) CPU vs INTEL_GPU vs AUTO across balanced, realtime, and accuracy presets;
    multi-image sizes, short/full 75-frame H.264 video, live camera WebSocket restart/stop/runtime-fallback,
    YOLO26s & exp5_yolo26n IR accuracy parity (COCO 400 val, IURS 335 test, DataCluster 47 test),
    per-box IoU & confidence diffs, OCR exact/CER, tracking & vehicle-plate association parity.
  - Phase 5: 10-minute (600s) sustained Intel GPU workload monitoring RAM growth, thermal throttling,
    CPU/GPU utilization, latency drift, and runtime stability.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.object_detector import ALL_ROAD_CLASS_IDS, ObjectDetector, load_image_bgr  # noqa: E402
from src.object_tracker import compute_iou  # noqa: E402
from src.ocr_engine import levenshtein_distance  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402


METRICS_DIR = ROOT / "results" / "metrics"
DC_IMG_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test"
DC_YAML = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "data.yaml"
DC_OCR_GT = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "ocr_ground_truth.json"
IURS_YAML = ROOT / "datasets" / "indian_number_plates" / "iurs_clean" / "data.yaml"
COCO_YAML = ROOT / "datasets" / "coco" / "coco2017_val_stratified" / "data.yaml"
SAMPLE_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"

OUT_PHASE4_JSON = METRICS_DIR / "phase_d_validation_eval.json"
OUT_PHASE5_JSON = METRICS_DIR / "phase_d_stability_10min.json"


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


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def get_rss_mb() -> Tuple[float, float]:
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    hp = ctypes.windll.kernel32.GetCurrentProcess()
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(hp), ctypes.byref(pmc), pmc.cb):
        return 0.0, 0.0
    return round(pmc.WorkingSetSize / (1024 * 1024), 1), round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def get_system_ram_gb() -> Tuple[float, float]:
    ms = _MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return round(ms.ullTotalPhys / (1024 ** 3), 2), round(ms.ullAvailPhys / (1024 ** 3), 2)


def get_proc_cpu_time() -> Tuple[int, int]:
    c, e, k, u = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    hp = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(hp), ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
    k_val = (int(k.dwHighDateTime) << 32) | int(k.dwLowDateTime)
    u_val = (int(u.dwHighDateTime) << 32) | int(u.dwLowDateTime)
    return int(time.perf_counter() * 1e7), k_val + u_val


def sample_gpu_util_once(pipe: AIVisionPipeline, sample_bgr: np.ndarray) -> Optional[float]:
    """Run a 3s dedicated post-timing burst to read Windows GPU 3D/Compute utilization without polluting latency."""
    proc = subprocess.Popen(
        ["typeperf", r"\GPU Engine(*)\Utilization Percentage", "-si", "1", "-sc", "3"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    t_end = time.perf_counter() + 3.2
    while time.perf_counter() < t_end:
        _ = pipe.process_frame(sample_bgr, frame_idx=0, track=False)
    out_txt, _ = proc.communicate(timeout=10)
    lines = [ln for ln in out_txt.splitlines() if ln.strip()]
    hdr_idx = next((i for i, l in enumerate(lines) if "PDH-CSV" in l), -1)
    if hdr_idx < 0:
        return None
    cols = [c.strip('"') for c in lines[hdr_idx].split(",")]
    eng_cols = [i for i, c in enumerate(cols) if ("engtype_3D" in c or "engtype_Compute" in c)]
    vals_list: List[float] = []
    for row_ln in lines[hdr_idx + 1:]:
        if not row_ln.startswith('"'):
            continue
        cells = [v.strip('"') for v in row_ln.split(",")]
        if len(cells) < len(cols):
            continue
        s = 0.0
        for ci in eng_cols:
            try:
                s += float(cells[ci])
            except ValueError:
                pass
        vals_list.append(s)
    return round(float(np.max(vals_list)), 1) if vals_list else None


def _select_multi_size_images() -> List[Path]:
    """Pick 5 deterministic diverse DataCluster images (multi-vehicle, close-up, portrait, blurry/lowlight)."""
    all_imgs = sorted(DC_IMG_DIR.glob("*.jpg"))
    preferred = [
        "dc_auto_image_000021_bMXgvtud5K.jpg",
        "Datacluster_number_plates (22).jpg",
        "Datacluster_number_plates (1).jpg",
        "Datacluster_number_plates (10).jpg",
        "dc_auto_image_000011_4n62rV9B7I.jpg",
    ]
    picked = [DC_IMG_DIR / name for name in preferred if (DC_IMG_DIR / name).exists()]
    for p in all_imgs:
        if len(picked) >= 5:
            break
        if p not in picked:
            picked.append(p)
    return picked[:5]


def worker_pipeline_run(mode: str, accel: str, run_idx: int) -> Dict[str, Any]:
    """Execute one complete clean run separating load, warmup/compile, first infer, multi-image, short+full video."""
    torch.set_num_threads(6)
    imgs_paths = _select_multi_size_images()
    imgs_bgr = [load_image_bgr(p) for p in imgs_paths]

    t_load0 = time.perf_counter()
    pipe = AIVisionPipeline(processing_mode=mode, accel_backend=accel, tracker_type="bytetrack")
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    warm = pipe.warmup()
    sys_info = pipe.get_system_info()

    # Uncached first-frame pipeline inference (tracks ImageAnnotationResult output correctness)
    t_first0 = time.perf_counter()
    first_ann = pipe.image_processor.process(imgs_bgr[0])
    first_infer_ms = (time.perf_counter() - t_first0) * 1000.0
    assert first_ann.annotated_bgr.shape == imgs_bgr[0].shape

    # Warm multi-image pass (3 iterations over 5 diverse images = 15 warm inferences)
    im_lats, im_objs, im_pls, im_ocrs = [], [], [], []
    per_image_outputs: Dict[str, Any] = {}
    t_w0, p_c0 = get_proc_cpu_time()
    for rep in range(3):
        for p, bgr in zip(imgs_paths, imgs_bgr):
            t0 = time.perf_counter()
            fr = pipe.process_frame(bgr, frame_idx=0, track=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            im_lats.append(dt_ms)
            im_objs.append(fr.obj_det_ms)
            im_pls.append(fr.plate_det_ms)
            im_ocrs.append(fr.ocr_ms)
            if rep == 0:
                per_image_outputs[p.name] = {
                    "shape": list(bgr.shape[:2]),
                    "objects": [o.to_dict() for o in fr.objects],
                    "plates": [
                        {
                            "bbox": [round(float(v), 2) for v in pr.plate.bbox_xyxy],
                            "det_conf": round(float(pr.plate.confidence), 4),
                            "veh_idx": pr.plate.vehicle_index,
                            "ocr_text": pr.ocr.text,
                            "ocr_status": pr.ocr.recognition_status,
                            "ocr_conf": round(float(pr.ocr.confidence), 4),
                        }
                        for pr in fr.plates
                    ],
                }

    # Short video (15 frames) + Full 75-frame video (H.264 readability & exact counts)
    with tempfile.TemporaryDirectory() as td:
        short_out = Path(td) / "short.mp4"
        full_out = Path(td) / "full.mp4"
        pipe.reset_tracking()
        v_short = pipe.process_video(SAMPLE_VID, short_out, frame_stride=1, max_frames=15)
        pipe.reset_tracking()
        v_full = pipe.process_video(SAMPLE_VID, full_out, frame_stride=1, max_frames=None)
        vcap = cv2.VideoCapture(str(full_out))
        ok_read, _ = vcap.read()
        fcnt = int(vcap.get(cv2.CAP_PROP_FRAME_COUNT))
        vcap.release()
        mp4_kb = round(full_out.stat().st_size / 1024.0, 1) if full_out.exists() else 0.0

    t_w1, p_c1 = get_proc_cpu_time()
    rss_mb, peak_rss_mb = get_rss_mb()
    logical_cpus = max(1, os.cpu_count() or 1)
    cpu_pct = round(100.0 * (p_c1 - p_c0) / (max(1, t_w1 - t_w0) * logical_cpus), 1)
    gpu_peak_pct = sample_gpu_util_once(pipe, imgs_bgr[0]) if run_idx == 1 else None

    mean_im = float(np.mean(im_lats))
    mean_obj = float(np.mean(im_objs))
    return {
        "mode": mode,
        "requested_backend": accel,
        "run_idx": run_idx,
        "active_backend": sys_info["active_backend"],
        "object_detector_device": sys_info["object_detector_device"],
        "plate_detector_device": sys_info["plate_detector_device"],
        "ocr_device": sys_info["ocr_device"],
        "fallback_used": sys_info["fallback_used"],
        "fallback_reason": sys_info["fallback_reason"],
        "model_load_ms": round(load_ms, 1),
        "compile_warmup_ms": warm,
        "first_inference_ms": round(first_infer_ms, 1),
        "multi_image_15x": {
            "mean_ms": round(mean_im, 2),
            "median_ms": round(float(np.median(im_lats)), 2),
            "p95_ms": round(float(np.percentile(im_lats, 95)), 2),
            "mean_obj_ms": round(mean_obj, 2),
            "mean_plate_ms": round(float(np.mean(im_pls)), 2),
            "mean_ocr_ms": round(float(np.mean(im_ocrs)), 2),
            "detector_fps": round(1000.0 / max(1e-6, mean_obj), 2),
            "application_fps": round(1000.0 / max(1e-6, mean_im), 2),
        },
        "short_video_15f": {
            "processed_frames": v_short.processed_frames,
            "wall_sec": round(v_short.total_elapsed_sec, 2),
            "application_fps": round(v_short.processing_fps, 2),
            "unique_tracks": v_short.unique_track_ids,
        },
        "full_video_75f": {
            "total_frames": v_full.total_frames,
            "processed_frames": v_full.processed_frames,
            "skipped_frames": v_full.skipped_frames,
            "wall_sec": round(v_full.total_elapsed_sec, 2),
            "mean_frame_ms": round(v_full.mean_frame_latency_ms, 2),
            "mean_obj_ms": round(v_full.mean_obj_det_ms, 2),
            "mean_plate_ms": round(v_full.mean_plate_det_ms, 2),
            "mean_ocr_ms": round(v_full.mean_ocr_ms, 2),
            "detector_fps": round(1000.0 / max(1e-6, v_full.mean_obj_det_ms), 2),
            "application_fps": round(v_full.processing_fps, 2),
            "unique_tracks": v_full.unique_track_ids,
            "ocr_calls_made": v_full.total_ocr_calls,
            "ocr_calls_saved": v_full.ocr_calls_saved_by_cache,
            "recognized_plates": {str(k): v for k, v in v_full.recognized_plates.items()},
            "mp4_readable": bool(ok_read and fcnt == 75),
            "mp4_frame_count": fcnt,
            "mp4_size_kb": mp4_kb,
        },
        "rss_mb": rss_mb,
        "peak_rss_mb": peak_rss_mb,
        "process_cpu_pct": cpu_pct,
        "gpu_peak_pct": gpu_peak_pct,
        "per_image_outputs": per_image_outputs if run_idx == 1 else None,
    }


def worker_accuracy_parity() -> Dict[str, Any]:
    """Validate companion OpenVINO IR accuracy for yolo26s (COCO 400) & exp5 plate (IURS 335 + DC 47) + OCR 25."""
    torch.set_num_threads(6)
    res: Dict[str, Any] = {}

    # 1. General Object Detector: yolo26s.pt CPU vs yolo26s_640_openvino_model GPU.0
    y26s_pt = ROOT / "models" / "object_detection" / "yolo26s.pt"
    y26s_ov = ROOT / "models" / "object_detection" / "yolo26s_640_openvino_model"
    coco_rows = {}
    for label, mp, dev in [("yolo26s_pt_cpu", y26s_pt, "cpu"), ("yolo26s_ov_igpu", y26s_ov, "xpu")]:
        det = ObjectDetector(model_path=str(mp), device=dev, imgsz=640)
        m = det.model.val(data=str(COCO_YAML), split="val", imgsz=640, batch=1, rect=False, device=det.device, plots=False, verbose=False)
        coco_rows[label] = {
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
            "map50": round(float(m.box.map50), 4),
            "map50_95": round(float(m.box.map), 4),
            "val_total_ms": round(float(m.speed["preprocess"] + m.speed["inference"] + m.speed["postprocess"]), 2),
        }
    res["yolo26s_coco_400_parity"] = coco_rows

    # 2. Balanced Plate Detector: exp5_yolo26n best.pt CPU vs best_416_openvino_model GPU.0
    exp5_pt = ROOT / "models" / "number_plate" / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best.pt"
    exp5_ov = ROOT / "models" / "number_plate" / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best_416_openvino_model"
    plate_rows = {}
    for label, mp, dev in [("exp5_pt_cpu", exp5_pt, "cpu"), ("exp5_ov_igpu", exp5_ov, "xpu")]:
        from src.plate_detector import PlateDetector
        pd = PlateDetector(model_path=mp, device=dev, imgsz=416)
        m_iurs = pd.model.val(data=str(IURS_YAML), split="test", imgsz=416, batch=1, rect=False, device=pd.device, plots=False, verbose=False)
        m_dc = pd.model.val(data=str(DC_YAML), split="test", imgsz=416, batch=1, rect=False, device=pd.device, plots=False, verbose=False)
        plate_rows[label] = {
            "iurs_test_335": {
                "precision": round(float(m_iurs.box.mp), 4),
                "recall": round(float(m_iurs.box.mr), 4),
                "map50": round(float(m_iurs.box.map50), 4),
                "map50_95": round(float(m_iurs.box.map), 4),
                "val_total_ms": round(float(m_iurs.speed["preprocess"] + m_iurs.speed["inference"] + m_iurs.speed["postprocess"]), 2),
            },
            "datacluster_47": {
                "precision": round(float(m_dc.box.mp), 4),
                "recall": round(float(m_dc.box.mr), 4),
                "map50": round(float(m_dc.box.map50), 4),
                "map50_95": round(float(m_dc.box.map), 4),
                "val_total_ms": round(float(m_dc.speed["preprocess"] + m_dc.speed["inference"] + m_dc.speed["postprocess"]), 2),
            },
        }
    res["exp5_plate_parity"] = plate_rows

    # 3. OCR 25-plate exact match & CER
    gt_rows = json.loads(DC_OCR_GT.read_text(encoding="utf-8"))
    pipe_ocr = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe_ocr.warmup()
    exact, edits, chars = 0, 0, 0
    for row in gt_rows:
        crop = cv2.imread(str(ROOT / row["padded_crop_file"]))
        gt = row["ground_truth_text"].strip().upper()
        pred = pipe_ocr.ocr_engine.recognize(crop).text or ""
        if pred == gt:
            exact += 1
        edits += levenshtein_distance(gt, pred)
        chars += len(gt)
    res["ocr_25_under_igpu_pipeline"] = {
        "exact_matches": exact,
        "total": len(gt_rows),
        "exact_accuracy": round(exact / len(gt_rows), 4),
        "corpus_cer": round(edits / max(1, chars), 4),
    }
    return res


def worker_camera_and_concurrency_check() -> Dict[str, Any]:
    """Validate Live Camera init/restart/stop/release, WebSocket accounting, concurrent requests, and GPU fallback."""
    from backend.server import app
    client = TestClient(app)
    img_bytes = (DC_IMG_DIR / "dc_auto_image_000021_bMXgvtud5K.jpg").read_bytes()
    img_b64 = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")

    # Switch API to INTEL_GPU balanced
    s_gpu = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert s_gpu.status_code == 200, s_gpu.text
    hw = s_gpu.json()["hardware"]

    # Camera cycle 1: 8 continuous frames -> reset_camera -> cycle 2: 5 frames -> stop
    with client.websocket_connect("/ws/stream") as ws:
        for i in range(8):
            ws.send_json({"action": "camera_frame", "image_b64": img_b64, "frame_idx": i, "track": True})
            m = ws.receive_json()
            assert m["type"] == "frame" and m["state"]["analyzed_frames"] == i + 1
        ws.send_json({"action": "reset_camera"})
        assert ws.receive_json()["type"] == "reset_ok"
        for i in range(5):
            ws.send_json({"action": "camera_frame", "image_b64": img_b64, "frame_idx": i, "track": True})
            m2 = ws.receive_json()
            assert m2["type"] == "frame" and m2["state"]["analyzed_frames"] == i + 1
        ws.send_json({"action": "stop"})
        assert ws.receive_json()["type"] == "stopped"

    # Concurrent image/health requests test under INTEL_GPU (_infer_lock serialization check)
    from concurrent.futures import ThreadPoolExecutor

    def _hit_img(_i: int) -> int:
        r = client.post("/api/infer/image", json=None, data={"sample_name": "dc_auto_image_000021_bMXgvtud5K.jpg"})
        return r.status_code

    with ThreadPoolExecutor(max_workers=3) as ex:
        codes = list(ex.map(_hit_img, range(4)))
    assert all(c == 200 for c in codes), f"Concurrent INTEL_GPU image requests failed: {codes}"

    # Verify AUTO mode runtime fallback on camera_frame inside pipeline
    pipe_auto = AIVisionPipeline(processing_mode="balanced", accel_backend="AUTO")
    pipe_auto.warmup()
    assert pipe_auto.get_system_info()["active_backend"] == "INTEL_GPU"
    bgr = load_image_bgr(DC_IMG_DIR / "dc_auto_image_000021_bMXgvtud5K.jpg")
    with patch.object(pipe_auto.plate_detector, "detect_in_vehicle_rois_batched", side_effect=RuntimeError("Simulated plate GPU failure")):
        fr = pipe_auto.process_frame(bgr, frame_idx=0, track=False)
    info_fb = pipe_auto.get_system_info()
    assert "CPU" in str(info_fb["plate_detector_device"]).upper()
    assert info_fb["fallback_used"] is True

    # Restore CPU cleanly
    client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "CPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    return {
        "api_igpu_hardware": hw,
        "camera_cycle1_frames": 8,
        "camera_restart_cycle2_frames": 5,
        "concurrent_igpu_image_codes": codes,
        "plate_runtime_fallback_verified": True,
        "fallback_plate_device": info_fb["plate_detector_device"],
    }


def _compute_parity(cpu_out: Dict[str, Any], gpu_out: Dict[str, Any]) -> Dict[str, Any]:
    ious, box_diffs, conf_diffs = [], [], []
    cpu_objs, gpu_objs, matched_objs = 0, 0, 0
    cpu_pls, gpu_pls, matched_pls = 0, 0, 0
    ocr_agree, ocr_total = 0, 0
    assoc_agree = 0
    for im_name, c_entry in cpu_out.items():
        g_entry = gpu_out.get(im_name, {})
        c_o, g_o = c_entry["objects"], g_entry.get("objects", [])
        cpu_objs += len(c_o); gpu_objs += len(g_o)
        used = set()
        for co in c_o:
            bi, bv = -1, 0.0
            for gi, go in enumerate(g_o):
                if gi in used or go["class_id"] != co["class_id"]:
                    continue
                v = compute_iou(tuple(co["bbox_xyxy"]), tuple(go["bbox_xyxy"]))
                if v > bv:
                    bv, bi = v, gi
            if bi >= 0 and bv >= 0.3:
                used.add(bi)
                matched_objs += 1
                ious.append(bv)
                box_diffs.extend(abs(a - b) for a, b in zip(co["bbox_xyxy"], g_o[bi]["bbox_xyxy"]))
                conf_diffs.append(abs(co["confidence"] - g_o[bi]["confidence"]))

        c_p, g_p = c_entry["plates"], g_entry.get("plates", [])
        cpu_pls += len(c_p); gpu_pls += len(g_p)
        used_p = set()
        for cp in c_p:
            bi, bv = -1, 0.0
            for gi, gp in enumerate(g_p):
                if gi in used_p:
                    continue
                v = compute_iou(tuple(cp["bbox"]), tuple(gp["bbox"]))
                if v > bv:
                    bv, bi = v, gi
            if bi >= 0 and bv >= 0.5:
                used_p.add(bi)
                matched_pls += 1
                gp = g_p[bi]
                ocr_total += 1
                if cp["ocr_text"] == gp["ocr_text"]:
                    ocr_agree += 1
                if (cp["veh_idx"] is not None) == (gp["veh_idx"] is not None):
                    assoc_agree += 1
    return {
        "cpu_objects": cpu_objs,
        "gpu_objects": gpu_objs,
        "matched_objects": matched_objs,
        "mean_object_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "mean_bbox_diff_px": round(float(np.mean(box_diffs)), 2) if box_diffs else 0.0,
        "mean_conf_diff": round(float(np.mean(conf_diffs)), 4) if conf_diffs else 0.0,
        "cpu_plates": cpu_pls,
        "gpu_plates": gpu_pls,
        "matched_plates": matched_pls,
        "ocr_exact_agreement": f"{ocr_agree}/{ocr_total}",
        "vehicle_association_agreement": f"{assoc_agree}/{ocr_total}",
    }


def _aggregate_3runs(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    im_means = [r["multi_image_15x"]["mean_ms"] for r in rows]
    im_meds = [r["multi_image_15x"]["median_ms"] for r in rows]
    im_p95s = [r["multi_image_15x"]["p95_ms"] for r in rows]
    vid_fps = [r["full_video_75f"]["application_fps"] for r in rows]
    vid_walls = [r["full_video_75f"]["wall_sec"] for r in rows]
    return {
        "runs": len(rows),
        "active_backend": rows[0]["active_backend"],
        "object_detector_device": rows[0]["object_detector_device"],
        "plate_detector_device": rows[0]["plate_detector_device"],
        "fallback_used": rows[0]["fallback_used"],
        "model_load_mean_ms": round(float(np.mean([r["model_load_ms"] for r in rows])), 1),
        "compile_warmup_mean_ms": round(float(np.mean([r["compile_warmup_ms"]["total_warmup_ms"] for r in rows])), 1),
        "first_inference_mean_ms": round(float(np.mean([r["first_inference_ms"] for r in rows])), 1),
        "image_mean_ms": round(float(np.mean(im_means)), 2),
        "image_median_ms": round(float(np.median(im_meds)), 2),
        "image_p95_ms": round(float(np.max(im_p95s)), 2),
        "image_app_fps_mean": round(float(np.mean([r["multi_image_15x"]["application_fps"] for r in rows])), 2),
        "image_det_fps_mean": round(float(np.mean([r["multi_image_15x"]["detector_fps"] for r in rows])), 2),
        "video_75f_wall_mean_s": round(float(np.mean(vid_walls)), 2),
        "video_75f_app_fps_mean": round(float(np.mean(vid_fps)), 2),
        "video_75f_det_fps_mean": round(float(np.mean([r["full_video_75f"]["detector_fps"] for r in rows])), 2),
        "peak_rss_max_mb": round(float(np.max([r["peak_rss_mb"] for r in rows])), 1),
        "cpu_pct_mean": round(float(np.mean([r["process_cpu_pct"] for r in rows])), 1),
        "gpu_peak_pct": rows[0].get("gpu_peak_pct"),
    }


def run_phase5_stability(duration_sec: int = 600, accel: str = "INTEL_GPU", mode: str = "balanced") -> Dict[str, Any]:
    """Run a sustained >=10-minute continuous video+image workload tracking RAM, CPU/GPU%, latency & drift."""
    torch.set_num_threads(6)
    cap = cv2.VideoCapture(str(SAMPLE_VID))
    vid_frames = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        vid_frames.append(frm)
    cap.release()
    extra_imgs = [load_image_bgr(p) for p in _select_multi_size_images()]

    t_init0 = time.perf_counter()
    pipe = AIVisionPipeline(processing_mode=mode, accel_backend=accel, tracker_type="bytetrack")
    warm = pipe.warmup()
    sys_info = pipe.get_system_info()
    init_plus_warm_ms = round((time.perf_counter() - t_init0) * 1000.0, 1)

    rss_baseline, _ = get_rss_mb()
    sys_total_gb, sys_avail_start = get_system_ram_gb()
    t_start = time.perf_counter()
    window_sec = 30.0
    checkpoints: List[Dict[str, Any]] = []
    total_frames_done = 0
    errors: List[str] = []

    idx_in_vid = 0
    # Keep system awake (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) so OS idle Modern Standby does not pause the 10-min test.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        while (time.perf_counter() - t_start) < duration_sec:
            win_t0 = time.perf_counter()
            w0_cpu, p0_cpu = get_proc_cpu_time()
            win_lats, win_objs, win_pls, win_ocrs = [], [], [], []
            while (time.perf_counter() - win_t0) < window_sec and (time.perf_counter() - t_start) < duration_sec:
                try:
                    if total_frames_done % 150 == 0:
                        pipe.reset_tracking()
                    frame = vid_frames[idx_in_vid]
                    idx_in_vid = (idx_in_vid + 1) % len(vid_frames)
                    fr = pipe.process_frame(frame, frame_idx=total_frames_done % 150, track=True)
                    win_lats.append(fr.latency_ms)
                    win_objs.append(fr.obj_det_ms)
                    win_pls.append(fr.plate_det_ms)
                    win_ocrs.append(fr.ocr_ms)
                    if total_frames_done % 25 == 0:
                        img_extra = extra_imgs[(total_frames_done // 25) % len(extra_imgs)]
                        _ = pipe.process_frame(img_extra, frame_idx=0, track=False)
                    total_frames_done += 1
                except Exception as exc:
                    errors.append(f"frame={total_frames_done}: {exc}")
                    if len(errors) >= 10:
                        break

            w1_cpu, p1_cpu = get_proc_cpu_time()
            rss_now, peak_rss = get_rss_mb()
            _, sys_avail_now = get_system_ram_gb()
            logical_cpus = max(1, os.cpu_count() or 1)
            win_wall = max(1e-6, time.perf_counter() - win_t0)
            cpu_pct = round(100.0 * (p1_cpu - p0_cpu) / (max(1, w1_cpu - w0_cpu) * logical_cpus), 1)
            gpu_pct = sample_gpu_util_once(pipe, vid_frames[0]) if len(checkpoints) % 4 == 0 else None

            elapsed = round(time.perf_counter() - t_start, 1)
            mean_ms = float(np.mean(win_lats)) if win_lats else 0.0
            cp = {
                "elapsed_sec": elapsed,
                "frames_in_window": len(win_lats),
                "mean_ms": round(mean_ms, 2),
                "p95_ms": round(float(np.percentile(win_lats, 95)), 2) if win_lats else 0.0,
                "obj_ms": round(float(np.mean(win_objs)), 2) if win_objs else 0.0,
                "plate_ms": round(float(np.mean(win_pls)), 2) if win_pls else 0.0,
                "ocr_ms": round(float(np.mean(win_ocrs)), 2) if win_ocrs else 0.0,
                "e2e_fps": round(len(win_lats) / win_wall, 2),
                "rss_mb": rss_now,
                "peak_rss_mb": peak_rss,
                "sys_avail_ram_gb": sys_avail_now,
                "proc_cpu_pct": cpu_pct,
                "gpu_peak_pct": gpu_pct,
            }
            checkpoints.append(cp)
            print(
                f"  [Stability t={elapsed}s] frames={total_frames_done} mean={cp['mean_ms']}ms "
                f"({cp['e2e_fps']} FPS) rss={cp['rss_mb']}MB peak={cp['peak_rss_mb']}MB sysFree={sys_avail_now}GB gpu={gpu_pct}%",
                flush=True,
            )
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

    sys_info_end = pipe.get_system_info()
    first_3 = checkpoints[:3]
    last_3 = checkpoints[-3:]
    first_mean = float(np.mean([c["mean_ms"] for c in first_3])) if first_3 else 0.0
    last_mean = float(np.mean([c["mean_ms"] for c in last_3])) if last_3 else 0.0
    rss_end, peak_end = get_rss_mb()

    out = {
        "target_duration_sec": duration_sec,
        "actual_duration_sec": round(time.perf_counter() - t_start, 1),
        "mode": mode,
        "requested_backend": accel,
        "active_backend_start": sys_info["active_backend"],
        "active_backend_end": sys_info_end["active_backend"],
        "object_detector_device": sys_info_end["object_detector_device"],
        "plate_detector_device": sys_info_end["plate_detector_device"],
        "fallback_used": sys_info_end["fallback_used"],
        "fallback_reason": sys_info_end["fallback_reason"],
        "init_plus_warmup_ms": init_plus_warm_ms,
        "total_frames_processed": total_frames_done,
        "errors_count": len(errors),
        "errors": errors,
        "sys_total_ram_gb": sys_total_gb,
        "sys_avail_ram_start_gb": sys_avail_start,
        "rss_after_warmup_mb": rss_baseline,
        "rss_end_mb": rss_end,
        "rss_growth_mb": round(rss_end - rss_baseline, 1),
        "peak_rss_mb": peak_end,
        "early_mean_latency_ms": round(first_mean, 2),
        "late_mean_latency_ms": round(last_mean, 2),
        "thermal_drift_pct": round(100.0 * (last_mean - first_mean) / max(1e-6, first_mean), 1),
        "checkpoints": checkpoints,
    }
    OUT_PHASE5_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _spawn(args: List[str]) -> Dict[str, Any]:
    res = subprocess.run([sys.executable, str(Path(__file__).resolve()), *args], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Worker failed {' '.join(args)}:\n{res.stderr}\n{res.stdout}")
    for ln in reversed(res.stdout.splitlines()):
        if ln.startswith("WORKER_JSON="):
            return json.loads(ln[len("WORKER_JSON="):])
    raise RuntimeError(f"Missing WORKER_JSON for {' '.join(args)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["phase4", "phase5"], default="phase4")
    parser.add_argument("--duration-sec", type=int, default=600)
    parser.add_argument("--worker-run", nargs=3, default=None)
    parser.add_argument("--worker-acc", action="store_true")
    parser.add_argument("--worker-cam", action="store_true")
    args = parser.parse_args()

    if args.worker_run:
        m, a, idx = args.worker_run
        print("WORKER_JSON=" + json.dumps(worker_pipeline_run(m, a, int(idx))))
        return
    if args.worker_acc:
        print("WORKER_JSON=" + json.dumps(worker_accuracy_parity()))
        return
    if args.worker_cam:
        print("WORKER_JSON=" + json.dumps(worker_camera_and_concurrency_check()))
        return

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "phase4":
        print("[1/3] Running 3-run isolated CPU vs INTEL_GPU vs AUTO pipeline matrix...", flush=True)
        matrix = [
            ("balanced", "CPU", 3),
            ("balanced", "INTEL_GPU", 3),
            ("balanced", "AUTO", 1),
            ("realtime", "CPU", 1),
            ("realtime", "INTEL_GPU", 1),
            ("accuracy", "CPU", 1),
            ("accuracy", "INTEL_GPU", 1),
        ]
        all_runs: Dict[str, List[Dict[str, Any]]] = {}
        summaries: Dict[str, Dict[str, Any]] = {}
        for mode, accel, n_runs in matrix:
            key = f"{mode}_{accel.lower()}"
            rows = []
            for ri in range(1, n_runs + 1):
                print(f"  Running {key} (run {ri}/{n_runs})...", flush=True)
                row = _spawn(["--worker-run", mode, accel, str(ri)])
                rows.append(row)
                print(
                    f"    -> active={row['active_backend']} obj={row['object_detector_device']} plate={row['plate_detector_device']} "
                    f"img={row['multi_image_15x']['mean_ms']}ms vid75={row['full_video_75f']['wall_sec']}s ({row['full_video_75f']['application_fps']} appFPS) "
                    f"peakRSS={row['peak_rss_mb']}MB",
                    flush=True,
                )
            all_runs[key] = rows
            summaries[key] = _aggregate_3runs(rows)

        balanced_parity = _compute_parity(all_runs["balanced_cpu"][0]["per_image_outputs"], all_runs["balanced_intel_gpu"][0]["per_image_outputs"])
        accuracy_parity = _compute_parity(all_runs["accuracy_cpu"][0]["per_image_outputs"], all_runs["accuracy_intel_gpu"][0]["per_image_outputs"])

        print("[2/3] Running COCO/IURS/DataCluster IR accuracy & OCR parity validation...", flush=True)
        acc_data = _spawn(["--worker-acc"])

        print("[3/3] Running Live Camera restart/stop & GPU runtime fallback validation...", flush=True)
        cam_data = _spawn(["--worker-cam"])

        payload = {
            "summaries": summaries,
            "detailed_runs": all_runs,
            "balanced_cpu_vs_gpu_box_parity": balanced_parity,
            "accuracy_cpu_vs_gpu_box_parity": accuracy_parity,
            "dataset_accuracy_parity": acc_data,
            "camera_and_fallback": cam_data,
        }
        OUT_PHASE4_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved Phase 4 full validation -> {OUT_PHASE4_JSON}", flush=True)
    else:
        print(f"[Phase 5] Running sustained {args.duration_sec}s INTEL_GPU workload...", flush=True)
        run_phase5_stability(duration_sec=args.duration_sec)


if __name__ == "__main__":
    main()
