"""Phase E Baseline & Post-Optimization Benchmark Suite for VisionGuard OCR.

Measures strictly matched workloads before and after Phase E optimization:
  A. Individual 25 DataCluster GT plate crops (clean, small subset, low-light, motion-blur)
     in Balanced, Accuracy, and Real-Time OCR configs with per-stage det/cls/rec latency.
  B. Multi-plate & single-vehicle full images under default INTEL_GPU backend.
  C. Full 75-frame H.264 recorded video (balanced + realtime) with per-frame/per-track OCR accounting.
  D. Live camera WebSocket simulation (/ws/stream camera_frame across 20 video frames).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import psutil
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.object_detector import load_image_bgr  # noqa: E402
from src.ocr_engine import NumberPlateOCR, compute_cer, levenshtein_distance  # noqa: E402
from src.pipeline import PROCESSING_MODE_CONFIGS, AIVisionPipeline  # noqa: E402


METRICS_DIR = ROOT / "results" / "metrics"
DATACLUSTER_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval"
GT_JSON = DATACLUSTER_DIR / "ocr_ground_truth.json"
SAMPLE_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"

MULTI_PLATE_TEST_IMAGES = [
    DATACLUSTER_DIR / "images" / "test" / "Datacluster_number_plates (22).jpg",
    DATACLUSTER_DIR / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg",
    DATACLUSTER_DIR / "images" / "test" / "dc_auto_image_000024_fqvRhfiO6i.jpg",
    DATACLUSTER_DIR / "images" / "test" / "dc_bus_image_000033_XUH0eV452t.jpg",
    DATACLUSTER_DIR / "images" / "test" / "dc_bus_image_000039_9NispLHmAo.jpg",
]


def _get_power_info() -> Dict[str, Any]:
    out = {"battery_status": None, "charge_pct": None}
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery | Select-Object -First 1 BatteryStatus,EstimatedChargeRemaining) | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=6,
        )
        if r.returncode == 0 and r.stdout.strip():
            obj = json.loads(r.stdout.strip())
            out["battery_status"] = obj.get("BatteryStatus")
            out["charge_pct"] = obj.get("EstimatedChargeRemaining")
    except Exception:
        pass
    return out


def _get_rss_mb() -> Dict[str, float]:
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", mi.rss)
    return {
        "rss_mb": round(mi.rss / (1024 * 1024), 1),
        "peak_rss_mb": round(peak / (1024 * 1024), 1),
    }


def _apply_low_light(img: np.ndarray) -> np.ndarray:
    norm = img.astype(np.float32) / 255.0
    dark = np.power(norm, 2.15) * 0.52
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.015, size=dark.shape).astype(np.float32)
    return np.clip((dark + noise) * 255.0, 0, 255).astype(np.uint8)


def _apply_motion_blur(img: np.ndarray) -> np.ndarray:
    kernel = np.zeros((5, 5), dtype=np.float32)
    kernel[2, :] = 1.0 / 5.0
    return cv2.filter2D(img, -1, kernel)


def _instrument_stage_timings(engine: NumberPlateOCR) -> Dict[str, float]:
    """Attach lightweight stage timers around RapidOCR subcomponents cleanly across repeated calls."""
    eng = getattr(engine, "_engine", None)
    if eng is None:
        return {"det_ms": 0.0, "cls_ms": 0.0, "rec_ms": 0.0}
    acc = getattr(eng, "_phase_e_acc", None)
    if acc is None:
        acc = {"det_ms": 0.0, "cls_ms": 0.0, "rec_ms": 0.0}
        eng._phase_e_acc = acc
    for attr, key in (("text_det", "det_ms"), ("text_cls", "cls_ms"), ("text_rec", "rec_ms")):
        orig = getattr(eng, attr, None)
        if orig is not None and not getattr(orig, "_phase_e_wrapped", False):
            def _make(fn, k, shared_acc):
                def _wrapped(*a, **kw):
                    t0 = time.perf_counter()
                    res = fn(*a, **kw)
                    shared_acc[k] += (time.perf_counter() - t0) * 1000.0
                    return res
                _wrapped._phase_e_wrapped = True
                return _wrapped
            setattr(eng, attr, _make(orig, key, acc))
    return acc


def bench_crops(mode_name: str, engine: NumberPlateOCR, gt_records: List[dict], transform_fn=None) -> Dict[str, Any]:
    engine.warmup()
    stage_acc = _instrument_stage_timings(engine)
    stage_acc["det_ms"] = stage_acc["cls_ms"] = stage_acc["rec_ms"] = 0.0

    latencies: List[float] = []
    exact = 0
    total_edits = 0
    total_chars = 0
    small_total = 0
    small_exact = 0
    small_edits = 0
    small_chars = 0
    confs: List[float] = []
    status_counts = {"Confirmed": 0, "Uncertain": 0, "Unreadable": 0}
    per_plate = []

    for rec in gt_records:
        im = cv2.imread(str(ROOT / rec["padded_crop_file"]))
        if transform_fn is not None:
            im = transform_fn(im)
        gt_txt = rec["ground_truth_text"].strip().upper()
        d0, c0, r0 = stage_acc["det_ms"], stage_acc["cls_ms"], stage_acc["rec_ms"]
        t0 = time.perf_counter()
        res = engine.recognize(im)
        ms = (time.perf_counter() - t0) * 1000.0
        d_dt = stage_acc["det_ms"] - d0
        c_dt = stage_acc["cls_ms"] - c0
        r_dt = stage_acc["rec_ms"] - r0

        latencies.append(ms)
        confs.append(float(res.confidence))
        status_counts[res.recognition_status] = status_counts.get(res.recognition_status, 0) + 1

        pred = res.text or ""
        edits = levenshtein_distance(gt_txt, pred)
        cer = compute_cer(gt_txt, pred)
        ok = pred == gt_txt
        is_small = rec["crop_height"] < 60 or rec["crop_width"] < 140

        total_chars += len(gt_txt)
        total_edits += edits
        if ok:
            exact += 1
        if is_small:
            small_total += 1
            small_chars += len(gt_txt)
            small_edits += edits
            if ok:
                small_exact += 1

        per_plate.append({
            "source_xml": rec["source_xml"],
            "crop_wh": [rec["crop_width"], rec["crop_height"]],
            "ground_truth": gt_txt,
            "predicted": pred,
            "raw_text": res.raw_text,
            "confidence": round(float(res.confidence), 4),
            "recognition_status": res.recognition_status,
            "exact_match": ok,
            "cer": round(cer, 4),
            "latency_ms": round(ms, 2),
            "det_ms": round(d_dt, 2),
            "cls_ms": round(c_dt, 2),
            "rec_ms": round(r_dt, 2),
            "steps": list(res.preprocessing_applied),
        })

    overall_cer = total_edits / max(1, total_chars)
    small_cer = small_edits / max(1, small_chars)
    n = max(1, len(latencies))
    return {
        "mode_name": mode_name,
        "total_plates": len(gt_records),
        "exact_matches": exact,
        "exact_accuracy": round(exact / max(1, len(gt_records)), 4),
        "character_accuracy": round(max(0.0, 1.0 - overall_cer), 4),
        "character_error_rate": round(overall_cer, 4),
        "small_plates_total": small_total,
        "small_plate_exact_matches": small_exact,
        "small_plate_exact_accuracy": round(small_exact / max(1, small_total), 4),
        "small_plate_cer": round(small_cer, 4),
        "mean_confidence": round(float(np.mean(confs)), 4),
        "status_counts": status_counts,
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(np.median(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "mean_det_stage_ms": round(stage_acc["det_ms"] / n, 2),
        "mean_cls_stage_ms": round(stage_acc["cls_ms"] / n, 2),
        "mean_rec_stage_ms": round(stage_acc["rec_ms"] / n, 2),
        "per_plate": per_plate,
    }


def bench_images_and_video(mode: str, runs_per_image: int = 3) -> Dict[str, Any]:
    pipe = AIVisionPipeline(processing_mode=mode, accel_backend="INTEL_GPU", tracker_type="bytetrack")
    warm = pipe.warmup()
    sys_info = pipe.get_system_info()
    p_proc = psutil.Process(os.getpid())
    c0 = p_proc.cpu_times()
    w0 = time.perf_counter()

    # Warm pass on multi-vehicle street image once before measured runs
    _ = pipe.process_frame(load_image_bgr(MULTI_PLATE_TEST_IMAGES[1]), frame_idx=0, track=False)

    img_rows = []
    all_tot_ms, all_ocr_ms, all_obj_ms, all_pl_ms = [], [], [], []
    total_plate_dets = 0
    total_ocr_calls = 0
    total_ocr_retries = 0
    total_veh_assoc = 0
    status_totals = {"Confirmed": 0, "Uncertain": 0, "Unreadable": 0}
    unique_plate_texts = set()

    for img_path in MULTI_PLATE_TEST_IMAGES:
        bgr = load_image_bgr(img_path)
        run_tots, run_ocrs = [], []
        last_fr = None
        for _ in range(runs_per_image):
            fr = pipe.process_frame(bgr, frame_idx=0, track=False)
            last_fr = fr
            all_tot_ms.append(fr.latency_ms)
            all_ocr_ms.append(fr.ocr_ms)
            all_obj_ms.append(fr.obj_det_ms)
            all_pl_ms.append(fr.plate_det_ms)
            run_tots.append(fr.latency_ms)
            run_ocrs.append(fr.ocr_ms)
            total_plate_dets += len(fr.plates)
            total_ocr_calls += fr.ocr_calls_made
            total_ocr_retries += int(getattr(fr, "ocr_retries", 0))
            for pr in fr.plates:
                status_totals[pr.ocr.recognition_status] = status_totals.get(pr.ocr.recognition_status, 0) + 1
                if pr.plate.vehicle_index is not None:
                    total_veh_assoc += 1
                if pr.ocr.text:
                    unique_plate_texts.add(pr.ocr.text)
        img_rows.append({
            "image": img_path.name,
            "shape_hwc": list(bgr.shape),
            "mean_total_ms": round(float(np.mean(run_tots)), 2),
            "mean_ocr_ms": round(float(np.mean(run_ocrs)), 2),
            "objects": len(last_fr.objects) if last_fr else 0,
            "plates": len(last_fr.plates) if last_fr else 0,
            "ocr_calls_last_run": last_fr.ocr_calls_made if last_fr else 0,
            "recognized_plates": [
                {"text": p.ocr.text, "raw": p.ocr.raw_text, "status": p.ocr.recognition_status, "conf": round(p.ocr.confidence, 4), "veh_idx": p.plate.vehicle_index}
                for p in (last_fr.plates if last_fr else [])
            ],
        })

    # Video 75 frames cleanly (without keeping temp file on disk afterwards)
    cap = cv2.VideoCapture(str(SAMPLE_VID))
    vid_frames = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        vid_frames.append(frm)
    cap.release()

    pipe.reset_tracking()
    stride = 1 if mode != "realtime" else 1  # Keep exact 75 frames matched across balanced & realtime in baseline/after!
    vid_lat, vid_ocr, vid_obj, vid_pl = [], [], [], []
    vid_ocr_calls = 0
    vid_ocr_cache_hits = 0
    vid_ocr_retries = 0
    vid_plate_hits = 0
    vid_veh_assoc = 0
    vid_status = {"Confirmed": 0, "Uncertain": 0, "Unreadable": 0}
    t_v0 = time.perf_counter()
    for fidx, frm in enumerate(vid_frames):
        if stride > 1 and (fidx % stride != 0):
            continue
        fr = pipe.process_frame(frm, frame_idx=fidx, track=True)
        vid_lat.append(fr.latency_ms)
        vid_ocr.append(fr.ocr_ms)
        vid_obj.append(fr.obj_det_ms)
        vid_pl.append(fr.plate_det_ms)
        vid_ocr_calls += fr.ocr_calls_made
        vid_ocr_cache_hits += int(getattr(fr, "ocr_cache_hits", 0))
        vid_ocr_retries += int(getattr(fr, "ocr_retries", 0))
        vid_plate_hits += len(fr.plates)
        for pr in fr.plates:
            vid_status[pr.ocr.recognition_status] = vid_status.get(pr.ocr.recognition_status, 0) + 1
            if pr.plate.vehicle_index is not None or pr.plate.vehicle_track_id is not None:
                vid_veh_assoc += 1
    vid_wall = max(1e-6, time.perf_counter() - t_v0)
    trk_sum = pipe.tracker.get_summary()

    c1 = p_proc.cpu_times()
    w1 = max(1e-6, time.perf_counter() - w0)
    cpu_pct = round(100.0 * ((c1.user + c1.system) - (c0.user + c0.system)) / (w1 * max(1, os.cpu_count() or 1)), 1)
    rss = _get_rss_mb()

    mean_tot_i = float(np.mean(all_tot_ms)) if all_tot_ms else 0.0
    mean_v_obj = float(np.mean(vid_obj)) if vid_obj else 0.0
    return {
        "mode": mode,
        "warmup_ms": warm,
        "system_info": {
            "active_backend": sys_info["active_backend"],
            "object_detector_device": sys_info["object_detector_device"],
            "plate_detector_device": sys_info["plate_detector_device"],
            "ocr_device": sys_info["ocr_device"],
            "fallback_used": sys_info["fallback_used"],
        },
        "images_benchmark": {
            "total_inferences": len(all_tot_ms),
            "mean_total_ms": round(mean_tot_i, 2),
            "p50_total_ms": round(float(np.median(all_tot_ms)), 2),
            "p95_total_ms": round(float(np.percentile(all_tot_ms, 95)), 2),
            "mean_obj_ms": round(float(np.mean(all_obj_ms)), 2),
            "mean_plate_ms": round(float(np.mean(all_pl_ms)), 2),
            "mean_ocr_ms": round(float(np.mean(all_ocr_ms)), 2),
            "p50_ocr_ms": round(float(np.median(all_ocr_ms)), 2),
            "p95_ocr_ms": round(float(np.percentile(all_ocr_ms, 95)), 2),
            "app_fps": round(1000.0 / max(1e-6, mean_tot_i), 2),
            "detector_fps": round(1000.0 / max(1e-6, float(np.mean(all_obj_ms))), 2),
            "ocr_calls_per_image": round(total_ocr_calls / max(1, len(all_tot_ms)), 2),
            "ocr_retries_total": total_ocr_retries,
            "plate_detections_total": total_plate_dets,
            "vehicle_associated_plates": total_veh_assoc,
            "vehicle_association_rate": round(total_veh_assoc / max(1, total_plate_dets), 4),
            "unique_recognized_texts": sorted(unique_plate_texts),
            "status_counts": status_totals,
            "per_image": img_rows,
        },
        "video_75f_benchmark": {
            "processed_frames": len(vid_lat),
            "wall_sec": round(vid_wall, 2),
            "app_fps": round(len(vid_lat) / vid_wall, 2),
            "detector_fps": round(1000.0 / max(1e-6, mean_v_obj), 2),
            "mean_frame_ms": round(float(np.mean(vid_lat)), 2),
            "mean_obj_ms": round(mean_v_obj, 2),
            "mean_plate_ms": round(float(np.mean(vid_pl)), 2),
            "mean_ocr_ms": round(float(np.mean(vid_ocr)), 2),
            "p50_ocr_ms": round(float(np.median(vid_ocr)), 2),
            "p95_ocr_ms": round(float(np.percentile(vid_ocr, 95)), 2),
            "plate_detections_total": vid_plate_hits,
            "vehicle_associated_plates": vid_veh_assoc,
            "vehicle_association_rate": round(vid_veh_assoc / max(1, vid_plate_hits), 4),
            "total_ocr_calls": vid_ocr_calls,
            "ocr_cache_hits": vid_ocr_cache_hits,
            "ocr_retries": vid_ocr_retries,
            "ocr_calls_saved": max(0, vid_plate_hits - vid_ocr_calls),
            "ocr_calls_per_frame": round(vid_ocr_calls / max(1, len(vid_lat)), 3),
            "unique_track_ids": trk_sum["unique_track_ids"],
            "tracked_vehicles": trk_sum["tracked_vehicles"],
            "ocr_calls_per_unique_track": round(vid_ocr_calls / max(1, trk_sum["unique_track_ids"]), 2),
            "status_counts": vid_status,
            "recognized_plates": trk_sum["recognized_vehicle_plates"],
        },
        "resources": {"cpu_pct": cpu_pct, **rss},
    }


def bench_live_camera_ws(num_frames: int = 20) -> Dict[str, Any]:
    from backend.server import app  # noqa: E402

    cap = cv2.VideoCapture(str(SAMPLE_VID))
    b64_frames = []
    for _ in range(num_frames):
        ok, frm = cap.read()
        if not ok:
            break
        ok_enc, buf = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_enc:
            b64_frames.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"))
    cap.release()

    client = TestClient(app)
    client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })

    ocr_ms_list = []
    tot_ms_list = []
    last_state = {}
    t0 = time.perf_counter()
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"action": "reset_camera"})
        assert ws.receive_json()["type"] == "reset_ok"
        for idx, b64 in enumerate(b64_frames):
            ws.send_json({"action": "camera_frame", "image_b64": b64, "frame_idx": idx, "track": True})
            msg = ws.receive_json()
            assert msg["type"] == "frame", msg
            st = msg["state"]
            last_state = st
            ocr_ms_list.append(float(st["stage_timings_ms"]["ocr_ms"]))
            tot_ms_list.append(float(st["latency_ms"]))
        ws.send_json({"action": "reset_camera"})
        _ = ws.receive_json()
    wall = max(1e-6, time.perf_counter() - t0)
    return {
        "frames_sent": len(b64_frames),
        "analyzed_frames": last_state.get("analyzed_frames"),
        "dropped_frames": last_state.get("dropped_frames"),
        "wall_sec": round(wall, 2),
        "app_fps": round(len(b64_frames) / wall, 2),
        "mean_frame_ms": round(float(np.mean(tot_ms_list)), 2),
        "mean_ocr_ms": round(float(np.mean(ocr_ms_list)), 2),
        "p50_ocr_ms": round(float(np.median(ocr_ms_list)), 2),
        "p95_ocr_ms": round(float(np.percentile(ocr_ms_list, 95)), 2),
        "hardware": last_state.get("hardware"),
        "ocr_telemetry": last_state.get("ocr_telemetry"),
        "recognized_plates": [
            {"text": p.get("plate_text"), "status": p.get("recognition_status"), "track_id": p.get("vehicle_track_id")}
            for p in last_state.get("plate_records", [])
        ],
    }


def _spawn_worker(stage: str, arg: str) -> Dict[str, Any]:
    res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--stage", stage, "--worker-arg", arg],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Worker {stage}/{arg} failed:\n{res.stderr}\n{res.stdout}")
    for ln in reversed(res.stdout.splitlines()):
        if ln.startswith("WORKER_JSON="):
            return json.loads(ln[len("WORKER_JSON="):])
    raise RuntimeError(f"Missing WORKER_JSON from {stage}/{arg}:\n{res.stdout}")


def run_suite(out_path: Path) -> None:
    power_start = _get_power_info()
    ov_probe = probe_openvino_devices()
    gt_records = json.loads(GT_JSON.read_text(encoding="utf-8"))

    # A. Isolated 25 GT crops across balanced/accuracy/realtime + stress sets
    bal_cfg = PROCESSING_MODE_CONFIGS["balanced"]
    acc_cfg = PROCESSING_MODE_CONFIGS["accuracy"]
    rt_cfg = PROCESSING_MODE_CONFIGS["realtime"]

    ocr_bal = NumberPlateOCR(
        min_confidence=0.45,
        fast_mode=bool(bal_cfg["ocr_fast_mode"]),
        use_cls=bool(bal_cfg["ocr_use_cls"]),
        det_limit_side_len=int(bal_cfg["ocr_det_limit_side_len"]),
        early_exit_conf=float(bal_cfg["ocr_early_exit_conf"]),
    )
    ocr_acc = NumberPlateOCR(
        min_confidence=0.45,
        fast_mode=bool(acc_cfg["ocr_fast_mode"]),
        use_cls=bool(acc_cfg["ocr_use_cls"]),
        det_limit_side_len=int(acc_cfg["ocr_det_limit_side_len"]),
        early_exit_conf=float(acc_cfg["ocr_early_exit_conf"]),
    )
    ocr_rt = NumberPlateOCR(
        min_confidence=0.45,
        fast_mode=bool(rt_cfg["ocr_fast_mode"]),
        use_cls=bool(rt_cfg["ocr_use_cls"]),
        det_limit_side_len=int(rt_cfg["ocr_det_limit_side_len"]),
        early_exit_conf=float(rt_cfg["ocr_early_exit_conf"]),
    )

    crops_results = {
        "balanced_clean_25": bench_crops("balanced_clean_25", ocr_bal, gt_records),
        "accuracy_clean_25": bench_crops("accuracy_clean_25", ocr_acc, gt_records),
        "realtime_clean_25": bench_crops("realtime_clean_25", ocr_rt, gt_records),
        "balanced_low_light_25": bench_crops("balanced_low_light_25", ocr_bal, gt_records, _apply_low_light),
        "balanced_motion_blur_25": bench_crops("balanced_motion_blur_25", ocr_bal, gt_records, _apply_motion_blur),
    }

    # B & C in clean isolated subprocesses per preset
    balanced_e2e = _spawn_worker("worker_pipeline", "balanced")
    realtime_e2e = _spawn_worker("worker_pipeline", "realtime")
    # D live camera WS in clean subprocess
    camera_ws = _spawn_worker("worker_camera", "20")

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "power_start": power_start,
        "power_end": _get_power_info(),
        "openvino_probe": ov_probe,
        "crops_benchmark": crops_results,
        "pipeline_balanced_igpu": balanced_e2e,
        "pipeline_realtime_igpu": realtime_e2e,
        "live_camera_ws": camera_ws,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    print("Crop summary:", {k: {x: v[x] for x in ("exact_matches","exact_accuracy","character_error_rate","mean_latency_ms","p50_latency_ms","p95_latency_ms","mean_det_stage_ms","mean_rec_stage_ms")} for k, v in crops_results.items()})
    print("Balanced Img/Vid:", balanced_e2e["images_benchmark"]["mean_total_ms"], "ms / ocr=", balanced_e2e["images_benchmark"]["mean_ocr_ms"], "ms | vid75 appFPS=", balanced_e2e["video_75f_benchmark"]["app_fps"], "mean_ocr=", balanced_e2e["video_75f_benchmark"]["mean_ocr_ms"], "ocr_calls=", balanced_e2e["video_75f_benchmark"]["total_ocr_calls"])
    print("Realtime Img/Vid:", realtime_e2e["images_benchmark"]["mean_total_ms"], "ms / ocr=", realtime_e2e["images_benchmark"]["mean_ocr_ms"], "ms | vid75 appFPS=", realtime_e2e["video_75f_benchmark"]["app_fps"], "mean_ocr=", realtime_e2e["video_75f_benchmark"]["mean_ocr_ms"], "ocr_calls=", realtime_e2e["video_75f_benchmark"]["total_ocr_calls"])
    print("Live Camera WS:", {k: v for k, v in camera_ws.items() if k != "recognized_plates"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["baseline", "after", "worker_pipeline", "worker_camera"], default="baseline")
    parser.add_argument("--worker-arg", default="")
    args = parser.parse_args()

    if args.stage == "worker_pipeline":
        print("WORKER_JSON=" + json.dumps(bench_images_and_video(args.worker_arg or "balanced")))
    elif args.stage == "worker_camera":
        print("WORKER_JSON=" + json.dumps(bench_live_camera_ws(int(args.worker_arg or 20))))
    elif args.stage == "baseline":
        run_suite(METRICS_DIR / "phase_e_ocr_baseline.json")
    else:
        run_suite(METRICS_DIR / "phase_e_ocr_after.json")


if __name__ == "__main__":
    main()
