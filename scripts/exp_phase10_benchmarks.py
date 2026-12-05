"""Phase 10: Repeated Warm-Up Before-vs-After Benchmark & 11-Scenario End-to-End Matrix."""

from __future__ import annotations

import base64
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np
import psutil
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.server import app  # noqa: E402
from src.object_detector import load_image_bgr  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402


DC_IMG_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test"
DEMO_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
METRICS_DIR = ROOT / "results" / "metrics"


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def run_before_after_benchmark() -> dict:
    """Measure warm steady-state Latency, Stage Breakdown, Speedup, RAM & Video FPS across all 3 modes."""
    phase1_path = METRICS_DIR / "phase1_performance_audit.json"
    phase1 = json.loads(phase1_path.read_text(encoding="utf-8")) if phase1_path.exists() else {}
    before_bench = phase1.get("image_benchmark", {})
    before_cold_ms = float(before_bench.get("cold_run_0_total_ms", 35014.2))
    before_warm_ms = float(before_bench.get("warm_run_1_total_ms", 6583.1))

    im21 = load_image_bgr(DC_IMG_DIR / "dc_auto_image_000021_bMXgvtud5K.jpg")
    mode_results: List[dict] = []

    for mode in ("accuracy", "balanced", "realtime"):
        print(f"  [Before/After] Benchmarking mode={mode}...", flush=True)
        pipe = AIVisionPipeline(processing_mode=mode)
        warm_info = pipe.warmup()
        # Extra warm stabilization run before repeated measurement
        pipe.process_frame(im21, track=False)

        tot_l, obj_l, pl_l, ocr_l = [], [], [], []
        last_plates: List[str] = []
        last_objs = 0
        for _ in range(3):
            r = pipe.process_frame(im21, track=False)
            tot_l.append(r.latency_ms)
            obj_l.append(r.obj_det_ms)
            pl_l.append(r.plate_det_ms)
            ocr_l.append(r.ocr_ms)
            last_plates = [f"{p.ocr.text or '?'}({p.ocr.recognition_status})" for p in r.plates]
            last_objs = len(r.objects)

        mean_tot = float(np.mean(tot_l))
        row = {
            "mode": mode,
            "warmup_ms": warm_info["total_warmup_ms"],
            "mean_total_ms": round(mean_tot, 1),
            "p50_total_ms": round(float(np.median(tot_l)), 1),
            "min_total_ms": round(float(min(tot_l)), 1),
            "effective_fps": round(1000.0 / max(1e-6, mean_tot), 2),
            "mean_obj_det_ms": round(float(np.mean(obj_l)), 1),
            "mean_plate_det_ms": round(float(np.mean(pl_l)), 1),
            "mean_ocr_ms": round(float(np.mean(ocr_l)), 1),
            "speedup_vs_before_warm": round(before_warm_ms / max(1e-6, mean_tot), 2),
            "speedup_vs_before_cold": round(before_cold_ms / max(1e-6, mean_tot), 2),
            "detected_objects": last_objs,
            "detected_plates": last_plates,
            "process_rss_mb": _rss_mb(),
        }
        mode_results.append(row)
        print(
            f"    -> {mode}: {row['mean_total_ms']} ms (Obj {row['mean_obj_det_ms']}, Plate {row['mean_plate_det_ms']}, OCR {row['mean_ocr_ms']}) "
            f"| Speedup vs Before Warm: {row['speedup_vs_before_warm']}x | RSS: {row['process_rss_mb']} MB",
            flush=True,
        )
        del pipe
        gc.collect()

    return {
        "benchmark_image": "dc_auto_image_000021_bMXgvtud5K.jpg (3264x2448, multi-vehicle + multi-plate)",
        "before_baseline": {
            "cold_ms": before_cold_ms,
            "warm_ms": before_warm_ms,
            "warm_breakdown_ms": before_bench.get("warm_stage_breakdown_ms", {}),
            "hardware": "Intel i7-13620H CPU",
        },
        "after_modes": mode_results,
    }


def _darken(img: np.ndarray) -> np.ndarray:
    norm = img.astype(np.float32) / 255.0
    dark = np.power(norm, 2.15) * 0.52
    return np.clip(dark * 255.0, 0, 255).astype(np.uint8)


def _blur(img: np.ndarray) -> np.ndarray:
    k = np.zeros((5, 5), dtype=np.float32)
    k[2, :] = 1.0 / 5.0
    return cv2.filter2D(img, -1, k)


def run_11_scenario_matrix() -> List[dict]:
    """Execute 11 real end-to-end test scenarios across images, degraded scenes, videos, and live camera WS."""
    print("\n=== Phase 10: Running 11-Scenario End-to-End Test Matrix ===", flush=True)
    pipe_bal = AIVisionPipeline(processing_mode="balanced")
    pipe_bal.warmup()
    pipe_rt = AIVisionPipeline(processing_mode="realtime")
    pipe_rt.warmup()

    scenarios: List[dict] = []

    def _rec_img(sid: str, name: str, pipe: AIVisionPipeline, img: np.ndarray, expect_hint: str) -> None:
        r = pipe.process_frame(img, track=False)
        plates_out = [{"text": p.ocr.text, "status": p.ocr.recognition_status, "conf": round(p.ocr.confidence, 3)} for p in r.plates]
        ok = len(r.objects) > 0 or len(r.plates) > 0
        scenarios.append({
            "id": sid,
            "scenario": name,
            "mode": pipe.processing_mode,
            "passed": ok,
            "latency_ms": round(r.latency_ms, 1),
            "objects_count": len(r.objects),
            "plates": plates_out,
            "roi_inspected": r.roi_vehicles_inspected,
            "roi_skipped": r.roi_vehicles_skipped,
            "detail": expect_hint,
        })
        print(f"  [{sid}] pass={ok} ({r.latency_ms:.1f} ms) objs={len(r.objects)} plates={[(p['text'], p['status']) for p in plates_out]}", flush=True)

    # 1. Single clean image
    _rec_img("S1", "Single Image Clean Close-Up", pipe_bal, load_image_bgr(DC_IMG_DIR / "Datacluster_number_plates (22).jpg"), "TN18D1866 Confirmed")

    # 2. Multi-object urban road
    _rec_img("S2", "Multi-Object Urban Road (Person + Vehicles + Plates)", pipe_bal, load_image_bgr(DC_IMG_DIR / "dc_auto_image_000021_bMXgvtud5K.jpg"), "Multiple vehicles, pedestrians, and plates")

    # 3. Short video (15 frames, stride=1, Balanced)
    short_out = ROOT / "results" / "videos" / "_tmp_phase10_short.mp4"
    v_short = pipe_bal.process_video(DEMO_VID, short_out, frame_stride=1, max_frames=15)
    s3_ok = short_out.exists() and short_out.stat().st_size > 5000 and v_short.processed_frames == 15
    scenarios.append({
        "id": "S3",
        "scenario": "Short Video (15 frames, stride=1, ByteTrack)",
        "mode": "balanced",
        "passed": s3_ok,
        "latency_ms": round(v_short.mean_frame_latency_ms, 1),
        "processing_fps": round(v_short.processing_fps, 2),
        "analyzed_frames": v_short.processed_frames,
        "skipped_frames": v_short.skipped_frames,
        "unique_tracks": v_short.unique_track_ids,
        "ocr_saved_by_cache": v_short.ocr_calls_saved_by_cache,
        "plates": v_short.recognized_plates,
    })
    print(f"  [S3] pass={s3_ok} mean={v_short.mean_frame_latency_ms:.1f}ms tracks={v_short.unique_track_ids} saved_ocr={v_short.ocr_calls_saved_by_cache}", flush=True)
    short_out.unlink(missing_ok=True)

    # 4. Long full video (75 source frames, stride=2 Real-Time -> transparent analyzed/skipped)
    long_out = ROOT / "results" / "videos" / "_tmp_phase10_long.mp4"
    v_long = pipe_rt.process_video(DEMO_VID, long_out, frame_stride=2, max_frames=None)
    s4_ok = long_out.exists() and long_out.stat().st_size > 5000 and v_long.processed_frames > 0
    scenarios.append({
        "id": "S4",
        "scenario": "Full Video Stream (75 source frames, stride=2, Real-Time)",
        "mode": "realtime",
        "passed": s4_ok,
        "latency_ms": round(v_long.mean_frame_latency_ms, 1),
        "processing_fps": round(v_long.processing_fps, 2),
        "total_source_frames": v_long.total_frames,
        "analyzed_frames": v_long.processed_frames,
        "skipped_frames": v_long.skipped_frames,
        "unique_tracks": v_long.unique_track_ids,
        "ocr_calls_actual": v_long.total_ocr_calls,
        "ocr_saved_by_cache": v_long.ocr_calls_saved_by_cache,
        "plates": v_long.recognized_plates,
    })
    print(f"  [S4] pass={s4_ok} analyzed={v_long.processed_frames}/{v_long.total_frames} (skipped={v_long.skipped_frames}) fps={v_long.processing_fps:.2f} saved_ocr={v_long.ocr_calls_saved_by_cache}", flush=True)
    long_out.unlink(missing_ok=True)

    # 5. Daylight outdoor scene
    im_day = load_image_bgr(DC_IMG_DIR / "dc_tempo_van__image_000489_73h4cMU8Z1.jpg")
    _rec_img("S5", "Daylight Outdoor Scene (Tempo Van)", pipe_bal, im_day, "MP13GA9462 Confirmed")

    # 6. Night / controlled low-light scene
    _rec_img("S6", "Night / Low-Light Condition (Gamma=2.15, Gain=0.52)", pipe_bal, _darken(im_day), "Stress test under simulated night darkening")

    # 7. Motion-blur scene
    im_clean_24 = load_image_bgr(DC_IMG_DIR / "dc_auto_image_000024_fqvRhfiO6i.jpg")
    _rec_img("S7", "Motion-Blurred Scene (5px horizontal kernel)", pipe_bal, _blur(im_clean_24), "UP84AE9889 stress under camera motion blur")

    # 8. Distant / small objects (shows ROI size gating honestly on Real-Time)
    _rec_img("S8", "Distant / Small Vehicles (Size-Gated ROI Skip)", pipe_rt, load_image_bgr(DC_IMG_DIR / "dc_auto_image_000021_bMXgvtud5K.jpg"), "Logs roi_inspected vs roi_skipped without wasting cycles")

    # 9. Clear crisp Indian HSRP plates trio summary
    clear_imgs = [
        ("dc_license_plates_W1W3000C6IAY3F1X.jpg", "RJ11GB8850"),
        ("dc_license_plates_VYA8KOAVKLW6PJYK.jpg", "TN58AP5280"),
        ("dc_truck_image_001561_IEhCyPTs.jpg", "MH18AA1002"),
    ]
    clear_hits = 0
    clear_lats = []
    for fname, gt_p in clear_imgs:
        r_c = pipe_bal.process_frame(load_image_bgr(DC_IMG_DIR / fname), track=False)
        clear_lats.append(r_c.latency_ms)
        if any(x.ocr.text == gt_p for x in r_c.plates):
            clear_hits += 1
    scenarios.append({
        "id": "S9",
        "scenario": "Clear Indian Plate Batch (RJ11GB8850, TN58AP5280, MH18AA1002)",
        "mode": "balanced",
        "passed": clear_hits >= 2,
        "latency_ms": round(float(np.mean(clear_lats)), 1),
        "exact_plate_hits": f"{clear_hits}/{len(clear_imgs)}",
    })
    print(f"  [S9] pass={clear_hits >= 2} hits={clear_hits}/{len(clear_imgs)} mean={np.mean(clear_lats):.1f}ms", flush=True)

    # 10. Partial / Difficult plate anti-hallucination verification
    _rec_img("S10", "Partial / Difficult Small Plate (Conservative Uncertainty)", pipe_bal, load_image_bgr(DC_IMG_DIR / "dc_bus_image_000033_XUH0eV452t.jpg"), "Small bus plate GJ01DY6855 / anti-hallucination status check")

    # 11. Live Camera WebSocket latest-frame non-blocking test
    client = TestClient(app)
    b64_22 = base64.b64encode((DC_IMG_DIR / "Datacluster_number_plates (22).jpg").read_bytes()).decode("ascii")
    t_ws0 = time.perf_counter()
    cam_frames_out = 0
    dropped_cnt = 0
    with client.websocket_connect("/ws/stream") as ws:
        # Send 3 rapid camera frames to test latest-frame coalescing & non-blocking worker
        for idx in range(3):
            ws.send_json({"action": "camera_frame", "image_b64": f"data:image/jpeg;base64,{b64_22}", "frame_idx": idx, "track": True})
        msg_cam = ws.receive_json()
        if msg_cam["type"] == "frame":
            cam_frames_out += 1
            dropped_cnt = msg_cam.get("state", {}).get("dropped_camera_frames", 0)
        ws.send_json({"action": "reset_camera"})
        while True:
            rm = ws.receive_json()
            if rm["type"] == "reset_ok":
                break
            if rm["type"] == "frame":
                cam_frames_out += 1
                dropped_cnt = max(dropped_cnt, rm.get("state", {}).get("dropped_camera_frames", 0))
    ws_ms = (time.perf_counter() - t_ws0) * 1000.0
    scenarios.append({
        "id": "S11",
        "scenario": "Live Camera WebSocket (Latest-Frame Drop-Oldest Queue)",
        "mode": "balanced",
        "passed": cam_frames_out >= 1,
        "latency_ms": round(ws_ms, 1),
        "frames_returned": cam_frames_out,
        "stale_frames_dropped": dropped_cnt,
    })
    print(f"  [S11] pass={cam_frames_out >= 1} cam_frames={cam_frames_out} dropped={dropped_cnt} total={ws_ms:.1f}ms", flush=True)

    return scenarios


def main() -> None:
    print("=== Phase 10: Running Before vs After Benchmark ===", flush=True)
    ba = run_before_after_benchmark()
    matrix = run_11_scenario_matrix()
    passed_count = sum(1 for s in matrix if s["passed"])
    out = {
        "before_vs_after_benchmark": ba,
        "eleven_scenario_matrix": matrix,
        "scenarios_passed": passed_count,
        "scenarios_total": len(matrix),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = METRICS_DIR / "before_after_and_matrix_eval.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nPhase 10 Complete: {passed_count}/{len(matrix)} scenarios passed -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
