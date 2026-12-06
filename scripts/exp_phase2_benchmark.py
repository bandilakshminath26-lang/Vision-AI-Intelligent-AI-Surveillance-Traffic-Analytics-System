"""Phase 2 Reproducible Benchmark Suite:
1. Measures baseline pipeline (Cold/Warm image, Video, Simulated Camera, OCR accuracy, RAM).
2. Compares PyTorch CPU vs OpenVINO CPU vs OpenVINO Intel GPU ('xpu') in isolated subprocesses.
3. Measures after-optimization performance and parity cleanly using identical inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCH_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
BENCH_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
DC_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval"
OCR_MOD = ROOT / "src" / "ocr_engine.py"
OUT_JSON = ROOT / "results" / "metrics" / "phase2_optimization_eval.json"


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 1)


def _run_worker(task: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        task,
        "--cfg",
        json.dumps(cfg),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Worker {task} failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("WORKER_JSON="):
            return json.loads(line[len("WORKER_JSON="):])
    raise RuntimeError(f"Worker {task} did not emit WORKER_JSON:\n{res.stdout}\n{res.stderr}")


def worker_pipeline_image(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from src.object_detector import load_image_bgr
    from src.pipeline import AIVisionPipeline

    t_init0 = time.perf_counter()
    if cfg.get("object_device") or cfg.get("plate_device"):
        # Explicit hybrid split benchmark (e.g. OpenVINO GPU object det + PyTorch CPU plate det)
        from src.object_detector import ObjectDetector
        from src.plate_detector import PlateDetector
        pipe = AIVisionPipeline(
            object_model_path=cfg.get("object_model_path"),
            plate_model_path=cfg.get("plate_model_path"),
            device=cfg.get("plate_device", "cpu"),
            imgsz=cfg.get("obj_imgsz"),
            plate_imgsz=cfg.get("plate_imgsz"),
            processing_mode=cfg.get("mode", "balanced"),
        )
        if cfg.get("object_device") and cfg.get("object_model_path"):
            pipe.object_detector = ObjectDetector(
                model_path=cfg["object_model_path"],
                device=cfg["object_device"],
                conf_threshold=0.25,
                imgsz=int(cfg.get("obj_imgsz") or 640),
            )
    else:
        pipe = AIVisionPipeline(
            object_model_path=cfg.get("object_model_path"),
            plate_model_path=cfg.get("plate_model_path"),
            device=cfg.get("device", "auto"),
            imgsz=cfg.get("obj_imgsz"),
            plate_imgsz=cfg.get("plate_imgsz"),
            processing_mode=cfg.get("mode", "balanced"),
        )
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    img = load_image_bgr(BENCH_IMG)

    # Cold Run 0 (no warmup) unless warmup_first requested
    t_w0 = time.perf_counter()
    warm_info = pipe.warmup() if cfg.get("warmup_first", True) else {}
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    runs = int(cfg.get("runs", 3))
    cold_res = pipe.process_frame(img, frame_idx=0, track=False)
    warm_totals, warm_obj, warm_plate, warm_ocr = [], [], [], []
    last_res = cold_res
    for _ in range(runs):
        r = pipe.process_frame(img, frame_idx=0, track=False)
        warm_totals.append(r.latency_ms)
        warm_obj.append(r.obj_det_ms)
        warm_plate.append(r.plate_det_ms)
        warm_ocr.append(r.ocr_ms)
        last_res = r

    return {
        "label": cfg.get("label", cfg.get("mode")),
        "mode": cfg.get("mode"),
        "device": pipe.device,
        "object_model": Path(pipe.object_detector.model_path).name,
        "plate_model": Path(pipe.plate_detector.model_path).name,
        "init_ms": round(init_ms, 1),
        "warmup_ms": round(warmup_ms, 1),
        "warm_details": warm_info,
        "cold_total_ms": round(cold_res.latency_ms, 1),
        "warm_mean_total_ms": round(float(np.mean(warm_totals)), 1),
        "warm_p50_total_ms": round(float(np.median(warm_totals)), 1),
        "warm_p95_total_ms": round(float(np.percentile(warm_totals, 95)), 1),
        "mean_obj_det_ms": round(float(np.mean(warm_obj)), 1),
        "mean_plate_det_ms": round(float(np.mean(warm_plate)), 1),
        "mean_ocr_ms": round(float(np.mean(warm_ocr)), 1),
        "effective_fps": round(1000.0 / max(1e-6, float(np.mean(warm_totals))), 2),
        "detected_objects": len(last_res.objects),
        "detected_plates": [
            {
                "text": p.ocr.text,
                "status": p.ocr.recognition_status,
                "conf": round(p.ocr.confidence, 3),
            }
            for p in last_res.plates
        ],
        "rss_mb": _rss_mb(),
    }


def worker_video_bench(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from src.pipeline import AIVisionPipeline

    pipe = AIVisionPipeline(
        object_model_path=cfg.get("object_model_path"),
        plate_model_path=cfg.get("plate_model_path"),
        device=cfg.get("device", "auto"),
        imgsz=cfg.get("obj_imgsz"),
        plate_imgsz=cfg.get("plate_imgsz"),
        processing_mode=cfg.get("mode", "balanced"),
        tracker_type=cfg.get("tracker", "bytetrack"),
    )
    pipe.warmup()
    with tempfile.TemporaryDirectory() as td:
        out_vid = Path(td) / "bench_out.mp4"
        res = pipe.process_video(
            BENCH_VID,
            out_vid,
            frame_stride=int(cfg.get("stride", 1)),
            max_frames=int(cfg.get("max_frames", 24)),
        )
        out_size = out_vid.stat().st_size if out_vid.exists() else 0
        cap = cv2.VideoCapture(str(out_vid))
        fc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fc_str = "".join([chr((fc_int >> 8 * i) & 0xFF) for i in range(4)])
        read_ok, _ = cap.read()
        cap.release()
    d = res.to_dict()
    d["output_size_kb"] = round(out_size / 1024.0, 1)
    d["exported_codec"] = fc_str
    d["video_readable"] = bool(read_ok)
    d["rss_mb"] = _rss_mb()
    d["label"] = cfg.get("label", cfg.get("mode"))
    return d


def worker_ocr_bench(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from src.object_detector import load_image_bgr
    from src.ocr_engine import NumberPlateOCR, compute_cer, levenshtein_distance

    ocr = NumberPlateOCR(
        min_confidence=0.45,
        fast_mode=bool(cfg.get("fast_mode", True)),
        use_cls=bool(cfg.get("use_cls", False)),
        det_limit_side_len=int(cfg.get("det_limit_side_len", 320)),
        det_limit_type="max",
        early_exit_conf=float(cfg.get("early_exit_conf", 0.80)),
        single_candidate_only=bool(cfg.get("single_candidate_only", False)),
        intra_op_threads=4,
    )
    ocr.warmup()

    gt_records = json.loads((DC_DIR / "ocr_ground_truth.json").read_text(encoding="utf-8"))
    exact = 0
    total_edits = 0
    total_chars = 0
    lats = []
    status_counts = {"Confirmed": 0, "Uncertain": 0, "Unreadable": 0}
    for rec in gt_records:
        crop = cv2.imread(str(ROOT / rec["padded_crop_file"]))
        gt = rec["ground_truth_text"].strip().upper()
        t0 = time.perf_counter()
        res = ocr.recognize(crop)
        lats.append((time.perf_counter() - t0) * 1000.0)
        status_counts[res.recognition_status] = status_counts.get(res.recognition_status, 0) + 1
        pred = res.text if res.text else ""
        if pred == gt:
            exact += 1
        total_edits += levenshtein_distance(gt, pred)
        total_chars += len(gt)

    mean_cer = float(total_edits / max(1, total_chars))
    return {
        "total_plates": len(gt_records),
        "exact_matches": exact,
        "exact_accuracy": round(exact / max(1, len(gt_records)), 4),
        "character_error_rate": round(mean_cer, 4),
        "character_accuracy": round(max(0.0, 1.0 - mean_cer), 4),
        "mean_latency_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
        "p50_latency_ms": round(float(np.median(lats)), 2) if lats else 0.0,
        "status_counts": status_counts,
        "rss_mb": _rss_mb(),
    }


def worker_camera_burst(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Send a rapid burst of webcam frames through FastAPI /ws/stream to verify real accounting."""
    import base64
    from fastapi.testclient import TestClient
    from backend.server import app

    client = TestClient(app)
    img_b64 = "data:image/jpeg;base64," + base64.b64encode(BENCH_IMG.read_bytes()).decode("ascii")
    # First bootstrap + warm up
    _ = client.get("/api/state")
    frames_sent = int(cfg.get("frames_sent", 5))
    t0 = time.perf_counter()
    msgs = []
    with client.websocket_connect("/ws/stream") as ws:
        # Frame 0 establishes consumer loop
        ws.send_json({"action": "camera_frame", "image_b64": img_b64, "frame_idx": 0, "track": True})
        m0 = ws.receive_json()
        if m0.get("type") == "frame":
            msgs.append(m0["state"])
        # Send frame 1 and wait briefly so consumer pops it, then burst frames 2..4 so stale ones drop
        ws.send_json({"action": "camera_frame", "image_b64": img_b64, "frame_idx": 1, "track": True})
        time.sleep(0.06)
        for i in range(2, frames_sent):
            ws.send_json({"action": "camera_frame", "image_b64": img_b64, "frame_idx": i, "track": True})
            time.sleep(0.01)
        # Receive in-flight frame 1 and latest coalesced frame
        for _ in range(2):
            m = ws.receive_json()
            if m.get("type") == "frame":
                msgs.append(m["state"])
        ws.send_json({"action": "reset_camera"})
        while True:
            r = ws.receive_json()
            if r.get("type") == "reset_ok":
                break
            if r.get("type") == "frame":
                msgs.append(r["state"])
    elapsed = max(1e-6, time.perf_counter() - t0)
    last_st = msgs[-1] if msgs else {}
    return {
        "frames_sent": frames_sent,
        "frames_processed_msgs": len(msgs),
        "reported_analyzed_frames": last_st.get("analyzed_frames"),
        "reported_skipped_frames": last_st.get("skipped_frames"),
        "reported_dropped_frames": last_st.get("dropped_frames"),
        "reported_received_frames": last_st.get("received_frames"),
        "reported_active_tracks": last_st.get("stats", {}).get("active_tracks"),
        "reported_unique_tracks": last_st.get("stats", {}).get("unique_tracks"),
        "has_3_stat_scopes": all(k in (last_st.get("stats_breakdown") or {}) for k in ("current_frame", "active_tracked", "cumulative_unique")),
        "elapsed_sec": round(elapsed, 2),
        "effective_burst_fps": round(len(msgs) / elapsed, 2),
        "rss_mb": _rss_mb(),
    }


def worker_memory_repeat(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify RAM stability over repeated image + video processing cycles."""
    from src.object_detector import load_image_bgr
    from src.pipeline import AIVisionPipeline

    pipe = AIVisionPipeline(processing_mode="balanced")
    pipe.warmup()
    img = load_image_bgr(BENCH_IMG)
    rss_start = _rss_mb()
    for i in range(int(cfg.get("iters", 12))):
        _ = pipe.process_frame(img, frame_idx=i, track=False)
    rss_after = _rss_mb()
    return {
        "iterations": int(cfg.get("iters", 12)),
        "rss_after_warmup_mb": rss_start,
        "rss_after_repeats_mb": rss_after,
        "rss_delta_mb": round(rss_after - rss_start, 1),
    }


def run_stage(stage: str) -> None:
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}

    ov_obj_640 = str(ROOT / "models" / "object_detection" / "yolo26n_640_openvino_model")
    ov_obj_416 = str(ROOT / "models" / "object_detection" / "yolo26n_416_openvino_model")
    ov_plate_416 = str(ROOT / "models" / "number_plate" / "best_416_openvino_model")
    pt_obj_640 = str(ROOT / "models" / "object_detection" / "yolo26n.pt")
    pt_plate_n = str(ROOT / "models" / "number_plate" / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best.pt")

    if stage == "baseline":
        print("[Stage: baseline] Benchmarking PyTorch Modes, OpenVINO CPU, and OpenVINO GPU...")
        device_matrix = [
            _run_worker("pipeline_image", {
                "label": "PyTorch CPU (Balanced 640)",
                "mode": "balanced", "device": "cpu", "runs": 3, "warmup_first": False,
            }),
            _run_worker("pipeline_image", {
                "label": "OpenVINO CPU (640+416 OV)",
                "mode": "balanced", "object_model_path": ov_obj_640, "plate_model_path": ov_plate_416,
                "device": "cpu", "obj_imgsz": 640, "plate_imgsz": 416, "runs": 3, "warmup_first": False,
            }),
            _run_worker("pipeline_image", {
                "label": "OpenVINO GPU xpu (640+416 OV)",
                "mode": "balanced", "object_model_path": ov_obj_640, "plate_model_path": ov_plate_416,
                "device": "xpu", "obj_imgsz": 640, "plate_imgsz": 416, "runs": 3, "warmup_first": False,
            }),
            _run_worker("pipeline_image", {
                "label": "OpenVINO GPU xpu (416+416 OV RealTime)",
                "mode": "realtime", "object_model_path": ov_obj_416, "plate_model_path": ov_plate_416,
                "device": "xpu", "obj_imgsz": 416, "plate_imgsz": 416, "runs": 3, "warmup_first": False,
            }),
        ]
        # Note: in config #4, plate_detector got device="xpu" which fails or falls back on .pt? Wait -> let's see if AIVisionPipeline passes device to PlateDetector!
        baseline_modes = [
            _run_worker("pipeline_image", {"label": "Baseline Balanced (PyTorch CPU)", "mode": "balanced", "runs": 3, "warmup_first": False}),
            _run_worker("pipeline_image", {"label": "Baseline Real-Time (PyTorch CPU)", "mode": "realtime", "runs": 3, "warmup_first": False}),
        ]
        baseline_video = [
            _run_worker("video_bench", {"label": "Baseline Video Balanced (stride=1, 24f)", "mode": "balanced", "stride": 1, "max_frames": 24}),
            _run_worker("video_bench", {"label": "Baseline Video Real-Time (stride=2, 24f)", "mode": "realtime", "stride": 2, "max_frames": 24}),
        ]
        baseline_ocr = _run_worker("ocr_bench", {"fast_mode": True, "det_limit_side_len": 320, "early_exit_conf": 0.80})
        existing["baseline"] = {
            "image_modes": baseline_modes,
            "video_modes": baseline_video,
            "ocr_datacluster_25": baseline_ocr,
            "camera_burst": _run_worker("camera_burst", {"frames_sent": 5}),
        }
        existing["cpu_vs_openvino_matrix"] = device_matrix
        OUT_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print("Saved baseline & OpenVINO matrix ->", OUT_JSON)

    elif stage == "after":
        print("[Stage: after] Benchmarking Optimized Pipeline across Image, Video, Camera, Memory & OCR...")
        after_modes = [
            _run_worker("pipeline_image", {"label": "After Balanced (PyTorch CPU)", "mode": "balanced", "runs": 3, "warmup_first": False}),
            _run_worker("pipeline_image", {
                "label": "After Hybrid OV GPU (640 xpu Obj + PyTorch Plate)",
                "mode": "balanced",
                "object_model_path": ov_obj_640,
                "plate_model_path": pt_plate_n,
                "object_device": "xpu",
                "plate_device": "cpu",
                "obj_imgsz": 640,
                "plate_imgsz": 416,
                "runs": 3,
                "warmup_first": False,
            }),
            _run_worker("pipeline_image", {"label": "After Real-Time (PyTorch CPU)", "mode": "realtime", "runs": 3, "warmup_first": False}),
        ]
        after_video = [
            _run_worker("video_bench", {"label": "After Video Balanced (stride=1, 24f)", "mode": "balanced", "stride": 1, "max_frames": 24}),
            _run_worker("video_bench", {"label": "After Video Real-Time (stride=2, 24f)", "mode": "realtime", "stride": 2, "max_frames": 24}),
        ]
        after_ocr = _run_worker("ocr_bench", {"fast_mode": True, "det_limit_side_len": 320, "early_exit_conf": 0.80})
        existing["after"] = {
            "image_modes": after_modes,
            "video_modes": after_video,
            "ocr_datacluster_25": after_ocr,
            "camera_burst": _run_worker("camera_burst", {"frames_sent": 5}),
            "memory_repeat_test": _run_worker("memory_repeat", {"iters": 12}),
        }
        OUT_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print("Saved after-optimization benchmarks ->", OUT_JSON)

    elif stage == "hybrid_probe":
        print("[Stage: hybrid_probe] Testing Hybrid OpenVINO GPU ObjDet + PyTorch CPU Batched PlateDet + Camera Burst...")
        hyb = _run_worker("pipeline_image", {
            "label": "Hybrid OV GPU Obj (640 xpu) + PyTorch Plate (CPU batched)",
            "mode": "balanced",
            "object_model_path": ov_obj_640,
            "plate_model_path": pt_plate_n,
            "object_device": "xpu",
            "plate_device": "cpu",
            "obj_imgsz": 640,
            "plate_imgsz": 416,
            "runs": 3,
            "warmup_first": False,
        })
        mat = existing.get("cpu_vs_openvino_matrix", [])
        mat = [x for x in mat if not x.get("label", "").startswith("Hybrid")]
        mat.append(hyb)
        existing["cpu_vs_openvino_matrix"] = mat
        existing.setdefault("baseline", {})["camera_burst"] = _run_worker("camera_burst", {"frames_sent": 5})
        OUT_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print("Saved hybrid & camera burst ->", OUT_JSON)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["baseline", "after", "hybrid_probe"], default=None)
    parser.add_argument("--worker", choices=["pipeline_image", "video_bench", "ocr_bench", "camera_burst", "memory_repeat"], default=None)
    parser.add_argument("--cfg", default="{}")
    args = parser.parse_args()

    if args.worker:
        cfg = json.loads(args.cfg)
        fn = {
            "pipeline_image": worker_pipeline_image,
            "video_bench": worker_video_bench,
            "ocr_bench": worker_ocr_bench,
            "camera_burst": worker_camera_burst,
            "memory_repeat": worker_memory_repeat,
        }[args.worker]
        res = fn(cfg)
        print("WORKER_JSON=" + json.dumps(res))
        return

    if args.stage:
        run_stage(args.stage)


if __name__ == "__main__":
    main()
