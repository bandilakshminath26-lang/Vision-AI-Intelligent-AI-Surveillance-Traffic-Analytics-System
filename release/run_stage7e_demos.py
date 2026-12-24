"""VisionGuard AI Phase 7 — Stage 7B, 7D & 7E Verification, Installation Check & 8-Scenario Demo Runner.

Executes strictly read-only against Phase 1-6 evidence and production weights.
Saves reproducible benchmark & demo telemetry into `release/stage7e_demonstration_results.json`.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
from fastapi.testclient import TestClient

PROJ_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = Path(__file__).resolve().parent
STAGE1_FRAMES_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE4_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage4"

sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(STAGE4_WORK))

from backend.server import UPLOAD_DIR, app, runtime  # noqa: E402
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.object_detector import load_image_bgr  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402
from step1_preflight_stage4 import get_battery_status  # noqa: E402

SAMPLE_VID = PROJ_ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
PLATE_IMG_A = PROJ_ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
PLATE_IMG_B = PROJ_ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "Datacluster_number_plates (22).jpg"


def verify_stage7d_installation() -> dict[str, Any]:
    """Verify isolated venv, every package in requirements-prod.txt, and rebuilt frontend SPA bundle."""
    req_lines = [
        ln.strip()
        for ln in (RELEASE_DIR / "requirements-prod.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    pkg_status = []
    missing = []
    for spec in req_lines:
        name = re.split(r"[=<>!~]", spec, maxsplit=1)[0].strip()
        try:
            ver = importlib.metadata.version(name)
            pkg_status.append({"package": name, "spec": spec, "installed_version": ver, "ok": True})
        except importlib.metadata.PackageNotFoundError:
            pkg_status.append({"package": name, "spec": spec, "installed_version": None, "ok": False})
            missing.append(name)

    dist_index = PROJ_ROOT / "frontend" / "dist" / "index.html"
    js_assets = list((PROJ_ROOT / "frontend" / "dist" / "assets").glob("*.js")) if (PROJ_ROOT / "frontend" / "dist" / "assets").exists() else []
    bundle_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in js_assets)
    ui_markers = {
        "index_html_exists": dist_index.exists(),
        "has_intel_gpu_default_label": "INTEL_GPU (Default" in bundle_text,
        "has_actual_hw_status_panel": "Actual Active Hardware Status" in bundle_text,
        "has_live_hw_pill": "HW:" in bundle_text,
    }
    return {
        "isolated_venv": (sys.prefix != sys.base_prefix),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "packages_checked": len(pkg_status),
        "missing_packages": missing,
        "all_packages_ok": len(missing) == 0,
        "frontend_bundle_checks": ui_markers,
        "all_ui_markers_ok": all(ui_markers.values()),
    }


def verify_stage7b_new_fixes() -> dict[str, Any]:
    """Verify Bug-7A-1 (corrupt video cleanup) & Bug-7A-2 (lifespan shutdown closes runtime cleanly)."""
    up_vid_dir = UPLOAD_DIR / "videos"
    before_files = set(p.name for p in up_vid_dir.glob("*")) if up_vid_dir.exists() else set()

    with TestClient(app) as client:
        # 1. Trigger healthy state & ensure pipeline initializes
        h0 = client.get("/api/health")
        assert h0.status_code == 200 and h0.json()["ok"] is True
        pipe_was_loaded = runtime.pipeline is not None

        # 2. Upload corrupt MP4 bytes -> must return 400 and leave ZERO orphaned files on disk
        bad_mp4 = client.post(
            "/api/upload/video",
            files={"file": ("corrupt_stage7b_test.mp4", b"\x00\x00\x00\x18ftypmp42BADPAYLOAD", "video/mp4")},
        )
        assert bad_mp4.status_code == 400, f"Expected 400 on corrupt video, got {bad_mp4.status_code}"

        # 3. Upload empty MP4 bytes -> must return 400 cleanly
        empty_mp4 = client.post(
            "/api/upload/video",
            files={"file": ("empty_stage7b.mp4", b"", "video/mp4")},
        )
        assert empty_mp4.status_code == 400

    # After exiting `with TestClient(app)` lifespan MUST have called runtime.close() cleanly!
    after_files = set(p.name for p in up_vid_dir.glob("*")) if up_vid_dir.exists() else set()
    orphans = sorted(after_files - before_files)
    pipe_closed_on_shutdown = (runtime.pipeline is None)

    return {
        "corrupt_video_http_400": (bad_mp4.status_code == 400),
        "empty_video_http_400": (empty_mp4.status_code == 400),
        "orphaned_corrupt_video_files": orphans,
        "pipeline_loaded_during_app_session": pipe_was_loaded,
        "pipeline_closed_cleanly_on_lifespan_shutdown": pipe_closed_on_shutdown,
        "all_stage7b_checks_passed": (bad_mp4.status_code == 400 and empty_mp4.status_code == 400 and len(orphans) == 0 and pipe_closed_on_shutdown),
    }


def run_stage7e_demos() -> dict[str, Any]:
    """Execute and record all 8 Stage 7E reproducible demonstration scenarios cleanly."""
    gt_doc = json.loads((STAGE1_FRAMES_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    probe = probe_openvino_devices()
    use_gpu = bool(probe.get("intel_gpu_available"))
    gpu_backend = "INTEL_GPU" if use_gpu else "CPU"
    proc = psutil.Process(os.getpid())

    demos: dict[str, Any] = {}
    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend=gpu_backend)
    pipe.warmup()
    sys_info = pipe.get_system_info()

    def _run_frame_demo(fk: str, note: str) -> dict[str, Any]:
        fm = gt_doc["frames"][fk]
        img = cv2.imread(str(PROJ_ROOT / fm["source_bmp_path"]))
        assert img is not None, f"Missing frame image {fm['source_bmp_path']}"
        cpu_before = proc.cpu_percent(interval=None)
        res = pipe.process_frame(img, frame_idx=0, track=False)
        cpu_after = proc.cpu_percent(interval=None)
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
        cls_counts: dict[str, int] = {}
        for o in res.objects:
            cls_counts[o.class_name] = cls_counts.get(o.class_name, 0) + 1
        gt_count = sum(
            1 for a in gt_doc["annotations"]
            if a["video_id"] == fm["video_id"] and a["frame_index"] == fm["frame_index"]
        )
        return {
            "frame_key": fk,
            "resolution_wh": [int(img.shape[1]), int(img.shape[0])],
            "gt_vehicle_count": gt_count,
            "detected_total": len(res.objects),
            "detected_by_class": cls_counts,
            "obj_det_ms": round(res.obj_det_ms, 2),
            "e2e_latency_ms": round(res.latency_ms, 2),
            "e2e_fps": round(res.fps, 2),
            "process_rss_mb": rss_mb,
            "cpu_pct_sample": round(cpu_after if cpu_after > 0 else cpu_before, 1),
            "exec_device": sys_info["object_detector_device"],
            "known_failure_case_note": note,
        }

    # Demo 1: Urban traffic detection
    demos["1_urban_traffic_detection"] = _run_frame_demo(
        "V1_urban_gantry__F0030",
        "COCO YOLO26n detects foreground cars cleanly but misses tiny upper-flyover vehicles (<1024 px^2).",
    )
    # Demo 2: Dense junction detection
    demos["2_dense_junction_detection"] = _run_frame_demo(
        "V3_dense_auto_junction__F0035",
        "COCO taxonomy lacks 'Three-wheeler', forcing auto-rickshaws into 'car' or missed detections.",
    )
    # Demo 3: Highway vehicle detection
    demos["3_highway_vehicle_detection"] = _run_frame_demo(
        "V2_highway_street_60fps__F0030",
        "Clean daytime highway recall on medium/near vehicles; compact commercial LCVs can map to car/truck.",
    )
    # Demo 4: Two-wheeler detection
    demos["4_two_wheeler_detection"] = _run_frame_demo(
        "V5_portrait_dense_market__F0015",
        "Dense slow-moving market motorcycles partially recovered; COCO pipeline excludes class 1 bicycle from plate-carrier vehicles.",
    )

    # Demo 5: Vehicle tracking (30 frames of sample traffic video)
    cap = cv2.VideoCapture(str(SAMPLE_VID))
    assert cap.isOpened(), f"Cannot open {SAMPLE_VID}"
    pipe.reset_tracking()
    trk_ids = set()
    trk_lats = []
    frames_run = 0
    for f_idx in range(30):
        ok, frame = cap.read()
        if not ok:
            break
        out = pipe.process_frame(frame, frame_idx=f_idx, track=True)
        trk_lats.append(out.latency_ms)
        for o in out.objects:
            if o.track_id is not None:
                trk_ids.add(o.track_id)
        frames_run += 1
    cap.release()
    mean_trk_ms = float(np.mean(trk_lats))
    demos["5_vehicle_tracking"] = {
        "video": str(SAMPLE_VID.relative_to(PROJ_ROOT)).replace("\\", "/"),
        "frames_processed": frames_run,
        "unique_track_ids": sorted(trk_ids),
        "unique_track_count": len(trk_ids),
        "mean_e2e_ms": round(mean_trk_ms, 2),
        "mean_e2e_fps": round(1000.0 / max(1e-3, mean_trk_ms), 2),
        "exec_device": sys_info["object_detector_device"],
    }

    # Demo 6: Number plate detection & OCR
    anpr_records = []
    for p_img in (PLATE_IMG_A, PLATE_IMG_B):
        bgr = load_image_bgr(p_img)
        out = pipe.process_frame(bgr, frame_idx=0, track=False)
        anpr_records.append({
            "image": p_img.name,
            "plates_detected": len(out.plates),
            "recognized_plates": [
                {
                    "text": p.ocr.text,
                    "confidence": round(float(p.ocr.confidence), 4),
                    "status": p.ocr.recognition_status,
                }
                for p in out.plates
            ],
            "plate_det_ms": round(out.plate_det_ms, 2),
            "ocr_ms": round(out.ocr_ms, 2),
            "e2e_ms": round(out.latency_ms, 2),
        })
    demos["6_number_plate_and_ocr"] = {
        "plate_device": sys_info["plate_detector_device"],
        "ocr_device": sys_info["ocr_device"],
        "samples": anpr_records,
    }
    pipe.close()

    # Demo 7: CPU vs Intel GPU execution (identical sample frame, warm steady-state mean over 5 runs)
    cmp_img = load_image_bgr(PLATE_IMG_A)
    bench_cmp = {}
    modes = [("CPU", "CPU")] + ([("INTEL_GPU", "INTEL_GPU")] if use_gpu else [])
    for lbl, req_be in modes:
        p_cmp = AIVisionPipeline(processing_mode="balanced", accel_backend=req_be)
        p_cmp.warmup()
        _ = p_cmp.process_frame(cmp_img, frame_idx=0, track=False)
        lats, obj_lats = [], []
        last_res = None
        for _ in range(5):
            r = p_cmp.process_frame(cmp_img, frame_idx=0, track=False)
            lats.append(r.latency_ms)
            obj_lats.append(r.obj_det_ms)
            last_res = r
        inf = p_cmp.get_system_info()
        p_cmp.close()
        m_ms = float(np.mean(lats))
        bench_cmp[lbl] = {
            "active_backend": inf["active_backend"],
            "object_detector_device": inf["object_detector_device"],
            "plate_detector_device": inf["plate_detector_device"],
            "ocr_device": inf["ocr_device"],
            "obj_det_ms_mean": round(float(np.mean(obj_lats)), 2),
            "e2e_ms_mean": round(m_ms, 2),
            "e2e_fps_mean": round(1000.0 / max(1e-3, m_ms), 2),
            "detected_objects": len(last_res.objects) if last_res else 0,
            "plates_text": [p.ocr.text for p in last_res.plates] if last_res else [],
        }
    demos["7_cpu_vs_intel_gpu"] = bench_cmp

    # Demo 8: Missing-model error handling
    err_out = {}
    for m_lbl, kw in [
        ("missing_pt_cpu", dict(object_model_path="nonexistent_release_demo.pt", accel_backend="CPU")),
        ("missing_ir_gpu", dict(object_model_path="nonexistent_release_demo.pt", accel_backend="INTEL_GPU")),
    ]:
        try:
            AIVisionPipeline(**kw)
            err_out[m_lbl] = {"handled": False}
        except Exception as exc:
            err_out[m_lbl] = {"handled": True, "exception_type": type(exc).__name__, "message": str(exc)[:140]}
    demos["8_missing_model_error_handling"] = err_out
    return demos


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    bat = get_battery_status()
    t0 = time.perf_counter()

    d7d = verify_stage7d_installation()
    d7b = verify_stage7b_new_fixes()
    d7e = run_stage7e_demos()

    out = {
        "stage": "Phase 7 - Stage 7B, 7D & 7E Verification & Reproducible 8-Scenario Demonstrations",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "power_state": bat,
        "hardware_protocol_note": "If BatteryStatus != 2 (DC power), live demo timings reflect battery clocks; formal AC benchmarks cite Stage 6 soak & Stage 7 GPU suite (BatteryStatus=2).",
        "stage7d_installation_and_ui_bundle": d7d,
        "stage7b_reliability_fixes": d7b,
        "stage7e_8_scenarios": d7e,
    }
    (RELEASE_DIR / "stage7e_demonstration_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"STAGE 7B/D/E DONE ({out['duration_sec']}s): pkg_ok={d7d['all_packages_ok']} "
        f"| ui_ok={d7d['all_ui_markers_ok']} | s7b_ok={d7b['all_stage7b_checks_passed']} "
        f"| demos={len(d7e)}/8 | battery={bat['power_source']} ({bat['EstimatedChargeRemaining']}%)",
        flush=True,
    )
    assert d7d["all_packages_ok"] and d7d["all_ui_markers_ok"] and d7b["all_stage7b_checks_passed"], "Stage 7B/D check failed!"


if __name__ == "__main__":
    main()
