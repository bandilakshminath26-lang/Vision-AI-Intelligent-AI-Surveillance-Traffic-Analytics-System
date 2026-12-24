"""Phase 6 Stage 6 Section 4 (Step 4a): Measure unmodified Stage 5 candidate BEFORE vectorization & save golden parity data."""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE1_DIR = PHASE6_DIR / "annotations"
STAGE4_DIR = PHASE6_DIR / "stage4"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE6_DIR = PHASE6_DIR / "stage6"
STAGE6_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_ROOT = Path(
    r"C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch"
)
SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE5_WORK))

from isolated_candidate_pipeline import (  # noqa: E402
    ExperimentalUVH26Pipeline,
    box_pair_metrics,
)
from step1_preflight_stage4 import get_battery_status  # noqa: E402

XML_LAND = STAGE4_DIR / "experimental_models" / "ov_fp16_h544_w960" / "UVH-26-MV-YOLOv11-S.xml"
XML_PORT = STAGE4_DIR / "experimental_models" / "ov_fp16_h960_w544" / "UVH-26-MV-YOLOv11-S.xml"
OV_CACHE = STAGE4_DIR / "experimental_models" / "ov_cache"
REF_P34_MP4 = PROJ_ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"


def run_benchmark(label: str, save_golden: bool = False) -> dict[str, Any]:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    bat = get_battery_status()
    assert bat["is_ac_power"], f"AC power required for Section 4 GPU benchmark, got {bat}"

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    frames_meta = gt_data["frames"]
    s1_frames = {fk: cv2.imread(str(PROJ_ROOT / fm["source_bmp_path"])) for fk, fm in frames_meta.items()}

    proc = psutil.Process(os.getpid())
    rss_start = proc.memory_info().rss / (1024 * 1024)

    pipe = ExperimentalUVH26Pipeline(
        XML_LAND, XML_PORT, class_names, OV_CACHE, device="GPU", strict_gpu=True, conf_th=0.10, iou_th=0.60
    )
    pipe.warmup(5)
    rss_post_init = proc.memory_info().rss / (1024 * 1024)

    # 1. Stage 1 44-frame single pass + golden detections
    s1_raw_preds: dict[str, Any] = {}
    s1_e2e_ms, s1_post_ms = [], []
    for fk, img in s1_frames.items():
        res = pipe.detect_frame(img)
        s1_raw_preds[fk] = res["raw_detections"]
        s1_e2e_ms.append(res["timings_ms"]["e2e_ms"])
        s1_post_ms.append(res["timings_ms"]["postprocess_ms"])

    # 2. REF_P34_highway 299-frame full video pass (matches Stage 5 methodology)
    cap = cv2.VideoCapture(str(REF_P34_MP4))
    assert cap.isOpened()
    pipe.reset_tracker()
    proc.cpu_percent(interval=None)
    t_cpu0 = proc.cpu_times()

    dec_ms_list, pre_ms_list, inf_ms_list, post_ms_list, det_e2e_list, trk_ms_list = [], [], [], [], [], []
    p34_rsz_frames: list[np.ndarray] = []
    p34_raw_frames: list[list[dict[str, Any]]] = []
    p34_trk_frames: list[list[dict[str, Any]]] = []
    raw_count_sum = 0
    fi = 0
    t_wall0 = time.perf_counter()
    while True:
        td0 = time.perf_counter()
        ok, fr = cap.read()
        if not ok:
            break
        rsz = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
        td1 = time.perf_counter()
        p34_rsz_frames.append(rsz)
        det_res = pipe.detect_frame(rsz)
        td2 = time.perf_counter()
        tr = pipe.track_step(det_res["raw_detections"], 960, 540, fi, fi)
        td3 = time.perf_counter()

        tm = det_res["timings_ms"]
        dec_ms_list.append((td1 - td0) * 1000.0)
        pre_ms_list.append(tm["preprocess_ms"])
        inf_ms_list.append(tm["infer_ms"])
        post_ms_list.append(tm["postprocess_ms"])
        det_e2e_list.append(tm["e2e_ms"])
        trk_ms_list.append((td3 - td2) * 1000.0)
        raw_count_sum += len(det_res["raw_detections"])
        p34_raw_frames.append(det_res["raw_detections"])
        p34_trk_frames.append(tr)
        fi += 1
    cap.release()
    stream_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    t_cpu1 = proc.cpu_times()
    cpu_proc_s = (t_cpu1.user - t_cpu0.user) + (t_cpu1.system - t_cpu0.system)

    # Track summary BEFORE reset
    obs_total = sum(len(obs) for obs in pipe.track_obs.values())
    unique_tracks = len(pipe.track_obs)
    raw_switches = 0
    smooth_switches = 0
    for obs in pipe.track_obs.values():
        for k in range(1, len(obs)):
            if obs[k]["raw_class_name"] != obs[k - 1]["raw_class_name"]:
                raw_switches += 1
            if obs[k]["smoothed_class_name"] != obs[k - 1]["smoothed_class_name"]:
                smooth_switches += 1

    # 3. Cached in-memory 299-frame compute loop (isolates CPU postproc + tracker without 4K disk/decode noise)
    pipe.reset_tracker()
    cached_pre, cached_inf, cached_post, cached_det, cached_trk = [], [], [], [], []
    t_mem0 = time.perf_counter()
    for m_idx, rsz in enumerate(p34_rsz_frames):
        dr = pipe.detect_frame(rsz)
        tk0 = time.perf_counter()
        _ = pipe.track_step(dr["raw_detections"], 960, 540, m_idx, m_idx)
        tk1 = time.perf_counter()
        tm = dr["timings_ms"]
        cached_pre.append(tm["preprocess_ms"])
        cached_inf.append(tm["infer_ms"])
        cached_post.append(tm["postprocess_ms"])
        cached_det.append(tm["e2e_ms"])
        cached_trk.append((tk1 - tk0) * 1000.0)
    inmem_wall_ms = (time.perf_counter() - t_mem0) * 1000.0

    # 4. Isolated CPU micro-benchmark on saved raw outputs (postprocess + D4Fix + track_step pure CPU)
    # Run track_step twice cleanly to isolate pure Python/NumPy tracker step without GPU waits
    pipe.reset_tracker()
    t_trk_cpu0 = time.perf_counter()
    for m_idx, dets in enumerate(p34_raw_frames):
        _ = pipe.track_step(dets, 960, 540, m_idx, m_idx)
    pure_track_loop_ms = (time.perf_counter() - t_trk_cpu0) * 1000.0

    rss_peak_mb = proc.memory_info().rss / (1024 * 1024)
    pipe.close()
    rss_closed_mb = proc.memory_info().rss / (1024 * 1024)

    det_e2e_mean = float(np.mean(det_e2e_list))
    trk_mean = float(np.mean(trk_ms_list))
    c_det_mean = float(np.mean(cached_det))
    c_trk_mean = float(np.mean(cached_trk))

    metrics = {
        "label": label,
        "battery": bat,
        "frames": fi,
        "execution_devices_landscape": list(pipe.exec_devices_landscape) if hasattr(pipe, "exec_devices_landscape") else ["GPU.0"],
        "stage1_44frames": {
            "raw_detections_total": sum(len(v) for v in s1_raw_preds.values()),
            "postprocess_ms_mean": round(float(np.mean(s1_post_ms)), 3),
            "e2e_ms_mean": round(float(np.mean(s1_e2e_ms)), 3),
        },
        "ref_p34_video_loop_299frames": {
            "total_wall_ms_incl_4k_decode": round(stream_wall_ms, 2),
            "4k_decode_resize_ms_mean": round(float(np.mean(dec_ms_list)), 3),
            "preprocess_ms_mean": round(float(np.mean(pre_ms_list)), 3),
            "infer_ms_mean": round(float(np.mean(inf_ms_list)), 3),
            "postprocess_ms_mean": round(float(np.mean(post_ms_list)), 3),
            "postprocess_ms_p95": round(float(np.percentile(post_ms_list, 95)), 3),
            "detector_e2e_ms_mean": round(det_e2e_mean, 3),
            "detector_e2e_fps": round(1000.0 / det_e2e_mean, 3),
            "bytetrack_e3_cpu_ms_mean": round(trk_mean, 3),
            "bytetrack_e3_cpu_ms_p95": round(float(np.percentile(trk_ms_list, 95)), 3),
            "detector_plus_tracker_ms_mean": round(det_e2e_mean + trk_mean, 3),
            "detector_plus_tracker_fps": round(1000.0 / (det_e2e_mean + trk_mean), 3),
            "cpu_time_sec": round(cpu_proc_s, 3),
        },
        "ref_p34_in_memory_compute_loop_299frames": {
            "total_compute_wall_ms": round(inmem_wall_ms, 2),
            "preprocess_ms_mean": round(float(np.mean(cached_pre)), 3),
            "infer_ms_mean": round(float(np.mean(cached_inf)), 3),
            "postprocess_ms_mean": round(float(np.mean(cached_post)), 3),
            "postprocess_ms_p95": round(float(np.percentile(cached_post, 95)), 3),
            "detector_e2e_ms_mean": round(c_det_mean, 3),
            "detector_e2e_fps": round(1000.0 / c_det_mean, 3),
            "bytetrack_e3_cpu_ms_mean": round(c_trk_mean, 3),
            "bytetrack_e3_cpu_ms_p95": round(float(np.percentile(cached_trk, 95)), 3),
            "detector_plus_tracker_ms_mean": round(c_det_mean + c_trk_mean, 3),
            "detector_plus_tracker_fps": round(1000.0 / (c_det_mean + c_trk_mean), 3),
            "pure_isolated_track_loop_ms_total": round(pure_track_loop_ms, 2),
            "pure_isolated_track_step_ms_mean": round(pure_track_loop_ms / max(1, fi), 3),
        },
        "outputs_summary": {
            "raw_detector_detections_total": raw_count_sum,
            "tracked_observations_total": obs_total,
            "unique_tracks_emitted": unique_tracks,
            "raw_intra_track_class_switches": raw_switches,
            "smoothed_intra_track_class_switches": smooth_switches,
        },
        "memory_mb": {
            "rss_start": round(rss_start, 2),
            "rss_post_init": round(rss_post_init, 2),
            "rss_peak_after_loop": round(rss_peak_mb, 2),
            "rss_after_close": round(rss_closed_mb, 2),
        },
    }
    if save_golden:
        golden = {
            "stage1_raw": s1_raw_preds,
            "p34_raw": p34_raw_frames,
            "p34_trk": p34_trk_frames,
        }
        (SCRATCH_ROOT / f"stage6_{label}_golden.json").write_text(json.dumps(golden), encoding="utf-8")
    (SCRATCH_ROOT / f"stage6_{label}_bench.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    lbl = sys.argv[1] if len(sys.argv) > 1 else "before"
    save_g = "--save-golden" in sys.argv
    run_benchmark(lbl, save_golden=save_g)
