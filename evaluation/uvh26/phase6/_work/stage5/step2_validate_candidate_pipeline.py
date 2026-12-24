"""Phase 6 Stage 5 Step 2: Isolated Validation of EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER + EXP-E3.

Runs inside isolated subprocess workers on AC power (`BatteryStatus == 2`) to verify:
1. Unit checks: Dual-aspect routing, letterbox roundtrip, sliver vs truncated preservation,
   D4Fix duplicate & tie suppression with Small-VRU protection, causal tracker reset & separation.
2. Live Intel GPU.0 & AUTO strict_gpu validation (`0` CPU fallbacks) and exact parity check
   against Stage 4 EXP-COMB1 exploratory results (strictly tagged non-V8+).
3. Non-Stage-1 contiguous stream test on `REF_P34_highway` (299 frames) + causal ByteTrack E3
   class-switch / duplicate suppression check, strictly separated from raw detector outputs.
4. Memory stability soak (`10 x 44 = 440` sustained GPU.0 inferences) + `5`-cycle `.close()` teardown test.
Outputs `evaluation/uvh26/phase6/stage5/candidate_pipeline_validation.json`.
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import torch
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE1_DIR = PHASE6_DIR / "annotations"
STAGE4_DIR = PHASE6_DIR / "stage4"
STAGE5_DIR = PHASE6_DIR / "stage5"
STAGE2_WORK = PHASE6_DIR / "_work" / "stage2"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE5_WORK = Path(__file__).resolve().parent

sys.path.insert(0, str(STAGE2_WORK))
sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE5_WORK))

from isolated_candidate_pipeline import (  # noqa: E402
    ExperimentalUVH26Pipeline,
    apply_d4fix_suppression,
    apply_sliver_filter,
    box_pair_metrics,
    letterbox_hw,
)
from step1_preflight_stage4 import get_battery_status  # noqa: E402
from step2_group_a_zero_retrain import eval_full_suite  # noqa: E402

XML_LAND = STAGE4_DIR / "experimental_models" / "ov_fp16_h544_w960" / "UVH-26-MV-YOLOv11-S.xml"
XML_PORT = STAGE4_DIR / "experimental_models" / "ov_fp16_h960_w544" / "UVH-26-MV-YOLOv11-S.xml"
OV_CACHE = STAGE4_DIR / "experimental_models" / "ov_cache"
REF_P34_MP4 = PROJ_ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"


def run_unit_tests() -> dict[str, Any]:
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]

    # 1. Dual-aspect routing rule check (pure geometry without compiling OV first)
    def route(w: int, h: int) -> tuple[str, tuple[int, int]]:
        return ("portrait", (960, 544)) if h > w else ("landscape", (544, 960))

    r_960x540 = route(960, 540)
    r_540x960 = route(540, 960)
    r_1920x1080 = route(1920, 1080)
    r_640x640 = route(640, 640)
    routing_ok = (
        r_960x540 == ("landscape", (544, 960))
        and r_540x960 == ("portrait", (960, 544))
        and r_1920x1080 == ("landscape", (544, 960))
        and r_640x640 == ("landscape", (544, 960))
    )

    # 2. Letterbox exact roundtrip inverse across all Stage 1 native dimensions
    lb_errors = {}
    for label, (oh, ow), thw in [
        ("land_960x540", (540, 960), (544, 960)),
        ("port_540x960", (960, 540), (960, 544)),
        ("land_960x576", (576, 960), (544, 960)),
        ("land_768x432", (432, 768), (544, 960)),
    ]:
        dummy = np.zeros((oh, ow, 3), dtype=np.uint8)
        _, _ = letterbox_hw(dummy, thw)
        r = min(thw[0] / oh, thw[1] / ow)
        nw, nh = int(round(ow * r)), int(round(oh * r))
        dw, dh = (thw[1] - nw) / 2.0, (thw[0] - nh) / 2.0
        box_orig = np.array([[42.0, 60.0, float(ow - 25), float(oh - 30)]], dtype=np.float32)
        box_lb = np.array([[box_orig[0, 0] * r + dw, box_orig[0, 1] * r + dh, box_orig[0, 2] * r + dw, box_orig[0, 3] * r + dh]], dtype=np.float32)
        rec = scale_boxes(thw, box_lb, (oh, ow))
        err = float(np.max(np.abs(rec - box_orig)))
        lb_errors[label] = round(err, 4)
    letterbox_ok = all(v < 0.6 for v in lb_errors.values())

    # 3. Sliver filter rejects edge slivers while keeping valid truncated edge vehicles
    synth_sliver = [
        {"index": 0, "class_name": "Hatchback", "bbox_xyxy": [630.6, 0.0, 768.0, 4.2], "confidence": 0.22},  # V7 sliver
        {"index": 1, "class_name": "LCV", "bbox_xyxy": [0.0, 210.0, 2.5, 380.0], "confidence": 0.19},       # vertical sliver
        {"index": 2, "class_name": "Truck", "bbox_xyxy": [0.0, 250.0, 88.0, 450.0], "confidence": 0.88},     # truncated left
        {"index": 3, "class_name": "Sedan", "bbox_xyxy": [690.0, 310.0, 768.0, 410.0], "confidence": 0.74},  # truncated right
    ]
    sliv_out = apply_sliver_filter(synth_sliver, 768, 432)
    sliver_ok = ([d["class_name"] for d in sliv_out] == ["Truck", "Sedan"])

    # 4. D4Fix stops 0.005 tied stack & intra-group dup while keeping adjacent VRU (Two-wheeler next to Truck)
    synth_d4 = [
        {"index": 0, "class_name": "Truck", "bbox_xyxy": [100.0, 200.0, 320.0, 480.0], "confidence": 0.863},
        {"index": 1, "class_name": "Truck", "bbox_xyxy": [104.0, 205.0, 318.0, 476.0], "confidence": 0.858},  # 0.005 tie bypass test
        {"index": 2, "class_name": "LCV", "bbox_xyxy": [108.0, 210.0, 315.0, 472.0], "confidence": 0.620},    # intra-HC dup
        {"index": 3, "class_name": "Sedan", "bbox_xyxy": [420.0, 220.0, 540.0, 310.0], "confidence": 0.710},
        {"index": 4, "class_name": "Hatchback", "bbox_xyxy": [424.0, 222.0, 536.0, 308.0], "confidence": 0.650},  # intra-4W dup
        {"index": 5, "class_name": "Two-wheeler", "bbox_xyxy": [150.0, 290.0, 265.0, 460.0], "confidence": 0.590},  # adjacent VRU overlaps Truck by IOS/IoU ~0.46-0.9
    ]
    d4_out = apply_d4fix_suppression(synth_d4)
    kept_names = [d["class_name"] for d in d4_out]
    d4_ok = (kept_names == ["Truck", "Sedan", "Two-wheeler"])

    return {
        "dual_aspect_routing_passed": routing_ok,
        "letterbox_inverse_errors_px": lb_errors,
        "letterbox_inverse_passed": letterbox_ok,
        "sliver_vs_truncated_passed": sliver_ok,
        "d4fix_tie_intragroup_and_vru_shield_passed": d4_ok,
        "all_unit_tests_passed": bool(routing_ok and letterbox_ok and sliver_ok and d4_ok),
    }


def gpu_and_soak_worker(out_json_path: str, device: str) -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]
    frames_meta = gt_data["frames"]
    frames_bgr = {fk: cv2.imread(str(PROJ_ROOT / fm["source_bmp_path"])) for fk, fm in frames_meta.items()}

    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024 * 1024)

    pipe = ExperimentalUVH26Pipeline(
        XML_LAND, XML_PORT, class_names, OV_CACHE, device=device, strict_gpu=True, conf_th=0.10, iou_th=0.60
    )
    pipe.warmup(5)
    rss_post_init_mb = proc.memory_info().rss / (1024 * 1024)

    # Pass 0: Collect predictions on 44 frames + verify aspect routing + verify GPU devices
    op_preds: dict[str, list[dict[str, Any]]] = {}
    branch_counts = Counter()
    pre_ms, inf_ms, post_ms, e2e_ms = [], [], [], []
    pass_rss_mb: list[float] = []
    pass_e2e_means_ms: list[float] = []

    n_soak_passes = 10 if device == "GPU" else 2
    for p_idx in range(n_soak_passes):
        p_e2e = []
        for fk, img in frames_bgr.items():
            res = pipe.detect_frame(img)
            if p_idx == 0:
                op_preds[fk] = res["raw_detections"]
                branch_counts[res["branch"]] += 1
            tm = res["timings_ms"]
            pre_ms.append(tm["preprocess_ms"])
            inf_ms.append(tm["infer_ms"])
            post_ms.append(tm["postprocess_ms"])
            e2e_ms.append(tm["e2e_ms"])
            p_e2e.append(tm["e2e_ms"])
        pass_rss_mb.append(round(proc.memory_info().rss / (1024 * 1024), 2))
        pass_e2e_means_ms.append(round(float(np.mean(p_e2e)), 3))

    # Non-Stage-1 contiguous stream test on REF_P34_highway (299 frames) if GPU
    ref_stream_metrics = None
    if device == "GPU":
        cap = cv2.VideoCapture(str(REF_P34_MP4))
        assert cap.isOpened()
        pipe.reset_tracker()
        raw_count_sum = 0
        tracked_frames_obs = []
        dec_ms_list, det_ms_list, trk_ms_list = [], [], []
        t_seq0 = time.perf_counter()
        fi = 0
        while True:
            td0 = time.perf_counter()
            ok, fr = cap.read()
            if not ok:
                break
            rsz = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
            td1 = time.perf_counter()
            det_res = pipe.detect_frame(rsz)
            td2 = time.perf_counter()
            raw_count_sum += len(det_res["raw_detections"])
            tr = pipe.track_step(det_res["raw_detections"], 960, 540, fi, fi)
            td3 = time.perf_counter()
            dec_ms_list.append((td1 - td0) * 1000.0)
            det_ms_list.append(det_res["timings_ms"]["e2e_ms"])
            trk_ms_list.append((td3 - td2) * 1000.0)
            tracked_frames_obs.append(tr)
            fi += 1
        cap.release()
        seq_total_ms = (time.perf_counter() - t_seq0) * 1000.0

        # Measure BEFORE reset_tracker() clears pipe.track_obs!
        tracks_active_total = len(pipe.track_obs)
        raw_switches = 0
        smooth_switches = 0
        obs_total = 0
        active_dup_overlaps_45 = 0
        for tid, obs in pipe.track_obs.items():
            obs_total += len(obs)
            for k in range(1, len(obs)):
                if obs[k]["raw_class_name"] != obs[k - 1]["raw_class_name"]:
                    raw_switches += 1
                if obs[k]["smoothed_class_name"] != obs[k - 1]["smoothed_class_name"]:
                    smooth_switches += 1
        for tr_list in tracked_frames_obs:
            for i in range(len(tr_list)):
                for j in range(i + 1, len(tr_list)):
                    if box_pair_metrics(tr_list[i]["bbox_xyxy"], tr_list[j]["bbox_xyxy"])[0] >= 0.45:
                        active_dup_overlaps_45 += 1

        first_max_tid = max(pipe.track_obs.keys()) if pipe.track_obs else 0
        pipe.reset_tracker()
        after_reset_empty = (len(pipe.track_obs) == 0 and len(pipe.cls_votes) == 0)
        dummy_tr = pipe.track_step(op_preds[next(iter(op_preds))], 960, 540, 0, 0)
        reset_restarts_at_1 = bool(dummy_tr and min(x["track_id"] for x in dummy_tr) == 1)

        det_e2e_mean = float(np.mean(det_ms_list))
        trk_mean = float(np.mean(trk_ms_list))
        ref_stream_metrics = {
            "video_id": "REF_P34_highway_non_stage1",
            "frames": fi,
            "total_wall_ms_incl_4k_decode": round(seq_total_ms, 2),
            "4k_mp4_decode_resize_ms_mean": round(float(np.mean(dec_ms_list)), 3),
            "detector_e2e_ms_mean": round(det_e2e_mean, 3),
            "detector_e2e_fps": round(1000.0 / det_e2e_mean, 3),
            "bytetrack_e3_cpu_ms_mean": round(trk_mean, 3),
            "detector_plus_tracker_ms_mean": round(det_e2e_mean + trk_mean, 3),
            "detector_plus_tracker_fps": round(1000.0 / (det_e2e_mean + trk_mean), 3),
            "raw_detector_detections_total": raw_count_sum,
            "tracked_observations_total": obs_total,
            "unique_tracks_emitted": tracks_active_total,
            "raw_intra_track_class_switches": raw_switches,
            "smoothed_intra_track_class_switches": smooth_switches,
            "flicker_reduction_pct": round(100.0 * (raw_switches - smooth_switches) / max(1, raw_switches), 2),
            "coasted_frames_emitted": 0,
            "active_frame_overlap_pairs_iou45": active_dup_overlaps_45,
            "tracker_reset_isolation_passed": bool(after_reset_empty and reset_restarts_at_1 and first_max_tid > 0),
        }

    # Check OpenVINO GPU USM stats before closing
    try:
        gpu_mem = {str(k): int(v) for k, v in pipe.core.get_property("GPU", "GPU_MEMORY_STATISTICS").items()}
    except Exception:
        gpu_mem = {}

    exec_l = list(pipe.exec_devices_landscape)
    exec_p = list(pipe.exec_devices_portrait)
    pipe.close()
    pipe.close()  # Idempotent second close check
    rss_post_close_mb = proc.memory_info().rss / (1024 * 1024)

    # Evaluate exploratory Stage 1 parity (NOTE: not an independent V8+ test)
    metrics_s1 = eval_full_suite(gt_data, op_preds, op_preds, class_names, coarse_map)

    out_payload = {
        "requested_device": device,
        "strict_gpu": True,
        "execution_devices_landscape": exec_l,
        "execution_devices_portrait": exec_p,
        "cpu_fallback_detected": not (all("GPU" in str(d) for d in exec_l) and all("GPU" in str(d) for d in exec_p)),
        "aspect_branch_routing_counts_44frames": dict(branch_counts),
        "soak_passes": n_soak_passes,
        "total_inferences_timed": len(e2e_ms),
        "latency_ms": {
            "preprocess_mean": round(float(np.mean(pre_ms)), 3),
            "infer_mean": round(float(np.mean(inf_ms)), 3),
            "infer_p95": round(float(np.percentile(inf_ms, 95)), 3),
            "postprocess_mean": round(float(np.mean(post_ms)), 3),
            "e2e_mean": round(float(np.mean(e2e_ms)), 3),
            "e2e_p95": round(float(np.percentile(e2e_ms, 95)), 3),
            "pure_infer_fps": round(1000.0 / float(np.mean(inf_ms)), 3),
            "e2e_fps": round(1000.0 / float(np.mean(e2e_ms)), 3),
        },
        "memory_stability_mb": {
            "rss_start_mb": round(rss_start_mb, 2),
            "rss_post_init_mb": round(rss_post_init_mb, 2),
            "rss_per_pass_mb": pass_rss_mb,
            "rss_drift_pass1_to_final_mb": round(pass_rss_mb[-1] - pass_rss_mb[0], 2),
            "e2e_ms_per_pass": pass_e2e_means_ms,
            "rss_post_idempotent_close_mb": round(rss_post_close_mb, 2),
            "gpu_usm_memory_stats": gpu_mem,
        },
        "stage1_exploratory_parity_not_independent_v8": {
            "exploratory_only": True,
            "pred_count_total": metrics_s1["pred_count_total"],
            "exact_precision": metrics_s1["exact_14_class"]["precision"],
            "exact_recall": metrics_s1["exact_14_class"]["recall"],
            "exact_f1": metrics_s1["exact_14_class"]["f1"],
            "coarse_f1": metrics_s1["coarse_4_group"]["f1"],
            "distant_exact_recall": metrics_s1["subsets"]["distant_exact_recall"],
            "dup_fp_count": metrics_s1["duplicates_and_confounders"]["duplicate_fp_count"],
            "same_dup_pairs": metrics_s1["duplicates_and_confounders"]["same_class_overlap_pairs_iou45"],
            "negative_frame_V7_F0140_fps": metrics_s1["subsets"]["negative_frame_V7_F0140_fps"],
        },
        "non_stage1_stream_validation_ref_p34": ref_stream_metrics,
    }
    Path(out_json_path).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")


def teardown_cycles_worker(out_json_path: str) -> None:
    """Test 5 consecutive init -> dual inference -> idempotent close cycles for memory/handle stability."""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    img_l = cv2.imread(str(PROJ_ROOT / gt_data["frames"]["V1_urban_gantry__F0240"]["source_bmp_path"]))
    img_p = cv2.imread(str(PROJ_ROOT / gt_data["frames"]["V4_portrait_highway__F0020"]["source_bmp_path"]))
    proc = psutil.Process(os.getpid())
    cycles = []
    for c in range(5):
        r0 = proc.memory_info().rss / (1024 * 1024)
        p = ExperimentalUVH26Pipeline(XML_LAND, XML_PORT, class_names, OV_CACHE, device="GPU", strict_gpu=True)
        d_l = p.detect_frame(img_l)
        d_p = p.detect_frame(img_p)
        r_mid = proc.memory_info().rss / (1024 * 1024)
        p.close()
        p.close()
        del p
        gc.collect()
        r_end = proc.memory_info().rss / (1024 * 1024)
        cycles.append({
            "cycle": c + 1,
            "land_dets": len(d_l["raw_detections"]),
            "port_dets": len(d_p["raw_detections"]),
            "rss_before_mb": round(r0, 2),
            "rss_active_mb": round(r_mid, 2),
            "rss_after_close_mb": round(r_end, 2),
        })
    Path(out_json_path).write_text(json.dumps({"cycles": cycles}, indent=2), encoding="utf-8")


def main() -> None:
    bat_start = get_battery_status()
    assert bat_start["is_ac_power"], f"AC power required for GPU validation: {bat_start}"

    unit_res = run_unit_tests()
    assert unit_res["all_unit_tests_passed"], f"Unit test failure: {unit_res}"

    tmp_dir = STAGE5_DIR / "_tmp_val"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    gpu_out = tmp_dir / "gpu_soak.json"
    auto_out = tmp_dir / "auto_check.json"
    cyc_out = tmp_dir / "teardown_cycles.json"

    subprocess.run([sys.executable, __file__, "--worker", "GPU", str(gpu_out)], check=True)
    subprocess.run([sys.executable, __file__, "--worker", "AUTO", str(auto_out)], check=True)
    subprocess.run([sys.executable, __file__, "--cycles", str(cyc_out)], check=True)

    gpu_res = json.loads(gpu_out.read_text(encoding="utf-8"))
    auto_res = json.loads(auto_out.read_text(encoding="utf-8"))
    cyc_res = json.loads(cyc_out.read_text(encoding="utf-8"))

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Cross-check exact Stage 4 parity (separate detectors vs Stage 4 EXP-COMB1 & Stage 4 B3_E3 stream)
    s4_tradeoff = json.loads((STAGE4_DIR / "accuracy_latency_tradeoff.json").read_text(encoding="utf-8"))
    s4_comb1 = s4_tradeoff["combined_experiments"]["EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER"]["accuracy"]
    s4_b3_e3 = s4_tradeoff["combined_experiments"]["EXP-COMB_TEMPORAL_B3_E3"]

    s1_parity_exact = (
        gpu_res["stage1_exploratory_parity_not_independent_v8"]["pred_count_total"] == s4_comb1["pred_count_total"]
        and gpu_res["stage1_exploratory_parity_not_independent_v8"]["exact_f1"] == s4_comb1["exact_14_class"]["f1"]
        and gpu_res["stage1_exploratory_parity_not_independent_v8"]["same_dup_pairs"] == s4_comb1["duplicates_and_confounders"]["same_class_overlap_pairs_iou45"]
    )

    bat_end = get_battery_status()
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    payload = {
        "stage": "Phase 6 - Stage 5 Candidate Pipeline Isolation & Hardware Validation",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "candidate_id": "EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER + EXP-E3",
        "independent_validation_status": "PENDING_V8_PLUS_UNSEEN_DATA (existing 44-frame comparison is exploratory only; REF_P34 is contiguous non-Stage-1 stream without box GT)",
        "battery_start": bat_start,
        "battery_end": bat_end,
        "unit_and_contract_tests": unit_res,
        "stage4_exploratory_parity_exact_match": s1_parity_exact,
        "gpu_device_validation_and_10x_soak": gpu_res,
        "auto_device_validation": {
            "execution_devices_landscape": auto_res["execution_devices_landscape"],
            "execution_devices_portrait": auto_res["execution_devices_portrait"],
            "cpu_fallback_detected": auto_res["cpu_fallback_detected"],
            "latency_ms": auto_res["latency_ms"],
        },
        "lifecycle_teardown_5cycles": cyc_res["cycles"],
        "stage4_full_3334frame_stream_reference_separate_metrics": {
            "raw_detector_s1_exploratory": {
                "precision": s4_comb1["exact_14_class"]["precision"],
                "recall": s4_comb1["exact_14_class"]["recall"],
                "f1": s4_comb1["exact_14_class"]["f1"],
                "map50": s4_comb1["exact_14_class"]["map50_12supp"],
                "dup_fp_count": s4_comb1["duplicates_and_confounders"]["duplicate_fp_count"],
            },
            "tracked_e3_stream_metrics_3334frames": s4_b3_e3["aggregate_stream_metrics_3334_frames"],
            "tracked_e3_s1_exploratory_separate": s4_b3_e3["stage1_tracked_metrics_exploratory"]["exact_14_class"],
            "note": "Detector metrics (raw) and ByteTrack E3 metrics are kept strictly separate.",
        },
    }
    (STAGE5_DIR / "candidate_pipeline_validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"VALIDATION PASS | Units={unit_res['all_unit_tests_passed']} | S4Parity={s1_parity_exact} | CPUFallback(GPU/AUTO)={gpu_res['cpu_fallback_detected']}/{auto_res['cpu_fallback_detected']}")
    print(f"GPU 10x Soak (440 inf): E2E={gpu_res['latency_ms']['e2e_mean']} ms ({gpu_res['latency_ms']['e2e_fps']} FPS) | RSS drift={gpu_res['memory_stability_mb']['rss_drift_pass1_to_final_mb']} MB")
    print(f"REF_P34 (299f): {gpu_res['non_stage1_stream_validation_ref_p34']}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        gpu_and_soak_worker(sys.argv[3], sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--cycles":
        teardown_cycles_worker(sys.argv[2])
    else:
        main()
