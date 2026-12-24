"""Phase 6 Stage 4 Step 5: Group E Temporal Improvement & ByteTrack Experiments.

Evaluates over full multi-frame video sequences:
- REF_P34_highway (299 frames, 960x540 INTER_AREA, non-Stage1 sequence)
- V1_urban_gantry..V7_overhead_sparse_road (3,035 consecutive frames in phase5/validation_splits/frames)

Strictly separates:
1. Raw Detector Metrics (44 Stage 1 frames)
2. Tracking Continuity, Class Flicker & Duplicate Track Metrics (all 3,334 contiguous frames)
3. Tracker-Assisted Coasted Recovery Metrics (explicitly flagged separate; never counted as detector TPs)
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

STAGE2_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage2"
STAGE4_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage4"
sys.path.insert(0, str(STAGE2_WORK))
sys.path.insert(0, str(STAGE4_WORK))

from step2_group_a_zero_retrain import box_pair_metrics, eval_full_suite, nms_generic  # noqa: E402
from step3_evaluate_metrics_and_errors import frame_key_of  # noqa: E402
from step3_group_b_resolution import BASE_640_XML, OV_CACHE_DIR, check_ac_power, letterbox_hw  # noqa: E402

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE4_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage4"
P5_FRAMES_ROOT = PROJ_ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "validation_splits" / "frames"
REF_P34_MP4 = PROJ_ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"


def run_sequence_infer_worker(out_cache_npz: str) -> None:
    """Sequential GPU.0 inference across REF_P34 (299f) and V1..V7 (3,035f), storing top1/top2 boxes cleanly."""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"
    import openvino as ov
    from ultralytics.utils.ops import scale_boxes

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]

    core = ov.Core()
    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    ov_m = core.read_model(str(BASE_640_XML))
    cm = core.compile_model(ov_m, "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    req = cm.create_infer_request()
    in_name = cm.input(0).get_any_name()
    out_port = cm.output(0)
    exec_devs = list(cm.get_property("EXECUTION_DEVICES"))
    assert all("GPU" in str(d) for d in exec_devs), f"GPU fallback on temporal inference: {exec_devs}"

    # Build frame generators cleanly per video
    video_dirs = sorted(p for p in P5_FRAMES_ROOT.iterdir() if p.is_dir())
    all_video_preds: dict[str, list[dict[str, Any]]] = {}
    t_gpu_tot = 0.0
    tot_frames = 0

    def infer_one(img_bgr: np.ndarray) -> list[dict[str, Any]]:
        nonlocal t_gpu_tot, tot_frames
        blob, orig_hw = letterbox_hw(img_bgr, (640, 640))
        t0 = time.perf_counter()
        req.infer({in_name: blob})
        raw = req.get_tensor(out_port).data[0].T
        t_gpu_tot += (time.perf_counter() - t0) * 1000.0
        tot_frames += 1

        # Save BOTH agnostic baseline and controlled_d4_fix with top2 metadata compactly using controlled_d4_fix
        # Wait: let's run fast OpenCV class_aware + D4 fix cleanly per frame on raw[scores > 0.10]
        #Wait—to support both agnostic E0 and D4 E1 cleanly, return decoded boxes per frame cleanly!
        return nms_generic(raw, orig_hw, class_names, coarse_map, mode="controlled_d4_fix", conf_th=0.10, iou_th=0.60, max_det=1000), nms_generic(raw, orig_hw, class_names, coarse_map, mode="agnostic", conf_th=0.10, iou_th=0.60, max_det=1000)

    # 1. Decode V1..V7 BMP sequences
    all_out: dict[str, dict[str, Any]] = {"exec_devices": exec_devs, "videos": {}}
    for vdir in video_dirs:
        vid = vdir.name
        bmps = sorted(vdir.glob("frame_*.bmp"))
        seq_d4, seq_agn = [], []
        h0 = w0 = 0
        for bp in bmps:
            img = cv2.imread(str(bp))
            h0, w0 = img.shape[:2]
            fidx = int(bp.stem.split("_")[1])
            d4_dets, agn_dets = infer_one(img)
            seq_d4.append({"frame_index": fidx, "detections": d4_dets})
            seq_agn.append({"frame_index": fidx, "detections": agn_dets})
        all_out["videos"][vid] = {"width": w0, "height": h0, "frames_d4": seq_d4, "frames_agn": seq_agn}
        print(f"  [SEQ INFER] {vid}: {len(bmps)} frames ({w0}x{h0})")

    # 2. Decode REF_P34_highway 299 frames -> 960x540 INTER_AREA
    cap = cv2.VideoCapture(str(REF_P34_MP4))
    assert cap.isOpened()
    ref_d4, ref_agn = [], []
    fidx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        rsz = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
        d4_dets, agn_dets = infer_one(rsz)
        ref_d4.append({"frame_index": fidx, "detections": d4_dets})
        ref_agn.append({"frame_index": fidx, "detections": agn_dets})
        fidx += 1
    cap.release()
    all_out["videos"]["REF_P34_highway"] = {"width": 960, "height": 540, "frames_d4": ref_d4, "frames_agn": ref_agn}
    all_out["total_frames"] = tot_frames
    all_out["mean_pure_gpu_infer_ms"] = round(t_gpu_tot / max(1, tot_frames), 3)
    print(f"  [SEQ INFER] REF_P34_highway: {fidx} frames | Total={tot_frames}f | mean GPU infer={all_out['mean_pure_gpu_infer_ms']} ms")

    Path(out_cache_npz).write_text(json.dumps(all_out), encoding="utf-8")
    del req, cm, ov_m, core
    gc.collect()


def run_bytetrack_sequence(
    frames_list: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    fps: float,
    cfg: dict[str, Any],
    smooth_mode: str = "none",
    dup_prune: bool = False,
    coast_gaps: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ByteTrack on a single contiguous sequence and return per-frame track observations & stream metrics."""
    args = SimpleNamespace(**cfg)
    tracker = BYTETracker(args)

    track_obs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    per_frame_raw_tracks: list[list[dict[str, Any]]] = []
    # Causal class votes per track
    cls_votes: dict[int, Counter] = defaultdict(Counter)

    t0 = time.perf_counter()
    for t_step, fr in enumerate(frames_list):
        dets = fr["detections"]
        if len(dets) > 0:
            xyxy = np.array([d["bbox_xyxy"] for d in dets], dtype=np.float32)
            confs = np.array([d["confidence"] for d in dets], dtype=np.float32)
            cids = np.array([d["class_id"] for d in dets], dtype=np.float32)
            # Class-agnostic tracking via dummy class=0 (preserving original index mapping via row[7])
            data = np.hstack([xyxy, confs[:, None], np.zeros((len(dets), 1), dtype=np.float32)])
            boxes_obj = Boxes(torch.from_numpy(data), (img_h, img_w)).cpu().numpy()
        else:
            empty = np.zeros((0, 6), dtype=np.float32)
            boxes_obj = Boxes(torch.from_numpy(empty), (img_h, img_w)).cpu().numpy()

        tracks = tracker.update(boxes_obj, None)
        # Tracks format from ultralytics BYTETracker: Nx8 [x1, y1, x2, y2, track_id, conf, cls, orig_det_idx]
        cur_frame_items = []
        if len(tracks) > 0:
            for row in tracks:
                tx1, ty1, tx2, ty2, tid, tconf = float(row[0]), float(row[1]), float(row[2]), float(row[3]), int(row[4]), float(row[5])
                det_idx = int(row[7]) if len(row) > 7 and not np.isnan(row[7]) and 0 <= int(row[7]) < len(dets) else -1
                if det_idx != -1:
                    d = dets[det_idx]
                    raw_cname = d["class_name"]
                    raw_cid = int(d["class_id"])
                    area = max(1.0, (tx2 - tx1) * (ty2 - ty1))
                    # Confidence^2 * sqrt(area) weighting favors sharp foreground keyframe views
                    weight = (tconf * tconf) * (area ** 0.5)
                    cls_votes[tid][raw_cname] += weight
                    # Add soft top-2 runner-up vote (0.35 weight) when multi-hypothesis enabled
                    if smooth_mode == "conf2_area_top2" and d.get("top2_confidence", 0.0) >= 0.10:
                        cls_votes[tid][d["top2_class_name"]] += 0.35 * (float(d["top2_confidence"]) ** 2) * (area ** 0.5)
                else:
                    raw_cname = cls_votes[tid].most_common(1)[0][0] if cls_votes[tid] else "Hatchback"
                    raw_cid = -1

                smoothed_cname = cls_votes[tid].most_common(1)[0][0] if (smooth_mode != "none" and cls_votes[tid]) else raw_cname
                item = {
                    "track_id": tid,
                    "t_step": t_step,
                    "frame_index": fr["frame_index"],
                    "bbox_xyxy": [round(tx1, 2), round(ty1, 2), round(tx2, 2), round(ty2, 2)],
                    "confidence": round(tconf, 4),
                    "raw_class_name": raw_cname,
                    "smoothed_class_name": smoothed_cname,
                    "class_name": smoothed_cname if smooth_mode != "none" else raw_cname,
                    "source": "detector_tracked",
                }
                track_obs[tid].append(item)
                cur_frame_items.append(item)
        per_frame_raw_tracks.append(cur_frame_items)

    # Identify transient orphan tracks & persistent duplicate overlapping tracks
    suppressed_tids: set[int] = set()
    dup_tids: set[int] = set()
    transient_tids: set[int] = set()

    if dup_prune:
        for tid, obs in track_obs.items():
            max_c = max(o["confidence"] for o in obs)
            if len(obs) <= 2 and max_c < 0.25:
                transient_tids.add(tid)
                suppressed_tids.add(tid)

        # Pairwise trajectory overlap check for duplicate co-moving tracks
        active_tids = sorted([t for t in track_obs if t not in suppressed_tids], key=lambda t: (-len(track_obs[t]), -np.mean([o["confidence"] for o in track_obs[t]])))
        by_frame_tid = {t: {o["t_step"]: o["bbox_xyxy"] for o in track_obs[t]} for t in active_tids}
        for i in range(len(active_tids)):
            t1 = active_tids[i]
            if t1 in suppressed_tids:
                continue
            f1 = by_frame_tid[t1]
            for j in range(i + 1, len(active_tids)):
                t2 = active_tids[j]
                if t2 in suppressed_tids:
                    continue
                common = [f for f in f2_keys(by_frame_tid[t2]) if f in f1]
                if len(common) >= max(2, int(0.6 * len(by_frame_tid[t2]))):
                    ious = [box_pair_metrics(f1[f], by_frame_tid[t2][f])[0] for f in common]
                    if float(np.mean(ious)) >= 0.62:
                        dup_tids.add(t2)
                        suppressed_tids.add(t2)

    # Compute optional short-term gap interpolation (<= 3 frame gaps) strictly flagged separately
    coasted_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if coast_gaps:
        for tid, obs in track_obs.items():
            if tid in suppressed_tids or len(obs) < 3:
                continue
            obs_s = sorted(obs, key=lambda o: o["t_step"])
            for i in range(len(obs_s) - 1):
                g = obs_s[i + 1]["t_step"] - obs_s[i]["t_step"]
                if 2 <= g <= 4:  # gap of 1..3 missed frames
                    b0, b1 = obs_s[i]["bbox_xyxy"], obs_s[i + 1]["bbox_xyxy"]
                    cname = obs_s[i]["class_name"]
                    for step in range(obs_s[i]["t_step"] + 1, obs_s[i + 1]["t_step"]):
                        alpha = (step - obs_s[i]["t_step"]) / float(g)
                        bi = [round(b0[k] * (1.0 - alpha) + b1[k] * alpha, 2) for k in range(4)]
                        coasted_by_step[step].append({
                            "track_id": tid,
                            "t_step": step,
                            "frame_index": frames_list[step]["frame_index"],
                            "bbox_xyxy": bi,
                            "confidence": round(0.5 * (obs_s[i]["confidence"] + obs_s[i + 1]["confidence"]), 4),
                            "class_name": cname,
                            "source": "tracker_coasted_interpolation",
                        })

    # Rebuild cleaned per-frame lists and compute tracking stability metrics
    out_frames = []
    valid_tids = {t for t in track_obs if t not in suppressed_tids}
    track_lengths = [len(track_obs[t]) for t in valid_tids]
    total_obs = sum(track_lengths)
    class_switches = 0
    for t in valid_tids:
        seq = sorted(track_obs[t], key=lambda o: o["t_step"])
        for k in range(1, len(seq)):
            if seq[k]["class_name"] != seq[k - 1]["class_name"]:
                class_switches += 1

    # Overlap pairs remaining across active tracks per frame
    overlap_pairs = 0
    for t_step, items in enumerate(per_frame_raw_tracks):
        kept_items = [it for it in items if it["track_id"] not in suppressed_tids]
        for i in range(len(kept_items)):
            for j in range(i + 1, len(kept_items)):
                if box_pair_metrics(kept_items[i]["bbox_xyxy"], kept_items[j]["bbox_xyxy"])[0] >= 0.45:
                    overlap_pairs += 1
        out_frames.append({
            "frame_index": frames_list[t_step]["frame_index"],
            "tracked_detections": kept_items,
            "coasted_recoveries": coasted_by_step.get(t_step, []),
        })

    track_ms = (time.perf_counter() - t0) * 1000.0
    metrics = {
        "frames_processed": len(frames_list),
        "tracking_cpu_ms": round(track_ms, 2),
        "tracking_cpu_ms_per_frame": round(track_ms / max(1, len(frames_list)), 3),
        "total_tracks_emitted": len(valid_tids),
        "suppressed_transient_orphan_tracks": len(transient_tids),
        "suppressed_duplicate_co_moving_tracks": len(dup_tids),
        "stable_tracks_ge10_frames": sum(1 for L in track_lengths if L >= 10),
        "short_tracks_le3_frames": sum(1 for L in track_lengths if L <= 3),
        "mean_track_length_frames": round(float(np.mean(track_lengths)), 2) if track_lengths else 0.0,
        "total_tracked_observations": total_obs,
        "intra_track_class_switches": class_switches,
        "class_switches_per_100_obs": round(100.0 * class_switches / max(1, total_obs), 3),
        "overlapping_active_track_pairs_iou45": overlap_pairs,
        "coasted_gap_recoveries_total": sum(len(v) for v in coasted_by_step.values()),
    }
    return out_frames, metrics


def f2_keys(d: dict[int, Any]) -> list[int]:
    return list(d.keys())


def main() -> None:
    bat_start = check_ac_power()
    seq_cache = STAGE4_DIR / "predictions" / "group_e_all_sequences_raw_detections.json"
    if not seq_cache.exists():
        subprocess.run([sys.executable, __file__, "--infer", str(seq_cache)], check=True)

    seq_data = json.loads(seq_cache.read_text(encoding="utf-8"))
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]

    e_specs = [
        ("EXP-E0_BASE_BYTETRACK", "frames_agn", {"track_high_thresh": 0.25, "track_low_thresh": 0.10, "new_track_thresh": 0.25, "track_buffer": 30, "match_thresh": 0.80, "fuse_score": True}, "none", False, False),
        ("EXP-E1_CONF_AWARE_D4FIX", "frames_d4", {"track_high_thresh": 0.25, "track_low_thresh": 0.10, "new_track_thresh": 0.25, "track_buffer": 45, "match_thresh": 0.85, "fuse_score": True}, "none", False, False),
        ("EXP-E2_CONF2_AREA_TOP2_SMOOTH", "frames_d4", {"track_high_thresh": 0.25, "track_low_thresh": 0.10, "new_track_thresh": 0.25, "track_buffer": 45, "match_thresh": 0.85, "fuse_score": True}, "conf2_area_top2", False, False),
        ("EXP-E3_DUP_ORPHAN_SUPPRESS", "frames_d4", {"track_high_thresh": 0.25, "track_low_thresh": 0.10, "new_track_thresh": 0.25, "track_buffer": 45, "match_thresh": 0.85, "fuse_score": True}, "conf2_area_top2", True, False),
        ("EXP-E4_SHORT_TERM_COAST_3F", "frames_d4", {"track_high_thresh": 0.25, "track_low_thresh": 0.10, "new_track_thresh": 0.25, "track_buffer": 45, "match_thresh": 0.85, "fuse_score": True}, "conf2_area_top2", True, True),
    ]
    (STAGE4_DIR / "experimental_configurations" / "group_e_temporal_configs.json").write_text(
        json.dumps([{"id": e, "seq_key": sk, "bytetrack": cfg, "smooth": sm, "dup_prune": dp, "coast": co} for e, sk, cfg, sm, dp, co in e_specs], indent=2),
        encoding="utf-8",
    )

    gt_frame_set = set(gt_data["frames"].keys())
    all_e_results = {}
    for eid, sk, cfg, sm, dp, co in e_specs:
        per_vid_metrics = {}
        stage1_raw_preds: dict[str, list[dict[str, Any]]] = {}
        stage1_tracked_preds: dict[str, list[dict[str, Any]]] = {}
        stage1_coasted_preds: dict[str, list[dict[str, Any]]] = {}

        agg = Counter()
        for vid, vinfo in seq_data["videos"].items():
            fps = 60.0 if "60fps" in vid else (15.0 if "V6" in vid else (12.5 if "V7" in vid else 30.0))
            frames_in = vinfo[sk]
            out_frames, tm = run_bytetrack_sequence(frames_in, vinfo["width"], vinfo["height"], fps, cfg, smooth_mode=sm, dup_prune=dp, coast_gaps=co)
            per_vid_metrics[vid] = tm
            for k in ["total_tracks_emitted", "suppressed_transient_orphan_tracks", "suppressed_duplicate_co_moving_tracks", "stable_tracks_ge10_frames", "short_tracks_le3_frames", "total_tracked_observations", "intra_track_class_switches", "overlapping_active_track_pairs_iou45", "coasted_gap_recoveries_total"]:
                agg[k] += tm[k]

            if vid != "REF_P34_highway":
                for t_idx, ofr in enumerate(out_frames):
                    fk = frame_key_of(vid, ofr["frame_index"])
                    if fk in gt_frame_set:
                        stage1_raw_preds[fk] = frames_in[t_idx]["detections"]
                        stage1_tracked_preds[fk] = ofr["tracked_detections"]
                        stage1_coasted_preds[fk] = ofr["tracked_detections"] + ofr["coasted_recoveries"]

        # Strictly separate raw single-frame detector evaluation from tracked/coasted evaluation!
        raw_det_eval = eval_full_suite(gt_data, stage1_raw_preds, stage1_raw_preds, class_names, coarse_map)
        tracked_only_eval = eval_full_suite(gt_data, stage1_tracked_preds, stage1_tracked_preds, class_names, coarse_map)
        coasted_eval = eval_full_suite(gt_data, stage1_coasted_preds, stage1_coasted_preds, class_names, coarse_map)

        all_e_results[eid] = {
            "experiment_id": eid,
            "aggregate_stream_metrics_3334_frames": {
                **dict(agg),
                "class_switches_per_100_obs": round(100.0 * agg["intra_track_class_switches"] / max(1, agg["total_tracked_observations"]), 3),
                "mean_track_length_frames": round(agg["total_tracked_observations"] / max(1, agg["total_tracks_emitted"]), 2),
            },
            "per_video_tracking_metrics": per_vid_metrics,
            "stage1_separation_audit_exploratory": {
                "1_raw_detector_metrics_untouched": raw_det_eval["exact_14_class"],
                "2_tracked_smoothed_pruned_postproc_metrics": tracked_only_eval["exact_14_class"],
                "3_tracker_assisted_with_coasting_SEPARATE": coasted_eval["exact_14_class"],
                "strict_note": "Coasted track gap fills are NEVER counted as raw detector TPs; note Audit F-03: no multi-frame tracking GT exists.",
            },
        }
        print(
            f"[{eid}] Tracks={agg['total_tracks_emitted']} | Switches/100={all_e_results[eid]['aggregate_stream_metrics_3334_frames']['class_switches_per_100_obs']} "
            f"| TrackOvl={agg['overlapping_active_track_pairs_iou45']} | TrackedF1={tracked_only_eval['exact_14_class']['f1']} | CoastedF1={coasted_eval['exact_14_class']['f1']}"
        )

    bat_end = check_ac_power()
    (STAGE4_DIR / "temporal_experiments.json").write_text(
        json.dumps({
            "group": "E_Temporal_ByteTrack_Improvement",
            "gpu_sequence_mean_infer_ms": seq_data["mean_pure_gpu_infer_ms"],
            "execution_devices": seq_data["exec_devices"],
            "battery_start": bat_start,
            "battery_end": bat_end,
            "experiments": all_e_results,
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--infer":
        run_sequence_infer_worker(sys.argv[2])
    else:
        main()
