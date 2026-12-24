import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
PHASE3_DIR = ROOT / "evaluation" / "uvh26" / "phase3"
WORK_DIR = ROOT / "evaluation" / "uvh26" / "_phase3_work"


def make_isolated_bytetrack():
    # Exact reproduction of VisionGuard production bytetrack.yaml defaults (isolated copy)
    args = SimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
    )
    return BYTETracker(args), vars(args).copy()


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ba - inter + 1e-9)


def run_single_tracking(det_json_path: Path, out_json_path: Path):
    data = json.loads(det_json_path.read_text(encoding="utf-8"))
    tag = data["experiment_tag"]
    frames = data["frames"]

    tracker, cfg_dict = make_isolated_bytetrack()
    id_to_obs = defaultdict(list)

    per_frame_tracking = []
    persistent_dup_counter = Counter()
    cross_dup_frames = 0
    same_dup_frames = 0
    total_cross_dups = 0
    total_same_dups = 0

    for fr in frames:
        fidx = fr["frame_index"]
        dets = fr["detections"]

        # Persistent duplicate inspection in raw frame detections (IoU >= 0.45)
        f_cross, f_same = 0, 0
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                v = iou_xyxy(dets[i]["bbox_xyxy"], dets[j]["bbox_xyxy"])
                if v >= 0.45:
                    if dets[i]["class_id"] != dets[j]["class_id"]:
                        f_cross += 1
                        pair_name = " vs ".join(sorted([dets[i]["class_name"], dets[j]["class_name"]]))
                        persistent_dup_counter[f"CROSS: {pair_name}"] += 1
                    else:
                        f_same += 1
                        persistent_dup_counter[f"SAME: {dets[i]['class_name']}"] += 1
        if f_cross > 0:
            cross_dup_frames += 1
            total_cross_dups += f_cross
        if f_same > 0:
            same_dup_frames += 1
            total_same_dups += f_same

        if dets:
            arr = np.array(
                [[*d["bbox_xyxy"], d["confidence"], d["class_id"]] for d in dets],
                dtype=np.float32,
            )
        else:
            arr = np.zeros((0, 6), dtype=np.float32)

        boxes_obj = Boxes(torch.from_numpy(arr), (540, 960)).cpu().numpy()
        tracked_arr = tracker.update(boxes_obj, img=None)

        tracked_items = []
        matched_raw_indices = set()
        for row in tracked_arr:
            x1, y1, x2, y2, tid_f, score_f, cls_f, raw_idx_f = row.tolist()
            tid = int(round(tid_f))
            cid = int(round(cls_f))
            raw_idx = int(round(raw_idx_f))
            matched_raw_indices.add(raw_idx)
            cname = dets[raw_idx]["class_name"] if 0 <= raw_idx < len(dets) else str(cid)
            raw_box = dets[raw_idx]["bbox_xyxy"] if 0 <= raw_idx < len(dets) else [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            item = {
                "track_id": tid,
                "raw_det_index": raw_idx,
                "class_id": cid,
                "class_name": cname,
                "confidence": round(float(score_f), 5),
                "tracker_bbox_xyxy": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
                "raw_bbox_xyxy": raw_box,
            }
            tracked_items.append(item)
            id_to_obs[tid].append({
                "frame_index": fidx,
                "class_id": cid,
                "class_name": cname,
                "confidence": round(float(score_f), 5),
                "bbox_xyxy": item["tracker_bbox_xyxy"],
                "raw_bbox_xyxy": raw_box,
            })

        per_frame_tracking.append({
            "frame_index": fidx,
            "raw_detection_count": len(dets),
            "tracked_count": len(tracked_items),
            "untracked_raw_count": len(dets) - len(matched_raw_indices),
            "raw_cross_iou_ge_045": f_cross,
            "raw_same_iou_ge_045": f_same,
            "tracks": tracked_items,
        })

    # Track-level metrics
    tracks_summary = {}
    durations = []
    spans = []
    short_lt_3 = 0
    medium_3_9 = 0
    stable_ge_10 = 0
    very_stable_ge_100 = 0
    fragmented_tracks = 0
    total_gap_events = 0
    total_gap_frames = 0
    flicker_tracks = 0
    total_class_switches = 0
    class_switch_pair_counts = Counter()

    threew_tracks = []
    twow_tracks = []
    flicker_candidates = []
    multi_3w_hatch_flicker = []

    for tid in sorted(id_to_obs.keys()):
        obs = id_to_obs[tid]
        f_indices = [o["frame_index"] for o in obs]
        dur = len(obs)
        span = f_indices[-1] - f_indices[0] + 1
        durations.append(dur)
        spans.append(span)

        if dur < 3:
            short_lt_3 += 1
        elif dur < 10:
            medium_3_9 += 1
        else:
            stable_ge_10 += 1
        if dur >= 100:
            very_stable_ge_100 += 1

        gaps = []
        for k in range(1, len(f_indices)):
            diff = f_indices[k] - f_indices[k - 1]
            if diff > 1:
                gaps.append({
                    "disappeared_after_frame": f_indices[k - 1],
                    "reappeared_at_frame": f_indices[k],
                    "missing_frames": diff - 1,
                })
        if gaps:
            fragmented_tracks += 1
            total_gap_events += len(gaps)
            total_gap_frames += sum(g["missing_frames"] for g in gaps)

        cls_counts = Counter(o["class_name"] for o in obs)
        dom_cls = cls_counts.most_common(1)[0][0]
        confs = [o["confidence"] for o in obs]

        # RLE class transitions & switches
        rle = []
        switches = 0
        switch_events = []
        for idx_o, o in enumerate(obs):
            cn = o["class_name"]
            if not rle or rle[-1]["class_name"] != cn:
                rle.append({"class_name": cn, "start_frame": o["frame_index"], "end_frame": o["frame_index"], "count": 1})
            else:
                rle[-1]["end_frame"] = o["frame_index"]
                rle[-1]["count"] += 1
            if idx_o > 0 and obs[idx_o - 1]["class_name"] != cn:
                switches += 1
                pair = f"{obs[idx_o - 1]['class_name']} -> {cn}"
                class_switch_pair_counts[pair] += 1
                switch_events.append({
                    "prev_frame": obs[idx_o - 1]["frame_index"],
                    "curr_frame": o["frame_index"],
                    "from_class": obs[idx_o - 1]["class_name"],
                    "from_conf": obs[idx_o - 1]["confidence"],
                    "to_class": cn,
                    "to_conf": o["confidence"],
                    "bbox_prev": obs[idx_o - 1]["bbox_xyxy"],
                    "bbox_curr": o["bbox_xyxy"],
                })

        if switches > 0:
            flicker_tracks += 1
            total_class_switches += switches
            flicker_candidates.append({
                "track_id": tid,
                "duration": dur,
                "dominant_class": dom_cls,
                "class_counts": dict(cls_counts),
                "switches": switches,
                "first_switch": switch_events[0],
                "switch_events": switch_events[:6],
            })
            if "Three-wheeler" in cls_counts and ("Hatchback" in cls_counts or "Sedan" in cls_counts):
                multi_3w_hatch_flicker.append(tid)

        avg_area = round(float(np.mean([(o["bbox_xyxy"][2] - o["bbox_xyxy"][0]) * (o["bbox_xyxy"][3] - o["bbox_xyxy"][1]) for o in obs])), 1)
        t_rec = {
            "track_id": tid,
            "first_frame": f_indices[0],
            "last_frame": f_indices[-1],
            "observed_frames": dur,
            "span_frames": span,
            "gap_events": gaps,
            "gap_count": len(gaps),
            "dominant_class": dom_cls,
            "class_counts": dict(cls_counts),
            "class_rle": rle,
            "class_switches": switches,
            "mean_confidence": round(float(np.mean(confs)), 4),
            "min_confidence": round(float(np.min(confs)), 4),
            "max_confidence": round(float(np.max(confs)), 4),
            "conf_std": round(float(np.std(confs)), 4),
            "mean_area_px2": avg_area,
            "first_bbox": obs[0]["bbox_xyxy"],
            "last_bbox": obs[-1]["bbox_xyxy"],
        }
        tracks_summary[str(tid)] = t_rec
        if dom_cls == "Three-wheeler" or cls_counts.get("Three-wheeler", 0) >= 3:
            threew_tracks.append(tid)
        if dom_cls == "Two-wheeler" or cls_counts.get("Two-wheeler", 0) >= 3:
            twow_tracks.append(tid)

    # Candidate handoffs / potential ID-switch pairs between terminated and newly started tracks
    handoff_candidates = []
    t_list = list(tracks_summary.values())
    for a in t_list:
        if a["last_frame"] >= 297 or a["observed_frames"] < 5:
            continue
        ax1, ay1, ax2, ay2 = a["last_bbox"]
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
        for b in t_list:
            if b["track_id"] == a["track_id"]:
                continue
            dt = b["first_frame"] - a["last_frame"]
            if 1 <= dt <= 15 and b["first_frame"] > 6 and b["observed_frames"] >= 5:
                bx1, by1, bx2, by2 = b["first_bbox"]
                bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                dist = math.hypot(bcx - acx, bcy - acy)
                v_iou = iou_xyxy(a["last_bbox"], b["first_bbox"])
                if (v_iou >= 0.30 or dist <= max(aw, ah) * 0.85) and (0.4 <= ((bx2 - bx1) * (by2 - by1)) / (aw * ah) <= 2.5):
                    handoff_candidates.append({
                        "ended_track_id": a["track_id"],
                        "ended_class": a["dominant_class"],
                        "ended_frame": a["last_frame"],
                        "ended_obs": a["observed_frames"],
                        "ended_bbox": a["last_bbox"],
                        "started_track_id": b["track_id"],
                        "started_class": b["dominant_class"],
                        "started_frame": b["first_frame"],
                        "started_obs": b["observed_frames"],
                        "started_bbox": b["first_bbox"],
                        "frame_gap": dt,
                        "iou_at_handoff": round(v_iou, 3),
                        "center_dist_px": round(dist, 2),
                    })
    handoff_candidates.sort(key=lambda x: (-x["iou_at_handoff"], x["frame_gap"]))

    summary = {
        "unique_track_ids": len(tracks_summary),
        "track_duration_frames": {
            "mean": round(float(np.mean(durations)), 2) if durations else 0.0,
            "median": round(float(np.median(durations)), 2) if durations else 0.0,
            "min": int(min(durations)) if durations else 0,
            "max": int(max(durations)) if durations else 0,
            "p95": round(float(np.percentile(durations, 95)), 2) if durations else 0.0,
        },
        "tracks_lt_3_frames": short_lt_3,
        "tracks_3_to_9_frames": medium_3_9,
        "tracks_ge_10_frames": stable_ge_10,
        "tracks_ge_100_frames": very_stable_ge_100,
        "fragmentation": {
            "fragmented_track_count": fragmented_tracks,
            "fragmented_pct": round(100.0 * fragmented_tracks / max(1, len(tracks_summary)), 2),
            "total_gap_events": total_gap_events,
            "total_missing_frames_in_gaps": total_gap_frames,
            "potential_id_handoff_candidates_unverified": len(handoff_candidates),
            "top_handoff_candidates": handoff_candidates[:15],
        },
        "classification_flicker": {
            "tracks_with_class_switch": flicker_tracks,
            "flicker_pct": round(100.0 * flicker_tracks / max(1, len(tracks_summary)), 2),
            "total_class_switch_events": total_class_switches,
            "top_switch_transitions": dict(class_switch_pair_counts.most_common(20)),
            "three_wheeler_hatchback_flicker_track_ids": multi_3w_hatch_flicker,
            "top_flicker_tracks_by_duration": sorted(flicker_candidates, key=lambda x: (-x["switches"], -x["duration"]))[:20],
        },
        "class_focus": {
            "three_wheeler_involved_track_ids": threew_tracks,
            "three_wheeler_involved_count": len(threew_tracks),
            "two_wheeler_involved_track_ids": twow_tracks,
            "two_wheeler_involved_count": len(twow_tracks),
        },
        "persistent_raw_duplicates_iou_ge_045": {
            "frames_with_cross_dup": cross_dup_frames,
            "frames_with_same_dup": same_dup_frames,
            "total_cross_dup_pairs": total_cross_dups,
            "total_same_dup_pairs": total_same_dups,
            "top_duplicate_pairs": dict(persistent_dup_counter.most_common(15)),
        },
    }

    payload = {
        "experiment_tag": tag,
        "conf_threshold": data["settings"]["conf"],
        "bytetrack_config_isolated": cfg_dict,
        "frames_count": len(frames),
        "summary": summary,
        "tracks": tracks_summary,
        "frames_tracking": per_frame_tracking,
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[{tag}] unique_tracks={summary['unique_track_ids']} | >=10f={stable_ge_10} | >=100f={very_stable_ge_100} | <3f={short_lt_3} | "
        f"mean_dur={summary['track_duration_frames']['mean']}f (med={summary['track_duration_frames']['median']}) | "
        f"frag_tracks={fragmented_tracks} (gaps={total_gap_events}) | handoff_cands={len(handoff_candidates)} | "
        f"flicker_tracks={flicker_tracks} (switches={total_class_switches}) | cross_dup_total={total_cross_dups} same_dup_total={total_same_dups}"
    )
    return payload


def compare_010_vs_015(p010, p015):
    # Compare average raw detections and confirmed tracks present in conf=0.10 that are missing/unmatched in conf=0.15
    d010 = json.loads((PHASE3_DIR / "multiframe_detections_conf010.json").read_text(encoding="utf-8"))
    d015 = json.loads((PHASE3_DIR / "multiframe_detections_conf015.json").read_text(encoding="utf-8"))

    extra_raw_010 = []
    missed_3w_015 = 0
    missed_2w_015 = 0
    for f10, f15 in zip(d010["frames"], d015["frames"]):
        fidx = f10["frame_index"]
        boxes15 = [d["bbox_xyxy"] for d in f15["detections"]]
        for d in f10["detections"]:
            if not any(iou_xyxy(d["bbox_xyxy"], b) >= 0.50 for b in boxes15):
                if d["class_name"] == "Three-wheeler":
                    missed_3w_015 += 1
                elif d["class_name"] == "Two-wheeler":
                    missed_2w_015 += 1
                if len(extra_raw_010) < 30 or d["class_name"] in ("Three-wheeler", "Two-wheeler"):
                    extra_raw_010.append({"frame_index": fidx, **d})

    # Inspect sustained tracks in conf=0.10 that have <= 10% frame overlap with ANY conf=0.15 track (i.e. recovered long track or purely low-conf track)
    tracks10 = p010["tracks"]
    tracks15 = p015["tracks"]
    t15_by_frame = defaultdict(list)
    for t in tracks15.values():
        t15_by_frame[t["dominant_class"]].append(t)

    # Frame-based overlap check per track
    obs15_per_frame = defaultdict(list)
    for fr in p015["frames_tracking"]:
        for tr in fr["tracks"]:
            obs15_per_frame[fr["frame_index"]].append(tr["tracker_bbox_xyxy"])

    obs10_map = defaultdict(list)
    for fr in p010["frames_tracking"]:
        for tr in fr["tracks"]:
            obs10_map[tr["track_id"]].append((fr["frame_index"], tr["tracker_bbox_xyxy"]))

    tracks_010_only_stable = []
    for tid_s, tinfo in tracks10.items():
        if tinfo["observed_frames"] < 10:
            continue
        tid = int(tid_s)
        pts = obs10_map[tid]
        matched_frames = 0
        for fidx, box in pts:
            if any(iou_xyxy(box, b15) >= 0.45 for b15 in obs15_per_frame[fidx]):
                matched_frames += 1
        if matched_frames / len(pts) < 0.25:
            tracks_010_only_stable.append({
                "track_id_010": tid,
                "dominant_class": tinfo["dominant_class"],
                "observed_frames": tinfo["observed_frames"],
                "mean_conf": tinfo["mean_confidence"],
                "max_conf": tinfo["max_confidence"],
                "matched_in_015_frames": matched_frames,
                "first_frame": tinfo["first_frame"],
                "last_frame": tinfo["last_frame"],
                "first_bbox": tinfo["first_bbox"],
            })

    # Also check latency spikes >150ms in both runs
    spikes_010 = [
        {"frame_index": f["frame_index"], **f["timings_ms"], "det_count": f["detection_count"]}
        for f in d010["frames"] if f["timings_ms"]["inference_ms"] > 150.0
    ]
    spikes_015 = [
        {"frame_index": f["frame_index"], **f["timings_ms"], "det_count": f["detection_count"]}
        for f in d015["frames"] if f["timings_ms"]["inference_ms"] > 150.0
    ]

    analysis = {
        "conf010_extra_raw_detections_iou_lt_050": {
            "total_unmatched_3w_in_015": missed_3w_015,
            "total_unmatched_2w_in_015": missed_2w_015,
            "sample_3w_2w_missed": [x for x in extra_raw_010 if x["class_name"] in ("Three-wheeler", "Two-wheeler")][:20],
        },
        "stable_tracks_unique_to_conf010_ge_10f": tracks_010_only_stable,
        "gpu_latency_spikes_gt_150ms": {
            "conf010_count": len(spikes_010),
            "conf010_frames": spikes_010,
            "conf015_count": len(spikes_015),
            "conf015_frames": spikes_015,
        },
    }
    (WORK_DIR / "temporal_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"Comparison 0.10 vs 0.15: extra raw 3W in 0.10={missed_3w_015}, extra raw 2W={missed_2w_015}, stable tracks >=10f unique to 0.10={len(tracks_010_only_stable)}")
    print(f"GPU spikes >150ms: conf010={len(spikes_010)}, conf015={len(spikes_015)}")


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    p010 = run_single_tracking(
        PHASE3_DIR / "multiframe_detections_conf010.json",
        PHASE3_DIR / "tracking_conf010.json",
    )
    p015 = run_single_tracking(
        PHASE3_DIR / "multiframe_detections_conf015.json",
        PHASE3_DIR / "tracking_conf015.json",
    )
    compare_010_vs_015(p010, p015)


if __name__ == "__main__":
    main()
