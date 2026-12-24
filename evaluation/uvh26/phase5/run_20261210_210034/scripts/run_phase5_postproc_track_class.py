import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"

FOUR_WHEELERS = {"Hatchback", "Sedan", "SUV", "MUV", "Van"}
HEAVY_COMMERCIAL = {"Bus", "Truck", "LCV", "tempo-traveller", "Mini-bus"}
SMALL_VRU = {"Two-wheeler", "bicycle"}

B4D_CFG = {
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.10,
    "new_track_thresh": 0.25,
    "track_buffer": 45,
    "match_thresh": 0.85,
    "fuse_score": True,
}


def pair_metrics(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (aa + ba - inter + 1e-9)
    ios = inter / min(aa, ba)
    ar = min(aa, ba) / max(aa, ba)
    return iou, ios, ar


def count_overlaps_with_stats(dets):
    cross, same = 0, 0
    ious = []
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            iou, _, _ = pair_metrics(dets[i]["bbox_xyxy"], dets[j]["bbox_xyxy"])
            if iou >= 0.45:
                ious.append(iou)
                if dets[i]["class_id"] != dets[j]["class_id"]:
                    cross += 1
                else:
                    same += 1
    return cross, same, ious


def d4_filter_frame(dets):
    """Exact Phase 4 D4_GeoPlusTemporal spatial stage."""
    sorted_dets = sorted(dets, key=lambda x: -x["confidence"])
    kept, suppressed = [], []
    for d in sorted_dets:
        sup_by, sup_reason = None, None
        for k in kept:
            iou, ios, ar = pair_metrics(k["bbox_xyxy"], d["bbox_xyxy"])
            same_cls = (k["class_id"] == d["class_id"])
            c1, c2 = k["class_name"], d["class_name"]

            if not same_cls and (c1 in SMALL_VRU or c2 in SMALL_VRU):
                continue

            if same_cls:
                if ios >= 0.80 and iou >= 0.44 and ar <= 0.80 and (k["confidence"] - d["confidence"]) >= 0.04:
                    sup_by, sup_reason = k, f"same_nested ios={ios:.3f} iou={iou:.3f} ar={ar:.2f}"
                    break
            else:
                both_4w = (c1 in FOUR_WHEELERS and c2 in FOUR_WHEELERS)
                both_hc = (c1 in HEAVY_COMMERCIAL and c2 in HEAVY_COMMERCIAL)
                if both_4w or both_hc:
                    if iou >= 0.48 or (ios >= 0.80 and iou >= 0.38):
                        sup_by, sup_reason = k, f"cross_group iou={iou:.3f} ios={ios:.3f}"
                        break
                else:
                    if iou >= 0.54 or (ios >= 0.85 and iou >= 0.45):
                        sup_by, sup_reason = k, f"cross_other iou={iou:.3f} ios={ios:.3f}"
                        break
        if sup_by is None:
            kept.append(d)
        else:
            suppressed.append({"dropped": d, "kept": sup_by, "reason": sup_reason})
    return kept, suppressed


def apply_temporal_orphan_filter(frames_kept_list):
    """Exact Phase 4 D4 temporal orphan ghost suppression."""
    extra_sup = [[] for _ in frames_kept_list]
    final_frames = []
    n = len(frames_kept_list)
    for t in range(n):
        cur = frames_kept_list[t]
        prev_boxes = [x["bbox_xyxy"] for x in frames_kept_list[t - 1]] if t > 0 else []
        next_boxes = [x["bbox_xyxy"] for x in frames_kept_list[t + 1]] if t + 1 < n else []
        new_cur = []
        for idx_c, d in enumerate(cur):
            has_overlap = any(pair_metrics(d["bbox_xyxy"], o["bbox_xyxy"])[0] >= 0.45 for j, o in enumerate(cur) if j != idx_c)
            if has_overlap and d["confidence"] < 0.22:
                has_prev = any(pair_metrics(d["bbox_xyxy"], pb)[0] >= 0.35 for pb in prev_boxes)
                has_next = any(pair_metrics(d["bbox_xyxy"], nb)[0] >= 0.35 for nb in next_boxes)
                if not has_prev and not has_next:
                    extra_sup[t].append({"dropped": d, "kept": None, "reason": "temporal_single_frame_overlap_ghost"})
                    continue
            new_cur.append(d)
        final_frames.append(new_cur)
    return final_frames, extra_sup


def run_d4_video(frames_data):
    orig_cnt = 0
    cross_b, same_b, ious_b = 0, 0, []
    kept_frames, sup_per_frame = [], []
    for fr in frames_data:
        dets = fr["detections"]
        orig_cnt += len(dets)
        cb, sb, ib = count_overlaps_with_stats(dets)
        cross_b += cb
        same_b += sb
        ious_b.extend(ib)
        k, s = d4_filter_frame(dets)
        kept_frames.append(k)
        sup_per_frame.append(s)

    kept_frames, extra_sup = apply_temporal_orphan_filter(kept_frames)
    for t in range(len(sup_per_frame)):
        sup_per_frame[t].extend(extra_sup[t])

    after_cnt, cross_a, same_a, ious_a = 0, 0, 0, []
    small_sup, reason_counts, sup_cls_counts = 0, Counter(), Counter()
    sup_examples = []
    for t, k in enumerate(kept_frames):
        after_cnt += len(k)
        ca, sa, ia = count_overlaps_with_stats(k)
        cross_a += ca
        same_a += sa
        ious_a.extend(ia)
        for s in sup_per_frame[t]:
            dr = s["dropped"]
            bx = dr["bbox_xyxy"]
            area = max(0.0, bx[2] - bx[0]) * max(0.0, bx[3] - bx[1])
            if area < 32.0 * 32.0:
                small_sup += 1
            rkey = s["reason"].split()[0]
            reason_counts[rkey] += 1
            sup_cls_counts[dr["class_name"]] += 1
            if len(sup_examples) < 25 and s["kept"] is not None:
                sup_examples.append({
                    "frame_index": frames_data[t]["frame_index"],
                    "dropped_class": dr["class_name"],
                    "dropped_conf": dr["confidence"],
                    "dropped_bbox": dr["bbox_xyxy"],
                    "kept_class": s["kept"]["class_name"],
                    "kept_conf": s["kept"]["confidence"],
                    "kept_bbox": s["kept"]["bbox_xyxy"],
                    "reason": s["reason"],
                })

    clean_frames = [
        {"frame_index": frames_data[t]["frame_index"], "detections": kept_frames[t]}
        for t in range(len(frames_data))
    ]
    metrics = {
        "original_detection_count": orig_cnt,
        "after_detection_count": after_cnt,
        "suppressed_detection_count": orig_cnt - after_cnt,
        "suppression_pct": round(100.0 * (orig_cnt - after_cnt) / max(1, orig_cnt), 2),
        "overlap_pairs_before": cross_b + same_b,
        "cross_class_overlap_before": cross_b,
        "same_class_overlap_before": same_b,
        "overlap_pairs_after": cross_a + same_a,
        "cross_class_overlap_after": cross_a,
        "same_class_overlap_after": same_a,
        "overlap_reduction_pct": round(100.0 * ((cross_b + same_b) - (cross_a + same_a)) / max(1, cross_b + same_b), 2),
        "mean_iou_remaining": round(float(np.mean(ious_a)), 4) if ious_a else 0.0,
        "max_iou_remaining": round(float(np.max(ious_a)), 4) if ious_a else 0.0,
        "small_object_suppressed_lt_32sq": small_sup,
        "suppressed_by_reason": dict(reason_counts),
        "suppressed_by_class": dict(sup_cls_counts),
        "sample_suppressions": sup_examples,
    }
    return clean_frames, metrics


def run_bytetrack_video(clean_frames, orig_wh_hw):
    im_h, im_w = orig_wh_hw[1], orig_wh_hw[0]
    args = SimpleNamespace(tracker_type="bytetrack", **B4D_CFG)
    tracker = BYTETracker(args)
    id_obs = defaultdict(list)
    per_frame_tracks = []
    max_fidx = clean_frames[-1]["frame_index"] if clean_frames else 0

    for fr in clean_frames:
        fidx = fr["frame_index"]
        dets = fr["detections"]
        if dets:
            arr = np.array([[*d["bbox_xyxy"], d["confidence"], d["class_id"]] for d in dets], dtype=np.float32)
        else:
            arr = np.zeros((0, 6), dtype=np.float32)
        boxes_obj = Boxes(torch.from_numpy(arr), (im_h, im_w)).cpu().numpy()
        tracked = tracker.update(boxes_obj, img=None)
        f_tracks = []
        for row in tracked:
            x1, y1, x2, y2, tid_f, score_f, cls_f, raw_idx_f = row.tolist()
            tid = int(round(tid_f))
            cid = int(round(cls_f))
            ridx = int(round(raw_idx_f))
            cname = dets[ridx]["class_name"] if 0 <= ridx < len(dets) else str(cid)
            rbox = dets[ridx]["bbox_xyxy"] if 0 <= ridx < len(dets) else [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            rec = {
                "track_id": tid,
                "class_id": cid,
                "class_name": cname,
                "confidence": round(float(score_f), 5),
                "raw_bbox_xyxy": rbox,
            }
            f_tracks.append(rec)
            id_obs[tid].append({"frame_index": fidx, **rec})
        per_frame_tracks.append({"frame_index": fidx, "raw_count": len(dets), "tracked_count": len(f_tracks), "tracks": f_tracks})

    durations, short_lt3, stable_ge10, ge100 = [], 0, 0, 0
    frag_tracks, total_gaps, gap_frames = 0, 0, 0
    total_tracked_obs = 0
    switches_raw = 0
    tracks_meta = {}

    for tid in sorted(id_obs.keys()):
        obs = id_obs[tid]
        fs = [o["frame_index"] for o in obs]
        dur = len(obs)
        total_tracked_obs += dur
        durations.append(dur)
        if dur < 3:
            short_lt3 += 1
        if dur >= 10:
            stable_ge10 += 1
        if dur >= 100:
            ge100 += 1
        gaps = [fs[k] - fs[k - 1] - 1 for k in range(1, len(fs)) if fs[k] - fs[k - 1] > 1]
        if gaps:
            frag_tracks += 1
            total_gaps += len(gaps)
            gap_frames += sum(gaps)
        sw = sum(1 for k in range(1, len(obs)) if obs[k]["class_name"] != obs[k - 1]["class_name"])
        switches_raw += sw
        dom = Counter(o["class_name"] for o in obs).most_common(1)[0][0]
        tracks_meta[tid] = {
            "track_id": tid,
            "first_frame": fs[0],
            "last_frame": fs[-1],
            "observed_frames": dur,
            "gap_count": len(gaps),
            "dominant_class": dom,
            "mean_conf": round(float(np.mean([o["confidence"] for o in obs])), 4),
            "first_bbox": obs[0]["raw_bbox_xyxy"],
            "last_bbox": obs[-1]["raw_bbox_xyxy"],
        }

    # Handoff candidate detection (same geometry criterion as Phase 4)
    handoffs = []
    tlist = list(tracks_meta.values())
    for a in tlist:
        if a["last_frame"] >= max_fidx - 1 or a["observed_frames"] < 5:
            continue
        ax1, ay1, ax2, ay2 = a["last_bbox"]
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
        for b in tlist:
            if b["track_id"] == a["track_id"] or b["first_frame"] <= 0 or b["observed_frames"] < 5:
                continue
            dt = b["first_frame"] - a["last_frame"]
            if 1 <= dt <= 15:
                bx1, by1, bx2, by2 = b["first_bbox"]
                bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                dist = math.hypot(bcx - acx, bcy - acy)
                viou, _, _ = pair_metrics(a["last_bbox"], b["first_bbox"])
                if (viou >= 0.30 or dist <= max(aw, ah) * 0.85) and (0.4 <= ((bx2 - bx1) * (by2 - by1)) / (aw * ah) <= 2.5):
                    handoffs.append({
                        "ended_id": a["track_id"], "ended_cls": a["dominant_class"], "ended_f": a["last_frame"],
                        "started_id": b["track_id"], "started_cls": b["dominant_class"], "started_f": b["first_frame"],
                        "gap": dt, "iou": round(viou, 3), "dist": round(dist, 2),
                        "ended_bbox": a["last_bbox"], "started_bbox": b["first_bbox"],
                    })
    handoffs.sort(key=lambda x: (-x["iou"], x["gap"]))

    summary = {
        "unique_track_ids": len(tracks_meta),
        "total_tracked_observations": total_tracked_obs,
        "duration_frames": {
            "mean": round(float(np.mean(durations)), 2) if durations else 0.0,
            "median": round(float(np.median(durations)), 2) if durations else 0.0,
            "min": int(min(durations)) if durations else 0,
            "max": int(max(durations)) if durations else 0,
            "p95": round(float(np.percentile(durations, 95)), 2) if durations else 0.0,
        },
        "short_tracks_lt_3f": short_lt3,
        "stable_tracks_ge_10f": stable_ge10,
        "very_stable_tracks_ge_100f": ge100,
        "fragmented_tracks": frag_tracks,
        "fragmented_pct": round(100.0 * frag_tracks / max(1, len(tracks_meta)), 2),
        "total_gap_events": total_gaps,
        "total_missing_gap_frames": gap_frames,
        "reactivated_tracks_count": frag_tracks,
        "handoff_candidates_count": len(handoffs),
        "handoff_candidates_top": handoffs[:15],
        "raw_class_switches": switches_raw,
        "tracks_meta": list(tracks_meta.values()),
    }
    return per_frame_tracks, id_obs, summary


def run_s4a_video(id_obs):
    """Exact Phase 4 S4a_MinObs3_ConfVote implementation across tracks."""
    orig_switches = 0
    stab_switches = 0
    stab_post_switches = 0
    total_pairs = 0
    raw_agree = 0
    stab_agree = 0
    conv_delays = []
    confs = []
    transition_pairs_raw = Counter()
    transition_pairs_stab = Counter()
    final_class_counts = Counter()
    track_stabilized_seqs = {}
    track_summaries = []

    for tid in sorted(id_obs.keys()):
        obs = id_obs[tid]
        cum_conf = defaultdict(float)
        curr_label = None
        emitted = []
        confirmed_flags = []

        for step_idx, o in enumerate(obs):
            raw_cls = o["class_name"]
            conf = float(o["confidence"])
            confs.append(conf)
            cum_conf[raw_cls] += conf * conf
            best_cls = max(cum_conf.items(), key=lambda kv: kv[1])[0]
            if (step_idx + 1) < 3:
                pred = raw_cls if curr_label is None else curr_label
                confirmed = False
            else:
                if curr_label is None or cum_conf[best_cls] > cum_conf.get(curr_label, 0.0) * 1.15:
                    pred = best_cls
                else:
                    pred = curr_label
                confirmed = True
            curr_label = pred
            emitted.append((o["frame_index"], pred, raw_cls, conf, o["raw_bbox_xyxy"]))
            confirmed_flags.append(confirmed)

        # Stats for this track
        for k in range(1, len(emitted)):
            total_pairs += 1
            if obs[k]["class_name"] == obs[k - 1]["class_name"]:
                raw_agree += 1
            else:
                orig_switches += 1
                a, b = sorted([obs[k - 1]["class_name"], obs[k]["class_name"]])
                transition_pairs_raw[f"{a}<->{b}"] += 1

            if emitted[k][1] == emitted[k - 1][1]:
                stab_agree += 1
            else:
                stab_switches += 1
                a, b = sorted([emitted[k - 1][1], emitted[k][1]])
                transition_pairs_stab[f"{a}<->{b}"] += 1

        conf_idx = [i for i, fl in enumerate(confirmed_flags) if fl]
        if conf_idx:
            fc_i = conf_idx[0]
            for k in range(fc_i + 1, len(emitted)):
                if emitted[k][1] != emitted[k - 1][1]:
                    stab_post_switches += 1

        final_lbl = emitted[-1][1]
        final_class_counts[final_lbl] += 1
        conv_k = len(emitted) - 1
        for k in range(len(emitted) - 1, -1, -1):
            if emitted[k][1] != final_lbl:
                break
            conv_k = k
        conv_delays.append(conv_k)
        track_stabilized_seqs[tid] = emitted

        raw_cls_hist = Counter(o["class_name"] for o in obs)
        track_summaries.append({
            "track_id": tid,
            "first_frame": obs[0]["frame_index"],
            "last_frame": obs[-1]["frame_index"],
            "observed_frames": len(obs),
            "raw_class_switches": sum(1 for k in range(1, len(obs)) if obs[k]["class_name"] != obs[k - 1]["class_name"]),
            "s4a_class_switches": sum(1 for k in range(1, len(emitted)) if emitted[k][1] != emitted[k - 1][1]),
            "raw_dominant_class": raw_cls_hist.most_common(1)[0][0],
            "raw_class_hist": dict(raw_cls_hist),
            "s4a_final_class": final_lbl,
            "convergence_delay_frames": conv_k,
            "mean_conf": round(float(np.mean([o["confidence"] for o in obs])), 4),
        })

    tracked_frames_total = len(confs)
    summary = {
        "track_count": len(id_obs),
        "total_tracked_frames": tracked_frames_total,
        "raw_class_switches": orig_switches,
        "stabilized_class_switches": stab_switches,
        "stabilized_post_confirm_switches": stab_post_switches,
        "switch_reduction_pct": round(100.0 * (orig_switches - stab_switches) / max(1, orig_switches), 2),
        "raw_switches_per_100_frames": round(100.0 * orig_switches / max(1, tracked_frames_total), 3),
        "stabilized_switches_per_100_frames": round(100.0 * stab_switches / max(1, tracked_frames_total), 3),
        "mean_convergence_delay_frames": round(float(np.mean(conv_delays)), 2) if conv_delays else 0.0,
        "median_convergence_delay_frames": round(float(np.median(conv_delays)), 2) if conv_delays else 0.0,
        "consecutive_agreement_raw_pct": round(100.0 * raw_agree / max(1, total_pairs), 2),
        "consecutive_agreement_s4a_pct": round(100.0 * stab_agree / max(1, total_pairs), 2),
        "confidence_dist": {
            "mean": round(float(np.mean(confs)), 4) if confs else 0.0,
            "median": round(float(np.median(confs)), 4) if confs else 0.0,
            "p95": round(float(np.percentile(confs, 95)), 4) if confs else 0.0,
        },
        "final_track_class_counts": dict(final_class_counts),
        "top_raw_transitions": dict(transition_pairs_raw.most_common(12)),
        "top_s4a_transitions": dict(transition_pairs_stab.most_common(12)),
        "tracks": track_summaries,
    }
    return track_stabilized_seqs, summary


def main():
    manifest = json.loads((RUN_DIR / "datasets" / "phase5_dataset_manifest.json").read_text(encoding="utf-8"))
    dup_report = {}
    track_metrics_all = {}

    for tag in ("conf010", "conf015"):
        det_doc = json.loads((RUN_DIR / "detections" / f"detections_{tag}.json").read_text(encoding="utf-8"))
        dup_report[tag] = {"per_video": {}, "totals_indian_v1_v6": {}, "totals_all_v1_v7": {}}
        track_full_out = {"conf_threshold": det_doc["conf_threshold"], "bytetrack_cfg": B4D_CFG, "videos": {}}
        track_metrics_all[tag] = {"per_video": {}, "totals_indian_v1_v6": {}, "totals_all_v1_v7": {}}
        cls_out = {"conf_threshold": det_doc["conf_threshold"], "strategy": "S4a_MinObs3_ConfVote", "per_video": {}, "totals_indian_v1_v6": {}, "totals_all_v1_v7": {}}

        for vid_id, vdata in det_doc["videos"].items():
            clean_frames, d4_m = run_d4_video(vdata["frames"])
            dup_report[tag]["per_video"][vid_id] = d4_m

            pf_tracks, id_obs, bt_m = run_bytetrack_video(clean_frames, vdata["processed_wh"])
            s4a_seqs, s4a_m = run_s4a_video(id_obs)

            # Attach S4a stabilized label directly onto per_frame_tracks cleanly
            s4a_lookup = {(tid, row[0]): row[1] for tid, seq in s4a_seqs.items() for row in seq}
            for fr in pf_tracks:
                for tr in fr["tracks"]:
                    tr["s4a_class_name"] = s4a_lookup.get((tr["track_id"], fr["frame_index"]), tr["class_name"])

            track_full_out["videos"][vid_id] = {
                "processed_wh": vdata["processed_wh"],
                "split": vdata["split"],
                "frames_tracking": pf_tracks,
            }
            bt_summary_only = {k: val for k, val in bt_m.items() if k != "tracks_meta"}
            track_metrics_all[tag]["per_video"][vid_id] = bt_summary_only
            cls_out["per_video"][vid_id] = s4a_m

        # Compute clean aggregates for Indian (V1..V6) and All (V1..V7)
        for grp_name, keys in [
            ("totals_indian_v1_v6", [k for k in det_doc["videos"] if k != "V7_overhead_sparse_road"]),
            ("totals_all_v1_v7", list(det_doc["videos"].keys())),
        ]:
            dv = [dup_report[tag]["per_video"][k] for k in keys]
            ob = sum(x["original_detection_count"] for x in dv)
            af = sum(x["after_detection_count"] for x in dv)
            pb = sum(x["overlap_pairs_before"] for x in dv)
            pa = sum(x["overlap_pairs_after"] for x in dv)
            dup_report[tag][grp_name] = {
                "original_detections": ob,
                "after_detections": af,
                "suppressed_detections": ob - af,
                "suppression_pct": round(100.0 * (ob - af) / max(1, ob), 2),
                "overlap_pairs_before": pb,
                "cross_before": sum(x["cross_class_overlap_before"] for x in dv),
                "same_before": sum(x["same_class_overlap_before"] for x in dv),
                "overlap_pairs_after": pa,
                "cross_after": sum(x["cross_class_overlap_after"] for x in dv),
                "same_after": sum(x["same_class_overlap_after"] for x in dv),
                "overlap_reduction_pct": round(100.0 * (pb - pa) / max(1, pb), 2),
                "small_object_suppressed": sum(x["small_object_suppressed_lt_32sq"] for x in dv),
            }

            tv = [track_metrics_all[tag]["per_video"][k] for k in keys]
            uids = sum(x["unique_track_ids"] for x in tv)
            tot_obs = sum(x["total_tracked_observations"] for x in tv)
            track_metrics_all[tag][grp_name] = {
                "unique_track_ids": uids,
                "total_tracked_observations": tot_obs,
                "mean_track_duration": round(tot_obs / max(1, uids), 2),
                "short_tracks_lt_3f": sum(x["short_tracks_lt_3f"] for x in tv),
                "stable_tracks_ge_10f": sum(x["stable_tracks_ge_10f"] for x in tv),
                "very_stable_ge_100f": sum(x["very_stable_tracks_ge_100f"] for x in tv),
                "fragmented_tracks": sum(x["fragmented_tracks"] for x in tv),
                "total_gap_events": sum(x["total_gap_events"] for x in tv),
                "total_missing_gap_frames": sum(x["total_missing_gap_frames"] for x in tv),
                "handoff_candidates": sum(x["handoff_candidates_count"] for x in tv),
            }

            cv_list = [cls_out["per_video"][k] for k in keys]
            rsw = sum(x["raw_class_switches"] for x in cv_list)
            ssw = sum(x["stabilized_class_switches"] for x in cv_list)
            cobs = sum(x["total_tracked_frames"] for x in cv_list)
            cls_out[grp_name] = {
                "track_count": sum(x["track_count"] for x in cv_list),
                "total_tracked_frames": cobs,
                "raw_class_switches": rsw,
                "stabilized_class_switches": ssw,
                "stabilized_post_confirm_switches": sum(x["stabilized_post_confirm_switches"] for x in cv_list),
                "switch_reduction_pct": round(100.0 * (rsw - ssw) / max(1, rsw), 2),
                "raw_switches_per_100f": round(100.0 * rsw / max(1, cobs), 3),
                "stabilized_switches_per_100f": round(100.0 * ssw / max(1, cobs), 3),
                "weighted_mean_convergence_delay_frames": round(
                    sum(x["mean_convergence_delay_frames"] * x["track_count"] for x in cv_list) / max(1, sum(x["track_count"] for x in cv_list)), 2
                ),
            }

        (RUN_DIR / "tracking" / f"tracking_{tag}.json").write_text(json.dumps(track_full_out), encoding="utf-8")
        (RUN_DIR / "classification" / f"classification_stability_{tag}.json").write_text(json.dumps(cls_out, indent=2), encoding="utf-8")
        print(f"DONE {tag}: Indian V1-V6 | D4 {dup_report[tag]['totals_indian_v1_v6']} | BT {track_metrics_all[tag]['totals_indian_v1_v6']} | S4a {cls_out['totals_indian_v1_v6']}")

    (RUN_DIR / "reports" / "duplicate_suppression_metrics.json").write_text(json.dumps(dup_report, indent=2), encoding="utf-8")
    (RUN_DIR / "tracking" / "tracking_metrics.json").write_text(json.dumps(track_metrics_all, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
