import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
P5_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
AUDIT_DIR = P5_DIR.parent.parent / "phase5_audit" / "audit_20261211_173221"

ALL_14_CLASSES = [
    "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler",
    "Two-wheeler", "LCV", "Mini-bus", "tempo-traveller", "bicycle", "Van", "Others",
]

COARSE_MAP = {
    "Hatchback": "4W_Car", "Sedan": "4W_Car", "SUV": "4W_Car", "MUV": "4W_Car", "Van": "4W_Car",
    "Bus": "Heavy_Commercial", "Truck": "Heavy_Commercial", "LCV": "Heavy_Commercial",
    "Mini-bus": "Heavy_Commercial", "tempo-traveller": "Heavy_Commercial",
    "Three-wheeler": "Three-wheeler", "Two-wheeler": "Two-wheeler", "bicycle": "Two-wheeler",
    "Others": "Others",
}

FOUR_WHEELERS = {"Hatchback", "Sedan", "SUV", "MUV", "Van"}
HEAVY_COMMERCIAL = {"Bus", "Truck", "LCV", "tempo-traveller", "Mini-bus"}
SMALL_VRU = {"Two-wheeler", "bicycle"}


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (aa + ba - inter + 1e-9)
    ios = inter / min(aa, ba)
    ar = min(aa, ba) / max(aa, ba)
    return iou, ios, ar


def indep_d4_video(frames):
    kept_frames, reasons = [], Counter()
    sup_cnt = 0
    for fr in frames:
        dets = sorted(fr["detections"], key=lambda x: -x["confidence"])
        kept = []
        for d in dets:
            sup = None
            for k in kept:
                iou, ios, ar = iou_xyxy(k["bbox_xyxy"], d["bbox_xyxy"])
                same = (k["class_id"] == d["class_id"])
                c1, c2 = k["class_name"], d["class_name"]
                if not same and (c1 in SMALL_VRU or c2 in SMALL_VRU):
                    continue
                if same:
                    if ios >= 0.80 and iou >= 0.44 and ar <= 0.80 and (k["confidence"] - d["confidence"]) >= 0.04:
                        sup = "same_nested"
                        break
                else:
                    if (c1 in FOUR_WHEELERS and c2 in FOUR_WHEELERS) or (c1 in HEAVY_COMMERCIAL and c2 in HEAVY_COMMERCIAL):
                        if iou >= 0.48 or (ios >= 0.80 and iou >= 0.38):
                            sup = "cross_group"
                            break
                    else:
                        if iou >= 0.54 or (ios >= 0.85 and iou >= 0.45):
                            sup = "cross_other"
                            break
            if sup is None:
                kept.append(d)
            else:
                reasons[sup] += 1
                sup_cnt += 1
        kept_frames.append(kept)

    final_frames = []
    n = len(kept_frames)
    for t in range(n):
        cur = kept_frames[t]
        pb = [x["bbox_xyxy"] for x in kept_frames[t - 1]] if t > 0 else []
        nb = [x["bbox_xyxy"] for x in kept_frames[t + 1]] if t + 1 < n else []
        nc = []
        for idx, d in enumerate(cur):
            ov = any(iou_xyxy(d["bbox_xyxy"], o["bbox_xyxy"])[0] >= 0.45 for j, o in enumerate(cur) if j != idx)
            if ov and d["confidence"] < 0.22:
                hp = any(iou_xyxy(d["bbox_xyxy"], p)[0] >= 0.35 for p in pb)
                hn = any(iou_xyxy(d["bbox_xyxy"], q)[0] >= 0.35 for q in nb)
                if not hp and not hn:
                    reasons["temporal_orphan"] += 1
                    sup_cnt += 1
                    continue
            nc.append(d)
        final_frames.append(nc)

    overlaps_after = {"cross": 0, "same": 0, "total": 0}
    overlaps_before = {"cross": 0, "same": 0, "total": 0}
    for fr, kf in zip(frames, final_frames):
        ds = fr["detections"]
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                if iou_xyxy(ds[i]["bbox_xyxy"], ds[j]["bbox_xyxy"])[0] >= 0.45:
                    overlaps_before["total"] += 1
                    overlaps_before["cross" if ds[i]["class_id"] != ds[j]["class_id"] else "same"] += 1
        for i in range(len(kf)):
            for j in range(i + 1, len(kf)):
                if iou_xyxy(kf[i]["bbox_xyxy"], kf[j]["bbox_xyxy"])[0] >= 0.45:
                    overlaps_after["total"] += 1
                    overlaps_after["cross" if kf[i]["class_id"] != kf[j]["class_id"] else "same"] += 1

    return final_frames, {
        "orig": sum(len(fr["detections"]) for fr in frames),
        "after": sum(len(k) for k in final_frames),
        "suppressed": sup_cnt,
        "reasons": dict(reasons),
        "overlaps_before": overlaps_before,
        "overlaps_after": overlaps_after,
    }


def ap_all_point(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap_coco_101(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    r_grid = np.linspace(0.0, 1.0, 101)
    vals = []
    for r in r_grid:
        p = mpre[mrec >= r]
        vals.append(float(np.max(p)) if p.size else 0.0)
    return float(np.mean(vals))


def audit_detection(det10, det15, gt_doc, orig_det_metrics):
    gt_frames = gt_doc["frames"]
    # 1. Inspect GT box origins & exact-IoU=1.0 dependency
    src_counts = Counter(b["source"] for bs in gt_frames.values() for b in bs)

    # Check if any prediction on the 10 frames is in Mini-bus or Others (non-GT classes!)
    non_gt_classes = set(ALL_14_CLASSES) - {b["class_name"] for bs in gt_frames.values() for b in bs}
    non_gt_preds = {}
    for tag, ddoc in [("conf010", det10), ("conf015", det15)]:
        hits = []
        for k in gt_frames:
            vid_id, fstr = k.split("__F")
            fidx = int(fstr)
            for d in ddoc["videos"][vid_id]["frames"][fidx]["detections"]:
                if d["class_name"] in non_gt_classes:
                    hits.append((k, d["class_name"], d["confidence"]))
        non_gt_preds[tag] = hits

    # Build D4 cleaned predictions for every video first
    d4_by_tag = {}
    for tag, ddoc in [("conf010", det10), ("conf015", det15)]:
        d4_by_tag[tag] = {}
        for vid_id, vdata in ddoc["videos"].items():
            kf, _ = indep_d4_video(vdata["frames"])
            d4_by_tag[tag][vid_id] = kf

    recalc = {}
    for tag, ddoc in [("conf010", det10), ("conf015", det15)]:
        for use_d4 in (False, True):
            for mode in ("exact", "coarse"):
                preds_by_frame = {}
                for k in gt_frames:
                    vid_id, fstr = k.split("__F")
                    fidx = int(fstr)
                    preds_by_frame[k] = d4_by_tag[tag][vid_id][fidx] if use_d4 else ddoc["videos"][vid_id]["frames"][fidx]["detections"]

                def mc(c):
                    return c if mode == "exact" else COARSE_MAP.get(c, "Others")

                gt_classes = sorted({mc(b["class_name"]) for bs in gt_frames.values() for b in bs})
                pred_all_classes = sorted({mc(d["class_name"]) for ds in preds_by_frame.values() for d in ds})
                union_classes = sorted(set(gt_classes) | set(pred_all_classes))

                # Compute metrics BOTH over gt_classes (Phase 5 def) AND union_classes (standard inclusive micro-FP!)
                per_cls_res = {}
                tot_gt_tp, tot_gt_fp, tot_gt_fn = 0, 0, 0
                tot_un_tp, tot_un_fp = 0, 0
                aps_allpt_gt, aps_coco101_gt = [], []

                for c in union_classes:
                    gt_f = defaultdict(list)
                    pr_c = []
                    n_gt = 0
                    for k, bs in gt_frames.items():
                        for gi, b in enumerate(bs):
                            if mc(b["class_name"]) == c:
                                gt_f[k].append((gi, b["bbox_xyxy"]))
                                n_gt += 1
                    for k, ds in preds_by_frame.items():
                        for d in ds:
                            if mc(d["class_name"]) == c:
                                pr_c.append((d["confidence"], k, d["bbox_xyxy"]))
                    pr_c.sort(key=lambda x: -x[0])

                    matched = {k: set() for k in gt_frames}
                    tps = np.zeros(len(pr_c))
                    fps = np.zeros(len(pr_c))
                    for pi, (_, k, pb) in enumerate(pr_c):
                        bi, bgi = 0.0, -1
                        for gi, gb in gt_f[k]:
                            if gi in matched[k]:
                                continue
                            v = iou_xyxy(pb, gb)[0]
                            if v > bi:
                                bi, bgi = v, gi
                        if bi >= 0.50 and bgi >= 0:
                            tps[pi] = 1.0
                            matched[k].add(bgi)
                        else:
                            fps[pi] = 1.0
                    tp_n, fp_n = int(tps.sum()), int(fps.sum())
                    tot_un_tp += tp_n
                    tot_un_fp += fp_n
                    if c in gt_classes:
                        tot_gt_tp += tp_n
                        tot_gt_fp += fp_n
                        tot_gt_fn += (n_gt - tp_n)
                        if n_gt > 0 and len(pr_c) > 0:
                            tpc = np.cumsum(tps)
                            fpc = np.cumsum(fps)
                            rec = tpc / n_gt
                            prec = tpc / np.maximum(1e-9, tpc + fpc)
                            ap_a = ap_all_point(rec, prec)
                            ap_c = ap_coco_101(rec, prec)
                        else:
                            ap_a, ap_c = 0.0, 0.0
                        aps_allpt_gt.append(ap_a)
                        aps_coco101_gt.append(ap_c)
                    per_cls_res[c] = {
                        "gt": n_gt, "pred": len(pr_c), "tp": tp_n, "fp": fp_n, "fn": n_gt - tp_n,
                        "precision": round(tp_n / max(1, tp_n + fp_n), 4),
                        "recall": round(tp_n / max(1, n_gt), 4) if n_gt > 0 else None,
                    }

                # Check Distant Recall at BOTH IoU>=0.45 (Phase 5 code) AND IoU>=0.50 strict 1-to-1
                dist_gt = [(k, b) for k, bs in gt_frames.items() for b in bs if b["distance_bin"] == "distant"]
                dist45_any = sum(1 for k, b in dist_gt if any(iou_xyxy(b["bbox_xyxy"], d["bbox_xyxy"])[0] >= 0.45 for d in preds_by_frame[k]))
                dist45_cls = sum(1 for k, b in dist_gt if any(iou_xyxy(b["bbox_xyxy"], d["bbox_xyxy"])[0] >= 0.45 and mc(d["class_name"]) == mc(b["class_name"]) for d in preds_by_frame[k]))
                dist50_any = sum(1 for k, b in dist_gt if any(iou_xyxy(b["bbox_xyxy"], d["bbox_xyxy"])[0] >= 0.50 for d in preds_by_frame[k]))
                dist50_cls = sum(1 for k, b in dist_gt if any(iou_xyxy(b["bbox_xyxy"], d["bbox_xyxy"])[0] >= 0.50 and mc(d["class_name"]) == mc(b["class_name"]) for d in preds_by_frame[k]))

                key_name = f"{tag}_{'d4' if use_d4 else 'raw'}_{mode}"
                p_gt = tot_gt_tp / max(1, tot_gt_tp + tot_gt_fp)
                p_un = tot_un_tp / max(1, tot_un_tp + tot_un_fp)
                r_gt = tot_gt_tp / max(1, tot_gt_tp + tot_gt_fn)
                recalc[key_name] = {
                    "phase5_gt_only_classes": {"tp": tot_gt_tp, "fp": tot_gt_fp, "fn": tot_gt_fn, "p": round(p_gt, 4), "r": round(r_gt, 4), "f1": round(2*p_gt*r_gt/max(1e-9, p_gt+r_gt), 4)},
                    "inclusive_all_14cls_preds": {"tp": tot_un_tp, "fp": tot_un_fp, "fn": tot_gt_fn, "p": round(p_un, 4), "r": round(r_gt, 4), "f1": round(2*p_un*r_gt/max(1e-9, p_un+r_gt), 4)},
                    "mAP50_allpt_12gt_cls": round(float(np.mean(aps_allpt_gt)), 4),
                    "mAP50_coco101_12gt_cls": round(float(np.mean(aps_coco101_gt)), 4),
                    "distant_n": len(dist_gt),
                    "distant_iou45_any": round(dist45_any / len(dist_gt), 4),
                    "distant_iou45_cls": round(dist45_cls / len(dist_gt), 4),
                    "distant_iou50_any": round(dist50_any / len(dist_gt), 4),
                    "distant_iou50_cls": round(dist50_cls / len(dist_gt), 4),
                    "per_class": per_cls_res,
                }

    return {
        "gt_box_source_breakdown": dict(src_counts),
        "reused_detector_geometry_pct": round(100.0 * (src_counts["tp_verified"] + src_counts["tp_class_fixed"]) / sum(src_counts.values()), 2),
        "non_gt_class_predictions_found_on_10f": non_gt_preds,
        "recalculated": recalc,
    }


def audit_tracking_d4_s4a(det10, det15, trk10, trk15, cls10, cls15, trk_metrics, dup_metrics, trk_gt_audit):
    out = {"d4": {}, "tracking": {}, "s4a": {}, "reconciliation_29_tracks": {}}

    # 1. Independently run D4 on ALL 7 videos for both conf010 & conf015
    for tag, ddoc in [("conf010", det10), ("conf015", det15)]:
        per_v = {}
        d4_clean_videos = {}
        for vid_id, vdata in ddoc["videos"].items():
            kf, stat = indep_d4_video(vdata["frames"])
            per_v[vid_id] = stat
            d4_clean_videos[vid_id] = kf
        v6_keys = [k for k in per_v if k != "V7_overhead_sparse_road"]
        v7_keys = list(per_v.keys())
        out["d4"][tag] = {
            "per_video": per_v,
            "v1_v6_totals": {
                "orig": sum(per_v[k]["orig"] for k in v6_keys),
                "after": sum(per_v[k]["after"] for k in v6_keys),
                "suppressed": sum(per_v[k]["suppressed"] for k in v6_keys),
                "ov_before": sum(per_v[k]["overlaps_before"]["total"] for k in v6_keys),
                "ov_after": sum(per_v[k]["overlaps_after"]["total"] for k in v6_keys),
            },
            "v1_v7_totals": {
                "orig": sum(per_v[k]["orig"] for k in v7_keys),
                "after": sum(per_v[k]["after"] for k in v7_keys),
                "suppressed": sum(per_v[k]["suppressed"] for k in v7_keys),
                "ov_before": sum(per_v[k]["overlaps_before"]["total"] for k in v7_keys),
                "ov_after": sum(per_v[k]["overlaps_after"]["total"] for k in v7_keys),
            },
        }

    # 2. Verify Tracking counts directly from tracking_conf010.json & tracking_conf015.json
    # Also check track ID resets across videos!
    for tag, tdoc, cdoc in [("conf010", trk10, cls10), ("conf015", trk15, cls15)]:
        per_v_bt = {}
        per_v_s4a = {}
        first_ids_per_video = {}
        s4a_exact_replay_mismatches = 0

        for vid_id, vdata in tdoc["videos"].items():
            id_obs = defaultdict(list)
            for fr in vdata["frames_tracking"]:
                for tr in fr["tracks"]:
                    id_obs[tr["track_id"]].append((fr["frame_index"], tr["class_name"], float(tr["confidence"]), tr["s4a_class_name"]))

            tids_sorted = sorted(id_obs.keys())
            first_ids_per_video[vid_id] = [tids_sorted[0], tids_sorted[-1], len(tids_sorted)] if tids_sorted else []
            durs = [len(id_obs[t]) for t in tids_sorted]
            frag, gaps, raw_sw, s4a_sw, s4a_post_sw = 0, 0, 0, 0, 0

            for tid in tids_sorted:
                obs = id_obs[tid]
                fs = [o[0] for o in obs]
                g = [fs[i] - fs[i - 1] - 1 for i in range(1, len(fs)) if fs[i] - fs[i - 1] > 1]
                if g:
                    frag += 1
                    gaps += len(g)
                raw_sw += sum(1 for i in range(1, len(obs)) if obs[i][1] != obs[i - 1][1])
                s4a_sw += sum(1 for i in range(1, len(obs)) if obs[i][3] != obs[i - 1][3])

                # Replay S4a algorithm verbatim to prove implementation equivalence
                cum = defaultdict(float)
                curr = None
                emitted = []
                for step_i, (_, rcls, cf, recorded_s4a) in enumerate(obs):
                    cum[rcls] += cf * cf
                    best = max(cum.items(), key=lambda kv: kv[1])[0]
                    if (step_i + 1) < 3:
                        pred = rcls if curr is None else curr
                    else:
                        if curr is None or cum[best] > cum.get(curr, 0.0) * 1.15:
                            pred = best
                        else:
                            pred = curr
                    curr = pred
                    emitted.append(pred)
                    if pred != recorded_s4a:
                        s4a_exact_replay_mismatches += 1
                if len(emitted) >= 3:
                    s4a_post_sw += sum(1 for i in range(3, len(emitted)) if emitted[i] != emitted[i - 1])

            per_v_bt[vid_id] = {
                "unique_ids": len(tids_sorted),
                "total_obs": sum(durs),
                "ge_10f": sum(1 for d in durs if d >= 10),
                "lt_3f": sum(1 for d in durs if d < 3),
                "ge_100f": sum(1 for d in durs if d >= 100),
                "fragmented": frag,
                "gap_events": gaps,
            }
            per_v_s4a[vid_id] = {
                "raw_switches": raw_sw,
                "s4a_switches": s4a_sw,
                "s4a_post_confirm_switches": s4a_post_sw,
            }

        v6k = [k for k in per_v_bt if k != "V7_overhead_sparse_road"]
        out["tracking"][tag] = {
            "first_last_count_ids_per_video": first_ids_per_video,
            "v1_v6_totals": {m: sum(per_v_bt[k][m] for k in v6k) for m in ["unique_ids", "total_obs", "ge_10f", "lt_3f", "ge_100f", "fragmented", "gap_events"]},
            "v1_v7_totals": {m: sum(per_v_bt[k][m] for k in per_v_bt) for m in ["unique_ids", "total_obs", "ge_10f", "lt_3f", "ge_100f", "fragmented", "gap_events"]},
            "per_video": per_v_bt,
        }
        out["s4a"][tag] = {
            "s4a_exact_replay_mismatches": s4a_exact_replay_mismatches,
            "v1_v6_totals": {m: sum(per_v_s4a[k][m] for k in v6k) for m in ["raw_switches", "s4a_switches", "s4a_post_confirm_switches"]},
            "v1_v7_totals": {m: sum(per_v_s4a[k][m] for k in per_v_s4a) for m in ["raw_switches", "s4a_switches", "s4a_post_confirm_switches"]},
        }

    # 3. Reconcile the 29-track GT audit (track_gt_audit.json + VIS_TRACK_GT)
    import sys
    sys.path.insert(0, str(P5_DIR / "scripts"))
    from run_phase5_track_gt_audit import VIS_TRACK_GT
    cands = json.loads((P5_DIR / "datasets" / "annotations" / "track_cls_audit_candidates.json").read_text())

    # Check frame distribution & final accuracy per track for all 29 vs subsets
    seqs = defaultdict(list)
    for vid_id, vdata in trk10["videos"].items():
        for fr in vdata["frames_tracking"]:
            for tr in fr["tracks"]:
                seqs[(vid_id, tr["track_id"])].append((tr["class_name"], tr["s4a_class_name"]))

    sub_counts = Counter()
    correct_tracks_frames = 0
    incorrect_tracks_frames = 0
    for row in cands:
        aidx = row["audit_idx"]
        gt_cls, tag_s, _ = VIS_TRACK_GT[aidx]
        obs = seqs[(row["video_id"], row["track_id"])]
        sub_counts[tag_s] += 1
        s_ok = sum(1 for _, s in obs if s == gt_cls)
        if row["s4a_final_class"] == gt_cls:
            correct_tracks_frames += len(obs)
        else:
            incorrect_tracks_frames += len(obs)
        # Note how even an incorrect-final track can have many early correct frames (e.g. #1 ID257 Hatch first 405f -> 3W later; #4 ID2 LCV early -> Bus later; #27 ID9)
    # Clean non-taxi, non-drift 22-track subset recalculation
    clean22_raw, clean22_s4a, clean22_tot, clean22_fin = 0, 0, 0, 0
    for row in cands:
        gt_cls, tag_s, _ = VIS_TRACK_GT[row["audit_idx"]]
        if tag_s in ("kaali_peeli_taxi", "track_drift_overlap"):
            continue
        obs = seqs[(row["video_id"], row["track_id"])]
        clean22_raw += sum(1 for r, _ in obs if r == gt_cls)
        clean22_s4a += sum(1 for _, s in obs if s == gt_cls)
        clean22_tot += len(obs)
        if row["s4a_final_class"] == gt_cls:
            clean22_fin += 1

    out["reconciliation_29_tracks"] = {
        "tag_breakdown": dict(sub_counts),
        "total_frames_on_12_correct_final_tracks": correct_tracks_frames,
        "total_frames_on_17_incorrect_final_tracks": incorrect_tracks_frames,
        "why_47_pct_coexists_with_17_of_29_wrong_final": (
            "1) Metrics evaluate DIFFERENT denominators: 47.31% is frame-weighted accuracy across 6,846 track-frames (long clean tracks like #17 610f, #23 215f, #8 385f contribute high frame mass), whereas 12/29 (41.38% correct, 17/29 = 58.62% incorrect) is unweighted per-track final-label count. "
            "2) Moreover, several of the 17 'incorrect final' tracks STILL accumulated correct frames early in life before switching or drifting late (e.g., V1 ID257 was Hatchback early before Kaali-Peeli 3W lock; V1 ID2 was LCV early before Bus convergence; V2 ID45/ID52/ID12 drifted in later overlap frames)."
        ),
        "why_78_95_passenger_3w_differs": "78.95% evaluates ONLY the 5-track passenger Three-wheeler subset (#8, #13, #15, #18, #24; omitting Cargo 3W #28 which had 0% S4a accuracy), showing S4a recovers/protects passenger auto-rickshaws specifically (+24.25 pp over raw 54.70%).",
        "clean_subset_excluding_4_taxis_and_2_drift_tracks": {
            "tracks": clean22_tot and sum(1 for r in cands if VIS_TRACK_GT[r["audit_idx"]][1] not in ("kaali_peeli_taxi", "track_drift_overlap")),
            "frames": clean22_tot,
            "raw_exact_frame_acc_pct": round(100.0 * clean22_raw / max(1, clean22_tot), 2),
            "s4a_exact_frame_acc_pct": round(100.0 * clean22_s4a / max(1, clean22_tot), 2),
            "final_track_exact_acc_pct": round(100.0 * clean22_fin / 23.0, 2),
        },
    }
    return out


def parse_typeperf_clean(csv_path: Path, pid_expected=None):
    txt = csv_path.read_text(encoding="utf-8", errors="replace")
    reader = csv.reader(io.StringIO(txt))
    header = next(reader, None)
    if not header:
        return {}
    cpu_i = next((i for i, h in enumerate(header) if "% Processor Time" in h), None)
    ram_i = next((i for i, h in enumerate(header) if "Available MBytes" in h), None)
    pf_i = next((i for i, h in enumerate(header) if "Page Faults/sec" in h), None)
    # Inspect all GPU Engine PID tags
    gpu_cols = [(i, h) for i, h in enumerate(header) if "\\GPU Engine(" in h]
    pids_seen = Counter(h.split("pid_")[1].split("_")[0] for _, h in gpu_cols if "pid_" in h)

    raw_rows = list(reader)
    valid_rows = []
    blank_rows = 0
    for r in raw_rows:
        if len(r) < len(header):
            continue
        if r[cpu_i].strip() == "":
            blank_rows += 1
            continue
        valid_rows.append(r)

    return {
        "total_csv_data_rows": len(raw_rows),
        "blank_warmup_rows_turned_into_zeros_by_phase5_parser": blank_rows,
        "valid_non_blank_rows": len(valid_rows),
        "gpu_engine_columns": len(gpu_cols),
        "distinct_gpu_pids_in_header_top5": pids_seen.most_common(5),
        "avail_ram_valid_min_mb": round(min(float(r[ram_i]) for r in valid_rows), 1) if valid_rows else None,
        "avail_ram_valid_max_mb": round(max(float(r[ram_i]) for r in valid_rows), 1) if valid_rows else None,
        "avail_ram_valid_mean_mb": round(float(np.mean([float(r[ram_i]) for r in valid_rows])), 1) if valid_rows else None,
        "cpu_valid_mean_pct": round(float(np.mean([float(r[cpu_i]) for r in valid_rows])), 2) if valid_rows else None,
    }


def audit_gpu_and_soak(det10, det15, b10, b15, soak):
    # Independently recompute latency stats from raw detections_conf010/015.json per-frame records!
    recalc = {}
    for tag, ddoc, bdoc, csv_name in [
        ("conf010", det10, b10, "typeperf_conf010.csv"),
        ("conf015", det15, b15, "typeperf_conf015.csv"),
    ]:
        pre, inf, post, wall = [], [], [], []
        for vid_id, vdata in ddoc["videos"].items():
            for fr in vdata["frames"]:
                pre.append(fr["preprocess_ms"])
                inf.append(fr["inference_ms"])
                post.append(fr["postprocess_ms"])
                wall.append(fr["total_proc_ms"])
        inf_a, wall_a = np.array(inf), np.array(wall)
        tp_audit = parse_typeperf_clean(P5_DIR / "logs" / csv_name)
        recalc[tag] = {
            "frame_count_recalc": len(inf),
            "matches_bench_count": (len(inf) == bdoc["total_frames_processed"]),
            "inf_mean_recalc": round(float(inf_a.mean()), 3),
            "inf_median_recalc": round(float(np.median(inf_a)), 3),
            "inf_p95_recalc": round(float(np.percentile(inf_a, 95)), 3),
            "inf_p99_recalc": round(float(np.percentile(inf_a, 99)), 3),
            "inf_max_recalc": round(float(inf_a.max()), 3),
            "pipeline_fps_excl_disk_recalc": round(1000.0 / float(wall_a.mean()), 3),
            "wall_fps_incl_disk_recalc": round(len(inf) / bdoc["cumulative_wall_with_disk_s"], 3),
            "matches_reported_exactly": (
                round(float(inf_a.mean()), 3) == bdoc["overall_inference_ms"]["mean"]
                and round(float(np.percentile(inf_a, 95)), 3) == bdoc["overall_inference_ms"]["p95"]
            ),
            "typeperf_csv_audit": tp_audit,
            "per_video_mean_inf_ms": {
                v: bdoc["per_video"][v]["inference_ms"]["mean"] for v in bdoc["per_video"]
            },
        }

    # Check conf015 slowdown ratio & Soak log audit
    tp_soak = parse_typeperf_clean(P5_DIR / "logs" / "typeperf_soak_300s.csv")
    slowdown_pct = round(100.0 * (b15["overall_inference_ms"]["mean"] - b10["overall_inference_ms"]["mean"]) / b10["overall_inference_ms"]["mean"], 2)

    # Check whether conf010 had higher per_video variability or EVERY single video in conf015 slowed down uniformly (~+33% across ALL 7 videos including V7!)
    per_vid_ratio = {
        v: round(100.0 * (b15["per_video"][v]["inference_ms"]["mean"] - b10["per_video"][v]["inference_ms"]["mean"]) / b10["per_video"][v]["inference_ms"]["mean"], 2)
        for v in b10["per_video"]
    }

    soak_min_weighted_mean = round(
        sum(m["inference_ms"]["mean"] * m["frames"] for m in soak["minute_by_minute"].values()) / soak["total_frames_inferred"], 3
    )

    return {
        "passes": recalc,
        "c010_to_c015_mean_inf_slowdown_pct": slowdown_pct,
        "c010_to_c015_per_video_slowdown_pct": per_vid_ratio,
        "soak_300s_audit": {
            "total_frames_sum_across_minutes": sum(m["frames"] for m in soak["minute_by_minute"].values()),
            "reported_total_frames": soak["total_frames_inferred"],
            "weighted_mean_inf_ms_from_minutes": soak_min_weighted_mean,
            "reported_overall_mean_inf_ms": soak["overall_inference_ms"]["mean"],
            "note_on_postprocess_in_soak": "In run_phase5_gpu_soak.py line 198, top_k=:1000 slice was taken without argsort, though conf=0.10 frame det counts rarely exceed ~60 (<1000).",
            "typeperf_csv_audit": tp_soak,
        },
    }


def main():
    det10 = json.loads((P5_DIR / "detections" / "detections_conf010.json").read_text(encoding="utf-8"))
    det15 = json.loads((P5_DIR / "detections" / "detections_conf015.json").read_text(encoding="utf-8"))
    trk10 = json.loads((P5_DIR / "tracking" / "tracking_conf010.json").read_text(encoding="utf-8"))
    trk15 = json.loads((P5_DIR / "tracking" / "tracking_conf015.json").read_text(encoding="utf-8"))
    cls10 = json.loads((P5_DIR / "classification" / "classification_stability_conf010.json").read_text(encoding="utf-8"))
    cls15 = json.loads((P5_DIR / "classification" / "classification_stability_conf015.json").read_text(encoding="utf-8"))
    gt_doc = json.loads((P5_DIR / "datasets" / "annotations" / "manual_gt_annotations.json").read_text(encoding="utf-8"))
    orig_det_m = json.loads((P5_DIR / "reports" / "detection_metrics.json").read_text(encoding="utf-8"))
    trk_m = json.loads((P5_DIR / "tracking" / "tracking_metrics.json").read_text(encoding="utf-8"))
    dup_m = json.loads((P5_DIR / "reports" / "duplicate_suppression_metrics.json").read_text(encoding="utf-8"))
    trk_gt = json.loads((P5_DIR / "reports" / "track_gt_audit.json").read_text(encoding="utf-8"))
    b10 = json.loads((P5_DIR / "benchmarks" / "gpu_benchmark_conf010.json").read_text(encoding="utf-8"))
    b15 = json.loads((P5_DIR / "benchmarks" / "gpu_benchmark_conf015.json").read_text(encoding="utf-8"))
    soak = json.loads((P5_DIR / "benchmarks" / "gpu_telemetry.json").read_text(encoding="utf-8"))

    det_audit = audit_detection(det10, det15, gt_doc, orig_det_m)
    tds_audit = audit_tracking_d4_s4a(det10, det15, trk10, trk15, cls10, cls15, trk_m, dup_m, trk_gt)
    gpu_audit = audit_gpu_and_soak(det10, det15, b10, b15, soak)

    metrics_doc = {
        "detection_audit": det_audit,
        "d4_tracking_s4a_audit": tds_audit,
    }
    (AUDIT_DIR / "phase5_metrics_recalculated.json").write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
    (AUDIT_DIR / "phase5_gpu_audit.json").write_text(json.dumps(gpu_audit, indent=2), encoding="utf-8")

    print("NON_GT_CLASS_PREDS:", det_audit["non_gt_class_predictions_found_on_10f"])
    print("GT_REUSED_GEOM_PCT:", det_audit["reused_detector_geometry_pct"], det_audit["gt_box_source_breakdown"])
    for k in ("conf010_d4_exact", "conf015_d4_exact", "conf010_d4_coarse", "conf015_d4_coarse"):
        r = det_audit["recalculated"][k]
        print(k, "| p5_p:", r["phase5_gt_only_classes"]["p"], "incl_p:", r["inclusive_all_14cls_preds"]["p"], "r:", r["phase5_gt_only_classes"]["r"],
              "mAP50_all:", r["mAP50_allpt_12gt_cls"], "mAP50_coco101:", r["mAP50_coco101_12gt_cls"],
              "dist45:", r["distant_iou45_any"], r["distant_iou45_cls"], "dist50:", r["distant_iou50_any"], r["distant_iou50_cls"])
    print("D4_INDEP_V1_V7_C015:", tds_audit["d4"]["conf015"]["v1_v7_totals"])
    print("S4A_MISMATCHES:", tds_audit["s4a"]["conf010"]["s4a_exact_replay_mismatches"], tds_audit["s4a"]["conf015"]["s4a_exact_replay_mismatches"])
    print("TRACK_IDS_PER_VID_C010:", tds_audit["tracking"]["conf010"]["first_last_count_ids_per_video"])
    print("RECON_CLEAN23:", tds_audit["reconciliation_29_tracks"]["clean_subset_excluding_4_taxis_and_2_drift_tracks"])
    print("GPU_SLOWDOWN_PER_VID:", gpu_audit["c010_to_c015_mean_inf_slowdown_pct"], gpu_audit["c010_to_c015_per_video_slowdown_pct"])
    print("TYPEPERF_BLANKS:", {t: gpu_audit["passes"][t]["typeperf_csv_audit"]["blank_warmup_rows_turned_into_zeros_by_phase5_parser"] for t in ("conf010","conf015")},
          "soak:", gpu_audit["soak_300s_audit"]["typeperf_csv_audit"]["blank_warmup_rows_turned_into_zeros_by_phase5_parser"])


if __name__ == "__main__":
    main()
