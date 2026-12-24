import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
OUT_DIR = RUN_DIR / "diagnostic_images"

CLASS_SHORT = {
    "Hatchback": "Hatch", "Sedan": "Sedan", "SUV": "SUV", "MUV": "MUV",
    "Bus": "Bus", "Truck": "Truck", "Three-wheeler": "3W", "Two-wheeler": "2W",
    "LCV": "LCV", "Mini-bus": "MiniB", "tempo-traveller": "Tempo",
    "bicycle": "Bike", "Van": "Van", "Others": "Oth",
}

GT_TARGETS = [
    ("V1_urban_gantry", [150, 450]),
    ("V2_highway_street_60fps", [180, 560]),
    ("V3_dense_auto_junction", [152, 456]),
    ("V4_portrait_highway", [190]),
    ("V5_portrait_dense_market", [106]),
    ("V6_indian_street_closeup", [36]),
    ("V7_overhead_sparse_road", [214]),
]


def draw_grid(img):
    out = img.copy()
    h, w = out.shape[:2]
    # 50px faint grid, 100px stronger grid with axis labels
    overlay = out.copy()
    for x in range(0, w, 50):
        col = (180, 180, 0) if (x % 100 == 0) else (90, 90, 0)
        cv2.line(overlay, (x, 0), (x, h), col, 1)
    for y in range(0, h, 50):
        col = (180, 180, 0) if (y % 100 == 0) else (90, 90, 0)
        cv2.line(overlay, (0, y), (w, y), col, 1)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for x in range(100, w, 100):
        cv2.putText(out, str(x), (x + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
    for y in range(100, h, 100):
        cv2.putText(out, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
    return out


def render_gt_panels(manifest_by_id, det10):
    # Group landscape frames into pairs cleanly at 1:1 resolution with coord grid + box numbers
    candidates_info = {}
    frames_meta = []
    for vid_id, fidxs in GT_TARGETS:
        fdir = Path(manifest_by_id[vid_id]["frames_dir"])
        vframes = det10["videos"][vid_id]["frames"]
        for fidx in fidxs:
            im = cv2.imread(str(fdir / f"frame_{fidx:04d}.bmp"))
            dets = vframes[fidx]["detections"]
            # Apply D4 spatial markers so we can see raw vs D4 kept
            # Just draw all dets at conf>=0.10 numbered cleanly
            vis = draw_grid(im)
            for d in dets:
                x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
                conf = d["confidence"]
                col = (0, 255, 0) if conf >= 0.25 else ((0, 200, 255) if conf >= 0.15 else (0, 120, 255))
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 1 if conf < 0.25 else 2)
                lbl = f"#{d['index']}{CLASS_SHORT.get(d['class_name'], d['class_name'])}{int(round(conf*100))}"
                ty = max(11, y1 - 2)
                cv2.putText(vis, lbl, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)
            cv2.putText(vis, f"{vid_id} F{fidx} (n={len(dets)} raw@0.10)", (8, vis.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            frames_meta.append((vid_id, fidx, im, vis, dets))
            candidates_info[f"{vid_id}__F{fidx}"] = dets

    # Save 5 clean high-res audit PNGs/JPGs (landscape stacked pairs, portrait side-by-side)
    # 1: V1 F150 & F450 (2x 960x540 -> 960x1080)
    # 2: V2 F180 & F560 (960x1080)
    # 3: V3 F152 & F456 (960x1080)
    # 4: V4 F190 & V5 F106 (540x960 + 540x960 side by side -> 1080x960)
    # 5: V6 F36 (960x576) & V7 F214 padded to 960 -> stacked
    batches = [
        ("gt_audit_batch1_V1.png", [frames_meta[0][3], frames_meta[1][3]], "vstack"),
        ("gt_audit_batch2_V2.png", [frames_meta[2][3], frames_meta[3][3]], "vstack"),
        ("gt_audit_batch3_V3.png", [frames_meta[4][3], frames_meta[5][3]], "vstack"),
        ("gt_audit_batch4_V4_V5.png", [frames_meta[6][3], frames_meta[7][3]], "hstack"),
        ("gt_audit_batch5_V6_V7.png", [
            frames_meta[8][3],
            cv2.copyMakeBorder(frames_meta[9][3], 0, 0, 0, 960 - frames_meta[9][3].shape[1], cv2.BORDER_CONSTANT, value=(20,20,20)),
        ], "vstack"),
    ]
    for name, imgs, mode in batches:
        out = np.vstack(imgs) if mode == "vstack" else np.hstack(imgs)
        cv2.imwrite(str(OUT_DIR / name), out)
    # Also save candidate lookup for fast reference
    (RUN_DIR / "datasets" / "annotations" / "gt_audit_candidates.json").write_text(json.dumps(candidates_info, indent=2), encoding="utf-8")
    print("GT audit sheets saved (5 high-res batches).")


def render_handoff_audit(manifest_by_id, trk_metrics, trk10):
    selected = []
    for vid_id in ["V1_urban_gantry", "V2_highway_street_60fps", "V3_dense_auto_junction", "V4_portrait_highway", "V5_portrait_dense_market"]:
        hos = trk_metrics["conf010"]["per_video"][vid_id]["handoff_candidates_top"]
        for ho in hos[:2]:
            selected.append((vid_id, ho))
    cols, cw, ch = 5, 220, 175
    rows = len(selected)
    canvas = np.full((38 + rows * ch, cols * cw, 3), 20, dtype=np.uint8)
    cv2.putText(canvas, "Phase 5 Handoff Candidates Visual Audit (Conf=0.10 B4d)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255,255,255), 2)
    for r, (vid_id, ho) in enumerate(selected):
        fdir = Path(manifest_by_id[vid_id]["frames_dir"])
        vframes = trk10["videos"][vid_id]["frames_tracking"]
        max_f = len(vframes) - 1
        ef, sf = ho["ended_f"], ho["started_f"]
        mf = (ef + sf) // 2
        f_list = [max(0, ef - 2), ef, mf, sf, min(max_f, sf + 2)]
        b1, b2 = ho["ended_bbox"], ho["started_bbox"]
        ux1, uy1 = min(b1[0], b2[0]), min(b1[1], b2[1])
        ux2, uy2 = max(b1[2], b2[2]), max(b1[3], b2[3])
        pw, ph = max(35.0, (ux2 - ux1) * 0.9), max(35.0, (uy2 - uy1) * 0.9)
        im0 = cv2.imread(str(fdir / "frame_0000.bmp"))
        ih, iw = im0.shape[:2]
        cx1, cy1 = max(0, int(ux1 - pw)), max(0, int(uy1 - ph))
        cx2, cy2 = min(iw, int(ux2 + pw)), min(ih, int(uy2 + ph))
        for c, fidx in enumerate(f_list):
            im = cv2.imread(str(fdir / f"frame_{fidx:04d}.bmp"))
            crop = im[cy1:cy2, cx1:cx2].copy()
            # Draw target track IDs if present
            for tr in vframes[fidx]["tracks"]:
                if tr["track_id"] in (ho["ended_id"], ho["started_id"]):
                    col = (0, 255, 255) if tr["track_id"] == ho["ended_id"] else (0, 120, 255)
                    tb = tr["raw_bbox_xyxy"]
                    cv2.rectangle(crop, (int(tb[0])-cx1, int(tb[1])-cy1), (int(tb[2])-cx1, int(tb[3])-cy1), col, 2)
                    cv2.putText(crop, f"ID{tr['track_id']} {CLASS_SHORT.get(tr['s4a_class_name'], tr['s4a_class_name'])}", (max(2, int(tb[0])-cx1), max(12, int(tb[1])-cy1-2)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            sc = min((cw - 8) / max(1, crop.shape[1]), (ch - 32) / max(1, crop.shape[0]))
            nw, nh = max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))
            rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            x0, y0 = c * cw, 38 + r * ch
            canvas[y0 + 28 + (ch - 32 - nh)//2 : y0 + 28 + (ch - 32 - nh)//2 + nh, x0 + (cw - nw)//2 : x0 + (cw - nw)//2 + nw] = rs
            tag = f"{vid_id[:2]} ID{ho['ended_id']}->ID{ho['started_id']} F{fidx}" if c == 0 else f"F{fidx} gap={ho['gap']} IoU={ho['iou']:.2f}"
            cv2.putText(canvas, tag, (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 255, 220), 1)
            cv2.rectangle(canvas, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (60, 60, 60), 1)
    cv2.imwrite(str(OUT_DIR / "track_handoff_audit.jpg"), canvas)
    print("Handoff audit sheet saved:", len(selected), "candidates.")


def render_classification_audit(manifest_by_id, cls10, trk10):
    # Pick 28 diverse tracks >=12f across V1..V6 prioritizing 3W, 2W, LCV/Truck/Bus, Hatchback/Sedan flickers & high switch tracks
    picked = []
    quotas = {
        "V1_urban_gantry": 7,
        "V2_highway_street_60fps": 5,
        "V3_dense_auto_junction": 7,
        "V4_portrait_highway": 4,
        "V5_portrait_dense_market": 3,
        "V6_indian_street_closeup": 3,
    }
    for vid_id, q in quotas.items():
        trks = [t for t in cls10["per_video"][vid_id]["tracks"] if t["observed_frames"] >= 15]
        # Score by switch richness + diversity across 3W, 2W, Heavy, Car
        trks_sorted = sorted(trks, key=lambda t: (-t["raw_class_switches"], -t["observed_frames"]))
        chosen, seen_final = [], set()
        # First take top switchers of different classes
        for t in trks_sorted:
            if len(chosen) >= q:
                break
            fc = t["s4a_final_class"]
            if fc not in seen_final or len(chosen) >= q - 2:
                chosen.append(t)
                seen_final.add(fc)
        if len(chosen) < q:
            for t in trks_sorted:
                if t not in chosen:
                    chosen.append(t)
                if len(chosen) >= q:
                    break
        for t in chosen:
            picked.append((vid_id, t))

    # Build lookup of bbox per track per frame
    obs_lookup = defaultdict(dict)
    for vid_id, t in picked:
        for fr in trk10["videos"][vid_id]["frames_tracking"]:
            for tr in fr["tracks"]:
                if tr["track_id"] == t["track_id"]:
                    obs_lookup[(vid_id, t["track_id"])][fr["frame_index"]] = tr

    cols, cw, ch = 4, 290, 145
    rows = len(picked)
    canvas = np.full((38 + rows * ch, cols * cw, 3), 18, dtype=np.uint8)
    cv2.putText(canvas, f"Phase 5 Classification GT Audit ({rows} Multi-Scenario Tracks, Conf=0.10 B4d+S4a)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255,255,255), 2)

    manifest_audit_meta = []
    for r, (vid_id, t) in enumerate(picked):
        tid = t["track_id"]
        odict = obs_lookup[(vid_id, tid)]
        fkeys = sorted(odict.keys())
        sample_fs = [fkeys[0], fkeys[len(fkeys)//3], fkeys[(2*len(fkeys))//3], fkeys[-1]]
        fdir = Path(manifest_by_id[vid_id]["frames_dir"])
        im0 = cv2.imread(str(fdir / "frame_0000.bmp"))
        ih, iw = im0.shape[:2]
        for c, fidx in enumerate(sample_fs):
            tr = odict[fidx]
            bx = tr["raw_bbox_xyxy"]
            w_b, h_b = max(12.0, bx[2] - bx[0]), max(12.0, bx[3] - bx[1])
            cx1, cy1 = max(0, int(bx[0] - 0.5 * w_b)), max(0, int(bx[1] - 0.5 * h_b))
            cx2, cy2 = min(iw, int(bx[2] + 0.5 * w_b)), min(ih, int(bx[3] + 0.5 * h_b))
            im = cv2.imread(str(fdir / f"frame_{fidx:04d}.bmp"))
            crop = im[cy1:cy2, cx1:cx2].copy()
            cv2.rectangle(crop, (int(bx[0])-cx1, int(bx[1])-cy1), (int(bx[2])-cx1, int(bx[3])-cy1), (0, 255, 0), 2)
            sc = min((cw - 10) / max(1, crop.shape[1]), (ch - 34) / max(1, crop.shape[0]))
            nw, nh = max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))
            rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            x0, y0 = c * cw, 38 + r * ch
            canvas[y0 + 30 + (ch - 34 - nh)//2 : y0 + 30 + (ch - 34 - nh)//2 + nh, x0 + (cw - nw)//2 : x0 + (cw - nw)//2 + nw] = rs
            if c == 0:
                hdr = f"#{r:02d} {vid_id[:2]} ID{tid} ({t['observed_frames']}f) S4a:{CLASS_SHORT.get(t['s4a_final_class'], t['s4a_final_class'])}"
            else:
                hdr = f"F{fidx} R:{CLASS_SHORT.get(tr['class_name'], tr['class_name'])}{int(tr['confidence']*100)} S:{CLASS_SHORT.get(tr['s4a_class_name'], tr['s4a_class_name'])}"
            cv2.putText(canvas, hdr, (x0 + 5, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 240, 120), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (65, 65, 65), 1)
        manifest_audit_meta.append({
            "audit_idx": r,
            "video_id": vid_id,
            "track_id": tid,
            "observed_frames": t["observed_frames"],
            "raw_first_frame_class": odict[fkeys[0]]["class_name"],
            "raw_dominant_class": t["raw_dominant_class"],
            "raw_class_hist": t["raw_class_hist"],
            "s4a_final_class": t["s4a_final_class"],
            "raw_switches": t["raw_class_switches"],
            "s4a_switches": t["s4a_class_switches"],
        })
    # Split into 2 sheets (~15 rows each) so read_file stays super sharp!
    mid = 15
    h_hdr = 38
    cv2.imwrite(str(OUT_DIR / "track_cls_audit_part1.jpg"), canvas[:h_hdr + mid * ch, :])
    part2 = np.vstack([canvas[:h_hdr, :], canvas[h_hdr + mid * ch:, :]])
    cv2.imwrite(str(OUT_DIR / "track_cls_audit_part2.jpg"), part2)
    (RUN_DIR / "datasets" / "annotations" / "track_cls_audit_candidates.json").write_text(json.dumps(manifest_audit_meta, indent=2), encoding="utf-8")
    print("Track classification audit sheets saved:", len(picked), "tracks.")


def render_d4_audit(manifest_by_id, dup_metrics):
    items = []
    for vid_id in ["V1_urban_gantry", "V2_highway_street_60fps", "V3_dense_auto_junction", "V4_portrait_highway", "V5_portrait_dense_market", "V6_indian_street_closeup"]:
        for ex in dup_metrics["conf010"]["per_video"][vid_id]["sample_suppressions"][:3]:
            items.append((vid_id, ex))
    cols, cw, ch = 4, 300, 210
    rows = math.ceil(len(items) / cols)
    canvas = np.full((38 + rows * ch, cols * cw, 3), 20, dtype=np.uint8)
    cv2.putText(canvas, f"Phase 5 D4 Duplicate Suppression Visual Audit ({len(items)} pairs across V1-V6)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255,255,255), 2)
    for idx, (vid_id, ex) in enumerate(items):
        r, c = idx // cols, idx % cols
        x0, y0 = c * cw, 38 + r * ch
        fdir = Path(manifest_by_id[vid_id]["frames_dir"])
        im = cv2.imread(str(fdir / f"frame_{ex['frame_index']:04d}.bmp"))
        ih, iw = im.shape[:2]
        b1, b2 = ex["dropped_bbox"], ex["kept_bbox"]
        xs1, ys1 = min(b1[0], b2[0]), min(b1[1], b2[1])
        xs2, ys2 = max(b1[2], b2[2]), max(b1[3], b2[3])
        px, py = max(25.0, (xs2 - xs1) * 0.6), max(20.0, (ys2 - ys1) * 0.6)
        cx1, cy1 = max(0, int(xs1 - px)), max(0, int(ys1 - py))
        cx2, cy2 = min(iw, int(xs2 + px)), min(ih, int(ys2 + py))
        crop = im[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(crop, (int(b2[0])-cx1, int(b2[1])-cy1), (int(b2[2])-cx1, int(b2[3])-cy1), (50, 255, 50), 3)
        cv2.rectangle(crop, (int(b1[0])-cx1, int(b1[1])-cy1), (int(b1[2])-cx1, int(b1[3])-cy1), (0, 60, 255), 2)
        sc = min((cw - 10) / max(1, crop.shape[1]), (ch - 48) / max(1, crop.shape[0]))
        nw, nh = max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))
        rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        canvas[y0 + 44 + (ch - 48 - nh)//2 : y0 + 44 + (ch - 48 - nh)//2 + nh, x0 + (cw - nw)//2 : x0 + (cw - nw)//2 + nw] = rs
        cv2.putText(canvas, f"{vid_id[:2]} F{ex['frame_index']} DROP {ex['dropped_class']} {ex['dropped_conf']:.2f}", (x0 + 6, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (90, 120, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"KEEP {ex['kept_class']} {ex['kept_conf']:.2f} ({ex['reason'][:16]})", (x0 + 6, y0 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (90, 255, 130), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (65, 65, 65), 1)
    cv2.imwrite(str(OUT_DIR / "duplicate_suppression_examples.jpg"), canvas)
    print("D4 duplicate audit sheet saved:", len(items), "pairs.")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RUN_DIR / "datasets" / "phase5_dataset_manifest.json").read_text(encoding="utf-8"))
    manifest_by_id = {v["video_id"]: v for v in manifest["videos"]}
    det10 = json.loads((RUN_DIR / "detections" / "detections_conf010.json").read_text(encoding="utf-8"))
    trk10 = json.loads((RUN_DIR / "tracking" / "tracking_conf010.json").read_text(encoding="utf-8"))
    trk_metrics = json.loads((RUN_DIR / "tracking" / "tracking_metrics.json").read_text(encoding="utf-8"))
    cls10 = json.loads((RUN_DIR / "classification" / "classification_stability_conf010.json").read_text(encoding="utf-8"))
    dup_metrics = json.loads((RUN_DIR / "reports" / "duplicate_suppression_metrics.json").read_text(encoding="utf-8"))

    render_gt_panels(manifest_by_id, det10)
    render_handoff_audit(manifest_by_id, trk_metrics, trk10)
    render_classification_audit(manifest_by_id, cls10, trk10)
    render_d4_audit(manifest_by_id, dup_metrics)


if __name__ == "__main__":
    main()
