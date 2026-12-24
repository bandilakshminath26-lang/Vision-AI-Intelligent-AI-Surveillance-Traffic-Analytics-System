import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
VIDEO_PATH = ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"
PHASE3_DIR = ROOT / "evaluation" / "uvh26" / "phase3"
WORK_DIR = ROOT / "evaluation" / "uvh26" / "_phase3_work"
FRAMES_DIR = WORK_DIR / "frames_bmp"


def color_for_class_id(cid: int):
    palette = [
        (0, 210, 255),   # 0 Hatchback
        (255, 165, 0),   # 1 Sedan
        (255, 80, 180),  # 2 SUV
        (160, 120, 255), # 3 MUV
        (0, 140, 255),   # 4 Bus
        (0, 60, 255),    # 5 Truck
        (50, 255, 50),   # 6 Three-wheeler
        (255, 255, 0),   # 7 Two-wheeler
        (180, 255, 120), # 8 LCV
        (255, 120, 120), # 9 Mini-bus
        (200, 100, 255), # 10 tempo-traveller
        (255, 220, 180), # 11 Bicycle
        (120, 220, 220), # 12 Van
        (200, 200, 200), # 13 Others
    ]
    return palette[cid % len(palette)]


def draw_tracked_frame(frame_bgr, fr_track_rec, conf_label, gpu_info_str=""):
    img = frame_bgr.copy()
    tracks = fr_track_rec["tracks"]
    n_3w = sum(1 for t in tracks if t["class_name"] == "Three-wheeler")
    n_2w = sum(1 for t in tracks if t["class_name"] == "Two-wheeler")

    for t in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in t["raw_bbox_xyxy"]]
        col = color_for_class_id(t["class_id"])
        thick = 2 if t["class_id"] in (6, 7) else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        lbl = f"#{t['track_id']} {t['class_name'][:4]} {t['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        ty = max(th + 2, y1)
        cv2.rectangle(img, (x1, ty - th - 2), (min(img.shape[1] - 1, x1 + tw + 2), ty), col, -1)
        cv2.putText(img, lbl, (x1 + 1, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 1, cv2.LINE_AA)

    bar = np.full((36, img.shape[1], 3), 18, dtype=np.uint8)
    hdr = (
        f"UVH-26 GPU.0 FP16 | {conf_label} | Frame {fr_track_rec['frame_index']:03d} | "
        f"Raw={fr_track_rec['raw_detection_count']} Tracked={fr_track_rec['tracked_count']} "
        f"(3W={n_3w} 2W={n_2w}) {gpu_info_str}"
    )
    cv2.putText(bar, hdr, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def render_mp4(track_data, conf_label, out_mp4_path):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4_path), fourcc, 30.0, (960, 576))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_mp4_path}")
    rep_frames = {}
    rep_targets = {6, 65, 125, 165, 185, 220, 245, 298}
    for fr in track_data["frames_tracking"]:
        fidx = fr["frame_index"]
        img = cv2.imread(str(FRAMES_DIR / f"frame_{fidx:04d}.bmp"))
        ann = draw_tracked_frame(img, fr, conf_label)
        writer.write(ann)
        if fidx in rep_targets:
            rep_frames[fidx] = ann
    writer.release()
    assert out_mp4_path.exists() and out_mp4_path.stat().st_size > 10000
    print(f"Rendered {out_mp4_path} ({out_mp4_path.stat().st_size / 1024**2:.2f} MB)")
    return rep_frames


def render_zoom_tile_from_4k(frame4k, boxes_specs, header_line, sub_line, sub_color, tile_w=360, tile_h=285, fixed_roi_960=None):
    sx = frame4k.shape[1] / 960.0
    sy = frame4k.shape[0] / 540.0
    if fixed_roi_960 is not None:
        xs1, ys1, xs2, ys2 = fixed_roi_960
    else:
        xs1 = min(b[0][0] for b in boxes_specs)
        ys1 = min(b[0][1] for b in boxes_specs)
        xs2 = max(b[0][2] for b in boxes_specs)
        ys2 = max(b[0][3] for b in boxes_specs)
        bw, bh = max(10.0, xs2 - xs1), max(10.0, ys2 - ys1)
        pad_x, pad_y = max(26.0, bw * 0.75), max(22.0, bh * 0.75)
        xs1, ys1, xs2, ys2 = xs1 - pad_x, ys1 - pad_y, xs2 + pad_x, ys2 + pad_y

    cx1 = max(0, int(xs1 * sx))
    cy1 = max(0, int(ys1 * sy))
    cx2 = min(frame4k.shape[1], int(xs2 * sx))
    cy2 = min(frame4k.shape[0], int(ys2 * sy))
    crop = frame4k[cy1:cy2, cx1:cx2].copy()

    for box_xyxy, col, label in boxes_specs:
        p1 = (int(box_xyxy[0] * sx) - cx1, int(box_xyxy[1] * sy) - cy1)
        p2 = (int(box_xyxy[2] * sx) - cx1, int(box_xyxy[3] * sy) - cy1)
        cv2.rectangle(crop, p1, p2, col, 4)
        if label:
            cv2.putText(crop, label, (max(2, p1[0]), max(22, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)

    tile = np.full((tile_h, tile_w, 3), 22, dtype=np.uint8)
    hdr_h = 46
    max_w, max_h = tile_w - 14, tile_h - hdr_h - 8
    scale = min(max_w / max(1, crop.shape[1]), max_h / max(1, crop.shape[0]))
    nw, nh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ox = (tile_w - nw) // 2
    oy = hdr_h + (max_h - nh) // 2
    tile[oy:oy + nh, ox:ox + nw] = resized
    cv2.putText(tile, header_line[:44], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(tile, sub_line[:48], (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, sub_color, 1, cv2.LINE_AA)
    cv2.rectangle(tile, (1, 1), (tile_w - 2, tile_h - 2), (75, 75, 75), 1)
    return tile


def lookup_track(track_data, fidx, tid):
    for fr in track_data["frames_tracking"]:
        if fr["frame_index"] == fidx:
            for t in fr["tracks"]:
                if t["track_id"] == tid:
                    return t
    return None


def main():
    t10 = json.loads((PHASE3_DIR / "tracking_conf010.json").read_text(encoding="utf-8"))
    t15 = json.loads((PHASE3_DIR / "tracking_conf015.json").read_text(encoding="utf-8"))
    d10 = json.loads((PHASE3_DIR / "multiframe_detections_conf010.json").read_text(encoding="utf-8"))
    d15 = json.loads((PHASE3_DIR / "multiframe_detections_conf015.json").read_text(encoding="utf-8"))

    # 1 & 2. Render both tracking visualization MP4s
    rep10 = render_mp4(t10, "conf=0.10", PHASE3_DIR / "tracking_visualization_conf010.mp4")
    rep15 = render_mp4(t15, "conf=0.15", PHASE3_DIR / "tracking_visualization_conf015.mp4")

    # 3. phase3_comparison.jpg (Frames 6 and 220 side-by-side + metrics bar)
    r1 = np.hstack([rep10[6], np.full((576, 6, 3), 255, dtype=np.uint8), rep15[6]])
    r2 = np.hstack([rep10[220], np.full((576, 6, 3), 255, dtype=np.uint8), rep15[220]])
    s10, s15 = t10["summary"], t15["summary"]
    g10, g15 = d10["timings_293_frames"], d15["timings_293_frames"]
    footer = np.full((62, r1.shape[1], 3), 15, dtype=np.uint8)
    line1 = (
        f"CONF=0.10 (Left): 214 IDs | >=10f={s10['tracks_ge_10_frames']} <3f={s10['tracks_lt_3_frames']} | "
        f"Frag={s10['fragmentation']['fragmented_track_count']} ({s10['fragmentation']['total_gap_events']} gaps) | "
        f"Flicker={s10['classification_flicker']['tracks_with_class_switch']} tracks | GPU={g10['inference_ms']['mean']:.2f}ms ({g10['effective_fps_predict_wall']:.2f} FPS)"
    )
    line2 = (
        f"CONF=0.15 (Right): 224 IDs | >=10f={s15['tracks_ge_10_frames']} <3f={s15['tracks_lt_3_frames']} | "
        f"Frag={s15['fragmentation']['fragmented_track_count']} ({s15['fragmentation']['total_gap_events']} gaps) | "
        f"Flicker={s15['classification_flicker']['tracks_with_class_switch']} tracks | GPU={g15['inference_ms']['mean']:.2f}ms ({g15['effective_fps_predict_wall']:.2f} FPS)"
    )
    cv2.putText(footer, line1, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 160), 1, cv2.LINE_AA)
    cv2.putText(footer, line2, (16, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (130, 220, 255), 1, cv2.LINE_AA)
    comp = np.vstack([r1, np.full((6, r1.shape[1], 3), 255, dtype=np.uint8), r2, footer])
    cv2.imwrite(str(PHASE3_DIR / "phase3_comparison.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"Saved phase3_comparison.jpg {comp.shape}")

    # 4. contact_sheet_frames.jpg (3x2 representative frames conf=0.10)
    sheet_idxs = [6, 65, 125, 185, 245, 298]
    resized_panels = [cv2.resize(rep10[i], (640, 384), interpolation=cv2.INTER_AREA) for i in sheet_idxs]
    cs = np.vstack([np.hstack(resized_panels[0:3]), np.hstack(resized_panels[3:6])])
    hdr = np.full((38, cs.shape[1], 3), 12, dtype=np.uint8)
    cv2.putText(hdr, "UVH-26 Multi-Frame Tracking Contact Sheet (conf=0.10, OpenVINO GPU.0 FP16, Frames 6..298)", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(PHASE3_DIR / "contact_sheet_frames.jpg"), np.vstack([hdr, cs]), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("Saved contact_sheet_frames.jpg")

    # Gather exact 4K frames needed in ONE clean sequential pass for zoomed diagnostic strips
    needed_4k = {6, 8, 27, 28, 29, 56, 57, 67, 68, 80, 108, 109, 112, 114, 158, 160, 165, 170, 174, 240, 260, 262, 267, 273, 276, 298}
    cache_4k = {}
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    idx = 0
    max_needed = max(needed_4k)
    while idx <= max_needed:
        ok, f4k = cap.read()
        if not ok:
            break
        if idx in needed_4k:
            cache_4k[idx] = f4k
        idx += 1
    cap.release()

    # 5. three_wheeler_tracking_example.jpg (ID=15 & ID=19 across Frames 6, 80, 160, 240, 298 in conf=0.10)
    seq_f = [6, 80, 160, 240, 298]
    row_3w_15, row_3w_19 = [], []
    for fidx in seq_f:
        t_a = lookup_track(t10, fidx, 15)
        t_b = lookup_track(t10, fidx, 19)
        row_3w_15.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            [(t_a["raw_bbox_xyxy"], (50, 255, 50), f"#15 {t_a['class_name'][:4]} {t_a['confidence']:.2f}")],
            f"Track #15 (Passenger Auto) | Frame {fidx}",
            f"ID=15 {t_a['class_name']} conf={t_a['confidence']:.3f}",
            (90, 255, 130),
        ))
        row_3w_19.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            [(t_b["raw_bbox_xyxy"], (50, 255, 50), f"#19 {t_b['class_name'][:4]} {t_b['confidence']:.2f}")],
            f"Track #19 (Cargo 3W) | Frame {fidx}",
            f"ID=19 {t_b['class_name']} conf={t_b['confidence']:.3f}",
            (90, 255, 130),
        ))
    h3w = np.full((38, 360 * 5, 3), 12, dtype=np.uint8)
    cv2.putText(h3w, "Three-Wheeler Tracking Stability (conf=0.10): ID #15 (293/293f, 0 switches) & ID #19 (293/293f cargo 3W)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(PHASE3_DIR / "three_wheeler_tracking_example.jpg"), np.vstack([h3w, np.hstack(row_3w_15), np.hstack(row_3w_19)]), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 6. two_wheeler_tracking_example.jpg (ID=46 & ID=8 across Frames 6, 80, 160, 240, 298)
    row_2w_46, row_2w_8 = [], []
    for fidx in seq_f:
        t_a = lookup_track(t10, fidx, 46)
        t_b = lookup_track(t10, fidx, 8)
        row_2w_46.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            [(t_a["raw_bbox_xyxy"], (255, 255, 0), f"#46 {t_a['class_name'][:4]} {t_a['confidence']:.2f}")],
            f"Track #46 (Foreground 2W) | Frame {fidx}",
            f"ID=46 {t_a['class_name']} conf={t_a['confidence']:.3f}",
            (255, 255, 120),
        ))
        specs_b = [(t_b["raw_bbox_xyxy"], (255, 255, 0), f"#8 {t_b['class_name'][:4]} {t_b['confidence']:.2f}")] if t_b else []
        sub_b = f"ID=8 {t_b['class_name']} conf={t_b['confidence']:.3f}" if t_b else "Exited frame edge (last f293)"
        roi_b = None if t_b else [250, 280, 340, 380]
        row_2w_8.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            specs_b,
            f"Track #8 (Mid-Left 2W) | Frame {fidx}",
            sub_b,
            (255, 255, 120) if t_b else (180, 180, 180),
            fixed_roi_960=roi_b,
        ))
    h2w = np.full((38, 360 * 5, 3), 12, dtype=np.uint8)
    cv2.putText(h2w, "Two-Wheeler Tracking Stability (conf=0.10): ID #46 (293/293f) & ID #8 (288/288f until lower-edge exit)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(PHASE3_DIR / "two_wheeler_tracking_example.jpg"), np.vstack([h2w, np.hstack(row_2w_46), np.hstack(row_2w_8)]), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 7. classification_flicker_example.jpg (ID=34 frames 27,28,29,56,57 & ID=335 frames 108,109,112,114,160)
    fl_34 = []
    for fidx in [27, 28, 29, 56, 57]:
        t = lookup_track(t10, fidx, 34)
        is_3w = t["class_name"] == "Three-wheeler"
        col = (50, 255, 50) if is_3w else (0, 210, 255)
        fl_34.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            [(t["raw_bbox_xyxy"], col, f"ID34 {t['class_name'][:5]}")],
            f"ID #34 | Frame {fidx}",
            f"{t['class_name']} ({t['confidence']:.3f})",
            col,
        ))
    fl_335 = []
    for fidx in [108, 109, 112, 114, 160]:
        t = lookup_track(t10, fidx, 335)
        is_3w = t["class_name"] == "Three-wheeler"
        col = (50, 255, 50) if is_3w else (0, 210, 255)
        fl_335.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            [(t["raw_bbox_xyxy"], col, f"ID335 {t['class_name'][:5]}")],
            f"ID #335 | Frame {fidx}",
            f"{t['class_name']} ({t['confidence']:.3f})",
            col,
        ))
    hfl = np.full((38, 360 * 5, 3), 12, dtype=np.uint8)
    cv2.putText(hfl, "Classification Flicker Examples (conf=0.10): Real Auto-Rickshaws Switching Three-wheeler <-> Hatchback on Consecutive Frames", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(PHASE3_DIR / "classification_flicker_example.jpg"), np.vstack([hfl, np.hstack(fl_34), np.hstack(fl_335)]), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 8. track_fragmentation_example.jpg
    # Row 1: ID=80 Three-wheeler at frames 158, 165, 170, 174 in conf=0.15 (GAP 161..173) vs 165 in conf=0.10 (HELD!)
    frag_r1 = []
    roi80 = lookup_track(t10, 165, 80)["raw_bbox_xyxy"]
    roi80_pad = [roi80[0] - 40, roi80[1] - 35, roi80[2] + 40, roi80[3] + 35]
    for fidx, src_name, src_t in [(158, "0.15", t15), (165, "0.15 (LOST)", t15), (170, "0.15 (LOST)", t15), (174, "0.15 (REFOUND)", t15), (165, "0.10 (HELD!)", t10)]:
        tr = lookup_track(src_t, fidx, 80)
        specs = [(tr["raw_bbox_xyxy"], (50, 255, 50), f"#80 {tr['confidence']:.2f}")] if tr else []
        sub = f"Tracked ({tr['confidence']:.3f})" if tr else "GAP: Dropped (<0.15)"
        sub_c = (90, 255, 130) if tr else (80, 120, 255)
        frag_r1.append(render_zoom_tile_from_4k(
            cache_4k[fidx], specs, f"ID #80 3W | F{fidx} ({src_name})", sub, sub_c,
            fixed_roi_960=roi80_pad if not tr else None,
        ))
    # Row 2: Potential ID switch / Handoff ID=133 -> ID=722 (conf=0.10) across frames 260, 262, 267(gap), 273, 276
    frag_r2 = []
    roi133 = lookup_track(t10, 262, 133)["raw_bbox_xyxy"]
    roi133_pad = [roi133[0] - 50, roi133[1] - 40, roi133[2] + 50, roi133[3] + 40]
    for fidx, tid_cand in [(260, 133), (262, 133), (267, -1), (273, 722), (276, 722)]:
        tr = lookup_track(t10, fidx, tid_cand) if tid_cand > 0 else None
        specs = [(tr["raw_bbox_xyxy"], (255, 255, 0) if tid_cand == 133 else (0, 180, 255), f"ID#{tid_cand}")] if tr else []
        sub = f"ID #{tid_cand} 2W ({tr['confidence']:.3f})" if tr else "GAP (f263..f272: 10 missing frames)"
        sub_c = (255, 255, 120) if tid_cand == 133 else ((0, 210, 255) if tr else (80, 120, 255))
        frag_r2.append(render_zoom_tile_from_4k(
            cache_4k[fidx], specs, f"Handoff 133->722 | F{fidx}", sub, sub_c,
            fixed_roi_960=roi133_pad if not tr else None,
        ))
    hfr = np.full((38, 360 * 5, 3), 12, dtype=np.uint8)
    cv2.putText(hfr, "Track Fragmentation & ID Switch Audit: ID #80 Gap in conf=0.15 vs Held in conf=0.10 (Top); ID #133 -> #722 Handoff Across 10f Gap (Bottom)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(PHASE3_DIR / "track_fragmentation_example.jpg"), np.vstack([hfr, np.hstack(frag_r1), np.hstack(frag_r2)]), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 9. missed_distant_vehicles_example.jpg (Compare conf=0.10 detections missed in conf=0.15 on distant traffic)
    # Grab Frame 6 & Frame 8 extra distant boxes from d10 vs d15
    f6_d10 = d10["frames"][0]["detections"]
    f6_d15 = d15["frames"][0]["detections"]
    f8_d10 = d10["frames"][2]["detections"]
    f8_d15 = d15["frames"][2]["detections"]
    roi_targets = [
        (6, f6_d10, f6_d15, [676.5, 125.81, 690.0, 148.31], "Distant 2W (14x23px)"),
        (6, f6_d10, f6_d15, [530.25, 135.66, 555.0, 159.84], "Distant 3W (25x24px)"),
        (8, f8_d10, f8_d15, [135.0, 216.94, 152.44, 249.56], "Left-Edge 2W (17x33px)"),
        (8, f8_d10, f8_d15, [478.88, 166.88, 498.38, 193.12], "Distant 2W (20x26px)"),
    ]
    def find_match(target_b, dets):
        best, best_v = None, 0.0
        for d in dets:
            b = d["bbox_xyxy"]
            ix1, iy1 = max(target_b[0], b[0]), max(target_b[1], b[1])
            ix2, iy2 = min(target_b[2], b[2]), min(target_b[3], b[3])
            inter = max(0, ix2-ix1)*max(0, iy2-iy1)
            v = inter / ((target_b[2]-target_b[0])*(target_b[3]-target_b[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-9)
            if v > best_v:
                best_v, best = v, d
        return best if best_v >= 0.45 else None

    r_miss_10, r_miss_15 = [], []
    for fidx, dl10, dl15, box, desc in roi_targets:
        m10 = find_match(box, dl10)
        m15 = find_match(box, dl15)
        pad_box = [box[0] - 32, box[1] - 26, box[2] + 32, box[3] + 26]
        r_miss_10.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            [(m10["bbox_xyxy"], (50, 255, 50), f"{m10['confidence']:.2f}")] if m10 else [],
            f"conf=0.10 | F{fidx} {desc}",
            f"DETECTED: {m10['class_name']} {m10['confidence']:.3f}" if m10 else "Missed",
            (90, 255, 130) if m10 else (80, 120, 255),
            fixed_roi_960=pad_box,
        ))
        r_miss_15.append(render_zoom_tile_from_4k(
            cache_4k[fidx],
            [(m15["bbox_xyxy"], (50, 255, 50), f"{m15['confidence']:.2f}")] if m15 else [],
            f"conf=0.15 | F{fidx} {desc}",
            f"Detected ({m15['confidence']:.3f})" if m15 else "MISSED AT conf=0.15",
            (90, 255, 130) if m15 else (80, 120, 255),
            fixed_roi_960=pad_box,
        ))
    hmd = np.full((38, 360 * 4, 3), 12, dtype=np.uint8)
    cv2.putText(hmd, "Missed Distant Vehicles: conf=0.10 (Top Row Detected) vs conf=0.15 (Bottom Row Missed)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(PHASE3_DIR / "missed_distant_vehicles_example.jpg"), np.vstack([hmd, np.hstack(r_miss_10), np.hstack(r_miss_15)]), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("Saved all 6 visual evidence sheets in", PHASE3_DIR)


if __name__ == "__main__":
    main()
