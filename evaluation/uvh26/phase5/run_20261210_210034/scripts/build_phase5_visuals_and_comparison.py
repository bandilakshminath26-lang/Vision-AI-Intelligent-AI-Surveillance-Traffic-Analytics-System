import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
VIS_DIR = RUN_DIR / "visualizations"
DIAG_DIR = RUN_DIR / "diagnostic_images"

CLASS_SHORT = {
    "Hatchback": "Hatch", "Sedan": "Sedan", "SUV": "SUV", "MUV": "MUV",
    "Bus": "Bus", "Truck": "Truck", "Three-wheeler": "3W", "Two-wheeler": "2W",
    "LCV": "LCV", "Mini-bus": "MiniB", "tempo-traveller": "Tempo",
    "bicycle": "Bike", "Van": "Van", "Others": "Oth",
}

PALETTE = {
    "Three-wheeler": (0, 220, 255),
    "Two-wheeler": (255, 190, 0),
    "Bus": (0, 120, 255),
    "Truck": (60, 60, 255),
    "LCV": (180, 100, 255),
    "Hatchback": (80, 235, 80),
    "Sedan": (80, 255, 180),
    "SUV": (220, 240, 80),
    "MUV": (240, 170, 80),
}


def fit_to_canvas(im, tw=960, th=540):
    ih, iw = im.shape[:2]
    if (iw, ih) == (tw, th):
        return im.copy()
    sc = min(tw / iw, th / ih)
    nw, nh = int(iw * sc), int(ih * sc)
    rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    out = np.full((th, tw, 3), 18, dtype=np.uint8)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = rs
    return out


def draw_tracked_frame(im, trk_frame, vid_id, fidx, conf_label):
    vis = im.copy()
    for tr in trk_frame["tracks"]:
        x1, y1, x2, y2 = [int(round(v)) for v in tr["raw_bbox_xyxy"]]
        sc = tr["s4a_class_name"]
        rc = tr["class_name"]
        col = PALETTE.get(sc, (180, 220, 180))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        tag = f"#{tr['track_id']} S:{CLASS_SHORT.get(sc, sc)} {int(tr['confidence']*100)}"
        if sc != rc:
            tag += f" (R:{CLASS_SHORT.get(rc, rc)})"
        ty = max(12, y1 - 3)
        cv2.putText(vis, tag, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
    canvas = fit_to_canvas(vis, 960, 540)
    cv2.rectangle(canvas, (0, 0), (960, 28), (15, 15, 15), -1)
    cv2.putText(canvas, f"{vid_id} | F{fidx:04d} | {conf_label} | D4+B4d+S4a | active={len(trk_frame['tracks'])}",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_videos(manifest_by_id, trk10, trk15):
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    # Use continuous real frame slices in exact original order per held-out clip
    slices = [
        ("V1_urban_gantry", 0, 140),
        ("V2_highway_street_60fps", 100, 240),
        ("V3_dense_auto_junction", 100, 240),
        ("V4_portrait_highway", 120, 240),
        ("V5_portrait_dense_market", 60, 180),
        ("V6_indian_street_closeup", 0, 75),
        ("V7_overhead_sparse_road", 180, 260),
    ]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w10 = cv2.VideoWriter(str(VIS_DIR / "annotated_video_conf010.mp4"), fourcc, 20.0, (960, 540))
    w15 = cv2.VideoWriter(str(VIS_DIR / "annotated_video_conf015.mp4"), fourcc, 20.0, (960, 540))
    wcmp = cv2.VideoWriter(str(VIS_DIR / "phase5_comparison_video.mp4"), fourcc, 20.0, (1280, 390))

    total_written = 0
    for vid_id, s, e in slices:
        fdir = Path(manifest_by_id[vid_id]["frames_dir"])
        t10_f = trk10["videos"][vid_id]["frames_tracking"]
        t15_f = trk15["videos"][vid_id]["frames_tracking"]
        for fidx in range(s, min(e, len(t10_f))):
            im = cv2.imread(str(fdir / f"frame_{fidx:04d}.bmp"))
            c10 = draw_tracked_frame(im, t10_f[fidx], vid_id, fidx, "conf=0.10")
            c15 = draw_tracked_frame(im, t15_f[fidx], vid_id, fidx, "conf=0.15")
            w10.write(c10)
            w15.write(c15)
            # Side-by-side 640x360 panels + 30px top banner
            l = cv2.resize(c10, (640, 360), interpolation=cv2.INTER_AREA)
            r = cv2.resize(c15, (640, 360), interpolation=cv2.INTER_AREA)
            comb = np.full((390, 1280, 3), 18, dtype=np.uint8)
            comb[30:, :640] = l
            comb[30:, 640:] = r
            cv2.putText(comb, f"Phase 5 Multi-Scenario Comparison | {vid_id} F{fidx:04d} | Left: conf=0.10 vs Right: conf=0.15 (D4+B4d+S4a)",
                        (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 1, cv2.LINE_AA)
            wcmp.write(comb)
            total_written += 1

    w10.release()
    w15.release()
    wcmp.release()
    print(f"VIDEOS WRITTEN ({total_written} frames per stream).")


def build_diagnostic_galleries(manifest_by_id, det10, det15, trk10, cls10):
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. contact_sheet.jpg: Representative annotated frames across V1..V7 + Ref baseline note
    tiles = []
    reps = [
        ("V1_urban_gantry", 150), ("V2_highway_street_60fps", 180), ("V3_dense_auto_junction", 152),
        ("V4_portrait_highway", 190), ("V5_portrait_dense_market", 106), ("V6_indian_street_closeup", 36),
        ("V7_overhead_sparse_road", 214), ("V1_urban_gantry", 450),
    ]
    for vid_id, fidx in reps:
        im = cv2.imread(str(Path(manifest_by_id[vid_id]["frames_dir"]) / f"frame_{fidx:04d}.bmp"))
        fr = trk10["videos"][vid_id]["frames_tracking"][fidx]
        c = draw_tracked_frame(im, fr, vid_id, fidx, "conf=0.10")
        tiles.append(cv2.resize(c, (480, 270), interpolation=cv2.INTER_AREA))
    grid = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, 8, 2)])
    cv2.imwrite(str(DIAG_DIR / "contact_sheet.jpg"), grid)

    # 2. three_wheeler_examples.jpg (Passenger 3W in V1, V3, V5 + Cargo 3W failure in V6 + green LCV false-3W in V4)
    def save_pair_panel(specs, title, out_name):
        p_tiles = []
        for vid_id, fidx, target_tid_or_box, hdr_txt, note_col in specs:
            im = cv2.imread(str(Path(manifest_by_id[vid_id]["frames_dir"]) / f"frame_{fidx:04d}.bmp"))
            ih, iw = im.shape[:2]
            fr = trk10["videos"][vid_id]["frames_tracking"][fidx]
            box_xyxy = None
            if isinstance(target_tid_or_box, int):
                for tr in fr["tracks"]:
                    if tr["track_id"] == target_tid_or_box:
                        box_xyxy = tr["raw_bbox_xyxy"]
                        break
            else:
                box_xyxy = target_tid_or_box
            if box_xyxy is not None:
                x1, y1, x2, y2 = box_xyxy
                pw, ph = max(45.0, (x2 - x1) * 0.75), max(45.0, (y2 - y1) * 0.75)
                cx1, cy1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
                cx2, cy2 = min(iw, int(x2 + pw)), min(ih, int(y2 + ph))
                crop = im[cy1:cy2, cx1:cx2].copy()
                for tr in fr["tracks"]:
                    bx = tr["raw_bbox_xyxy"]
                    if bx[2] > cx1 and bx[0] < cx2 and bx[3] > cy1 and bx[1] < cy2:
                        is_tgt = isinstance(target_tid_or_box, int) and tr["track_id"] == target_tid_or_box
                        col = (0, 255, 255) if is_tgt else (0, 220, 0)
                        cv2.rectangle(crop, (int(bx[0])-cx1, int(bx[1])-cy1), (int(bx[2])-cx1, int(bx[3])-cy1), col, 3 if is_tgt else 1)
                        cv2.putText(crop, f"#{tr['track_id']} S:{CLASS_SHORT.get(tr['s4a_class_name'],tr['s4a_class_name'])} (R:{CLASS_SHORT.get(tr['class_name'],tr['class_name'])})",
                                    (max(2, int(bx[0])-cx1), max(12, int(bx[1])-cy1-2)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)
            else:
                crop = im.copy()
                for tr in fr["tracks"]:
                    bx = tr["raw_bbox_xyxy"]
                    cv2.rectangle(crop, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (0, 255, 0), 1)
            t = np.full((260, 420, 3), 20, dtype=np.uint8)
            sc = min(410 / max(1, crop.shape[1]), 220 / max(1, crop.shape[0]))
            nw, nh = int(crop.shape[1] * sc), int(crop.shape[0] * sc)
            rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            t[34 + (220 - nh)//2 : 34 + (220 - nh)//2 + nh, (420 - nw)//2 : (420 - nw)//2 + nw] = rs
            cv2.putText(t, f"{vid_id[:14]} F{fidx} | {hdr_txt}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, note_col, 1, cv2.LINE_AA)
            cv2.rectangle(t, (0, 0), (419, 259), (65, 65, 65), 1)
            p_tiles.append(t)
        while len(p_tiles) % 2 != 0:
            p_tiles.append(np.full((260, 420, 3), 20, dtype=np.uint8))
        rows = [np.hstack(p_tiles[i:i+2]) for i in range(0, len(p_tiles), 2)]
        can = np.vstack(rows)
        hdr = np.full((34, can.shape[1], 3), 12, dtype=np.uint8)
        cv2.putText(hdr, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(DIAG_DIR / out_name), np.vstack([hdr, can]))

    save_pair_panel([
        ("V3_dense_auto_junction", 152, [310, 315, 490, 465], "V3 Pax Auto Cluster (3W stable)", (0, 255, 0)),
        ("V5_portrait_dense_market", 151, 13, "V5 Blue E-Rickshaw ID13 (S4a=3W)", (0, 255, 0)),
        ("V2_highway_street_60fps", 468, 61, "V2 Yellow Auto ID61 (S4a keeps 3W)", (0, 255, 0)),
        ("V6_indian_street_closeup", 36, 6, "V6 Cargo 3W ID6 -> WRONG Truck!", (80, 100, 255)),
        ("V4_portrait_highway", 235, 217, "V4 Green LCV ID217 -> WRONG 3W!", (80, 100, 255)),
        ("V1_urban_gantry", 150, [450, 360, 540, 480], "V1 Kaali-Peeli Taxi -> WRONG 3W!", (80, 100, 255)),
    ], "Phase 5 Three-Wheeler Examples (Passenger Auto vs Cargo 3W / Green LCV / Taxi Confusion)", "three_wheeler_examples.jpg")

    save_pair_panel([
        ("V2_highway_street_60fps", 180, [360, 260, 505, 495], "V2 Moving 2W Riders (Tracked Clean)", (0, 255, 0)),
        ("V2_highway_street_60fps", 601, 106, "V2 ID106 2W Prior to 15f Drop", (0, 220, 255)),
        ("V4_portrait_highway", 190, [195, 355, 320, 435], "V4 Multi-Lane Commuter 2Ws", (0, 255, 0)),
        ("V5_portrait_dense_market", 106, [70, 740, 285, 960], "V5 Foreground 2W + Bicycle ID8", (0, 255, 0)),
    ], "Phase 5 Two-Wheeler Tracking Examples (V2 60fps Highway, V4 Arterial, V5 Market)", "two_wheeler_examples.jpg")

    save_pair_panel([
        ("V1_urban_gantry", 154, 13, "V1 ID13 LCV (Raw F154=3W -> S4a=LCV)", (0, 255, 0)),
        ("V3_dense_auto_junction", 406, 44, "V3 ID44 Ertiga (Raw=Hatch -> S4a=MUV)", (0, 255, 0)),
        ("V3_dense_auto_junction", 268, 188, "V3 ID188 Auto (S4a Recovers 3W)", (0, 255, 0)),
        ("V1_urban_gantry", 405, 257, "V1 ID257 Taxi (S4a Drifted to 3W)", (80, 100, 255)),
    ], "Phase 5 Classification Flicker Examples (Raw Detector vs S4a Stabilization)", "classification_flicker_examples.jpg")

    # Save track_handoff_audit & zoom panels copied/titled as named deliverables cleanly
    import shutil
    shutil.copy2(str(DIAG_DIR / "track_handoff_audit.jpg"), str(DIAG_DIR / "track_fragmentation_examples.jpg"))

    # Distant vehicle comparison panel (V1 F150 & V4 F190 conf010 vs conf015)
    d_tiles = []
    for vid_id, fidx, roi in [("V1_urban_gantry", 150, (250, 175, 620, 320)), ("V4_portrait_highway", 190, (110, 260, 430, 425))]:
        im = cv2.imread(str(Path(manifest_by_id[vid_id]["frames_dir"]) / f"frame_{fidx:04d}.bmp"))
        for c_lbl, ddoc in [("conf=0.10", det10), ("conf=0.15", det15)]:
            crop = im[roi[1]:roi[3], roi[0]:roi[2]].copy()
            cnt_in_roi = 0
            for d in ddoc["videos"][vid_id]["frames"][fidx]["detections"]:
                bx = d["bbox_xyxy"]
                if bx[2] > roi[0] and bx[0] < roi[2] and bx[3] > roi[1] and bx[1] < roi[3]:
                    cnt_in_roi += 1
                    cv2.rectangle(crop, (int(bx[0]-roi[0]), int(bx[1]-roi[1])), (int(bx[2]-roi[0]), int(bx[3]-roi[1])), (0, 255, 0) if c_lbl=="conf=0.10" else (0, 200, 255), 1)
            rs = cv2.resize(crop, (500, 260), interpolation=cv2.INTER_CUBIC)
            cv2.putText(rs, f"{vid_id[:12]} F{fidx} {c_lbl} (ROI dets={cnt_in_roi})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            d_tiles.append(rs)
    d_can = np.vstack([np.hstack(d_tiles[:2]), np.hstack(d_tiles[2:])])
    cv2.imwrite(str(DIAG_DIR / "distant_vehicle_examples.jpg"), d_can)

    # dense_traffic_examples.jpg (V3 dense auto junction & V5 dense market full annotated side-by-side)
    v3_im = fit_to_canvas(draw_tracked_frame(cv2.imread(str(Path(manifest_by_id["V3_dense_auto_junction"]["frames_dir"]) / "frame_0152.bmp")),
                                             trk10["videos"]["V3_dense_auto_junction"]["frames_tracking"][152], "V3_dense_auto_junction", 152, "conf=0.10"), 640, 360)
    v5_im = fit_to_canvas(draw_tracked_frame(cv2.imread(str(Path(manifest_by_id["V5_portrait_dense_market"]["frames_dir"]) / "frame_0106.bmp")),
                                             trk10["videos"]["V5_portrait_dense_market"]["frames_tracking"][106], "V5_portrait_dense_market", 106, "conf=0.10"), 640, 560)
    v5_pad = np.full((360, 640, 3), 18, dtype=np.uint8)
    v5_s = fit_to_canvas(cv2.imread(str(Path(manifest_by_id["V5_portrait_dense_market"]["frames_dir"]) / "frame_0106.bmp")), 640, 360)
    v5_pad = draw_tracked_frame(cv2.imread(str(Path(manifest_by_id["V5_portrait_dense_market"]["frames_dir"]) / "frame_0106.bmp")),
                                trk10["videos"]["V5_portrait_dense_market"]["frames_tracking"][106], "V5_portrait_dense_market", 106, "conf=0.10")
    v5_fit = cv2.resize(v5_pad, (640, 360), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(DIAG_DIR / "dense_traffic_examples.jpg"), np.hstack([v3_im, v5_fit]))
    print("Diagnostic galleries built cleanly.")


def build_comparison(manifest_by_id):
    p4_cmp = json.loads((PROJ / "evaluation/uvh26/phase4/phase4_comparison.json").read_text())
    det_m = json.loads((RUN_DIR / "reports" / "detection_metrics.json").read_text())
    trk_m = json.loads((RUN_DIR / "tracking" / "tracking_metrics.json").read_text())
    cls10 = json.loads((RUN_DIR / "classification" / "classification_stability_conf010.json").read_text())
    cls15 = json.loads((RUN_DIR / "classification" / "classification_stability_conf015.json").read_text())
    dup_m = json.loads((RUN_DIR / "reports" / "duplicate_suppression_metrics.json").read_text())
    b10 = json.loads((RUN_DIR / "benchmarks" / "gpu_benchmark_conf010.json").read_text())
    b15 = json.loads((RUN_DIR / "benchmarks" / "gpu_benchmark_conf015.json").read_text())
    soak = json.loads((RUN_DIR / "benchmarks" / "gpu_telemetry.json").read_text())
    gt_trk = json.loads((RUN_DIR / "reports" / "track_gt_audit.json").read_text())

    # Assemble clean Phase 5 comparison summary (both conf=0.10 vs conf=0.15 AND Phase 4 vs Phase 5)
    t10_v6 = trk_m["conf010"]["totals_indian_v1_v6"]
    t15_v6 = trk_m["conf015"]["totals_indian_v1_v6"]
    c10_v6 = cls10["totals_indian_v1_v6"]
    c15_v6 = cls15["totals_indian_v1_v6"]
    d10_v6 = dup_m["conf010"]["totals_indian_v1_v6"]
    d15_v6 = dup_m["conf015"]["totals_indian_v1_v6"]

    dm10 = det_m["conf010_d4_exact"]
    dm15 = det_m["conf015_d4_exact"]
    dm10_c = det_m["conf010_d4_coarse"]
    dm15_c = det_m["conf015_d4_coarse"]

    cmp_doc = {
        "evaluation_scope": {
            "indian_heldout_videos": 6,
            "indian_heldout_frames": 2658,
            "all_heldout_videos_incl_control": 7,
            "all_heldout_frames_incl_control": 3035,
            "manual_gt_frames": det_m["gt_summary"]["annotated_frames"],
            "manual_gt_objects": det_m["gt_summary"]["total_objects"],
            "track_gt_audited": gt_trk["audited_tracks_count"],
        },
        "conf010_vs_conf015": {
            "conf010": {
                "raw_detections_v1_v6": d10_v6["original_detections"],
                "after_d4_detections_v1_v6": d10_v6["after_detections"],
                "raw_detections_all_v1_v7": b10["overall_inference_ms"]["count"] and sum(v["total_detections"] for v in b10["per_video"].values()),
                "avg_dets_per_frame_v1_v6": round(d10_v6["original_detections"] / 2658.0, 2),
                "gt_precision_exact": dm10["overall_micro"]["precision"],
                "gt_recall_exact": dm10["overall_micro"]["recall"],
                "gt_f1_exact": dm10["overall_micro"]["f1"],
                "gt_mAP50_exact": dm10["overall_micro"]["mAP50"],
                "gt_precision_coarse": dm10_c["overall_micro"]["precision"],
                "gt_recall_coarse": dm10_c["overall_micro"]["recall"],
                "gt_f1_coarse": dm10_c["overall_micro"]["f1"],
                "gt_mAP50_coarse": dm10_c["overall_micro"]["mAP50"],
                "three_wheeler_recall": dm10["per_class"]["Three-wheeler"]["recall"],
                "two_wheeler_recall": dm10["per_class"]["Two-wheeler"]["recall"],
                "distant_vehicle_recall_any": dm10["distant_vehicles_lt_32sq_iou45"]["any_vehicle_recall"],
                "distant_vehicle_recall_cls": dm10["distant_vehicles_lt_32sq_iou45"]["class_matched_recall"],
                "unique_track_ids_v1_v6": t10_v6["unique_track_ids"],
                "stable_tracks_ge_10f_v1_v6": t10_v6["stable_tracks_ge_10f"],
                "short_tracks_lt_3f_v1_v6": t10_v6["short_tracks_lt_3f"],
                "fragmented_tracks_v1_v6": t10_v6["fragmented_tracks"],
                "total_gap_events_v1_v6": t10_v6["total_gap_events"],
                "handoff_candidates_v1_v6": t10_v6["handoff_candidates"],
                "confirmed_id_switches_visual_sample10": gt_trk["handoff_visual_audit_10"]["counts"]["confirmed_id_switch"],
                "raw_class_switches_v1_v6": c10_v6["raw_class_switches"],
                "stabilized_class_switches_v1_v6": c10_v6["stabilized_class_switches"],
                "audited_track_frame_acc_before_s4a_exact": gt_trk["frame_accuracy_before_s4a_exact_pct"],
                "audited_track_frame_acc_after_s4a_exact": gt_trk["frame_accuracy_after_s4a_exact_pct"],
                "remaining_duplicate_pairs_v1_v6": d10_v6["overlap_pairs_after"],
                "gpu_infer_mean_ms": b10["overall_inference_ms"]["mean"],
                "gpu_infer_median_ms": b10["overall_inference_ms"]["median"],
                "gpu_infer_p95_ms": b10["overall_inference_ms"]["p95"],
                "gpu_infer_max_ms": b10["overall_inference_ms"]["max"],
                "pipeline_fps_excl_disk": b10["cumulative_effective_pipeline_fps_excl_disk"],
                "wall_fps_incl_disk": b10["cumulative_effective_wall_fps"],
                "other_gpu_contention_pct": b10["typeperf"]["summary"]["other_gpu_sum_pct_mean"],
            },
            "conf015": {
                "raw_detections_v1_v6": d15_v6["original_detections"],
                "after_d4_detections_v1_v6": d15_v6["after_detections"],
                "raw_detections_all_v1_v7": sum(v["total_detections"] for v in b15["per_video"].values()),
                "avg_dets_per_frame_v1_v6": round(d15_v6["original_detections"] / 2658.0, 2),
                "gt_precision_exact": dm15["overall_micro"]["precision"],
                "gt_recall_exact": dm15["overall_micro"]["recall"],
                "gt_f1_exact": dm15["overall_micro"]["f1"],
                "gt_mAP50_exact": dm15["overall_micro"]["mAP50"],
                "gt_precision_coarse": dm15_c["overall_micro"]["precision"],
                "gt_recall_coarse": dm15_c["overall_micro"]["recall"],
                "gt_f1_coarse": dm15_c["overall_micro"]["f1"],
                "gt_mAP50_coarse": dm15_c["overall_micro"]["mAP50"],
                "three_wheeler_recall": dm15["per_class"]["Three-wheeler"]["recall"],
                "two_wheeler_recall": dm15["per_class"]["Two-wheeler"]["recall"],
                "distant_vehicle_recall_any": dm15["distant_vehicles_lt_32sq_iou45"]["any_vehicle_recall"],
                "distant_vehicle_recall_cls": dm15["distant_vehicles_lt_32sq_iou45"]["class_matched_recall"],
                "unique_track_ids_v1_v6": t15_v6["unique_track_ids"],
                "stable_tracks_ge_10f_v1_v6": t15_v6["stable_tracks_ge_10f"],
                "short_tracks_lt_3f_v1_v6": t15_v6["short_tracks_lt_3f"],
                "fragmented_tracks_v1_v6": t15_v6["fragmented_tracks"],
                "total_gap_events_v1_v6": t15_v6["total_gap_events"],
                "handoff_candidates_v1_v6": t15_v6["handoff_candidates"],
                "raw_class_switches_v1_v6": c15_v6["raw_class_switches"],
                "stabilized_class_switches_v1_v6": c15_v6["stabilized_class_switches"],
                "remaining_duplicate_pairs_v1_v6": d15_v6["overlap_pairs_after"],
                "gpu_infer_mean_ms": b15["overall_inference_ms"]["mean"],
                "gpu_infer_median_ms": b15["overall_inference_ms"]["median"],
                "gpu_infer_p95_ms": b15["overall_inference_ms"]["p95"],
                "gpu_infer_max_ms": b15["overall_inference_ms"]["max"],
                "pipeline_fps_excl_disk": b15["cumulative_effective_pipeline_fps_excl_disk"],
                "wall_fps_incl_disk": b15["cumulative_effective_wall_fps"],
                "other_gpu_contention_pct": b15["typeperf"]["summary"]["other_gpu_sum_pct_mean"],
            },
        },
        "phase4_vs_phase5_summary": {
            "phase4_reference_c010_d4_b4d_s4a": p4_cmp["phase4_combined_conf010_D4_B4d_S4a"],
            "phase4_g4_gpu_c015": {
                "mean_ms": p4_cmp["phase4_combined_conf015_D4_B4e_S4a_plus_G4_GPU"]["g4_direct_ov_gpu0_mean_ms"],
                "median_ms": p4_cmp["phase4_combined_conf015_D4_B4e_S4a_plus_G4_GPU"]["g4_direct_ov_gpu0_median_ms"],
                "p95_ms": p4_cmp["phase4_combined_conf015_D4_B4e_S4a_plus_G4_GPU"]["g4_direct_ov_gpu0_p95_ms"],
                "max_ms": p4_cmp["phase4_combined_conf015_D4_B4e_S4a_plus_G4_GPU"]["g4_direct_ov_gpu0_max_ms"],
                "fps": p4_cmp["phase4_combined_conf015_D4_B4e_S4a_plus_G4_GPU"]["g4_direct_ov_fps"],
            },
            "phase5_soak_300s_c010": {
                "frames": soak["total_frames_inferred"],
                "elapsed_s": soak["elapsed_seconds"],
                "infer_ms": soak["overall_inference_ms"],
                "pipeline_fps_excl_disk": soak["effective_pipeline_fps_excl_disk"],
                "wall_fps_incl_disk": soak["effective_wall_fps_incl_disk"],
                "spikes_gt_100ms": soak["spikes_gt_100ms"],
                "spikes_gt_150ms": soak["spikes_gt_150ms"],
                "other_gpu_pct": soak["typeperf"]["summary"]["other_gpu_sum_pct_mean"],
                "avail_ram_min_mb": soak["typeperf"]["summary"]["avail_ram_min_mb"],
            },
        },
    }
    (RUN_DIR / "reports" / "phase5_comparison.json").write_text(json.dumps(cmp_doc, indent=2), encoding="utf-8")

    # Render phase5_comparison.jpg dashboard visually using matplotlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=120)
    fig.patch.set_facecolor("#121212")
    for ax in axes.flat:
        ax.set_facecolor("#1c1c1c")
        ax.tick_params(colors="white", labelsize=9)
        ax.title.set_color("white")
        for sp in ax.spines.values():
            sp.set_color("#555555")

    # Panel 1: Detection GT recall/precision/F1 comparison (c010 vs c015)
    labels = ["Exact P", "Exact R", "Exact F1", "3W Rec", "2W Rec", "Dist Rec(any)", "Coarse F1"]
    v10 = [dm10["overall_micro"]["precision"], dm10["overall_micro"]["recall"], dm10["overall_micro"]["f1"],
           dm10["per_class"]["Three-wheeler"]["recall"], dm10["per_class"]["Two-wheeler"]["recall"],
           dm10["distant_vehicles_lt_32sq_iou45"]["any_vehicle_recall"], dm10_c["overall_micro"]["f1"]]
    v15 = [dm15["overall_micro"]["precision"], dm15["overall_micro"]["recall"], dm15["overall_micro"]["f1"],
           dm15["per_class"]["Three-wheeler"]["recall"], dm15["per_class"]["Two-wheeler"]["recall"],
           dm15["distant_vehicles_lt_32sq_iou45"]["any_vehicle_recall"], dm15_c["overall_micro"]["f1"]]
    x = np.arange(len(labels))
    axes[0, 0].bar(x - 0.18, [z * 100 for z in v10], 0.35, label="conf=0.10", color="#00d4aa")
    axes[0, 0].bar(x + 0.18, [z * 100 for z in v15], 0.35, label="conf=0.15", color="#ffaa00")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0, 0].set_ylim(0, 108); axes[0, 0].set_ylabel("%", color="white")
    axes[0, 0].set_title("10-Frame Manual GT Accuracy (314 Vehicles)")
    axes[0, 0].legend(facecolor="#252525", labelcolor="white", fontsize=8)

    # Panel 2: S4a Class Switch Reduction & Track Frag V1..V6
    cats = ["Frag Tracks", "Gap Events (/10)", "S4a Sw (Raw/20)", "S4a Sw (Final/20)"]
    t10s = [t10_v6["fragmented_tracks"], t10_v6["total_gap_events"]/10.0, c10_v6["raw_class_switches"]/20.0, c10_v6["stabilized_class_switches"]/20.0]
    t15s = [t15_v6["fragmented_tracks"], t15_v6["total_gap_events"]/10.0, c15_v6["raw_class_switches"]/20.0, c15_v6["stabilized_class_switches"]/20.0]
    x2 = np.arange(len(cats))
    axes[0, 1].bar(x2 - 0.18, t10s, 0.35, label="conf=0.10", color="#00d4aa")
    axes[0, 1].bar(x2 + 0.18, t15s, 0.35, label="conf=0.15", color="#ffaa00")
    axes[0, 1].set_xticks(x2); axes[0, 1].set_xticklabels(cats, rotation=15, ha="right")
    axes[0, 1].set_title("Tracking Fragmentation & S4a Flicker Reduction (V1-V6)")
    axes[0, 1].legend(facecolor="#252525", labelcolor="white", fontsize=8)

    # Panel 3: GPU Latency Profile (Phase 4 G4 vs Phase 5 c010, c015, 305s Soak)
    runs = ["P4 G4\n(293f)", "P5 c010\n(3035f)", "P5 c015*\n(3035f)", f"P5 Soak\n({soak['total_frames_inferred']}f)"]
    means = [26.95, b10["overall_inference_ms"]["mean"], b15["overall_inference_ms"]["mean"], soak["overall_inference_ms"]["mean"]]
    p95s = [37.24, b10["overall_inference_ms"]["p95"], b15["overall_inference_ms"]["p95"], soak["overall_inference_ms"]["p95"]]
    x3 = np.arange(len(runs))
    axes[1, 0].bar(x3 - 0.18, means, 0.35, label="Mean Inf ms", color="#4db8ff")
    axes[1, 0].bar(x3 + 0.18, p95s, 0.35, label="P95 Inf ms", color="#ff6b6b")
    axes[1, 0].set_xticks(x3); axes[1, 0].set_xticklabels(runs)
    axes[1, 0].set_ylabel("ms", color="white")
    axes[1, 0].set_title("Intel UHD GPU.0 FP16 Inference Latency (*c015: 29.9% OtherGPU & 493MB RAM)")
    axes[1, 0].legend(facecolor="#252525", labelcolor="white", fontsize=8)

    # Panel 4: Sustained 5-Minute Soak Minute-by-Minute Mean & P95 + OtherGPU
    mins = sorted(soak["minute_by_minute"].keys())
    m_lbls = [f"M{i+1}" for i in range(len(mins))]
    m_mean = [soak["minute_by_minute"][k]["inference_ms"]["mean"] for k in mins]
    m_p95 = [soak["minute_by_minute"][k]["inference_ms"]["p95"] for k in mins]
    m_fps = [soak["minute_by_minute"][k]["pipeline_fps_excl_disk"] for k in mins]
    x4 = np.arange(len(mins))
    axes[1, 1].plot(x4, m_mean, marker="o", color="#00d4aa", label="Mean GPU Inf (ms)")
    axes[1, 1].plot(x4, m_p95, marker="s", color="#ffaa00", label="P95 GPU Inf (ms)")
    axes[1, 1].plot(x4, m_fps, marker="^", color="#4db8ff", label="Pipeline FPS (excl disk)")
    axes[1, 1].set_xticks(x4); axes[1, 1].set_xticklabels(m_lbls)
    axes[1, 1].set_title(f"5-Minute Sustained Soak Stability ({soak['elapsed_seconds']}s, {soak['total_frames_inferred']}f)")
    axes[1, 1].legend(facecolor="#252525", labelcolor="white", fontsize=8)

    plt.tight_layout()
    fig.savefig(str(DIAG_DIR / "phase5_comparison.jpg"), dpi=120)
    plt.close(fig)
    print("phase5_comparison.json and phase5_comparison.jpg generated cleanly.")


def main():
    import sys
    galleries_only = "--galleries-only" in sys.argv
    manifest = json.loads((RUN_DIR / "datasets" / "phase5_dataset_manifest.json").read_text())
    mby = {v["video_id"]: v for v in manifest["videos"]}
    det10 = json.loads((RUN_DIR / "detections" / "detections_conf010.json").read_text())
    det15 = json.loads((RUN_DIR / "detections" / "detections_conf015.json").read_text())
    trk10 = json.loads((RUN_DIR / "tracking" / "tracking_conf010.json").read_text())
    trk15 = json.loads((RUN_DIR / "tracking" / "tracking_conf015.json").read_text())
    cls10 = json.loads((RUN_DIR / "classification" / "classification_stability_conf010.json").read_text())

    if not galleries_only:
        build_videos(mby, trk10, trk15)
        build_comparison(mby)
    build_diagnostic_galleries(mby, det10, det15, trk10, cls10)


if __name__ == "__main__":
    main()
