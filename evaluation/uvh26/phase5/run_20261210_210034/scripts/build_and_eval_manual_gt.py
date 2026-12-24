import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"

COARSE_MAP = {
    "Hatchback": "4W_Car",
    "Sedan": "4W_Car",
    "SUV": "4W_Car",
    "MUV": "4W_Car",
    "Van": "4W_Car",
    "Bus": "Heavy_Commercial",
    "Truck": "Heavy_Commercial",
    "LCV": "Heavy_Commercial",
    "Mini-bus": "Heavy_Commercial",
    "tempo-traveller": "Heavy_Commercial",
    "Three-wheeler": "Three-wheeler",
    "Two-wheeler": "Two-wheeler",
    "bicycle": "Two-wheeler",
    "Others": "Others",
}


def get_gt_spec(cands):
    """Build 100% visually audited GT annotations for 10 stratified held-out frames."""
    gt_frames = {}

    def pick(key, keep_dict, extra_boxes):
        dets = {d["index"]: d for d in cands[key]}
        boxes = []
        for idx, cls_name in keep_dict.items():
            d = dets[idx]
            src = "tp_verified" if cls_name == d["class_name"] else "tp_class_fixed"
            boxes.append({"class_name": cls_name, "bbox_xyxy": d["bbox_xyxy"], "source": src})
        for cls_name, bx in extra_boxes:
            boxes.append({"class_name": cls_name, "bbox_xyxy": [float(v) for v in bx], "source": "manual_fn_or_tight"})
        for b in boxes:
            x1, y1, x2, y2 = b["bbox_xyxy"]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            b["area_px2"] = round(area, 1)
            b["distance_bin"] = "distant" if area < 32.0 * 32.0 else ("mid" if area < 80.0 * 80.0 else "near")
        gt_frames[key] = boxes

    # 1. V1_urban_gantry__F150 (drop #29 giant Truck dup, #38 Bus gate FP, #39 pedestrian 2W FP, #43 2W dup)
    pick(
        "V1_urban_gantry__F150",
        {
            0: "Bus", 1: "Sedan", 2: "Bus", 3: "Two-wheeler", 4: "Two-wheeler", 5: "Two-wheeler",
            6: "Two-wheeler", 7: "Two-wheeler", 8: "Two-wheeler", 9: "Two-wheeler", 10: "Two-wheeler",
            11: "Sedan", 12: "Hatchback", 13: "Hatchback", 14: "Two-wheeler", 15: "MUV",
            16: "Truck", 17: "Hatchback", 18: "LCV", 19: "Bus", 20: "Sedan", 21: "MUV",
            22: "Three-wheeler", 23: "Hatchback", 24: "SUV", 25: "Hatchback", 26: "Two-wheeler",
            27: "Hatchback",  # black-yellow Kaali-Peeli taxi
            28: "Truck",      # blue-cab container truck
            30: "LCV", 31: "Two-wheeler", 32: "Bus", 33: "Truck", 34: "Three-wheeler",
            35: "Three-wheeler", 36: "Bus", 37: "Three-wheeler", 40: "Three-wheeler",
            41: "Hatchback", 42: "Two-wheeler", 44: "Three-wheeler",
        },
        [
            ("Hatchback", [825, 450, 960, 540]),   # bottom-right dark hatchback corner
            ("Sedan", [745, 360, 810, 415]),       # black-yellow taxi under gantry behind #16
            ("Truck", [325, 212, 362, 246]),       # white/orange mixer truck upper-left lane
            ("Hatchback", [375, 198, 396, 216]),   # distant left lane white car
            ("Hatchback", [385, 178, 405, 196]),   # distant left lane car
            ("Bus", [300, 198, 324, 216]),         # distant orange/red bus top-left
            ("Hatchback", [454, 196, 476, 214]),   # distant right-lane car
            ("Hatchback", [448, 218, 470, 240]),   # distant right-lane white car
            ("Hatchback", [478, 202, 502, 222]),   # distant right-lane red/dark car
            ("Hatchback", [495, 216, 518, 236]),   # distant right-lane car
            ("Hatchback", [668, 240, 696, 266]),   # dark car left of #12 taxi
        ],
    )

    # 2. V1_urban_gantry__F450 (drop #12 ped 2W, #27 ped 2W, #39 giant Truck sky hallucination, #41 LCV dup of #16, #45 2W dup of #26)
    pick(
        "V1_urban_gantry__F450",
        {
            0: "Sedan", 1: "Bus", 2: "Two-wheeler", 3: "Two-wheeler", 4: "Two-wheeler", 5: "LCV",
            6: "Two-wheeler", 7: "Two-wheeler", 8: "Hatchback", 9: "Hatchback", 10: "Two-wheeler",
            11: "Hatchback", 13: "Two-wheeler", 14: "Sedan", 15: "Hatchback", 16: "LCV",
            17: "Two-wheeler", 18: "Two-wheeler", 19: "MUV", 20: "Hatchback", 21: "Truck",
            22: "Hatchback", 23: "Hatchback", 24: "Hatchback", 25: "Hatchback", 26: "Two-wheeler",
            28: "Hatchback", 29: "Hatchback", 30: "Hatchback", 31: "Hatchback",
            32: "Hatchback",  # black-yellow Kaali-Peeli
            33: "Hatchback", 34: "SUV", 35: "Two-wheeler", 36: "LCV", 37: "Hatchback",
            38: "Two-wheeler",
            40: "Hatchback",  # black-yellow Kaali-Peeli (pred MUV)
            42: "Three-wheeler", 43: "Hatchback", 44: "Hatchback",
            46: "Bus", 47: "Hatchback", 48: "Hatchback", 49: "Three-wheeler", 50: "Hatchback",
        },
        [
            ("Hatchback", [310, 236, 336, 253]),   # distant left-lane white car
            ("Hatchback", [335, 224, 358, 238]),   # distant left-lane car
            ("Hatchback", [356, 222, 376, 236]),   # distant left-lane car
            ("Hatchback", [378, 206, 400, 222]),   # distant left-lane car
            ("Hatchback", [398, 225, 422, 245]),   # distant left-lane car
            ("Hatchback", [450, 205, 475, 225]),   # distant right-lane car
            ("Sedan", [480, 212, 504, 230]),       # distant right-lane car
            ("Hatchback", [528, 214, 558, 234]),   # distant right-lane car
            ("Sedan", [175, 345, 220, 390]),       # white car partially behind #5 LCV
        ],
    )

    # 3. V2_highway_street_60fps__F180 (drop #4 2W dup, #5 giant Truck FP on 2W, #7 3W saree FP)
    pick(
        "V2_highway_street_60fps__F180",
        {
            0: "Two-wheeler", 1: "Two-wheeler", 2: "Two-wheeler", 3: "MUV", 6: "Two-wheeler",
        },
        [
            ("Two-wheeler", [0, 292, 165, 539]),   # tight foreground scooter with 2 riders
            ("Sedan", [660, 292, 708, 355]),       # dark car behind Ertiga
            ("Truck", [762, 260, 818, 352]),       # yellow cargo truck in distance
            ("Hatchback", [712, 300, 742, 336]),   # distant car
        ],
    )

    # 4. V2_highway_street_60fps__F560 (drop #2 giant SUV dup on Santro)
    pick(
        "V2_highway_street_60fps__F560",
        {
            0: "Two-wheeler", 1: "Two-wheeler",
            3: "Hatchback",   # white Santro predicted SUV
            4: "Hatchback", 5: "Two-wheeler", 6: "Two-wheeler", 7: "LCV",
            8: "Two-wheeler", # right-edge passing scooter predicted LCV
        },
        [
            ("Two-wheeler", [195, 325, 222, 370]), # black bike partially occluded left of Santro
            ("Hatchback", [674, 315, 706, 352]),   # distant white hatchback right of WagonR
        ],
    )

    # 5. V3_dense_auto_junction__F152 (drop #48 dup of #31, #49 dup of #36, #56 2W dup of #33)
    k_v3_152 = {d["index"]: d["class_name"] for d in cands["V3_dense_auto_junction__F152"] if d["index"] not in (48, 49, 56)}
    k_v3_152[28] = "Van"
    k_v3_152[45] = "MUV"
    k_v3_152[50] = "SUV"
    pick(
        "V3_dense_auto_junction__F152",
        k_v3_152,
        [
            ("Three-wheeler", [625, 92, 668, 134]),  # right curb auto
            ("Three-wheeler", [605, 5, 650, 48]),    # top-right auto
            ("Three-wheeler", [580, 38, 616, 76]),   # upper center-right auto
            ("Three-wheeler", [578, 88, 608, 128]),  # right auto
            ("Hatchback", [242, 42, 272, 74]),       # dark car parked upper-left bridge lane
            ("Van", [905, 15, 960, 62]),             # white van parked top-right corner
        ],
    )

    # 6. V3_dense_auto_junction__F456 (drop #42 2W dup of #32, #43 Hatch gap overlap, #46 3W dup of #14)
    k_v3_456 = {d["index"]: d["class_name"] for d in cands["V3_dense_auto_junction__F456"] if d["index"] not in (42, 43, 46)}
    k_v3_456[38] = "MUV"
    k_v3_456[44] = "SUV"
    pick(
        "V3_dense_auto_junction__F456",
        k_v3_456,
        [
            ("Three-wheeler", [195, 108, 228, 138]), # left overpass auto
            ("Hatchback", [242, 42, 272, 74]),       # parked dark car left
            ("Three-wheeler", [602, 5, 646, 48]),    # upper-right auto
            ("Three-wheeler", [578, 38, 616, 76]),   # upper auto
            ("Three-wheeler", [578, 88, 608, 128]),  # upper auto
            ("Three-wheeler", [650, 92, 686, 136]),  # right parked auto next to #48
            ("Van", [885, 22, 960, 72]),             # parked white van top-right
        ],
    )

    # 7. V4_portrait_highway__F190 (drop #16 ped FP 2W)
    k_v4 = {d["index"]: d["class_name"] for d in cands["V4_portrait_highway__F190"] if d["index"] != 16}
    k_v4[1] = "Truck"
    k_v4[3] = "Bus"
    k_v4[19] = "Truck"
    k_v4[23] = "Hatchback"
    pick(
        "V4_portrait_highway__F190",
        k_v4,
        [
            ("Hatchback", [158, 336, 180, 358]),
            ("LCV", [174, 326, 198, 346]),
            ("Three-wheeler", [206, 306, 224, 325]),
            ("Hatchback", [215, 328, 240, 348]),
            ("Hatchback", [232, 314, 256, 336]),
            ("Sedan", [244, 332, 266, 352]),
            ("Hatchback", [270, 308, 292, 328]),
            ("Hatchback", [294, 312, 316, 336]),
            ("Hatchback", [318, 322, 342, 346]),
            ("Hatchback", [335, 338, 362, 360]),
            ("Hatchback", [355, 328, 380, 352]),
            ("Hatchback", [358, 342, 384, 366]),
        ],
    )

    # 8. V5_portrait_dense_market__F106 (drop #14 ped 2W, #15 ped 2W, #21 dup of #19, #22 dup of #17)
    k_v5 = {d["index"]: d["class_name"] for d in cands["V5_portrait_dense_market__F106"] if d["index"] not in (14, 15, 16, 21, 22)}
    k_v5[12] = "SUV"
    k_v5[18] = "MUV"
    pick(
        "V5_portrait_dense_market__F106",
        k_v5,
        [
            ("Three-wheeler", [352, 542, 428, 705]), # blue e-rickshaw mislabeled #16 2W on F106
            ("Three-wheeler", [145, 318, 196, 405]), # yellow/cream auto behind fence
            ("Three-wheeler", [445, 222, 508, 295]), # upper right blue auto
            ("Three-wheeler", [468, 275, 540, 352]), # upper right blue auto
            ("Hatchback", [375, 228, 432, 285]),     # upper lane white car
            ("Two-wheeler", [175, 250, 215, 310]),   # parked bike
            ("Two-wheeler", [195, 222, 232, 280]),   # parked bike
            ("Two-wheeler", [215, 235, 255, 298]),   # parked bike
        ],
    )

    # 9. V6_indian_street_closeup__F36 (5 actual vehicles; drop giant cross-vehicle boxes)
    pick(
        "V6_indian_street_closeup__F36",
        {
            0: "Hatchback",
            3: "Hatchback",
            4: "MUV",
            7: "Sedan",
        },
        [
            ("Three-wheeler", [115, 0, 505, 315]),   # black Cargo Three-wheeler (mislabeled Truck #1/#5)
        ],
    )

    # 10. V7_overhead_sparse_road__F214 (2 actual cars; drop giant #0 halo)
    pick(
        "V7_overhead_sparse_road__F214",
        {
            1: "Sedan",
        },
        [
            ("Hatchback", [12, 165, 205, 432]),     # tight box on silver hatchback bottom-left
        ],
    )

    return gt_frames


def compute_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ba - inter + 1e-9)


def compute_ap(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detector(gt_frames, pred_doc, mode="exact", use_d4=False):
    from run_phase5_postproc_track_class import d4_filter_frame, apply_temporal_orphan_filter

    # Gather predictions for each annotated frame
    preds_by_frame = {}
    for key in gt_frames:
        vid_id, fstr = key.split("__F")
        fidx = int(fstr)
        vframes = pred_doc["videos"][vid_id]["frames"]
        if not use_d4:
            dets = vframes[fidx]["detections"]
        else:
            # Run D4 cleanly around fidx (t-1, t, t+1 needed for temporal orphan filter)
            idxs = [i for i in (fidx - 1, fidx, fidx + 1) if 0 <= i < len(vframes)]
            kf = [d4_filter_frame(vframes[i]["detections"])[0] for i in idxs]
            kf2, _ = apply_temporal_orphan_filter(kf)
            dets = kf2[idxs.index(fidx)]
        preds_by_frame[key] = dets

    def map_cls(c):
        return c if mode == "exact" else COARSE_MAP.get(c, "Others")

    # Collect per-class GTs and sorted predictions across all 10 frames
    all_classes = sorted({map_cls(b["class_name"]) for bs in gt_frames.values() for b in bs})
    gt_by_cls_frame = defaultdict(list)
    pred_by_cls = defaultdict(list)
    distant_gts = []

    for key, bs in gt_frames.items():
        for gi, b in enumerate(bs):
            c = map_cls(b["class_name"])
            gt_by_cls_frame[(c, key)].append({"bbox": b["bbox_xyxy"], "gi": gi, "bin": b["distance_bin"], "orig_cls": b["class_name"]})
            if b["distance_bin"] == "distant":
                distant_gts.append((key, b))
        for d in preds_by_frame[key]:
            c = map_cls(d["class_name"])
            pred_by_cls[c].append((d["confidence"], key, d["bbox_xyxy"]))

    # Compute P/R/F1 at IoU=0.50 AND mAP50 / mAP50-95
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    per_class = {}
    total_tp50, total_fp50, total_fn50 = 0, 0, 0
    aps_50, aps_5095 = [], []

    for c in all_classes:
        preds_c = sorted(pred_by_cls[c], key=lambda x: -x[0])
        n_gt = sum(len(gt_by_cls_frame[(c, k)]) for k in gt_frames)
        ap_per_th = []
        tp_c50, fp_c50 = 0, 0

        for th in iou_thresholds:
            matched = {k: set() for k in gt_frames}
            tps = np.zeros(len(preds_c), dtype=np.float64)
            fps = np.zeros(len(preds_c), dtype=np.float64)
            for pi, (conf, k, pbox) in enumerate(preds_c):
                best_iou, best_gi = 0.0, -1
                for gi, gb in enumerate(gt_by_cls_frame[(c, k)]):
                    if gi in matched[k]:
                        continue
                    v = compute_iou(pbox, gb["bbox"])
                    if v > best_iou:
                        best_iou, best_gi = v, gi
                if best_iou >= th and best_gi >= 0:
                    tps[pi] = 1.0
                    matched[k].add(best_gi)
                else:
                    fps[pi] = 1.0
            if th == 0.50:
                tp_c50 = int(tps.sum())
                fp_c50 = int(fps.sum())
            if n_gt > 0 and len(preds_c) > 0:
                tp_cum = np.cumsum(tps)
                fp_cum = np.cumsum(fps)
                rec = tp_cum / n_gt
                prec = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
                ap_per_th.append(compute_ap(rec, prec))
            else:
                ap_per_th.append(0.0)

        fn_c50 = n_gt - tp_c50
        p = tp_c50 / max(1, tp_c50 + fp_c50)
        r = tp_c50 / max(1, n_gt)
        f1 = 2 * p * r / max(1e-9, p + r) if (p + r) > 0 else 0.0
        total_tp50 += tp_c50
        total_fp50 += fp_c50
        total_fn50 += fn_c50
        aps_50.append(ap_per_th[0])
        aps_5095.append(float(np.mean(ap_per_th)))
        per_class[c] = {
            "gt_count": n_gt, "pred_count": len(preds_c),
            "tp_50": tp_c50, "fp_50": fp_c50, "fn_50": fn_c50,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "ap50": round(ap_per_th[0], 4), "ap50_95": round(float(np.mean(ap_per_th)), 4),
        }

    # Distant vehicle recall (IoU>=0.50 against any valid class OR matching exact/coarse)
    dist_hit_cls = 0
    dist_hit_any = 0
    for key, b in distant_gts:
        c = map_cls(b["class_name"])
        if any(compute_iou(b["bbox_xyxy"], d["bbox_xyxy"]) >= 0.45 and map_cls(d["class_name"]) == c for d in preds_by_frame[key]):
            dist_hit_cls += 1
        if any(compute_iou(b["bbox_xyxy"], d["bbox_xyxy"]) >= 0.45 for d in preds_by_frame[key]):
            dist_hit_any += 1

    # Class-agnostic vehicle localization recall/precision at IoU>=0.50
    loc_tp, loc_fp, loc_gt = 0, 0, 0
    for key, bs in gt_frames.items():
        loc_gt += len(bs)
        matched = set()
        for d in sorted(preds_by_frame[key], key=lambda x: -x["confidence"]):
            best_i, best_g = 0.0, -1
            for gi, gb in enumerate(bs):
                if gi in matched:
                    continue
                v = compute_iou(d["bbox_xyxy"], gb["bbox_xyxy"])
                if v > best_i:
                    best_i, best_g = v, gi
            if best_i >= 0.50 and best_g >= 0:
                loc_tp += 1
                matched.add(best_g)
            else:
                loc_fp += 1

    ov_p = total_tp50 / max(1, total_tp50 + total_fp50)
    ov_r = total_tp50 / max(1, total_tp50 + total_fn50)
    ov_f1 = 2 * ov_p * ov_r / max(1e-9, ov_p + ov_r) if (ov_p + ov_r) > 0 else 0.0

    return {
        "mode": mode,
        "use_d4": use_d4,
        "annotated_frames": len(gt_frames),
        "total_gt_objects": total_tp50 + total_fn50,
        "overall_micro": {
            "tp": total_tp50, "fp": total_fp50, "fn": total_fn50,
            "precision": round(ov_p, 4), "recall": round(ov_r, 4), "f1": round(ov_f1, 4),
            "mAP50": round(float(np.mean(aps_50)), 4),
            "mAP50_95": round(float(np.mean(aps_5095)), 4),
        },
        "class_agnostic_localization_iou50": {
            "tp": loc_tp, "fp": loc_fp, "fn": loc_gt - loc_tp,
            "precision": round(loc_tp / max(1, loc_tp + loc_fp), 4),
            "recall": round(loc_tp / max(1, loc_gt), 4),
        },
        "distant_vehicles_lt_32sq_iou45": {
            "total_distant_gt": len(distant_gts),
            "class_matched_recalled": dist_hit_cls,
            "class_matched_recall": round(dist_hit_cls / max(1, len(distant_gts)), 4),
            "any_vehicle_localized": dist_hit_any,
            "any_vehicle_recall": round(dist_hit_any / max(1, len(distant_gts)), 4),
        },
        "per_class": per_class,
    }


def render_verified_gt(gt_frames, manifest_by_id):
    tiles = []
    for key, bs in gt_frames.items():
        vid_id, fstr = key.split("__F")
        fidx = int(fstr)
        im = cv2.imread(str(Path(manifest_by_id[vid_id]["frames_dir"]) / f"frame_{fidx:04d}.bmp")).copy()
        for b in bs:
            x1, y1, x2, y2 = [int(round(v)) for v in b["bbox_xyxy"]]
            col = (0, 255, 0) if b["source"] == "tp_verified" else ((255, 180, 0) if b["source"] == "tp_class_fixed" else (255, 0, 255))
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
            cv2.putText(im, b["class_name"][:6], (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1)
        # Fit into 480x270 cell
        sc = min(480 / im.shape[1], 270 / im.shape[0])
        nw, nh = int(im.shape[1] * sc), int(im.shape[0] * sc)
        cell = np.zeros((270, 480, 3), dtype=np.uint8)
        cell[(270 - nh)//2:(270 - nh)//2 + nh, (480 - nw)//2:(480 - nw)//2 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        cv2.putText(cell, f"{vid_id[:14]} F{fidx} (GT={len(bs)})", (6, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cell)
    grid = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(RUN_DIR / "diagnostic_images" / "manual_gt_verified_grid.jpg"), grid)


def main():
    import sys
    sys.path.insert(0, str(RUN_DIR / "scripts"))
    cands = json.loads((RUN_DIR / "datasets" / "annotations" / "gt_audit_candidates.json").read_text())
    manifest = json.loads((RUN_DIR / "datasets" / "phase5_dataset_manifest.json").read_text())
    mby = {v["video_id"]: v for v in manifest["videos"]}

    gt_frames = get_gt_spec(cands)
    gt_summary_cls = Counter(b["class_name"] for bs in gt_frames.values() for b in bs)
    gt_payload = {
        "iou_matching_threshold": 0.50,
        "annotated_frames_count": len(gt_frames),
        "total_annotated_objects": sum(len(bs) for bs in gt_frames.values()),
        "per_class_gt_counts": dict(gt_summary_cls),
        "frames": gt_frames,
    }
    (RUN_DIR / "datasets" / "annotations" / "manual_gt_annotations.json").write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    render_verified_gt(gt_frames, mby)

    det10 = json.loads((RUN_DIR / "detections" / "detections_conf010.json").read_text())
    det15 = json.loads((RUN_DIR / "detections" / "detections_conf015.json").read_text())

    out = {
        "gt_summary": {
            "annotated_frames": len(gt_frames),
            "total_objects": gt_payload["total_annotated_objects"],
            "per_class_counts": dict(gt_summary_cls),
        },
        "conf010_raw_exact": evaluate_detector(gt_frames, det10, "exact", False),
        "conf010_d4_exact": evaluate_detector(gt_frames, det10, "exact", True),
        "conf015_raw_exact": evaluate_detector(gt_frames, det15, "exact", False),
        "conf015_d4_exact": evaluate_detector(gt_frames, det15, "exact", True),
        "conf010_d4_coarse": evaluate_detector(gt_frames, det10, "coarse", True),
        "conf015_d4_coarse": evaluate_detector(gt_frames, det15, "coarse", True),
    }
    (RUN_DIR / "reports" / "detection_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k in ("conf010_raw_exact", "conf010_d4_exact", "conf015_raw_exact", "conf015_d4_exact", "conf010_d4_coarse", "conf015_d4_coarse"):
        m = out[k]["overall_micro"]
        d = out[k]["distant_vehicles_lt_32sq_iou45"]
        loc = out[k]["class_agnostic_localization_iou50"]
        print(f"{k:20s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} mAP50={m['mAP50']:.3f} mAP50-95={m['mAP50_95']:.3f} | Loc R={loc['recall']:.3f} | Dist(any/cls)={d['any_vehicle_recall']:.3f}/{d['class_matched_recall']:.3f}")


if __name__ == "__main__":
    main()
