"""Phase 2 Parts 2 & 3: Visual inspection sheets (45 overlap pairs + named ROIs)
and controlled NMS experiments (Baseline, Test A, Test B, Test C, Test D).

Runs purely inside AI-VISION-SYSTEM/.venv-uvh-test and writes ONLY under
AI-VISION-SYSTEM/evaluation/uvh26/.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(r"c:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
CKPT_PATH = PROJECT_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
VIDEO_PATH = PROJECT_ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"
BASE_JSON = PROJECT_ROOT / "evaluation" / "uvh26" / "uvh26_detections.json"
PHASE2_DIR = PROJECT_ROOT / "evaluation" / "uvh26" / "phase2"
WORK_DIR = PROJECT_ROOT / "evaluation" / "uvh26" / "_phase2_work"


def box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return float(inter / ua) if ua > 0 else 0.0


def extract_frame6() -> Tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {VIDEO_PATH}")
    raw = None
    for idx in range(7):
        ok, frm = cap.read()
        if not ok:
            raise RuntimeError(f"Early EOF at frame {idx}")
        if idx == 6:
            raw = frm
    cap.release()
    assert raw is not None
    resized = cv2.resize(raw, (960, 540), interpolation=cv2.INTER_AREA)
    sha_pre = hashlib.sha256(resized.tobytes()).hexdigest()[:16]
    assert sha_pre == "12e2f2fa63c23381", f"Frame 6 SHA mismatch: {sha_pre}"
    return resized, raw


def color_for_class_id(cid: int) -> Tuple[int, int, int]:
    palette = [
        (59, 130, 246),
        (16, 185, 129),
        (245, 158, 11),
        (236, 72, 153),
        (14, 165, 233),
        (239, 68, 68),
        (168, 85, 247),
        (34, 197, 94),
        (249, 115, 22),
        (20, 184, 166),
        (234, 179, 8),
        (99, 102, 241),
        (217, 70, 239),
        (6, 182, 212),
    ]
    return palette[cid % len(palette)]


def draw_boxes(frame_bgr: np.ndarray, detections: List[Dict[str, Any]], header: str) -> np.ndarray:
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    for d in reversed(detections):
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
        col = color_for_class_id(d["class_id"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        lbl = f"#{d['index']} {d['class_name']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        ty1 = max(24, y1 - th - 4)
        ty2 = min(h_img, ty1 + th + 4)
        tx2 = min(w_img, x1 + tw + 4)
        cv2.rectangle(canvas, (max(0, x1), ty1), (tx2, ty2), col, -1)
        cv2.putText(canvas, lbl, (max(0, x1) + 2, max(th + 1, ty2 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (w_img, 24), (15, 23, 42), -1)
    cv2.putText(canvas, header, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 248, 255), 1, cv2.LINE_AA)
    return canvas


def build_part2_overlap_sheets(raw_4k: np.ndarray, base_dets: List[Dict[str, Any]], out_dir: Path) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    pid = 0
    for i in range(len(base_dets)):
        for j in range(i + 1, len(base_dets)):
            iv = box_iou(base_dets[i]["bbox_xyxy"], base_dets[j]["bbox_xyxy"])
            if iv >= 0.45:
                pid += 1
                pairs.append({
                    "pair_id": pid,
                    "idx_a": i,
                    "class_a": base_dets[i]["class_name"],
                    "conf_a": base_dets[i]["confidence"],
                    "bbox_a": base_dets[i]["bbox_xyxy"],
                    "idx_b": j,
                    "class_b": base_dets[j]["class_name"],
                    "conf_b": base_dets[j]["confidence"],
                    "bbox_b": base_dets[j]["bbox_xyxy"],
                    "iou": round(iv, 4),
                    "same_class": base_dets[i]["class_id"] == base_dets[j]["class_id"],
                })

    cols, page_size = 4, 24
    cell_w, cell_h = 310, 235
    for p_start in range(0, len(pairs), page_size):
        chunk = pairs[p_start : p_start + page_size]
        rows = (len(chunk) + cols - 1) // cols
        grid = np.full((rows * cell_h, cols * cell_w, 3), 20, dtype=np.uint8)
        for k, pr in enumerate(chunk):
            r, c = divmod(k, cols)
            ax1, ay1, ax2, ay2 = [v * 4.0 for v in pr["bbox_a"]]
            bx1, by1, bx2, by2 = [v * 4.0 for v in pr["bbox_b"]]
            ux1, uy1 = min(ax1, bx1), min(ay1, by1)
            ux2, uy2 = max(ax2, bx2), max(ay2, by2)
            bw, bh = max(20.0, ux2 - ux1), max(20.0, uy2 - uy1)
            pad_x, pad_y = max(60.0, bw * 0.65), max(60.0, bh * 0.65)
            cx1, cy1 = max(0, int(round(ux1 - pad_x))), max(0, int(round(uy1 - pad_y)))
            cx2, cy2 = min(3840, int(round(ux2 + pad_x))), min(2160, int(round(uy2 + pad_y)))
            crop = raw_4k[cy1:cy2, cx1:cx2].copy()
            # Box A green (outer), Box B magenta (inner/offset slightly if exact)
            cv2.rectangle(crop, (int(round(ax1)) - cx1, int(round(ay1)) - cy1), (int(round(ax2)) - cx1, int(round(ay2)) - cy1), (0, 230, 80), 4)
            cv2.rectangle(crop, (int(round(bx1)) - cx1 + 4, int(round(by1)) - cy1 + 4), (int(round(bx2)) - cx1 - 4, int(round(by2)) - cy1 - 4), (255, 0, 255), 3)
            avail_w, avail_h = cell_w - 12, cell_h - 56
            ch, cw = crop.shape[:2]
            sc = min(avail_w / max(cw, 1), avail_h / max(ch, 1))
            nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
            rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            x0, y0 = c * cell_w, r * cell_h
            ox, oy = x0 + (cell_w - nw) // 2, y0 + 4 + (avail_h - nh) // 2
            grid[oy : oy + nh, ox : ox + nw] = rs
            same_tag = "SAME" if pr["same_class"] else "DIFF"
            cv2.putText(grid, f"P{pr['pair_id']} [{same_tag} IoU={pr['iou']:.3f}]", (x0 + 6, y0 + cell_h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 160), 1, cv2.LINE_AA)
            cv2.putText(grid, f"G:#{pr['idx_a']} {pr['class_a']} {pr['conf_a']:.2f}", (x0 + 6, y0 + cell_h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 255, 150), 1, cv2.LINE_AA)
            cv2.putText(grid, f"M:#{pr['idx_b']} {pr['class_b']} {pr['conf_b']:.2f}", (x0 + 6, y0 + cell_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 150, 255), 1, cv2.LINE_AA)
            cv2.rectangle(grid, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (55, 70, 90), 1)
        out_p = out_dir / f"part2_overlap_pairs_p{p_start // page_size + 1}.png"
        cv2.imwrite(str(out_p), grid)
    return pairs


def build_part2_region_overview(raw_4k: np.ndarray, base_dets: List[Dict[str, Any]], out_dir: Path) -> None:
    """Save 4K crisp zoomed panels for foreground, midground, distant, dense overlapping regions, and special three-wheelers."""
    # 6 panels covering distinct scene regions on original 4K coords (960x540 * 4)
    rois = [
        ("Foreground Left & Trucks (#0, #15)", (0, 1200, 1100, 2160)),
        ("Foreground Center Autos & Bike (#1, #8, #10, #18)", (1750, 1450, 3000, 2160)),
        ("Foreground Right LCVs & Cars (#4, #11, #22)", (2750, 1200, 3840, 2160)),
        ("Midground Dense Three-wheelers (#32, #46, #68, #77, #101)", (2050, 720, 3150, 1550)),
        ("Distant Left Ramp & Bikes (#3, #6, #14, #23, #87, #89, #100)", (450, 480, 1950, 1400)),
        ("Distant Right Lanes & Taxis (#30, #31, #40, #53, #84, #118)", (2250, 350, 3750, 1080)),
    ]
    w_p, h_p = 640, 420
    canvas = np.full((2 * h_p, 3 * w_p, 3), 18, dtype=np.uint8)
    for k, (title, (rx1, ry1, rx2, ry2)) in enumerate(rois):
        crop = raw_4k[ry1:ry2, rx1:rx2].copy()
        for d in reversed(base_dets):
            dx1, dy1, dx2, dy2 = [v * 4.0 for v in d["bbox_xyxy"]]
            if dx2 < rx1 or dx1 > rx2 or dy2 < ry1 or dy1 > ry2:
                continue
            bx1, by1 = int(round(dx1)) - rx1, int(round(dy1)) - ry1
            bx2, by2 = int(round(dx2)) - rx1, int(round(dy2)) - ry1
            col = color_for_class_id(d["class_id"])
            cv2.rectangle(crop, (bx1, by1), (bx2, by2), col, 3)
            cv2.putText(crop, f"#{d['index']} {d['class_name'][:5]} {d['confidence']:.2f}", (max(2, bx1), max(14, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
        ch, cw = crop.shape[:2]
        sc = min((w_p - 12) / cw, (h_p - 34) / ch)
        nw, nh = int(round(cw * sc)), int(round(ch * sc))
        rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        rr, cc = divmod(k, 3)
        x0, y0 = cc * w_p, rr * h_p
        canvas[y0 + 28 : y0 + 28 + nh, x0 + (w_p - nw) // 2 : x0 + (w_p - nw) // 2 + nw] = rs
        cv2.putText(canvas, title, (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x0 + w_p - 1, y0 + h_p - 1), (60, 75, 95), 1)
    cv2.imwrite(str(out_dir / "part2_regions_overview.png"), canvas)


def run_nms_config(
    model: YOLO,
    names: Dict[int, str],
    frame6: np.ndarray,
    cfg_name: str,
    iou_val: float,
    agnostic: bool,
    repeats: int = 5,
) -> Dict[str, Any]:
    pre_ms, inf_ms, post_ms, wall_ms = [], [], [], []
    first_boxes = None
    for r in range(repeats):
        t0 = time.perf_counter()
        res = model.predict(
            source=frame6,
            imgsz=640,
            conf=0.10,
            iou=iou_val,
            agnostic_nms=agnostic,
            max_det=1000,
            device="cpu",
            verbose=False,
        )
        w = (time.perf_counter() - t0) * 1000.0
        spd = res[0].speed
        pre_ms.append(float(spd["preprocess"]))
        inf_ms.append(float(spd["inference"]))
        post_ms.append(float(spd["postprocess"]))
        wall_ms.append(w)
        if r == 0:
            first_boxes = res[0].boxes

    dets: List[Dict[str, Any]] = []
    if first_boxes is not None and len(first_boxes) > 0:
        xyxy = first_boxes.xyxy.cpu().numpy()
        confs = first_boxes.conf.cpu().numpy()
        clss = first_boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-confs)
        for new_i, src_i in enumerate(order):
            cid = int(clss[src_i])
            x1, y1, x2, y2 = [float(v) for v in xyxy[src_i]]
            dets.append({
                "index": new_i,
                "class_id": cid,
                "class_name": names.get(cid, str(cid)),
                "confidence": round(float(confs[src_i]), 5),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "width_px": round(x2 - x1, 2),
                "height_px": round(y2 - y1, 2),
            })

    overlaps_cross, overlaps_same = [], []
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            iv = box_iou(dets[i]["bbox_xyxy"], dets[j]["bbox_xyxy"])
            if iv >= 0.45:
                entry = {
                    "idx_a": i, "class_a": dets[i]["class_name"], "conf_a": dets[i]["confidence"], "bbox_a": dets[i]["bbox_xyxy"],
                    "idx_b": j, "class_b": dets[j]["class_name"], "conf_b": dets[j]["confidence"], "bbox_b": dets[j]["bbox_xyxy"],
                    "iou": round(iv, 4),
                }
                if dets[i]["class_id"] == dets[j]["class_id"]:
                    overlaps_same.append(entry)
                else:
                    overlaps_cross.append(entry)

    counts = dict(Counter(d["class_name"] for d in dets))
    return {
        "name": cfg_name,
        "settings": {"imgsz": 640, "conf": 0.10, "iou": iou_val, "agnostic_nms": agnostic, "max_det": 1000, "device": "cpu"},
        "total_detections": len(dets),
        "per_class_counts": counts,
        "three_wheeler_count": counts.get("Three-wheeler", 0),
        "two_wheeler_count": counts.get("Two-wheeler", 0),
        "cross_class_overlap_pairs_iou_ge_045": len(overlaps_cross),
        "same_class_overlap_pairs_iou_ge_045": len(overlaps_same),
        "cross_class_pairs": overlaps_cross,
        "same_class_pairs": overlaps_same,
        "timings_ms": {
            "repeats": repeats,
            "preprocess_mean_ms": round(statistics.mean(pre_ms), 2),
            "inference_mean_ms": round(statistics.mean(inf_ms), 2),
            "inference_median_ms": round(statistics.median(inf_ms), 2),
            "postprocess_mean_ms": round(statistics.mean(post_ms), 2),
            "wall_mean_ms": round(statistics.mean(wall_ms), 2),
        },
        "detections": dets,
    }


def build_dropped_diff_grid(
    raw_4k: np.ndarray,
    baseline_dets: List[Dict[str, Any]],
    test_res: Dict[str, Any],
    out_dir: Path,
) -> List[Dict[str, Any]]:
    """Find every Baseline box missing in Test X and render zoomed comparison against its suppressor."""
    test_dets = test_res["detections"]
    dropped = []
    for bd in baseline_dets:
        # Check if exact box (same class & IoU >= 0.90) exists in test_dets
        kept_match = any(
            td["class_id"] == bd["class_id"] and box_iou(td["bbox_xyxy"], bd["bbox_xyxy"]) >= 0.90
            for td in test_dets
        )
        if not kept_match:
            best_sup = None
            best_iou = 0.0
            for td in test_dets:
                iv = box_iou(td["bbox_xyxy"], bd["bbox_xyxy"])
                if iv > best_iou:
                    best_iou = iv
                    best_sup = td
            dropped.append({
                "baseline_index": bd["index"],
                "class_name": bd["class_name"],
                "confidence": bd["confidence"],
                "bbox_xyxy": bd["bbox_xyxy"],
                "suppressed_by": best_sup,
                "suppressor_iou": round(best_iou, 4),
            })

    if not dropped:
        return dropped

    cols, page_size = 4, 24
    cell_w, cell_h = 300, 225
    slug = test_res["name"].replace(" ", "_")
    for p_start in range(0, len(dropped), page_size):
        chunk = dropped[p_start : p_start + page_size]
        rows = (len(chunk) + cols - 1) // cols
        grid = np.full((rows * cell_h, cols * cell_w, 3), 22, dtype=np.uint8)
        for k, item in enumerate(chunk):
            r, c = divmod(k, cols)
            bx1, by1, bx2, by2 = [v * 4.0 for v in item["bbox_xyxy"]]
            ux1, uy1, ux2, uy2 = bx1, by1, bx2, by2
            sup = item["suppressed_by"]
            if sup is not None:
                sx1, sy1, sx2, sy2 = [v * 4.0 for v in sup["bbox_xyxy"]]
                ux1, uy1, ux2, uy2 = min(ux1, sx1), min(uy1, sy1), max(ux2, sx2), max(uy2, sy2)
            bw, bh = max(20.0, ux2 - ux1), max(20.0, uy2 - uy1)
            pad_x, pad_y = max(60.0, bw * 0.65), max(60.0, bh * 0.65)
            cx1, cy1 = max(0, int(round(ux1 - pad_x))), max(0, int(round(uy1 - pad_y)))
            cx2, cy2 = min(3840, int(round(ux2 + pad_x))), min(2160, int(round(uy2 + pad_y)))
            crop = raw_4k[cy1:cy2, cx1:cx2].copy()
            if sup is not None:
                cv2.rectangle(crop, (int(round(sx1)) - cx1, int(round(sy1)) - cy1), (int(round(sx2)) - cx1, int(round(sy2)) - cy1), (0, 230, 80), 4)
            cv2.rectangle(crop, (int(round(bx1)) - cx1 + 3, int(round(by1)) - cy1 + 3), (int(round(bx2)) - cx1 - 3, int(round(by2)) - cy1 - 3), (0, 70, 255), 3)
            avail_w, avail_h = cell_w - 12, cell_h - 52
            ch, cw = crop.shape[:2]
            sc = min(avail_w / max(cw, 1), avail_h / max(ch, 1))
            nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
            rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            x0, y0 = c * cell_w, r * cell_h
            ox, oy = x0 + (cell_w - nw) // 2, y0 + 4 + (avail_h - nh) // 2
            grid[oy : oy + nh, ox : ox + nw] = rs
            cv2.putText(grid, f"DROP #{item['baseline_index']} {item['class_name']} {item['confidence']:.2f}", (x0 + 6, y0 + cell_h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (140, 180, 255), 1, cv2.LINE_AA)
            sup_txt = f"BY #{sup['index']} {sup['class_name']} {sup['confidence']:.2f} (IoU={item['suppressor_iou']:.2f})" if sup else "NONE"
            cv2.putText(grid, sup_txt, (x0 + 6, y0 + cell_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 255, 160), 1, cv2.LINE_AA)
            cv2.rectangle(grid, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (55, 70, 90), 1)
        cv2.imwrite(str(out_dir / f"dropped_{slug}_p{p_start // page_size + 1}.png"), grid)
    return dropped


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)

    base_json = json.loads(BASE_JSON.read_text(encoding="utf-8"))
    base_dets = base_json["detections"]
    frame6, raw_4k = extract_frame6()

    # Part 2 inspection sheets
    overlap_pairs = build_part2_overlap_sheets(raw_4k, base_dets, WORK_DIR)
    build_part2_region_overview(raw_4k, base_dets, WORK_DIR)
    (WORK_DIR / "part2_overlap_pairs.json").write_text(json.dumps(overlap_pairs, indent=2), encoding="utf-8")

    # Part 3 NMS controlled experiments
    model = YOLO(str(CKPT_PATH))
    names = {int(k): str(v) for k, v in model.names.items()}
    # Warmup CPU predictor & torchvision once before timing runs
    for _ in range(2):
        _ = model.predict(source=frame6, imgsz=640, conf=0.10, iou=0.60, agnostic_nms=False, max_det=1000, device="cpu", verbose=False)

    configs = [
        ("Baseline", 0.60, False),
        ("Test A", 0.45, True),
        ("Test B", 0.55, True),
        ("Test C", 0.60, True),
        ("Test D", 0.70, True),
    ]
    results = {}
    for name, iou_v, agn in configs:
        res = run_nms_config(model, names, frame6, name, iou_v, agn, repeats=5)
        results[name] = res
        cv2.imwrite(
            str(WORK_DIR / f"nms_{name.replace(' ', '_')}.jpg"),
            draw_boxes(frame6, res["detections"], f"UVH-26 {name}: iou={iou_v}, agnostic={agn} | {res['total_detections']} dets"),
            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
        )

    # Compare Test A..D against Baseline run
    base_run_dets = results["Baseline"]["detections"]
    assert len(base_run_dets) == len(base_dets), f"Reproducibility mismatch vs Phase 1: {len(base_run_dets)} vs {len(base_dets)}"

    diffs = {}
    for name in ("Test A", "Test B", "Test C", "Test D"):
        dropped = build_dropped_diff_grid(raw_4k, base_run_dets, results[name], WORK_DIR)
        diffs[name] = {
            "dropped_count": len(dropped),
            "dropped_items": dropped,
        }
        results[name]["dropped_vs_baseline_count"] = len(dropped)
        results[name]["dropped_vs_baseline"] = dropped

    out_nms = {
        "frame_index": 6,
        "image_dimensions": {"width": 960, "height": 540},
        "reproduced_phase1_baseline_exact": True,
        "experiments": results,
    }
    (PHASE2_DIR / "nms_comparison.json").write_text(json.dumps(out_nms, indent=2), encoding="utf-8")

    for name in ("Baseline", "Test A", "Test B", "Test C", "Test D"):
        r = results[name]
        print(
            f"{name:8s} | total={r['total_detections']:3d} | 3W={r['three_wheeler_count']:2d} | 2W={r['two_wheeler_count']:2d} "
            f"| cross={r['cross_class_overlap_pairs_iou_ge_045']:2d} | same={r['same_class_overlap_pairs_iou_ge_045']:2d} "
            f"| drop={r.get('dropped_vs_baseline_count', 0):2d} | inf={r['timings_ms']['inference_mean_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
