import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
MODEL_PATH = ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
VIDEO_PATH = ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"
NMS_JSON = ROOT / "evaluation" / "uvh26" / "phase2" / "nms_comparison.json"
OUT_JSON = ROOT / "evaluation" / "uvh26" / "phase2" / "confidence_comparison.json"
WORK_DIR = ROOT / "evaluation" / "uvh26" / "_phase2_work"

EXPECTED_FRAME6_SHA256 = "12e2f2fa63c23381d98642a67d6321f6c046e1a02c627eb510774aa23a0ae496"
TARGET_CONFS = [0.10, 0.15, 0.20, 0.25]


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


def extract_frame6():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO_PATH}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 6)
    ok, frame4k = cap.read()
    cap.release()
    if not ok or frame4k is None:
        raise RuntimeError("Failed to read Frame 6")

    for interp_name, interp in [("INTER_LINEAR", cv2.INTER_LINEAR), ("INTER_AREA", cv2.INTER_AREA)]:
        resized = cv2.resize(frame4k, (960, 540), interpolation=interp)
        h = hashlib.sha256(resized.tobytes()).hexdigest()
        if h == EXPECTED_FRAME6_SHA256:
            print(f"Verified Frame 6 (960x540, {interp_name}) SHA-256: {h}")
            return resized, frame4k, interp_name
    raise RuntimeError("Frame 6 SHA-256 mismatch!")


def extract_detections(res, names):
    dets = []
    boxes = res.boxes
    for i in range(len(boxes)):
        xyxy = [round(float(x), 2) for x in boxes.xyxy[i].tolist()]
        cid = int(boxes.cls[i].item())
        conf = round(float(boxes.conf[i].item()), 5)
        w = round(xyxy[2] - xyxy[0], 2)
        h = round(xyxy[3] - xyxy[1], 2)
        dets.append({
            "index": i,
            "class_id": cid,
            "class_name": names[cid],
            "confidence": conf,
            "bbox_xyxy": xyxy,
            "width_px": w,
            "height_px": h,
            "area_px2": round(w * h, 1),
            "center_y": round((xyxy[1] + xyxy[3]) / 2.0, 1),
        })
    return dets


def draw_annotated(frame_bgr, dets, header_text):
    img = frame_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
        col = color_for_class_id(d["class_id"])
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
        label = f"#{d['index']} {d['class_name'][:5]} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        ty = max(th + 2, y1)
        cv2.rectangle(img, (x1, ty - th - 2), (min(img.shape[1] - 1, x1 + tw + 2), ty), col, -1)
        cv2.putText(img, label, (x1 + 1, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 1, cv2.LINE_AA)
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, header_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def make_diff_grid(frame4k, dropped_items, title, out_path):
    if not dropped_items:
        canvas = np.zeros((100, 700, 3), dtype=np.uint8)
        cv2.putText(canvas, f"{title} - 0 boxes dropped", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(out_path), canvas)
        return
    sx = frame4k.shape[1] / 960.0
    sy = frame4k.shape[0] / 540.0
    cols = 4
    cell_w, cell_h = 340, 270
    rows = math.ceil(len(dropped_items) / cols)
    header_h = 46
    canvas = np.full((header_h + rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, title, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    for idx, d in enumerate(dropped_items):
        r = idx // cols
        c = idx % cols
        x0, y0 = c * cell_w, header_h + r * cell_h
        x1, y1, x2, y2 = d["bbox_xyxy"]
        bw, bh = x2 - x1, y2 - y1
        pad_x = max(28.0, bw * 0.9)
        pad_y = max(24.0, bh * 0.9)
        cx1 = max(0, int((x1 - pad_x) * sx))
        cy1 = max(0, int((y1 - pad_y) * sy))
        cx2 = min(frame4k.shape[1], int((x2 + pad_x) * sx))
        cy2 = min(frame4k.shape[0], int((y2 + pad_y) * sy))
        crop = frame4k[cy1:cy2, cx1:cx2].copy()
        bx1 = int(x1 * sx) - cx1
        by1 = int(y1 * sy) - cy1
        bx2 = int(x2 * sx) - cx1
        by2 = int(y2 * sy) - cy1
        col = color_for_class_id(d["class_id"])
        cv2.rectangle(crop, (bx1, by1), (bx2, by2), col, 3)

        max_w, max_h = cell_w - 16, cell_h - 54
        scale = min(max_w / max(1, crop.shape[1]), max_h / max(1, crop.shape[0]))
        nw, nh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
        resized_crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        ox = x0 + (cell_w - nw) // 2
        oy = y0 + 44 + (max_h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized_crop
        txt1 = f"#{d['index']} {d['class_name']} {d['confidence']:.3f}"
        txt2 = f"{int(round(d['width_px']))}x{int(round(d['height_px']))}px y={int(round(d['center_y']))}"
        cv2.putText(canvas, txt1, (x0 + 8, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, txt2, (x0 + 8, y0 + 37), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + cell_w - 3, y0 + cell_h - 3), (70, 70, 70), 1)
    cv2.imwrite(str(out_path), canvas)


def match_box(d, target_list, iou_thresh=0.98):
    ax1, ay1, ax2, ay2 = d["bbox_xyxy"]
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    for t in target_list:
        if t["class_id"] != d["class_id"]:
            continue
        bx1, by1, bx2, by2 = t["bbox_xyxy"]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        iou = inter / (aa + ba - inter + 1e-9)
        if iou >= iou_thresh and abs(t["confidence"] - d["confidence"]) <= 1e-4:
            return True
    return False


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    frame960, frame4k, interp_name = extract_frame6()

    print("Loading UVH-26 model...")
    t0 = time.perf_counter()
    model = YOLO(str(MODEL_PATH))
    load_s = round(time.perf_counter() - t0, 4)

    for _ in range(2):
        _ = model.predict(frame960, imgsz=640, conf=0.10, iou=0.60, agnostic_nms=True, max_det=1000, device="cpu", verbose=False)

    nms_ref = json.loads(NMS_JSON.read_text(encoding="utf-8"))
    ref_test_c = nms_ref["experiments"]["Test C"]["detections"]

    results = {}
    for conf in TARGET_CONFS:
        key = f"conf_{conf:.2f}"
        pre_list, inf_list, post_list, wall_list = [], [], [], []
        last_res = None
        for _ in range(5):
            tw0 = time.perf_counter()
            res = model.predict(
                frame960,
                imgsz=640,
                conf=conf,
                iou=0.60,
                agnostic_nms=True,
                max_det=1000,
                device="cpu",
                verbose=False,
            )
            wall_ms = (time.perf_counter() - tw0) * 1000.0
            sp = res[0].speed
            pre_list.append(float(sp["preprocess"]))
            inf_list.append(float(sp["inference"]))
            post_list.append(float(sp["postprocess"]))
            wall_list.append(wall_ms)
            last_res = res[0]

        dets = extract_detections(last_res, model.names)
        counts = dict(Counter(d["class_name"] for d in dets))
        small_lt_1600 = sum(1 for d in dets if d["area_px2"] < 1600.0)
        distant_y_lt_230 = sum(1 for d in dets if d["center_y"] < 230.0)

        if conf == 0.10:
            assert len(dets) == len(ref_test_c), f"Expected 92 vs {len(dets)}"
            for d in dets:
                assert match_box(d, ref_test_c), f"Mismatch against Test C for {d}"
            print("Verified conf=0.10 EXACT MATCH with Phase 2 Test C (92 detections)!")

        results[key] = {
            "conf_threshold": conf,
            "settings": {
                "imgsz": 640,
                "conf": conf,
                "iou": 0.60,
                "agnostic_nms": True,
                "max_det": 1000,
                "device": "cpu",
            },
            "total_detections": len(dets),
            "per_class_counts": counts,
            "three_wheeler_count": counts.get("Three-wheeler", 0),
            "two_wheeler_count": counts.get("Two-wheeler", 0),
            "size_metrics_automated": {
                "small_area_lt_1600px2": small_lt_1600,
                "distant_center_y_lt_230px": distant_y_lt_230,
            },
            "timings_ms": {
                "repeats": 5,
                "preprocess_mean_ms": round(float(np.mean(pre_list)), 2),
                "inference_mean_ms": round(float(np.mean(inf_list)), 2),
                "inference_median_ms": round(float(np.median(inf_list)), 2),
                "inference_p95_ms": round(float(np.percentile(inf_list, 95)), 2),
                "postprocess_mean_ms": round(float(np.mean(post_list)), 2),
                "wall_mean_ms": round(float(np.mean(wall_list)), 2),
                "approx_fps_from_wall_mean": round(1000.0 / float(np.mean(wall_list)), 3),
            },
            "detections": dets,
        }
        img_out = draw_annotated(
            frame960,
            dets,
            f"UVH-26 | Test C NMS (iou=0.60, agnostic=True) | conf={conf:.2f} | total={len(dets)} | 3W={counts.get('Three-wheeler',0)} 2W={counts.get('Two-wheeler',0)}",
        )
        cv2.imwrite(str(WORK_DIR / f"conf_{int(round(conf*100)):03d}.jpg"), img_out)
        print(f"conf={conf:.2f}: total={len(dets)}, 3W={counts.get('Three-wheeler',0)}, 2W={counts.get('Two-wheeler',0)}, small(<1600px2)={small_lt_1600}, distant(cy<230)={distant_y_lt_230}, inf_mean={results[key]['timings_ms']['inference_mean_ms']}ms wall_mean={results[key]['timings_ms']['wall_mean_ms']}ms")

    steps = [("conf_0.10", "conf_0.15", "010_015"), ("conf_0.15", "conf_0.20", "015_020"), ("conf_0.20", "conf_0.25", "020_025")]
    transitions = {}
    for k_hi_n, k_lo_n, tag in steps:
        hi_list = results[k_hi_n]["detections"]
        lo_list = results[k_lo_n]["detections"]
        dropped = [d for d in hi_list if not match_box(d, lo_list)]
        added = [d for d in lo_list if not match_box(d, hi_list)]
        transitions[f"{k_hi_n}_to_{k_lo_n}"] = {
            "dropped_count": len(dropped),
            "added_count": len(added),
            "dropped": dropped,
            "added": added,
        }
        make_diff_grid(
            frame4k,
            dropped,
            f"Boxes dropped: {k_hi_n} -> {k_lo_n} (count={len(dropped)})",
            WORK_DIR / f"conf_diff_{tag}.png",
        )
        print(f"Transition {k_hi_n} -> {k_lo_n}: dropped={len(dropped)}, added={len(added)}")
        for d in dropped:
            print(f"  - #{d['index']} {d['class_name']} conf={d['confidence']:.4f} box={d['bbox_xyxy']} size={d['width_px']}x{d['height_px']}")

    payload = {
        "frame_index": 6,
        "frame_sha256": EXPECTED_FRAME6_SHA256,
        "resize_interpolation": interp_name,
        "image_dimensions": "960x540",
        "nms_configuration": {"iou": 0.60, "agnostic_nms": True, "source": "Part 3 Test C"},
        "model_load_seconds": load_s,
        "thresholds": results,
        "transitions": transitions,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
