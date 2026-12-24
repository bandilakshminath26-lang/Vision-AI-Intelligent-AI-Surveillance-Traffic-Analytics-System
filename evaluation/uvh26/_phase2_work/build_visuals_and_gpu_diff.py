import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
WORK_DIR = ROOT / "evaluation" / "uvh26" / "_phase2_work"
PHASE2_DIR = ROOT / "evaluation" / "uvh26" / "phase2"
VIDEO_PATH = ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"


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


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ba - inter + 1e-9)


def draw_panel(frame_bgr, dets, title_line, subtitle_line):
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
    top = np.full((46, img.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(top, title_line, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(top, subtitle_line, (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 230, 255), 1, cv2.LINE_AA)
    return np.vstack([top, img])


def make_crop_tile(frame4k, boxes_with_labels, title, badge_text, badge_color, tile_w=460, tile_h=340):
    sx = frame4k.shape[1] / 960.0
    sy = frame4k.shape[0] / 540.0
    xs1 = min(b[0]["bbox_xyxy"][0] for b in boxes_with_labels)
    ys1 = min(b[0]["bbox_xyxy"][1] for b in boxes_with_labels)
    xs2 = max(b[0]["bbox_xyxy"][2] for b in boxes_with_labels)
    ys2 = max(b[0]["bbox_xyxy"][3] for b in boxes_with_labels)
    bw, bh = xs2 - xs1, ys2 - ys1
    pad_x = max(24.0, bw * 0.55)
    pad_y = max(20.0, bh * 0.55)
    cx1 = max(0, int((xs1 - pad_x) * sx))
    cy1 = max(0, int((ys1 - pad_y) * sy))
    cx2 = min(frame4k.shape[1], int((xs2 + pad_x) * sx))
    cy2 = min(frame4k.shape[0], int((ys2 + pad_y) * sy))
    crop = frame4k[cy1:cy2, cx1:cx2].copy()

    for det, col_override, lbl in boxes_with_labels:
        bx1, by1, bx2, by2 = det["bbox_xyxy"]
        p1 = (int(bx1 * sx) - cx1, int(by1 * sy) - cy1)
        p2 = (int(bx2 * sx) - cx1, int(by2 * sy) - cy1)
        col = col_override if col_override is not None else color_for_class_id(det["class_id"])
        cv2.rectangle(crop, p1, p2, col, 4)

    tile = np.full((tile_h, tile_w, 3), 22, dtype=np.uint8)
    hdr_h = 66
    max_w, max_h = tile_w - 16, tile_h - hdr_h - 10
    scale = min(max_w / max(1, crop.shape[1]), max_h / max(1, crop.shape[0]))
    nw, nh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ox = (tile_w - nw) // 2
    oy = hdr_h + (max_h - nh) // 2
    tile[oy:oy + nh, ox:ox + nw] = resized

    cv2.putText(tile, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(tile, badge_text, (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.44, badge_color, 1, cv2.LINE_AA)
    legend_line = " | ".join(lbl for _, _, lbl in boxes_with_labels)
    cv2.putText(tile, legend_line[:68], (10, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (215, 215, 215), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (1, 1), (tile_w - 2, tile_h - 2), (75, 75, 75), 1)
    return tile


def main():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 6)
    ok, frame4k = cap.read()
    cap.release()
    assert ok and frame4k is not None
    frame960 = cv2.resize(frame4k, (960, 540), interpolation=cv2.INTER_AREA)

    nms = json.loads((PHASE2_DIR / "nms_comparison.json").read_text(encoding="utf-8"))
    gpu = json.loads((PHASE2_DIR / "gpu_benchmark.json").read_text(encoding="utf-8"))

    base_dets = nms["experiments"]["Baseline"]["detections"]
    testc_dets = nms["experiments"]["Test C"]["detections"]

    # 1. phase2_comparison.jpg
    left = draw_panel(
        frame960,
        base_dets,
        "BASELINE: iou=0.60, agnostic_nms=False (Class-Aware)",
        "Total=122 | 3W=20 | 2W=8 | Cross-Class Overlaps=39 | Same-Class=6",
    )
    right = draw_panel(
        frame960,
        testc_dets,
        "BEST NMS (Test C): iou=0.60, agnostic_nms=True (Class-Agnostic)",
        "Total=92 | 3W=20 | 2W=6 | Cross-Class=2 | Same-Class=5 | 0 Genuine Suppressed",
    )
    divider = np.full((left.shape[0], 6, 3), 255, dtype=np.uint8)
    comp = np.hstack([left, divider, right])
    cv2.imwrite(str(PHASE2_DIR / "phase2_comparison.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved {PHASE2_DIR / 'phase2_comparison.jpg'} shape={comp.shape}")

    # 2. duplicate_analysis.jpg (4 cols x 2 rows: top row = duplicates removed, bottom row = real overlaps kept)
    row1 = [
        make_crop_tile(
            frame4k,
            [(base_dets[18], (50, 255, 50), "#18 3W 0.68(Kept)"),
             (base_dets[72], (0, 80, 255), "#72 Sed 0.28(Drop)"),
             (base_dets[81], (255, 80, 255), "#81 Htc 0.24(Drop)")],
            "Duplicate P3/P4 (IoU=0.97 / 0.95): Single 3-Wheeler",
            "CROSS-CLASS DUPLICATE REMOVED BY TEST C",
            (90, 255, 130),
        ),
        make_crop_tile(
            frame4k,
            [(base_dets[23], (50, 255, 50), "#23 3W 0.64(Kept)"),
             (base_dets[76], (255, 80, 255), "#76 Htc 0.27(Drop)"),
             (base_dets[78], (0, 80, 255), "#78 2W 0.26(Drop)")],
            "Duplicate P5/P6 (IoU=0.93 / 0.92): False 2W+Htc on 3W",
            "CROSS-CLASS + FALSE 2W REMOVED BY TEST C",
            (90, 255, 130),
        ),
        make_crop_tile(
            frame4k,
            [(base_dets[25], (0, 210, 255), "#25 Htc 0.63(Kept)"),
             (base_dets[54], (0, 80, 255), "#54 Sed 0.38(Drop)")],
            "Duplicate P7 (IoU=0.963): Subtype Split Htc vs Sed",
            "CAR-SUBTYPE DUPLICATE REMOVED BY TEST C",
            (90, 255, 130),
        ),
        make_crop_tile(
            frame4k,
            [(base_dets[53], (0, 140, 255), "#53 Trk 0.39(Kept)"),
             (base_dets[91], (0, 80, 255), "#91 LCV 0.20(Drop)")],
            "Duplicate P26 (IoU=0.923): Truck vs LCV on 1 Truck",
            "HEAVY-VEHICLE DUPLICATE REMOVED BY TEST C",
            (90, 255, 130),
        ),
    ]
    row2 = [
        make_crop_tile(
            frame4k,
            [(base_dets[2], (255, 180, 0), "#2 Sed 0.85(Front)"),
             (base_dets[79], (50, 255, 255), "#79 Sed 0.26(Rear)")],
            "Genuine Overlap S1 (IoU=0.503): Front Sed + Rear SUV",
            "2 REAL VEHICLES - KEPT IN TEST C (Test A Dropped)",
            (0, 220, 255),
        ),
        make_crop_tile(
            frame4k,
            [(base_dets[46], (50, 255, 50), "#46 3W 0.44(Front)"),
             (base_dets[68], (0, 255, 255), "#68 3W 0.30(Rear)")],
            "Genuine Overlap S4 (IoU=0.584): Tandem Auto-Rickshaws",
            "2 REAL 3-WHEELERS - KEPT IN TEST C (Test A Dropped)",
            (0, 220, 255),
        ),
        make_crop_tile(
            frame4k,
            [(base_dets[48], (50, 255, 50), "#48 3W 0.42(Front)"),
             (base_dets[90], (0, 255, 255), "#90 3W 0.20(Behind)")],
            "Genuine Overlap S5 (IoU=0.568): Occluded Rear Auto",
            "2 REAL 3-WHEELERS - KEPT TEST C (Test A&B Dropped)",
            (0, 220, 255),
        ),
        make_crop_tile(
            frame4k,
            [(base_dets[40], (0, 120, 255), "#40=3W?! 0.50(Taxi)"),
             (base_dets[70], (255, 120, 255), "#70=Htc 0.29(Drop)"),
             (base_dets[84], (0, 255, 255), "#84=3W 0.23(Behind)")],
            "Residual Issue P15: Kaali-Peeli Taxi Misclassified",
            "MODEL TAXONOMY CONFUSION (Taxi Won Over Htc 0.29)",
            (100, 180, 255),
        ),
    ]
    title_bar = np.full((42, 460 * 4, 3), 12, dtype=np.uint8)
    cv2.putText(
        title_bar,
        "UVH-26 Phase 2 Overlap Audit: Cross-Class Duplicates Removed (Top) vs Genuine Adjacent Vehicles & Taxonomy Edge Cases (Bottom)",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    dup_img = np.vstack([title_bar, np.hstack(row1), np.hstack(row2)])
    cv2.imwrite(str(PHASE2_DIR / "duplicate_analysis.jpg"), dup_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved {PHASE2_DIR / 'duplicate_analysis.jpg'} shape={dup_img.shape}")

    # 3. GPU (640x640 FP16) extra detections vs PyTorch rect=True (conf=0.15)
    pt15 = gpu["benchmarks"]["pytorch_cpu_pt"]["conf_015_summary"]["detections"]
    gpu15 = gpu["benchmarks"]["openvino_fp16_intel_gpu0"]["conf_015_summary"]["detections"]
    ov_cpu15 = gpu["benchmarks"]["openvino_fp16_cpu"]["conf_015_summary"]["detections"]

    unmatched_gpu = []
    for gd in gpu15:
        best_iou = max((iou(gd["bbox_xyxy"], pd["bbox_xyxy"]) for pd in pt15), default=0.0)
        if best_iou < 0.50:
            unmatched_gpu.append((gd, best_iou))

    # Also check boxes only present in GPU vs OV_CPU
    gpu_vs_ovcpu_diff = [gd for gd in gpu15 if max((iou(gd["bbox_xyxy"], cd["bbox_xyxy"]) for cd in ov_cpu15 if cd["class_id"] == gd["class_id"]), default=0.0) < 0.85]
    ovcpu_vs_gpu_diff = [cd for cd in ov_cpu15 if max((iou(cd["bbox_xyxy"], gd["bbox_xyxy"]) for gd in gpu15 if gd["class_id"] == cd["class_id"]), default=0.0) < 0.85]
    print(f"GPU conf=0.15 unmatched vs PT_384x640 (IoU<0.5): {len(unmatched_gpu)}")
    for gd, bi in unmatched_gpu:
        print(f"  GPU #{gd['index']} {gd['class_name']} {gd['confidence']:.3f} size={gd['width_px']}x{gd['height_px']} cy={gd['center_y']} best_pt_iou={bi:.2f}")
    print("GPU vs OV_CPU diff boxes:", [(d["index"], d["class_name"], d["confidence"], d["bbox_xyxy"]) for d in gpu_vs_ovcpu_diff])
    print("OV_CPU vs GPU diff boxes:", [(d["index"], d["class_name"], d["confidence"], d["bbox_xyxy"]) for d in ovcpu_vs_gpu_diff])

    tiles = [
        make_crop_tile(
            frame4k,
            [(gd, color_for_class_id(gd["class_id"]), f"GPU #{gd['index']} {gd['class_name']} {gd['confidence']:.2f}")],
            f"GPU0 Only #{gd['index']} {gd['class_name']} {gd['confidence']:.2f}",
            f"{int(round(gd['width_px']))}x{int(round(gd['height_px']))}px y={int(round(gd['center_y']))}",
            (200, 230, 255),
            tile_w=340,
            tile_h=270,
        )
        for gd, _ in unmatched_gpu
    ]
    cols = 4
    rows = max(1, math.ceil(len(tiles) / cols))
    while len(tiles) < rows * cols:
        tiles.append(np.full((270, 340, 3), 22, dtype=np.uint8))
    grid_rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    cv2.imwrite(str(WORK_DIR / "gpu_extra_diff.png"), np.vstack(grid_rows))
    print(f"Saved {WORK_DIR / 'gpu_extra_diff.png'}")


if __name__ == "__main__":
    main()
