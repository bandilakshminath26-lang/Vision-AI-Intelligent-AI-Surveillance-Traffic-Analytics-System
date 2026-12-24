import json
from pathlib import Path
import cv2
import numpy as np

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
c = json.loads((RUN_DIR / "datasets" / "annotations" / "gt_audit_candidates.json").read_text())
for k, dets in c.items():
    print(f"=== {k} (n={len(dets)}) ===")
    for d in dets:
        bx = [round(x, 1) for x in d["bbox_xyxy"]]
        w, h = round(bx[2] - bx[0], 1), round(bx[3] - bx[1], 1)
        print(f"  #{d['index']:2d} {d['class_name']:15s} {d['confidence']:.3f} {bx} ({w}x{h})")

# Also render zoomed crops of V1 distant horizon, V3 right/distant zone, V4 distant top, V5 upper queue
manifest = json.loads((RUN_DIR / "datasets" / "phase5_dataset_manifest.json").read_text())
mby = {v["video_id"]: v for v in manifest["videos"]}

zooms = [
    ("V1_urban_gantry", 150, (250, 175, 650, 325), "V1_F150_horizon"),
    ("V1_urban_gantry", 450, (250, 175, 650, 325), "V1_F450_horizon"),
    ("V3_dense_auto_junction", 152, (240, 15, 760, 220), "V3_F152_top_distant"),
    ("V3_dense_auto_junction", 456, (240, 15, 760, 220), "V3_F456_top_distant"),
    ("V4_portrait_highway", 190, (70, 220, 460, 440), "V4_F190_distant"),
    ("V5_portrait_dense_market", 106, (10, 220, 540, 520), "V5_F106_mid_upper"),
]
panels = []
for vid_id, fidx, (x1, y1, x2, y2), label in zooms:
    im = cv2.imread(str(Path(mby[vid_id]["frames_dir"]) / f"frame_{fidx:04d}.bmp"))
    crop = im[y1:y2, x1:x2].copy()
    # Scale 2x with crisp 50px original-space grid overlay
    ch, cw = crop.shape[:2]
    big = cv2.resize(crop, (cw * 2, ch * 2), interpolation=cv2.INTER_CUBIC)
    for gx in range((x1 // 25 + 1) * 25, x2, 25):
        px = (gx - x1) * 2
        col = (255, 255, 0) if gx % 50 == 0 else (120, 120, 0)
        cv2.line(big, (px, 0), (px, big.shape[0]), col, 1)
        if gx % 50 == 0:
            cv2.putText(big, str(gx), (px + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for gy in range((y1 // 25 + 1) * 25, y2, 25):
        py = (gy - y1) * 2
        col = (255, 255, 0) if gy % 50 == 0 else (120, 120, 0)
        cv2.line(big, (0, py), (big.shape[1], py), col, 1)
        if gy % 50 == 0:
            cv2.putText(big, str(gy), (3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    # Also draw raw candidate detections in green
    for d in c[f"{vid_id}__F{fidx}"]:
        bx = d["bbox_xyxy"]
        if bx[2] > x1 and bx[0] < x2 and bx[3] > y1 and bx[1] < y2:
            rx1, ry1 = int((bx[0] - x1) * 2), int((bx[1] - y1) * 2)
            rx2, ry2 = int((bx[2] - x1) * 2), int((bx[3] - y1) * 2)
            cv2.rectangle(big, (rx1, ry1), (rx2, ry2), (0, 255, 0), 1)
            cv2.putText(big, f"#{d['index']}", (max(2, rx1), max(12, ry1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    # Fit into uniform width 1080
    th_p = int(big.shape[0] * 1080 / big.shape[1])
    big_u = cv2.resize(big, (1080, th_p), interpolation=cv2.INTER_AREA)
    cv2.putText(big_u, label, (10, th_p - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    panels.append(big_u)

cv2.imwrite(str(RUN_DIR / "diagnostic_images" / "gt_distant_zoom_1.png"), np.vstack(panels[:3]))
cv2.imwrite(str(RUN_DIR / "diagnostic_images" / "gt_distant_zoom_2.png"), np.vstack(panels[3:]))
print("ZOOM_SAVED")
