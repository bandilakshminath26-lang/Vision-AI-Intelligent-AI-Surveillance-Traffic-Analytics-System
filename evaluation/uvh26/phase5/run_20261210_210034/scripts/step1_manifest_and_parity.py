import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import psutil
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
OV_MODEL_DIR = PROJ / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
OV_XML = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.xml"
OV_BIN = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.bin"

CANDIDATES = [
    ("REF_P34_highway", PROJ / "datasets/uploaded_media/videos/1796829077_13269027_3840_2160_30fps.mp4", (960, 540)),
    ("V1_urban_gantry", PROJ / "datasets/uploaded_media/videos/1796475786_13654799_1920_1080_30fps.mp4", (960, 540)),
    ("V2_highway_street_60fps", PROJ / "datasets/uploaded_media/videos/1796823420_14571103_3840_2160_60fps.mp4", (960, 540)),
    ("V3_dense_auto_junction", PROJ / "datasets/uploaded_media/videos/1796828468_13275503_3840_2160_30fps.mp4", (960, 540)),
    ("V4_portrait_highway", PROJ / "datasets/uploaded_media/videos/1796823548_15035729_2160_3840_30fps.mp4", (540, 960)),
    ("V5_portrait_dense_market", PROJ / "datasets/uploaded_media/videos/1796828350_14386292_2160_3840_30fps.mp4", (540, 960)),
    ("V6_indian_street_closeup", PROJ / "datasets/sample_videos/multi_vehicle_indian_street_gt.mp4", (960, 576)),
    ("V7_overhead_sparse_road", PROJ / "datasets/sample_videos/real_traffic_sample.mp4", (768, 432)),
]

def g4_decode(raw_out, img_shape_hw, conf_th=0.10, iou_th=0.60, max_det=1000):
    arr = raw_out[0].T  # [8400, 18]
    cls_scores = arr[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(arr)), cls_ids]
    mask = scores > conf_th
    if not np.any(mask):
        return np.zeros((0, 6), dtype=np.float32)
    arr_f = arr[mask]
    sc_f = scores[mask]
    cid_f = cls_ids[mask]
    boxes_cv = np.column_stack([
        arr_f[:, 0] - arr_f[:, 2] * 0.5,
        arr_f[:, 1] - arr_f[:, 3] * 0.5,
        arr_f[:, 2],
        arr_f[:, 3],
    ]).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes_cv, sc_f.tolist(), conf_th, iou_th)
    if len(idxs) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    idxs = np.array(idxs).reshape(-1)
    # Enforce max_det sorted by score desc
    if len(idxs) > max_det:
        order = np.argsort(-sc_f[idxs])[:max_det]
        idxs = idxs[order]
    else:
        order = np.argsort(-sc_f[idxs])
        idxs = idxs[order]
    sel = arr_f[idxs]
    xyxy_lb = np.column_stack([
        sel[:, 0] - sel[:, 2] * 0.5,
        sel[:, 1] - sel[:, 3] * 0.5,
        sel[:, 0] + sel[:, 2] * 0.5,
        sel[:, 1] + sel[:, 3] * 0.5,
    ]).astype(np.float32)
    xyxy_scaled = scale_boxes((640, 640), xyxy_lb.copy(), img_shape_hw)
    out = np.column_stack([xyxy_scaled, sc_f[idxs].astype(np.float32), cid_f[idxs].astype(np.float32)])
    return out

def ultra_decode(raw_out, img_shape_hw, conf_th=0.10, iou_th=0.60, max_det=1000):
    pred_t = torch.from_numpy(raw_out.copy())
    preds = non_max_suppression(pred_t, conf_thres=conf_th, iou_thres=iou_th, agnostic=True, max_det=max_det, nc=14)[0]
    if len(preds) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    xyxy = scale_boxes((640, 640), preds[:, :4].clone(), img_shape_hw).numpy()
    out = np.column_stack([xyxy, preds[:, 4].numpy(), preds[:, 5].numpy()]).astype(np.float32)
    return out

def main():
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(RUN_DIR / "cache")})
    ov_m = core.read_model(model=str(OV_XML), weights=str(OV_BIN))
    cm = core.compile_model(ov_m, device_name="GPU.0", config={
        "PERFORMANCE_HINT": "LATENCY",
        "GPU_HOST_TASK_PRIORITY": "HIGH",
        "GPU_QUEUE_PRIORITY": "HIGH",
    })
    req = cm.create_infer_request()
    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    inp = np.empty((1, 3, 640, 640), dtype=np.float32)

    # Also build timeline strip for V1..V7 & test G4 vs Ultralytics exact parity
    strip_rows = []
    parity_report = []
    for vid_id, vp, (tw, th) in CANDIDATES:
        cap = cv2.VideoCapture(str(vp))
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_idxs = [int(x) for x in np.linspace(0, max(0, fc - 2), 5)]
        tiles = []
        for sidx in sample_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, sidx)
            ok, im = cap.read()
            if not ok or im is None:
                continue
            if (im.shape[1], im.shape[0]) != (tw, th):
                proc = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            else:
                proc = im
            # Test OV infer + G4 vs Ultra parity on mid frame
            if sidx == sample_idxs[2] and vid_id != "REF_P34_highway":
                limg = lb(image=proc)
                rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
                np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
                raw = next(iter(req.infer({0: inp}).values()))
                for conf_th in (0.10, 0.15):
                    g4 = g4_decode(raw, (th, tw), conf_th=conf_th)
                    ul = ultra_decode(raw, (th, tw), conf_th=conf_th)
                    same_len = (len(g4) == len(ul))
                    max_box_diff = float(np.max(np.abs(g4[:, :4] - ul[:, :4]))) if same_len and len(g4) else -1.0
                    same_cls = bool(np.array_equal(g4[:, 5], ul[:, 5])) if same_len else False
                    parity_report.append({
                        "video": vid_id, "frame": sidx, "conf": conf_th, "proc_wh": [tw, th],
                        "g4_n": len(g4), "ultra_n": len(ul), "same_len": same_len, "same_cls": same_cls,
                        "max_box_diff": round(max_box_diff, 5),
                    })
            if vid_id != "REF_P34_highway":
                sc = min(280 / proc.shape[1], 160 / proc.shape[0])
                nw, nh = int(proc.shape[1] * sc), int(proc.shape[0] * sc)
                t = np.zeros((160, 280, 3), dtype=np.uint8)
                t[(160 - nh)//2:(160 - nh)//2 + nh, (280 - nw)//2:(280 - nw)//2 + nw] = cv2.resize(proc, (nw, nh), interpolation=cv2.INTER_AREA)
                cv2.putText(t, f"{vid_id[:16]} F{sidx}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
                tiles.append(t)
        cap.release()
        if tiles:
            strip_rows.append(np.hstack(tiles))

    if strip_rows:
        cv2.imwrite(str(RUN_DIR / "diagnostic_images" / "heldout_videos_timelines.jpg"), np.vstack(strip_rows))

    print("EXECUTION_DEVICES:", cm.get_property("EXECUTION_DEVICES"))
    print("INFERENCE_PRECISION_HINT:", cm.get_property("INFERENCE_PRECISION_HINT"))
    for r in parity_report:
        print("PARITY:", r)

if __name__ == "__main__":
    main()
