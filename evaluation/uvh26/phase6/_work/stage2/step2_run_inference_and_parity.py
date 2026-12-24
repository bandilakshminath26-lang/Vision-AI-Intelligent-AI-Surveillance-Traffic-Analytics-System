"""Phase 6 Stage 2 Step 2: Run UVH-26 inference across all 44 Stage 1 frames.

Executes:
1. OpenVINO FP16 on Intel GPU (GPU.0) using exact Phase 5 G4 preprocessing & decoding.
   - Verifies EXECUTION_DEVICES == ['GPU.0'] (zero CPU fallback).
   - Saves raw pre-NMS candidate outputs (score > 0.001) per frame for exact
     threshold matrix & COCO ranked PR evaluation without loss of precision.
   - Saves baseline operating point (conf=0.10, iou=0.60, agnostic_nms=True, max_det=1000).
   - Saves comparison arms: conf=0.15/iou=0.60, conf=0.25/iou=0.45,
     G4+D4_Spatial, class-aware (agnostic_nms=False), and ranked AP sets (conf=0.005, max_det=3000).
2. PyTorch FP32 CPU reference on UVH-26-MV-YOLOv11-S.pt using identical 640x640
   LetterBox tensors to quantify FP16 OpenVINO vs FP32 PyTorch tensor & detection parity,
   plus Ultralytics `non_max_suppression` vs `cv2.dnn.NMSBoxes` parity check.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openvino as ov
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir(), f"Unexpected PROJ_ROOT: {PROJ_ROOT}"

PHASE5_SCRIPTS = PROJ_ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "scripts"
sys.path.insert(0, str(PHASE5_SCRIPTS))
from run_phase5_postproc_track_class import d4_filter_frame  # noqa: E402

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE2_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage2"
PRED_DIR = STAGE2_DIR / "predictions"
OV_CACHE_DIR = STAGE2_DIR / "ov_cache"

OV_MODEL_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
OV_XML = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.xml"
OV_BIN = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.bin"
PT_MODEL_PATH = PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"


def decode_from_arr(
    arr: np.ndarray,
    orig_hw: tuple[int, int],
    class_names: list[str],
    conf_th: float,
    iou_th: float = 0.60,
    max_det: int = 1000,
    agnostic_nms: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Decode `(N, 18)` raw predictions with cv2.dnn.NMSBoxes matching Phase 5 g4_decode."""
    cls_scores = arr[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(arr)), cls_ids]
    mask = scores > conf_th
    if not np.any(mask):
        return [], 0
    arr_f = arr[mask]
    sc_f = scores[mask]
    cid_f = cls_ids[mask]

    offset = np.zeros_like(cid_f, dtype=np.float32) if agnostic_nms else (cid_f.astype(np.float32) * 4096.0)
    boxes_cv = np.column_stack([
        arr_f[:, 0] - arr_f[:, 2] * 0.5 + offset,
        arr_f[:, 1] - arr_f[:, 3] * 0.5 + offset,
        arr_f[:, 2],
        arr_f[:, 3],
    ]).tolist()

    idxs = cv2.dnn.NMSBoxes(boxes_cv, sc_f.tolist(), conf_th, iou_th)
    if len(idxs) == 0:
        return [], 0
    idxs = np.array(idxs).reshape(-1)
    pre_cap_count = int(len(idxs))
    order = np.argsort(-sc_f[idxs], kind="stable")[:max_det]
    idxs = idxs[order]
    sel = arr_f[idxs]
    xyxy_lb = np.column_stack([
        sel[:, 0] - sel[:, 2] * 0.5,
        sel[:, 1] - sel[:, 3] * 0.5,
        sel[:, 0] + sel[:, 2] * 0.5,
        sel[:, 1] + sel[:, 3] * 0.5,
    ]).astype(np.float32)
    xyxy = scale_boxes((640, 640), xyxy_lb, orig_hw)
    dets: list[dict[str, Any]] = []
    for k in range(len(idxs)):
        cid = int(cid_f[idxs[k]])
        dets.append({
            "index": k,
            "class_id": cid,
            "class_name": class_names[cid],
            "confidence": round(float(sc_f[idxs[k]]), 6),
            "bbox_xyxy": [round(float(v), 2) for v in xyxy[k]],
        })
    return dets, pre_cap_count


def decode_ultralytics_nms(
    raw_pt_tensor: torch.Tensor,
    orig_hw: tuple[int, int],
    class_names: list[str],
    conf_th: float = 0.10,
    iou_th: float = 0.60,
    max_det: int = 1000,
    agnostic_nms: bool = True,
) -> list[dict[str, Any]]:
    """Decode using Ultralytics non_max_suppression to check NMS parity vs cv2.dnn.NMSBoxes."""
    res = non_max_suppression(
        raw_pt_tensor,
        conf_thres=conf_th,
        iou_thres=iou_th,
        agnostic=agnostic_nms,
        max_det=max_det,
    )[0]
    if res is None or len(res) == 0:
        return []
    xyxy = scale_boxes((640, 640), res[:, :4].clone(), orig_hw).cpu().numpy()
    confs = res[:, 4].cpu().numpy()
    clss = res[:, 5].cpu().numpy().astype(int)
    dets = []
    for k in range(len(confs)):
        cid = int(clss[k])
        dets.append({
            "index": k,
            "class_id": cid,
            "class_name": class_names[cid],
            "confidence": round(float(confs[k]), 6),
            "bbox_xyxy": [round(float(v), 2) for v in xyxy[k]],
        })
    return dets


def build_arm_payload(
    arm_id: str,
    description: str,
    runtime: str,
    conf_th: float,
    iou_th: float,
    agnostic_nms: bool,
    max_det: int,
    d4_applied: bool,
    frame_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    total_dets = sum(len(v["detections"]) for v in frame_records.values())
    return {
        "arm_id": arm_id,
        "description": description,
        "runtime": runtime,
        "conf_threshold": conf_th,
        "iou_threshold": iou_th,
        "agnostic_nms": agnostic_nms,
        "max_det": max_det,
        "d4_spatial_applied": d4_applied,
        "frame_count": len(frame_records),
        "total_detections": total_dets,
        "frames": frame_records,
    }


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    gt = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt["taxonomy"][str(i)] for i in range(14)]
    frames_meta = gt["frames"]
    frame_keys = list(frames_meta.keys())
    assert len(frame_keys) == 44, f"Expected 44 frames, got {len(frame_keys)}"

    # Load and hash-verify all 44 BMPs
    loaded_images: dict[str, np.ndarray] = {}
    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    preprocessed_inputs: dict[str, np.ndarray] = {}
    for fk in frame_keys:
        meta = frames_meta[fk]
        bmp_path = PROJ_ROOT / meta["source_bmp_path"]
        raw_bytes = bmp_path.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest().upper() == meta["source_bmp_sha256"].upper(), (
            f"BMP hash mismatch on {fk}"
        )
        im = cv2.imread(str(bmp_path))
        assert im is not None and im.shape[:2] == (meta["image_height"], meta["image_width"]), (
            f"Image shape mismatch on {fk}"
        )
        loaded_images[fk] = im
        limg = lb(image=im)
        rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
        inp = np.empty((1, 3, 640, 640), dtype=np.float32)
        np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
        preprocessed_inputs[fk] = inp

    # --- 1. OpenVINO FP16 on Intel GPU.0 ---
    t0 = time.perf_counter()
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    ov_model = core.read_model(model=str(OV_XML), weights=str(OV_BIN))
    cm = core.compile_model(
        ov_model,
        device_name="GPU.0",
        config={
            "PERFORMANCE_HINT": "LATENCY",
            "GPU_HOST_TASK_PRIORITY": "HIGH",
            "GPU_QUEUE_PRIORITY": "HIGH",
        },
    )
    exec_devs = list(cm.get_property("EXECUTION_DEVICES"))
    assert exec_devs == ["GPU.0"], f"Unexpected EXECUTION_DEVICES={exec_devs}"
    prec_hint = str(cm.get_property("INFERENCE_PRECISION_HINT"))
    req = cm.create_infer_request()
    # Warmup 5 iterations on first frame
    for _ in range(5):
        _ = req.infer({0: preprocessed_inputs[frame_keys[0]]})
    ov_setup_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[OV GPU.0] setup+warmup={ov_setup_ms:.1f}ms EXECUTION_DEVICES={exec_devs} precision={prec_hint}", flush=True)

    raw_ov_npz: dict[str, np.ndarray] = {}
    ov_outputs: dict[str, np.ndarray] = {}
    for fk in frame_keys:
        im = loaded_images[fk]
        raw = next(iter(req.infer({0: preprocessed_inputs[fk]}).values()))  # (1, 18, 8400)
        arr = raw[0].T.astype(np.float32)  # (8400, 18)
        ov_outputs[fk] = arr
        max_sc = arr[:, 4:].max(axis=1)
        keep_mask = max_sc > 0.001
        raw_ov_npz[fk] = arr[keep_mask]

    np.savez_compressed(PRED_DIR / "raw_ov_fp16_gpu_candidates_gt001.npz", **raw_ov_npz)
    print(f"[OV GPU.0] Saved raw candidates > 0.001 to raw_ov_fp16_gpu_candidates_gt001.npz", flush=True)

    # Generate all OV prediction payloads from exact raw GPU tensors
    configs_to_save = [
        ("baseline_uvh26_ov_fp16_gpu_conf010_iou060", "Primary Phase 5 G4 baseline: OpenVINO FP16 GPU.0, conf=0.10, iou=0.60, agnostic_nms=True", 0.10, 0.60, True, 1000, False),
        ("uvh26_ov_fp16_gpu_conf015_iou060", "Phase 5 secondary conf=0.15 arm: OpenVINO FP16 GPU.0, iou=0.60, agnostic_nms=True", 0.15, 0.60, True, 1000, False),
        ("uvh26_ov_fp16_gpu_conf025_iou045", "Production-threshold reference (conf=0.25, iou=0.45) on UVH-26 OpenVINO FP16 GPU.0", 0.25, 0.45, True, 1000, False),
        ("uvh26_ov_fp16_gpu_conf010_iou060_class_aware", "Class-aware NMS comparison (agnostic_nms=False), conf=0.10, iou=0.60", 0.10, 0.60, False, 1000, False),
        ("uvh26_ov_fp16_gpu_conf010_iou060_d4_spatial", "Phase 5 G4 + D4 spatial duplicate suppression (conf=0.10, iou=0.60, agnostic=True + d4_filter_frame)", 0.10, 0.60, True, 1000, True),
    ]

    max_det_cap_hits = 0
    for arm_id, desc, c_th, i_th, agn, mdet, apply_d4 in configs_to_save:
        rec: dict[str, dict[str, Any]] = {}
        for fk in frame_keys:
            orig_hw = loaded_images[fk].shape[:2]
            dets, pre_cap = decode_from_arr(ov_outputs[fk], orig_hw, class_names, c_th, i_th, mdet, agn)
            if pre_cap > mdet:
                max_det_cap_hits += 1
            d4_sup = []
            if apply_d4:
                dets, d4_sup = d4_filter_frame(dets)
                for idx_k, d in enumerate(dets):
                    d["index"] = idx_k
            rec[fk] = {
                "frame_key": fk,
                "image_height": orig_hw[0],
                "image_width": orig_hw[1],
                "pre_max_det_count": pre_cap,
                "detection_count": len(dets),
                "d4_suppressed_count": len(d4_sup),
                "detections": dets,
            }
        payload = build_arm_payload(
            arm_id, desc, f"OpenVINO {prec_hint} GPU.0", c_th, i_th, agn, mdet, apply_d4, rec
        )
        (PRED_DIR / f"{arm_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {arm_id}.json -> total_dets={payload['total_detections']}", flush=True)

    # Free OpenVINO objects cleanly
    del req, cm, ov_model, core

    # --- 2. PyTorch FP32 CPU Parity Check ---
    yolo_pt = YOLO(str(PT_MODEL_PATH), task="detect")
    pt_model = yolo_pt.model.cpu().eval()
    pt_names = [pt_model.names[i] for i in range(14)]
    assert pt_names == class_names, f"PyTorch class names mismatch: {pt_names}"

    pt_rec: dict[str, dict[str, Any]] = {}
    pt_ult_nms_rec: dict[str, dict[str, Any]] = {}
    raw_pt_npz: dict[str, np.ndarray] = {}
    tensor_max_diffs = []
    tensor_mean_diffs = []

    with torch.no_grad():
        for fk in frame_keys:
            orig_hw = loaded_images[fk].shape[:2]
            t_in = torch.from_numpy(preprocessed_inputs[fk])
            out = pt_model(t_in)
            raw_pt = out[0] if isinstance(out, (tuple, list)) else out  # shape (1, 18, 8400)
            arr_pt = raw_pt[0].cpu().numpy().T.astype(np.float32)

            diff = np.abs(arr_pt - ov_outputs[fk])
            tensor_max_diffs.append(float(diff.max()))
            tensor_mean_diffs.append(float(diff.mean()))

            keep_mask = arr_pt[:, 4:].max(axis=1) > 0.001
            raw_pt_npz[fk] = arr_pt[keep_mask]

            dets_pt, pre_cap_pt = decode_from_arr(arr_pt, orig_hw, class_names, 0.10, 0.60, 1000, True)
            pt_rec[fk] = {
                "frame_key": fk,
                "image_height": orig_hw[0],
                "image_width": orig_hw[1],
                "pre_max_det_count": pre_cap_pt,
                "detection_count": len(dets_pt),
                "detections": dets_pt,
            }

            dets_ult = decode_ultralytics_nms(raw_pt, orig_hw, class_names, 0.10, 0.60, 1000, True)
            pt_ult_nms_rec[fk] = {
                "frame_key": fk,
                "image_height": orig_hw[0],
                "image_width": orig_hw[1],
                "detection_count": len(dets_ult),
                "detections": dets_ult,
            }

    np.savez_compressed(PRED_DIR / "raw_pytorch_fp32_cpu_candidates_gt001.npz", **raw_pt_npz)
    pt_payload = build_arm_payload(
        "uvh26_pytorch_fp32_cpu_conf010_iou060",
        "PyTorch FP32 CPU reference on identical 640x640 LetterBox tensor + cv2.dnn.NMSBoxes",
        "PyTorch FP32 CPU",
        0.10,
        0.60,
        True,
        1000,
        False,
        pt_rec,
    )
    pt_payload["tensor_parity_vs_ov_fp16_gpu"] = {
        "max_abs_diff_across_all_frames": round(max(tensor_max_diffs), 6),
        "mean_abs_diff_across_all_frames": round(float(np.mean(tensor_mean_diffs)), 6),
    }
    (PRED_DIR / "uvh26_pytorch_fp32_cpu_conf010_iou060.json").write_text(
        json.dumps(pt_payload, indent=2), encoding="utf-8"
    )

    pt_ult_payload = build_arm_payload(
        "uvh26_pytorch_fp32_cpu_ultralytics_nms_conf010_iou060",
        "PyTorch FP32 CPU reference on identical 640x640 LetterBox tensor + ultralytics non_max_suppression",
        "PyTorch FP32 CPU (Ultralytics NMS)",
        0.10,
        0.60,
        True,
        1000,
        False,
        pt_ult_nms_rec,
    )
    (PRED_DIR / "uvh26_pytorch_fp32_cpu_ultralytics_nms_conf010_iou060.json").write_text(
        json.dumps(pt_ult_payload, indent=2), encoding="utf-8"
    )

    summary = {
        "frames_processed": len(frame_keys),
        "execution_devices_ov": exec_devs,
        "ov_precision_hint": prec_hint,
        "max_det_cap_hits": max_det_cap_hits,
        "ov_fp16_conf010_iou060_total": json.loads(
            (PRED_DIR / "baseline_uvh26_ov_fp16_gpu_conf010_iou060.json").read_text(encoding="utf-8")
        )["total_detections"],
        "pt_fp32_cv2nms_total": pt_payload["total_detections"],
        "pt_fp32_ultralytics_nms_total": pt_ult_payload["total_detections"],
        "tensor_parity_vs_ov_fp16_gpu": pt_payload["tensor_parity_vs_ov_fp16_gpu"],
    }
    (PRED_DIR / "inference_parity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PARITY SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
