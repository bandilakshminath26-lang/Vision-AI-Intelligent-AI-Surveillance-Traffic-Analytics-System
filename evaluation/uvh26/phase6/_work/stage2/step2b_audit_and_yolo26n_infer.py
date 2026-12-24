"""Phase 6 Stage 2 Step 2b: Preflight Integrity, Full Model Config Audit, & YOLO26n Inference.

Executes Stage 2 strictly in audit order:
1. Preflight check: verifies 277 protected Stage 0 files + 60 Stage 1 deliverables BEFORE running.
2. Logs actions to `stage2/logs/stage2_execution.log`.
3. Builds `stage2/model_configuration_audit.json` covering UVH-26 & YOLO26n (.pt + OpenVINO IR),
   production Balanced/ObjectDetector parameters, preprocessing policies, and taxonomy mapping.
4. Runs YOLO26n across all 44 Stage 1 frames on:
   - OpenVINO GPU.0 (`models/object_detection/yolo26n_640_openvino_model`), verifying EXECUTION_DEVICES == ['GPU.0']
   - PyTorch FP32 CPU (`models/object_detection/yolo26n.pt`), both static 640x640 (`rect=False`) and rectangular (`rect=True`)
5. Saves:
   - `stage2/predictions/raw_yolo26n_ov_gpu_candidates_gt001.npz`
   - `stage2/yolo26n_predictions.json`
   - `stage2/uvh26_predictions.json` (canonical Stage 2 prediction deliverable)
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"

import cv2
import numpy as np
import openvino as ov
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir(), f"Unexpected PROJ_ROOT: {PROJ_ROOT}"

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE1_DIR = PHASE6_DIR / "annotations"
MANIFEST_DIR = PHASE6_DIR / "manifests"
STAGE2_DIR = PHASE6_DIR / "stage2"
PRED_DIR = STAGE2_DIR / "predictions"
LOG_DIR = STAGE2_DIR / "logs"
OV_CACHE_DIR = STAGE2_DIR / "ov_cache"

YOLO26N_PT = PROJ_ROOT / "models" / "object_detection" / "yolo26n.pt"
YOLO26N_OV_DIR = PROJ_ROOT / "models" / "object_detection" / "yolo26n_640_openvino_model"
YOLO26N_OV_XML = YOLO26N_OV_DIR / "yolo26n.xml"
YOLO26N_OV_BIN = YOLO26N_OV_DIR / "yolo26n.bin"
YOLO26N_OV_META = YOLO26N_OV_DIR / "metadata.yaml"

UVH26_PT = PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
UVH26_OV_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
UVH26_OV_XML = UVH26_OV_DIR / "UVH-26-MV-YOLOv11-S.xml"
UVH26_OV_BIN = UVH26_OV_DIR / "UVH-26-MV-YOLOv11-S.bin"

VEHICLE_CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ROAD_VEHICLE_WITH_BIKE = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ALL_ROAD_CLASS_IDS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

COCO_TO_COARSE = {
    "car": "passenger_vehicle",
    "motorcycle": "two_wheeler",
    "bicycle": "two_wheeler",
    "bus": "heavy_commercial",
    "truck": "heavy_commercial",
    "person": "confounder_person",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def log_event(log_file: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {msg}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def collect_stage0_records(obj: Any, out: dict[str, str]) -> None:
    if isinstance(obj, dict):
        if "rel_path" in obj and "sha256" in obj:
            out[obj["rel_path"]] = str(obj["sha256"]).upper()
        for v in obj.values():
            collect_stage0_records(v, out)
    elif isinstance(obj, list):
        for item in obj:
            collect_stage0_records(item, out)


def decode_coco_from_arr(
    arr: np.ndarray,
    orig_hw: tuple[int, int],
    coco_names: dict[int, str],
    allowed_cids: set[int] | None,
    conf_th: float,
    iou_th: float = 0.45,
    max_det: int = 300,
    agnostic_nms: bool = False,
) -> list[dict[str, Any]]:
    """Decode `(N, 84)` YOLO26n raw outputs with optional class subset filtering + cv2.dnn.NMSBoxes."""
    cls_scores = arr[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(arr)), cls_ids]
    mask = scores > conf_th
    if allowed_cids is not None:
        cid_mask = np.isin(cls_ids, list(allowed_cids))
        mask = mask & cid_mask
    if not np.any(mask):
        return []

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
        return []
    idxs = np.array(idxs).reshape(-1)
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

    dets = []
    for k in range(len(idxs)):
        cid = int(cid_f[idxs[k]])
        cname = coco_names[cid]
        dets.append({
            "index": k,
            "class_id": cid,
            "class_name": cname,
            "coarse_group": COCO_TO_COARSE.get(cname, "other_coco"),
            "is_vehicle": cid in VEHICLE_CLASS_IDS,
            "confidence": round(float(sc_f[idxs[k]]), 6),
            "bbox_xyxy": [round(float(v), 2) for v in xyxy[k]],
        })
    return dets


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "stage2_execution.log"
    log_event(log_file, "=== STAGE 2 PREFLIGHT & YOLO26N AUDIT START ===")

    # 1. Verify Stage 0 (277) + Stage 1 (60) BEFORE execution
    s0 = json.loads((MANIFEST_DIR / "stage0_integrity_manifest.json").read_text(encoding="utf-8"))
    s1 = json.loads((MANIFEST_DIR / "stage1_integrity_manifest.json").read_text(encoding="utf-8"))
    prot_map: dict[str, str] = {}
    collect_stage0_records(s0, prot_map)
    for rel, exp in prot_map.items():
        act = sha256_file(PROJ_ROOT / rel)
        assert act == exp, f"Preflight Stage 0 mismatch on {rel}"
    for rec in s1["stage1_deliverables"]:
        act = sha256_file(PROJ_ROOT / rec["rel_path"])
        assert act == str(rec["sha256"]).upper(), f"Preflight Stage 1 mismatch on {rec['rel_path']}"
    log_event(log_file, f"Preflight verified: {len(prot_map)} Stage 0 protected files & {len(s1['stage1_deliverables'])} Stage 1 deliverables intact.")

    gt = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    frames_meta = gt["frames"]
    frame_keys = list(frames_meta.keys())
    assert len(frame_keys) == 44

    # 2. Load images + build LetterBox inputs
    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    imgs_bgr: dict[str, np.ndarray] = {}
    inputs_f32: dict[str, np.ndarray] = {}
    for fk in frame_keys:
        meta = frames_meta[fk]
        bp = PROJ_ROOT / meta["source_bmp_path"]
        assert sha256_file(bp) == meta["source_bmp_sha256"].upper()
        im = cv2.imread(str(bp))
        assert im is not None and (im.shape[1], im.shape[0]) == (meta["image_width"], meta["image_height"])
        imgs_bgr[fk] = im
        limg = lb(image=im)
        rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
        inp = np.empty((1, 3, 640, 640), dtype=np.float32)
        np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
        inputs_f32[fk] = inp

    # 3. Inspect UVH-26 and YOLO26n + create model_configuration_audit.json
    uvh_pt = YOLO(str(UVH26_PT), task="detect")
    y26_pt = YOLO(str(YOLO26N_PT), task="detect")
    coco_names = {int(k): str(v) for k, v in y26_pt.model.names.items()}
    uvh_names = {int(k): str(v) for k, v in uvh_pt.model.names.items()}

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    y26_ov_model = core.read_model(model=str(YOLO26N_OV_XML), weights=str(YOLO26N_OV_BIN))
    y26_cm = core.compile_model(
        y26_ov_model,
        device_name="GPU.0",
        config={"PERFORMANCE_HINT": "LATENCY", "GPU_HOST_TASK_PRIORITY": "HIGH", "GPU_QUEUE_PRIORITY": "HIGH"},
    )
    y26_exec_devs = list(y26_cm.get_property("EXECUTION_DEVICES"))
    assert y26_exec_devs == ["GPU.0"], f"YOLO26n OpenVINO GPU fallback! devs={y26_exec_devs}"
    y26_prec = str(y26_cm.get_property("INFERENCE_PRECISION_HINT"))
    y26_req = y26_cm.create_infer_request()
    for _ in range(5):
        _ = y26_req.infer({0: inputs_f32[frame_keys[0]]})

    snap = json.loads((STAGE2_DIR / "config_snapshot.json").read_text(encoding="utf-8"))
    model_audit = {
        "audit_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "preflight_note": (
            "Stage 1 integrity manifest verified at evaluation/uvh26/phase6/manifests/stage1_integrity_manifest.json "
            "(277 Stage 0 protected files + 60 Stage 1 deliverables intact; revision 1.1.2, protocol v1.1)."
        ),
        "primary_candidate_uvh26": {
            "model_name": "UVH-26-MV-YOLOv11-S",
            "architecture": "Ultralytics YOLOv11-S (Detect head, end2end=False, 319 modules, 9,433,210 params)",
            "pytorch_checkpoint": "models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
            "pytorch_sha256": sha256_file(UVH26_PT),
            "pytorch_bytes": UVH26_PT.stat().st_size,
            "openvino_ir_dir": "evaluation/uvh26/intel_gpu/UVH-26-MV-YOLOv11-S_openvino_model",
            "openvino_xml_sha256": sha256_file(UVH26_OV_XML),
            "openvino_bin_sha256": sha256_file(UVH26_OV_BIN),
            "openvino_ir_precision": "FP16 (quantize=16)",
            "input_tensor": "[1, 3, 640, 640] float32 BGR->RGB /255.0 static LetterBox(auto=False)",
            "output_tensor": "[1, 18, 8400] float32 (4 box + 14 classes)",
            "class_count": len(uvh_names),
            "class_names": uvh_names,
            "operating_baseline_phase5_g4": {
                "device": "GPU.0",
                "conf_threshold": 0.10,
                "iou_threshold": 0.60,
                "agnostic_nms": True,
                "max_det": 1000,
                "nms_impl": "cv2.dnn.NMSBoxes",
            },
            "coordinate_convention": "XYXY original standardized pixels via scale_boxes((640,640), xyxy_lb, orig_hw)",
        },
        "reference_baseline_yolo26n": {
            "model_name": "YOLO26n (Production Balanced ObjectDetector)",
            "architecture": f"Ultralytics YOLO26n ({type(y26_pt.model.model[-1]).__name__}, end2end={getattr(y26_pt.model, 'end2end', None)}, {sum(p.numel() for p in y26_pt.model.parameters()):,} params)",
            "pytorch_checkpoint": "models/object_detection/yolo26n.pt",
            "pytorch_sha256": sha256_file(YOLO26N_PT),
            "pytorch_bytes": YOLO26N_PT.stat().st_size,
            "openvino_ir_dir": "models/object_detection/yolo26n_640_openvino_model",
            "openvino_xml_sha256": sha256_file(YOLO26N_OV_XML),
            "openvino_bin_sha256": sha256_file(YOLO26N_OV_BIN),
            "openvino_metadata_sha256": sha256_file(YOLO26N_OV_META),
            "openvino_exec_devices": y26_exec_devs,
            "openvino_compiled_precision": y26_prec,
            "input_tensor": "[1, 3, 640, 640] float32 static LetterBox(auto=False)",
            "output_tensor": "[1, 84, 8400] float32 (4 box + 80 COCO classes)",
            "class_count": len(coco_names),
            "production_balanced_config_src": {
                "source_files": ["src/pipeline.py (PROCESSING_MODE_CONFIGS['balanced'])", "src/object_detector.py"],
                "obj_imgsz": 640,
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "agnostic_nms": False,
                "max_det": 300,
                "vehicle_class_ids": VEHICLE_CLASS_IDS,
                "all_road_class_ids_with_bicycle_person": ALL_ROAD_CLASS_IDS,
            },
            "preprocessing_difference_note": (
                "Static OpenVINO yolo26n_640_openvino_model (used when accel_backend=INTEL_GPU) forces 640x640 square LetterBox(auto=False), "
                "whereas PyTorch yolo26n.pt via Ultralytics predict() defaults to rectangular LetterBox(auto=True, stride=32, 384x640 on 960x540 frames). "
                "Both static 640x640 OpenVINO GPU.0 and PyTorch rect=True / rect=False are measured without forcing artificial uniformity."
            ),
            "coco_to_stage1_coarse_mapping": {
                "car (2)": "passenger_vehicle",
                "motorcycle (3)": "two_wheeler",
                "bicycle (1)": "two_wheeler (excluded from ObjectDetector.VEHICLE_CLASS_IDS, evaluated separately)",
                "bus (5)": "heavy_commercial",
                "truck (7)": "heavy_commercial",
                "three_wheeler": "UNREPRESENTED_IN_COCO (no auto-rickshaw class in 80 COCO labels)",
            },
        },
        "stage1_frozen_dataset": snap["dataset_verification"],
        "production_app_status": snap["production_app_status"],
    }
    (STAGE2_DIR / "model_configuration_audit.json").write_text(json.dumps(model_audit, indent=2), encoding="utf-8")
    log_event(log_file, f"Saved model_configuration_audit.json | YOLO26n OV GPU devs={y26_exec_devs}, prec={y26_prec}")

    # 4. Run YOLO26n OpenVINO GPU.0 across all 44 frames
    y26_ov_outputs: dict[str, np.ndarray] = {}
    y26_ov_npz: dict[str, np.ndarray] = {}
    road_cids_arr = list(ALL_ROAD_CLASS_IDS.keys())  # {0,1,2,3,5,7}

    for fk in frame_keys:
        raw = next(iter(y26_req.infer({0: inputs_f32[fk]}).values()))  # (1, 84, 8400)
        arr = raw[0].T.astype(np.float32)  # (8400, 84)
        y26_ov_outputs[fk] = arr
        road_max = arr[:, 4 + np.array(road_cids_arr)].max(axis=1)
        all_max = arr[:, 4:].max(axis=1)
        y26_ov_npz[fk] = arr[(road_max > 0.002) | (all_max > 0.05)]

    np.savez_compressed(PRED_DIR / "raw_yolo26n_ov_gpu_candidates_gt002.npz", **y26_ov_npz)
    log_event(log_file, "Saved YOLO26n OpenVINO GPU raw candidates NPZ across 44 frames.")

    # Release OpenVINO cleanly in strict reverse dependency order
    del y26_req
    gc.collect()
    del y26_cm
    gc.collect()
    del y26_ov_model
    gc.collect()
    del core
    gc.collect()

    # Decode YOLO26n operating arms from OV GPU outputs
    y26_arms_spec = [
        ("yolo26n_prod_balanced_ov_gpu_conf025_iou045_veh", "Production YOLO26n OpenVINO GPU.0 VEHICLE_CLASS_IDS={2,3,5,7}, conf=0.25, iou=0.45, max_det=300", set(VEHICLE_CLASS_IDS.keys()), 0.25, 0.45, 300, False),
        ("yolo26n_ov_gpu_conf025_iou045_veh_plus_bike", "YOLO26n OpenVINO GPU.0 {1:bicycle,2:car,3:moto,5:bus,7:truck}, conf=0.25, iou=0.45, max_det=300", set(ROAD_VEHICLE_WITH_BIKE.keys()), 0.25, 0.45, 300, False),
        ("yolo26n_ov_gpu_conf010_iou060_veh_plus_bike", "YOLO26n matched-threshold sensitivity {1,2,3,5,7}, conf=0.10, iou=0.60, max_det=1000", set(ROAD_VEHICLE_WITH_BIKE.keys()), 0.10, 0.60, 1000, False),
        ("yolo26n_ov_gpu_conf025_iou045_all_road_incl_person", "YOLO26n {0:person,1,2,3,5,7}, conf=0.25, iou=0.45 (confounder check)", set(ALL_ROAD_CLASS_IDS.keys()), 0.25, 0.45, 300, False),
    ]
    y26_arms_out: dict[str, Any] = {}
    for arm_id, desc, cset, c_th, i_th, mdet, agn in y26_arms_spec:
        frec = {}
        tot = 0
        for fk in frame_keys:
            dets = decode_coco_from_arr(y26_ov_outputs[fk], imgs_bgr[fk].shape[:2], coco_names, cset, c_th, i_th, mdet, agn)
            tot += len(dets)
            frec[fk] = {"frame_key": fk, "detection_count": len(dets), "detections": dets}
        y26_arms_out[arm_id] = {
            "arm_id": arm_id,
            "description": desc,
            "conf_threshold": c_th,
            "iou_threshold": i_th,
            "agnostic_nms": agn,
            "max_det": mdet,
            "total_detections": tot,
            "frames": frec,
        }
        log_event(log_file, f"YOLO26n arm {arm_id}: total_detections={tot}")

    # 5. PyTorch CPU YOLO26n parity (rect=True native Ultralytics & static 640x640)
    pt_static_rec, pt_rect_rec = {}, {}
    pt_max_diffs, pt_mean_diffs = [], []
    y26_cpu = y26_pt.model.cpu().eval()
    with torch.no_grad():
        for fk in frame_keys:
            im = imgs_bgr[fk]
            out_pt = y26_cpu(torch.from_numpy(inputs_f32[fk]))
            raw_pt = out_pt[0] if isinstance(out_pt, (tuple, list)) else out_pt
            arr_pt = raw_pt[0].cpu().numpy().T.astype(np.float32)
            diff = np.abs(arr_pt - y26_ov_outputs[fk])
            pt_max_diffs.append(float(diff.max()))
            pt_mean_diffs.append(float(diff.mean()))
            dets_st = decode_coco_from_arr(arr_pt, im.shape[:2], coco_names, set(VEHICLE_CLASS_IDS.keys()), 0.25, 0.45, 300, False)
            pt_static_rec[fk] = {"frame_key": fk, "detection_count": len(dets_st), "detections": dets_st}

            res_rect = y26_pt.predict(source=im, conf=0.25, iou=0.45, imgsz=640, classes=list(VEHICLE_CLASS_IDS.keys()), device="cpu", max_det=300, rect=True, verbose=False)[0]
            dets_rt = []
            if res_rect.boxes is not None and len(res_rect.boxes) > 0:
                xy = res_rect.boxes.xyxy.cpu().numpy()
                cf = res_rect.boxes.conf.cpu().numpy()
                cl = res_rect.boxes.cls.cpu().numpy().astype(int)
                for k in range(len(cf)):
                    cid = int(cl[k])
                    cname = coco_names[cid]
                    dets_rt.append({
                        "index": k,
                        "class_id": cid,
                        "class_name": cname,
                        "coarse_group": COCO_TO_COARSE.get(cname, "other_coco"),
                        "is_vehicle": True,
                        "confidence": round(float(cf[k]), 6),
                        "bbox_xyxy": [round(float(v), 2) for v in xy[k]],
                    })
            pt_rect_rec[fk] = {"frame_key": fk, "detection_count": len(dets_rt), "detections": dets_rt}

    y26_arms_out["yolo26n_pytorch_fp32_static640_conf025_iou045_veh"] = {
        "arm_id": "yolo26n_pytorch_fp32_static640_conf025_iou045_veh",
        "description": "PyTorch FP32 CPU static 640x640 parity check",
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "agnostic_nms": False,
        "max_det": 300,
        "total_detections": sum(v["detection_count"] for v in pt_static_rec.values()),
        "frames": pt_static_rec,
    }
    y26_arms_out["yolo26n_pytorch_fp32_rect_true_conf025_iou045_veh"] = {
        "arm_id": "yolo26n_pytorch_fp32_rect_true_conf025_iou045_veh",
        "description": "PyTorch FP32 CPU native Ultralytics predict(rect=True, imgsz=640) production CPU path",
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "agnostic_nms": False,
        "max_det": 300,
        "total_detections": sum(v["detection_count"] for v in pt_rect_rec.values()),
        "frames": pt_rect_rec,
    }

    y26_payload = {
        "detector": "YOLO26n",
        "execution_devices_ov": y26_exec_devs,
        "ov_compiled_precision": y26_prec,
        "tensor_parity_ov_vs_pt_fp32": {
            "max_abs_diff": round(max(pt_max_diffs), 6),
            "mean_abs_diff": round(float(np.mean(pt_mean_diffs)), 6),
        },
        "primary_arm_id": "yolo26n_prod_balanced_ov_gpu_conf025_iou045_veh",
        "arms": y26_arms_out,
    }
    (STAGE2_DIR / "yolo26n_predictions.json").write_text(json.dumps(y26_payload, indent=2), encoding="utf-8")
    log_event(log_file, f"Saved yolo26n_predictions.json | pt_static={y26_arms_out['yolo26n_pytorch_fp32_static640_conf025_iou045_veh']['total_detections']} | pt_rect={y26_arms_out['yolo26n_pytorch_fp32_rect_true_conf025_iou045_veh']['total_detections']}")

    # 6. Write canonical uvh26_predictions.json consolidating existing OV baseline + comparison arms cleanly
    uvh_base = json.loads((PRED_DIR / "baseline_uvh26_ov_fp16_gpu_conf010_iou060.json").read_text(encoding="utf-8"))
    uvh_c015 = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf015_iou060.json").read_text(encoding="utf-8"))
    uvh_c025 = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf025_iou045.json").read_text(encoding="utf-8"))
    uvh_ca = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf010_iou060_class_aware.json").read_text(encoding="utf-8"))
    uvh_d4 = json.loads((PRED_DIR / "uvh26_ov_fp16_gpu_conf010_iou060_d4_spatial.json").read_text(encoding="utf-8"))
    uvh_pt = json.loads((PRED_DIR / "uvh26_pytorch_fp32_cpu_conf010_iou060.json").read_text(encoding="utf-8"))
    uvh_canon = {
        "detector": "UVH-26-MV-YOLOv11-S",
        "primary_arm_id": uvh_base["arm_id"],
        "arms": {
            uvh_base["arm_id"]: uvh_base,
            uvh_c015["arm_id"]: uvh_c015,
            uvh_c025["arm_id"]: uvh_c025,
            uvh_ca["arm_id"]: uvh_ca,
            uvh_d4["arm_id"]: uvh_d4,
            uvh_pt["arm_id"]: uvh_pt,
        },
    }
    (STAGE2_DIR / "uvh26_predictions.json").write_text(json.dumps(uvh_canon, indent=2), encoding="utf-8")
    log_event(log_file, "Saved canonical stage2/uvh26_predictions.json")
    log_event(log_file, "=== STAGE 2 STEP 2B COMPLETE ===")


if __name__ == "__main__":
    main()
