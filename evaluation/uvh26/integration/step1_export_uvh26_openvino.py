"""Step 1: Export UVH-26-MV-YOLOv11-S (.pt -> .onnx -> OpenVINO IR FP16) and verify numerical parity."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import openvino as ov
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.ops import scale_boxes

PROJ_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJ_ROOT))

PT_PATH = PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
ONNX_PATH = PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.onnx"
OV_DIR = PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S_640_openvino_model"
OUT_JSON = PROJ_ROOT / "evaluation" / "uvh26" / "integration" / "openvino_export_and_parity.json"

EXPECTED_PT_SHA256 = "12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150"

_GT_DOC = json.loads(
    (PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations" / "phase6_detection_gt_v1.json").read_text(encoding="utf-8")
)
TEST_IMAGES = [
    PROJ_ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg",
    PROJ_ROOT / _GT_DOC["frames"]["V1_urban_gantry__F0030"]["source_bmp_path"],
    PROJ_ROOT / _GT_DOC["frames"]["V2_highway_street_60fps__F0030"]["source_bmp_path"],
    PROJ_ROOT / _GT_DOC["frames"]["V3_dense_auto_junction__F0035"]["source_bmp_path"],
    PROJ_ROOT / _GT_DOC["frames"]["V5_portrait_dense_market__F0015"]["source_bmp_path"],
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def letterbox_640(img_bgr: np.ndarray) -> np.ndarray:
    th, tw = 640, 640
    oh, ow = img_bgr.shape[:2]
    r = min(th / oh, tw / ow)
    nw, nh = int(round(ow * r)), int(round(oh * r))
    dw, dh = (tw - nw) / 2.0, (th - nh) / 2.0
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (ow, oh) != (nw, nh) else img_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(blob[None, ...])


def compute_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (ua + ub - inter)) if (ua + ub - inter) > 0.0 else 0.0


def match_detections(ref: list[dict[str, Any]], cand: list[dict[str, Any]]) -> dict[str, Any]:
    matched_iou_05 = 0
    matched_iou_09 = 0
    matched_iou_099 = 0
    same_cls = 0
    ious = []
    conf_diffs = []
    used: set[int] = set()
    for r in ref:
        best_j = -1
        best_iou = 0.0
        for j, c in enumerate(cand):
            if j in used:
                continue
            iou = compute_iou(r["bbox_xyxy"], c["bbox_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= 0.50:
            used.add(best_j)
            matched_iou_05 += 1
            if best_iou >= 0.90:
                matched_iou_09 += 1
            if best_iou >= 0.99:
                matched_iou_099 += 1
            if ref_cls := r["class_id"] == cand[best_j]["class_id"]:
                same_cls += 1
            ious.append(best_iou)
            conf_diffs.append(abs(r["confidence"] - cand[best_j]["confidence"]))
    n_ref = len(ref)
    return {
        "ref_count": n_ref,
        "cand_count": len(cand),
        "matched_iou_05": matched_iou_05,
        "matched_iou_09": matched_iou_09,
        "matched_iou_099": matched_iou_099,
        "same_class_matches": same_cls,
        "mean_matched_iou": round(float(np.mean(ious)), 6) if ious else 0.0,
        "mean_conf_abs_diff": round(float(np.mean(conf_diffs)), 6) if conf_diffs else 0.0,
        "max_conf_abs_diff": round(float(np.max(conf_diffs)), 6) if conf_diffs else 0.0,
    }


def extract_yolo_dets(yolo_model: YOLO, img_bgr: np.ndarray, device: str, conf: float = 0.25) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    res = yolo_model.predict(source=img_bgr, conf=conf, iou=0.60, agnostic_nms=True, imgsz=640, device=device, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000.0
    out = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for i in range(len(xyxy)):
            out.append({
                "class_id": int(clss[i]),
                "class_name": yolo_model.names[int(clss[i])],
                "confidence": float(confs[i]),
                "bbox_xyxy": [float(v) for v in xyxy[i]],
            })
    out.sort(key=lambda d: d["confidence"], reverse=True)
    return out, ms


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    assert PT_PATH.exists(), f"Missing checkpoint: {PT_PATH}"
    pt_sha = sha256_file(PT_PATH)
    pt_size = PT_PATH.stat().st_size
    assert pt_sha == EXPECTED_PT_SHA256, f"SHA mismatch: {pt_sha} != {EXPECTED_PT_SHA256}"

    # 1. Inspect PyTorch checkpoint
    t_load0 = time.perf_counter()
    pt_model = YOLO(str(PT_PATH), task="detect")
    pt_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    class_names = {int(k): str(v) for k, v in pt_model.names.items()}
    assert len(class_names) == 14

    # 2. Export PyTorch -> ONNX (static batch=1, 640x640)
    t_onnx0 = time.perf_counter()
    exported_onnx = Path(pt_model.export(format="onnx", imgsz=640, simplify=True, dynamic=False))
    if exported_onnx.resolve() != ONNX_PATH.resolve():
        ONNX_PATH.write_bytes(exported_onnx.read_bytes())
    onnx_export_ms = round((time.perf_counter() - t_onnx0) * 1000.0, 2)
    onnx_sha = sha256_file(ONNX_PATH)
    onnx_size = ONNX_PATH.stat().st_size

    # 3. Convert ONNX -> OpenVINO IR with explicit FP16 compression + Ultralytics metadata.yaml
    OV_DIR.mkdir(parents=True, exist_ok=True)
    xml_path = OV_DIR / "UVH-26-MV-YOLOv11-S.xml"
    bin_path = OV_DIR / "UVH-26-MV-YOLOv11-S.bin"
    t_ov0 = time.perf_counter()
    ov_model = ov.convert_model(str(ONNX_PATH))
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=True)
    meta = {
        "description": "UVH-26-MV-YOLOv11-S Indian Vehicle Detector (Hugging Face iisc-aim/UVH-26 -> ONNX -> OpenVINO FP16)",
        "author": "iisc-aim / VisionGuard Integration",
        "date": datetime.now(tz_ist).isoformat(),
        "version": str(sys.modules["ultralytics"].__version__),
        "stride": 32,
        "task": "detect",
        "head": "Detect",
        "batch": 1,
        "imgsz": [640, 640],
        "names": class_names,
    }
    (OV_DIR / "metadata.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    ov_convert_ms = round((time.perf_counter() - t_ov0) * 1000.0, 2)

    # 4. Raw Tensor Parity: PyTorch FP32 vs ONNX FP32 vs OpenVINO FP16 CPU vs OpenVINO FP16 GPU
    core = ov.Core()
    avail_devs = list(core.available_devices)
    has_gpu = any(d == "GPU" or d.startswith("GPU.") for d in avail_devs)

    ort_sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_in_name = ort_sess.get_inputs()[0].name

    ov_read = core.read_model(str(xml_path))
    cm_cpu = core.compile_model(ov_read, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    req_cpu = cm_cpu.create_infer_request()
    ov_in = cm_cpu.input(0).get_any_name()
    ov_out = cm_cpu.output(0)
    exec_devs_cpu = [str(d) for d in cm_cpu.get_property("EXECUTION_DEVICES")]

    cm_gpu = core.compile_model(ov_read, "GPU", {"PERFORMANCE_HINT": "LATENCY"}) if has_gpu else None
    req_gpu = cm_gpu.create_infer_request() if cm_gpu is not None else None
    exec_devs_gpu = [str(d) for d in cm_gpu.get_property("EXECUTION_DEVICES")] if cm_gpu is not None else []
    prec_gpu = str(cm_gpu.get_property("INFERENCE_PRECISION_HINT")) if cm_gpu is not None else "N/A"

    # Evaluate raw tensor parity on sample frame 0
    sample_bgr = cv2.imread(str(TEST_IMAGES[0]))
    blob = letterbox_640(sample_bgr)
    pt_inner = pt_model.model.eval()
    with torch.no_grad():
        raw_pt_t = pt_inner(torch.from_numpy(blob))
        raw_pt = (raw_pt_t[0] if isinstance(raw_pt_t, (tuple, list)) else raw_pt_t).cpu().numpy()
    raw_onnx = ort_sess.run(None, {ort_in_name: blob})[0]
    req_cpu.infer({ov_in: blob})
    raw_ov_cpu = req_cpu.get_tensor(ov_out).data.copy()
    raw_ov_gpu = None
    if req_gpu is not None:
        req_gpu.infer({ov_in: blob})
        raw_ov_gpu = req_gpu.get_tensor(cm_gpu.output(0)).data.copy()

    def _tensor_parity(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        va = a.astype(np.float64).ravel()
        vb = b.astype(np.float64).ravel()
        cos = float(np.dot(va, vb) / max(1e-12, np.linalg.norm(va) * np.linalg.norm(vb)))
        return {
            "max_abs_diff": round(float(np.max(diff)), 6),
            "mean_abs_diff": round(float(np.mean(diff)), 6),
            "cosine_similarity": round(cos, 8),
        }

    # 5. End-to-End Detection Parity across 5 real frames via Ultralytics YOLO wrapper
    ov_cpu_yolo = YOLO(str(OV_DIR), task="detect")
    ov_gpu_yolo = YOLO(str(OV_DIR), task="detect") if has_gpu else None

    # Warmup
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = extract_yolo_dets(pt_model, dummy, "cpu")
    _ = extract_yolo_dets(ov_cpu_yolo, dummy, "cpu")
    if ov_gpu_yolo is not None:
        _ = extract_yolo_dets(ov_gpu_yolo, dummy, "xpu")

    per_image_parity = []
    agg_cpu = {"ref_count": 0, "matched_05": 0, "matched_09": 0, "same_cls": 0}
    agg_gpu = {"ref_count": 0, "matched_05": 0, "matched_09": 0, "same_cls": 0}
    for img_p in TEST_IMAGES:
        bgr = cv2.imread(str(img_p))
        assert bgr is not None, f"Failed to read {img_p}"
        d_pt, ms_pt = extract_yolo_dets(pt_model, bgr, "cpu", conf=0.25)
        d_ovc, ms_ovc = extract_yolo_dets(ov_cpu_yolo, bgr, "cpu", conf=0.25)
        m_cpu = match_detections(d_pt, d_ovc)
        agg_cpu["ref_count"] += m_cpu["ref_count"]
        agg_cpu["matched_05"] += m_cpu["matched_iou_05"]
        agg_cpu["matched_09"] += m_cpu["matched_iou_09"]
        agg_cpu["same_cls"] += m_cpu["same_class_matches"]
        rec = {
            "image": img_p.name,
            "pt_cpu_ms": round(ms_pt, 2),
            "ov_cpu_ms": round(ms_ovc, 2),
            "pt_vs_ov_cpu": m_cpu,
        }
        if ov_gpu_yolo is not None:
            d_ovg, ms_ovg = extract_yolo_dets(ov_gpu_yolo, bgr, "xpu", conf=0.25)
            m_gpu = match_detections(d_pt, d_ovg)
            m_ov_cg = match_detections(d_ovc, d_ovg)
            agg_gpu["ref_count"] += m_gpu["ref_count"]
            agg_gpu["matched_05"] += m_gpu["matched_iou_05"]
            agg_gpu["matched_09"] += m_gpu["matched_iou_09"]
            agg_gpu["same_cls"] += m_gpu["same_class_matches"]
            rec["ov_gpu_ms"] = round(ms_ovg, 2)
            rec["pt_vs_ov_gpu"] = m_gpu
            rec["ov_cpu_vs_ov_gpu"] = m_ov_cg
        per_image_parity.append(rec)

    report = {
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "source_checkpoint": {
            "huggingface_repo": "https://huggingface.co/iisc-aim/UVH-26",
            "checkpoint_rel": str(PT_PATH.relative_to(PROJ_ROOT)).replace("\\", "/"),
            "size_bytes": pt_size,
            "sha256": pt_sha,
            "matches_expected_hf_sha256": (pt_sha == EXPECTED_PT_SHA256),
            "load_ms": pt_load_ms,
            "architecture": "YOLOv11-S",
            "nc": len(class_names),
            "names": class_names,
        },
        "exports": {
            "onnx_path": str(ONNX_PATH.relative_to(PROJ_ROOT)).replace("\\", "/"),
            "onnx_size_bytes": onnx_size,
            "onnx_sha256": onnx_sha,
            "onnx_export_ms": onnx_export_ms,
            "openvino_dir": str(OV_DIR.relative_to(PROJ_ROOT)).replace("\\", "/"),
            "xml_size_bytes": xml_path.stat().st_size,
            "xml_sha256": sha256_file(xml_path),
            "bin_size_bytes": bin_path.stat().st_size,
            "bin_sha256": sha256_file(bin_path),
            "openvino_fp16_convert_ms": ov_convert_ms,
        },
        "openvino_runtime": {
            "available_devices": avail_devs,
            "cpu_exec_devices": exec_devs_cpu,
            "gpu_exec_devices": exec_devs_gpu,
            "gpu_precision_hint": prec_gpu,
        },
        "raw_tensor_parity_frame0": {
            "pt_vs_onnx_fp32": _tensor_parity(raw_pt, raw_onnx),
            "pt_vs_ov_fp16_cpu": _tensor_parity(raw_pt, raw_ov_cpu),
            "pt_vs_ov_fp16_gpu": _tensor_parity(raw_pt, raw_ov_gpu) if raw_ov_gpu is not None else None,
            "ov_cpu_vs_ov_gpu": _tensor_parity(raw_ov_cpu, raw_ov_gpu) if raw_ov_gpu is not None else None,
        },
        "e2e_5frame_parity": {
            "aggregate_pt_vs_ov_cpu": agg_cpu,
            "aggregate_pt_vs_ov_gpu": agg_gpu if ov_gpu_yolo is not None else None,
            "per_image": per_image_parity,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"UVH-26 EXPORT & PARITY DONE | ONNX={onnx_size/1e6:.2f}MB | OV_BIN={bin_path.stat().st_size/1e6:.2f}MB FP16 "
        f"| GPU_DEVS={exec_devs_gpu} | PT_vs_ONNX_cos={report['raw_tensor_parity_frame0']['pt_vs_onnx_fp32']['cosine_similarity']} "
        f"| PT_vs_GPU_cos={report['raw_tensor_parity_frame0']['pt_vs_ov_fp16_gpu']['cosine_similarity'] if raw_ov_gpu is not None else 'N/A'}"
    )


if __name__ == "__main__":
    main()
