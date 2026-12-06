"""FastAPI + WebSocket inference server powering the AI VisionGuard Dashboard.

Connects the React/Tailwind VisionGuard UI directly to the real Python AI pipeline:
- YOLO11 80-class general object detector (src.object_detector)
- Custom IURS-trained Indian Number Plate detector (src.plate_detector)
- Enhancement + PP-OCRv4 recognition engine (src.ocr_engine)
- ByteTrack / BoT-SORT tracker & geometry-verified plate cache (src.object_tracker)
"""

from __future__ import annotations

import asyncio
import base64
import csv
import gc
import io
import json
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.accel_backend import normalize_accel_backend, probe_openvino_devices  # noqa: E402
from src.image_processor import SUPPORTED_IMAGE_EXTENSIONS, draw_frame_annotations  # noqa: E402
from src.object_detector import load_image_bgr  # noqa: E402
from src.pipeline import PROCESSING_MODE_CONFIGS, AIVisionPipeline  # noqa: E402
from src.video_processor import SUPPORTED_VIDEO_EXTENSIONS, _open_video_writer  # noqa: E402


METRICS_DIR = ROOT / "results" / "metrics"
VIDEOS_OUT_DIR = ROOT / "results" / "videos"
DOCS_DIR = ROOT / "documentation"
SAMPLE_IMAGES_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test"
SAMPLE_VIDEOS_DIR = ROOT / "datasets" / "sample_videos"
UPLOAD_DIR = ROOT / "datasets" / "uploaded_media"
HITL_DIR = ROOT / "datasets" / "hitl_curated"
HITL_PENDING_FILE = HITL_DIR / "pending_queue.json"
HITL_V1_DIR = HITL_DIR / "v1"
FRONTEND_DIST = ROOT / "frontend" / "dist"
ALLOWED_UI_IMAGE_EXTS = SUPPORTED_IMAGE_EXTENSIONS | {".bmp", ".jfif", ".tif", ".tiff"}
ALLOWED_UI_VIDEO_EXTS = SUPPORTED_VIDEO_EXTENSIONS | {".mkv", ".webm"}

CLASS_HEX_COLORS: Dict[int, str] = {
    0: "#22C55E",  # person -> Green
    1: "#F59E0B",  # bicycle -> Amber
    2: "#3B82F6",  # car -> Blue
    3: "#EAB308",  # motorcycle -> Yellow
    5: "#EF4444",  # bus -> Red
    7: "#A855F7",  # truck -> Purple
}


def _bgr_to_data_uri(img_bgr: np.ndarray, max_dim: int = 1280, quality: int = 84) -> str:
    """Encode an OpenCV BGR frame or crop to a compact JPEG data URI."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img_bgr = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _crop_thumbnail_uri(frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float], max_dim: int = 128) -> str:
    """Extract a padded square-friendly crop thumbnail for detection/plate cards."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = max(4, int(round(bw * 0.08)))
    pad_y = max(4, int(round(bh * 0.08)))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return ""
    return _bgr_to_data_uri(crop, max_dim=max_dim, quality=80)


class SettingsPayload(BaseModel):
    processing_mode: str = "balanced"
    object_model: str = "auto"
    accel_backend: str = "INTEL_GPU"
    tracker_type: str = "bytetrack"
    obj_conf: float = 0.25
    plate_conf: float = 0.25
    ocr_min_conf: float = 0.45
    ocr_interval: int = 6


class HITLFlagPayload(BaseModel):
    item_type: str = "plate"
    item_id: Optional[str] = None
    suggested_label: str = "number_plate"
    ocr_text: str = ""
    bbox_xyxy: List[float] = []
    source_name: str = ""
    notes: str = ""


class HITLVerifyPayload(BaseModel):
    sample_id: str
    action: str = "approve"  # "approve" | "reject"
    corrected_class: Optional[str] = None
    corrected_plate_text: Optional[str] = None
    corrected_bbox_xyxy: Optional[List[float]] = None


class VisionGuardRuntime:
    """Thread-safe holder around AIVisionPipeline and live dashboard state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.RLock()
        self._bootstrap_lock = threading.Lock()
        self.object_model_key = "auto"
        self.pipeline: Optional[AIVisionPipeline] = None
        self._last_raw_frame_bgr: Optional[np.ndarray] = None
        self._last_annotated_bgr: Optional[np.ndarray] = None
        self.state: Dict[str, Any] = {
            "source_mode": "image",
            "source_label": "Cam 01 - Image Input",
            "source_status": "READY",
            "processing_mode": "balanced",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "fps": 0.0,
            "frame_fps": 0.0,
            "latency_ms": 0.0,
            "stage_timings_ms": {"obj_det_ms": 0.0, "plate_det_ms": 0.0, "ocr_ms": 0.0, "total_ms": 0.0},
            "frame_idx": 0,
            "analyzed_frames": 0,
            "skipped_frames": 0,
            "dropped_frames": 0,
            "received_frames": 0,
            "total_frames": 1,
            "image_width": 0,
            "image_height": 0,
            "annotated_frame_b64": "",
            "output_video_url": None,
            "stats": {
                "people": 0,
                "vehicles": 0,
                "buses": 0,
                "motorcycles": 0,
                "bicycles": 0,
                "number_plates": 0,
                "cars": 0,
                "trucks": 0,
                "total_objects": 0,
                "current_detections": 0,
                "active_tracks": 0,
                "unique_tracks": 0,
                "plate_confirmed": 0,
                "plate_uncertain": 0,
                "plate_unreadable": 0,
            },
            "stats_breakdown": {
                "current_frame": {
                    "people": 0,
                    "vehicles": 0,
                    "cars": 0,
                    "motorcycles": 0,
                    "buses": 0,
                    "trucks": 0,
                    "bicycles": 0,
                    "number_plates": 0,
                },
                "active_tracked": {
                    "people": 0,
                    "vehicles": 0,
                    "cars": 0,
                    "motorcycles": 0,
                    "buses": 0,
                    "trucks": 0,
                    "bicycles": 0,
                    "number_plates": 0,
                },
                "cumulative_unique": {
                    "people": 0,
                    "vehicles": 0,
                    "cars": 0,
                    "motorcycles": 0,
                    "buses": 0,
                    "trucks": 0,
                    "bicycles": 0,
                    "number_plates": 0,
                },
            },
            "recent_detections": [],
            "plate_records": [],
            "alerts": [],
            "analytics_history": [],
            "source_previews": {
                "image": {"label": "Image Input", "sub": "JPG / PNG / WebP", "status": "active", "preview_b64": ""},
                "video": {"label": "Uploaded Video", "sub": "MP4 / AVI / MOV", "status": "idle", "preview_b64": ""},
                "camera": {"label": "Live Camera", "sub": "Browser Webcam", "status": "idle", "preview_b64": ""},
            },
            "settings": SettingsPayload().model_dump(),
            "hardware": self._initial_hardware_info(),
        }
        self._event_seq = 0
        self._plate_by_track: Dict[int, dict] = {}
        self._seen_classes_by_track: Dict[int, str] = {}

    @staticmethod
    def _initial_hardware_info() -> Dict[str, Any]:
        ov_probe = probe_openvino_devices()
        default_req = SettingsPayload().accel_backend
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            active = "CUDA"
            obj_dev = dev_name
            pl_dev = dev_name
        elif ov_probe.get("intel_gpu_available") and default_req in ("INTEL_GPU", "AUTO"):
            dev_name = "Pending OpenVINO iGPU Verification"
            active = "Pending Verification"
            obj_dev = "Pending OpenVINO GPU Verification"
            pl_dev = "Pending OpenVINO GPU Verification"
        else:
            dev_name = "CPU"
            active = "CPU"
            obj_dev = "PyTorch CPU"
            pl_dev = "PyTorch CPU"
        return {
            "cuda_available": torch.cuda.is_available(),
            "device_name": dev_name,
            "requested_backend": default_req,
            "active_backend": active,
            "object_detector_device": obj_dev,
            "plate_detector_device": pl_dev,
            "ocr_device": "CPU (ONNX Runtime CPUExecutionProvider)",
            "intel_gpu_available": bool(ov_probe.get("intel_gpu_available")),
            "intel_gpu_name": ov_probe.get("intel_gpu_name"),
            "openvino_version": ov_probe.get("openvino_version"),
            "fallback_used": False,
            "fallback_reason": None,
        }

    def _sync_hardware_state(self, pipe: AIVisionPipeline) -> None:
        info = pipe.get_system_info()
        ov_probe = pipe._ov_probe if getattr(pipe, "_ov_probe", None) is not None else probe_openvino_devices()
        active_backend = str(info.get("active_backend", "CPU"))
        if active_backend == "INTEL_GPU" and info.get("gpu_name"):
            dev_name = f"Intel GPU ({info['gpu_name']})"
        elif info.get("cuda_available") and info.get("gpu_name"):
            dev_name = str(info["gpu_name"])
        else:
            dev_name = "CPU"
        self.state["hardware"] = {
            "cuda_available": bool(info.get("cuda_available")),
            "device_name": dev_name,
            "requested_backend": str(info.get("requested_backend", "CPU")),
            "active_backend": active_backend,
            "object_detector_device": str(info.get("object_detector_device", "PyTorch CPU")),
            "plate_detector_device": str(info.get("plate_detector_device", "PyTorch CPU")),
            "ocr_device": str(info.get("ocr_device", "CPU (ONNX Runtime CPUExecutionProvider)")),
            "intel_gpu_available": bool(ov_probe.get("intel_gpu_available")),
            "intel_gpu_name": ov_probe.get("intel_gpu_name"),
            "openvino_version": ov_probe.get("openvino_version"),
            "fallback_used": bool(info.get("fallback_used", False)),
            "fallback_reason": info.get("fallback_reason"),
        }

    def _resolve_object_weights(self, model_key: str) -> str:
        valid = {
            "yolo11n": "yolo11n.pt",
            "yolo11s": "yolo11s.pt",
            "yolo11m": "yolo11m.pt",
            "yolo26n": "yolo26n.pt",
            "yolo26s": "yolo26s.pt",
            "yolo26m": "yolo26m.pt",
            "yolo26n_ov": "yolo26n_416_openvino_model",
            "yolo26n_ov640": "yolo26n_640_openvino_model",
            "yolo26n_ov_gpu": "yolo26n_640_openvino_model",
        }
        fname = valid.get(model_key, "yolo26n.pt")
        local_ckpt = ROOT / "models" / "object_detection" / fname
        return str(local_ckpt) if local_ckpt.exists() else fname

    def ensure_pipeline(self) -> AIVisionPipeline:
        with self._infer_lock:
            with self._lock:
                cur_pipe = self.pipeline
                s = dict(self.state["settings"])
            if cur_pipe is None:
                mode = s.get("processing_mode", "balanced")
                if mode not in PROCESSING_MODE_CONFIGS:
                    mode = "balanced"
                obj_key = s.get("object_model", "auto")
                accel_req = normalize_accel_backend(s.get("accel_backend", "INTEL_GPU"))
                obj_path = None if obj_key in ("", "auto", None) else self._resolve_object_weights(obj_key)
                imgsz_override = 416 if obj_key == "yolo26n_ov" else (640 if obj_key in ("yolo26n_ov640", "yolo26n_ov_gpu") else None)
                obj_dev_override = "xpu" if obj_key == "yolo26n_ov_gpu" else None
                pipe = AIVisionPipeline(
                    object_model_path=obj_path,
                    processing_mode=mode,
                    tracker_type=s["tracker_type"],
                    obj_conf=s["obj_conf"],
                    plate_conf=s["plate_conf"],
                    ocr_min_conf=s["ocr_min_conf"],
                    ocr_interval=s["ocr_interval"],
                    imgsz=imgsz_override,
                    object_device=obj_dev_override,
                    accel_backend=accel_req,
                )
                pipe.warmup()
                with self._lock:
                    self.pipeline = pipe
                    self._sync_hardware_state(pipe)
                return pipe
            return cur_pipe

    def update_settings(self, payload: SettingsPayload) -> dict:
        normalized_accel = normalize_accel_backend(payload.accel_backend)
        new_settings = payload.model_dump()
        new_settings["accel_backend"] = normalized_accel
        with self._infer_lock:
            with self._lock:
                prev_settings = dict(self.state["settings"])
                old_mode = prev_settings.get("processing_mode", "balanced")
                old_model = prev_settings.get("object_model", "auto")
                old_accel = prev_settings.get("accel_backend", "INTEL_GPU")
                self.state["settings"] = new_settings
                self.state["processing_mode"] = payload.processing_mode
                reinit_needed = (
                    payload.object_model != old_model
                    or payload.processing_mode != old_mode
                    or normalized_accel != old_accel
                    or self.pipeline is None
                )
                if reinit_needed:
                    self.pipeline = None  # Reinitialize cleanly without keeping duplicate model instances in RAM
                    gc.collect()
                else:
                    self.pipeline.object_detector.conf_threshold = float(payload.obj_conf)
                    self.pipeline.plate_detector.conf_threshold = float(payload.plate_conf)
                    self.pipeline.ocr_engine.min_confidence = float(payload.ocr_min_conf)
                    self.pipeline.tracker.ocr_interval = int(payload.ocr_interval)
                    if payload.tracker_type != self.pipeline.tracker.tracker_type:
                        self.pipeline.tracker.tracker_type = payload.tracker_type
                        self.pipeline.tracker.tracker_cfg = f"{payload.tracker_type}.yaml"
                        self.pipeline.reset_tracking()
            try:
                self.ensure_pipeline()
            except Exception:
                with self._lock:
                    self.state["settings"] = prev_settings
                    self.state["processing_mode"] = prev_settings.get("processing_mode", "balanced")
                    self.pipeline = None
                    gc.collect()
                try:
                    self.ensure_pipeline()
                except Exception:
                    pass
                raise
            with self._lock:
                return dict(self.state["settings"])

    def _bootstrap_if_empty(self) -> None:
        with self._bootstrap_lock:
            if self.state["annotated_frame_b64"]:
                return
            # Run genuine inference on the real multi-vehicle DataCluster sample scene once at startup
            default_img = SAMPLE_IMAGES_DIR / "dc_auto_image_000021_bMXgvtud5K.jpg"
            if not default_img.exists():
                candidates = sorted(SAMPLE_IMAGES_DIR.glob("*.jpg"))
                default_img = candidates[0] if candidates else None
            if default_img and default_img.exists():
                bgr = load_image_bgr(default_img)
                self.run_frame_and_update(
                    bgr,
                    source_mode="image",
                    source_label=f"Cam 01 - {default_img.name}",
                    status="LIVE",
                    frame_idx=0,
                    total_frames=1,
                    track=False,
                )

            # Also pre-populate crisp thumbnail from sample video if present (without pretending active stream)
            vid_sample = SAMPLE_VIDEOS_DIR / "multi_vehicle_indian_street_gt.mp4"
            if vid_sample.exists():
                cap = cv2.VideoCapture(str(vid_sample))
                ok, first_frame = cap.read()
                cap.release()
                if ok and first_frame is not None:
                    self.state["source_previews"]["video"]["preview_b64"] = _bgr_to_data_uri(
                        first_frame, max_dim=320, quality=75
                    )

    def run_frame_and_update(
        self,
        frame_bgr: np.ndarray,
        source_mode: str,
        source_label: str,
        status: str = "LIVE",
        frame_idx: int = 0,
        total_frames: int = 1,
        track: bool = False,
        output_video_url: Optional[str] = None,
        analyzed_frames: Optional[int] = None,
        skipped_frames: int = 0,
        dropped_frames: int = 0,
        received_frames: Optional[int] = None,
        stream_fps: Optional[float] = None,
    ) -> dict:
        with self._infer_lock:
            pipe = self.ensure_pipeline()
            res = pipe.process_frame(frame_bgr, frame_idx=frame_idx, track=track)

        annotated = draw_frame_annotations(
            frame_bgr,
            objects=res.objects,
            plate_records=res.plates,
            fps=res.fps,
            show_plate_inset=False,
            show_banner=False,
        )
        frame_b64 = _bgr_to_data_uri(annotated, max_dim=1280, quality=85)
        thumb_b64 = _bgr_to_data_uri(annotated, max_dim=320, quality=72)
        now = datetime.now()
        ts_full = now.strftime("%Y-%m-%d %H:%M:%S")
        ts_short = now.strftime("%H:%M:%S")

        counts = {
            "people": 0,
            "cars": 0,
            "buses": 0,
            "motorcycles": 0,
            "bicycles": 0,
            "trucks": 0,
        }
        active_counts = {
            "people": 0,
            "cars": 0,
            "buses": 0,
            "motorcycles": 0,
            "bicycles": 0,
            "trucks": 0,
        }
        for obj in res.objects:
            target_key = None
            if obj.class_id == 0:
                target_key = "people"
            elif obj.class_id == 1:
                target_key = "bicycles"
            elif obj.class_id == 2:
                target_key = "cars"
            elif obj.class_id == 3:
                target_key = "motorcycles"
            elif obj.class_id == 5:
                target_key = "buses"
            elif obj.class_id == 7:
                target_key = "trucks"
            if target_key is not None:
                counts[target_key] += 1
                if track and obj.track_id is not None:
                    active_counts[target_key] += 1

        vehicles_total = counts["cars"] + counts["buses"] + counts["motorcycles"] + counts["trucks"]
        active_vehicles = active_counts["cars"] + active_counts["buses"] + active_counts["motorcycles"] + active_counts["trucks"]
        active_tracked_total = sum(1 for o in res.objects if o.track_id is not None) if track else 0
        active_plates_count = sum(1 for p in res.plates if p.plate.vehicle_track_id is not None) if track else 0
        unique_tracks = len(pipe.tracker.total_tracks_seen) if track else 0

        with self._lock:
            self._last_raw_frame_bgr = frame_bgr.copy()
            self._last_annotated_bgr = annotated
            new_det_items: List[dict] = []
            for obj in res.objects[:12]:
                self._event_seq += 1
                obj_thumb = _crop_thumbnail_uri(frame_bgr, obj.bbox_xyxy, max_dim=112)
                new_det_items.append({
                    "id": f"det-{self._event_seq}",
                    "class_name": obj.class_name.title(),
                    "raw_class": obj.class_name,
                    "class_id": obj.class_id,
                    "confidence": round(float(obj.confidence), 2),
                    "track_id": obj.track_id,
                    "source_name": source_label,
                    "timestamp": ts_full,
                    "time_only": ts_short,
                    "thumbnail_b64": obj_thumb,
                    "bbox_xyxy": [round(float(v), 1) for v in obj.bbox_xyxy],
                    "color_hex": CLASS_HEX_COLORS.get(obj.class_id, "#38BDF8"),
                })

            if not track or frame_idx == 0:
                self.state["recent_detections"] = new_det_items
                self._seen_classes_by_track.clear()
                if source_mode == "image" or frame_idx == 0:
                    self._plate_by_track.clear()
                    self.state["plate_records"] = []
                    self.state["alerts"] = []
            else:
                combined_det = new_det_items + self.state["recent_detections"]
                self.state["recent_detections"] = combined_det[:60]

            if track:
                for obj in res.objects:
                    if obj.track_id is not None:
                        self._seen_classes_by_track[obj.track_id] = obj.class_name

            new_plate_items: List[dict] = []
            for rec in res.plates:
                self._event_seq += 1
                crop_bgr = rec.plate.crop_bgr
                if crop_bgr is None or crop_bgr.size == 0:
                    crop_uri = _crop_thumbnail_uri(frame_bgr, rec.plate.bbox_xyxy, max_dim=180)
                else:
                    crop_uri = _bgr_to_data_uri(crop_bgr, max_dim=180, quality=84)
                tid = rec.plate.vehicle_track_id
                v_idx = rec.plate.vehicle_index
                veh_cls = (
                    res.objects[v_idx].class_name
                    if v_idx is not None and 0 <= v_idx < len(res.objects)
                    else "unlinked"
                )
                entry = {
                    "id": f"plate-{self._event_seq}",
                    "plate_text": rec.ocr.text or "",
                    "raw_text": rec.ocr.raw_text or "",
                    "status": rec.ocr.status,
                    "recognition_status": rec.ocr.recognition_status,
                    "blur_score": round(float(rec.ocr.blur_score), 1),
                    "preprocessing_applied": list(rec.ocr.preprocessing_applied),
                    "ocr_confidence": round(float(rec.ocr.confidence), 3),
                    "det_confidence": round(float(rec.plate.confidence), 3),
                    "vehicle_track_id": tid,
                    "vehicle_class": veh_cls or "unlinked",
                    "is_valid_indian_format": bool(rec.ocr.is_valid_indian_format),
                    "timestamp": ts_full,
                    "time_only": ts_short,
                    "source_name": source_label,
                    "thumbnail_b64": crop_uri,
                    "bbox_xyxy": [round(float(v), 1) for v in rec.plate.bbox_xyxy],
                }
                new_plate_items.append(entry)
                if tid is not None and entry["plate_text"]:
                    self._plate_by_track[tid] = entry

                if entry["plate_text"]:
                    self.state["alerts"].insert(0, {
                        "id": f"al-{self._event_seq}",
                        "severity": "info" if entry["recognition_status"] == "Confirmed" else "warning",
                        "title": f"Plate {entry['recognition_status']}: {entry['plate_text']}",
                        "detail": (
                            f"Vehicle Track #{tid}" if tid is not None else "Unlinked Plate Crop"
                        ) + f" • OCR Conf {entry['ocr_confidence']*100:.1f}%",
                        "timestamp": ts_short,
                        "source": source_label,
                    })
                elif entry["status"] == "LOW_CONFIDENCE":
                    self.state["alerts"].insert(0, {
                        "id": f"al-{self._event_seq}",
                        "severity": "warning",
                        "title": "Uncertain Plate Flagged",
                        "detail": f"Raw '{entry['raw_text']}' below confidence threshold ({entry['ocr_confidence']*100:.1f}%)",
                        "timestamp": ts_short,
                        "source": source_label,
                    })

            if not track or frame_idx == 0:
                self.state["plate_records"] = new_plate_items
            else:
                merged_plates: List[dict] = list(self._plate_by_track.values())
                for np_item in new_plate_items:
                    if np_item["vehicle_track_id"] is None:
                        merged_plates.append(np_item)
                merged_plates.sort(key=lambda x: x["timestamp"], reverse=True)
                self.state["plate_records"] = merged_plates[:40]

            if counts["people"] + vehicles_total >= 6:
                self.state["alerts"].insert(0, {
                    "id": f"al-crowd-{self._event_seq}",
                    "severity": "alert",
                    "title": f"Active Scene Activity ({len(res.objects)} objects)",
                    "detail": f"{counts['people']} people, {vehicles_total} vehicles on {source_label}",
                    "timestamp": ts_short,
                    "source": source_label,
                })
            self.state["alerts"] = self.state["alerts"][:30]

            active_plates = self.state["plate_records"] if track else new_plate_items
            plate_confirmed = sum(1 for p in active_plates if p.get("recognition_status") == "Confirmed")
            plate_uncertain = sum(1 for p in active_plates if p.get("recognition_status") == "Uncertain")
            plate_unreadable = sum(1 for p in active_plates if p.get("recognition_status") == "Unreadable")

            uniq_counts = {"people": 0, "cars": 0, "motorcycles": 0, "buses": 0, "trucks": 0, "bicycles": 0}
            if track and self._seen_classes_by_track:
                for cls_n in self._seen_classes_by_track.values():
                    if cls_n == "person":
                        uniq_counts["people"] += 1
                    elif cls_n == "car":
                        uniq_counts["cars"] += 1
                    elif cls_n == "motorcycle":
                        uniq_counts["motorcycles"] += 1
                    elif cls_n == "bus":
                        uniq_counts["buses"] += 1
                    elif cls_n == "truck":
                        uniq_counts["trucks"] += 1
                    elif cls_n == "bicycle":
                        uniq_counts["bicycles"] += 1
            else:
                uniq_counts = dict(counts)
            uniq_vehicles = (
                uniq_counts["cars"] + uniq_counts["buses"] + uniq_counts["motorcycles"] + uniq_counts["trucks"]
            )
            uniq_plates_cnt = len({p["plate_text"] for p in active_plates if p.get("plate_text")})

            h_img, w_img = frame_bgr.shape[:2]
            stage_timings = {
                "obj_det_ms": round(float(res.obj_det_ms), 1),
                "plate_det_ms": round(float(res.plate_det_ms), 1),
                "ocr_ms": round(float(res.ocr_ms), 1),
                "total_ms": round(float(res.latency_ms), 1),
                "roi_inspected": int(res.roi_vehicles_inspected),
                "roi_skipped": int(res.roi_vehicles_skipped),
            }
            reported_fps = float(stream_fps) if stream_fps is not None else float(res.fps)
            analyzed_val = int(analyzed_frames if analyzed_frames is not None else 1)
            received_val = int(received_frames if received_frames is not None else (analyzed_val + skipped_frames + dropped_frames))
            self.state.update({
                "source_mode": source_mode,
                "source_label": source_label,
                "source_status": status,
                "processing_mode": pipe.processing_mode,
                "timestamp": ts_full,
                "fps": round(reported_fps, 2),
                "frame_fps": round(float(res.fps), 2),
                "latency_ms": round(float(res.latency_ms), 1),
                "stage_timings_ms": stage_timings,
                "frame_idx": int(frame_idx),
                "analyzed_frames": analyzed_val,
                "skipped_frames": int(skipped_frames),
                "dropped_frames": int(dropped_frames),
                "received_frames": received_val,
                "total_frames": int(total_frames),
                "image_width": int(w_img),
                "image_height": int(h_img),
                "annotated_frame_b64": frame_b64,
                "output_video_url": output_video_url,
                "stats": {
                    "people": counts["people"],
                    "vehicles": vehicles_total,
                    "buses": counts["buses"],
                    "motorcycles": counts["motorcycles"],
                    "bicycles": counts["bicycles"],
                    "number_plates": len(res.plates),
                    "cars": counts["cars"],
                    "trucks": counts["trucks"],
                    "total_objects": len(res.objects),
                    "current_detections": len(res.objects),
                    "active_tracks": active_tracked_total,
                    "unique_tracks": unique_tracks,
                    "plate_confirmed": plate_confirmed,
                    "plate_uncertain": plate_uncertain,
                    "plate_unreadable": plate_unreadable,
                },
                "stats_breakdown": {
                    "current_frame": {
                        "people": counts["people"],
                        "vehicles": vehicles_total,
                        "cars": counts["cars"],
                        "motorcycles": counts["motorcycles"],
                        "buses": counts["buses"],
                        "trucks": counts["trucks"],
                        "bicycles": counts["bicycles"],
                        "number_plates": len(res.plates),
                    },
                    "active_tracked": {
                        "people": active_counts["people"],
                        "vehicles": active_vehicles,
                        "cars": active_counts["cars"],
                        "motorcycles": active_counts["motorcycles"],
                        "buses": active_counts["buses"],
                        "trucks": active_counts["trucks"],
                        "bicycles": active_counts["bicycles"],
                        "number_plates": active_plates_count,
                    },
                    "cumulative_unique": {
                        "people": uniq_counts["people"],
                        "vehicles": uniq_vehicles,
                        "cars": uniq_counts["cars"],
                        "motorcycles": uniq_counts["motorcycles"],
                        "buses": uniq_counts["buses"],
                        "trucks": uniq_counts["trucks"],
                        "bicycles": uniq_counts["bicycles"],
                        "number_plates": uniq_plates_cnt,
                    },
                },
            })

            for m in ("image", "video", "camera"):
                self.state["source_previews"][m]["status"] = "active" if m == source_mode else "idle"
            self.state["source_previews"][source_mode]["preview_b64"] = thumb_b64

            self.state["analytics_history"].append({
                "step": len(self.state["analytics_history"]) + 1,
                "time": ts_short,
                "fps": round(float(res.fps), 2),
                "latency_ms": round(float(res.latency_ms), 1),
                "obj_det_ms": round(float(res.obj_det_ms), 1),
                "plate_det_ms": round(float(res.plate_det_ms), 1),
                "ocr_ms": round(float(res.ocr_ms), 1),
                "people": counts["people"],
                "vehicles": vehicles_total,
                "cars": counts["cars"],
                "motorcycles": counts["motorcycles"],
                "buses": counts["buses"],
                "trucks": counts["trucks"],
                "bicycles": counts["bicycles"],
                "plates": len(res.plates),
            })
            self.state["analytics_history"] = self.state["analytics_history"][-80:]
            self._sync_hardware_state(pipe)

            return json.loads(json.dumps(self.state))

    def get_snapshot(self) -> dict:
        self._bootstrap_if_empty()
        with self._lock:
            return json.loads(json.dumps(self.state))


runtime = VisionGuardRuntime()
app = FastAPI(title="AI VisionGuard API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    s = runtime.get_snapshot()
    return {
        "ok": True,
        "hardware": s["hardware"],
        "settings": s["settings"],
        "plate_weights_exists": (ROOT / "models" / "number_plate" / "best.pt").exists(),
    }


@app.get("/api/state")
def get_state() -> dict:
    return runtime.get_snapshot()


@app.post("/api/settings")
def post_settings(payload: SettingsPayload) -> dict:
    try:
        updated = runtime.update_settings(payload)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "settings": updated, "hardware": runtime.state["hardware"]}


@app.get("/api/samples")
def list_samples() -> dict:
    imgs = sorted([p.name for p in SAMPLE_IMAGES_DIR.glob("*.jpg")]) if SAMPLE_IMAGES_DIR.exists() else []
    vids = []
    if SAMPLE_VIDEOS_DIR.exists():
        vids.extend({"id": f"sample/{p.name}", "name": p.name, "size_mb": round(p.stat().st_size / 1e6, 2)} for p in sorted(SAMPLE_VIDEOS_DIR.glob("*.mp4")))
    up_vid_dir = UPLOAD_DIR / "videos"
    if up_vid_dir.exists():
        vids.extend(
            {"id": f"uploaded/{p.name}", "name": p.name, "size_mb": round(p.stat().st_size / 1e6, 2)}
            for p in sorted(up_vid_dir.glob("*"))
            if p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        )
    return {"images": imgs, "videos": vids}


@app.get("/api/samples/image/{filename}")
def get_sample_image_file(filename: str):
    target = SAMPLE_IMAGES_DIR / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(str(target), media_type="image/jpeg", filename=target.name)


@app.post("/api/infer/image")
async def infer_image(
    file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
) -> dict:
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_UI_IMAGE_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_UI_IMAGE_EXTS)}",
            )
        raw_bytes = await file.read()
        up_dir = UPLOAD_DIR / "images"
        up_dir.mkdir(parents=True, exist_ok=True)
        save_p = up_dir / Path(file.filename).name
        save_p.write_bytes(raw_bytes)
        bgr = load_image_bgr(save_p)
        label = f"Cam 01 - {save_p.name}"
    elif sample_name:
        target = SAMPLE_IMAGES_DIR / Path(sample_name).name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample image not found: {sample_name}")
        bgr = load_image_bgr(target)
        label = f"Cam 01 - {target.name}"
    else:
        raise HTTPException(status_code=400, detail="Provide an uploaded image file or sample_name.")

    state = await asyncio.to_thread(
        runtime.run_frame_and_update,
        bgr,
        "image",
        label,
        "LIVE",
        0,
        1,
        False,
        None,
    )
    return {"ok": True, "state": state}


@app.post("/api/upload/video")
async def upload_video(file: UploadFile = File(...)) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_UI_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video extension '{ext}'. Allowed: {sorted(ALLOWED_UI_VIDEO_EXTS)}",
        )
    up_dir = UPLOAD_DIR / "videos"
    up_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{int(time.time())}_{Path(file.filename).name}"
    dest = up_dir / safe_name
    dest.write_bytes(await file.read())

    cap = cv2.VideoCapture(str(dest))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    ok, first = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(status_code=400, detail="Could not decode uploaded video file.")

    preview_b64 = _bgr_to_data_uri(first, max_dim=960, quality=80)
    thumb_b64 = _bgr_to_data_uri(first, max_dim=320, quality=75)
    with runtime._lock:
        runtime.state["source_previews"]["video"]["preview_b64"] = thumb_b64
        runtime.state["source_previews"]["video"]["status"] = "active"
        runtime.state["source_previews"]["image"]["status"] = "idle"
        runtime.state["source_previews"]["camera"]["status"] = "idle"
        runtime.state["source_mode"] = "video"
        runtime.state["source_status"] = "PROCESSING"
        runtime.state["source_label"] = f"Video - {Path(file.filename).name}"
        runtime.state["frame_idx"] = 0
        runtime.state["total_frames"] = total_frames
        runtime.state["annotated_frame_b64"] = preview_b64
        runtime.state["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        snapshot = json.loads(json.dumps(runtime.state))

    return {
        "ok": True,
        "video_id": f"uploaded/{safe_name}",
        "filename": safe_name,
        "total_frames": total_frames,
        "source_fps": round(src_fps, 2),
        "preview_b64": preview_b64,
        "state": snapshot,
    }


def _resolve_video_path(video_id: str) -> Path:
    if video_id.startswith("sample/"):
        p = SAMPLE_VIDEOS_DIR / Path(video_id.split("/", 1)[1]).name
    elif video_id.startswith("uploaded/"):
        p = UPLOAD_DIR / "videos" / Path(video_id.split("/", 1)[1]).name
    else:
        p = SAMPLE_VIDEOS_DIR / Path(video_id).name
    if not p.exists():
        raise FileNotFoundError(f"Video not found: {video_id}")
    return p


@app.get("/api/benchmarks")
def get_benchmarks() -> dict:
    out: Dict[str, Any] = {}
    for key, fname in [
        ("dataset_audit", "dataset_audit_summary.json"),
        ("coco", "coco_eval.json"),
        ("coco_yolo26", "coco_yolo26_and_accel_eval.json"),
        ("imagenet", "imagenet_eval.json"),
        ("plate_detector", "plate_detector_eval.json"),
        ("plate_yolo26", "plate_yolo26_eval.json"),
        ("ocr_tracking", "ocr_and_tracking_eval.json"),
        ("ocr_phase5", "ocr_phase5_eval.json"),
        ("phase1_audit", "phase1_performance_audit.json"),
        ("before_after", "before_after_and_matrix_eval.json"),
    ]:
        fp = METRICS_DIR / fname
        if fp.exists():
            out[key] = json.loads(fp.read_text(encoding="utf-8"))
    return out


@app.get("/api/export/csv")
def export_detections_csv():
    snap = runtime.get_snapshot()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "record_type",
        "id",
        "class_or_plate",
        "recognition_status",
        "confidence",
        "det_confidence",
        "vehicle_class",
        "track_id",
        "blur_score",
        "bbox_xyxy",
        "source",
        "timestamp",
    ])
    for p in snap.get("plate_records", []):
        writer.writerow([
            "plate",
            p.get("id", ""),
            p.get("plate_text") or p.get("raw_text") or "",
            p.get("recognition_status", "Unreadable"),
            p.get("ocr_confidence", 0.0),
            p.get("det_confidence", 0.0),
            p.get("vehicle_class", ""),
            p.get("vehicle_track_id", ""),
            p.get("blur_score", 0.0),
            json.dumps(p.get("bbox_xyxy", [])),
            p.get("source_name", ""),
            p.get("timestamp", ""),
        ])
    for d in snap.get("recent_detections", []):
        writer.writerow([
            "object",
            d.get("id", ""),
            d.get("class_name", ""),
            "Detected",
            d.get("confidence", 0.0),
            d.get("confidence", 0.0),
            d.get("raw_class", ""),
            d.get("track_id", ""),
            "",
            json.dumps(d.get("bbox_xyxy", [])),
            d.get("source_name", ""),
            d.get("timestamp", ""),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="visionguard_detections.csv"'},
    )


def _load_hitl_pending() -> List[dict]:
    if HITL_PENDING_FILE.exists():
        return json.loads(HITL_PENDING_FILE.read_text(encoding="utf-8"))
    return []


def _save_hitl_pending(items: List[dict]) -> None:
    HITL_DIR.mkdir(parents=True, exist_ok=True)
    HITL_PENDING_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def _load_hitl_v1_annotations() -> List[dict]:
    ann_file = HITL_V1_DIR / "annotations.json"
    if ann_file.exists():
        return json.loads(ann_file.read_text(encoding="utf-8"))
    return []


@app.post("/api/hitl/flag")
def flag_hitl_sample(payload: HITLFlagPayload) -> dict:
    """Queue a flagged sample for human verification (never auto-trains weights)."""
    with runtime._lock:
        frame = runtime._last_raw_frame_bgr.copy() if runtime._last_raw_frame_bgr is not None else None
        src = payload.source_name or runtime.state.get("source_label", "Unknown Source")

    sample_id = f"hitl_{int(time.time() * 1000)}"
    pending_img_dir = HITL_DIR / "pending_images"
    pending_img_dir.mkdir(parents=True, exist_ok=True)

    img_rel = ""
    crop_b64 = ""
    img_wh = [0, 0]
    if frame is not None and frame.size > 0:
        img_h, img_w = frame.shape[:2]
        img_wh = [img_w, img_h]
        img_path = pending_img_dir / f"{sample_id}.jpg"
        cv2.imwrite(str(img_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        img_rel = str(img_path.relative_to(ROOT))
        if len(payload.bbox_xyxy) == 4:
            crop_b64 = _crop_thumbnail_uri(frame, tuple(payload.bbox_xyxy), max_dim=180)
        else:
            crop_b64 = _bgr_to_data_uri(frame, max_dim=240, quality=78)

    record = {
        "sample_id": sample_id,
        "status": "pending_human_review",
        "item_type": payload.item_type,
        "item_id": payload.item_id,
        "suggested_label": payload.suggested_label,
        "ocr_text": payload.ocr_text.strip().upper(),
        "bbox_xyxy": [round(float(v), 1) for v in payload.bbox_xyxy],
        "image_wh": img_wh,
        "image_file": img_rel,
        "thumbnail_b64": crop_b64,
        "source_name": src,
        "notes": payload.notes,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    items = _load_hitl_pending()
    items.insert(0, record)
    _save_hitl_pending(items[:100])
    return {"ok": True, "sample": record, "pending_count": len(items)}


@app.get("/api/hitl/samples")
def list_hitl_samples() -> dict:
    pending = _load_hitl_pending()
    verified = _load_hitl_v1_annotations()
    return {
        "pending": pending,
        "verified": verified,
        "dataset_version": "hitl_curated/v1",
        "promotion_gate": {
            "baseline_model": "exp6_yolo26s_416_sgd",
            "baseline_val_map50_95": 0.6175,
            "verified_samples_count": len(verified),
            "recommended_min_samples": 25,
            "ready_for_candidate_retrain": len(verified) >= 25,
            "policy": "Zero silent weight mutation: verified samples enter hitl_curated/v1 and promote only if validation mAP@50-95 beats baseline.",
        },
    }


@app.post("/api/hitl/verify")
def verify_hitl_sample(payload: HITLVerifyPayload) -> dict:
    """Human approves/corrects or rejects a pending sample into versioned hitl_curated/v1."""
    items = _load_hitl_pending()
    idx = next((i for i, x in enumerate(items) if x["sample_id"] == payload.sample_id), None)
    if idx is None:
        raise HTTPException(status_code=404, detail=f"HITL sample '{payload.sample_id}' not found.")

    item = items.pop(idx)
    _save_hitl_pending(items)

    if payload.action == "reject":
        return {"ok": True, "action": "rejected", "sample_id": payload.sample_id, "pending_count": len(items)}

    v1_imgs = HITL_V1_DIR / "images"
    v1_lbls = HITL_V1_DIR / "labels"
    v1_imgs.mkdir(parents=True, exist_ok=True)
    v1_lbls.mkdir(parents=True, exist_ok=True)

    final_class = (payload.corrected_class or item.get("suggested_label") or "number_plate").strip()
    final_plate = (payload.corrected_plate_text if payload.corrected_plate_text is not None else item.get("ocr_text", "")).strip().upper()
    final_bbox = payload.corrected_bbox_xyxy or item.get("bbox_xyxy") or []

    dst_img_rel = ""
    dst_lbl_rel = ""
    src_img_rel = item.get("image_file", "")
    if src_img_rel:
        src_p = ROOT / src_img_rel
        if src_p.exists():
            dst_img = v1_imgs / src_p.name
            shutil.move(str(src_p), str(dst_img))
            dst_img_rel = str(dst_img.relative_to(ROOT))
            w_img, h_img = item.get("image_wh") or [0, 0]
            if w_img > 0 and h_img > 0 and len(final_bbox) == 4:
                x1, y1, x2, y2 = final_bbox
                xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w_img))
                yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h_img))
                bw = max(0.0, min(1.0, abs(x2 - x1) / w_img))
                bh = max(0.0, min(1.0, abs(y2 - y1) / h_img))
                lbl_p = v1_lbls / f"{src_p.stem}.txt"
                lbl_p.write_text(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
                dst_lbl_rel = str(lbl_p.relative_to(ROOT))

    verified = _load_hitl_v1_annotations()
    verified_entry = {
        "sample_id": item["sample_id"],
        "version": "v1",
        "verified_class": final_class,
        "verified_plate_text": final_plate,
        "verified_bbox_xyxy": final_bbox,
        "image_file": dst_img_rel,
        "label_file": dst_lbl_rel,
        "thumbnail_b64": item.get("thumbnail_b64", ""),
        "source_name": item.get("source_name", ""),
        "verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    verified.insert(0, verified_entry)
    HITL_V1_DIR.mkdir(parents=True, exist_ok=True)
    (HITL_V1_DIR / "annotations.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")
    return {"ok": True, "action": "approved", "verified_entry": verified_entry, "verified_count": len(verified)}


@app.get("/api/recordings")
def list_recordings() -> dict:
    VIDEOS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(VIDEOS_OUT_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        items.append({
            "filename": p.name,
            "size_mb": round(p.stat().st_size / 1e6, 2),
            "modified": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "download_url": f"/api/recordings/{p.name}",
        })
    return {"recordings": items}


@app.get("/api/recordings/{filename}")
def get_recording_file(filename: str):
    target = VIDEOS_OUT_DIR / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Recording not found.")
    return FileResponse(str(target), media_type="video/mp4", filename=target.name)


@app.get("/api/reports")
def list_reports() -> dict:
    items = []
    if DOCS_DIR.exists():
        ext_priority = {".md": 0, ".html": 1, ".pdf": 2}
        files = [p for p in DOCS_DIR.glob("*") if p.suffix.lower() in ext_priority]
        files.sort(key=lambda p: (p.stem.lower(), ext_priority.get(p.suffix.lower(), 9)))
        for p in files:
            items.append({
                "filename": p.name,
                "stem": p.stem,
                "format": p.suffix.lower().lstrip("."),
                "size_kb": round(p.stat().st_size / 1024, 1),
                "url": f"/api/reports/{p.name}",
            })
    return {"reports": items}


@app.get("/api/reports/{filename}")
def get_report_file(filename: str):
    target = DOCS_DIR / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    suf = target.suffix.lower()
    if suf == ".pdf":
        media = "application/pdf"
    elif suf == ".html":
        media = "text/html; charset=utf-8"
    else:
        media = "text/markdown; charset=utf-8"
    return FileResponse(str(target), media_type=media, content_disposition_type="inline")


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    cancel_flag = {"stop": False}
    stream_task: Optional[asyncio.Task] = None

    async def _run_video_stream(msg: dict):
        video_id = msg.get("video_id", "sample/multi_vehicle_indian_street_gt.mp4")
        tracker = msg.get("tracker", runtime.state["settings"]["tracker_type"])
        stride = max(1, int(msg.get("stride", 1)))
        max_frames = int(msg.get("max_frames", 75))

        try:
            try:
                vid_path = _resolve_video_path(video_id)
            except FileNotFoundError as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
                return

            with runtime._infer_lock:
                pipe = runtime.ensure_pipeline()
                if tracker != pipe.tracker.tracker_type:
                    pipe.tracker.tracker_type = tracker
                    pipe.tracker.tracker_cfg = f"{tracker}.yaml"
                pipe.reset_tracking()

            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                await websocket.send_json({"type": "error", "detail": f"Cannot open video {vid_path.name}"})
                return

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            if src_fps <= 1.0 or src_fps > 120.0:
                src_fps = 15.0
            raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            # Scale ultra-high-resolution (e.g. 4K/1080p) video frames smoothly on CPU/GPU
            max_stream_dim = 1280 if torch.cuda.is_available() else 960
            if max(raw_w, raw_h) > max_stream_dim:
                sc = max_stream_dim / float(max(raw_w, raw_h))
                w = max(2, int(round(raw_w * sc)) // 2 * 2)
                h = max(2, int(round(raw_h * sc)) // 2 * 2)
            else:
                w, h = raw_w, raw_h

            out_name = f"visionguard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            out_path = VIDEOS_OUT_DIR / out_name
            writer = _open_video_writer(out_path, max(1.0, src_fps / stride), (w, h))

            frame_idx = 0
            processed = 0
            skipped = 0
            t_stream_start = time.perf_counter()
            try:
                while not cancel_flag["stop"]:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    if stride > 1 and (frame_idx % stride != 0):
                        skipped += 1
                        frame_idx += 1
                        continue
                    if max_frames > 0 and processed >= max_frames:
                        break

                    if frame_bgr.shape[1] != w or frame_bgr.shape[0] != h:
                        frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)

                    # Send instant preview before heavy Frame 0 inference completes on CPU
                    if processed == 0:
                        pre_uri = _bgr_to_data_uri(frame_bgr, max_dim=960, quality=78)
                        with runtime._lock:
                            runtime.state.update({
                                "source_mode": "video",
                                "source_label": f"Video - {vid_path.name}",
                                "source_status": "PROCESSING",
                                "frame_idx": 0,
                                "total_frames": total if total > 0 else max_frames,
                                "image_width": w,
                                "image_height": h,
                                "annotated_frame_b64": pre_uri,
                                "output_video_url": f"/api/recordings/{out_name}",
                            })
                            pre_state = json.loads(json.dumps(runtime.state))
                        await websocket.send_json({"type": "preview", "state": pre_state})

                    elapsed_stream = max(1e-6, time.perf_counter() - t_stream_start)
                    est_fps = (processed / elapsed_stream) if processed >= 1 else None
                    state = await asyncio.to_thread(
                        runtime.run_frame_and_update,
                        frame_bgr,
                        "video",
                        f"Video - {vid_path.name}",
                        "PROCESSING",
                        frame_idx,
                        total if total > 0 else max_frames,
                        True,
                        f"/api/recordings/{out_name}",
                        processed + 1,
                        skipped,
                        0,
                        frame_idx + 1,
                        est_fps,
                    )

                    # Reuse annotated NumPy array directly instead of decoding base64 JPEG
                    with runtime._lock:
                        ann_bgr = runtime._last_annotated_bgr
                    if ann_bgr is not None:
                        if ann_bgr.shape[1] != w or ann_bgr.shape[0] != h:
                            ann_bgr = cv2.resize(ann_bgr, (w, h), interpolation=cv2.INTER_AREA)
                        writer.write(ann_bgr)

                    processed += 1
                    state["analyzed_frames"] = processed
                    state["fps"] = round(processed / max(1e-6, time.perf_counter() - t_stream_start), 2)
                    await websocket.send_json({"type": "frame", "state": state})
                    frame_idx += 1
                    await asyncio.sleep(0.005)
            finally:
                cap.release()
                writer.release()

            final_state = runtime.get_snapshot()
            final_state["source_status"] = "LIVE"
            final_state["output_video_url"] = f"/api/recordings/{out_name}"
            final_state["analyzed_frames"] = processed
            final_state["skipped_frames"] = skipped
            final_state["dropped_frames"] = 0
            await websocket.send_json({
                "type": "completed",
                "processed_frames": processed,
                "analyzed_frames": processed,
                "skipped_frames": skipped,
                "output_video_url": f"/api/recordings/{out_name}",
                "state": final_state,
            })
        except Exception as exc:
            try:
                await websocket.send_json({"type": "error", "detail": str(exc)})
            except Exception:
                pass

    cam_slot: Dict[str, Any] = {"latest": None, "dropped": 0, "received": 0, "processed": 0, "t0": None}
    cam_event = asyncio.Event()
    cam_worker: Optional[asyncio.Task] = None

    async def _camera_consumer():
        while not cancel_flag["stop"]:
            await cam_event.wait()
            cam_event.clear()
            item = cam_slot["latest"]
            cam_slot["latest"] = None
            if item is None:
                continue
            try:
                frame_bgr, f_idx, track_on = item
                if f_idx == 0 or cam_slot["t0"] is None:
                    cam_slot["t0"] = time.perf_counter()
                    if f_idx == 0:
                        cam_slot["processed"] = 0
                        with runtime._infer_lock:
                            runtime.ensure_pipeline().reset_tracking()
                cam_slot["processed"] += 1
                proc_cnt = cam_slot["processed"]
                elapsed_cam = max(1e-6, time.perf_counter() - cam_slot["t0"])
                cam_fps = proc_cnt / elapsed_cam if proc_cnt >= 2 else None
                state = await asyncio.to_thread(
                    runtime.run_frame_and_update,
                    frame_bgr,
                    "camera",
                    "Cam Live - Browser Webcam",
                    "LIVE",
                    f_idx,
                    0,
                    track_on,
                    None,
                    proc_cnt,
                    0,
                    cam_slot["dropped"],
                    cam_slot["received"],
                    cam_fps,
                )
                state["dropped_camera_frames"] = cam_slot["dropped"]
                await websocket.send_json({"type": "frame", "state": state})
            except Exception as exc:
                try:
                    await websocket.send_json({"type": "error", "detail": str(exc)})
                except Exception:
                    break

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            action = msg.get("action")

            if action == "stop":
                cancel_flag["stop"] = True
                cam_event.set()
                if stream_task and not stream_task.done():
                    await stream_task
                if cam_worker and not cam_worker.done():
                    await cam_worker
                await websocket.send_json({"type": "stopped"})
            elif action == "stream_video":
                cancel_flag["stop"] = True
                cam_event.set()
                if stream_task and not stream_task.done():
                    await stream_task
                cancel_flag["stop"] = False
                stream_task = asyncio.create_task(_run_video_stream(msg))
            elif action == "camera_frame":
                b64_str = msg.get("image_b64", "")
                if "," in b64_str:
                    b64_str = b64_str.split(",", 1)[1]
                arr = np.frombuffer(base64.b64decode(b64_str), np.uint8)
                frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    continue
                f_idx = int(msg.get("frame_idx", 0))
                track_on = bool(msg.get("track", True))
                if cam_worker is None or cam_worker.done():
                    cancel_flag["stop"] = False
                    cam_worker = asyncio.create_task(_camera_consumer())
                cam_slot["received"] += 1
                if cam_slot["latest"] is not None:
                    cam_slot["dropped"] += 1
                cam_slot["latest"] = (frame_bgr, f_idx, track_on)
                cam_event.set()
            elif action == "reset_camera":
                cam_slot["dropped"] = 0
                cam_slot["received"] = 0
                cam_slot["processed"] = 0
                cam_slot["t0"] = None
                cam_slot["latest"] = None
                with runtime._infer_lock:
                    runtime.ensure_pipeline().reset_tracking()
                await websocket.send_json({"type": "reset_ok"})
    except WebSocketDisconnect:
        cancel_flag["stop"] = True
        cam_event.set()
    except Exception as exc:
        cancel_flag["stop"] = True
        cam_event.set()
        try:
            await websocket.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass


# Expose generated result charts/diagrams for HTML reports at ../results/... relative to /api/reports/
if (ROOT / "results").exists():
    app.mount("/api/results", StaticFiles(directory=str(ROOT / "results")), name="visionguard_results")

# Serve compiled React SPA in production / Colab standalone mode
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="visionguard_spa")


if __name__ == "__main__":
    uvicorn.run("backend.server:app", host="127.0.0.1", port=8080, reload=False)
