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
import hashlib
import hmac
import importlib
import inspect
import io
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.accel_backend import configure_ultralytics_offline, normalize_accel_backend, probe_openvino_devices  # noqa: E402
from src.hardware_manager import HardwareManager  # noqa: E402
from src.image_processor import SUPPORTED_IMAGE_EXTENSIONS, draw_frame_annotations  # noqa: E402
from src.object_detector import VehicleClassifierCNN, classify_detection_bucket, load_image_bgr  # noqa: E402
from src.pipeline import PROCESSING_MODE_CONFIGS, AIVisionPipeline  # noqa: E402
from src.video_processor import SUPPORTED_VIDEO_EXTENSIONS, _open_video_writer  # noqa: E402

from backend.auth import AuthManager, AuthUser  # noqa: E402
from backend.db import DatabaseManager  # noqa: E402
from backend.jobs import VideoJobManager  # noqa: E402
from backend.ratelimit import SlidingWindowRateLimiter  # noqa: E402
from backend.storage import StorageManager  # noqa: E402


_data_env = os.getenv("VISIONGUARD_DATA_DIR", "").strip()
DATA_ROOT = Path(_data_env) if _data_env else ROOT
METRICS_DIR = ROOT / "results" / "metrics"
VIDEOS_OUT_DIR = (DATA_ROOT / "recordings") if _data_env else (ROOT / "results" / "videos")
DOCS_DIR = ROOT / "documentation"
SAMPLE_IMAGES_DIR = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test"
SAMPLE_VIDEOS_DIR = ROOT / "datasets" / "sample_videos"
UPLOAD_DIR = (DATA_ROOT / "uploaded_media") if _data_env else (ROOT / "datasets" / "uploaded_media")
HITL_DIR = (DATA_ROOT / "hitl_curated") if _data_env else (ROOT / "datasets" / "hitl_curated")
HITL_PENDING_FILE = HITL_DIR / "pending_queue.json"
HITL_V1_DIR = HITL_DIR / "v1"
UVH26_MODEL_PT = ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
YOLO26N_MODEL_PT = ROOT / "models" / "object_detection" / "yolo26n.pt"
CUSTOM_CNN_MODEL_PT = ROOT / "models" / "object_detection" / "imagenet_vehicle23_mobilenetv3.pt"
FRONTEND_DIST = ROOT / "frontend" / "dist"


def _deploy_mode() -> str:
    return os.getenv("VISIONGUARD_DEPLOY_MODE", "local").strip().lower()


def _local_pair_secret() -> str:
    return (os.getenv("VISIONGUARD_LOCAL_PAIR_CODE") or "").strip()


_pairing_lock = threading.Lock()
_consumed_pair_digests: set[str] = set()
_pair_first_seen: Dict[str, float] = {}


def _consume_local_pair_code(provided_code: str) -> None:
    """Validate short-lived, single-use local pairing code in constant time without leaking secret text."""
    expected = _local_pair_secret()
    if not expected:
        raise HTTPException(status_code=400, detail="Local pairing mode is not active on this backend.")
    provided = (provided_code or "").strip()
    now = time.time()
    ttl_sec = max(10, int(os.getenv("VISIONGUARD_LOCAL_PAIR_TTL_SEC", "300")))
    exp_override = os.getenv("VISIONGUARD_LOCAL_PAIR_EXPIRES_AT", "").strip()
    code_digest = hashlib.sha256(expected.encode("utf-8")).hexdigest()

    with _pairing_lock:
        if exp_override:
            try:
                expires_at = float(exp_override)
            except ValueError:
                expires_at = now - 1.0
        else:
            issued = _pair_first_seen.setdefault(code_digest, now)
            expires_at = issued + ttl_sec

        if now > expires_at:
            raise HTTPException(status_code=401, detail="Local engine pairing code has expired. Start a new pairing session.")

        if code_digest in _consumed_pair_digests:
            raise HTTPException(status_code=401, detail="Local engine pairing code has already been used.")

        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="Invalid local engine pairing code.")

        _consumed_pair_digests.add(code_digest)


def _is_auth_required() -> bool:
    default = "true" if _deploy_mode() in ("cloud", "local_engine") else "false"
    return os.getenv("VISIONGUARD_REQUIRE_AUTH", default).strip().lower() in ("1", "true", "yes")
ALLOWED_UI_IMAGE_EXTS = SUPPORTED_IMAGE_EXTENSIONS | {".bmp", ".jfif", ".tif", ".tiff", ".heic", ".heif"}


def _max_image_upload_bytes() -> int:
    return max(1024 * 1024, int(float(os.getenv("VISIONGUARD_MAX_IMAGE_MB", "25")) * 1024 * 1024))


def _max_video_upload_bytes() -> int:
    return max(1024 * 1024, int(float(os.getenv("VISIONGUARD_MAX_VIDEO_MB", "250")) * 1024 * 1024))


async def _read_upload_bounded(upload: UploadFile, max_bytes: int, kind: str) -> bytes:
    """Read an uploaded stream in 1 MB chunks, rejecting oversized files with HTTP 413."""
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = round(max_bytes / (1024 * 1024), 1)
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded {kind} exceeds maximum allowed size of {limit_mb} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_uploaded_image_bgr(raw_bytes: bytes, filename: str = "upload") -> np.ndarray:
    """Decode uploaded image bytes in memory with EXIF transpose and optional HEIC/HEIF support."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail=f"Uploaded image '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    if ext in (".heic", ".heif"):
        for mod_name in ("pillow_heif", "pi_heif"):
            try:
                if importlib.util.find_spec(mod_name) is not None:
                    mod = importlib.import_module(mod_name)
                    if hasattr(mod, "register_heif_opener"):
                        mod.register_heif_opener()
                    break
            except Exception:
                pass

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_im:
            return load_image_bgr(pil_im)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            return bgr
        if ext in (".heic", ".heif"):
            raise HTTPException(
                status_code=400,
                detail=f"Unable to decode HEIC/HEIF image '{filename}'; install pillow-heif or provide JPEG/PNG/WebP.",
            )
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file '{filename}'.")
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


class RegisterPayload(BaseModel):
    email: str
    password: str
    full_name: str = "Vision Operator"


class LoginPayload(BaseModel):
    email: str
    password: str


class LocalPairPayload(BaseModel):
    pair_code: str


class CreateVideoJobPayload(BaseModel):
    media_id: str
    tracker_type: str = "bytetrack"
    stride: int = 1
    max_frames: int = 120


class VisionGuardRuntime:
    """Thread-safe holder around AIVisionPipeline and live dashboard state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.RLock()
        self._bootstrap_lock = threading.Lock()
        self.object_model_key = "auto"
        self.pipeline: Optional[AIVisionPipeline] = None
        self.cnn_classifier: Optional[VehicleClassifierCNN] = None
        self._last_raw_frame_bgr: Optional[np.ndarray] = None
        self._last_annotated_bgr: Optional[np.ndarray] = None
        ov_probe = probe_openvino_devices()
        initial_settings = SettingsPayload().model_dump()
        env_backend = os.getenv("VISIONGUARD_ACCEL_BACKEND", "").strip()
        if env_backend:
            initial_settings["accel_backend"] = normalize_accel_backend(env_backend)
        elif not ov_probe.get("intel_gpu_available"):
            initial_settings["accel_backend"] = "AUTO"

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
                "three_wheelers": 0,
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
                    "three_wheelers": 0,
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
                    "three_wheelers": 0,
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
                    "three_wheelers": 0,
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
            "settings": initial_settings,
            "hardware": self._initial_hardware_info(
                requested_backend=initial_settings["accel_backend"],
                ov_probe=ov_probe,
            ),
        }
        self._ocr_metrics = self._fresh_ocr_metrics()
        self.state["ocr_telemetry"] = self._build_ocr_telemetry(self.state["hardware"]["ocr_device"])
        self._event_seq = 0
        self._plate_by_track: Dict[int, dict] = {}
        self._seen_classes_by_track: Dict[int, str] = {}
        self._camera_states: Dict[str, Dict[str, Any]] = {}
        self._camera_track_caches: Dict[str, Dict[str, Any]] = {}
        self._active_track_camera: str = "default"
        self._sync_default_camera_aliases()

    @staticmethod
    def _fresh_ocr_metrics() -> Dict[str, Any]:
        return {
            "total_plate_detections": 0,
            "total_ocr_attempts": 0,
            "successful_ocr_attempts": 0,
            "failed_ocr_attempts": 0,
            "skipped_ocr_attempts": 0,
            "roi_cache_skips": 0,
            "ocr_eligibility_skips": 0,
            "confirmed_reads": 0,
            "uncertain_reads": 0,
            "rejected_unreadable": 0,
            "cached_ocr_hits": 0,
            "ocr_retries": 0,
            "unique_texts": set(),
            "confirmed_assoc_keys": set(),
            "ocr_ms_samples": [],
            "frame_ocr_ms_samples": [],
        }

    def _get_camera_state(self, camera_id: str = "default") -> Dict[str, Any]:
        cam_key = str(camera_id or "default")
        if cam_key not in self._camera_states:
            self._camera_states[cam_key] = {
                "plate_by_track": self._plate_by_track if cam_key == "default" else {},
                "seen_classes_by_track": self._seen_classes_by_track if cam_key == "default" else {},
                "plate_records": [],
                "alerts": [],
                "recent_detections": [],
                "ocr_metrics": self._ocr_metrics if cam_key == "default" else self._fresh_ocr_metrics(),
                "last_frame_idx": None,
            }
        return self._camera_states[cam_key]

    def _sync_default_camera_aliases(self) -> None:
        cam = self._get_camera_state("default")
        self._plate_by_track = cam["plate_by_track"]
        self._seen_classes_by_track = cam["seen_classes_by_track"]
        self._ocr_metrics = cam["ocr_metrics"]

    def _swap_tracker_camera_locked(self, pipe: AIVisionPipeline, camera_id: str) -> None:
        """Preserve per-camera tracker state inside _infer_lock so independent cameras never collide."""
        cam_key = str(camera_id or "default")
        if cam_key == self._active_track_camera:
            return
        prev_key = self._active_track_camera
        pred = getattr(pipe.object_detector.model, "predictor", None)
        pred_trackers = list(getattr(pred, "trackers", [])) if pred is not None else []
        self._camera_track_caches[prev_key] = {
            "plate_cache": dict(pipe.tracker.track_plate_cache),
            "history": dict(pipe.tracker.track_history),
            "seen": set(pipe.tracker.total_tracks_seen),
            "pred_trackers": pred_trackers,
        }
        saved = self._camera_track_caches.get(cam_key)
        if saved is not None:
            pipe.tracker.track_plate_cache = dict(saved["plate_cache"])
            pipe.tracker.track_history = dict(saved["history"])
            pipe.tracker.total_tracks_seen = set(saved["seen"])
            if pred is not None and hasattr(pred, "trackers"):
                pred.trackers = list(saved["pred_trackers"])
        else:
            pipe.reset_tracking()
        self._active_track_camera = cam_key

    def _build_ocr_telemetry(self, ocr_backend: Optional[str], metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        m = self._ocr_metrics if metrics is None else metrics
        total_det = int(m["total_plate_detections"])
        attempts = int(m["total_ocr_attempts"])
        succ_attempts = int(m.get("successful_ocr_attempts", 0))
        fail_attempts = int(m.get("failed_ocr_attempts", max(0, attempts - succ_attempts)))
        skipped_attempts = int(m.get("skipped_ocr_attempts", 0))
        confirmed = int(m["confirmed_reads"])
        samples = m["ocr_ms_samples"]
        frame_samples = m.get("frame_ocr_ms_samples", [])
        avg_ms = round(float(np.mean(samples)), 1) if samples else None
        median_ms = round(float(np.median(samples)), 1) if samples else None
        p95_ms = round(float(np.percentile(samples, 95)), 1) if samples else None
        avg_frame_ms = round(float(np.mean(frame_samples)), 1) if frame_samples else None
        # Compute OCR success rate strictly over genuine non-skipped recognition attempts (excluding cached frame re-emissions)
        success_rate = round(succ_attempts / float(attempts), 4) if attempts > 0 else None
        confirmed_det_rate = round(confirmed / float(total_det), 4) if total_det > 0 else None
        return {
            "total_plate_detections": total_det,
            "total_ocr_attempts": attempts,
            "successful_ocr_attempts": succ_attempts,
            "failed_ocr_attempts": fail_attempts,
            "skipped_ocr_attempts": skipped_attempts,
            "roi_cache_skips": int(m.get("roi_cache_skips", 0)),
            "ocr_eligibility_skips": int(m.get("ocr_eligibility_skips", 0)),
            "unique_plates_processed": len(m["unique_texts"]),
            "confirmed_reads": confirmed,
            "uncertain_reads": int(m["uncertain_reads"]),
            "rejected_unreadable": int(m["rejected_unreadable"]),
            "ocr_success_rate": success_rate,
            "confirmed_detection_rate": confirmed_det_rate,
            "avg_ocr_ms": avg_ms,
            "median_ocr_ms": median_ms,
            "p95_ocr_ms": p95_ms,
            "avg_frame_ocr_ms": avg_frame_ms,
            "cached_ocr_hits": int(m["cached_ocr_hits"]),
            "ocr_retries": int(m["ocr_retries"]),
            "confirmed_vehicle_associations": len(m["confirmed_assoc_keys"]),
            "ocr_backend": ocr_backend or "Unavailable",
        }

    def reset_ocr_telemetry(self, camera_id: str = "default") -> None:
        with self._lock:
            cam_key = str(camera_id or "default")
            cam = self._get_camera_state(cam_key)
            cam["ocr_metrics"] = self._fresh_ocr_metrics()
            if cam_key == "default":
                self._ocr_metrics = cam["ocr_metrics"]
            ocr_dev = (self.state.get("hardware") or {}).get("ocr_device")
            self.state["ocr_telemetry"] = self._build_ocr_telemetry(ocr_dev, cam["ocr_metrics"])

    def reset_camera(self, camera_id: str = "default") -> dict:
        """Deterministically clear tracker cache, per-track plate/class maps, alerts, and OCR telemetry for one camera."""
        cam_key = str(camera_id or "default")
        with self._infer_lock:
            self._camera_track_caches.pop(cam_key, None)
            if self._active_track_camera == cam_key and self.pipeline is not None and not self.pipeline.is_closed:
                self.pipeline.reset_tracking()
            elif cam_key == "default" and len(self._camera_track_caches) == 0 and self.pipeline is not None and not self.pipeline.is_closed:
                self.pipeline.reset_tracking()
        with self._lock:
            cam = self._get_camera_state(cam_key)
            cam["plate_by_track"].clear()
            cam["seen_classes_by_track"].clear()
            cam["plate_records"].clear()
            cam["alerts"].clear()
            cam["recent_detections"].clear()
            cam["last_frame_idx"] = None
            cam["ocr_metrics"] = self._fresh_ocr_metrics()
            if cam_key == "default":
                self._ocr_metrics = cam["ocr_metrics"]
                self._plate_by_track = cam["plate_by_track"]
                self._seen_classes_by_track = cam["seen_classes_by_track"]
            self.state["plate_records"] = [
                p for p in self.state.get("plate_records", [])
                if p.get("camera_id", "default") != cam_key
            ]
            self.state["alerts"] = [
                a for a in self.state.get("alerts", [])
                if a.get("camera_id", "default") != cam_key
            ]
            self.state["recent_detections"] = [
                d for d in self.state.get("recent_detections", [])
                if d.get("camera_id", "default") != cam_key
            ]
            ocr_dev = (self.state.get("hardware") or {}).get("ocr_device")
            self.state["ocr_telemetry"] = self._build_ocr_telemetry(ocr_dev, cam["ocr_metrics"])
            return json.loads(json.dumps(self.state["ocr_telemetry"]))

    @staticmethod
    def _initial_hardware_info(
        requested_backend: Optional[str] = None,
        ov_probe: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ov_probe = ov_probe if ov_probe is not None else probe_openvino_devices()
        default_req = normalize_accel_backend(requested_backend) if requested_backend else SettingsPayload().accel_backend
        cuda_ok = torch.cuda.is_available()
        if cuda_ok and default_req != "CPU":
            dev_name = torch.cuda.get_device_name(0)
            active = "CUDA"
            obj_dev = f"CUDA ({dev_name})"
            pl_dev = f"CUDA ({dev_name})"
            ocr_dev = (
                "Pending OpenVINO GPU Verification"
                if ov_probe.get("intel_gpu_available")
                else "CPU (ONNX Runtime CPUExecutionProvider)"
            )
        elif ov_probe.get("intel_gpu_available") and default_req in ("INTEL_GPU", "AUTO"):
            dev_name = "Pending OpenVINO iGPU Verification"
            active = "Pending Verification"
            obj_dev = "Pending OpenVINO GPU Verification"
            pl_dev = "Pending OpenVINO GPU Verification"
            ocr_dev = "Pending OpenVINO GPU Verification"
        else:
            dev_name = "CPU"
            active = "CPU"
            obj_dev = "PyTorch CPU"
            pl_dev = "PyTorch CPU"
            ocr_dev = "CPU (ONNX Runtime CPUExecutionProvider)"
        return {
            "cuda_available": cuda_ok,
            "device_name": dev_name,
            "requested_backend": default_req,
            "active_backend": active,
            "object_detector_device": obj_dev,
            "plate_detector_device": pl_dev,
            "ocr_device": ocr_dev,
            "intel_gpu_available": bool(ov_probe.get("intel_gpu_available")),
            "intel_gpu_name": ov_probe.get("intel_gpu_name"),
            "openvino_version": ov_probe.get("openvino_version"),
            "openvino_devices": list(ov_probe.get("available_devices") or []),
            "host_os": platform.system(),
            "host_arch": platform.machine(),
            "cpu_cores": int(os.cpu_count() or 1),
            "host_mode": "local",
            "fallback_used": False,
            "fallback_reason": None,
            "ocr_execution_stats": None,
            "active_model": "YOLO26n (Existing)",
            "active_model_key": "auto",
            "model_architecture": "YOLO26n",
            "model_loading_status": "Initializing",
            "dual_detector_active": False,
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
            "openvino_devices": list(ov_probe.get("available_devices") or []),
            "host_os": platform.system(),
            "host_arch": platform.machine(),
            "cpu_cores": int(os.cpu_count() or 1),
            "host_mode": "local",
            "fallback_used": bool(info.get("fallback_used", False)),
            "fallback_reason": info.get("fallback_reason"),
            "ocr_execution_stats": info.get("ocr_execution_stats"),
            "active_model": str(info.get("object_model_label", "YOLO26n (Existing)")),
            "active_model_key": str(info.get("object_model_key", "auto")),
            "model_architecture": str(info.get("object_model_architecture", "YOLO26n")),
            "model_loading_status": str(info.get("model_loading_status", "Loaded • Verified")),
            "dual_detector_active": bool(info.get("dual_detector_active", False)),
        }

    def _resolve_object_weights(self, model_key: str) -> str:
        if model_key in ("uvh26", "uvh26_dual"):
            if not UVH26_MODEL_PT.exists():
                raise FileNotFoundError(f"Required UVH-26 checkpoint missing: {UVH26_MODEL_PT}")
            return str(UVH26_MODEL_PT)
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
        fname = valid.get(model_key)
        if fname is None:
            raise ValueError(
                f"Unsupported object_model '{model_key}'. Valid options: {sorted(list(valid.keys()) + ['auto', 'uvh26', 'uvh26_dual'])}"
            )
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
                dual_general_path = None
                if obj_key == "uvh26_dual":
                    if not YOLO26N_MODEL_PT.exists():
                        raise FileNotFoundError(f"Required YOLO26n general detector checkpoint missing: {YOLO26N_MODEL_PT}")
                    dual_general_path = str(YOLO26N_MODEL_PT)
                imgsz_override = (
                    416
                    if obj_key == "yolo26n_ov"
                    else (640 if obj_key in ("yolo26n_ov640", "yolo26n_ov_gpu", "uvh26", "uvh26_dual") else None)
                )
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
                    dual_general_model_path=dual_general_path,
                    object_model_key=str(obj_key or "auto"),
                )
                try:
                    pipe.warmup()
                except Exception:
                    pipe.close()
                    raise
                with self._lock:
                    self.pipeline = pipe
                    self._sync_hardware_state(pipe)
                return pipe
            return cur_pipe

    def update_settings(self, payload: SettingsPayload) -> dict:
        normalized_accel = normalize_accel_backend(payload.accel_backend)
        if payload.object_model not in ("", "auto", None):
            self._resolve_object_weights(payload.object_model)
        new_settings = payload.model_dump()
        new_settings["accel_backend"] = normalized_accel
        with self._infer_lock:
            old_pipe: Optional[AIVisionPipeline] = None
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
                    old_pipe = self.pipeline
                    self.pipeline = None  # Detach before deterministic close outside _lock
                else:
                    self.pipeline.object_detector.conf_threshold = float(payload.obj_conf)
                    self.pipeline.plate_detector.conf_threshold = float(payload.plate_conf)
                    self.pipeline.ocr_engine.min_confidence = float(payload.ocr_min_conf)
                    self.pipeline.tracker.ocr_interval = int(payload.ocr_interval)
                    if payload.tracker_type != self.pipeline.tracker.tracker_type:
                        self.pipeline.tracker.tracker_type = payload.tracker_type
                        self.pipeline.tracker.tracker_cfg = f"{payload.tracker_type}.yaml"
                        self.pipeline.reset_tracking()
            if old_pipe is not None:
                old_pipe.close()
                del old_pipe
            try:
                self.ensure_pipeline()
            except Exception:
                rollback_pipe: Optional[AIVisionPipeline] = None
                with self._lock:
                    self.state["settings"] = prev_settings
                    self.state["processing_mode"] = prev_settings.get("processing_mode", "balanced")
                    rollback_pipe = self.pipeline
                    self.pipeline = None
                if rollback_pipe is not None:
                    rollback_pipe.close()
                    del rollback_pipe
                try:
                    self.ensure_pipeline()
                except Exception:
                    pass
                raise
            with self._lock:
                return dict(self.state["settings"])

    def close(self) -> None:
        """Deterministically detach and close any loaded pipeline outside _lock."""
        with self._infer_lock:
            with self._lock:
                old_pipe = self.pipeline
                self.pipeline = None
            if old_pipe is not None:
                old_pipe.close()
                del old_pipe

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
                try:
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
                except (FileNotFoundError, RuntimeError) as exc:
                    with self._lock:
                        self.state["source_status"] = "MODEL_MISSING"
                        self.state["hardware"]["model_loading_status"] = f"Error: {exc}"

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
        camera_id: str = "default",
    ) -> dict:
        cam_key = str(camera_id or "default")
        with self._infer_lock:
            pipe = self.ensure_pipeline()
            if track:
                self._swap_tracker_camera_locked(pipe, cam_key)
                cam_check = self._get_camera_state(cam_key)
                prev_idx = cam_check["last_frame_idx"]
                if (prev_idx is not None and frame_idx < prev_idx) or (
                    source_mode in ("camera", "video") and frame_idx == 0 and prev_idx is not None
                ):
                    pipe.reset_tracking()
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
            "three_wheelers": 0,
            "other_vehicles": 0,
            "bicycles": 0,
            "trucks": 0,
        }
        active_counts = {
            "people": 0,
            "cars": 0,
            "buses": 0,
            "motorcycles": 0,
            "three_wheelers": 0,
            "other_vehicles": 0,
            "bicycles": 0,
            "trucks": 0,
        }
        for obj in res.objects:
            target_key = classify_detection_bucket(obj.class_name, obj.class_id, obj.taxonomy)
            if target_key in counts:
                counts[target_key] += 1
                if track and obj.track_id is not None:
                    active_counts[target_key] += 1

        vehicles_total = (
            counts["cars"]
            + counts["buses"]
            + counts["motorcycles"]
            + counts["trucks"]
            + counts["three_wheelers"]
            + counts["other_vehicles"]
        )
        active_vehicles = (
            active_counts["cars"]
            + active_counts["buses"]
            + active_counts["motorcycles"]
            + active_counts["trucks"]
            + active_counts["three_wheelers"]
            + active_counts["other_vehicles"]
        )
        active_tracked_total = sum(1 for o in res.objects if o.track_id is not None) if track else 0
        active_plates_count = sum(1 for p in res.plates if p.plate.vehicle_track_id is not None) if track else 0
        unique_tracks = len(pipe.tracker.total_tracks_seen) if track else 0

        with self._lock:
            cam = self._get_camera_state(cam_key)
            prev_f_idx = cam["last_frame_idx"]
            backward_jump = (prev_f_idx is not None and frame_idx < prev_f_idx)
            fresh_stream = (
                (not track)
                or frame_idx == 0
                or source_mode == "image"
                or backward_jump
                or (prev_f_idx is None and analyzed_frames == 1)
            )
            cam["last_frame_idx"] = int(frame_idx)
            self._last_raw_frame_bgr = frame_bgr.copy()
            self._last_annotated_bgr = annotated
            new_det_items: List[dict] = []
            for obj in res.objects[:12]:
                self._event_seq += 1
                obj_thumb = _crop_thumbnail_uri(frame_bgr, obj.bbox_xyxy, max_dim=112)
                bucket_key = classify_detection_bucket(obj.class_name, obj.class_id, obj.taxonomy)
                bucket_hex = {
                    "people": "#00D68F",
                    "bicycles": "#F59E0B",
                    "cars": "#D9A441",
                    "motorcycles": "#F0BD55",
                    "three_wheelers": "#FB923C",
                    "buses": "#EF4444",
                    "trucks": "#D9A441",
                    "other_vehicles": "#A3A3A3",
                }
                new_det_items.append({
                    "id": f"det-{self._event_seq}",
                    "camera_id": cam_key,
                    "class_name": obj.class_name if obj.taxonomy == "uvh26" else obj.class_name.title(),
                    "raw_class": obj.class_name,
                    "class_id": obj.class_id,
                    "taxonomy": obj.taxonomy,
                    "model_source": obj.model_source,
                    "is_vehicle": bool(obj.is_vehicle),
                    "confidence": round(float(obj.confidence), 2),
                    "track_id": obj.track_id,
                    "source_name": source_label,
                    "timestamp": ts_full,
                    "time_only": ts_short,
                    "thumbnail_b64": obj_thumb,
                    "bbox_xyxy": [round(float(v), 1) for v in obj.bbox_xyxy],
                    "color_hex": bucket_hex.get(bucket_key, CLASS_HEX_COLORS.get(obj.class_id, "#D9A441")),
                })

            if fresh_stream:
                cam["recent_detections"] = list(new_det_items)
                cam["seen_classes_by_track"].clear()
                cam["plate_by_track"].clear()
                cam["plate_records"].clear()
                cam["alerts"].clear()
                cam["ocr_metrics"] = self._fresh_ocr_metrics()
                if cam_key == "default":
                    self._ocr_metrics = cam["ocr_metrics"]
                self.state["recent_detections"] = list(new_det_items)
                self.state["plate_records"] = [
                    p for p in self.state.get("plate_records", [])
                    if p.get("camera_id", "default") != cam_key
                ]
                self.state["alerts"] = [
                    a for a in self.state.get("alerts", [])
                    if a.get("camera_id", "default") != cam_key
                ]
            else:
                cam["recent_detections"] = (new_det_items + cam["recent_detections"])[:60]
                self.state["recent_detections"] = (new_det_items + self.state["recent_detections"])[:60]

            if track:
                for obj in res.objects:
                    if obj.track_id is not None:
                        cam["seen_classes_by_track"][obj.track_id] = obj.class_name

            cam_metrics = cam["ocr_metrics"]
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
                    "camera_id": cam_key,
                    "plate_text": rec.ocr.text or "",
                    "raw_text": rec.ocr.raw_text or "",
                    "normalized_text": rec.ocr.normalized_text or "",
                    "syntax_repaired": bool(rec.ocr.syntax_repaired),
                    "validation_reason": rec.ocr.validation_reason or "",
                    "retry_count": int(rec.ocr.retry_count),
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
                cam_metrics["total_plate_detections"] += 1
                if entry["recognition_status"] == "Confirmed":
                    cam_metrics["confirmed_reads"] += 1
                    if v_idx is not None:
                        assoc_k = f"t:{tid}" if tid is not None else f"v:{v_idx}"
                        cam_metrics["confirmed_assoc_keys"].add((assoc_k, entry["plate_text"]))
                elif entry["recognition_status"] == "Uncertain":
                    cam_metrics["uncertain_reads"] += 1
                else:
                    cam_metrics["rejected_unreadable"] += 1
                if entry["plate_text"]:
                    cam_metrics["unique_texts"].add(entry["plate_text"])
                new_plate_items.append(entry)
                if tid is not None and entry["plate_text"]:
                    cam["plate_by_track"][tid] = entry

                if entry["plate_text"]:
                    alert_item = {
                        "id": f"al-{self._event_seq}",
                        "camera_id": cam_key,
                        "severity": "info" if entry["recognition_status"] == "Confirmed" else "warning",
                        "title": f"Plate {entry['recognition_status']}: {entry['plate_text']}",
                        "detail": (
                            f"Vehicle Track #{tid}" if tid is not None else "Unlinked Plate Crop"
                        ) + f" • OCR Conf {entry['ocr_confidence']*100:.1f}%",
                        "timestamp": ts_short,
                        "source": source_label,
                    }
                    cam["alerts"].insert(0, alert_item)
                    self.state["alerts"].insert(0, alert_item)
                elif entry["status"] == "LOW_CONFIDENCE":
                    alert_item = {
                        "id": f"al-{self._event_seq}",
                        "camera_id": cam_key,
                        "severity": "warning",
                        "title": "Uncertain Plate Flagged",
                        "detail": f"Raw '{entry['raw_text']}' below confidence threshold ({entry['ocr_confidence']*100:.1f}%)",
                        "timestamp": ts_short,
                        "source": source_label,
                    }
                    cam["alerts"].insert(0, alert_item)
                    self.state["alerts"].insert(0, alert_item)

            if fresh_stream:
                cam["plate_records"] = list(new_plate_items)
                other_plates = [p for p in self.state.get("plate_records", []) if p.get("camera_id", "default") != cam_key]
                self.state["plate_records"] = (new_plate_items + other_plates)[:40]
            else:
                merged_plates: List[dict] = list(cam["plate_by_track"].values())
                for np_item in new_plate_items:
                    if np_item["vehicle_track_id"] is None:
                        merged_plates.append(np_item)
                merged_plates.sort(key=lambda x: x["timestamp"], reverse=True)
                cam["plate_records"] = merged_plates[:40]
                other_plates = [p for p in self.state.get("plate_records", []) if p.get("camera_id", "default") != cam_key]
                self.state["plate_records"] = (cam["plate_records"] + other_plates)[:40]

            if counts["people"] + vehicles_total >= 6:
                crowd_alert = {
                    "id": f"al-crowd-{self._event_seq}",
                    "camera_id": cam_key,
                    "severity": "alert",
                    "title": f"Active Scene Activity ({len(res.objects)} objects)",
                    "detail": f"{counts['people']} people, {vehicles_total} vehicles on {source_label}",
                    "timestamp": ts_short,
                    "source": source_label,
                }
                cam["alerts"].insert(0, crowd_alert)
                self.state["alerts"].insert(0, crowd_alert)
            cam["alerts"] = cam["alerts"][:30]
            self.state["alerts"] = self.state["alerts"][:30]

            active_plates = cam["plate_records"] if track else new_plate_items
            plate_confirmed = sum(1 for p in active_plates if p.get("recognition_status") == "Confirmed")
            plate_uncertain = sum(1 for p in active_plates if p.get("recognition_status") == "Uncertain")
            plate_unreadable = sum(1 for p in active_plates if p.get("recognition_status") == "Unreadable")

            uniq_counts = {
                "people": 0,
                "cars": 0,
                "motorcycles": 0,
                "three_wheelers": 0,
                "other_vehicles": 0,
                "buses": 0,
                "trucks": 0,
                "bicycles": 0,
            }
            if track and cam["seen_classes_by_track"]:
                for cls_n in cam["seen_classes_by_track"].values():
                    u_key = classify_detection_bucket(cls_n)
                    if u_key in uniq_counts:
                        uniq_counts[u_key] += 1
            else:
                uniq_counts = dict(counts)
            uniq_vehicles = (
                uniq_counts["cars"]
                + uniq_counts["buses"]
                + uniq_counts["motorcycles"]
                + uniq_counts["trucks"]
                + uniq_counts["three_wheelers"]
                + uniq_counts["other_vehicles"]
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
                    "three_wheelers": counts["three_wheelers"],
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
                        "three_wheelers": counts["three_wheelers"],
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
                        "three_wheelers": active_counts["three_wheelers"],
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
                        "three_wheelers": uniq_counts["three_wheelers"],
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
            cam_metrics["total_ocr_attempts"] += int(res.ocr_calls_made)
            succ_calls = int(getattr(res, "ocr_successful_calls", 0))
            fail_calls = int(getattr(res, "ocr_failed_calls", max(0, int(res.ocr_calls_made) - succ_calls)))
            cam_metrics["successful_ocr_attempts"] += succ_calls
            cam_metrics["failed_ocr_attempts"] += fail_calls
            roi_skips = int(getattr(res, "roi_cache_skips", 0))
            elig_skips = int(getattr(res, "ocr_eligibility_skips", 0))
            cam_metrics["roi_cache_skips"] += roi_skips
            cam_metrics["ocr_eligibility_skips"] += elig_skips
            cam_metrics["skipped_ocr_attempts"] += roi_skips + elig_skips
            cam_metrics["cached_ocr_hits"] += int(res.ocr_cache_hits)
            cam_metrics["ocr_retries"] += int(res.ocr_retries)
            call_latencies = list(getattr(res, "ocr_call_latencies_ms", None) or [])
            if call_latencies:
                cam_metrics["ocr_ms_samples"].extend(float(v) for v in call_latencies)
                if len(cam_metrics["ocr_ms_samples"]) > 1000:
                    cam_metrics["ocr_ms_samples"] = cam_metrics["ocr_ms_samples"][-1000:]
            if res.ocr_calls_made > 0:
                cam_metrics["frame_ocr_ms_samples"].append(float(res.ocr_ms))
                if len(cam_metrics["frame_ocr_ms_samples"]) > 500:
                    cam_metrics["frame_ocr_ms_samples"] = cam_metrics["frame_ocr_ms_samples"][-500:]
            if cam_key == "default":
                self._sync_default_camera_aliases()
            self.state["ocr_telemetry"] = self._build_ocr_telemetry(self.state["hardware"].get("ocr_device"), cam_metrics)

            return json.loads(json.dumps(self.state))

    def get_snapshot(self) -> dict:
        self._bootstrap_if_empty()
        with self._lock:
            return json.loads(json.dumps(self.state))

    def get_health_snapshot(self) -> dict:
        """Return immediate hardware/settings state without blocking health checks on cold GPU warmup."""
        with self._lock:
            return json.loads(json.dumps(self.state))


runtime = VisionGuardRuntime()
db = DatabaseManager()
auth_mgr = AuthManager(db)
storage_mgr = StorageManager(signing_secret=auth_mgr.secret)
rate_limiter = SlidingWindowRateLimiter(int(os.getenv("VISIONGUARD_RATE_LIMIT_PER_MIN", "180")))
_ws_loop: Optional[asyncio.AbstractEventLoop] = None
_ws_clients_lock = threading.Lock()
_ws_clients_by_user: Dict[str, set] = {}


def _emit_job_ws(user_id: str, job_payload: Dict[str, Any]) -> None:
    loop = _ws_loop
    if loop is None or loop.is_closed():
        return
    with _ws_clients_lock:
        targets = list(_ws_clients_by_user.get(user_id, set()))
    for ws in targets:
        try:
            asyncio.run_coroutine_threadsafe(ws.send_json({"type": "job_update", "job": job_payload}), loop)
        except Exception:
            pass


job_mgr = VideoJobManager(
    db=db,
    storage=storage_mgr,
    pipeline_provider=lambda _cfg: runtime.ensure_pipeline(),
    infer_lock=runtime._infer_lock,
    event_callback=_emit_job_ws,
)


def _check_rate_limit(
    request: Request,
    scope: str = "api",
    user_id: str = "",
    custom_limit: Optional[int] = None,
) -> None:
    client_ip = request.client.host if request.client else "unknown"
    ident = user_id or client_ip
    ok, retry_after = rate_limiter.check(scope, ident, custom_limit=custom_limit)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


def _require_user(request: Request, scope: str = "api") -> AuthUser:
    user = auth_mgr.resolve_request_user(request, require_auth=_is_auth_required())
    _check_rate_limit(request, scope=scope, user_id=user.user_id)
    return user


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _ws_loop
    _ws_loop = asyncio.get_running_loop()
    try:
        yield
    finally:
        job_mgr.shutdown()
        runtime.close()
        _ws_loop = None


DEFAULT_TRUSTED_CORS_ORIGINS = [
    "http://127.0.0.1:8080",
    "http://localhost:8080",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:3000",
    "http://localhost:3000",
]
DEFAULT_TRUSTED_ORIGIN_REGEX = (
    r"^https://(?:visionguard-intelligent-surveillanc|visionguard-intelligent-surve-[a-z0-9-]+|"
    r"visionguard-intell-[a-z0-9-]+|vision-ai-[a-z0-9-]+)\.vercel\.app$"
    r"|^https?://(127\.0\.0\.1|localhost)(:\d+)?$"
)

_raw_cors_env = (os.getenv("VISIONGUARD_CORS_ORIGINS") or os.getenv("CORS_ALLOWED_ORIGINS") or "").strip()
if _raw_cors_env:
    _parsed_cors = [
        o.strip().rstrip("/")
        for o in _raw_cors_env.split(",")
        if o.strip() and o.strip() != "*" and o.strip().startswith(("http://", "https://"))
    ]
    _cors_origins = _parsed_cors or list(DEFAULT_TRUSTED_CORS_ORIGINS)
    _cors_origin_regex = os.getenv("VISIONGUARD_CORS_ORIGIN_REGEX", "").strip() or None
else:
    _cors_origins = list(DEFAULT_TRUSTED_CORS_ORIGINS)
    _cors_origin_regex = os.getenv("VISIONGUARD_CORS_ORIGIN_REGEX", DEFAULT_TRUSTED_ORIGIN_REGEX).strip() or DEFAULT_TRUSTED_ORIGIN_REGEX

_cors_origin_re = re.compile(_cors_origin_regex) if _cors_origin_regex else None


def is_trusted_origin(origin: Optional[str]) -> bool:
    """Verify HTTP/WebSocket Origin strictly against local loopback and Vercel origins (no wildcard '*')."""
    if origin is None or not str(origin).strip():
        return True
    cleaned = str(origin).strip().rstrip("/")
    if cleaned in _cors_origins:
        return True
    if _cors_origin_re is not None and _cors_origin_re.match(cleaned) is not None:
        return True
    return False


_cors_has_pna = "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters

app = FastAPI(title="AI VisionGuard API", version="1.0.0", lifespan=lifespan)
_cors_kwargs: Dict[str, Any] = {
    "allow_origins": _cors_origins,
    "allow_origin_regex": _cors_origin_regex,
    "allow_credentials": True,
    "allow_methods": ["GET", "POST", "OPTIONS"],
    "allow_headers": [
        "Content-Type",
        "Authorization",
        "X-Requested-With",
        "Accept",
        "Access-Control-Request-Private-Network",
    ],
}
if _cors_has_pna:
    _cors_kwargs["allow_private_network"] = True
app.add_middleware(CORSMiddleware, **_cors_kwargs)


@app.middleware("http")
async def _private_network_access_middleware(request: Request, call_next):
    """Enforce origin-gated Chromium Private Network Access & security headers cleanly."""
    resp = await call_next(request)
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    req_origin = request.headers.get("origin")
    if req_origin and not is_trusted_origin(req_origin):
        if "access-control-allow-private-network" in resp.headers:
            del resp.headers["access-control-allow-private-network"]
        if "access-control-allow-origin" in resp.headers:
            del resp.headers["access-control-allow-origin"]
    elif request.headers.get("access-control-request-private-network") == "true" and is_trusted_origin(req_origin):
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


@app.get("/api/health")
@app.get("/api/system/status")
def health() -> dict:
    s = runtime.get_health_snapshot()
    hw = s["hardware"]
    hw_probe = HardwareManager.detect_hardware()
    plate_ok = (ROOT / "models" / "number_plate" / "best.pt").exists()
    obj_ok = YOLO26N_MODEL_PT.exists() or UVH26_MODEL_PT.exists()
    cnn_ok = CUSTOM_CNN_MODEL_PT.exists()
    mode = _deploy_mode()
    return {
        "ok": True,
        "service": (
            "visionguard-cloud-backend"
            if mode == "cloud"
            else ("visionguard-local-engine" if mode == "local_engine" else "visionguard-local-backend")
        ),
        "deploy_mode": mode,
        "auth_required": _is_auth_required(),
        "pairing_enabled": bool(_local_pair_secret()),
        "local_only": mode in ("local", "local_engine"),
        "database_backend": db.backend_name,
        "database_ready": db.is_ready(),
        "storage_backend": storage_mgr.backend_name,
        "host_mode": mode,
        "bind_policy": os.getenv("VISIONGUARD_HOST", "0.0.0.0" if mode == "cloud" else "127.0.0.1"),
        "cors_policy": "restricted-loopback-and-vercel",
        "hardware": hw,
        "hardware_capabilities": hw_probe,
        "gpu_memory": HardwareManager.get_gpu_memory_stats(),
        "ocr_execution_stats": hw.get("ocr_execution_stats"),
        "ocr_telemetry": s.get("ocr_telemetry"),
        "settings": s["settings"],
        "plate_weights_exists": plate_ok,
        "cnn_weights_exists": cnn_ok,
        "models_ready": bool(plate_ok and obj_ok),
    }


@app.get("/api/hardware")
@app.get("/api/hardware/status")
def get_hardware_status(request: Request) -> dict:
    _check_rate_limit(request, scope="hardware")
    snap = runtime.get_health_snapshot()
    return {
        "ok": True,
        "deploy_mode": _deploy_mode(),
        "host_hardware": HardwareManager.detect_hardware(refresh=True),
        "gpu_memory": HardwareManager.get_gpu_memory_stats(),
        "active_pipeline_hardware": snap["hardware"],
    }


@app.post("/api/local/pair")
def pair_local_engine(payload: LocalPairPayload, request: Request) -> dict:
    req_origin = request.headers.get("origin")
    if req_origin and not is_trusted_origin(req_origin):
        raise HTTPException(status_code=403, detail="Origin not trusted for local engine pairing.")
    _check_rate_limit(request, scope="local_pair", custom_limit=5)
    _consume_local_pair_code(payload.pair_code)

    from backend.auth import DEFAULT_LOCAL_EMAIL, DEFAULT_LOCAL_USER_ID

    user_row = db.ensure_user(
        user_id=DEFAULT_LOCAL_USER_ID,
        email=DEFAULT_LOCAL_EMAIL,
        full_name="Local Operator",
        role="operator",
        password_hash="scrypt$00000000000000000000000000000000$00",
    )
    tok = auth_mgr.issue_token(user_row)
    return {"ok": True, "engine_mode": _deploy_mode(), **tok}


@app.post("/api/auth/register")
def register_user(payload: RegisterPayload, request: Request) -> dict:
    _check_rate_limit(request, scope="auth_register")
    return {"ok": True, **auth_mgr.register(payload.email, payload.password, payload.full_name)}


@app.post("/api/auth/login")
def login_user(payload: LoginPayload, request: Request) -> dict:
    _check_rate_limit(request, scope="auth_login")
    return {"ok": True, **auth_mgr.login(payload.email, payload.password)}


@app.post("/api/auth/logout")
def logout_user(request: Request) -> dict:
    user = auth_mgr.resolve_request_user(request, require_auth=True)
    if user.session_id:
        db.revoke_session(user.session_id)
    loop = _ws_loop
    if loop is not None and not loop.is_closed():
        with _ws_clients_lock:
            sockets = list(_ws_clients_by_user.get(user.user_id, set()))
        for ws in sockets:
            try:
                asyncio.run_coroutine_threadsafe(ws.close(code=1008), loop)
            except Exception:
                pass
    return {"ok": True}


@app.get("/api/auth/me")
def get_me(request: Request) -> dict:
    user = auth_mgr.resolve_request_user(request, require_auth=True)
    return {"ok": True, "user": user.to_public_dict()}


@app.get("/api/state")
def get_state(request: Request) -> dict:
    user = _require_user(request, scope="state")
    snap = runtime.get_snapshot()
    if _is_auth_required():
        snap["user"] = user.to_public_dict()
        snap["video_jobs"] = [job_mgr.serialize_job(j, user.user_id) for j in db.list_user_jobs(user.user_id, limit=25)]
    return snap


@app.post("/api/settings")
def post_settings(payload: SettingsPayload, request: Request) -> dict:
    _require_user(request, scope="settings")
    try:
        updated = runtime.update_settings(payload)
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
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
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
) -> dict:
    user = _require_user(request, scope="infer_image")
    if file is not None and file.filename:
        safe_name = Path(file.filename).name
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_UI_IMAGE_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_UI_IMAGE_EXTS)}",
            )
        raw_bytes = await _read_upload_bounded(file, _max_image_upload_bytes(), "image")
        bgr = await asyncio.to_thread(_decode_uploaded_image_bgr, raw_bytes, safe_name)
        label = f"Cam 01 - {safe_name}"
        src_name = safe_name
    elif sample_name:
        target = SAMPLE_IMAGES_DIR / Path(sample_name).name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Sample image not found: {sample_name}")
        bgr = load_image_bgr(target)
        label = f"Cam 01 - {target.name}"
        src_name = target.name
    else:
        raise HTTPException(status_code=400, detail="Provide an uploaded image file or sample_name.")

    try:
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
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        db.insert_detection_events(user.user_id, src_name, 0, state.get("recent_detections", []))
        db.insert_plate_records(user.user_id, src_name, state.get("plate_records", []))
    except Exception:
        pass
    return {"ok": True, "state": state}


@app.post("/api/cnn/classify")
async def classify_vehicle_cnn(request: Request, file: UploadFile = File(...), top_k: int = Form(default=3)) -> dict:
    _require_user(request, scope="cnn_classify")
    if not CUSTOM_CNN_MODEL_PT.exists():
        raise HTTPException(status_code=404, detail=f"Custom CNN weights missing: {CUSTOM_CNN_MODEL_PT}")
    raw_bytes = await _read_upload_bounded(file, _max_image_upload_bytes(), "image")
    bgr = await asyncio.to_thread(_decode_uploaded_image_bgr, raw_bytes, Path(file.filename or "crop.jpg").name)

    def _run_cnn():
        with runtime._infer_lock:
            if runtime.cnn_classifier is None:
                dev = "cuda:0" if torch.cuda.is_available() else "cpu"
                runtime.cnn_classifier = VehicleClassifierCNN(CUSTOM_CNN_MODEL_PT, device=dev)
            preds = runtime.cnn_classifier.classify(bgr, top_k=top_k)
            return preds, str(runtime.cnn_classifier.torch_device)

    preds, used_dev = await asyncio.to_thread(_run_cnn)
    return {"ok": True, "model": "imagenet_vehicle23_mobilenetv3", "device": used_dev, "predictions": preds}


@app.post("/api/upload/video")
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    async_job: bool = Form(default=False),
    tracker: Optional[str] = Form(default=None),
    stride: int = Form(default=2),
    max_frames: int = Form(default=120),
) -> dict:
    user = _require_user(request, scope="upload_video")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_UI_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video extension '{ext}'. Allowed: {sorted(ALLOWED_UI_VIDEO_EXTS)}",
        )
    raw_bytes = await _read_upload_bounded(file, _max_video_upload_bytes(), "video")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    orig_name = Path(file.filename or "upload.mp4").name
    stored = storage_mgr.put_bytes(
        user_id=user.user_id,
        category="uploads",
        filename=orig_name,
        data=raw_bytes,
        content_type=file.content_type or "video/mp4",
    )
    media_id = f"med_{uuid.uuid4().hex[:14]}"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        tf.write(raw_bytes)
        tmp_probe = Path(tf.name)
    try:
        cap = cv2.VideoCapture(str(tmp_probe))
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            ok, first = cap.read()
        finally:
            cap.release()
    finally:
        tmp_probe.unlink(missing_ok=True)

    if not ok or first is None or first.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode uploaded video file.")

    db.create_media_object(
        media_id=media_id,
        user_id=user.user_id,
        kind="upload_video",
        storage_backend=stored["storage_backend"],
        object_key=stored["object_key"],
        original_filename=orig_name,
        content_type=file.content_type or "video/mp4",
        size_bytes=len(raw_bytes),
        total_frames=total_frames,
        source_fps=src_fps,
    )

    # Maintain local legacy path in non-auth standalone tests cleanly
    safe_name = f"{int(time.time())}_{orig_name}"
    if not _is_auth_required():
        up_dir = UPLOAD_DIR / "videos"
        up_dir.mkdir(parents=True, exist_ok=True)
        (up_dir / safe_name).write_bytes(raw_bytes)

    preview_b64 = _bgr_to_data_uri(first, max_dim=960, quality=80)
    thumb_b64 = _bgr_to_data_uri(first, max_dim=320, quality=75)
    with runtime._lock:
        runtime.state["source_previews"]["video"]["preview_b64"] = thumb_b64
        runtime.state["source_previews"]["video"]["status"] = "active"
        runtime.state["source_previews"]["image"]["status"] = "idle"
        runtime.state["source_previews"]["camera"]["status"] = "idle"
        runtime.state["source_mode"] = "video"
        runtime.state["source_status"] = "PROCESSING" if async_job else "PROCESSING"
        runtime.state["source_label"] = f"Video - {orig_name}"
        runtime.state["frame_idx"] = 0
        runtime.state["total_frames"] = total_frames
        runtime.state["annotated_frame_b64"] = preview_b64
        runtime.state["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        settings_snap = dict(runtime.state["settings"])
        snapshot = json.loads(json.dumps(runtime.state))

    job_obj = None
    if async_job or _is_auth_required():
        if tracker:
            settings_snap["tracker_type"] = tracker
        job_obj = job_mgr.enqueue(
            user=user,
            input_media_id=media_id,
            total_frames=total_frames,
            settings_snapshot=settings_snap,
            stride=stride,
            max_frames=max_frames,
        )

    return {
        "ok": True,
        "media_id": media_id,
        "video_id": f"media/{media_id}" if _is_auth_required() else f"uploaded/{safe_name}",
        "filename": safe_name,
        "total_frames": total_frames,
        "source_fps": round(src_fps, 2),
        "preview_b64": preview_b64,
        "job": job_obj,
        "state": snapshot,
    }


@app.post("/api/jobs/video")
def create_video_job(payload: CreateVideoJobPayload, request: Request) -> dict:
    user = _require_user(request, scope="jobs")
    media = db.get_media_object(payload.media_id)
    if not media:
        raise HTTPException(status_code=404, detail=f"Media '{payload.media_id}' not found.")
    if media["user_id"] != user.user_id and user.role != "admin":
        raise HTTPException(status_code=403, detail="Forbidden: you do not own this video upload.")
    with runtime._lock:
        settings_snap = dict(runtime.state["settings"])
    settings_snap["tracker_type"] = payload.tracker_type or settings_snap.get("tracker_type", "bytetrack")
    job_obj = job_mgr.enqueue(
        user=user,
        input_media_id=payload.media_id,
        total_frames=int(media.get("total_frames") or 0),
        settings_snapshot=settings_snap,
        stride=payload.stride,
        max_frames=payload.max_frames,
    )
    return {"ok": True, "job": job_obj}


@app.get("/api/jobs")
def list_user_jobs(request: Request) -> dict:
    user = _require_user(request, scope="jobs")
    rows = db.list_user_jobs(user.user_id, limit=50)
    return {"ok": True, "jobs": [job_mgr.serialize_job(r, user.user_id) for r in rows]}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str, request: Request) -> dict:
    user = _require_user(request, scope="jobs")
    row = db.get_video_job(job_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if row["user_id"] != user.user_id and user.role != "admin":
        raise HTTPException(status_code=403, detail="Forbidden: cannot access another user's video job.")
    return {"ok": True, "job": job_mgr.serialize_job(row, user.user_id)}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_video_job(job_id: str, request: Request) -> dict:
    user = _require_user(request, scope="jobs")
    try:
        job_obj = job_mgr.cancel_job(job_id, user)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"ok": True, "job": job_obj}


@app.post("/api/jobs/{job_id}/retry")
def retry_video_job(job_id: str, request: Request) -> dict:
    user = _require_user(request, scope="jobs")
    with runtime._lock:
        settings_snap = dict(runtime.state["settings"])
    try:
        job_obj = job_mgr.retry_job(job_id, user, settings_snap)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"ok": True, "job": job_obj}


@app.get("/api/plates/history")
def get_user_plate_history(request: Request, q: str = "", limit: int = 100) -> dict:
    user = _require_user(request, scope="history")
    return {"ok": True, "records": db.list_user_plates(user.user_id, query=q, limit=limit)}


@app.get("/api/detections/history")
def get_user_detection_history(request: Request, limit: int = 100) -> dict:
    user = _require_user(request, scope="history")
    return {"ok": True, "detections": db.list_user_detections(user.user_id, limit=limit)}


@app.get("/api/storage/signed/{token}")
def download_signed_private_object(token: str):
    try:
        path, fname = storage_mgr.read_local_object_for_token(token)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    media_type = "video/mp4" if path.suffix.lower() == ".mp4" else "application/octet-stream"
    return FileResponse(str(path), media_type=media_type, filename=fname)


def _resolve_video_path(video_id: str, user_id: Optional[str] = None, role: str = "operator", temp_dir: Optional[Path] = None) -> Path:
    if video_id.startswith("media/"):
        mid = video_id.split("/", 1)[1]
        media = db.get_media_object(mid)
        if not media:
            raise FileNotFoundError(f"Video media '{mid}' not found.")
        if user_id and media["user_id"] != user_id and role != "admin":
            raise PermissionError("Forbidden: cannot stream another user's private upload.")
        dest_dir = temp_dir or (UPLOAD_DIR / "tmp_ws")
        return storage_mgr.materialize_to_temp(str(media["object_key"]), dest_dir / Path(str(media["original_filename"])).name)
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
def export_detections_csv(request: Request):
    _require_user(request, scope="export_csv")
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
def flag_hitl_sample(payload: HITLFlagPayload, request: Request) -> dict:
    """Queue a flagged sample for human verification (never auto-trains weights)."""
    _require_user(request, scope="hitl")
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
def list_hitl_samples(request: Request) -> dict:
    _require_user(request, scope="hitl")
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
def verify_hitl_sample(payload: HITLVerifyPayload, request: Request) -> dict:
    """Human approves/corrects or rejects a pending sample into versioned hitl_curated/v1."""
    _require_user(request, scope="hitl")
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
def list_recordings(request: Request) -> dict:
    user = _require_user(request, scope="recordings")
    items: List[Dict[str, Any]] = []
    seen_names = set()
    for m in db.list_user_media(user.user_id, kind="annotated_video", limit=100):
        fname = str(m["original_filename"])
        seen_names.add(fname)
        items.append({
            "media_id": m["media_id"],
            "filename": fname,
            "size_mb": round(float(m.get("size_bytes", 0)) / 1e6, 2),
            "modified": str(m.get("created_at", "")),
            "storage_backend": m.get("storage_backend"),
            "download_url": storage_mgr.get_signed_download_url(user.user_id, str(m["object_key"])),
        })
    if not _is_auth_required():
        VIDEOS_OUT_DIR.mkdir(parents=True, exist_ok=True)
        for p in sorted(VIDEOS_OUT_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.name in seen_names:
                continue
            items.append({
                "filename": p.name,
                "size_mb": round(p.stat().st_size / 1e6, 2),
                "modified": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "download_url": f"/api/recordings/{p.name}",
            })
    return {"recordings": items}


@app.get("/api/recordings/{filename}")
def get_recording_file(filename: str, request: Request):
    _require_user(request, scope="recordings")
    if _is_auth_required():
        raise HTTPException(
            status_code=403,
            detail="Direct public recording access is disabled in cloud mode. Use signed private storage URLs.",
        )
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
    ws_origin = websocket.headers.get("origin")
    if ws_origin and not is_trusted_origin(ws_origin):
        await websocket.close(code=1008)
        return
    if "token" in websocket.query_params:
        # Reject query-string JWT tokens so credentials never appear in URLs or server logs
        await websocket.close(code=1008)
        return

    await websocket.accept()

    ws_user: Optional[AuthUser] = None
    auth_hdr = (websocket.headers.get("authorization") or "").strip()
    if auth_hdr.lower().startswith("bearer "):
        try:
            ws_user = auth_mgr.decode_and_verify_token(auth_hdr[7:].strip())
        except HTTPException:
            await websocket.send_json({"type": "auth_error", "detail": "Invalid WebSocket authentication token."})
            await websocket.close(code=1008)
            return

    if ws_user is None and _is_auth_required():
        try:
            first_raw = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
            first_msg = json.loads(first_raw)
        except Exception:
            try:
                await websocket.send_json({"type": "auth_error", "detail": "WebSocket authentication handshake required."})
            except Exception:
                pass
            await websocket.close(code=1008)
            return

        if not isinstance(first_msg, dict) or first_msg.get("action") != "auth" or not first_msg.get("token"):
            await websocket.send_json({"type": "auth_error", "detail": "Authentication required before sending application data."})
            await websocket.close(code=1008)
            return

        try:
            ws_user = auth_mgr.decode_and_verify_token(str(first_msg["token"]))
        except HTTPException:
            await websocket.send_json({"type": "auth_error", "detail": "Invalid or expired WebSocket authentication token."})
            await websocket.close(code=1008)
            return
        await websocket.send_json({"type": "auth_ok", "user_id": ws_user.user_id})
    elif ws_user is None:
        from backend.auth import DEFAULT_LOCAL_EMAIL, DEFAULT_LOCAL_USER_ID

        ws_user = AuthUser(
            user_id=DEFAULT_LOCAL_USER_ID,
            email=DEFAULT_LOCAL_EMAIL,
            full_name="Local Operator",
            role="operator",
            is_anonymous_local=True,
        )

    with _ws_clients_lock:
        _ws_clients_by_user.setdefault(ws_user.user_id, set()).add(websocket)
    cancel_flag = {"stop": False}
    stream_task: Optional[asyncio.Task] = None

    async def _run_video_stream(msg: dict):
        video_id = msg.get("video_id", "sample/multi_vehicle_indian_street_gt.mp4")
        tracker = msg.get("tracker", runtime.state["settings"]["tracker_type"])
        stride = max(1, int(msg.get("stride", 1)))
        max_frames = int(msg.get("max_frames", 75))

        try:
            try:
                vid_path = _resolve_video_path(video_id, user_id=ws_user.user_id, role=ws_user.role)
            except (FileNotFoundError, PermissionError) as exc:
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

    cam_slots: Dict[str, Dict[str, Any]] = {}
    cam_event = asyncio.Event()
    cam_worker: Optional[asyncio.Task] = None

    def _get_ws_cam_slot(cam_id: str = "default") -> Dict[str, Any]:
        cid = str(cam_id or "default")
        if cid not in cam_slots:
            cam_slots[cid] = {
                "latest": None,
                "dropped": 0,
                "received": 0,
                "processed": 0,
                "t0": None,
                "last_frame_idx": None,
            }
        return cam_slots[cid]

    async def _camera_consumer():
        while not cancel_flag["stop"]:
            await cam_event.wait()
            cam_event.clear()
            pending_items: List[tuple[str, Dict[str, Any], tuple[Any, ...]]] = []
            for cid, cslot in list(cam_slots.items()):
                item = cslot["latest"]
                cslot["latest"] = None
                if item is not None:
                    pending_items.append((cid, cslot, item))
            if not pending_items:
                continue
            for cid, cslot, item in pending_items:
                try:
                    frame_bgr, f_idx, track_on = item
                    prev_idx = cslot["last_frame_idx"]
                    backward_jump = (prev_idx is not None and f_idx < prev_idx)
                    if cslot["processed"] == 0 or cslot["t0"] is None or f_idx == 0 or backward_jump:
                        cslot["t0"] = time.perf_counter()
                        if cslot["processed"] == 0 or f_idx == 0 or backward_jump:
                            cslot["processed"] = 0
                            await asyncio.to_thread(runtime.reset_camera, cid)
                    cslot["last_frame_idx"] = f_idx
                    cslot["processed"] += 1
                    proc_cnt = cslot["processed"]
                    elapsed_cam = max(1e-6, time.perf_counter() - cslot["t0"])
                    cam_fps = proc_cnt / elapsed_cam if proc_cnt >= 2 else None
                    cam_label = "Cam Live - Browser Webcam" if cid == "default" else f"Cam Live - {cid}"
                    state = await asyncio.to_thread(
                        runtime.run_frame_and_update,
                        frame_bgr,
                        "camera",
                        cam_label,
                        "LIVE",
                        f_idx,
                        0,
                        track_on,
                        None,
                        proc_cnt,
                        0,
                        cslot["dropped"],
                        cslot["received"],
                        cam_fps,
                        cid,
                    )
                    state["camera_id"] = cid
                    state["dropped_camera_frames"] = cslot["dropped"]
                    await websocket.send_json({"type": "frame", "camera_id": cid, "state": state})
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

            if action == "auth":
                tok = str(msg.get("token") or "").strip()
                if tok:
                    try:
                        ws_user = auth_mgr.decode_and_verify_token(tok)
                        await websocket.send_json({"type": "auth_ok", "user_id": ws_user.user_id})
                    except HTTPException:
                        await websocket.send_json({"type": "auth_error", "detail": "Invalid authentication token."})
                        await websocket.close(code=1008)
                        break
                elif not _is_auth_required():
                    await websocket.send_json({"type": "auth_ok", "user_id": ws_user.user_id})
            elif action == "stop":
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
                cam_id = str(msg.get("camera_id") or "default")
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
                cslot = _get_ws_cam_slot(cam_id)
                cslot["received"] += 1
                if cslot["latest"] is not None:
                    cslot["dropped"] += 1
                cslot["latest"] = (frame_bgr, f_idx, track_on)
                cam_event.set()
            elif action == "reset_camera":
                cam_id = str(msg.get("camera_id") or "default")
                cslot = _get_ws_cam_slot(cam_id)
                cslot["dropped"] = 0
                cslot["received"] = 0
                cslot["processed"] = 0
                cslot["t0"] = None
                cslot["latest"] = None
                cslot["last_frame_idx"] = None
                await asyncio.to_thread(runtime.reset_camera, cam_id)
                await websocket.send_json({"type": "reset_ok", "camera_id": cam_id})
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
    finally:
        with _ws_clients_lock:
            s = _ws_clients_by_user.get(ws_user.user_id)
            if s is not None:
                s.discard(websocket)


# Expose generated result charts/diagrams for HTML reports at ../results/... relative to /api/reports/
if (ROOT / "results").exists():
    app.mount("/api/results", StaticFiles(directory=str(ROOT / "results")), name="visionguard_results")

# Serve compiled React SPA in production / Colab standalone mode
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="visionguard_spa")
else:
    @app.get("/")
    def local_backend_root() -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "service": "VisionGuard Local AI Inference Backend",
                "health_endpoint": "/api/health",
                "docs_url": "/docs",
                "message": "Local FastAPI GPU/CPU backend is running. Open the Vision frontend (Vercel or local build) and connect to this URL.",
            }
        )


if __name__ == "__main__":
    configure_ultralytics_offline()
    default_host = "0.0.0.0" if _deploy_mode() == "cloud" else "127.0.0.1"
    default_port = "8000" if _deploy_mode() == "cloud" else "8080"
    chosen_host = os.getenv("VISIONGUARD_HOST", default_host).strip() or default_host
    if _deploy_mode() in ("local", "local_engine") and chosen_host not in ("127.0.0.1", "localhost", "::1"):
        chosen_host = "127.0.0.1"
    uvicorn.run(
        "backend.server:app",
        host=chosen_host,
        port=int(os.getenv("VISIONGUARD_PORT", default_port)),
        reload=False,
    )
