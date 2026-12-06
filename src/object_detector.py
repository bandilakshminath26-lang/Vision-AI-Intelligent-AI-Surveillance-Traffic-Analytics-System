"""General 80-class COCO object detection module powered by Ultralytics YOLO."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO


# COCO class indices that represent motor vehicles capable of bearing number plates.
# Note: bicycle (ID 1) is tracked as an object class, not a motor-vehicle plate carrier.
VEHICLE_CLASS_IDS: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

ALL_ROAD_CLASS_IDS: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
}


@dataclass
class DetectedObject:
    """Structured container for one general object detection."""

    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    is_vehicle: bool
    track_id: Optional[int] = None

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict:
        return {
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "is_vehicle": bool(self.is_vehicle),
            "track_id": self.track_id,
        }


def resolve_device(device: str = "auto") -> str:
    """Select CUDA GPU automatically when available, or normalize OpenVINO GPU labels."""
    if device == "intel:gpu":
        return "xpu"
    if device == "intel:cpu":
        return "cpu"
    if device != "auto":
        return device
    return "0" if torch.cuda.is_available() else "cpu"


def load_image_bgr(image_source: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """Load an image into BGR uint8 format while applying EXIF orientation safely."""
    if isinstance(image_source, np.ndarray):
        if image_source.ndim == 2:
            return cv2.cvtColor(image_source, cv2.COLOR_GRAY2BGR)
        if image_source.shape[2] == 4:
            return cv2.cvtColor(image_source, cv2.COLOR_BGRA2BGR)
        return image_source.copy()

    if isinstance(image_source, Image.Image):
        pil_im = ImageOps.exif_transpose(image_source).convert("RGB")
        return cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)

    path = Path(image_source)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    pil_im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)


class ObjectDetector:
    """Wrapper around COCO-pretrained Ultralytics YOLO models for 80-class detection."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        device: str = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        num_threads: int = 6,
    ) -> None:
        self.model_path = str(model_path)
        self.device = resolve_device(device)
        if self.device == "cpu" and num_threads > 0:
            torch.set_num_threads(int(num_threads))
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.model = YOLO(self.model_path, task="detect")
        self.class_names: Dict[int, str] = dict(self.model.names)

    def warmup(self, imgsz: Optional[int] = None) -> float:
        """Run one dummy inference pass to warm up PyTorch/OpenVINO/ONNX runtime."""
        size_val = self.imgsz if imgsz is None else int(imgsz)
        dummy = np.zeros((size_val, size_val, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        self.model.predict(
            source=dummy,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=size_val,
            device=self.device,
            verbose=False,
        )
        return (time.perf_counter() - t0) * 1000.0

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        classes: Optional[List[int]] = None,
    ) -> List[DetectedObject]:
        """Run single-frame 80-class object detection and return structured detections."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        conf_val = self.conf_threshold if conf is None else float(conf)
        iou_val = self.iou_threshold if iou is None else float(iou)
        size_val = self.imgsz if imgsz is None else int(imgsz)

        results = self.model.predict(
            source=image_bgr,
            conf=conf_val,
            iou=iou_val,
            imgsz=size_val,
            classes=classes,
            device=self.device,
            verbose=False,
        )
        return self._parse_results(results[0])

    def track_frame(
        self,
        image_bgr: np.ndarray,
        tracker_cfg: str = "bytetrack.yaml",
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        persist: bool = True,
    ) -> List[DetectedObject]:
        """Run detection + multi-object tracking (ByteTrack or BoT-SORT) on a video frame."""
        conf_val = self.conf_threshold if conf is None else float(conf)
        iou_val = self.iou_threshold if iou is None else float(iou)
        size_val = self.imgsz if imgsz is None else int(imgsz)

        results = self.model.track(
            source=image_bgr,
            persist=persist,
            tracker=tracker_cfg,
            conf=conf_val,
            iou=iou_val,
            imgsz=size_val,
            device=self.device,
            verbose=False,
        )
        return self._parse_results(results[0])

    def reset_tracker(self) -> None:
        """Reset Ultralytics predictor tracker state before processing a new video."""
        if getattr(self.model, "predictor", None) is not None:
            if hasattr(self.model.predictor, "trackers"):
                self.model.predictor.trackers = []

    def _parse_results(self, result) -> List[DetectedObject]:
        """Convert Ultralytics Results object to a sorted list of DetectedObject."""
        detections: List[DetectedObject] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        id_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        for i in range(len(xyxy_arr)):
            cid = int(cls_arr[i])
            cname = self.class_names.get(cid, str(cid))
            tid = int(id_arr[i]) if id_arr is not None else None
            detections.append(
                DetectedObject(
                    bbox_xyxy=(
                        float(xyxy_arr[i, 0]),
                        float(xyxy_arr[i, 1]),
                        float(xyxy_arr[i, 2]),
                        float(xyxy_arr[i, 3]),
                    ),
                    class_id=cid,
                    class_name=cname,
                    confidence=float(conf_arr[i]),
                    is_vehicle=(cid in VEHICLE_CLASS_IDS),
                    track_id=tid,
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def evaluate_coco(
        self,
        data_yaml: Union[str, Path],
        split: str = "val",
        imgsz: int = 640,
        batch: int = 16,
    ) -> dict:
        """Evaluate the detector on a COCO-formatted dataset and extract official metrics."""
        metrics = self.model.val(
            data=str(data_yaml),
            split=split,
            imgsz=imgsz,
            batch=batch,
            device=self.device,
            plots=False,
            verbose=False,
        )
        box = metrics.box
        per_class = []
        for idx, cid in enumerate(box.ap_class_index):
            cid_int = int(cid)
            p_c, r_c, ap50_c, ap_c = box.class_result(idx)
            per_class.append({
                "class_id": cid_int,
                "class_name": self.class_names.get(cid_int, str(cid_int)),
                "precision": float(p_c),
                "recall": float(r_c),
                "map50": float(ap50_c),
                "map50_95": float(ap_c),
            })

        return {
            "model": self.model_path,
            "dataset_yaml": str(data_yaml),
            "split": split,
            "imgsz": imgsz,
            "precision": float(box.mp),
            "recall": float(box.mr),
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "speed_ms": {k: float(v) for k, v in metrics.speed.items()},
            "per_class": per_class,
        }

    def benchmark_latency(self, image_bgr: np.ndarray, warmup: int = 3, runs: int = 15) -> dict:
        """Measure average inference latency (ms) and theoretical throughput (FPS)."""
        for _ in range(warmup):
            self.detect(image_bgr)
        latencies = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self.detect(image_bgr)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(latencies))
        return {
            "model": self.model_path,
            "device": self.device,
            "imgsz": self.imgsz,
            "runs": runs,
            "mean_latency_ms": round(mean_ms, 2),
            "std_latency_ms": round(float(np.std(latencies)), 2),
            "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        }
