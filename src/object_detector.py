"""General COCO-80 and Indian UVH-26 vehicle object detection + Dual-Detector fusion powered by Ultralytics YOLO."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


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

# Exact Hugging Face iisc-aim/UVH-26 (YOLOv11-S Majority Voting) 14-class taxonomy.
UVH26_CLASS_NAMES: Dict[int, str] = {
    0: "Hatchback",
    1: "Sedan",
    2: "SUV",
    3: "MUV",
    4: "Bus",
    5: "Truck",
    6: "Three-wheeler",
    7: "Two-wheeler",
    8: "LCV",
    9: "Mini-bus",
    10: "tempo-traveller",
    11: "bicycle",
    12: "Van",
    13: "Others",
}

UVH26_MOTOR_VEHICLE_NAMES = {
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "tempo-traveller",
    "Van",
    "Others",
}

UVH26_FOUR_WHEELERS = {"Hatchback", "Sedan", "SUV", "MUV", "Van"}
UVH26_HEAVY_COMMERCIAL = {"Bus", "Truck", "LCV", "Mini-bus", "tempo-traveller"}
UVH26_SMALL_VRU = {"Two-wheeler", "bicycle"}


def classify_detection_bucket(
    class_name: str,
    class_id: int = -1,
    taxonomy: Optional[str] = None,
) -> str:
    """Map COCO or UVH-26 detections into consistent surveillance summary buckets."""
    norm = (class_name or "").strip().lower()
    if norm == "person":
        return "people"
    if norm == "bicycle":
        return "bicycles"
    if norm in ("three-wheeler", "three wheeler", "auto-rickshaw", "autorickshaw"):
        return "three_wheelers"
    if norm in ("motorcycle", "two-wheeler", "two wheeler", "motorbike"):
        return "motorcycles"
    if norm in ("bus", "mini-bus", "minibus", "tempo-traveller", "tempo traveller"):
        return "buses"
    if norm in ("truck", "lcv"):
        return "trucks"
    if norm in ("car", "hatchback", "sedan", "suv", "muv", "van"):
        return "cars"
    if norm == "others" or taxonomy == "uvh26":
        return "other_vehicles"
    if taxonomy != "uvh26":
        if class_id == 0:
            return "people"
        if class_id == 1:
            return "bicycles"
        if class_id == 2:
            return "cars"
        if class_id == 3:
            return "motorcycles"
        if class_id == 5:
            return "buses"
        if class_id == 7:
            return "trucks"
    return "other"


def is_uvh26_taxonomy(class_names: Dict[int, str]) -> bool:
    """Return True when loaded YOLO checkpoint names match the 14-class UVH-26 schema."""
    if len(class_names) != 14:
        return False
    vals = {str(v).strip() for v in class_names.values()}
    return "Three-wheeler" in vals and "Hatchback" in vals and "Two-wheeler" in vals


@dataclass
class DetectedObject:
    """Structured container for one general object detection."""

    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    is_vehicle: bool
    track_id: Optional[int] = None
    model_source: str = "coco"
    taxonomy: str = "coco"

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
            "model_source": self.model_source,
            "taxonomy": self.taxonomy,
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


def validate_model_path_exists(model_path: Union[str, Path], component_name: str = "model") -> str:
    """Validate explicit local model file or OpenVINO IR directory paths with actionable errors."""
    raw = str(model_path).strip()
    if not raw:
        raise FileNotFoundError(f"Missing model path for {component_name}.")
    looks_explicit = (
        "/" in raw
        or "\\" in raw
        or raw.endswith((".onnx", ".xml"))
        or "openvino_model" in raw.lower()
        or Path(raw).is_absolute()
    )
    if looks_explicit and not Path(raw).exists():
        raise FileNotFoundError(
            f"Missing {component_name} model artifact at '{raw}'. "
            "Ensure local weights are placed under models/ before running inference."
        )
    return raw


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


def _pair_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    ba = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = aa + ba - inter
    return float(inter / union) if union > 0.0 else 0.0


def filter_uvh26_duplicates_and_slivers(
    detections: List[DetectedObject],
    img_w: int,
    img_h: int,
) -> List[DetectedObject]:
    """Filter impossible border slivers and suppress same-class / intra-group UVH-26 duplicate boxes.

    Preserves legitimate overlapping Small-VRU detections (Two-wheeler, bicycle) alongside four-wheelers.
    """
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    sliver_filtered: List[DetectedObject] = []
    for d in ordered:
        x1, y1, x2, y2 = d.bbox_xyxy
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        min_s = min(bw, bh)
        max_s = max(bw, bh)
        aspect = max_s / max(1e-6, min_s)
        touches_edge = (x1 <= 1.5) or (y1 <= 1.5) or (x2 >= img_w - 1.5) or (y2 >= img_h - 1.5)
        if touches_edge and (min_s < 6.0 or aspect > 8.5):
            continue
        sliver_filtered.append(d)

    n = len(sliver_filtered)
    if n <= 1:
        return sliver_filtered

    xyxy = np.asarray([d.bbox_xyxy for d in sliver_filtered], dtype=np.float64)
    x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
    areas = np.maximum(1e-6, (x2 - x1) * (y2 - y1))
    ix1 = np.maximum(x1[:, None], x1[None, :])
    iy1 = np.maximum(y1[:, None], y1[None, :])
    ix2 = np.minimum(x2[:, None], x2[None, :])
    iy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    iou = inter / (areas[:, None] + areas[None, :] - inter + 1e-9)
    ios = inter / np.minimum(areas[:, None], areas[None, :])

    cls_ids = np.asarray([d.class_id for d in sliver_filtered], dtype=np.int32)
    names = [d.class_name for d in sliver_filtered]
    is_4w = np.asarray([nm in UVH26_FOUR_WHEELERS for nm in names], dtype=bool)
    is_hc = np.asarray([nm in UVH26_HEAVY_COMMERCIAL for nm in names], dtype=bool)
    is_vru = np.asarray([nm in UVH26_SMALL_VRU for nm in names], dtype=bool)

    same_cls = cls_ids[:, None] == cls_ids[None, :]
    any_vru = is_vru[:, None] | is_vru[None, :]
    both_4w = is_4w[:, None] & is_4w[None, :]
    both_hc = is_hc[:, None] & is_hc[None, :]

    cross_vru_skip = (~same_cls) & any_vru
    drop_same = same_cls & ((iou >= 0.50) | ((ios >= 0.82) & (iou >= 0.42)))
    drop_group = (~same_cls) & (both_4w | both_hc) & ((iou >= 0.52) | ((ios >= 0.82) & (iou >= 0.40)))
    drop_other = (~same_cls) & (~both_4w) & (~both_hc) & (iou >= 0.65)
    conflict = (~cross_vru_skip) & (drop_same | drop_group | drop_other)

    kept: List[DetectedObject] = []
    kept_idxs: List[int] = []
    for i in range(n):
        if not kept_idxs or not np.any(conflict[kept_idxs, i]):
            kept.append(sliver_filtered[i])
            kept_idxs.append(i)
    return kept


class ObjectDetector:
    """Wrapper around COCO-80 and UVH-26 (14-class Indian vehicles) Ultralytics YOLO models."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        device: str = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: Optional[float] = None,
        imgsz: int = 640,
        num_threads: int = 6,
        apply_uvh26_d4fix: bool = True,
    ) -> None:
        self.model_path = validate_model_path_exists(model_path, component_name="ObjectDetector")
        self.device = resolve_device(device)
        if self.device == "cpu" and num_threads > 0:
            torch.set_num_threads(int(num_threads))
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        from .accel_backend import configure_ultralytics_offline

        configure_ultralytics_offline()
        self.model = YOLO(self.model_path, task="detect")
        self.class_names: Dict[int, str] = {int(k): str(v) for k, v in dict(self.model.names).items()}
        self.is_uvh26 = is_uvh26_taxonomy(self.class_names)
        self.taxonomy = "uvh26" if self.is_uvh26 else "coco"
        self.model_source = "uvh26" if self.is_uvh26 else "yolo26n" if "yolo26n" in Path(self.model_path).name.lower() else Path(self.model_path).stem
        self.architecture_name = "YOLOv11-S (UVH-26)" if self.is_uvh26 else Path(self.model_path).stem.replace("_640_openvino_model", "").replace("_416_openvino_model", "").upper()
        self.iou_threshold = float(iou_threshold) if iou_threshold is not None else (0.60 if self.is_uvh26 else 0.45)
        self.agnostic_nms = bool(self.is_uvh26)
        self.apply_uvh26_d4fix = bool(apply_uvh26_d4fix)

    def warmup(self, imgsz: Optional[int] = None) -> float:
        """Run one dummy inference pass to warm up PyTorch/OpenVINO/ONNX runtime."""
        size_val = self.imgsz if imgsz is None else int(imgsz)
        dummy = np.zeros((size_val, size_val, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        self.model.predict(
            source=dummy,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            agnostic_nms=self.agnostic_nms,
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
        """Run single-frame object detection and return structured detections."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        conf_val = self.conf_threshold if conf is None else float(conf)
        iou_val = self.iou_threshold if iou is None else float(iou)
        size_val = self.imgsz if imgsz is None else int(imgsz)

        results = self.model.predict(
            source=image_bgr,
            conf=conf_val,
            iou=iou_val,
            agnostic_nms=self.agnostic_nms,
            imgsz=size_val,
            classes=classes,
            device=self.device,
            verbose=False,
        )
        dets = self._parse_results(results[0])
        if self.is_uvh26 and self.apply_uvh26_d4fix:
            h_img, w_img = image_bgr.shape[:2]
            dets = filter_uvh26_duplicates_and_slivers(dets, img_w=w_img, img_h=h_img)
        return dets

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
            agnostic_nms=self.agnostic_nms,
            imgsz=size_val,
            device=self.device,
            verbose=False,
        )
        dets = self._parse_results(results[0])
        if self.is_uvh26 and self.apply_uvh26_d4fix:
            h_img, w_img = image_bgr.shape[:2]
            dets = filter_uvh26_duplicates_and_slivers(dets, img_w=w_img, img_h=h_img)
        return dets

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
            is_veh = (cname in UVH26_MOTOR_VEHICLE_NAMES) if self.is_uvh26 else (cid in VEHICLE_CLASS_IDS)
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
                    is_vehicle=is_veh,
                    track_id=tid,
                    model_source=self.model_source,
                    taxonomy=self.taxonomy,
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
            imgsz=int(imgsz),
            batch=int(batch),
            device=self.device,
            verbose=False,
        )
        return {
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
            "speed_ms": {k: round(float(v), 2) for k, v in getattr(metrics, "speed", {}).items()},
        }


class _DualTrackerBoxes:
    """Lightweight NumPy container implementing Ultralytics tracker `.xyxy/.xywh/.conf/.cls` contract."""

    __slots__ = ("xyxy", "xywh", "conf", "cls")

    def __init__(self, xyxy: np.ndarray, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_DualTrackerBoxes":
        return _DualTrackerBoxes(self.xyxy[mask], self.xywh[mask], self.conf[mask], self.cls[mask])


class DualObjectDetector:
    """Dual-detector architecture pairing UVH-26 (vehicles) + YOLO26n (people & general objects).

    - Detector A (`vehicle_detector`): Hugging Face UVH-26 YOLOv11-S for 14 Indian vehicle classes.
    - Detector B (`general_detector`): YOLO26n for `person` and non-vehicle COCO general objects.
    - Tracking: Unified Ultralytics ByteTrack / BoT-SORT over the fused deduplicated detection set.
    """

    def __init__(
        self,
        vehicle_model_path: Union[str, Path],
        general_model_path: Union[str, Path],
        vehicle_device: str = "auto",
        general_device: str = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: Optional[float] = None,
        imgsz: int = 640,
        num_threads: int = 6,
    ) -> None:
        self.vehicle_detector = ObjectDetector(
            model_path=str(vehicle_model_path),
            device=vehicle_device,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            num_threads=num_threads,
            apply_uvh26_d4fix=True,
        )
        self.general_detector = ObjectDetector(
            model_path=str(general_model_path),
            device=general_device,
            conf_threshold=conf_threshold,
            iou_threshold=0.45,
            imgsz=imgsz,
            num_threads=num_threads,
            apply_uvh26_d4fix=False,
        )
        self.model_path = f"{self.vehicle_detector.model_path} + {self.general_detector.model_path}"
        self.device = resolve_device(vehicle_device)
        self.imgsz = int(imgsz)
        self.is_uvh26 = True
        self.taxonomy = "dual_uvh26_coco"
        self.model_source = "uvh26_dual"
        self.architecture_name = "Dual (UVH-26 YOLOv11-S + YOLO26n)"
        self.class_names: Dict[int, str] = {
            **{int(k): str(v) for k, v in self.vehicle_detector.class_names.items()},
            100: "person",
        }
        self._ul_tracker: Any = None
        self._ul_tracker_cfg: Optional[str] = None

    @property
    def conf_threshold(self) -> float:
        return self.vehicle_detector.conf_threshold

    @conf_threshold.setter
    def conf_threshold(self, value: float) -> None:
        val = float(value)
        self.vehicle_detector.conf_threshold = val
        self.general_detector.conf_threshold = val

    @property
    def iou_threshold(self) -> float:
        return self.vehicle_detector.iou_threshold

    @iou_threshold.setter
    def iou_threshold(self, value: float) -> None:
        self.vehicle_detector.iou_threshold = float(value)

    @property
    def model(self):
        return self.vehicle_detector.model

    def warmup(self, imgsz: Optional[int] = None) -> float:
        v_ms = self.vehicle_detector.warmup(imgsz=imgsz)
        g_ms = self.general_detector.warmup(imgsz=imgsz)
        return v_ms + g_ms

    @staticmethod
    def _combine_detections(
        veh_dets: List[DetectedObject],
        gen_dets: List[DetectedObject],
        img_w: int,
        img_h: int,
    ) -> List[DetectedObject]:
        """Combine UVH-26 Indian vehicle detections with YOLO26n people/general objects cleanly."""
        kept_vehicles = filter_uvh26_duplicates_and_slivers(veh_dets, img_w=img_w, img_h=img_h)
        combined: List[DetectedObject] = list(kept_vehicles)

        for g in gen_dets:
            # Detector A owns all motorized vehicles (car/motorcycle/bus/truck); suppress COCO motor-vehicle overlap.
            if g.class_id in VEHICLE_CLASS_IDS:
                continue
            # Avoid duplicate bicycle boxes if UVH-26 already detected an overlapping bicycle/two-wheeler.
            if g.class_id == 1:
                overlaps_veh_bike = any(
                    _pair_iou(g.bbox_xyxy, v.bbox_xyxy) >= 0.45
                    for v in kept_vehicles
                    if v.class_name in UVH26_SMALL_VRU
                )
                if overlaps_veh_bike:
                    continue
            combined.append(g)

        combined.sort(key=lambda d: d.confidence, reverse=True)
        return combined

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        classes: Optional[List[int]] = None,
    ) -> List[DetectedObject]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")
        veh_dets = self.vehicle_detector.detect(image_bgr, conf=conf, iou=iou, imgsz=imgsz, classes=classes)
        gen_dets = self.general_detector.detect(image_bgr, conf=conf, imgsz=imgsz)
        h_img, w_img = image_bgr.shape[:2]
        return self._combine_detections(veh_dets, gen_dets, img_w=w_img, img_h=h_img)

    def _ensure_ul_tracker(self, tracker_cfg: str) -> Any:
        if self._ul_tracker is not None and self._ul_tracker_cfg == tracker_cfg:
            return self._ul_tracker
        cfg_file = check_yaml(tracker_cfg)
        cfg = IterableSimpleNamespace(**YAML.load(cfg_file))
        cfg.device = "cpu" if self.device == "xpu" else self.device
        if hasattr(cfg, "with_reid"):
            cfg.with_reid = False
        t_type = str(getattr(cfg, "tracker_type", "bytetrack")).lower()
        tracker_cls = TRACKER_MAP.get(t_type, TRACKER_MAP["bytetrack"])
        self._ul_tracker = tracker_cls(args=cfg)
        self._ul_tracker_cfg = tracker_cfg
        return self._ul_tracker

    def track_frame(
        self,
        image_bgr: np.ndarray,
        tracker_cfg: str = "bytetrack.yaml",
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        persist: bool = True,
    ) -> List[DetectedObject]:
        """Run both detectors, fuse without vehicle duplication, and update unified ByteTrack/BoT-SORT."""
        fused = self.detect(image_bgr, conf=conf, iou=iou, imgsz=imgsz)
        if not persist:
            self.reset_tracker()
        tracker = self._ensure_ul_tracker(tracker_cfg)
        if not fused:
            empty_z0 = np.zeros((0, 4), dtype=np.float32)
            empty_z1 = np.zeros(0, dtype=np.float32)
            tracker.update(_DualTrackerBoxes(empty_z0, empty_z0, empty_z1, empty_z1), image_bgr)
            return []

        xyxy = np.asarray([d.bbox_xyxy for d in fused], dtype=np.float32)
        confs = np.asarray([d.confidence for d in fused], dtype=np.float32)
        xywh = np.empty_like(xyxy)
        xywh[:, 0] = 0.5 * (xyxy[:, 0] + xyxy[:, 2])
        xywh[:, 1] = 0.5 * (xyxy[:, 1] + xyxy[:, 3])
        xywh[:, 2] = np.maximum(1.0, xyxy[:, 2] - xyxy[:, 0])
        xywh[:, 3] = np.maximum(1.0, xyxy[:, 3] - xyxy[:, 1])
        # Keep COCO general IDs disjoint from UVH-26 (0..13) during Kalman class grouping
        cls_ids = np.asarray(
            [float(d.class_id if d.taxonomy == "uvh26" else 100 + d.class_id) for d in fused],
            dtype=np.float32,
        )
        tracks = tracker.update(_DualTrackerBoxes(xyxy, xywh, confs, cls_ids), image_bgr)
        if len(tracks) == 0:
            return []

        tracked_out: List[DetectedObject] = []
        for row in tracks:
            det_idx = int(row[7]) if len(row) > 7 and not np.isnan(row[7]) else -1
            if not (0 <= det_idx < len(fused)):
                continue
            src = fused[det_idx]
            tracked_out.append(
                DetectedObject(
                    bbox_xyxy=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                    class_id=src.class_id,
                    class_name=src.class_name,
                    confidence=float(row[5]),
                    is_vehicle=src.is_vehicle,
                    track_id=int(row[4]),
                    model_source=src.model_source,
                    taxonomy=src.taxonomy,
                )
            )
        tracked_out.sort(key=lambda d: d.confidence, reverse=True)
        return tracked_out

    def reset_tracker(self) -> None:
        self.vehicle_detector.reset_tracker()
        self.general_detector.reset_tracker()
        if self._ul_tracker is not None and hasattr(self._ul_tracker, "reset"):
            self._ul_tracker.reset()
        self._ul_tracker = None
        self._ul_tracker_cfg = None


class VehicleClassifierCNN:
    """Custom-trained MobileNetV3-Large 23-class vehicle attribute classifier wrapper."""

    def __init__(self, model_path: Union[str, Path], device: str = "auto") -> None:
        from torchvision import models

        self.model_path = validate_model_path_exists(model_path, component_name="VehicleClassifierCNN")
        self.device = resolve_device(device)
        torch_dev = torch.device("cuda:0" if (str(self.device).isdigit() or str(self.device).startswith("cuda")) and torch.cuda.is_available() else "cpu")
        self.torch_device = torch_dev
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt or "classes" not in ckpt:
            raise ValueError(f"Unsupported VehicleClassifierCNN checkpoint format: '{self.model_path}'")
        self.classes: List[str] = [str(c) for c in ckpt["classes"]]
        model = models.mobilenet_v3_large(weights=None, num_classes=len(self.classes))
        model.load_state_dict(ckpt["model_state"])
        model.eval().to(torch_dev)
        self.model = model
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=torch_dev).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=torch_dev).view(1, 3, 1, 1)

    @torch.inference_mode()
    def classify(self, image_bgr: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        rgb = cv2.cvtColor(cv2.resize(image_bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).to(self.torch_device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        normed = (tensor - self._mean) / self._std
        logits = self.model(normed)
        probs = torch.softmax(logits, dim=1)[0]
        k = min(max(1, int(top_k)), len(self.classes))
        vals, idxs = torch.topk(probs, k=k)
        return [
            {"class_name": self.classes[int(i)], "confidence": round(float(v), 4)}
            for v, i in zip(vals.tolist(), idxs.tolist())
        ]
