"""Custom Indian Number Plate Detection module trained on IURS NPDS-v2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO

from .object_detector import resolve_device, validate_model_path_exists


@dataclass
class DetectedPlate:
    """Bounding box and cropped region for one detected license plate."""

    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    crop_bgr: Optional[np.ndarray] = None
    vehicle_track_id: Optional[int] = None
    vehicle_index: Optional[int] = None
    detection_mode: str = "full_frame"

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
            "confidence": round(float(self.confidence), 4),
            "vehicle_track_id": self.vehicle_track_id,
            "vehicle_index": self.vehicle_index,
            "detection_mode": self.detection_mode,
        }


class PlateDetector:
    """Custom-trained YOLO detector dedicated to Indian vehicle number plates."""

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        self.model_path = validate_model_path_exists(model_path, component_name="PlateDetector")
        self.device = resolve_device(device)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        from .accel_backend import configure_ultralytics_offline

        configure_ultralytics_offline()
        self.model = YOLO(self.model_path, task="detect")
        self._is_static_batch = self.model_path.lower().endswith(".onnx") or "openvino_model" in self.model_path.lower()

    def warmup(self, imgsz: Optional[int] = None) -> float:
        """Run one dummy inference pass to eliminate first-frame JIT/runtime latency."""
        import time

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

    @staticmethod
    def crop_plate(
        image_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
        pad_x_ratio: float = 0.06,
        pad_y_ratio: float = 0.08,
    ) -> np.ndarray:
        """Extract a boundary-clamped BGR crop around the number plate with small padding."""
        h_img, w_img = image_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        px = bw * pad_x_ratio
        py = bh * pad_y_ratio
        ix1 = max(0, int(np.floor(x1 - px)))
        iy1 = max(0, int(np.floor(y1 - py)))
        ix2 = min(w_img, int(np.ceil(x2 + px)))
        iy2 = min(h_img, int(np.ceil(y2 + py)))
        if ix2 <= ix1 or iy2 <= iy1:
            return np.empty((0, 0, 3), dtype=np.uint8)
        return image_bgr[iy1:iy2, ix1:ix2].copy()

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        include_crops: bool = True,
    ) -> List[DetectedPlate]:
        """Detect number plates across the entire input frame."""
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
            device=self.device,
            verbose=False,
        )
        return self._parse_results(results[0], image_bgr, include_crops=include_crops, mode="full_frame")

    def detect_in_vehicle_roi(
        self,
        image_bgr: np.ndarray,
        vehicle_bbox_xyxy: Tuple[float, float, float, float],
        pad_ratio: float = 0.08,
        conf: Optional[float] = None,
        imgsz: Optional[int] = None,
        include_crops: bool = True,
    ) -> List[DetectedPlate]:
        """Detect number plates inside a single vehicle ROI and map boxes back to frame coords."""
        h_img, w_img = image_bgr.shape[:2]
        vx1, vy1, vx2, vy2 = vehicle_bbox_xyxy
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)

        rx1 = max(0, int(np.floor(vx1 - vw * pad_ratio)))
        ry1 = max(0, int(np.floor(vy1 - vh * pad_ratio)))
        rx2 = min(w_img, int(np.ceil(vx2 + vw * pad_ratio)))
        ry2 = min(h_img, int(np.ceil(vy2 + vh * pad_ratio)))
        if rx2 - rx1 < 16 or ry2 - ry1 < 16:
            return []

        roi = image_bgr[ry1:ry2, rx1:rx2]
        conf_val = max(0.15, (self.conf_threshold if conf is None else float(conf)) * 0.85)
        size_val = self.imgsz if imgsz is None else int(imgsz)
        results = self.model.predict(
            source=roi,
            conf=conf_val,
            iou=self.iou_threshold,
            imgsz=size_val,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        plates: List[DetectedPlate] = []
        for i in range(len(xyxy_arr)):
            fx1 = float(xyxy_arr[i, 0]) + rx1
            fy1 = float(xyxy_arr[i, 1]) + ry1
            fx2 = float(xyxy_arr[i, 2]) + rx1
            fy2 = float(xyxy_arr[i, 3]) + ry1
            crop = self.crop_plate(image_bgr, (fx1, fy1, fx2, fy2)) if include_crops else None
            plates.append(
                DetectedPlate(
                    bbox_xyxy=(fx1, fy1, fx2, fy2),
                    confidence=float(conf_arr[i]),
                    crop_bgr=crop,
                    detection_mode="vehicle_roi",
                )
            )
        plates.sort(key=lambda p: p.confidence, reverse=True)
        return plates

    def detect_in_vehicle_rois_batched(
        self,
        image_bgr: np.ndarray,
        vehicle_entries: List[Tuple[int, Tuple[float, float, float, float], Optional[int]]],
        pad_ratio: float = 0.08,
        conf: Optional[float] = None,
        imgsz: Optional[int] = None,
        include_crops: bool = True,
        min_veh_px: int = 48,
    ) -> List[DetectedPlate]:
        """Run size-gated batched plate detection across multiple vehicle ROIs in one forward call.

        Args:
            vehicle_entries: List of ``(vehicle_index, bbox_xyxy, track_id)``.
        """
        if not vehicle_entries:
            return []

        h_img, w_img = image_bgr.shape[:2]
        roi_metas: List[Tuple[int, Optional[int], int, int, np.ndarray]] = []
        for veh_idx, bbox, track_id in vehicle_entries:
            vx1, vy1, vx2, vy2 = bbox
            vw = max(1.0, vx2 - vx1)
            vh = max(1.0, vy2 - vy1)
            if min(vw, vh) < min_veh_px:
                continue

            rx1 = max(0, int(np.floor(vx1 - vw * pad_ratio)))
            ry1 = max(0, int(np.floor(vy1 - vh * pad_ratio)))
            rx2 = min(w_img, int(np.ceil(vx2 + vw * pad_ratio)))
            ry2 = min(h_img, int(np.ceil(vy2 + vh * pad_ratio)))
            if rx2 - rx1 < 20 or ry2 - ry1 < 20:
                continue
            roi_metas.append((veh_idx, track_id, rx1, ry1, image_bgr[ry1:ry2, rx1:rx2]))

        if not roi_metas:
            return []

        conf_val = max(0.15, (self.conf_threshold if conf is None else float(conf)) * 0.85)
        size_val = self.imgsz if imgsz is None else int(imgsz)
        rois = [m[4] for m in roi_metas]

        # OpenVINO/ONNX exports may have static batch=1; batch on PyTorch and fall back cleanly if needed
        results = None
        if len(rois) == 1 or not self._is_static_batch:
            try:
                results = self.model.predict(
                    source=rois,
                    conf=conf_val,
                    iou=self.iou_threshold,
                    imgsz=size_val,
                    device=self.device,
                    verbose=False,
                )
            except Exception:
                results = None
        if results is None:
            results = [
                self.model.predict(
                    source=r,
                    conf=conf_val,
                    iou=self.iou_threshold,
                    imgsz=size_val,
                    device=self.device,
                    verbose=False,
                )[0]
                for r in rois
            ]

        all_plates: List[DetectedPlate] = []
        for (veh_idx, track_id, rx1, ry1, _), res in zip(roi_metas, results):
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            for i in range(len(xyxy_arr)):
                fx1 = float(xyxy_arr[i, 0]) + rx1
                fy1 = float(xyxy_arr[i, 1]) + ry1
                fx2 = float(xyxy_arr[i, 2]) + rx1
                fy2 = float(xyxy_arr[i, 3]) + ry1
                crop = self.crop_plate(image_bgr, (fx1, fy1, fx2, fy2)) if include_crops else None
                all_plates.append(
                    DetectedPlate(
                        bbox_xyxy=(fx1, fy1, fx2, fy2),
                        confidence=float(conf_arr[i]),
                        crop_bgr=crop,
                        vehicle_track_id=track_id,
                        vehicle_index=veh_idx,
                        detection_mode="vehicle_roi_batched",
                    )
                )
        all_plates.sort(key=lambda p: p.confidence, reverse=True)
        return all_plates

    def _parse_results(
        self,
        result,
        image_bgr: np.ndarray,
        include_crops: bool = True,
        mode: str = "full_frame",
    ) -> List[DetectedPlate]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        plates: List[DetectedPlate] = []
        for i in range(len(xyxy_arr)):
            box = (
                float(xyxy_arr[i, 0]),
                float(xyxy_arr[i, 1]),
                float(xyxy_arr[i, 2]),
                float(xyxy_arr[i, 3]),
            )
            crop = self.crop_plate(image_bgr, box) if include_crops else None
            plates.append(
                DetectedPlate(
                    bbox_xyxy=box,
                    confidence=float(conf_arr[i]),
                    crop_bgr=crop,
                    detection_mode=mode,
                )
            )
        plates.sort(key=lambda p: p.confidence, reverse=True)
        return plates

    @staticmethod
    def train_custom_model(
        base_weights: str,
        data_yaml: Union[str, Path],
        project_dir: Union[str, Path],
        run_name: str,
        epochs: int = 20,
        imgsz: int = 640,
        batch: int = 16,
        lr0: float = 0.01,
        optimizer: str = "auto",
        patience: int = 8,
        device: str = "auto",
        augment_hsv_s: float = 0.7,
        degrees: float = 10.0,
        mosaic: float = 0.8,
        fraction: float = 1.0,
        workers: int = 4,
        seed: int = 42,
    ):
        """Train a custom YOLO number plate detector and return Ultralytics training results."""
        dev = resolve_device(device)
        model = YOLO(base_weights)
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            lr0=lr0,
            optimizer=optimizer,
            patience=patience,
            device=dev,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            hsv_s=augment_hsv_s,
            degrees=degrees,
            perspective=0.0005,
            mosaic=mosaic,
            fraction=fraction,
            workers=workers,
            seed=seed,
            amp=(dev != "cpu"),
            plots=True,
            save=True,
        )
        return results

    def evaluate(
        self,
        data_yaml: Union[str, Path],
        split: str = "test",
        imgsz: int = 640,
        batch: int = 16,
        plots: bool = True,
        save_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, object]:
        """Evaluate the plate detector on a validation or untouched test split."""
        kwargs = {
            "data": str(data_yaml),
            "split": split,
            "imgsz": imgsz,
            "batch": batch,
            "device": self.device,
            "plots": plots,
            "verbose": False,
        }
        if save_dir is not None:
            kwargs["project"] = str(Path(save_dir).parent)
            kwargs["name"] = str(Path(save_dir).name)
            kwargs["exist_ok"] = True

        metrics = self.model.val(**kwargs)
        box = metrics.box
        cm_matrix = metrics.confusion_matrix.matrix.tolist() if hasattr(metrics, "confusion_matrix") else None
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
            "confusion_matrix": cm_matrix,
            "save_dir": str(metrics.save_dir) if hasattr(metrics, "save_dir") else None,
        }
