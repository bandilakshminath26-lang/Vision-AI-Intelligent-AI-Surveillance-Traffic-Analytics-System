"""Unified end-to-end AI Vision Pipeline connecting detection, tracking, plate localization, and OCR."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .accel_backend import (
    inspect_detector_execution_device,
    normalize_accel_backend,
    probe_openvino_devices,
    resolve_component_accel,
)
from .image_processor import ImageAnnotationResult, ImageProcessor, PlateOutputRecord
from .object_detector import DetectedObject, ObjectDetector, resolve_device
from .object_tracker import ObjectTracker, associate_plate_to_vehicle, compute_iou
from .ocr_engine import NumberPlateOCR, OCRResult
from .plate_detector import DetectedPlate, PlateDetector
from .video_processor import VideoProcessingResult, VideoProcessor


ROOT_DIR = Path(__file__).resolve().parent.parent

PROCESSING_MODE_CONFIGS: Dict[str, Dict[str, object]] = {
    "accuracy": {
        "label": "Accuracy",
        "description": "Full-Res + YOLO26s @ 640px + YOLO26s ANPR + Dual-Pass Enhanced PP-OCRv4",
        "object_models": [
            ROOT_DIR / "models" / "object_detection" / "yolo26s.pt",
            ROOT_DIR / "models" / "object_detection" / "yolo26n.pt",
        ],
        "plate_models": [
            ROOT_DIR / "models" / "number_plate" / "best.pt",
        ],
        "obj_imgsz": 640,
        "plate_imgsz": 416,
        "max_infer_dim": 0,
        "ocr_fast_mode": False,
        "ocr_use_cls": True,
        "ocr_det_limit_side_len": 384,
        "ocr_early_exit_conf": 0.96,
        "ocr_interval": 4,
        "min_veh_px": 36,
        "max_roi_vehicles": 16,
        "full_frame_policy": "always",
        "default_video_stride": 1,
    },
    "balanced": {
        "label": "Balanced",
        "description": "1280px Scaled + YOLO26n PyTorch @ 640px + YOLO26n Plate ANPR + Fast Early-Exit OCR",
        "object_models": [
            ROOT_DIR / "models" / "object_detection" / "yolo26n.pt",
        ],
        "plate_models": [
            ROOT_DIR / "models" / "number_plate" / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best.pt",
            ROOT_DIR / "models" / "number_plate" / "best.pt",
        ],
        "obj_imgsz": 640,
        "plate_imgsz": 416,
        "max_infer_dim": 1280,
        "ocr_fast_mode": True,
        "ocr_use_cls": False,
        "ocr_det_limit_side_len": 320,
        "ocr_early_exit_conf": 0.80,
        "ocr_interval": 6,
        "min_veh_px": 40,
        "max_roi_vehicles": 8,
        "full_frame_policy": "if_no_plates",
        "default_video_stride": 1,
    },
    "realtime": {
        "label": "Real-Time",
        "description": "960px + YOLO26n PyTorch @ 416px (33 FPS) + Fast YOLO26n ANPR + Early-Exit OCR",
        "object_models": [
            ROOT_DIR / "models" / "object_detection" / "yolo26n.pt",
        ],
        "plate_models": [
            ROOT_DIR / "models" / "number_plate" / "experiments" / "exp5_yolo26n_416_sgd" / "weights" / "best.pt",
            ROOT_DIR / "models" / "number_plate" / "best.pt",
        ],
        "obj_imgsz": 416,
        "plate_imgsz": 416,
        "max_infer_dim": 960,
        "ocr_fast_mode": True,
        "ocr_use_cls": False,
        "ocr_det_limit_side_len": 320,
        "ocr_early_exit_conf": 0.72,
        "ocr_interval": 10,
        "min_veh_px": 44,
        "max_roi_vehicles": 4,
        "full_frame_policy": "if_no_plates",
        "default_video_stride": 2,
    },
}


def _first_existing_path(candidates: List[Path], fallback: str) -> str:
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return fallback


@dataclass
class FrameResult:
    """Per-frame output returned by AIVisionPipeline.process_frame."""

    frame_idx: int
    objects: List[DetectedObject]
    plates: List[PlateOutputRecord]
    latency_ms: float
    fps: float
    ocr_calls_made: int = 0
    obj_det_ms: float = 0.0
    plate_det_ms: float = 0.0
    ocr_ms: float = 0.0
    roi_vehicles_inspected: int = 0
    roi_vehicles_skipped: int = 0


class AIVisionPipeline:
    """Modular pipeline orchestrating ObjectDetector, ObjectTracker, PlateDetector, and NumberPlateOCR."""

    def __init__(
        self,
        object_model_path: Optional[Union[str, Path]] = None,
        plate_model_path: Optional[Union[str, Path]] = None,
        tracker_type: str = "bytetrack",
        device: str = "auto",
        obj_conf: float = 0.25,
        plate_conf: float = 0.25,
        ocr_min_conf: float = 0.45,
        ocr_interval: Optional[int] = None,
        imgsz: Optional[int] = None,
        plate_imgsz: Optional[int] = None,
        ocr_backend: str = "rapidocr_ppocrv4",
        processing_mode: Optional[str] = None,
        object_device: Optional[str] = None,
        plate_device: Optional[str] = None,
        accel_backend: str = "INTEL_GPU",
    ) -> None:
        if processing_mode is None and object_model_path is None:
            processing_mode = "balanced"
        self.processing_mode = processing_mode if processing_mode in PROCESSING_MODE_CONFIGS else "custom"
        mode_cfg = PROCESSING_MODE_CONFIGS.get(self.processing_mode, PROCESSING_MODE_CONFIGS["balanced"])

        if object_model_path is None:
            object_model_path = _first_existing_path(mode_cfg["object_models"], str(ROOT_DIR / "models" / "object_detection" / "yolo26n.pt"))  # type: ignore[arg-type]
        if plate_model_path is None:
            plate_model_path = _first_existing_path(mode_cfg["plate_models"], str(ROOT_DIR / "models" / "number_plate" / "best.pt"))  # type: ignore[arg-type]

        self._orig_object_model_path = str(object_model_path)
        self._orig_plate_model_path = str(plate_model_path)
        obj_size = int(imgsz) if imgsz is not None else int(mode_cfg["obj_imgsz"])  # type: ignore[arg-type]
        pl_size = int(plate_imgsz) if plate_imgsz is not None else int(mode_cfg["plate_imgsz"])  # type: ignore[arg-type]
        self._obj_imgsz = obj_size
        self._plate_imgsz = pl_size
        self._obj_conf = float(obj_conf)
        self._plate_conf = float(plate_conf)
        resolved_interval = int(ocr_interval) if ocr_interval is not None else int(mode_cfg["ocr_interval"])  # type: ignore[arg-type]

        self.min_veh_px = int(mode_cfg["min_veh_px"])  # type: ignore[arg-type]
        self.max_roi_vehicles = int(mode_cfg["max_roi_vehicles"])  # type: ignore[arg-type]
        self.full_frame_policy = str(mode_cfg["full_frame_policy"])
        self.default_video_stride = int(mode_cfg["default_video_stride"])  # type: ignore[arg-type]
        self.max_infer_dim = int(mode_cfg.get("max_infer_dim", 0))  # type: ignore[arg-type]

        self.device = resolve_device(device)
        self.requested_backend = normalize_accel_backend(accel_backend)
        if object_device == "xpu" and self.requested_backend == "CPU":
            self.requested_backend = "INTEL_GPU"

        self._ov_probe = probe_openvino_devices() if (self.requested_backend in ("INTEL_GPU", "AUTO") or object_device == "xpu" or plate_device == "xpu") else None
        fallback_reasons: List[str] = []

        if object_device:
            resolved_obj_path = str(object_model_path)
            obj_dev = resolve_device(object_device)
            if obj_dev == "xpu" and (not self._ov_probe or not self._ov_probe.get("intel_gpu_available")):
                raise RuntimeError("Intel GPU ('xpu') requested for object_detector, but OpenVINO GPU is unavailable.")
        else:
            obj_sel = resolve_component_accel(
                self.requested_backend,
                object_model_path,
                imgsz=obj_size,
                component_name="object_detector",
                probe_info=self._ov_probe,
                strict_require_ir=True,
            )
            resolved_obj_path = str(obj_sel["resolved_model_path"])
            obj_dev = resolve_device(str(obj_sel["target_device"])) if obj_sel["target_device"] != "auto" else self.device
            if obj_sel["fallback_used"] and obj_sel["fallback_reason"]:
                fallback_reasons.append(str(obj_sel["fallback_reason"]))

        if plate_device:
            resolved_plate_path = str(plate_model_path)
            pl_dev = resolve_device(plate_device)
            if pl_dev == "xpu" and (not self._ov_probe or not self._ov_probe.get("intel_gpu_available")):
                raise RuntimeError("Intel GPU ('xpu') requested for plate_detector, but OpenVINO GPU is unavailable.")
        else:
            pl_sel = resolve_component_accel(
                self.requested_backend,
                plate_model_path,
                imgsz=pl_size,
                component_name="plate_detector",
                probe_info=self._ov_probe,
                strict_require_ir=False,
            )
            resolved_plate_path = str(pl_sel["resolved_model_path"])
            pl_dev = resolve_device(str(pl_sel["target_device"])) if pl_sel["target_device"] != "auto" else self.device
            if pl_sel["fallback_used"] and pl_sel["fallback_reason"]:
                fallback_reasons.append(str(pl_sel["fallback_reason"]))

        self._fallback_reasons = fallback_reasons
        self._obj_running_on_gpu = (obj_dev == "xpu")
        self._plate_running_on_gpu = (pl_dev == "xpu")
        self._obj_exec_label = f"Pending ({obj_dev})"
        self._plate_exec_label = f"Pending ({pl_dev})"

        self.object_detector = ObjectDetector(
            model_path=resolved_obj_path,
            device=obj_dev,
            conf_threshold=obj_conf,
            imgsz=obj_size,
        )
        self.plate_detector = PlateDetector(
            model_path=resolved_plate_path,
            device=pl_dev,
            conf_threshold=plate_conf,
            imgsz=pl_size,
        )
        self.ocr_engine = NumberPlateOCR(
            min_confidence=ocr_min_conf,
            fast_mode=bool(mode_cfg["ocr_fast_mode"]),
            use_cls=bool(mode_cfg["ocr_use_cls"]),
            det_limit_side_len=int(mode_cfg["ocr_det_limit_side_len"]),  # type: ignore[arg-type]
            det_limit_type="max",
            early_exit_conf=float(mode_cfg["ocr_early_exit_conf"]),  # type: ignore[arg-type]
            single_candidate_only=(self.processing_mode == "realtime"),
            intra_op_threads=4,
            backend=ocr_backend,
        )
        self.tracker = ObjectTracker(tracker_type=tracker_type, ocr_interval=resolved_interval)
        self.image_processor = ImageProcessor(self)
        self.video_processor = VideoProcessor(self)

    def _fallback_component_to_cpu(self, component: str, reason: str) -> None:
        """Safely switch a failing GPU component back to verified CPU weights and mark fallback."""
        if component == "object_detector":
            self.object_detector = ObjectDetector(
                model_path=self._orig_object_model_path,
                device="cpu",
                conf_threshold=self._obj_conf,
                imgsz=self._obj_imgsz,
            )
            self.object_detector.warmup()
            lbl, _, _ = inspect_detector_execution_device(self.object_detector)
            self._obj_running_on_gpu = False
            self._obj_exec_label = lbl
        elif component == "plate_detector":
            self.plate_detector = PlateDetector(
                model_path=self._orig_plate_model_path,
                device="cpu",
                conf_threshold=self._plate_conf,
                imgsz=self._plate_imgsz,
            )
            self.plate_detector.warmup()
            lbl, _, _ = inspect_detector_execution_device(self.plate_detector)
            self._plate_running_on_gpu = False
            self._plate_exec_label = lbl
        if reason not in self._fallback_reasons:
            self._fallback_reasons.append(reason)

    def _refresh_verified_devices(self) -> None:
        """Verify actual compiled execution devices after warmup/inference; never misreport CPU as GPU."""
        obj_lbl, _, obj_gpu = inspect_detector_execution_device(self.object_detector)
        pl_lbl, _, pl_gpu = inspect_detector_execution_device(self.plate_detector)
        self._obj_exec_label = obj_lbl
        self._plate_exec_label = pl_lbl
        if self._obj_running_on_gpu and not obj_gpu:
            msg = f"Expected Intel GPU execution for object_detector, but OpenVINO compiled on {obj_lbl}."
            if self.requested_backend == "INTEL_GPU":
                raise RuntimeError(msg)
            self._obj_running_on_gpu = False
            if msg not in self._fallback_reasons:
                self._fallback_reasons.append(msg)
        else:
            self._obj_running_on_gpu = obj_gpu
        if self._plate_running_on_gpu and not pl_gpu:
            msg = f"Expected Intel GPU execution for plate_detector, but OpenVINO compiled on {pl_lbl}."
            if self.requested_backend == "INTEL_GPU":
                raise RuntimeError(msg)
            self._plate_running_on_gpu = False
            if msg not in self._fallback_reasons:
                self._fallback_reasons.append(msg)
        else:
            self._plate_running_on_gpu = pl_gpu

    def warmup(self) -> Dict[str, float]:
        """Warm up ObjectDetector, PlateDetector, and OCR sessions so first frames are fast."""
        try:
            obj_ms = self.object_detector.warmup()
        except Exception as exc:
            if self.requested_backend == "AUTO" and self._obj_running_on_gpu:
                self._fallback_component_to_cpu("object_detector", f"GPU object_detector init failed ({exc}); fell back to CPU.")
                obj_ms = self.object_detector.warmup()
            else:
                raise
        try:
            plate_ms = self.plate_detector.warmup()
        except Exception as exc:
            if self.requested_backend in ("AUTO", "INTEL_GPU") and self._plate_running_on_gpu:
                if self.requested_backend == "INTEL_GPU":
                    raise RuntimeError(f"Intel GPU plate_detector initialization failed: {exc}") from exc
                self._fallback_component_to_cpu("plate_detector", f"GPU plate_detector init failed ({exc}); fell back to CPU.")
                plate_ms = self.plate_detector.warmup()
            else:
                raise
        ocr_ms = self.ocr_engine.warmup()
        self._refresh_verified_devices()
        return {
            "obj_warmup_ms": round(obj_ms, 2),
            "plate_warmup_ms": round(plate_ms, 2),
            "ocr_warmup_ms": round(ocr_ms, 2),
            "total_warmup_ms": round(obj_ms + plate_ms + ocr_ms, 2),
        }

    def reset_tracking(self) -> None:
        """Clear track IDs and cached plate readings before starting a new video or live stream."""
        self.tracker.reset(self.object_detector)

    @staticmethod
    def _deduplicate_plates(plates: List[DetectedPlate], iou_thresh: float = 0.45) -> List[DetectedPlate]:
        """Merge duplicate plate detections returned by ROI + full-frame passes."""
        if len(plates) <= 1:
            return plates
        ordered = sorted(plates, key=lambda p: p.confidence, reverse=True)
        kept: List[DetectedPlate] = []
        for cand in ordered:
            if all(compute_iou(cand.bbox_xyxy, prev.bbox_xyxy) < iou_thresh for prev in kept):
                kept.append(cand)
        return kept

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        track: bool = False,
        run_full_frame_plate_fallback: Optional[bool] = None,
    ) -> FrameResult:
        """Execute detection -> tracking -> batched size-gated ROI plate localization -> cached OCR."""
        import cv2

        t0 = time.perf_counter()
        ocr_calls_made = 0

        # Downscale mega-resolution photos for detection speed while preserving full-res crops for OCR
        h_orig, w_orig = frame_bgr.shape[:2]
        infer_frame = frame_bgr
        inv_scale = 1.0
        if self.max_infer_dim > 0 and max(h_orig, w_orig) > self.max_infer_dim:
            sc = self.max_infer_dim / float(max(h_orig, w_orig))
            inv_scale = 1.0 / sc
            infer_frame = cv2.resize(
                frame_bgr,
                (max(2, int(round(w_orig * sc))), max(2, int(round(h_orig * sc)))),
                interpolation=cv2.INTER_AREA,
            )

        # 1. General 80-class object detection (and ByteTrack/BoT-SORT tracking in video/live mode)
        t_obj0 = time.perf_counter()
        try:
            if track:
                objects = self.tracker.update(self.object_detector, infer_frame, frame_idx=frame_idx)
            else:
                objects = self.object_detector.detect(infer_frame)
        except Exception as exc:
            if self.requested_backend == "AUTO" and self._obj_running_on_gpu:
                self._fallback_component_to_cpu("object_detector", f"GPU object_detector runtime fallback ({exc})")
                if self._plate_running_on_gpu:
                    self._fallback_component_to_cpu(
                        "plate_detector",
                        f"GPU plate_detector fallback triggered by object_detector runtime error ({exc})",
                    )
                objects = (
                    self.tracker.update(self.object_detector, infer_frame, frame_idx=frame_idx)
                    if track
                    else self.object_detector.detect(infer_frame)
                )
            else:
                raise
        obj_det_ms = (time.perf_counter() - t_obj0) * 1000.0

        # 2. Identify motor vehicles sorted by largest visual area and gate tiny/locked ROIs
        t_pl0 = time.perf_counter()
        vehicles: List[Tuple[int, DetectedObject]] = [
            (idx, obj) for idx, obj in enumerate(objects) if obj.is_vehicle
        ]
        vehicles_sorted = sorted(vehicles, key=lambda item: item[1].area, reverse=True)
        eligible_entries: List[Tuple[int, Tuple[float, float, float, float], Optional[int]]] = []
        locked_cached_records: List[PlateOutputRecord] = []
        skipped_rois = 0
        for veh_idx, veh in vehicles_sorted:
            vw = max(0.0, veh.bbox_xyxy[2] - veh.bbox_xyxy[0])
            vh = max(0.0, veh.bbox_xyxy[3] - veh.bbox_xyxy[1])
            if min(vw, vh) < self.min_veh_px or len(eligible_entries) >= self.max_roi_vehicles:
                skipped_rois += 1
                continue

            # In Real-Time tracking mode, skip redundant PlateDetector ROI forward pass on already Confirmed locked tracks
            if self.processing_mode == "realtime" and track and veh.track_id is not None:
                st = self.tracker.get_track_state(veh.track_id)
                if (
                    st is not None
                    and st.locked
                    and st.best_status == "Confirmed"
                    and st.best_text
                    and st.last_plate_bbox is not None
                    and (frame_idx - st.last_plate_det_frame) < max(4, self.tracker.ocr_interval)
                ):
                    orig_vbbox = (
                        (veh.bbox_xyxy[0] * inv_scale, veh.bbox_xyxy[1] * inv_scale, veh.bbox_xyxy[2] * inv_scale, veh.bbox_xyxy[3] * inv_scale)
                        if inv_scale != 1.0
                        else veh.bbox_xyxy
                    )
                    proj_pbox = st.project_plate_bbox(orig_vbbox)
                    if proj_pbox is not None:
                        cached_plate = DetectedPlate(
                            bbox_xyxy=proj_pbox,
                            confidence=st.best_confidence,
                            crop_bgr=None,
                            vehicle_track_id=veh.track_id,
                            vehicle_index=veh_idx,
                            detection_mode="track_roi_cache",
                        )
                        cached_ocr = OCRResult(
                            text=st.best_text,
                            raw_text=st.best_text,
                            confidence=st.best_confidence,
                            status="OK",
                            recognition_status="Confirmed",
                            is_valid_indian_format=True,
                            preprocessing_applied=["track_roi_skip_cache"],
                        )
                        locked_cached_records.append(PlateOutputRecord(plate=cached_plate, ocr=cached_ocr))
                        skipped_rois += 1
                        continue

            eligible_entries.append((veh_idx, veh.bbox_xyxy, veh.track_id))

        # 3. Batched plate detection inside eligible vehicle ROIs + selective full-frame fallback
        try:
            raw_plates: List[DetectedPlate] = self.plate_detector.detect_in_vehicle_rois_batched(
                infer_frame,
                eligible_entries,
                include_crops=False,
                min_veh_px=self.min_veh_px,
            )
        except Exception as exc:
            if self.requested_backend == "AUTO" and self._plate_running_on_gpu:
                self._fallback_component_to_cpu("plate_detector", f"GPU plate_detector runtime fallback ({exc})")
                raw_plates = self.plate_detector.detect_in_vehicle_rois_batched(
                    infer_frame,
                    eligible_entries,
                    include_crops=False,
                    min_veh_px=self.min_veh_px,
                )
            else:
                raise

        has_any_plate_evidence = bool(raw_plates) or bool(locked_cached_records)
        if run_full_frame_plate_fallback is None:
            if self.full_frame_policy == "always":
                should_run_ff = True
            elif self.full_frame_policy == "if_no_plates":
                should_run_ff = not has_any_plate_evidence
            else:
                should_run_ff = len(vehicles) == 0
        else:
            should_run_ff = bool(run_full_frame_plate_fallback) or (len(vehicles) == 0)

        if should_run_ff:
            ff_imgsz = 640 if not self.plate_detector._is_static_batch else self.plate_detector.imgsz
            ff_conf = max(0.16, self.plate_detector.conf_threshold * 0.75) if not has_any_plate_evidence else None
            try:
                ff_plates = self.plate_detector.detect(infer_frame, conf=ff_conf, imgsz=ff_imgsz, include_crops=False)
            except Exception as exc:
                if self.requested_backend == "AUTO" and self._plate_running_on_gpu:
                    self._fallback_component_to_cpu("plate_detector", f"GPU plate_detector runtime fallback ({exc})")
                    ff_imgsz = 640 if not self.plate_detector._is_static_batch else self.plate_detector.imgsz
                    ff_plates = self.plate_detector.detect(infer_frame, conf=ff_conf, imgsz=ff_imgsz, include_crops=False)
                else:
                    raise
            raw_plates.extend(ff_plates)

        plates = self._deduplicate_plates(raw_plates, iou_thresh=0.45)

        # Map coordinates cleanly back to original frame dimensions and update vehicles list before association
        if inv_scale != 1.0:
            for obj in objects:
                x1, y1, x2, y2 = obj.bbox_xyxy
                obj.bbox_xyxy = (x1 * inv_scale, y1 * inv_scale, x2 * inv_scale, y2 * inv_scale)
            for p in plates:
                px1, py1, px2, py2 = p.bbox_xyxy
                p.bbox_xyxy = (px1 * inv_scale, py1 * inv_scale, px2 * inv_scale, py2 * inv_scale)
                p.crop_bgr = self.plate_detector.crop_plate(frame_bgr, p.bbox_xyxy)
        elif not track:
            for p in plates:
                if p.crop_bgr is None or p.crop_bgr.size == 0:
                    p.crop_bgr = self.plate_detector.crop_plate(frame_bgr, p.bbox_xyxy)

        plate_det_ms = (time.perf_counter() - t_pl0) * 1000.0

        # 4. Associate plates geometrically to vehicles and run cached/fresh OCR
        t_ocr0 = time.perf_counter()
        plate_records: List[PlateOutputRecord] = list(locked_cached_records)
        for plate in plates:
            assoc = associate_plate_to_vehicle(plate.bbox_xyxy, vehicles, min_containment=0.65)
            if assoc is not None:
                plate.vehicle_index = assoc.vehicle_index
                plate.vehicle_track_id = assoc.vehicle_track_id
            else:
                plate.vehicle_index = None
                plate.vehicle_track_id = None

            veh_class = (
                objects[plate.vehicle_index].class_name
                if plate.vehicle_index is not None
                else "unknown"
            )
            veh_orig_bbox = (
                objects[plate.vehicle_index].bbox_xyxy
                if plate.vehicle_index is not None
                else None
            )

            # In tracking mode, reuse cached OCR reading between ocr_interval frames ONLY preserving honest status
            if track and plate.vehicle_track_id is not None and not self.tracker.should_run_ocr(
                plate.vehicle_track_id, frame_idx
            ):
                cached = self.tracker.get_track_state(plate.vehicle_track_id)
                if cached and cached.best_text:
                    rec_status = cached.best_status if cached.best_status in ("Confirmed", "Uncertain") else "Uncertain"
                    internal_status = "OK" if rec_status == "Confirmed" else "LOW_CONFIDENCE"
                    if cached.best_status == "Confirmed":
                        cached.last_plate_bbox = plate.bbox_xyxy
                        cached.last_plate_det_frame = frame_idx
                        if veh_orig_bbox is not None:
                            cached.last_vehicle_bbox = veh_orig_bbox
                    ocr_res = OCRResult(
                        text=cached.best_text,
                        raw_text=cached.best_text,
                        confidence=cached.best_confidence,
                        status=internal_status,
                        recognition_status=rec_status,
                        is_valid_indian_format=(rec_status == "Confirmed"),
                        preprocessing_applied=["track_cache_reuse"],
                    )
                    plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))
                    continue

            crop = plate.crop_bgr
            if crop is None or crop.size == 0:
                crop = self.plate_detector.crop_plate(frame_bgr, plate.bbox_xyxy)
                plate.crop_bgr = crop

            ocr_res = self.ocr_engine.recognize(crop)
            ocr_calls_made += 1

            if track and plate.vehicle_track_id is not None:
                state = self.tracker.record_ocr_result(
                    track_id=plate.vehicle_track_id,
                    vehicle_class=veh_class,
                    text=ocr_res.text,
                    confidence=ocr_res.confidence,
                    frame_idx=frame_idx,
                    plate_bbox=plate.bbox_xyxy,
                    recognition_status=ocr_res.recognition_status,
                    vehicle_bbox=veh_orig_bbox,
                )
                if state and state.best_text and not ocr_res.text:
                    carry_status = state.best_status if state.best_status in ("Confirmed", "Uncertain") else "Uncertain"
                    ocr_res = OCRResult(
                        text=state.best_text,
                        raw_text=state.best_text,
                        confidence=state.best_confidence,
                        status="OK" if carry_status == "Confirmed" else "LOW_CONFIDENCE",
                        recognition_status=carry_status,
                        is_valid_indian_format=(carry_status == "Confirmed"),
                        preprocessing_applied=["temporal_vote_carryover"],
                    )

            plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))
        ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0
        if self._obj_exec_label.startswith("Pending") or self._plate_exec_label.startswith("Pending"):
            self._refresh_verified_devices()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(latency_ms, 1e-6)
        return FrameResult(
            frame_idx=frame_idx,
            objects=objects,
            plates=plate_records,
            latency_ms=latency_ms,
            fps=fps,
            ocr_calls_made=ocr_calls_made,
            obj_det_ms=obj_det_ms,
            plate_det_ms=plate_det_ms,
            ocr_ms=ocr_ms,
            roi_vehicles_inspected=len(eligible_entries),
            roi_vehicles_skipped=skipped_rois,
        )

    def process_image(
        self,
        image_source: Union[str, Path, np.ndarray],
        save_image_path: Optional[Union[str, Path]] = None,
        save_json_path: Optional[Union[str, Path]] = None,
    ) -> ImageAnnotationResult:
        """Process a single image file or BGR array."""
        return self.image_processor.process(
            image_source=image_source,
            save_image_path=save_image_path,
            save_json_path=save_json_path,
        )

    def process_video(
        self,
        video_path: Union[str, Path],
        output_video_path: Union[str, Path],
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        save_json_path: Optional[Union[str, Path]] = None,
    ) -> VideoProcessingResult:
        """Process an uploaded video with persistent tracking IDs and ANPR."""
        return self.video_processor.process(
            video_path=video_path,
            output_video_path=output_video_path,
            frame_stride=frame_stride,
            max_frames=max_frames,
            save_json_path=save_json_path,
        )

    def get_system_info(self) -> Dict[str, object]:
        """Report hardware device, GPU memory, and configured model artifacts."""
        gpu_name = None
        gpu_mem_gb = None
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        else:
            probe = self._ov_probe if self._ov_probe is not None else probe_openvino_devices()
            if probe.get("intel_gpu_available"):
                gpu_name = str(probe.get("intel_gpu_name"))
        active_backend = "INTEL_GPU" if (self._obj_running_on_gpu or self._plate_running_on_gpu) else ("CUDA" if torch.cuda.is_available() else "CPU")
        return {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": "intel:gpu" if active_backend == "INTEL_GPU" else self.device,
            "requested_backend": self.requested_backend,
            "active_backend": active_backend,
            "object_detector_device": self._obj_exec_label,
            "plate_detector_device": self._plate_exec_label,
            "ocr_device": "CPU (ONNX Runtime CPUExecutionProvider)",
            "fallback_used": bool(self._fallback_reasons),
            "fallback_reason": " | ".join(self._fallback_reasons) if self._fallback_reasons else None,
            "processing_mode": self.processing_mode,
            "gpu_name": gpu_name,
            "gpu_memory_gb": gpu_mem_gb,
            "object_detector_weights": self.object_detector.model_path,
            "plate_detector_weights": self.plate_detector.model_path,
            "tracker_type": self.tracker.tracker_type,
            "ocr_backend": self.ocr_engine.backend,
        }
