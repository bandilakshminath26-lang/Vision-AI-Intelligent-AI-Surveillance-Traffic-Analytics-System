"""Image annotation, validation, and single-image inference handler."""

from __future__ import annotations

import json
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .object_detector import DetectedObject, classify_detection_bucket, load_image_bgr
from .ocr_engine import OCRResult
from .plate_detector import DetectedPlate


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class PlateOutputRecord:
    """Combined plate detection + OCR + vehicle link record."""

    plate: DetectedPlate
    ocr: OCRResult


@dataclass
class ImageAnnotationResult:
    """Output bundle returned after running image inference and rendering annotations."""

    annotated_bgr: np.ndarray
    objects: List[DetectedObject]
    plates: List[PlateOutputRecord]
    latency_ms: float
    fps: float
    image_shape: Tuple[int, int, int]

    def to_dict(self) -> dict:
        return {
            "image_shape": list(self.image_shape),
            "latency_ms": round(float(self.latency_ms), 2),
            "fps": round(float(self.fps), 2),
            "num_objects": len(self.objects),
            "num_plates": len(self.plates),
            "objects": [o.to_dict() for o in self.objects],
            "plates": [
                {
                    "detection": p.plate.to_dict(),
                    "ocr": p.ocr.to_dict(),
                }
                for p in self.plates
            ],
        }


def _color_for_class(class_id: int) -> Tuple[int, int, int]:
    """Color-coded BGR palette matching VisionGuard specification + deterministic fallback."""
    explicit_bgr = {
        0: (94, 197, 34),    # person -> Green (#22C55E)
        1: (11, 158, 245),   # bicycle -> Amber/Orange (#F59E0B)
        2: (246, 130, 59),   # car -> Blue (#3B82F6)
        3: (8, 179, 234),    # motorcycle -> Yellow (#EAB308)
        5: (68, 68, 239),    # bus -> Red (#EF4444)
        7: (247, 85, 168),   # truck -> Purple (#A855F7)
    }
    if class_id in explicit_bgr:
        return explicit_bgr[class_id]
    palette = [
        (46, 204, 113),
        (52, 152, 219),
        (230, 126, 34),
        (155, 89, 182),
        (26, 188, 156),
        (241, 196, 15),
        (231, 76, 60),
        (52, 73, 94),
    ]
    return palette[class_id % len(palette)]


def _color_for_detection(obj: DetectedObject) -> Tuple[int, int, int]:
    """Semantic BGR color mapping supporting both COCO-80 and UVH-26 14-class detections."""
    bucket = classify_detection_bucket(obj.class_name, obj.class_id, obj.taxonomy)
    bucket_bgr = {
        "people": (94, 197, 34),          # Green
        "bicycles": (11, 158, 245),       # Amber
        "cars": (246, 130, 59),           # Blue
        "motorcycles": (8, 179, 234),     # Yellow
        "buses": (68, 68, 239),           # Red
        "trucks": (247, 85, 168),         # Purple
        "three_wheelers": (0, 165, 255),  # Distinct Vivid Orange for Three-wheeler auto-rickshaws
        "other_vehicles": (65, 164, 217), # Warm Gold-Amber
    }
    if bucket in bucket_bgr:
        return bucket_bgr[bucket]
    return _color_for_class(obj.class_id)


def draw_frame_annotations(
    image_bgr: np.ndarray,
    objects: List[DetectedObject],
    plate_records: List[PlateOutputRecord],
    fps: float = 0.0,
    show_plate_inset: bool = True,
    show_banner: bool = True,
) -> np.ndarray:
    """Draw object boxes, tracking IDs, plate boxes, OCR badges, and FPS overlay."""
    canvas = image_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    scale_factor = max(0.55, min(1.4, max(h_img, w_img) / 1000.0))
    thickness = max(2, int(round(2 * scale_factor)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55 * scale_factor

    # Map vehicle index/track_id -> best plate text for unified vehicle label
    plate_by_veh_idx: Dict[int, str] = {}
    plate_by_track_id: Dict[int, str] = {}
    for rec in plate_records:
        if rec.ocr.text:
            lbl = f"{rec.ocr.text} ({rec.ocr.confidence:.2f})"
            if rec.plate.vehicle_index is not None:
                plate_by_veh_idx[rec.plate.vehicle_index] = lbl
            if rec.plate.vehicle_track_id is not None:
                plate_by_track_id[rec.plate.vehicle_track_id] = lbl

    # 1. Draw general detected objects
    for idx, obj in enumerate(objects):
        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox_xyxy]
        color = _color_for_detection(obj)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        parts = []
        if obj.track_id is not None:
            parts.append(f"ID:{obj.track_id}")
        parts.append(f"{obj.class_name} {obj.confidence:.2f}")
        plate_txt = plate_by_track_id.get(obj.track_id) if obj.track_id is not None else plate_by_veh_idx.get(idx)
        if plate_txt:
            parts.append(f"[{plate_txt}]")
        label = " | ".join(parts)

        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, max(1, thickness - 1))
        ty1 = max(0, y1 - th - baseline - 6)
        cv2.rectangle(canvas, (x1, ty1), (min(w_img, x1 + tw + 8), y1), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    # 2. Draw number plate boxes and OCR text
    plate_color = (0, 215, 255)  # High-visibility amber/gold
    for rec in plate_records:
        px1, py1, px2, py2 = [int(round(v)) for v in rec.plate.bbox_xyxy]
        cv2.rectangle(canvas, (px1, py1), (px2, py2), plate_color, thickness + 1)

        if rec.ocr.text:
            plabel = f"PLATE: {rec.ocr.text} ({rec.ocr.confidence:.2f})"
        elif rec.ocr.status == "LOW_CONFIDENCE":
            plabel = f"PLATE: LOW_CONF ({rec.ocr.confidence:.2f})"
        else:
            plabel = f"PLATE ({rec.plate.confidence:.2f})"

        (tw, th), baseline = cv2.getTextSize(plabel, font, font_scale * 0.95, max(1, thickness - 1))
        box_y = min(h_img - 4, py2 + th + baseline + 8)
        cv2.rectangle(canvas, (px1, py2), (min(w_img, px1 + tw + 8), box_y), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            plabel,
            (px1 + 4, box_y - baseline - 2),
            font,
            font_scale * 0.95,
            plate_color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    # 3. Optional plate crop inset preview in top-right corner for single images
    if show_plate_inset and plate_records:
        y_cursor = 48
        for rec in plate_records[:3]:
            crop = rec.plate.crop_bgr
            if crop is None or crop.size == 0:
                continue
            target_w = min(190, max(110, w_img // 5))
            ch, cw = crop.shape[:2]
            target_h = max(24, int(round(ch * (target_w / max(cw, 1)))))
            if y_cursor + target_h + 24 >= h_img:
                break
            thumb = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
            x_start = max(8, w_img - target_w - 12)
            cv2.rectangle(canvas, (x_start - 3, y_cursor - 22), (x_start + target_w + 3, y_cursor + target_h + 3), (20, 20, 20), -1)
            canvas[y_cursor : y_cursor + target_h, x_start : x_start + target_w] = thumb
            txt_show = rec.ocr.text if rec.ocr.text else rec.ocr.status
            cv2.putText(canvas, f"{txt_show}", (x_start, y_cursor - 6), font, 0.5, plate_color, 1, cv2.LINE_AA)
            y_cursor += target_h + 32

    # 4. Top-left telemetry banner
    if show_banner:
        banner = f"Objects: {len(objects)} | Plates: {len(plate_records)} | FPS: {fps:.1f}"
        (bw, bh), _ = cv2.getTextSize(banner, font, 0.65, 2)
        cv2.rectangle(canvas, (8, 8), (18 + bw, 20 + bh), (15, 23, 42), -1)
        cv2.putText(canvas, banner, (12, 14 + bh), font, 0.65, (56, 189, 248), 2, cv2.LINE_AA)
    return canvas


class ImageProcessor:
    """Validates, processes, annotates, and exports single-image predictions."""

    def __init__(self, pipeline) -> None:
        self._pipeline_ref = weakref.ref(pipeline) if pipeline is not None else None

    @property
    def pipeline(self):
        """Return parent AIVisionPipeline via non-owning weak reference."""
        if self._pipeline_ref is None:
            raise RuntimeError("ImageProcessor has no parent AIVisionPipeline.")
        pipe = self._pipeline_ref()
        if pipe is None:
            raise RuntimeError("Parent AIVisionPipeline has been garbage-collected.")
        if getattr(pipe, "is_closed", False):
            raise RuntimeError("Parent AIVisionPipeline has been closed.")
        return pipe

    @staticmethod
    def validate_image_path(path: Union[str, Path]) -> Path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension '{p.suffix}'. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        return p

    def process(
        self,
        image_source: Union[str, Path, np.ndarray],
        save_image_path: Optional[Union[str, Path]] = None,
        save_json_path: Optional[Union[str, Path]] = None,
    ) -> ImageAnnotationResult:
        """Run full detection + plate detection + OCR pipeline on one image."""
        if isinstance(image_source, (str, Path)):
            self.validate_image_path(image_source)

        img_bgr = load_image_bgr(image_source)
        frame_res = self.pipeline.process_frame(img_bgr, frame_idx=0, track=False)
        annotated = draw_frame_annotations(
            img_bgr,
            objects=frame_res.objects,
            plate_records=frame_res.plates,
            fps=frame_res.fps,
            show_plate_inset=True,
        )

        result = ImageAnnotationResult(
            annotated_bgr=annotated,
            objects=frame_res.objects,
            plates=frame_res.plates,
            latency_ms=frame_res.latency_ms,
            fps=frame_res.fps,
            image_shape=img_bgr.shape,
        )

        if save_image_path is not None:
            out_img = Path(save_image_path)
            out_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img), annotated)

        if save_json_path is not None:
            out_json = Path(save_json_path)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

        return result
