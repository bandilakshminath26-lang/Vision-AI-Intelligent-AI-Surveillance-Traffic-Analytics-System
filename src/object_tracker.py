"""Multi-object tracking (ByteTrack / BoT-SORT), geometry-aware vehicle-plate association,
and track-level OCR caching with temporal majority voting.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .object_detector import DetectedObject, ObjectDetector
from .plate_detector import DetectedPlate


TRACKER_CONFIGS = {
    "bytetrack": "bytetrack.yaml",
    "botsort": "botsort.yaml",
}


@dataclass
class TrackPlateState:
    """Temporal plate recognition state cached per tracked vehicle ID."""

    track_id: int
    vehicle_class: str
    plate_votes: Counter = field(default_factory=Counter)
    best_text: str = ""
    best_confidence: float = 0.0
    last_ocr_frame: int = -100
    last_plate_det_frame: int = -100
    last_plate_bbox: Optional[Tuple[float, float, float, float]] = None
    last_vehicle_bbox: Optional[Tuple[float, float, float, float]] = None
    ocr_calls: int = 0
    locked: bool = False
    best_status: str = "Unreadable"

    def update(
        self,
        text: str,
        confidence: float,
        frame_idx: int,
        plate_bbox: Optional[Tuple[float, float, float, float]],
        recognition_status: Optional[str] = None,
        vehicle_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        self.last_ocr_frame = frame_idx
        self.last_plate_det_frame = frame_idx
        self.ocr_calls += 1
        if plate_bbox is not None:
            self.last_plate_bbox = plate_bbox
        if vehicle_bbox is not None:
            self.last_vehicle_bbox = vehicle_bbox
        if text:
            resolved_status = recognition_status
            if resolved_status is None:
                is_valid_ind = bool(re.match(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$", text))
                resolved_status = "Confirmed" if (is_valid_ind and len(text) >= 7 and confidence >= 0.70) else "Uncertain"

            # Confidence-weighted vote prevents noisy single-frame blurs from overriding clear reads
            self.plate_votes[text] += max(0.1, float(confidence))
            top_text, _ = self.plate_votes.most_common(1)[0]
            self.best_text = top_text
            if text == top_text:
                self.best_confidence = max(self.best_confidence, float(confidence))
                if resolved_status in ("Confirmed", "Uncertain"):
                    self.best_status = resolved_status
            elif self.best_confidence == 0.0:
                self.best_confidence = float(confidence)
                self.best_status = resolved_status

            vote_total = sum(self.plate_votes.values())
            # Never lock uncertain or partial reads: allow future observations to improve them
            if self.best_status == "Confirmed" and (
                (self.best_confidence >= 0.85 and vote_total >= 2.2)
                or (self.best_confidence >= 0.88 and vote_total >= 1.75)
            ):
                self.locked = True

    def project_plate_bbox(
        self,
        current_vehicle_bbox: Tuple[float, float, float, float],
    ) -> Optional[Tuple[float, float, float, float]]:
        """Project cached plate bbox onto a moved vehicle box when skipping ROI detection."""
        if self.last_plate_bbox is None or self.last_vehicle_bbox is None:
            return self.last_plate_bbox
        lvx1, lvy1, lvx2, lvy2 = self.last_vehicle_bbox
        lvw = max(1.0, lvx2 - lvx1)
        lvh = max(1.0, lvy2 - lvy1)
        cvx1, cvy1, cvx2, cvy2 = current_vehicle_bbox
        cvw = max(1.0, cvx2 - cvx1)
        cvh = max(1.0, cvy2 - cvy1)
        px1, py1, px2, py2 = self.last_plate_bbox
        return (
            cvx1 + ((px1 - lvx1) / lvw) * cvw,
            cvy1 + ((py1 - lvy1) / lvh) * cvh,
            cvx1 + ((px2 - lvx1) / lvw) * cvw,
            cvy1 + ((py2 - lvy1) / lvh) * cvh,
        )

    def should_run_ocr(self, frame_idx: int, ocr_interval: int = 8) -> bool:
        """Avoid redundant OCR on every frame while refining uncertain reads periodically."""
        if not self.best_text:
            return (frame_idx - self.last_ocr_frame) >= max(1, ocr_interval // 2)
        if self.locked:
            return False
        return (frame_idx - self.last_ocr_frame) >= ocr_interval


@dataclass
class TrackPlateAssociation:
    """Verified link between a detected number plate and a tracked/detected vehicle."""

    plate_index: int
    vehicle_index: Optional[int]
    vehicle_track_id: Optional[int]
    containment_ratio: float
    lower_region_score: float


def compute_intersection_area(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def compute_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    inter = compute_intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def associate_plate_to_vehicle(
    plate_bbox: Tuple[float, float, float, float],
    vehicles: List[Tuple[int, DetectedObject]],
    min_containment: float = 0.65,
) -> Optional[TrackPlateAssociation]:
    """Associate a plate with a vehicle ONLY when geometry strongly supports containment.

    Checks:
      1. Containment = intersection(plate, vehicle) / area(plate) >= min_containment
      2. Vertical plausibility: plate center lies in the lower 80% of the vehicle box
         (with slight tolerance for two-wheelers / close-up bumpers)
      3. Tie-breaks by highest containment and proximity to horizontal vehicle center.
    """
    px1, py1, px2, py2 = plate_bbox
    p_area = max(1.0, (px2 - px1) * (py2 - py1))
    pcx = 0.5 * (px1 + px2)
    pcy = 0.5 * (py1 + py2)

    best_score = -1.0
    best_assoc: Optional[TrackPlateAssociation] = None

    for veh_idx, veh in vehicles:
        vx1, vy1, vx2, vy2 = veh.bbox_xyxy
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)
        inter = compute_intersection_area(plate_bbox, veh.bbox_xyxy)
        containment = inter / p_area
        if containment < min_containment:
            continue

        # Vertical position inside vehicle box (0 = top, 1 = bottom)
        rel_y = (pcy - vy1) / vh
        if rel_y < 0.15 or rel_y > 1.05:
            continue

        # Prefer plates centered horizontally and in lower bumper region (rel_y ~ 0.65..0.9)
        rel_x_dist = abs(pcx - 0.5 * (vx1 + vx2)) / (0.5 * vw)
        lower_score = max(0.0, 1.0 - abs(rel_y - 0.72)) * max(0.0, 1.0 - 0.5 * rel_x_dist)
        combined_score = containment + 0.35 * lower_score

        if combined_score > best_score:
            best_score = combined_score
            best_assoc = TrackPlateAssociation(
                plate_index=-1,
                vehicle_index=veh_idx,
                vehicle_track_id=veh.track_id,
                containment_ratio=round(float(containment), 4),
                lower_region_score=round(float(lower_score), 4),
            )

    return best_assoc


class ObjectTracker:
    """Multi-object tracker supporting ByteTrack and BoT-SORT plus track-level ANPR caching."""

    def __init__(
        self,
        tracker_type: str = "bytetrack",
        ocr_interval: int = 8,
    ) -> None:
        key = tracker_type.lower().strip()
        if key not in TRACKER_CONFIGS:
            raise ValueError(f"Unsupported tracker '{tracker_type}'. Choose from {list(TRACKER_CONFIGS.keys())}")
        self.tracker_type = key
        self.tracker_cfg = TRACKER_CONFIGS[key]
        self.ocr_interval = int(ocr_interval)
        self.track_plate_cache: Dict[int, TrackPlateState] = {}
        self.track_history: Dict[int, List[Tuple[int, str, Tuple[float, float, float, float]]]] = {}
        self.total_tracks_seen: set[int] = set()

    def reset(self, detector: Optional[ObjectDetector] = None) -> None:
        """Reset all per-video track states and Ultralytics tracker memory."""
        self.track_plate_cache.clear()
        self.track_history.clear()
        self.total_tracks_seen.clear()
        if detector is not None:
            detector.reset_tracker()

    def update(
        self,
        detector: ObjectDetector,
        frame_bgr: np.ndarray,
        frame_idx: int,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
    ) -> List[DetectedObject]:
        """Track objects in the current video frame and record per-track history."""
        detections = detector.track_frame(
            frame_bgr,
            tracker_cfg=self.tracker_cfg,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            persist=True,
        )
        for det in detections:
            if det.track_id is not None:
                self.total_tracks_seen.add(det.track_id)
                self.track_history.setdefault(det.track_id, []).append(
                    (frame_idx, det.class_name, det.bbox_xyxy)
                )
                if det.is_vehicle and det.track_id not in self.track_plate_cache:
                    self.track_plate_cache[det.track_id] = TrackPlateState(
                        track_id=det.track_id,
                        vehicle_class=det.class_name,
                    )
        return detections

    def get_track_state(self, track_id: int) -> Optional[TrackPlateState]:
        return self.track_plate_cache.get(track_id)

    def should_run_ocr(self, track_id: Optional[int], frame_idx: int) -> bool:
        if track_id is None:
            return True
        state = self.track_plate_cache.get(track_id)
        if state is None:
            return True
        return state.should_run_ocr(frame_idx, ocr_interval=self.ocr_interval)

    def record_ocr_result(
        self,
        track_id: Optional[int],
        vehicle_class: str,
        text: str,
        confidence: float,
        frame_idx: int,
        plate_bbox: Optional[Tuple[float, float, float, float]],
        recognition_status: Optional[str] = None,
        vehicle_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[TrackPlateState]:
        if track_id is None:
            return None
        if track_id not in self.track_plate_cache:
            self.track_plate_cache[track_id] = TrackPlateState(
                track_id=track_id,
                vehicle_class=vehicle_class,
            )
        state = self.track_plate_cache[track_id]
        state.update(
            text=text,
            confidence=confidence,
            frame_idx=frame_idx,
            plate_bbox=plate_bbox,
            recognition_status=recognition_status,
            vehicle_bbox=vehicle_bbox,
        )
        return state

    def get_summary(self) -> dict:
        """Summarize tracking activity and cached plate associations."""
        recognized_plates = {}
        total_ocr_calls = 0
        for tid, st in self.track_plate_cache.items():
            total_ocr_calls += st.ocr_calls
            if st.best_text:
                recognized_plates[tid] = {
                    "vehicle_class": st.vehicle_class,
                    "plate_text": st.best_text,
                    "confidence": round(st.best_confidence, 4),
                    "recognition_status": st.best_status,
                    "ocr_calls": st.ocr_calls,
                    "locked": st.locked,
                }
        return {
            "tracker_type": self.tracker_type,
            "unique_track_ids": len(self.total_tracks_seen),
            "tracked_vehicles": len(self.track_plate_cache),
            "total_ocr_calls_on_tracks": total_ocr_calls,
            "recognized_vehicle_plates": recognized_plates,
        }
