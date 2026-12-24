"""Multi-object tracking (ByteTrack / BoT-SORT), geometry-aware vehicle-plate association,
and track-level OCR caching with temporal majority voting.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .object_detector import DetectedObject, ObjectDetector
from .ocr_engine import is_valid_indian_plate
from .plate_detector import DetectedPlate


TRACKER_CONFIGS = {
    "bytetrack": "bytetrack.yaml",
    "botsort": "botsort.yaml",
}


def compute_crop_signature(crop_bgr: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], int, float]:
    """Compute a tiny (8x16) uint8 signature, crop height, and Laplacian sharpness score."""
    if crop_bgr is None or crop_bgr.size == 0:
        return None, 0, 0.0
    h = int(crop_bgr.shape[0])
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    sig = cv2.resize(gray, (16, 8), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return sig, h, sharp


def _compute_norm_patch(gray: np.ndarray) -> np.ndarray:
    """Compute a zero-mean contrast-normalized (16x64) grayscale patch for shift-tolerant crop matching."""
    small = cv2.resize(gray, (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small - float(small.mean())) / max(18.0, float(small.std()))


def _compare_norm_patches(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Compare two normalized (16x64) patches over small +/-1 cell jitter alignments.

    Returns (aligned_mae, aligned_top36, max_slot, med_slot, ratio_slot).
    """
    core_a = a[1:15, 1:63]
    best_mae = 1e9
    best_d: Optional[np.ndarray] = None
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            d = np.abs(core_a - b[1 + dy : 15 + dy, 1 + dx : 63 + dx])
            m = float(np.mean(d))
            if m < best_mae:
                best_mae = m
                best_d = d
    assert best_d is not None
    flat = best_d.ravel()
    top36 = float(np.mean(np.partition(flat, -36)[-36:]))
    slot_means = [float(np.mean(best_d[:, i * 6 : (i + 1) * 6])) for i in range(10)]
    max_slot = max(slot_means)
    med_slot = float(np.median(slot_means))
    ratio_slot = max_slot / max(med_slot, 0.02)
    return best_mae, top36, max_slot, med_slot, ratio_slot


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
    last_seen_frame: int = 0
    best_crop_height: int = 0
    best_crop_width: int = 0
    best_crop_sharpness: float = 0.0
    has_crop_measurement: bool = False
    last_crop_sig: Optional[np.ndarray] = None
    last_crop_norm: Optional[np.ndarray] = None
    cache_hits: int = 0
    stationary_unchanged_retries: int = 0
    _pending_stationary_retry: bool = field(default=False, repr=False, compare=False)

    def update(
        self,
        text: str,
        confidence: float,
        frame_idx: int,
        plate_bbox: Optional[Tuple[float, float, float, float]],
        recognition_status: Optional[str] = None,
        vehicle_bbox: Optional[Tuple[float, float, float, float]] = None,
        crop_bgr: Optional[np.ndarray] = None,
    ) -> None:
        had_prior_call = self.ocr_calls > 0
        self.last_ocr_frame = frame_idx
        self.last_plate_det_frame = frame_idx
        self.last_seen_frame = frame_idx
        self.ocr_calls += 1
        crop_replaced_visually = False
        crop_improved = False
        if crop_bgr is not None and crop_bgr.size > 0:
            sig, ch, sharp = compute_crop_signature(crop_bgr)
            cw = int(crop_bgr.shape[1])
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
            new_norm = _compute_norm_patch(gray)
            if self.best_crop_height > 0:
                w_imp = self.best_crop_width > 0 and ch >= self.best_crop_height * 0.90 and cw >= self.best_crop_width * 1.25
                s_imp = (
                    (self.best_crop_sharpness > 0.0 and sharp >= self.best_crop_sharpness * 1.25)
                    or (self.has_crop_measurement and self.best_crop_sharpness <= 1.0 and sharp >= 12.0)
                )
                crop_improved = bool(ch >= self.best_crop_height * 1.15 or w_imp or s_imp)
            if self.last_crop_norm is not None and not self.locked and self.best_status != "Confirmed":
                a_mae, top36, _, _, _ = _compare_norm_patches(self.last_crop_norm, new_norm)
                crop_replaced_visually = (a_mae >= 0.45) or (top36 >= 1.65)
            self.last_crop_sig = sig
            self.last_crop_norm = new_norm
            self.best_crop_height = max(self.best_crop_height, ch)
            self.best_crop_width = max(self.best_crop_width, cw)
            self.best_crop_sharpness = max(self.best_crop_sharpness, sharp)
            self.has_crop_measurement = True
        if crop_improved or crop_replaced_visually:
            self.stationary_unchanged_retries = 0
        elif had_prior_call and self._pending_stationary_retry:
            self.stationary_unchanged_retries += 1
        self._pending_stationary_retry = False
        if plate_bbox is not None:
            self.last_plate_bbox = plate_bbox
        if vehicle_bbox is not None:
            self.last_vehicle_bbox = vehicle_bbox
        if text:
            resolved_status = recognition_status
            if resolved_status is None:
                is_valid_ind = is_valid_indian_plate(text)
                resolved_status = "Confirmed" if (is_valid_ind and len(text) >= 7 and confidence >= 0.70) else "Uncertain"

            # Clear stale prior Uncertain votes only when a genuinely different visual crop yields a Confirmed distinct plate
            if (
                crop_replaced_visually
                and self.best_status != "Confirmed"
                and not self.locked
                and self.best_text
                and resolved_status == "Confirmed"
                and len(text) >= 7
                and text != self.best_text
            ):
                prior_prefix = self.best_text[:4] if len(self.best_text) >= 4 else self.best_text
                if not text.startswith(prior_prefix):
                    self.plate_votes.clear()
                    self.best_confidence = 0.0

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

    def should_run_ocr(
        self,
        frame_idx: int,
        ocr_interval: int = 8,
        crop_bgr: Optional[np.ndarray] = None,
        max_stationary_retries: int = 3,
    ) -> bool:
        """Avoid redundant OCR on locked or visually unchanged crops while retrying improved crops."""
        self.last_seen_frame = frame_idx
        if self.locked:
            self.cache_hits += 1
            return False
        if self.last_ocr_frame >= 0 and frame_idx < self.last_ocr_frame:
            # Backward frame index indicates a stream jump/restart without explicit reset
            self.last_ocr_frame = -100
            self.last_plate_det_frame = -100
            self.stationary_unchanged_retries = 0
            self._pending_stationary_retry = False
            return True
        if self.ocr_calls == 0 and not self.best_text:
            self._pending_stationary_retry = False
            return True
        elapsed = max(0, frame_idx - self.last_ocr_frame)

        sig = None
        improved = False
        visual_change = False
        patch_diff: Optional[Tuple[float, float, float, float, float]] = None
        if crop_bgr is not None and crop_bgr.size > 0 and self.last_crop_sig is not None:
            sig, ch, sharp = compute_crop_signature(crop_bgr)
            cw = int(crop_bgr.shape[1])
            if sig is not None:
                width_improved = (
                    self.best_crop_width > 0
                    and self.best_crop_height > 0
                    and ch >= self.best_crop_height * 0.90
                    and cw >= self.best_crop_width * 1.25
                )
                sharp_improved = (
                    (self.best_crop_sharpness > 0.0 and sharp >= self.best_crop_sharpness * 1.25)
                    or (self.has_crop_measurement and self.best_crop_sharpness <= 1.0 and sharp >= 12.0)
                )
                improved = (
                    (self.best_crop_height > 0 and ch >= self.best_crop_height * 1.15)
                    or width_improved
                    or sharp_improved
                )
            if self.last_crop_norm is not None:
                gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
                patch_diff = _compare_norm_patches(self.last_crop_norm, _compute_norm_patch(gray))
                aligned_mae, top36, max_slot, med_slot, ratio_slot = patch_diff
                local_swap = (
                    med_slot <= 0.05
                    and max_slot >= 0.20
                    and (max_slot - med_slot) >= 0.16
                    and ratio_slot >= 6.0
                )
                visual_change = (aligned_mae >= 0.45) or (top36 >= 1.65) or local_swap

        # Allow early retry on unconfirmed/uncertain plates when crop quality or visual content materially changes
        if self.best_status != "Confirmed" and (improved or visual_change):
            self.stationary_unchanged_retries = 0
            self._pending_stationary_retry = False
            if elapsed >= 2:
                return True

        if not self.best_text:
            if elapsed >= max(1, ocr_interval // 2):
                if max_stationary_retries >= 0 and self.stationary_unchanged_retries >= max_stationary_retries:
                    self.cache_hits += 1
                    return False
                self._pending_stationary_retry = True
                return True
            self.cache_hits += 1
            return False
        if elapsed < ocr_interval:
            self.cache_hits += 1
            return False
        # Skip duplicate/unchanged crop on repeated Uncertain track until quality or local strokes change or 2x interval elapses
        if sig is not None and self.ocr_calls >= 2 and self.last_crop_sig is not None and elapsed < (2 * ocr_interval):
            if patch_diff is not None:
                aligned_mae, _, max_slot, med_slot, ratio_slot = patch_diff
                local_char_change = max_slot >= 0.18 and (max_slot - med_slot) >= 0.12 and ratio_slot >= 3.0
                if aligned_mae <= 0.18 and not local_char_change and not improved:
                    self.cache_hits += 1
                    return False
            else:
                mae = float(np.mean(np.abs(sig.astype(np.float32) - self.last_crop_sig.astype(np.float32))))
                if mae <= 5.0 and not improved:
                    self.cache_hits += 1
                    return False
        if max_stationary_retries >= 0 and self.stationary_unchanged_retries >= max_stationary_retries:
            self.cache_hits += 1
            return False
        self._pending_stationary_retry = True
        return True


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
        v_area = vw * vh
        # A number plate cannot span >45% of a vehicle's bounding box; guards degenerate tiny boxes
        if p_area > 0.45 * v_area:
            continue
        inter = compute_intersection_area(plate_bbox, veh.bbox_xyxy)
        containment = inter / p_area
        if containment < min_containment:
            continue

        # Vertical position inside vehicle box (0 = top, 1 = bottom)
        rel_y = (pcy - vy1) / vh
        if rel_y < 0.15 or rel_y > 1.05:
            continue

        # Prefer plates centered horizontally and in lower bumper region (rel_y ~ 0.65..0.9)
        # Small area ratio bonus favors tighter foreground vehicle over huge background overlap
        rel_x_dist = abs(pcx - 0.5 * (vx1 + vx2)) / (0.5 * vw)
        lower_score = max(0.0, 1.0 - abs(rel_y - 0.72)) * max(0.0, 1.0 - 0.5 * rel_x_dist)
        tightness_bonus = min(0.05, 0.25 * (p_area / max(1.0, v_area)))
        combined_score = containment + 0.35 * lower_score + tightness_bonus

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
        max_stationary_retries: int = 3,
    ) -> None:
        key = tracker_type.lower().strip()
        if key not in TRACKER_CONFIGS:
            raise ValueError(f"Unsupported tracker '{tracker_type}'. Choose from {list(TRACKER_CONFIGS.keys())}")
        self.tracker_type = key
        self.tracker_cfg = TRACKER_CONFIGS[key]
        self.ocr_interval = int(ocr_interval)
        self.max_stationary_retries = int(max_stationary_retries)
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
                hist = self.track_history.setdefault(det.track_id, [])
                hist.append((frame_idx, det.class_name, det.bbox_xyxy))
                if len(hist) > 120:
                    del hist[:-60]
                if det.is_vehicle:
                    if det.track_id not in self.track_plate_cache:
                        self.track_plate_cache[det.track_id] = TrackPlateState(
                            track_id=det.track_id,
                            vehicle_class=det.class_name,
                            last_seen_frame=frame_idx,
                        )
                    else:
                        self.track_plate_cache[det.track_id].last_seen_frame = frame_idx
        if len(self.track_plate_cache) > 500:
            # Bound cache memory on long continuous streams without touching active tracks
            stale = sorted(
                (st.last_seen_frame, tid)
                for tid, st in self.track_plate_cache.items()
                if (frame_idx - st.last_seen_frame) > 1500
            )
            for _, tid in stale[: len(self.track_plate_cache) - 400]:
                self.track_plate_cache.pop(tid, None)
                self.track_history.pop(tid, None)
        if len(self.track_history) > 1000:
            stale_hist = [
                tid
                for tid, hlist in self.track_history.items()
                if hlist and (frame_idx - hlist[-1][0]) > 1500 and tid not in self.track_plate_cache
            ]
            for tid in stale_hist[: max(0, len(self.track_history) - 800)]:
                self.track_history.pop(tid, None)
        return detections

    def get_track_state(self, track_id: int) -> Optional[TrackPlateState]:
        return self.track_plate_cache.get(track_id)

    def should_run_ocr(
        self,
        track_id: Optional[int],
        frame_idx: int,
        crop_bgr: Optional[np.ndarray] = None,
    ) -> bool:
        if track_id is None:
            return True
        state = self.track_plate_cache.get(track_id)
        if state is None:
            return True
        return state.should_run_ocr(
            frame_idx,
            ocr_interval=self.ocr_interval,
            crop_bgr=crop_bgr,
            max_stationary_retries=self.max_stationary_retries,
        )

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
        crop_bgr: Optional[np.ndarray] = None,
    ) -> Optional[TrackPlateState]:
        if track_id is None:
            return None
        if track_id not in self.track_plate_cache:
            self.track_plate_cache[track_id] = TrackPlateState(
                track_id=track_id,
                vehicle_class=vehicle_class,
                last_seen_frame=frame_idx,
            )
        state = self.track_plate_cache[track_id]
        state.update(
            text=text,
            confidence=confidence,
            frame_idx=frame_idx,
            plate_bbox=plate_bbox,
            recognition_status=recognition_status,
            vehicle_bbox=vehicle_bbox,
            crop_bgr=crop_bgr,
        )
        return state

    def get_summary(self) -> dict:
        """Summarize tracking activity and cached plate associations."""
        recognized_plates = {}
        total_ocr_calls = 0
        total_cache_hits = 0
        for tid, st in self.track_plate_cache.items():
            total_ocr_calls += st.ocr_calls
            total_cache_hits += st.cache_hits
            if st.best_text:
                recognized_plates[tid] = {
                    "vehicle_class": st.vehicle_class,
                    "plate_text": st.best_text,
                    "confidence": round(st.best_confidence, 4),
                    "recognition_status": st.best_status,
                    "ocr_calls": st.ocr_calls,
                    "cache_hits": st.cache_hits,
                    "locked": st.locked,
                }
        return {
            "tracker_type": self.tracker_type,
            "unique_track_ids": len(self.total_tracks_seen),
            "tracked_vehicles": len(self.track_plate_cache),
            "total_ocr_calls_on_tracks": total_ocr_calls,
            "total_ocr_cache_hits": total_cache_hits,
            "recognized_vehicle_plates": recognized_plates,
        }
