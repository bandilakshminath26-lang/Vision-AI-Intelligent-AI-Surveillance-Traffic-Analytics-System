"""Frame-by-frame video processing, tracking, plate OCR caching, and annotated export."""

from __future__ import annotations

import json
import sys
import time
import weakref
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .image_processor import draw_frame_annotations


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}


@dataclass
class VideoProcessingResult:
    """Summary metrics and output paths from processing a video file."""

    input_video: str
    output_video: str
    total_frames: int
    processed_frames: int
    source_fps: float
    processing_fps: float
    mean_frame_latency_ms: float
    total_elapsed_sec: float
    unique_track_ids: int
    class_track_counts: Dict[str, int]
    recognized_plates: Dict[int, dict]
    total_ocr_calls: int
    ocr_calls_saved_by_cache: int
    frame_stride: int = 1
    skipped_frames: int = 0
    mean_obj_det_ms: float = 0.0
    mean_plate_det_ms: float = 0.0
    mean_ocr_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "input_video": self.input_video,
            "output_video": self.output_video,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "analyzed_frames": self.processed_frames,
            "skipped_frames": self.skipped_frames,
            "frame_stride": self.frame_stride,
            "source_fps": round(float(self.source_fps), 2),
            "processing_fps": round(float(self.processing_fps), 2),
            "mean_frame_latency_ms": round(float(self.mean_frame_latency_ms), 2),
            "mean_obj_det_ms": round(float(self.mean_obj_det_ms), 2),
            "mean_plate_det_ms": round(float(self.mean_plate_det_ms), 2),
            "mean_ocr_ms": round(float(self.mean_ocr_ms), 2),
            "total_elapsed_sec": round(float(self.total_elapsed_sec), 2),
            "unique_track_ids": self.unique_track_ids,
            "class_track_counts": self.class_track_counts,
            "recognized_plates": {str(k): v for k, v in self.recognized_plates.items()},
            "total_ocr_calls": self.total_ocr_calls,
            "ocr_calls_saved_by_cache": self.ocr_calls_saved_by_cache,
        }


def _open_video_writer(output_path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    """Open VideoWriter preferring browser-playable H.264 codecs without noisy OpenH264 errors."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = []
    if sys.platform.startswith("win"):
        # Windows Media Foundation produces true H.264 ('h264') MP4 natively playable in browsers
        candidates.extend([(cv2.CAP_MSMF, "H264"), (cv2.CAP_MSMF, "avc1")])
    candidates.extend([(cv2.CAP_FFMPEG, "avc1"), (cv2.CAP_FFMPEG, "H264"), (cv2.CAP_FFMPEG, "mp4v")])

    for api, codec in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), api, fourcc, fps, size)
        if writer.isOpened():
            return writer
        writer.release()

    for codec in ("mp4v",):
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not initialize OpenCV VideoWriter for {output_path}")


class VideoProcessor:
    """Processes uploaded MP4/AVI/MOV videos through detection, tracking, and ANPR."""

    def __init__(self, pipeline) -> None:
        self._pipeline_ref = weakref.ref(pipeline) if pipeline is not None else None

    @property
    def pipeline(self):
        """Return parent AIVisionPipeline via non-owning weak reference."""
        if self._pipeline_ref is None:
            raise RuntimeError("VideoProcessor has no parent AIVisionPipeline.")
        pipe = self._pipeline_ref()
        if pipe is None:
            raise RuntimeError("Parent AIVisionPipeline has been garbage-collected.")
        if getattr(pipe, "is_closed", False):
            raise RuntimeError("Parent AIVisionPipeline has been closed.")
        return pipe

    @staticmethod
    def validate_video_path(path: Union[str, Path]) -> Path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Video file not found: {p}")
        if p.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise ValueError(
                f"Unsupported video extension '{p.suffix}'. Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
            )
        return p

    def process(
        self,
        video_path: Union[str, Path],
        output_video_path: Union[str, Path],
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        save_json_path: Optional[Union[str, Path]] = None,
    ) -> VideoProcessingResult:
        """Process a video frame-by-frame, maintain tracking IDs, and write annotated MP4."""
        in_path = self.validate_video_path(video_path)
        out_path = Path(output_video_path)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {in_path}")

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_fps = max(1.0, src_fps / max(1, frame_stride))
        writer = _open_video_writer(out_path, out_fps, (width, height))

        self.pipeline.reset_tracking()
        frame_latencies: List[float] = []
        obj_latencies: List[float] = []
        plate_latencies: List[float] = []
        ocr_latencies: List[float] = []
        track_classes: Dict[int, str] = {}
        ocr_calls_actual = 0
        ocr_cache_hits_actual = 0

        frame_idx = 0
        processed = 0
        skipped = 0
        t_start_all = time.perf_counter()

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_stride > 1 and (frame_idx % frame_stride != 0):
                    skipped += 1
                    frame_idx += 1
                    continue
                if max_frames is not None and processed >= max_frames:
                    break

                res = self.pipeline.process_frame(frame_bgr, frame_idx=frame_idx, track=True)
                frame_latencies.append(res.latency_ms)
                obj_latencies.append(res.obj_det_ms)
                plate_latencies.append(res.plate_det_ms)
                ocr_latencies.append(res.ocr_ms)
                ocr_calls_actual += res.ocr_calls_made
                ocr_cache_hits_actual += int(res.ocr_cache_hits)

                for obj in res.objects:
                    if obj.track_id is not None:
                        track_classes[obj.track_id] = obj.class_name

                annotated = draw_frame_annotations(
                    frame_bgr,
                    objects=res.objects,
                    plate_records=res.plates,
                    fps=res.fps,
                    show_plate_inset=False,
                )
                writer.write(annotated)
                processed += 1
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        total_elapsed = max(1e-6, time.perf_counter() - t_start_all)
        mean_lat = float(np.mean(frame_latencies)) if frame_latencies else 0.0
        proc_fps = processed / total_elapsed if processed > 0 else 0.0

        class_counts = dict(Counter(track_classes.values()))
        tracker_summary = self.pipeline.tracker.get_summary()
        saved_calls = ocr_cache_hits_actual

        result = VideoProcessingResult(
            input_video=str(in_path),
            output_video=str(out_path),
            total_frames=total_frames if total_frames > 0 else frame_idx,
            processed_frames=processed,
            source_fps=src_fps,
            processing_fps=proc_fps,
            mean_frame_latency_ms=mean_lat,
            total_elapsed_sec=total_elapsed,
            unique_track_ids=tracker_summary["unique_track_ids"],
            class_track_counts=class_counts,
            recognized_plates=tracker_summary["recognized_vehicle_plates"],
            total_ocr_calls=ocr_calls_actual,
            ocr_calls_saved_by_cache=saved_calls,
            frame_stride=max(1, int(frame_stride)),
            skipped_frames=skipped,
            mean_obj_det_ms=float(np.mean(obj_latencies)) if obj_latencies else 0.0,
            mean_plate_det_ms=float(np.mean(plate_latencies)) if plate_latencies else 0.0,
            mean_ocr_ms=float(np.mean(ocr_latencies)) if ocr_latencies else 0.0,
        )

        if save_json_path is not None:
            jp = Path(save_json_path)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

        return result
