"""Background async video processing job manager with cancellation, retry, and restart recovery."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import torch

from src.image_processor import draw_frame_annotations
from src.object_detector import classify_detection_bucket
from src.video_processor import _open_video_writer

from .auth import AuthUser
from .db import DatabaseManager
from .storage import StorageManager


class VideoJobManager:
    """Executes uploaded video detection/tracking/ANPR jobs asynchronously on the active GPU/CPU pipeline."""

    def __init__(
        self,
        db: DatabaseManager,
        storage: StorageManager,
        pipeline_provider: Callable[[Dict[str, Any]], Any],
        infer_lock: threading.RLock,
        event_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.db = db
        self.storage = storage
        self.pipeline_provider = pipeline_provider
        self._infer_lock = infer_lock
        self._event_callback = event_callback
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="visionguard-video-job")
        self._shutdown = False
        self.db.mark_interrupted_jobs_on_startup()

    def _emit(self, user_id: str, job_row: Dict[str, Any]) -> None:
        if self._event_callback is not None:
            try:
                self._event_callback(user_id, job_row)
            except Exception:
                pass

    def serialize_job(self, job_row: Dict[str, Any], user_id: str) -> Dict[str, Any]:
        out = dict(job_row)
        out["cancel_requested"] = bool(out.get("cancel_requested"))
        summary = out.get("summary_json")
        if isinstance(summary, str) and summary.strip():
            try:
                out["summary"] = json.loads(summary)
            except Exception:
                out["summary"] = None
        else:
            out["summary"] = None
        out.pop("summary_json", None)

        out["output_download_url"] = None
        out_mid = out.get("output_media_id")
        if out_mid:
            m = self.db.get_media_object(str(out_mid))
            if m and m.get("user_id") == out.get("user_id"):
                out["output_download_url"] = self.storage.get_signed_download_url(user_id, str(m["object_key"]))
        return out

    def enqueue(
        self,
        user: AuthUser,
        input_media_id: str,
        total_frames: int,
        settings_snapshot: Dict[str, Any],
        stride: int = 1,
        max_frames: int = 120,
    ) -> Dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:14]}"
        row = self.db.create_video_job(
            job_id=job_id,
            user_id=user.user_id,
            input_media_id=input_media_id,
            object_model=str(settings_snapshot.get("object_model", "auto")),
            processing_mode=str(settings_snapshot.get("processing_mode", "balanced")),
            tracker_type=str(settings_snapshot.get("tracker_type", "bytetrack")),
            stride=max(1, int(stride)),
            max_frames=max(1, int(max_frames)),
            total_frames=max(0, int(total_frames)),
        )
        self._executor.submit(self._run_job, job_id, dict(settings_snapshot))
        return self.serialize_job(row, user.user_id)

    def retry_job(self, job_id: str, user: AuthUser, settings_snapshot: Dict[str, Any]) -> Dict[str, Any]:
        row = self.db.get_video_job(job_id)
        if not row:
            raise FileNotFoundError(f"Job '{job_id}' not found.")
        if row["user_id"] != user.user_id and user.role != "admin":
            raise PermissionError("You do not have access to this job.")
        if row["status"] in ("queued", "running"):
            return self.serialize_job(row, user.user_id)
        updated = self.db.update_video_job(
            job_id,
            status="queued",
            progress_pct=0.0,
            processed_frames=0,
            cancel_requested=0,
            error_message=None,
        )
        self._executor.submit(self._run_job, job_id, dict(settings_snapshot))
        return self.serialize_job(updated or row, user.user_id)

    def cancel_job(self, job_id: str, user: AuthUser) -> Dict[str, Any]:
        row = self.db.get_video_job(job_id)
        if not row:
            raise FileNotFoundError(f"Job '{job_id}' not found.")
        if row["user_id"] != user.user_id and user.role != "admin":
            raise PermissionError("You do not have access to this job.")
        if row["status"] in ("completed", "failed", "canceled"):
            return self.serialize_job(row, user.user_id)
        if row["status"] in ("queued", "interrupted"):
            updated = self.db.update_video_job(job_id, status="canceled", cancel_requested=1, error_message="Canceled by user")
            return self.serialize_job(updated or row, user.user_id)
        updated = self.db.update_video_job(job_id, cancel_requested=1)
        return self.serialize_job(updated or row, user.user_id)

    def _run_job(self, job_id: str, settings_snapshot: Dict[str, Any]) -> None:
        if self._shutdown:
            return
        job = self.db.get_video_job(job_id)
        if not job or bool(job.get("cancel_requested")):
            self.db.update_video_job(job_id, status="canceled", error_message="Canceled before start")
            return

        user_id = str(job["user_id"])
        input_media = self.db.get_media_object(str(job.get("input_media_id") or ""))
        if not input_media:
            self.db.update_video_job(job_id, status="failed", error_message="Input media object not found")
            return

        self.db.update_video_job(job_id, status="running", processed_frames=0, progress_pct=1.0)
        try:
            with tempfile.TemporaryDirectory(prefix=f"vg_{job_id}_") as td:
                tmp_dir = Path(td)
                in_path = self.storage.materialize_to_temp(
                    str(input_media["object_key"]),
                    tmp_dir / Path(str(input_media["original_filename"])).name,
                )
                cap = cv2.VideoCapture(str(in_path))
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open video '{input_media['original_filename']}' cleanly.")

                try:
                    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
                    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
                    if src_fps <= 1.0 or src_fps > 120.0:
                        src_fps = 15.0
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    stride = max(1, int(job.get("stride", 1)))
                    max_frames = max(1, int(job.get("max_frames", 120)))
                    max_dim = 1280 if torch.cuda.is_available() else 960
                    if max(raw_w, raw_h) > max_dim:
                        sc = max_dim / float(max(raw_w, raw_h))
                        w = max(2, int(round(raw_w * sc)) // 2 * 2)
                        h = max(2, int(round(raw_h * sc)) // 2 * 2)
                    else:
                        w, h = raw_w, raw_h

                    out_mp4 = tmp_dir / f"{job_id}_annotated.mp4"
                    writer = _open_video_writer(out_mp4, max(1.0, src_fps / stride), (w, h))

                    with self._infer_lock:
                        pipe = self.pipeline_provider(settings_snapshot)
                        pipe.reset_tracking()
                        sys_info = pipe.get_system_info()
                        dev_label = f"{sys_info.get('active_backend')} ({sys_info.get('object_detector_device')})"

                    expected_proc = max(1, min(max_frames, max(1, (total_frames + stride - 1) // stride)) if total_frames > 0 else max_frames)
                    frame_idx = 0
                    processed = 0
                    unique_tracks = set()
                    plates_seen: Dict[str, Dict[str, Any]] = {}
                    t_start = time.perf_counter()

                    try:
                        while True:
                            cur_row = self.db.get_video_job(job_id)
                            if cur_row and bool(cur_row.get("cancel_requested")):
                                self.db.update_video_job(job_id, status="canceled", error_message="Canceled by user")
                                return
                            ok, frame_bgr = cap.read()
                            if not ok:
                                break
                            if stride > 1 and (frame_idx % stride != 0):
                                frame_idx += 1
                                continue
                            if processed >= max_frames:
                                break
                            if frame_bgr.shape[1] != w or frame_bgr.shape[0] != h:
                                frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)

                            with self._infer_lock:
                                res = pipe.process_frame(frame_bgr, frame_idx=frame_idx, track=True)

                            for o in res.objects:
                                if o.track_id is not None:
                                    unique_tracks.add(o.track_id)
                            det_dicts = [
                                {
                                    "class_name": classify_detection_bucket(o.class_name, o.class_id, o.taxonomy),
                                    "confidence": round(float(o.confidence), 4),
                                    "track_id": o.track_id,
                                    "bbox_xyxy": [round(float(v), 2) for v in o.bbox_xyxy],
                                }
                                for o in res.objects
                            ]
                            if det_dicts:
                                self.db.insert_detection_events(
                                    user_id=user_id,
                                    source_name=str(input_media["original_filename"]),
                                    frame_idx=frame_idx,
                                    objects=det_dicts,
                                    job_id=job_id,
                                )
                            plt_dicts = []
                            for p in res.plates:
                                if p.ocr.text:
                                    plates_seen[p.ocr.text] = {
                                        "plate_text": p.ocr.text,
                                        "recognition_status": p.ocr.recognition_status,
                                        "ocr_confidence": round(float(p.ocr.confidence), 4),
                                        "det_confidence": round(float(p.plate.confidence), 4),
                                        "vehicle_track_id": p.plate.vehicle_track_id,
                                    }
                                    plt_dicts.append(plates_seen[p.ocr.text])
                            if plt_dicts:
                                self.db.insert_plate_records(
                                    user_id=user_id,
                                    source_name=str(input_media["original_filename"]),
                                    plates=plt_dicts,
                                    job_id=job_id,
                                )

                            annotated = draw_frame_annotations(
                                frame_bgr,
                                objects=res.objects,
                                plate_records=res.plates,
                                fps=res.fps,
                                show_plate_inset=False,
                                show_banner=False,
                            )
                            writer.write(annotated)
                            processed += 1
                            pct = min(99.0, round((processed / float(expected_proc)) * 100.0, 1))
                            updated = self.db.update_video_job(
                                job_id,
                                processed_frames=processed,
                                progress_pct=pct,
                                device_used=dev_label,
                            )
                            if updated:
                                self._emit(user_id, self.serialize_job(updated, user_id))
                            frame_idx += 1
                    finally:
                        writer.release()
                finally:
                    cap.release()

                stored_out = self.storage.put_file(
                    user_id=user_id,
                    category="recordings",
                    src_path=out_mp4,
                    filename=f"{job_id}_{Path(str(input_media['original_filename'])).stem}_annotated.mp4",
                    content_type="video/mp4",
                )
                out_mid = f"med_{uuid.uuid4().hex[:14]}"
                self.db.create_media_object(
                    media_id=out_mid,
                    user_id=user_id,
                    kind="annotated_video",
                    storage_backend=stored_out["storage_backend"],
                    object_key=stored_out["object_key"],
                    original_filename=f"{job_id}_annotated.mp4",
                    content_type="video/mp4",
                    size_bytes=stored_out["size_bytes"],
                    total_frames=processed,
                    source_fps=src_fps,
                )
                elapsed = max(1e-3, time.perf_counter() - t_start)
                summary = {
                    "processed_frames": processed,
                    "unique_tracks": len(unique_tracks),
                    "recognized_plates": list(plates_seen.values()),
                    "processing_fps": round(processed / elapsed, 2),
                    "elapsed_sec": round(elapsed, 2),
                }
                done_row = self.db.update_video_job(
                    job_id,
                    status="completed",
                    output_media_id=out_mid,
                    processed_frames=processed,
                    progress_pct=100.0,
                    device_used=dev_label,
                    summary_json=summary,
                )
                if done_row:
                    self._emit(user_id, self.serialize_job(done_row, user_id))
        except Exception as exc:
            fail_row = self.db.update_video_job(job_id, status="failed", error_message=str(exc))
            if fail_row:
                self._emit(user_id, self.serialize_job(fail_row, user_id))

    def shutdown(self) -> None:
        self._shutdown = True
        self._executor.shutdown(wait=False, cancel_futures=True)
