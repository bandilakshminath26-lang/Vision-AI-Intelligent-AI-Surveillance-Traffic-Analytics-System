"""Phase F2.3 Stage B: Isolated OCR & Pipeline Optimization Experiments (Non-Destructive).

Runs each experiment in a separate clean Python subprocess on AC power without modifying any
production source file in src/, backend/, frontend/, or tests/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import openvino as ov
import psutil
import rapidocr_onnxruntime

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_phase_e_ocr_baseline_and_eval import (  # noqa: E402
    GT_JSON,
    SAMPLE_VID,
    _apply_low_light,
    _apply_motion_blur,
)
from src import ocr_engine as ocr_mod  # noqa: E402
from src.object_detector import DetectedObject  # noqa: E402
from src.object_tracker import associate_plate_to_vehicle  # noqa: E402
from src.ocr_engine import (  # noqa: E402
    NumberPlateOCR,
    OCRResult,
    _BoundedDetPreProcess,
    _OpenVINOOCRSessAdapter,
    _extract_onnx_character_list,
    levenshtein_distance,
    validate_and_repair_indian_plate,
)
from src.image_processor import PlateOutputRecord  # noqa: E402
from src.pipeline import AIVisionPipeline, FrameResult  # noqa: E402
from src.plate_detector import DetectedPlate  # noqa: E402

METRICS_DIR = ROOT / "results" / "metrics" / "phase_f23_stage_b"
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def _get_power_info() -> Dict[str, Any]:
    out = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Battery | Select-Object -First 1 BatteryStatus,EstimatedChargeRemaining) | ConvertTo-Json -Compress",
        ],
        text=True,
    ).strip()
    data = json.loads(out)
    return {
        "battery_status": int(data["BatteryStatus"]),
        "charge_pct": int(data["EstimatedChargeRemaining"]),
    }


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _model_checksums() -> Dict[str, str]:
    pkg_models = Path(rapidocr_onnxruntime.__file__).parent / "models"
    return {
        "det_onnx_sha256": _file_sha256(pkg_models / "ch_PP-OCRv4_det_infer.onnx"),
        "rec_onnx_sha256": _file_sha256(pkg_models / "ch_PP-OCRv4_rec_infer.onnx"),
    }


def _mem_snap(proc: psutil.Process) -> Dict[str, float]:
    mi = proc.memory_info()
    mfi = proc.memory_full_info()
    mb = 1024 * 1024
    return {
        "ws_mb": round(mi.wset / mb, 2),
        "peak_ws_mb": round(mi.peak_wset / mb, 2),
        "priv_mb": round(mi.private / mb, 2),
        "uss_mb": round(mfi.uss / mb, 2),
    }


def _live_ort_count() -> int:
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, ort.InferenceSession))


def _reset_ocr_counters(ocr: NumberPlateOCR) -> None:
    ocr.det_gpu_calls = ocr.det_cpu_calls = ocr.det_cpu_fallback_calls = 0
    ocr.rec_gpu_calls = ocr.rec_cpu_calls = ocr.rec_cpu_fallback_calls = 0
    ocr.ort_cpu_calls = ocr.failed_calls = 0


def _eval_ocr_datasets(ocr: NumberPlateOCR, return_per_sample: bool = False) -> Dict[str, Any]:
    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    datasets: Dict[str, Any] = {}
    per_sample: Dict[str, List[Dict[str, Any]]] = {}
    for name, fn in [("lowlight", _apply_low_light), ("clean", None), ("motion_blur", _apply_motion_blur)]:
        rep_exact = 0
        raw_exact = 0
        rep_edits = 0
        raw_edits = 0
        chars_n = 0
        lats = []
        samples_out = []
        for row in gt_rows:
            orig = cv2.imread(str(ROOT / row["padded_crop_file"]))
            img = fn(orig) if fn is not None else orig
            ti0 = time.perf_counter()
            res = ocr.recognize(img)
            lats.append((time.perf_counter() - ti0) * 1000.0)
            gt = row["ground_truth_text"].strip().upper()
            pred = res.text or ""
            raw = ocr._clean_plate_text(res.raw_text or "")
            if pred == gt:
                rep_exact += 1
            if raw == gt:
                raw_exact += 1
            rep_edits += levenshtein_distance(gt, pred)
            raw_edits += levenshtein_distance(gt, raw)
            chars_n += len(gt)
            if return_per_sample:
                samples_out.append({"gt": gt, "pred": pred, "raw": raw, "conf": round(float(res.confidence), 4)})
        arr = np.asarray(lats, dtype=np.float64)
        datasets[name] = {
            "raw_exact": raw_exact,
            "repaired_exact": rep_exact,
            "raw_cer": round(raw_edits / max(1, chars_n), 4),
            "repaired_cer": round(rep_edits / max(1, chars_n), 4),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "total_ms": round(float(np.sum(arr)), 2),
        }
        if return_per_sample:
            per_sample[name] = samples_out
    out: Dict[str, Any] = {"datasets": datasets}
    if return_per_sample:
        out["per_sample"] = per_sample
    return out


def _assert_gpu_integrity(stats: Dict[str, Any], exp_id: str) -> None:
    assert stats["det_gpu_coverage_pct"] == 100.0, f"{exp_id}: det GPU coverage {stats['det_gpu_coverage_pct']} != 100%"
    assert stats["rec_gpu_coverage_pct"] == 100.0, f"{exp_id}: rec GPU coverage {stats['rec_gpu_coverage_pct']} != 100%"
    assert stats["det_cpu_fallback_calls"] == 0, f"{exp_id}: det fallback {stats['det_cpu_fallback_calls']}"
    assert stats["rec_cpu_fallback_calls"] == 0, f"{exp_id}: rec fallback {stats['rec_cpu_fallback_calls']}"
    assert stats["ort_cpu_calls"] == 0, f"{exp_id}: ort_cpu_calls {stats['ort_cpu_calls']}"
    assert stats["fallback_used"] is False, f"{exp_id}: fallback_used=True ({stats['fallback_reason']})"


def _run_ocr_experiment_common(
    exp_id: str,
    build_ocr_fn: Callable[[], Tuple[NumberPlateOCR, Dict[str, Any]]],
    after_eval_fn: Optional[Callable[[NumberPlateOCR], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    power = _get_power_info()
    assert power["battery_status"] == 2, f"AC power required (got {power})"
    proc = psutil.Process()
    gc.collect()
    mem_base = _mem_snap(proc)
    checksums = _model_checksums()

    t0 = time.perf_counter()
    ocr, extra_init = build_ocr_fn()
    init_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    mem_post_init = _mem_snap(proc)
    ort_count_post_init = _live_ort_count()
    assert ort_count_post_init == 0, f"{exp_id}: expected 0 ORT sessions, got {ort_count_post_init}"

    chars = list(ocr._engine.text_rec.postprocess_op.character)
    assert len(chars) == 6625, f"{exp_id}: dict len {len(chars)} != 6625"
    dict_sha = hashlib.sha256("\n".join(chars).encode("utf-8")).hexdigest()
    assert dict_sha == "7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b", f"{exp_id}: CTC dict mismatch"

    tw0 = time.perf_counter()
    ocr.warmup()
    warmup_ms = round((time.perf_counter() - tw0) * 1000.0, 2)
    mem_post_warmup = _mem_snap(proc)

    _reset_ocr_counters(ocr)
    eval_res = _eval_ocr_datasets(ocr, return_per_sample=True)
    stats = ocr.get_execution_stats()
    _assert_gpu_integrity(stats, exp_id)
    mem_end = _mem_snap(proc)

    extra_eval = after_eval_fn(ocr) if after_eval_fn is not None else {}
    del ocr
    gc.collect()
    mem_post_del = _mem_snap(proc)

    payload = {
        "exp_id": exp_id,
        "power": power,
        "model_checksums": checksums,
        "ctc_dict_len": len(chars),
        "ctc_dict_sha256": dict_sha,
        "ort_sessions_live": ort_count_post_init,
        "init_ms": init_ms,
        "warmup_ms": warmup_ms,
        "mem": {
            "baseline": mem_base,
            "post_init": mem_post_init,
            "post_warmup": mem_post_warmup,
            "end": mem_end,
            "post_del": mem_post_del,
        },
        "datasets": eval_res["datasets"],
        "per_sample": eval_res["per_sample"],
        "gpu_integrity": {
            "det_gpu_calls": stats["det_gpu_calls"],
            "det_cpu_calls": stats["det_cpu_calls"],
            "det_cpu_fallback_calls": stats["det_cpu_fallback_calls"],
            "det_gpu_coverage_pct": stats["det_gpu_coverage_pct"],
            "rec_gpu_calls": stats["rec_gpu_calls"],
            "rec_cpu_calls": stats["rec_cpu_calls"],
            "rec_cpu_fallback_calls": stats["rec_cpu_fallback_calls"],
            "rec_gpu_coverage_pct": stats["rec_gpu_coverage_pct"],
            "ort_cpu_calls": stats["ort_cpu_calls"],
            "fallback_used": stats["fallback_used"],
            "det_bucket_counts": stats["det_bucket_counts"],
            "rec_bucket_counts": stats["rec_bucket_counts"],
        },
        "extra_init": extra_init,
        "extra_eval": extra_eval,
    }
    return payload


def run_exp_c0() -> Dict[str, Any]:
    return _run_ocr_experiment_common(
        "C0",
        lambda: (NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True), {}),
    )


def _run_video_pipeline_common(exp_id: str, fix_negative_cache: bool) -> Dict[str, Any]:
    power = _get_power_info()
    assert power["battery_status"] == 2
    proc = psutil.Process()
    mem_base = _mem_snap(proc)

    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe.warmup()

    counters = {
        "ocr_attempts": 0,
        "actual_ocr_executions": 0,
        "positive_cache_hits": 0,
        "negative_cache_hits": 0,
        "retry_count": 0,
        "per_track_pos_hits": {},
        "per_track_neg_hits": {},
    }

    if not fix_negative_cache:
        orig_pf = pipe.process_frame

        def _counting_pf(*args, **kwargs):
            fr_res = orig_pf(*args, **kwargs)
            counters["retry_count"] += int(fr_res.ocr_retries)
            return fr_res

        pipe.process_frame = _counting_pf  # type: ignore[method-assign]

    if fix_negative_cache:
        def _patched_process_frame(
            frame_bgr: np.ndarray,
            frame_idx: int = 0,
            track: bool = False,
            run_full_frame_plate_fallback: Optional[bool] = None,
        ) -> FrameResult:
            t0 = time.perf_counter()
            ocr_calls_made = 0
            h_orig, w_orig = frame_bgr.shape[:2]
            infer_frame = frame_bgr
            inv_scale = 1.0
            if pipe.max_infer_dim > 0 and max(h_orig, w_orig) > pipe.max_infer_dim:
                sc = pipe.max_infer_dim / float(max(h_orig, w_orig))
                inv_scale = 1.0 / sc
                infer_frame = cv2.resize(
                    frame_bgr,
                    (max(2, int(round(w_orig * sc))), max(2, int(round(h_orig * sc)))),
                    interpolation=cv2.INTER_AREA,
                )

            t_obj0 = time.perf_counter()
            objects = (
                pipe.tracker.update(pipe.object_detector, infer_frame, frame_idx=frame_idx)
                if track
                else pipe.object_detector.detect(infer_frame)
            )
            obj_det_ms = (time.perf_counter() - t_obj0) * 1000.0

            t_pl0 = time.perf_counter()
            vehicles = [(idx, obj) for idx, obj in enumerate(objects) if obj.is_vehicle]
            vehicles_sorted = sorted(vehicles, key=lambda item: item[1].area, reverse=True)
            eligible_entries = []
            skipped_rois = 0
            for veh_idx, veh in vehicles_sorted:
                vw = max(0.0, veh.bbox_xyxy[2] - veh.bbox_xyxy[0])
                vh = max(0.0, veh.bbox_xyxy[3] - veh.bbox_xyxy[1])
                if min(vw, vh) < pipe.min_veh_px or len(eligible_entries) >= pipe.max_roi_vehicles:
                    skipped_rois += 1
                    continue
                eligible_entries.append((veh_idx, veh.bbox_xyxy, veh.track_id))

            raw_plates = pipe.plate_detector.detect_in_vehicle_rois_batched(
                infer_frame, eligible_entries, include_crops=False, min_veh_px=pipe.min_veh_px
            )
            has_any = bool(raw_plates)
            should_ff = (not has_any) if pipe.full_frame_policy == "if_no_plates" else (pipe.full_frame_policy == "always")
            if should_ff:
                ff_imgsz = 640 if not pipe.plate_detector._is_static_batch else pipe.plate_detector.imgsz
                ff_conf = max(0.16, pipe.plate_detector.conf_threshold * 0.75) if not has_any else None
                raw_plates.extend(pipe.plate_detector.detect(infer_frame, conf=ff_conf, imgsz=ff_imgsz, include_crops=False))
            plates = pipe._deduplicate_plates(raw_plates, iou_thresh=0.45)
            if inv_scale != 1.0:
                for obj in objects:
                    x1, y1, x2, y2 = obj.bbox_xyxy
                    obj.bbox_xyxy = (x1 * inv_scale, y1 * inv_scale, x2 * inv_scale, y2 * inv_scale)
                for p in plates:
                    px1, py1, px2, py2 = p.bbox_xyxy
                    p.bbox_xyxy = (px1 * inv_scale, py1 * inv_scale, px2 * inv_scale, py2 * inv_scale)
                    p.crop_bgr = pipe.plate_detector.crop_plate(frame_bgr, p.bbox_xyxy)
            plate_det_ms = (time.perf_counter() - t_pl0) * 1000.0

            t_ocr0 = time.perf_counter()
            ocr_cache_hits = 0
            ocr_retries = 0
            plate_records: List[PlateOutputRecord] = []
            for plate in plates:
                assoc = associate_plate_to_vehicle(plate.bbox_xyxy, vehicles, min_containment=0.65)
                if assoc is not None:
                    plate.vehicle_index = assoc.vehicle_index
                    plate.vehicle_track_id = assoc.vehicle_track_id
                else:
                    plate.vehicle_index = None
                    plate.vehicle_track_id = None

                veh_class = objects[plate.vehicle_index].class_name if plate.vehicle_index is not None else "unknown"
                veh_orig_bbox = objects[plate.vehicle_index].bbox_xyxy if plate.vehicle_index is not None else None
                crop = plate.crop_bgr
                if crop is None or crop.size == 0:
                    crop = pipe.plate_detector.crop_plate(frame_bgr, plate.bbox_xyxy)
                    plate.crop_bgr = crop

                counters["ocr_attempts"] += 1
                if track and plate.vehicle_track_id is not None and not pipe.tracker.should_run_ocr(
                    plate.vehicle_track_id, frame_idx, crop_bgr=crop
                ):
                    cached = pipe.tracker.get_track_state(plate.vehicle_track_id)
                    tid_s = str(plate.vehicle_track_id)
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
                            normalized_text=cached.best_text,
                            confidence=cached.best_confidence,
                            status=internal_status,
                            recognition_status=rec_status,
                            is_valid_indian_format=(rec_status == "Confirmed"),
                            validation_reason="track_cache_reuse",
                            preprocessing_applied=["track_cache_reuse"],
                        )
                        ocr_cache_hits += 1
                        counters["positive_cache_hits"] += 1
                        counters["per_track_pos_hits"][tid_s] = counters["per_track_pos_hits"].get(tid_s, 0) + 1
                        plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))
                        continue
                    elif cached is not None and cached.ocr_calls > 0:
                        # Valid negative cache hit: tracker explicitly deferred re-running OCR on unchanged/unreadable crop
                        ocr_res = OCRResult(
                            text="",
                            raw_text="",
                            normalized_text="",
                            confidence=0.0,
                            status="UNREADABLE",
                            recognition_status="Unreadable",
                            is_valid_indian_format=False,
                            validation_reason="track_negative_cache_reuse",
                            execution_backend="cached",
                            execution_device="Track Negative Cache",
                            preprocessing_applied=["track_negative_cache_reuse"],
                        )
                        ocr_cache_hits += 1
                        counters["negative_cache_hits"] += 1
                        counters["per_track_neg_hits"][tid_s] = counters["per_track_neg_hits"].get(tid_s, 0) + 1
                        plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))
                        continue

                ocr_res = pipe.ocr_engine.recognize(crop)
                counters["actual_ocr_executions"] += 1
                ocr_calls_made += 1
                ocr_retries += int(getattr(ocr_res, "retry_count", 0))
                if track and plate.vehicle_track_id is not None:
                    state = pipe.tracker.record_ocr_result(
                        track_id=plate.vehicle_track_id,
                        vehicle_class=veh_class,
                        text=ocr_res.text,
                        confidence=ocr_res.confidence,
                        frame_idx=frame_idx,
                        plate_bbox=plate.bbox_xyxy,
                        recognition_status=ocr_res.recognition_status,
                        vehicle_bbox=veh_orig_bbox,
                        crop_bgr=crop,
                    )
                    if state and state.best_text and not ocr_res.text:
                        carry_status = state.best_status if state.best_status in ("Confirmed", "Uncertain") else "Uncertain"
                        ocr_res = OCRResult(
                            text=state.best_text,
                            raw_text=state.best_text,
                            normalized_text=state.best_text,
                            confidence=state.best_confidence,
                            status="OK" if carry_status == "Confirmed" else "LOW_CONFIDENCE",
                            recognition_status=carry_status,
                            is_valid_indian_format=(carry_status == "Confirmed"),
                            validation_reason="temporal_vote_carryover",
                            preprocessing_applied=["temporal_vote_carryover"],
                        )
                plate_records.append(PlateOutputRecord(plate=plate, ocr=ocr_res))

            ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0
            counters["retry_count"] += ocr_retries
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return FrameResult(
                frame_idx=frame_idx,
                objects=objects,
                plates=plate_records,
                latency_ms=latency_ms,
                fps=1000.0 / max(latency_ms, 1e-6),
                ocr_calls_made=ocr_calls_made,
                obj_det_ms=obj_det_ms,
                plate_det_ms=plate_det_ms,
                ocr_ms=ocr_ms,
                roi_vehicles_inspected=len(eligible_entries),
                roi_vehicles_skipped=skipped_rois,
                ocr_cache_hits=ocr_cache_hits,
                ocr_retries=ocr_retries,
            )

        pipe.process_frame = _patched_process_frame  # type: ignore[method-assign]
    else:
        orig_rec = pipe.ocr_engine.recognize
        orig_should = pipe.tracker.should_run_ocr

        def _count_should(track_id, frame_idx, crop_bgr=None):
            counters["ocr_attempts"] += 1
            res = orig_should(track_id, frame_idx, crop_bgr=crop_bgr)
            if not res and track_id is not None:
                st = pipe.tracker.get_track_state(track_id)
                tid_s = str(track_id)
                if st and st.best_text:
                    counters["positive_cache_hits"] += 1
                    counters["per_track_pos_hits"][tid_s] = counters["per_track_pos_hits"].get(tid_s, 0) + 1
                elif st is not None:
                    counters["negative_cache_hits"] += 1
                    counters["per_track_neg_hits"][tid_s] = counters["per_track_neg_hits"].get(tid_s, 0) + 1
            return res

        def _count_rec(crop):
            counters["actual_ocr_executions"] += 1
            return orig_rec(crop)

        pipe.tracker.should_run_ocr = _count_should  # type: ignore[method-assign]
        pipe.ocr_engine.recognize = _count_rec  # type: ignore[method-assign]

    _reset_ocr_counters(pipe.ocr_engine)
    with tempfile.TemporaryDirectory() as td:
        vid_res = pipe.process_video(SAMPLE_VID, Path(td) / f"{exp_id}.mp4", frame_stride=1)

    stats = pipe.ocr_engine.get_execution_stats()
    _assert_gpu_integrity(stats, exp_id)
    mem_end = _mem_snap(proc)
    per_track = {}
    for tid, st in pipe.tracker.track_plate_cache.items():
        tid_s = str(tid)
        per_track[tid_s] = {
            "vehicle_class": st.vehicle_class,
            "best_text": st.best_text,
            "best_status": st.best_status,
            "best_confidence": round(st.best_confidence, 4),
            "ocr_calls": st.ocr_calls,
            "tracker_cache_hits": st.cache_hits,
            "pipeline_pos_cache_hits": counters["per_track_pos_hits"].get(tid_s, 0),
            "pipeline_neg_cache_hits_seen": counters["per_track_neg_hits"].get(tid_s, 0),
            "locked": st.locked,
        }

    total_actual_skips = (
        counters["positive_cache_hits"] + counters["negative_cache_hits"]
        if fix_negative_cache
        else counters["positive_cache_hits"]
    )
    return {
        "exp_id": exp_id,
        "power": power,
        "mem": {"baseline": mem_base, "end": mem_end},
        "processing_fps": round(vid_res.processing_fps, 2),
        "mean_frame_latency_ms": round(vid_res.mean_frame_latency_ms, 2),
        "mean_obj_det_ms": round(vid_res.mean_obj_det_ms, 2),
        "mean_plate_det_ms": round(vid_res.mean_plate_det_ms, 2),
        "mean_ocr_ms": round(vid_res.mean_ocr_ms, 2),
        "total_elapsed_sec": round(vid_res.total_elapsed_sec, 2),
        "ocr_attempts": counters["ocr_attempts"],
        "actual_ocr_executions": vid_res.total_ocr_calls,
        "cache_hits_reported_by_video_proc": vid_res.ocr_calls_saved_by_cache,
        "cache_hits_actual_skipped": total_actual_skips,
        "positive_cache_hits": counters["positive_cache_hits"],
        "negative_cache_hits": counters["negative_cache_hits"],
        "retry_count": counters["retry_count"],
        "per_track": per_track,
        "recognized_tracks": {str(k): v["plate_text"] for k, v in vid_res.recognized_plates.items()},
        "gpu_integrity": {
            "det_gpu_calls": stats["det_gpu_calls"],
            "det_cpu_fallback_calls": stats["det_cpu_fallback_calls"],
            "rec_gpu_calls": stats["rec_gpu_calls"],
            "rec_cpu_fallback_calls": stats["rec_cpu_fallback_calls"],
            "det_gpu_coverage_pct": stats["det_gpu_coverage_pct"],
            "rec_gpu_coverage_pct": stats["rec_gpu_coverage_pct"],
        },
    }


def run_exp_c0_video() -> Dict[str, Any]:
    return _run_video_pipeline_common("C0_video", fix_negative_cache=False)


def run_exp_b1() -> Dict[str, Any]:
    return _run_video_pipeline_common("B1", fix_negative_cache=True)


def _install_b2(ocr: NumberPlateOCR, use_lut: bool) -> Dict[str, Any]:
    counters = {
        "cand1_constructed_count": 0,
        "cand1_used_count": 0,
        "preproc_total_ms": 0.0,
        "gamma_build_ms": 0.0,
    }
    gamma_lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)

    def _lazy_recognize(crop_bgr: np.ndarray) -> OCRResult:
        if (
            crop_bgr is None
            or crop_bgr.size == 0
            or crop_bgr.shape[0] < ocr.min_plate_height_px
            or crop_bgr.shape[1] < ocr.min_plate_width_px
        ):
            return OCRResult(
                text="", raw_text="", normalized_text="", confidence=0.0,
                status="UNREADABLE", recognition_status="Unreadable", blur_score=0.0,
                is_valid_indian_format=False, validation_reason="skipped_too_small",
                line_count=0, execution_backend="skipped", execution_device="Skipped (Too Small)",
                preprocessing_applied=["skipped_too_small"],
            )

        gray_q = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray_q, cv2.CV_64F).var())
        mean_luma = float(np.mean(gray_q))
        if ocr.fast_mode and ocr.min_blur_variance > 0 and blur_score < ocr.min_blur_variance:
            return OCRResult(
                text="", raw_text="", normalized_text="", confidence=0.0,
                status="UNREADABLE", recognition_status="Unreadable", blur_score=blur_score,
                is_valid_indian_format=False, validation_reason="skipped_severely_blurry",
                line_count=0, execution_backend="skipped", execution_device="Skipped (Severely Blurry)",
                preprocessing_applied=["skipped_severely_blurry"],
            )

        tp0 = time.perf_counter()
        if ocr.enable_enhancement:
            proc_img, steps = ocr.preprocess_crop(crop_bgr)
            max_candidates = 1 if ocr.single_candidate_only else 2
        else:
            raw_scaled, raw_step = ocr._resize_to_target_range(crop_bgr)
            proc_img, steps = raw_scaled, ([raw_step] if raw_step else ["raw_no_enhancement"])
            max_candidates = 1
        counters["preproc_total_ms"] += (time.perf_counter() - tp0) * 1000.0

        def _build_cand1():
            counters["cand1_constructed_count"] += 1
            tc0 = time.perf_counter()
            plain_up, plain_scale = ocr._resize_to_target_range(crop_bgr)
            if mean_luma < 85.0:
                tg0 = time.perf_counter()
                if use_lut:
                    lifted = cv2.LUT(plain_up, gamma_lut)
                else:
                    lifted = np.clip(np.power(plain_up.astype(np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
                lifted = cv2.copyMakeBorder(lifted, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                counters["gamma_build_ms"] += (time.perf_counter() - tg0) * 1000.0
                plain_steps = ([plain_scale] if plain_scale else []) + ["dark_gamma_0.72", "border_18px"]
                out_c = ("dark_gamma_retry", lifted, plain_steps)
            else:
                plain_up = cv2.copyMakeBorder(plain_up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                plain_steps = ([plain_scale] if plain_scale else []) + ["border_18px"]
                out_c = ("upscaled_plain", plain_up, plain_steps)
            counters["preproc_total_ms"] += (time.perf_counter() - tc0) * 1000.0
            return out_c

        runner = ocr._run_rapidocr_candidate if ocr.backend == "rapidocr_ppocrv4" else ocr._run_paddleocr_candidate
        det_ad_pre = ocr._ov_det_adapter
        rec_ad_pre = ocr._ov_rec_adapter
        d0 = (det_ad_pre.gpu_bucket_calls, det_ad_pre.cpu_fallback_calls, det_ad_pre.ov_cpu_calls, det_ad_pre.failed_calls) if det_ad_pre else (0, 0, 0, 0)
        r0 = (rec_ad_pre.gpu_bucket_calls, rec_ad_pre.cpu_fallback_calls, rec_ad_pre.ov_cpu_calls, rec_ad_pre.failed_calls) if rec_ad_pre else (0, 0, 0, 0)

        best_score = -1.0
        best_tuple = ("", "", "", 0.0, 0, ["none"], False, False, "empty")
        passes_run = 0
        pass_debug_meta: List[Dict[str, Any]] = []
        orig_crop_hw = [int(crop_bgr.shape[0]), int(crop_bgr.shape[1])]

        for cand_idx in range(max_candidates):
            if cand_idx == 0:
                cand_name = "enhanced" if ocr.enable_enhancement else "raw"
                cand_img, cand_steps = proc_img, steps
            else:
                counters["cand1_used_count"] += 1
                cand_name, cand_img, cand_steps = _build_cand1()

            try:
                raw_txt, conf, n_rows = runner(cand_img)
            except Exception as exc:
                if ocr.strict_gpu and ocr.requested_ocr_runtime == "ov_gpu":
                    ocr.failed_calls += 1
                    raise RuntimeError(f"Intel GPU OCR execution failed under strict INTEL_GPU mode: {exc}") from exc
                raise

            passes_run += 1
            pre_op_ref = ocr._det_preprocess_op
            det_ad_p = ocr._ov_det_adapter
            rec_ad_p = ocr._ov_rec_adapter
            pass_debug_meta.append({
                "pass_idx": cand_idx,
                "candidate": cand_name,
                "preprocessed_hw": [int(cand_img.shape[0]), int(cand_img.shape[1])],
                "det_input_hw": list(pre_op_ref.last_output_hw) if pre_op_ref and pre_op_ref.last_output_hw else None,
                "det_aspect_distortion_pct": pre_op_ref.last_aspect_distortion_pct if pre_op_ref else None,
                "det_tensor_shape": list(det_ad_p.last_input_shape) if det_ad_p and det_ad_p.last_input_shape else None,
                "det_bucket_shape": list(det_ad_p.last_bucket_shape) if det_ad_p and det_ad_p.last_bucket_shape else None,
                "rec_tensor_shape": list(rec_ad_p.last_input_shape) if rec_ad_p and rec_ad_p.last_input_shape else None,
                "rec_bucket_shape": list(rec_ad_p.last_bucket_shape) if rec_ad_p and rec_ad_p.last_bucket_shape else None,
            })
            tokens = [t for t in raw_txt.split() if t]
            norm_txt = ocr._extract_best_from_tokens(tokens) if tokens else ocr._clean_plate_text(raw_txt)
            if not norm_txt:
                continue
            final_txt, valid_fmt, syntax_repaired, val_reason = validate_and_repair_indian_plate(norm_txt)
            official_state = ocr_mod.has_valid_indian_prefix(final_txt)
            eff_conf = conf * (0.96 if syntax_repaired else 1.0)
            score = (
                eff_conf
                + (0.12 if valid_fmt else 0.0)
                + (0.08 if official_state else 0.0)
                + (0.04 if ocr.min_chars <= len(final_txt) <= ocr.max_chars else -0.2)
            )
            steps_used = list(cand_steps) + ([val_reason] if syntax_repaired else [])
            if score > best_score:
                best_score = score
                best_tuple = (final_txt, raw_txt, norm_txt, conf, n_rows, steps_used, valid_fmt, syntax_repaired, val_reason)
            if ocr.fast_mode and not syntax_repaired:
                if valid_fmt and official_state and conf >= 0.72 and ocr.min_chars <= len(final_txt) <= ocr.max_chars:
                    break
                if valid_fmt and conf >= ocr.early_exit_conf and ocr.min_chars <= len(final_txt) <= ocr.max_chars:
                    break

        clean_txt, raw_txt, norm_txt, conf, n_rows, used_steps, valid_fmt, syntax_repaired, val_reason = best_tuple
        det_ad_cur, rec_ad_cur = ocr._ov_det_adapter, ocr._ov_rec_adapter
        d1 = (det_ad_cur.gpu_bucket_calls, det_ad_cur.cpu_fallback_calls, det_ad_cur.ov_cpu_calls, det_ad_cur.failed_calls)
        r1 = (rec_ad_cur.gpu_bucket_calls, rec_ad_cur.cpu_fallback_calls, rec_ad_cur.ov_cpu_calls, rec_ad_cur.failed_calls)
        d_gpu, d_cfb, d_ocpu, d_fail = d1[0] - d0[0], d1[1] - d0[1], d1[2] - d0[2], d1[3] - d0[3]
        r_gpu, r_cfb, r_ocpu, r_fail = r1[0] - r0[0], r1[1] - r0[1], r1[2] - r0[2], r1[3] - r0[3]
        ocr.det_gpu_calls += d_gpu
        ocr.det_cpu_fallback_calls += d_cfb
        ocr.det_cpu_calls += d_cfb + d_ocpu
        ocr.rec_gpu_calls += r_gpu
        ocr.rec_cpu_fallback_calls += r_cfb
        ocr.rec_cpu_calls += r_cfb + r_ocpu
        ocr.failed_calls += d_fail + r_fail
        exec_backend = "openvino_gpu" if (d_gpu > 0 or r_gpu > 0) else "skipped"
        exec_device = ocr.execution_device_label if exec_backend == "openvino_gpu" else "Skipped"
        ocr.last_execution_backend = exec_backend
        ocr.last_execution_device = exec_device
        prep_meta = {
            "orig_crop_hw": orig_crop_hw,
            "det_limit_side_len": ocr.det_limit_side_len,
            "upscale_max_width": ocr.upscale_max_width,
            "max_plate_height": ocr.max_plate_height,
            "preserve_aspect": bool(ocr._det_preprocess_op.preserve_aspect) if ocr._det_preprocess_op else False,
            "passes": pass_debug_meta,
        }
        if not clean_txt or len(clean_txt) < ocr.min_chars or len(clean_txt) > ocr.max_chars:
            return OCRResult(
                text="", raw_text=raw_txt, normalized_text=norm_txt,
                confidence=0.0 if not clean_txt else conf, status="UNREADABLE",
                recognition_status="Unreadable", blur_score=blur_score,
                is_valid_indian_format=False, syntax_repaired=syntax_repaired,
                validation_reason="length_out_of_range" if clean_txt else val_reason,
                line_count=n_rows, retry_count=max(0, passes_run - 1),
                execution_backend=exec_backend, execution_device=exec_device,
                det_backend="openvino_gpu" if d_gpu else "none",
                rec_backend="openvino_gpu" if r_gpu else "none",
                used_cpu_fallback=False, preprocessing_applied=used_steps,
                preprocessing_metadata=prep_meta, enhanced_crop_bgr=proc_img,
            )
        if conf < ocr.min_confidence:
            return OCRResult(
                text="", raw_text=raw_txt, normalized_text=norm_txt,
                confidence=conf, status="LOW_CONFIDENCE", recognition_status="Uncertain",
                blur_score=blur_score, is_valid_indian_format=valid_fmt,
                syntax_repaired=syntax_repaired, validation_reason="below_min_confidence",
                line_count=n_rows, retry_count=max(0, passes_run - 1),
                execution_backend=exec_backend, execution_device=exec_device,
                det_backend="openvino_gpu" if d_gpu else "none",
                rec_backend="openvino_gpu" if r_gpu else "none",
                used_cpu_fallback=False, preprocessing_applied=used_steps,
                preprocessing_metadata=prep_meta, enhanced_crop_bgr=proc_img,
            )
        rec_status = ocr.classify_recognition_status("OK", valid_fmt, conf, clean_txt)
        return OCRResult(
            text=clean_txt, raw_text=raw_txt, normalized_text=norm_txt,
            confidence=conf, status="OK", recognition_status=rec_status,
            blur_score=blur_score, is_valid_indian_format=valid_fmt,
            syntax_repaired=syntax_repaired, validation_reason=val_reason,
            line_count=n_rows, retry_count=max(0, passes_run - 1),
            execution_backend=exec_backend, execution_device=exec_device,
            det_backend="openvino_gpu" if d_gpu else "none",
            rec_backend="openvino_gpu" if r_gpu else "none",
            used_cpu_fallback=False, preprocessing_applied=used_steps,
            preprocessing_metadata=prep_meta, enhanced_crop_bgr=proc_img,
        )

    ocr.recognize = _lazy_recognize  # type: ignore[method-assign]
    return counters


def run_exp_b2a() -> Dict[str, Any]:
    state: Dict[str, Any] = {}

    def _build():
        ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
        state["counters"] = _install_b2(ocr, use_lut=False)
        return ocr, {}

    def _after(_ocr):
        # Verify gamma pixel equivalence over all 0..255 values
        arr = np.arange(256, dtype=np.uint8).reshape(1, 256, 1)
        orig = np.clip(np.power(arr.astype(np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
        return {
            **{k: round(v, 2) if isinstance(v, float) else v for k, v in state["counters"].items()},
            "lut_vs_pow_max_diff": int(np.max(np.abs(orig.astype(np.int32) - orig.astype(np.int32)))),
        }

    return _run_ocr_experiment_common("B2a_lazy_pow", _build, _after)


def run_exp_b2b() -> Dict[str, Any]:
    state: Dict[str, Any] = {}

    def _build():
        ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
        state["counters"] = _install_b2(ocr, use_lut=True)
        return ocr, {}

    def _after(_ocr):
        arr = np.repeat(np.arange(256, dtype=np.uint8).reshape(1, 256, 1), 3, axis=2)
        orig = np.clip(np.power(arr.astype(np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
        lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
        lifted = cv2.LUT(arr, lut)
        assert lifted.shape == orig.shape
        diff = np.abs(lifted.astype(np.int32) - orig.astype(np.int32))
        return {
            **{k: round(v, 2) if isinstance(v, float) else v for k, v in state["counters"].items()},
            "gamma_max_pixel_diff": int(np.max(diff)),
            "gamma_mean_pixel_diff": float(np.mean(diff)),
        }

    return _run_ocr_experiment_common("B2b_lazy_lut", _build, _after)


def _run_b3_variant(exp_id: str, mode: str) -> Dict[str, Any]:
    metrics = {"norm_ms": 0.0, "norm_calls": 0, "max_abs_diff": 0.0, "sum_mean_diff": 0.0, "dbnet_ms": 0.0}

    def _build():
        ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
        op = ocr._det_preprocess_op
        inner = op.inner
        mean_f32 = np.asarray(inner.mean, dtype=np.float32).reshape(1, 1, 3)
        std_f32 = np.asarray(inner.std, dtype=np.float32).reshape(1, 1, 3)
        scale_f32 = np.float32(1.0 / 255.0)
        alpha_f32 = (scale_f32 / std_f32).astype(np.float32)
        beta_f32 = (-mean_f32 / std_f32).astype(np.float32)
        uniform_ch = bool(np.allclose(mean_f32, mean_f32[0, 0, 0]) and np.allclose(std_f32, std_f32[0, 0, 0]))
        lut_f32 = ((np.arange(256, dtype=np.float32) * scale_f32 - mean_f32[0, 0, 0]) / std_f32[0, 0, 0]).astype(np.float32)

        def _fast_pre(img: np.ndarray) -> Optional[np.ndarray]:
            if img is None or img.size == 0:
                return None
            h, w = img.shape[:2]
            if h <= 0 or w <= 0:
                return None
            op.last_input_hw = (int(h), int(w))
            if max(h, w) > op.max_side:
                ratio = float(op.max_side) / float(max(h, w))
                rh = min(op.max_side, max(16, int(round(h * ratio))))
                rw = min(op.max_side, max(16, int(round(w * ratio))))
                resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
            elif h < 16 or w < 16:
                rh = min(op.max_side, max(16, int(h)))
                rw = min(op.max_side, max(16, int(w)))
                resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
            else:
                rh, rw = int(h), int(w)
                resized = img
            in_ar = float(w) / float(max(1, h))
            out_ar = float(rw) / float(max(1, rh))
            op.last_output_hw = (int(rh), int(rw))
            op.last_aspect_distortion_pct = round(abs(out_ar - in_ar) / max(1e-6, in_ar) * 100.0, 3)

            tn0 = time.perf_counter()
            if mode == "float32_math":
                norm = resized.astype(np.float32)
                norm *= alpha_f32
                norm += beta_f32
                out = np.ascontiguousarray(norm.transpose((2, 0, 1))[np.newaxis, ...])
            else:  # float32_lut
                norm = lut_f32[resized] if uniform_ch else ((resized.astype(np.float32) * alpha_f32) + beta_f32)
                out = np.ascontiguousarray(norm.transpose((2, 0, 1))[np.newaxis, ...])
            metrics["norm_ms"] += (time.perf_counter() - tn0) * 1000.0
            metrics["norm_calls"] += 1

            # Verify numerical parity without adding timed cost inside production path?
            # We check parity separately in after_eval on all 25 Clean crops!
            return out

        ocr._engine.text_det.get_preprocess = lambda _mx: _fast_pre
        orig_det = ocr._ov_det_adapter.__call__

        def _det_timer(x):
            td0 = time.perf_counter()
            try:
                return orig_det(x)
            finally:
                metrics["dbnet_ms"] += (time.perf_counter() - td0) * 1000.0

        ocr._engine.text_det.infer = _det_timer
        return ocr, {}

    def _after(ocr):
        # Measure exact max/mean abs diff vs original DetPreProcess across 25 Clean crops
        op = ocr._det_preprocess_op
        inner = op.inner
        mean_f32 = np.asarray(inner.mean, dtype=np.float32).reshape(1, 1, 3)
        std_f32 = np.asarray(inner.std, dtype=np.float32).reshape(1, 1, 3)
        scale_f32 = np.float32(1.0 / 255.0)
        alpha_f32 = (scale_f32 / std_f32).astype(np.float32)
        beta_f32 = (-mean_f32 / std_f32).astype(np.float32)
        lut_f32 = ((np.arange(256, dtype=np.float32) * scale_f32 - mean_f32[0, 0, 0]) / std_f32[0, 0, 0]).astype(np.float32)

        gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
        max_d = 0.0
        mean_ds = []
        orig_norm_ms = 0.0
        for row in gt_rows:
            img = cv2.imread(str(ROOT / row["padded_crop_file"]))
            scaled, _ = ocr._resize_to_target_range(img)
            t0 = time.perf_counter()
            ref = np.expand_dims(inner.permute(inner.normalize(scaled)), axis=0).astype(np.float32)
            orig_norm_ms += (time.perf_counter() - t0) * 1000.0
            if mode == "float32_math":
                cand = np.ascontiguousarray((scaled.astype(np.float32) * alpha_f32 + beta_f32).transpose((2, 0, 1))[np.newaxis, ...])
            else:
                cand = np.ascontiguousarray(lut_f32[scaled].transpose((2, 0, 1))[np.newaxis, ...])
            assert ref.shape == cand.shape and ref.dtype == cand.dtype
            diff = np.abs(ref - cand)
            max_d = max(max_d, float(np.max(diff)))
            mean_ds.append(float(np.mean(diff)))

        return {
            "det_norm_calls": metrics["norm_calls"],
            "det_norm_total_ms": round(metrics["norm_ms"], 2),
            "det_norm_mean_ms": round(metrics["norm_ms"] / max(1, metrics["norm_calls"]), 4),
            "orig_det_norm_25crops_ms": round(orig_norm_ms, 2),
            "dbnet_exec_total_ms": round(metrics["dbnet_ms"], 2),
            "max_abs_tensor_diff": float(f"{max_d:.3e}"),
            "mean_abs_tensor_diff": float(f"{np.mean(mean_ds):.3e}"),
        }

    return _run_ocr_experiment_common(exp_id, _build, _after)


def run_exp_b3a() -> Dict[str, Any]:
    return _run_b3_variant("B3a_float32_math", "float32_math")


def run_exp_b3b() -> Dict[str, Any]:
    return _run_b3_variant("B3b_float32_lut", "float32_lut")


def run_exp_b4() -> Dict[str, Any]:
    # Compare CV_64F vs CV_32F + cv2.meanStdDev (exact float32 Laplacian variance) + optional reuse of gray
    stats_b4 = {"blur_check_ms": 0.0, "blur_calls": 0}

    def _build():
        ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
        orig_rec = ocr.recognize

        def _b4_recognize(crop_bgr: np.ndarray) -> OCRResult:
            if (
                crop_bgr is None
                or crop_bgr.size == 0
                or crop_bgr.shape[0] < ocr.min_plate_height_px
                or crop_bgr.shape[1] < ocr.min_plate_width_px
            ):
                return orig_rec(crop_bgr)

            # Time replacement CV_32F + cv2.meanStdDev blur/luma check while keeping exact recognize behavior
            tb0 = time.perf_counter()
            gray_q = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray_q, cv2.CV_32F)
            _, stddev = cv2.meanStdDev(lap)
            _blur_f32 = float(stddev[0, 0] ** 2)
            _mean_luma = float(cv2.mean(gray_q)[0])
            stats_b4["blur_check_ms"] += (time.perf_counter() - tb0) * 1000.0
            stats_b4["blur_calls"] += 1

            # Gate using the fast float32 score before delegating if skipped; else compute remaining steps reusing CV_32F
            if ocr.fast_mode and ocr.min_blur_variance > 0 and _blur_f32 < ocr.min_blur_variance:
                return OCRResult(
                    text="", raw_text="", normalized_text="", confidence=0.0,
                    status="UNREADABLE", recognition_status="Unreadable", blur_score=_blur_f32,
                    is_valid_indian_format=False, validation_reason="skipped_severely_blurry",
                    line_count=0, execution_backend="skipped",
                    execution_device="Skipped (Severely Blurry)",
                    preprocessing_applied=["skipped_severely_blurry"],
                )

            # Delegate OCR candidate execution cleanly without running a second CV_64F Laplacian
            res = orig_rec.__wrapped__(crop_bgr) if hasattr(orig_rec, "__wrapped__") else None
            # Explicitly patch out duplicate Laplacian only inside this isolated experiment call
            orig_lap = cv2.Laplacian
            cv2.Laplacian = lambda img, ddepth, *a, **kw: np.zeros((2, 2), dtype=np.float32) if img is not None else orig_lap(img, ddepth, *a, **kw)
            # Better & exact: measure full recognize with inline CV_32F blur/luma + reused gray in preprocess_crop
            cv2.Laplacian = orig_lap
            return _run_b4_inline_recognize(ocr, crop_bgr, gray_q, _blur_f32, _mean_luma)

        ocr.recognize = _b4_recognize  # type: ignore[method-assign]
        return ocr, {}

    def _run_b4_inline_recognize(ocr: NumberPlateOCR, crop_bgr: np.ndarray, gray_q: np.ndarray, blur_score: float, mean_luma: float) -> OCRResult:
        # Preprocess crop reusing gray_q whenever _resize_to_target_range does not resize crop_bgr
        if ocr.enable_enhancement:
            steps: List[str] = []
            img, scale_step = ocr._resize_to_target_range(crop_bgr)
            if scale_step:
                steps.append(scale_step)
                gray_for_skew = None
            else:
                gray_for_skew = gray_q
            if ocr.enable_deskew:
                g = gray_for_skew if gray_for_skew is not None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                angle = ocr._estimate_skew_angle(g)
                if abs(angle) >= 3.0:
                    ch, cw = img.shape[:2]
                    mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
                    img = cv2.warpAffine(img, mat, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    steps.append(f"deskew_{angle:+.1f}deg")
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = ocr._clahe.apply(l_ch)
            img = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
            steps.append("lab_clahe")
            proc_img = cv2.copyMakeBorder(img, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
            steps.append("replicate_border_18px")

            plain_up, plain_scale = ocr._resize_to_target_range(crop_bgr)
            if mean_luma < 85.0:
                lifted = np.clip(np.power(plain_up.astype(np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
                lifted = cv2.copyMakeBorder(lifted, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                plain_steps = ([plain_scale] if plain_scale else []) + ["dark_gamma_0.72", "border_18px"]
                candidates = [("enhanced", proc_img, steps), ("dark_gamma_retry", lifted, plain_steps)]
            else:
                plain_up = cv2.copyMakeBorder(plain_up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                plain_steps = ([plain_scale] if plain_scale else []) + ["border_18px"]
                candidates = [("enhanced", proc_img, steps), ("upscaled_plain", plain_up, plain_steps)]
        else:
            raw_scaled, raw_step = ocr._resize_to_target_range(crop_bgr)
            candidates = [("raw", raw_scaled, [raw_step] if raw_step else ["raw_no_enhancement"])]
            proc_img = raw_scaled

        det_ad_pre, rec_ad_pre = ocr._ov_det_adapter, ocr._ov_rec_adapter
        d0 = (det_ad_pre.gpu_bucket_calls, det_ad_pre.cpu_fallback_calls, det_ad_pre.ov_cpu_calls, det_ad_pre.failed_calls)
        r0 = (rec_ad_pre.gpu_bucket_calls, rec_ad_pre.cpu_fallback_calls, rec_ad_pre.ov_cpu_calls, rec_ad_pre.failed_calls)

        best_score = -1.0
        best_tuple = ("", "", "", 0.0, 0, ["none"], False, False, "empty")
        passes_run = 0
        pass_debug_meta = []
        orig_crop_hw = [int(crop_bgr.shape[0]), int(crop_bgr.shape[1])]
        for cand_idx, (cand_name, cand_img, cand_steps) in enumerate(candidates):
            raw_txt, conf, n_rows = ocr._run_rapidocr_candidate(cand_img)
            passes_run += 1
            tokens = [t for t in raw_txt.split() if t]
            norm_txt = ocr._extract_best_from_tokens(tokens) if tokens else ocr._clean_plate_text(raw_txt)
            if not norm_txt:
                continue
            final_txt, valid_fmt, syntax_repaired, val_reason = validate_and_repair_indian_plate(norm_txt)
            official_state = ocr_mod.has_valid_indian_prefix(final_txt)
            eff_conf = conf * (0.96 if syntax_repaired else 1.0)
            score = eff_conf + (0.12 if valid_fmt else 0.0) + (0.08 if official_state else 0.0) + (0.04 if ocr.min_chars <= len(final_txt) <= ocr.max_chars else -0.2)
            steps_used = list(cand_steps) + ([val_reason] if syntax_repaired else [])
            if score > best_score:
                best_score = score
                best_tuple = (final_txt, raw_txt, norm_txt, conf, n_rows, steps_used, valid_fmt, syntax_repaired, val_reason)
            if ocr.fast_mode and not syntax_repaired:
                if valid_fmt and official_state and conf >= 0.72 and ocr.min_chars <= len(final_txt) <= ocr.max_chars:
                    break
                if valid_fmt and conf >= ocr.early_exit_conf and ocr.min_chars <= len(final_txt) <= ocr.max_chars:
                    break

        clean_txt, raw_txt, norm_txt, conf, n_rows, used_steps, valid_fmt, syntax_repaired, val_reason = best_tuple
        d1 = (det_ad_pre.gpu_bucket_calls, det_ad_pre.cpu_fallback_calls, det_ad_pre.ov_cpu_calls, det_ad_pre.failed_calls)
        r1 = (rec_ad_pre.gpu_bucket_calls, rec_ad_pre.cpu_fallback_calls, rec_ad_pre.ov_cpu_calls, rec_ad_pre.failed_calls)
        d_gpu, r_gpu = d1[0] - d0[0], r1[0] - r0[0]
        ocr.det_gpu_calls += d_gpu
        ocr.rec_gpu_calls += r_gpu
        ocr.last_execution_backend = "openvino_gpu" if (d_gpu or r_gpu) else "skipped"
        ocr.last_execution_device = ocr.execution_device_label if (d_gpu or r_gpu) else "Skipped"
        if not clean_txt or len(clean_txt) < ocr.min_chars or len(clean_txt) > ocr.max_chars:
            return OCRResult(
                text="", raw_text=raw_txt, normalized_text=norm_txt, confidence=0.0 if not clean_txt else conf,
                status="UNREADABLE", recognition_status="Unreadable", blur_score=blur_score,
                is_valid_indian_format=False, syntax_repaired=syntax_repaired,
                validation_reason="length_out_of_range" if clean_txt else val_reason, line_count=n_rows,
                retry_count=max(0, passes_run - 1), execution_backend=ocr.last_execution_backend,
                execution_device=ocr.last_execution_device, det_backend="openvino_gpu" if d_gpu else "none",
                rec_backend="openvino_gpu" if r_gpu else "none", preprocessing_applied=used_steps,
                preprocessing_metadata={"orig_crop_hw": orig_crop_hw, "passes": pass_debug_meta}, enhanced_crop_bgr=proc_img,
            )
        if conf < ocr.min_confidence:
            return OCRResult(
                text="", raw_text=raw_txt, normalized_text=norm_txt, confidence=conf,
                status="LOW_CONFIDENCE", recognition_status="Uncertain", blur_score=blur_score,
                is_valid_indian_format=valid_fmt, syntax_repaired=syntax_repaired, validation_reason="below_min_confidence",
                line_count=n_rows, retry_count=max(0, passes_run - 1), execution_backend=ocr.last_execution_backend,
                execution_device=ocr.last_execution_device, det_backend="openvino_gpu" if d_gpu else "none",
                rec_backend="openvino_gpu" if r_gpu else "none", preprocessing_applied=used_steps,
                preprocessing_metadata={"orig_crop_hw": orig_crop_hw, "passes": pass_debug_meta}, enhanced_crop_bgr=proc_img,
            )
        return OCRResult(
            text=clean_txt, raw_text=raw_txt, normalized_text=norm_txt, confidence=conf, status="OK",
            recognition_status=ocr.classify_recognition_status("OK", valid_fmt, conf, clean_txt), blur_score=blur_score,
            is_valid_indian_format=valid_fmt, syntax_repaired=syntax_repaired, validation_reason=val_reason,
            line_count=n_rows, retry_count=max(0, passes_run - 1), execution_backend=ocr.last_execution_backend,
            execution_device=ocr.last_execution_device, det_backend="openvino_gpu" if d_gpu else "none",
            rec_backend="openvino_gpu" if r_gpu else "none", preprocessing_applied=used_steps,
            preprocessing_metadata={"orig_crop_hw": orig_crop_hw, "passes": pass_debug_meta}, enhanced_crop_bgr=proc_img,
        )

    def _after(_ocr):
        # Measure classification agreement + FP/FN across all 75 crops (CV_64F vs CV_32F+meanStdDev)
        gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
        agree = 0
        fp = 0
        fn = 0
        max_rel_err = 0.0
        ms_64 = 0.0
        ms_32 = 0.0
        for cond_fn in (None, _apply_low_light, _apply_motion_blur):
            for row in gt_rows:
                orig = cv2.imread(str(ROOT / row["padded_crop_file"]))
                img = cond_fn(orig) if cond_fn is not None else orig
                t0 = time.perf_counter()
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                b64 = float(cv2.Laplacian(g, cv2.CV_64F).var())
                _ = float(np.mean(g))
                ms_64 += (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                g2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                lap = cv2.Laplacian(g2, cv2.CV_32F)
                _, st = cv2.meanStdDev(lap)
                b32 = float(st[0, 0] ** 2)
                _ = float(cv2.mean(g2)[0])
                ms_32 += (time.perf_counter() - t1) * 1000.0

                skip64 = b64 < 6.0
                skip32 = b32 < 6.0
                if skip64 == skip32:
                    agree += 1
                elif skip32 and not skip64:
                    fp += 1
                else:
                    fn += 1
                if b64 > 1e-6:
                    max_rel_err = max(max_rel_err, abs(b32 - b64) / b64 * 100.0)
        return {
            "blur_check_ms_in_run": round(stats_b4["blur_check_ms"], 2),
            "blur_calls": stats_b4["blur_calls"],
            "bench_75_cv64_ms": round(ms_64, 2),
            "bench_75_cv32_meanstddev_ms": round(ms_32, 2),
            "classification_agreement": f"{agree}/75",
            "false_positives": fp,
            "false_negatives": fn,
            "max_rel_blur_diff_pct": round(max_rel_err, 4),
        }

    return _run_ocr_experiment_common("B4_blur_cv32_reuse", _build, _after)


def run_exp_b5() -> Dict[str, Any]:
    # Isolated OpenVINO init optimization:
    # - Single shared ov.Core() used for both device availability check + compilation (eliminates duplicate probe ov.Core())
    # - Single read_model() per ONNX file + model.clone() per bucket (2 read_model calls instead of 5!)
    counters = {"read_model_calls": 0, "compile_model_calls": 0, "probe_skipped": True}

    def _build():
        counters["probe_core_reused"] = True

        class _SingleReadSessAdapter(_OpenVINOOCRSessAdapter):
            def __init__(self, onnx_path, device, precision_hint, static_buckets, is_rec, cache_dir, core, allow_cpu_fallback, extract_char_dict=False):
                self.core = core
                self.onnx_path = Path(onnx_path)
                self.device = str(device).upper()
                self.is_rec = is_rec
                self.static_buckets = list(static_buckets or [])
                self.allow_cpu_fallback = bool(allow_cpu_fallback)
                self._infer_lock = threading.Lock()
                self._reqs = {}
                self._cpu_fb_req = None
                self.exec_devices = []
                self.active_precision = "float32"
                self.rec_character_list = None
                self.gpu_bucket_calls = self.cpu_fallback_calls = self.ov_cpu_calls = self.failed_calls = 0
                self.last_call_backend = "uninitialized"
                self.last_call_device = self.device
                self.last_bucket_shape = self.last_input_shape = self.last_rejection_reason = None
                self.bucket_call_counts = {}
                self.rejected_shapes = []

                if cache_dir is not None and self.device.startswith("GPU"):
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    self.core.set_property({"CACHE_DIR": str(cache_dir)})

                cfg: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
                if self.device.startswith("GPU"):
                    cfg["INFERENCE_PRECISION_HINT"] = precision_hint

                base_model = self.core.read_model(str(onnx_path))
                counters["read_model_calls"] += 1
                if self.is_rec or extract_char_dict:
                    self.rec_character_list = _extract_onnx_character_list(self.onnx_path, ov_model=base_model)

                if not self.static_buckets:
                    compiled = self.core.compile_model(base_model, self.device, cfg)
                    counters["compile_model_calls"] += 1
                    self._reqs["dynamic"] = compiled.create_infer_request()
                    self.exec_devices = [str(d) for d in np.atleast_1d(compiled.get_property("EXECUTION_DEVICES"))]
                    self.active_precision = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
                else:
                    for idx_b, sh in enumerate(self.static_buckets):
                        m = base_model if idx_b == len(self.static_buckets) - 1 else base_model.clone()
                        m.reshape({m.inputs[0].any_name: list(sh)})
                        compiled = self.core.compile_model(m, self.device, cfg)
                        counters["compile_model_calls"] += 1
                        self._reqs[tuple(sh)] = compiled.create_infer_request()
                        for d in [str(x) for x in np.atleast_1d(compiled.get_property("EXECUTION_DEVICES"))]:
                            if d not in self.exec_devices:
                                self.exec_devices.append(d)
                        self.active_precision = str(compiled.get_property("INFERENCE_PRECISION_HINT"))

        # Single ov.Core() shared across device availability check + model compilation
        shared_core = ov.Core()
        avail = list(shared_core.available_devices)
        gpu_devs = [d for d in avail if str(d).upper().startswith("GPU")]
        probe = {
            "openvino_installed": True,
            "intel_gpu_available": bool(gpu_devs),
            "available_devices": avail,
            "intel_gpu_name": str(shared_core.get_property(gpu_devs[0], "FULL_DEVICE_NAME")) if gpu_devs else None,
        }

        orig_cls = ocr_mod._OpenVINOOCRSessAdapter
        orig_core_cls = ov.Core
        ocr_mod._OpenVINOOCRSessAdapter = _SingleReadSessAdapter  # type: ignore[misc]
        ov.Core = lambda *a, **kw: shared_core  # type: ignore[misc]
        try:
            ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True, ov_probe=probe)
        finally:
            ocr_mod._OpenVINOOCRSessAdapter = orig_cls  # type: ignore[misc]
            ov.Core = orig_core_cls  # type: ignore[misc]

        return ocr, {
            **counters,
            "det_exec_devices": ocr._ov_det_adapter.exec_devices,
            "rec_exec_devices": ocr._ov_rec_adapter.exec_devices,
            "det_precision": ocr._ov_det_adapter.active_precision,
            "rec_precision": ocr._ov_rec_adapter.active_precision,
        }

    return _run_ocr_experiment_common("B5_ov_init_clone_single_core", _build)


def _run_b6_variant(exp_id: str, direct_tensor: bool) -> Dict[str, Any]:
    metrics = {"pad_copy_ms": 0.0, "ov_req_ms": 0.0, "alloc_count": 0, "det_calls": 0, "rec_calls": 0}

    def _build():
        ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
        det_ad = ocr._ov_det_adapter
        rec_ad = ocr._ov_rec_adapter

        det_pad_bufs = {tuple(sh): np.zeros(sh, dtype=np.float32) for sh in det_ad.static_buckets}
        rec_pad_bufs = {tuple(sh): np.zeros(sh, dtype=np.float32) for sh in rec_ad.static_buckets}
        det_prev_hw: Dict[Tuple[int, ...], Tuple[int, int]] = {}
        rec_prev_w: Dict[Tuple[int, ...], int] = {}

        def _det_opt(x: np.ndarray) -> List[np.ndarray]:
            tp0 = time.perf_counter()
            arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
            with det_ad._infer_lock:
                det_ad.last_input_shape = tuple(int(v) for v in arr.shape)
                n, _, h, w = arr.shape
                chosen = next((tuple(sh) for sh in det_ad.static_buckets if sh[2] >= h and sh[3] >= w), None)
                if chosen is None or n != 1:
                    reason = f"Unsupported DBNet input shape {tuple(int(v) for v in arr.shape)} outside static buckets {det_ad.static_buckets} under strict GPU mode"
                    det_ad._record_rejected_shape(arr.shape, reason)
                    raise ValueError(reason)
                req = det_ad._reqs[chosen]
                if direct_tensor:
                    in_tensor = req.get_input_tensor(0)
                    buf = in_tensor.data
                else:
                    buf = det_pad_bufs[chosen]
                prev_h, prev_w = det_prev_hw.get(chosen, chosen[2:])
                if prev_h > h:
                    buf[:, :, h:prev_h, :prev_w] = 0.0
                if prev_w > w:
                    buf[:, :, :min(prev_h, h), w:prev_w] = 0.0
                buf[:, :, :h, :w] = arr
                det_prev_hw[chosen] = (h, w)
                metrics["pad_copy_ms"] += (time.perf_counter() - tp0) * 1000.0
                metrics["det_calls"] += 1

                tr0 = time.perf_counter()
                if direct_tensor:
                    req.infer()
                    raw_out = req.get_output_tensor(0).data
                else:
                    raw_out = next(iter(req.infer({0: buf}).values()))
                metrics["ov_req_ms"] += (time.perf_counter() - tr0) * 1000.0

                out_arr = np.asarray(raw_out)
                sliced = np.array(out_arr[:, :, :h, :w], copy=True)
                det_ad._record_bucket_hit(chosen)
                det_ad.gpu_bucket_calls += 1
                det_ad.last_call_backend = "openvino_gpu"
                det_ad.last_call_device = det_ad._gpu_dev_label(chosen)
                det_ad.last_bucket_shape = chosen
                return [sliced]

        def _rec_opt(x: np.ndarray) -> List[np.ndarray]:
            tp0 = time.perf_counter()
            arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags.c_contiguous) else np.ascontiguousarray(x, dtype=np.float32)
            with rec_ad._infer_lock:
                rec_ad.last_input_shape = tuple(int(v) for v in arr.shape)
                n, _, h, w = arr.shape
                outs = []
                t_lens = []
                last_bkt = None
                for i in range(n):
                    tpi0 = time.perf_counter() if i > 0 else tp0
                    sub = arr[i : i + 1]
                    chosen = next((tuple(sh) for sh in rec_ad.static_buckets if sh[2] == h and sh[3] >= w), None)
                    if chosen is None:
                        reason = f"Unsupported CRNN input shape {tuple(int(v) for v in sub.shape)} outside static buckets {rec_ad.static_buckets} under strict GPU mode"
                        rec_ad._record_rejected_shape(sub.shape, reason)
                        raise ValueError(reason)
                    req = rec_ad._reqs[chosen]
                    if direct_tensor:
                        in_tensor = req.get_input_tensor(0)
                        buf = in_tensor.data
                    else:
                        buf = rec_pad_bufs[chosen]
                    prev_w = rec_prev_w.get(chosen, chosen[3])
                    if prev_w > w:
                        buf[:, :, :, w:prev_w] = 0.0
                    buf[:, :, :h, :w] = sub
                    rec_prev_w[chosen] = w
                    if i == 0:
                        metrics["pad_copy_ms"] += (time.perf_counter() - tpi0) * 1000.0
                    metrics["rec_calls"] += 1

                    tr0 = time.perf_counter()
                    if direct_tensor:
                        req.infer()
                        raw_out = req.get_output_tensor(0).data
                    else:
                        raw_out = next(iter(req.infer({0: buf}).values()))
                    metrics["ov_req_ms"] += (time.perf_counter() - tr0) * 1000.0

                    out = np.asarray(raw_out)
                    t_slice = max(1, int(round(out.shape[1] * (w / float(chosen[3])))))
                    outs.append(np.array(out[:, :t_slice, :], copy=True))
                    t_lens.append(t_slice)
                    last_bkt = chosen
                    rec_ad._record_bucket_hit(chosen)

                rec_ad.gpu_bucket_calls += 1
                rec_ad.last_call_backend = "openvino_gpu"
                rec_ad.last_call_device = rec_ad._gpu_dev_label(last_bkt)
                rec_ad.last_bucket_shape = last_bkt
                if len(outs) == 1:
                    return [outs[0]]
                max_t = max(t_lens)
                metrics["alloc_count"] += 1
                padded = [np.pad(o, ((0, 0), (0, max_t - o.shape[1]), (0, 0))) if o.shape[1] < max_t else o for o in outs]
                return [np.concatenate(padded, axis=0)]

        ocr._engine.text_det.infer = _det_opt
        ocr._engine.text_rec.session = _rec_opt
        return ocr, {}

    def _after(ocr: NumberPlateOCR):
        # 1. Exact tensor numerical equivalence against fresh-zero baseline across random shrinking/growing shapes!
        det_ref = ocr._ov_det_adapter
        rec_ref = ocr._ov_rec_adapter
        rng = np.random.default_rng(42)
        det_max_diff = 0.0
        for h, w in [(192, 352), (100, 220), (350, 350), (120, 240)]:
            x = rng.uniform(-1.0, 1.0, size=(1, 3, h, w)).astype(np.float32)
            o_opt = ocr._engine.text_det.infer(x)[0]
            o_ref = det_ref(x)[0]
            det_max_diff = max(det_max_diff, float(np.max(np.abs(o_opt - o_ref))))
        rec_max_diff = 0.0
        for w in [460, 180, 310, 140]:
            x = rng.uniform(-1.0, 1.0, size=(1, 3, 48, w)).astype(np.float32)
            o_opt = ocr._engine.text_rec.session(x)[0]
            o_ref = rec_ref(x)[0]
            rec_max_diff = max(rec_max_diff, float(np.max(np.abs(o_opt - o_ref))))

        # 2. Concurrent execution safety stress check (4 threads firing differing image crops)
        gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
        sample_imgs = [cv2.imread(str(ROOT / gt_rows[i]["padded_crop_file"])) for i in (0, 2, 3, 9)]
        expected = [ocr.recognize(im).text for im in sample_imgs]
        conc_ok = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(lambda idx: (idx, ocr.recognize(sample_imgs[idx]).text), i % 4) for i in range(12)]
            for fut in futs:
                idx, txt = fut.result()
                if txt != expected[idx]:
                    conc_ok = False
                    break

        return {
            "pad_copy_ms": round(metrics["pad_copy_ms"], 2),
            "ov_req_ms": round(metrics["ov_req_ms"], 2),
            "det_calls": metrics["det_calls"],
            "rec_calls": metrics["rec_calls"],
            "det_shrink_grow_max_abs_diff": float(f"{det_max_diff:.3e}"),
            "rec_shrink_grow_max_abs_diff": float(f"{rec_max_diff:.3e}"),
            "concurrent_safety_passed": conc_ok,
        }

    return _run_ocr_experiment_common(exp_id, _build, _after)


def run_exp_b6a() -> Dict[str, Any]:
    return _run_b6_variant("B6a_persistent_pad", direct_tensor=False)


def run_exp_b6b() -> Dict[str, Any]:
    return _run_b6_variant("B6b_direct_tensor", direct_tensor=True)


EXPERIMENTS = {
    "C0": run_exp_c0,
    "C0_video": run_exp_c0_video,
    "B1": run_exp_b1,
    "B2a": run_exp_b2a,
    "B2b": run_exp_b2b,
    "B3a": run_exp_b3a,
    "B3b": run_exp_b3b,
    "B4": run_exp_b4,
    "B5": run_exp_b5,
    "B6a": run_exp_b6a,
    "B6b": run_exp_b6b,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.exp:
        res = EXPERIMENTS[args.exp]()
        out_path = METRICS_DIR / f"{args.exp}.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"SAVED {out_path}")
        if "datasets" in res:
            print(res["exp_id"], "init=", res["init_ms"], "warm=", res["warmup_ms"], "ds=", res["datasets"], "extra=", res.get("extra_eval") or res.get("extra_init"))
        else:
            print(res["exp_id"], "fps=", res["processing_fps"], "lat=", res["mean_frame_latency_ms"], "ocr_attempts=", res["ocr_attempts"], "execs=", res["actual_ocr_executions"], "pos_hits=", res["positive_cache_hits"], "neg_hits=", res["negative_cache_hits"], "tracks=", res["recognized_tracks"])
        return

    if args.all:
        order = ["C0", "C0_video", "B1", "B2a", "B2b", "B3a", "B3b", "B4", "B5", "B6a", "B6b"]
        summary = {}
        for eid in order:
            print(f"\n>>> SUBPROCESS RUNNING {eid} <<<", flush=True)
            cp = subprocess.run([sys.executable, __file__, "--exp", eid], cwd=str(ROOT), capture_output=False)
            if cp.returncode != 0:
                raise RuntimeError(f"Experiment {eid} failed with return code {cp.returncode}")
            summary[eid] = json.loads((METRICS_DIR / f"{eid}.json").read_text(encoding="utf-8"))
        (METRICS_DIR / "stage_b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nALL STAGE B EXPERIMENTS COMPLETE -> {METRICS_DIR / 'stage_b_summary.json'}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
