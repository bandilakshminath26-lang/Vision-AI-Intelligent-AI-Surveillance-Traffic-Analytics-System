"""Phase F2.4-2 Regression Tests: Cache Correctness & Retry Accounting (C1-C4)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.object_detector import DetectedObject  # noqa: E402
from src.object_tracker import ObjectTracker, TrackPlateState  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402
from src.plate_detector import DetectedPlate  # noqa: E402


def _make_plate_crop(
    text: str,
    hw: tuple[int, int] = (60, 200),
    bg: int = 235,
    fg: int = 20,
    dx: int = 0,
    dy: int = 0,
    font_scale: float = 0.85,
) -> np.ndarray:
    h, w = hw
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    if text:
        cv2.putText(
            img,
            text,
            (10 + dx, int(h * 0.72) + dy),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (fg, fg, fg),
            2,
            cv2.LINE_AA,
        )
    return img


def test_c1_crop_signature_blind_spot_and_jitter_invariance():
    # 1. At elapsed == ocr_interval (ocr_calls >= 2), 1-2 character swaps MUST invalidate cache
    #    even though legacy 8x16 MAE was <= 5.0 (1.15 / 0.81).
    base = _make_plate_crop("KL35H5834")
    swap_2chars = _make_plate_crop("KL35H5888")
    swap_1char = _make_plate_crop("KL35H5839")
    low_contrast_a = _make_plate_crop("KL35O1234", bg=180, fg=120)
    low_contrast_b = _make_plate_crop("KL3501234", bg=180, fg=120)

    tr = ObjectTracker(ocr_interval=6)
    tr.record_ocr_result(1, "car", "KL35H583", 0.68, 0, (10.0, 10.0, 210.0, 70.0), "Uncertain", crop_bgr=base)
    tr.record_ocr_result(1, "car", "KL35H583", 0.68, 1, (10.0, 10.0, 210.0, 70.0), "Uncertain", crop_bgr=base)
    assert tr.should_run_ocr(1, frame_idx=7, crop_bgr=swap_2chars) is True, "2-char swap at ocr_interval was wrongly suppressed"
    assert tr.should_run_ocr(1, frame_idx=7, crop_bgr=swap_1char) is True, "1-char swap at ocr_interval was wrongly suppressed"

    tr_lc = ObjectTracker(ocr_interval=6)
    tr_lc.record_ocr_result(2, "car", "KL35O1234", 0.68, 0, (10.0, 10.0, 210.0, 70.0), "Uncertain", crop_bgr=low_contrast_a)
    tr_lc.record_ocr_result(2, "car", "KL35O1234", 0.68, 1, (10.0, 10.0, 210.0, 70.0), "Uncertain", crop_bgr=low_contrast_a)
    assert tr_lc.should_run_ocr(2, frame_idx=7, crop_bgr=low_contrast_b) is True, "Low-contrast O->0 swap was wrongly suppressed"

    # 2. Meaningful crop change INSIDE cooldown (elapsed=2 < ocr_interval//2) on Unreadable/Uncertain track
    #    (even if occlusion bars had higher Laplacian variance than the clean revealed plate!)
    bars = np.full((60, 200, 3), 200, dtype=np.uint8)
    for x in range(0, 200, 10):
        cv2.line(bars, (x, 0), (x, 59), (30, 30, 30), 2)
    clean_plate = _make_plate_crop("MH12DE1433")

    tr_occ = ObjectTracker(ocr_interval=8)
    tr_occ.record_ocr_result(3, "car", "", 0.0, 0, (10.0, 10.0, 210.0, 70.0), "Unreadable", crop_bgr=bars)
    # Rapid frame 1 still respects min 2-frame cooldown unless huge change? Wait: elapsed>=2 must trigger
    assert tr_occ.should_run_ocr(3, frame_idx=2, crop_bgr=clean_plate) is True, "Revealed plate after occlusion suppressed in cooldown"

    # 3. Width-only expansion (clipped partial crop -> full plate width at identical height) must retrigger
    clipped = _make_plate_crop("KL35", hw=(60, 90))
    full_w = _make_plate_crop("KL35H5834", hw=(60, 210))
    tr_w = ObjectTracker(ocr_interval=8)
    tr_w.record_ocr_result(4, "car", "KL35", 0.66, 0, (10.0, 10.0, 100.0, 70.0), "Uncertain", crop_bgr=clipped)
    assert tr_w.should_run_ocr(4, frame_idx=2, crop_bgr=full_w) is True, "Width expansion from clipped half-plate ignored"

    # 4. Invariance: global brightness/contrast shifts and 1-2px detector jitter must NOT cause unnecessary reruns
    tr_inv = ObjectTracker(ocr_interval=6)
    tr_inv.record_ocr_result(5, "car", "KL35H583", 0.68, 0, (10.0, 10.0, 210.0, 70.0), "Uncertain", crop_bgr=base)
    tr_inv.record_ocr_result(5, "car", "KL35H583", 0.68, 1, (10.0, 10.0, 210.0, 70.0), "Uncertain", crop_bgr=base)
    bright_base = np.clip(base.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    contrast_base = np.clip((base.astype(np.float32) - 128) * 0.75 + 128, 0, 255).astype(np.uint8)
    jitter_2px = _make_plate_crop("KL35H5834", dx=2)
    assert tr_inv.should_run_ocr(5, frame_idx=3, crop_bgr=bright_base) is False
    assert tr_inv.should_run_ocr(5, frame_idx=7, crop_bgr=bright_base) is False, "Brightness shift caused unnecessary OCR rerun at interval"
    assert tr_inv.should_run_ocr(5, frame_idx=7, crop_bgr=contrast_base) is False, "Contrast shift caused unnecessary OCR rerun at interval"
    assert tr_inv.should_run_ocr(5, frame_idx=7, crop_bgr=jitter_2px) is False, "2px bbox jitter caused unnecessary OCR rerun at interval"


def test_c2_zero_sharpness_retry_and_tiny_skip_protection():
    # 1. Distinguish missing/uninitialized measurement (crop_bgr=None -> sharp==0.0)
    #    from an actual measured sharp==0.0 crop.
    tr_missing = ObjectTracker(ocr_interval=8)
    tr_missing.record_ocr_result(1, "car", "", 0.0, 0, (10.0, 10.0, 190.0, 60.0), "Unreadable", crop_bgr=None)
    st_missing = tr_missing.get_track_state(1)
    assert st_missing is not None
    assert st_missing.best_crop_sharpness == 0.0
    crisp = _make_plate_crop("TN18D1866", hw=(50, 180))
    # Without prior crop measurement, cooldown is still respected at elapsed=2
    assert tr_missing.should_run_ocr(1, frame_idx=2, crop_bgr=crisp) is False

    # 2. Construct a track whose measured crop had sharp == 0.0 (flat/linear gradient) AND
    #    isolate ONLY sharpness improvement from visual_change by matching last_crop_norm to crisp
    #    (proving best_crop_sharpness == 0.0 itself blocks vs allows retry cleanly).
    flat = np.full((50, 180, 3), 220, dtype=np.uint8)
    tr_flat = ObjectTracker(ocr_interval=8)
    tr_flat.record_ocr_result(2, "car", "", 0.0, 0, (10.0, 10.0, 190.0, 60.0), "Unreadable", crop_bgr=flat)
    st_flat = tr_flat.get_track_state(2)
    assert st_flat is not None and st_flat.best_crop_sharpness == 0.0
    # Still flat crop (sharp==0.0) at frame 2 must stay suppressed (bounded retries)
    assert tr_flat.should_run_ocr(2, frame_idx=2, crop_bgr=flat.copy()) is False
    # Isolate ONLY sharpness jump (neutralize normalized visual_change by matching last_crop_norm to crisp)
    gray_c = cv2.cvtColor(crisp, cv2.COLOR_BGR2GRAY)
    small_c = cv2.resize(gray_c, (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    st_flat.last_crop_norm = (small_c - float(small_c.mean())) / max(18.0, float(small_c.std()))
    # Respect minimum 2-frame cooldown even on sharp jump
    assert tr_flat.should_run_ocr(2, frame_idx=1, crop_bgr=crisp) is False
    # Crisp crop (sharp >> 0) at frame 2 MUST bypass cooldown once best_crop_sharpness==0.0 guard is fixed
    assert tr_flat.should_run_ocr(2, frame_idx=2, crop_bgr=crisp) is True, "best_crop_sharpness == 0.0 blocked sharpness retry"

    # 3. Real pipeline: tiny crop skipped at frame 0 (skipped_too_small) must NOT count as ocr_call
    #    and must NOT poison track into negative-cache blocking valid crop at frame 1.
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return

    with AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU") as pipe:
        pipe.warmup()
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        veh = DetectedObject(class_id=2, class_name="car", confidence=0.95, bbox_xyxy=(100.0, 100.0, 420.0, 380.0), is_vehicle=True, track_id=11)
        # Seed Track 11 as ObjectTracker.update() does (ocr_calls=0, unattempted) and keep Track 12 unseeded (missing)
        pipe.tracker.track_plate_cache[11] = TrackPlateState(track_id=11, vehicle_class="car", last_seen_frame=0)
        # Tiny 8x24 checkerboard (artificially high Laplacian sharp on tiny invalid bbox!)
        tiny_crop = np.full((8, 24, 3), 200, dtype=np.uint8)
        tiny_crop[:, ::2] = 40
        tiny_plate = DetectedPlate(bbox_xyxy=(220.0, 280.0, 244.0, 288.0), confidence=0.80, crop_bgr=tiny_crop, vehicle_track_id=11, vehicle_index=0)
        valid_plate = DetectedPlate(bbox_xyxy=(210.0, 270.0, 350.0, 320.0), confidence=0.88, crop_bgr=_make_plate_crop("KL35F4337", hw=(50, 160)), vehicle_track_id=11, vehicle_index=0)

        with patch.object(pipe.tracker, "update", return_value=[veh]), \
             patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", return_value=[tiny_plate]):
            fr0 = pipe.process_frame(frame, frame_idx=0, track=True)

        assert fr0.plates[0].ocr.execution_backend == "skipped"
        assert fr0.plates[0].ocr.validation_reason == "skipped_too_small"
        assert fr0.ocr_calls_made == 0, f"Skipped tiny crop wrongly counted as OCR execution: {fr0.ocr_calls_made}"
        st11 = pipe.tracker.get_track_state(11)
        assert st11 is not None
        assert st11.ocr_calls == 0, f"Skipped tiny crop wrongly incremented TrackPlateState.ocr_calls={st11.ocr_calls}"
        assert st11.best_crop_sharpness == 0.0 and st11.has_crop_measurement is False

        with patch.object(pipe.tracker, "update", return_value=[veh]), \
             patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", return_value=[valid_plate]):
            fr1 = pipe.process_frame(frame, frame_idx=1, track=True)

        assert fr1.ocr_calls_made == 1, f"Valid readable crop after tiny skip was suppressed! reason={fr1.plates[0].ocr.validation_reason}"
        assert fr1.plates[0].ocr.text == "KL35F4337"


def test_c3_realtime_roi_skip_and_cache_metadata():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return

    frame = np.full((480, 640, 3), 160, dtype=np.uint8)
    crop = _make_plate_crop("KL35F4337", hw=(50, 170))
    veh = DetectedObject(class_id=2, class_name="car", confidence=0.95, bbox_xyxy=(100.0, 100.0, 460.0, 400.0), is_vehicle=True, track_id=1)

    for mode in ("balanced", "realtime"):
        with AIVisionPipeline(processing_mode=mode, accel_backend="INTEL_GPU") as pipe:
            pipe.warmup()
            st = TrackPlateState(track_id=1, vehicle_class="car")
            st.update("KL35F4337", 0.96, 0, (200.0, 280.0, 370.0, 330.0), "Confirmed", vehicle_bbox=veh.bbox_xyxy, crop_bgr=crop)
            st.update("KL35F4337", 0.97, 1, (200.0, 280.0, 370.0, 330.0), "Confirmed", vehicle_bbox=veh.bbox_xyxy, crop_bgr=crop)
            st.update("KL35F4337", 0.97, 2, (200.0, 280.0, 370.0, 330.0), "Confirmed", vehicle_bbox=veh.bbox_xyxy, crop_bgr=crop)
            assert st.locked is True
            pipe.tracker.track_plate_cache[1] = st

            pl = DetectedPlate(bbox_xyxy=(200.0, 280.0, 370.0, 330.0), confidence=0.92, crop_bgr=crop.copy(), vehicle_track_id=1, vehicle_index=0)
            def _fake_roi(_img, entries, **_kw):
                return [pl] if entries else []

            with patch.object(pipe.tracker, "update", return_value=[veh]), \
                 patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", side_effect=_fake_roi):
                fr = pipe.process_frame(frame, frame_idx=3, track=True)

            assert len(fr.plates) == 1
            rec = fr.plates[0]
            assert fr.ocr_calls_made == 0
            if mode == "balanced":
                assert fr.ocr_cache_hits == 1
                assert pipe.tracker.get_summary()["total_ocr_cache_hits"] == 1
                assert rec.ocr.validation_reason == "track_cache_reuse"
                assert rec.ocr.execution_backend == "cached"
                assert rec.ocr.execution_device == "Track Positive Cache"
            else:
                # ROI skip MUST NOT be counted as an OCR cache hit!
                assert fr.roi_vehicles_skipped == 1
                assert fr.roi_cache_skips == 1
                assert fr.ocr_cache_hits == 0, f"ROI skip wrongly counted in ocr_cache_hits={fr.ocr_cache_hits}"
                assert pipe.tracker.get_summary()["total_ocr_cache_hits"] == 0
                assert rec.ocr.validation_reason == "track_roi_skip"
                assert rec.ocr.execution_backend == "skipped"
                assert "Skipped" in rec.ocr.execution_device

                # If full-frame returns the already ROI-skipped track, it must NOT duplicate Track 1
                with patch.object(pipe.tracker, "update", return_value=[veh]), \
                     patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", return_value=[]), \
                     patch.object(pipe.plate_detector, "detect", return_value=[pl]):
                    fr_ff = pipe.process_frame(frame, frame_idx=4, track=True, run_full_frame_plate_fallback=True)
                assert len(fr_ff.plates) == 1 and fr_ff.ocr_cache_hits == 0

                # Once max(4, ocr_interval) elapses, realtime refreshes bbox via PlateDetector + positive cache just like balanced
                with patch.object(pipe.tracker, "update", return_value=[veh]), \
                     patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", side_effect=_fake_roi):
                    fr_refresh = pipe.process_frame(frame, frame_idx=2 + max(4, pipe.tracker.ocr_interval), track=True)
                assert fr_refresh.ocr_calls_made == 0
                assert fr_refresh.ocr_cache_hits == 1
                assert fr_refresh.roi_cache_skips == 0
                assert fr_refresh.plates[0].ocr.validation_reason == "track_cache_reuse"
                assert fr_refresh.plates[0].ocr.execution_backend == "cached"
                assert st.last_plate_det_frame == 2 + max(4, pipe.tracker.ocr_interval)

    # Also verify Uncertain positive cache reuse status aligns with min_confidence + backend="cached",
    # and end-to-end negative cache reuse on a real unreadable crop in AIVisionPipeline.
    with AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU") as pipe:
        pipe.warmup()
        unc = TrackPlateState(track_id=2, vehicle_class="car")
        unc_crop = _make_plate_crop("KL35", hw=(45, 110))
        unc.update("KL35", 0.88, 0, (200.0, 280.0, 310.0, 325.0), "Uncertain", vehicle_bbox=veh.bbox_xyxy, crop_bgr=unc_crop)
        pipe.tracker.track_plate_cache[2] = unc
        veh2 = DetectedObject(class_id=2, class_name="car", confidence=0.95, bbox_xyxy=(100.0, 100.0, 460.0, 400.0), is_vehicle=True, track_id=2)
        pl2 = DetectedPlate(bbox_xyxy=(200.0, 280.0, 310.0, 325.0), confidence=0.90, crop_bgr=unc_crop.copy(), vehicle_track_id=2, vehicle_index=0)
        with patch.object(pipe.tracker, "update", return_value=[veh2]), \
             patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", return_value=[pl2]):
            fr_u = pipe.process_frame(frame, frame_idx=1, track=True)
        assert fr_u.ocr_cache_hits == 1
        assert fr_u.plates[0].ocr.execution_backend == "cached"
        assert fr_u.plates[0].ocr.recognition_status == "Uncertain"
        assert fr_u.plates[0].ocr.status == "OK"

        # End-to-end negative cache reuse after a genuine unreadable OCR call (textured blurry crop)
        pipe.reset_tracking()
        veh3 = DetectedObject(class_id=2, class_name="car", confidence=0.95, bbox_xyxy=(100.0, 100.0, 460.0, 400.0), is_vehicle=True, track_id=3)
        noise_crop = np.full((50, 160, 3), 180, dtype=np.uint8)
        cv2.line(noise_crop, (15, 25), (145, 25), (120, 120, 120), 2)
        pl3 = DetectedPlate(bbox_xyxy=(200.0, 280.0, 360.0, 330.0), confidence=0.80, crop_bgr=noise_crop.copy(), vehicle_track_id=3, vehicle_index=0)
        with patch.object(pipe.tracker, "update", return_value=[veh3]), \
             patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", return_value=[pl3]):
            fr_n0 = pipe.process_frame(frame, frame_idx=0, track=True)
        assert fr_n0.ocr_calls_made == 1 and fr_n0.plates[0].ocr.text == ""
        with patch.object(pipe.tracker, "update", return_value=[veh3]), \
             patch.object(pipe.plate_detector, "detect_in_vehicle_rois_batched", return_value=[pl3]):
            fr_n1 = pipe.process_frame(frame, frame_idx=1, track=True)
        assert fr_n1.ocr_calls_made == 0
        assert fr_n1.ocr_cache_hits == 1
        assert fr_n1.plates[0].ocr.validation_reason == "track_negative_cache_reuse"
        assert fr_n1.plates[0].ocr.execution_backend == "cached"


def test_c4_cache_and_retry_state_consistency():
    # 1. Missing vs unattempted OCR vs negative cache distinction (even with large ocr_interval)
    tr = ObjectTracker(ocr_interval=300)
    assert tr.should_run_ocr(999, frame_idx=0) is True  # missing track -> must run OCR
    tr.track_plate_cache[1] = TrackPlateState(track_id=1, vehicle_class="car", last_ocr_frame=-100)
    assert tr.track_plate_cache[1].ocr_calls == 0
    # Unattempted track (ocr_calls == 0) MUST run OCR immediately regardless of interval, with 0 cache_hits
    assert tr.should_run_ocr(1, frame_idx=0) is True, "Unattempted track (ocr_calls=0) wrongly suppressed by interval"
    assert tr.track_plate_cache[1].cache_hits == 0

    # After 1 real empty OCR attempt, track enters negative cache during cooldown
    occ_crop = np.full((50, 160, 3), 120, dtype=np.uint8)
    tr.record_ocr_result(1, "car", "", 0.0, 0, (10.0, 10.0, 170.0, 60.0), "Unreadable", crop_bgr=occ_crop)
    assert tr.should_run_ocr(1, frame_idx=1, crop_bgr=occ_crop.copy()) is False
    assert tr.track_plate_cache[1].cache_hits == 1

    # 2. Retry limits preserved on stationary unchanged crops
    tr_lim = ObjectTracker(ocr_interval=8)
    static_unreadable = np.full((50, 160, 3), 150, dtype=np.uint8)
    cv2.putText(static_unreadable, "BLUR", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 2)
    tr_lim.record_ocr_result(2, "car", "", 0.0, 0, (10.0, 10.0, 170.0, 60.0), "Unreadable", crop_bgr=static_unreadable)
    runs_in_cooldown = [tr_lim.should_run_ocr(2, frame_idx=f, crop_bgr=static_unreadable.copy()) for f in (1, 2, 3)]
    assert runs_in_cooldown == [False, False, False], f"Cooldown violated on unchanged unreadable crop: {runs_in_cooldown}"
    assert tr_lim.should_run_ocr(2, frame_idx=4, crop_bgr=static_unreadable.copy()) is True  # elapsed == 8//2 == 4

    # 3. Uncertain stale votes must NOT cause stale plate prediction reuse after a major visual crop change
    crop_old = _make_plate_crop("KL35", hw=(50, 110))
    crop_new = _make_plate_crop("MH12DE1433", hw=(50, 190))
    tr_swap = ObjectTracker(ocr_interval=8)
    tr_swap.record_ocr_result(3, "car", "KL35", 0.85, 0, (10.0, 10.0, 120.0, 60.0), "Uncertain", crop_bgr=crop_old)
    tr_swap.record_ocr_result(3, "car", "KL35", 0.85, 1, (10.0, 10.0, 120.0, 60.0), "Uncertain", crop_bgr=crop_old)
    assert tr_swap.should_run_ocr(3, frame_idx=3, crop_bgr=crop_new) is True
    tr_swap.record_ocr_result(3, "car", "MH12DE1433", 0.94, 3, (10.0, 10.0, 200.0, 60.0), "Confirmed", crop_bgr=crop_new)
    st_swap = tr_swap.get_track_state(3)
    assert st_swap is not None
    assert st_swap.best_text == "MH12DE1433", f"Stale partial text {st_swap.best_text!r} outvoted new plate on changed crop!"
    assert tr_swap.should_run_ocr(3, frame_idx=4, crop_bgr=crop_new.copy()) is False  # next cached frame serves new plate!

    # 4. Non-vehicle track_history memory bounded on long streams (evicts >1500-frame stale entries)
    from unittest.mock import MagicMock
    det_mock = MagicMock()
    tr_mem = ObjectTracker(ocr_interval=8)
    for f in range(0, 2600):
        det_mock.track_frame.return_value = [
            DetectedObject(class_id=0, class_name="person", confidence=0.8, bbox_xyxy=(10.0, 10.0, 50.0, 120.0), is_vehicle=False, track_id=1000 + f)
        ]
        tr_mem.update(det_mock, np.zeros((32, 32, 3), dtype=np.uint8), frame_idx=f)
    assert len(tr_mem.track_history) <= 1510, f"Non-vehicle track_history grew unbounded: {len(tr_mem.track_history)}"


if __name__ == "__main__":
    test_c1_crop_signature_blind_spot_and_jitter_invariance()
    print("[PASS] test_c1_crop_signature_blind_spot_and_jitter_invariance")
    test_c2_zero_sharpness_retry_and_tiny_skip_protection()
    print("[PASS] test_c2_zero_sharpness_retry_and_tiny_skip_protection")
    test_c3_realtime_roi_skip_and_cache_metadata()
    print("[PASS] test_c3_realtime_roi_skip_and_cache_metadata")
    test_c4_cache_and_retry_state_consistency()
    print("[PASS] test_c4_cache_and_retry_state_consistency")
