# VisionGuard Phase F2.4 — Stage 0: Read-Only Cache, Telemetry & Session-Lifecycle Audit Report

**Date:** 2026-12-08  
**Project:** AI-VISION-SYSTEM (VisionGuard)  
**Git HEAD (`AI-VISION-SYSTEM`):** `3964069bcb96d63f574a52c819a2b636dda11f28`  
**Audit Scope:** Strict read-only inspection and diagnostic measurement after Phase F2.3 Stage D integration (`C1 = B1 + B4 + B2b + B3b`).  
**Power Condition:** All Rule 6 diagnostic scripts, API checks, repeated init/cleanup tests, and all 7 regression test suites ran sequentially on **AC Power** (`PowerLineStatus=Online`, `Win32_Battery.BatteryStatus = 2`, charge `82%`–`96%`). Zero production, model, frontend, or test files were modified.

---

## 1. Executive Summary & Classification Overview

Phase F2.3 Stage D (`D1`) resolved the critical silent fallthrough bug for unchanged unreadable tracks. Stage 0 inspected the complete cache, retry-counter, session-boundary, and telemetry pipeline across source files, 75-crop OCR runs, the 75-frame street video, `TestClient` API telemetry, repeated GPU init/cleanup cycles, and all 7 repository test suites.

| Classification | Count | Summary |
| --- | --- | --- |
| **Already fixed by F2.3 D1** | 1 | Unreadable empty-text track negative-cache reuse (`track_negative_cache_reuse`) in `src/pipeline.py` |
| **Verified correct** | 4 | Positive cache & missing vs unattempted track distinction; `NumberPlateOCR` candidate retry bounds (`0–1`); `ov_gpu` ORT-free init & 6,625 CTC parity; standalone `NumberPlateOCR` immediate ref-count drop |
| **Remaining confirmed defect** | 8 | Gated skips counted as executed OCR/track calls; frame-averaged `avg_ocr_ms`/`p95_ocr_ms` under-reporting; warmup/bucket granularity mismatch; `AIVisionPipeline ↔ Processor` ref cycle & missing `.close()`; crop MAE ignored inside cooldown & `sharp==0` guard; `realtime` ROI-skip & positive-cache backend/status inconsistencies; `reset_camera`/backward `frame_idx`/non-vehicle `track_history` cleanup gaps; API `ocr_success_rate` & dropped hardware OCR counters |
| **Potential issue requiring further reproduction** | 4 | Direct concurrent `NumberPlateOCR.recognize()` shared mutable state; unbounded stationary-scene track retry horizon; `strict_gpu=True` + `ocr_runtime="auto"` `except` guard & `ort_cpu` double-run pass counter; OpenVINO `InferRequest` buffer slice aliasing & tiny native heap retention across cycles |
| **Not applicable** | 3 | Re-implementing `B1`; changing E5b/static buckets/`B5`/`B6`; breaking API schema changes |

---

## 2. Production Checksums (Before vs After Read-Only Stage 0) & Backups

Every inspected production file matched identically before and after Stage 0 (`0` bytes altered), and all F2.3 Stage D rollback backups remain preserved at `scratch\phase_f23_stage_d_backup_20261208_1855\*.pre_f23_d`:

| File | Pre-Stage-0 SHA-256 | Post-Stage-0 SHA-256 | Diff |
| --- | --- | --- | --- |
| [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) | `f3536386787c2b7b0c46a811613533eb878ff5c36f55c2ea212b30e263c2cb95` | `f3536386787c2b7b0c46a811613533eb878ff5c36f55c2ea212b30e263c2cb95` | Clean (`0` bytes) |
| [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) | `ff26fe3f542e332dd493a2f402303cffcd61ce8adab9adf9e2f874941922225a` | `ff26fe3f542e332dd493a2f402303cffcd61ce8adab9adf9e2f874941922225a` | Clean (`0` bytes) |
| [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) | `838ab68a6d72447c4e37d13149ef91dc96d0d2112a6f66eb1fea8ddc058826cf` | `838ab68a6d72447c4e37d13149ef91dc96d0d2112a6f66eb1fea8ddc058826cf` | Clean (`0` bytes) |
| [src/accel_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/accel_backend.py) | `ec6205d27e19606c27637633f32ed3be75f83228f3a094506190d37c67c65436` | `ec6205d27e19606c27637633f32ed3be75f83228f3a094506190d37c67c65436` | Clean (`0` bytes) |
| [src/image_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/image_processor.py) | `7b9a05b2cd464cb1c166b0d286aed1b37310bfd768f68691936df8fdef25d577` | `7b9a05b2cd464cb1c166b0d286aed1b37310bfd768f68691936df8fdef25d577` | Clean (`0` bytes) |
| [src/video_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/video_processor.py) | `2fd8be4a16e39c06e8e8cf5a26059d874e6a5c71fc3d41fb6741ef31c96b3a9d` | `2fd8be4a16e39c06e8e8cf5a26059d874e6a5c71fc3d41fb6741ef31c96b3a9d` | Clean (`0` bytes) |
| [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) | `a37dd6b101e1a39ad735179f9e537e0bd04335a5c72f3378fd94779f7a631849` | `a37dd6b101e1a39ad735179f9e537e0bd04335a5c72f3378fd94779f7a631849` | Clean (`0` bytes) |

---

## 3. Verified Baseline Workloads & GPU Execution Integrity (Rule 6)

Diagnostic artifacts saved under [results/metrics/phase_f24_stage_0/](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/):

- **75 OCR Crops ([ocr_crops_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/ocr_crops_audit.json)):**
  - Low-light: `19/25` raw, **`20/25` repaired** (`CER = 0.1688`, `mean = 66.01 ms`, `p95 = 170.04 ms`).
  - Clean: `22/25` raw, **`23/25` repaired** (`CER = 0.0390`, `mean = 59.39 ms`, `p95 = 95.30 ms`).
  - Motion-blur: `18/25` raw, **`20/25` repaired** (`CER = 0.1688`, `mean = 61.80 ms`, `p95 = 120.52 ms`).
  - **`0/75` prediction diffs** vs Stage D `D3_complete.json`.
  - GPU integrity: `det_gpu_calls = 88` (`100.0%`), `rec_gpu_calls = 90` (`100.0%`), `0` CPU fallbacks, `0` rejected shapes, `0` ORT sessions, `1` gated blur skip (`skipped_blurry`), `14` candidate retries, `18` internal `use_det=False` fallbacks.
- **75-Frame Street Video ([video_telemetry_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/video_telemetry_audit.json)):**
  - `total_plate_records = 190`, `actual_recognize_invocations = 31` (all `openvino_gpu`), `sum_frame_ocr_cache_hits = 159` (`141` `track_cache_reuse` + `18` `track_negative_cache_reuse`), `tracker_summary_total_ocr_calls = 25` (`+6` unlinked `track_id=None` detections = `31`), `det_gpu_calls = 49` (`100%`), `rec_gpu_calls = 49` (`100%`), `0` CPU fallbacks, `0` rejected shapes, `18` candidate retries.
  - Track summary: Track 1 (`KL35F4337`, `Confirmed`, `locked=True`, `ocr_calls=2`, `cache_hits=50`), Track 3 (`KL34A465`, `Confirmed`, `locked=True`, `ocr_calls=2`, `cache_hits=82`), Track 4 (`""`, `Unreadable`, `ocr_calls=13`, `cache_hits=18`), Track 5 (`KL35`, `Uncertain`, `ocr_calls=6`, `cache_hits=7`), Track 14 (`KL34A465`, `Confirmed`, `ocr_calls=1`, `cache_hits=2`), Tracks 8/9/13 (`Unreadable`, `ocr_calls=0`, `cache_hits=0`).
- **Regression Test Suite ([regression_tests_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/regression_tests_audit.json)):** All `7/7` existing test scripts exited `0` sequentially on AC power (`~483.7 s` total).

---

## 4. Confirmed Defects (Detailed Audit Findings)

### Finding D-01 — Gated Skips Counted as Executed OCR Attempts, Track `ocr_calls`, and Timing Samples

- **Classification:** `Remaining confirmed defect`
- **Locations:**
  - [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) — `NumberPlateOCR.recognize` (`lines 1290–1332`)
  - [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) — `AIVisionPipeline.process_frame` (`lines 616–631`)
  - [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) — `TrackPlateState.update` (`line 72`)
  - [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) — `VisionGuardRuntime.run_frame_and_update` (`lines 805–812`)
- **Problem:** When `recognize()` returns early at the size gate (`skipped_too_small`) or blur gate (`skipped_severely_blurry`) with `execution_backend == "skipped"` and zero GPU/CPU model execution, `process_frame()` still unconditionally increments `ocr_calls_made += 1`, calls `tracker.record_ocr_result(...)` (incrementing `TrackPlateState.ocr_calls += 1`), and `backend/server.py` counts the skip in `total_ocr_attempts` and averages its sub-millisecond duration into `avg_ocr_ms`.
- **Reproduction Evidence ([skipped_call_repro.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/skipped_call_repro.json)):**
  - Mocked frame with `140x50` uniform gray plate crop (`blurred`/featureless) produced `validation_reason="skipped_severely_blurry"`, `execution_backend="skipped"`, `det_gpu_calls=0`, `ort_cpu_calls=0`, YET `frame_ocr_calls_made=1` and `track_ocr_calls=1`.
- **Proposed Minimal Correction:** Only increment `ocr_calls_made` and include latency samples when `ocr_res.execution_backend != "skipped"`; track gated skips separately if needed, and ensure `TrackPlateState.update()` updates cooldown timestamp/signature without falsely counting zero-inference gate rejections as neural `ocr_calls`.

---

### Finding D-02 — Server `avg_ocr_ms` and `p95_ocr_ms` Measure Per-Frame Stage Loop Averages Instead of Per-Call OCR Latencies

- **Classification:** `Remaining confirmed defect`
- **Locations:**
  - [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) — `AIVisionPipeline.process_frame` (`lines 541–647`)
  - [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) — `VisionGuardRuntime.run_frame_and_update` (`lines 808–812`)
- **Problem:** `FrameResult.ocr_ms` encompasses the entire Stage 4 loop (`associate_plate_to_vehicle`, `crop_plate`, `compute_crop_signature` on cached plates, cache lookups, `record_ocr_result`, plus `recognize()`). In `server.py`, whenever `res.ocr_calls_made > 0`, a **single** sample `res.ocr_ms / res.ocr_calls_made` is appended to `ocr_ms_samples` per frame, giving multi-plate frames equal weight with single-plate frames and washing out P95 spikes across plates in the same frame while conflating cached-plate preprocessing overhead onto uncached calls.
- **Reproduction Evidence ([video_telemetry_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/video_telemetry_audit.json)):**
  - Across all 75 street-video frames (`31` actual `recognize()` calls, `0` skips):
    - Server formula (`res.ocr_ms / res.ocr_calls_made` once per frame): `avg = 62.81 ms`, **`p95 = 115.82 ms`**.
    - True per-invocation `recognize()` duration: `avg = 63.80 ms`, **`p95 = 137.43 ms`** (**`-21.61 ms` P95 under-reporting**).
- **Proposed Minimal Correction:** Record per-call elapsed ms for non-skipped `recognize()` calls inside `FrameResult` (keeping `FrameResult.ocr_ms` unchanged as total Stage 4 wall-time) and extend `self._ocr_metrics["ocr_ms_samples"]` with each actual call duration.

---

### Finding D-03 — Warmup Calls Increment Bucket Counters Without Engine Counters, While CRNN Bucket Counts Track Per-Box Slices vs Batch Calls

- **Classification:** `Remaining confirmed defect`
- **Locations:**
  - [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) — `_OpenVINOOCRSessAdapter.__call__` (`lines 462–515`), `NumberPlateOCR.warmup` (`lines 994–1007`), `NumberPlateOCR.get_execution_stats` (`lines 1238–1273`), `NumberPlateOCR.recognize` (`lines 1449–1468`)
- **Problem:**
  1. `NumberPlateOCR.warmup()` invokes `self._engine(...)` directly, bypassing `recognize()`. Immediately post-warmup, `det_gpu_calls` and `rec_gpu_calls` report `0` while `det_bucket_counts` and `rec_bucket_counts` already contain `3` warmup calls.
  2. Inside `_OpenVINOOCRSessAdapter.__call__` for CRNN (`is_rec=True`), `_record_bucket_hit(chosen)` increments inside `for i in range(n):` (counting **per-box slices**), whereas `self.gpu_bucket_calls += 1` increments once per `__call__` (counting **batch calls**).
- **Reproduction Evidence ([ocr_crops_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/ocr_crops_audit.json) & [video_telemetry_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/video_telemetry_audit.json)):**
  - Post-warmup: `det_gpu_calls = 0`, `det_bucket_counts = {"1x3x192x352": 1, "1x3x352x352": 1, "1x3x416x416": 1}` (sum `3`); `rec_gpu_calls = 0`, `rec_bucket_counts = {"1x3x48x480": 3}` (sum `3`).
  - End of 75 crops: `det_gpu_calls = 88` vs `sum(det_bucket_counts) = 91` (`88 + 3` warmup); `rec_gpu_calls = 90` vs `sum(rec_bucket_counts) = 123` (warmup + multi-box slices).
  - End of 75-frame video: `det_gpu_calls = 49` vs `sum(det_bucket_counts) = 52`; `rec_gpu_calls = 49` vs `sum(rec_bucket_counts) = 55`.
- **Proposed Minimal Correction:** Zero/reset `bucket_call_counts` at the end of `warmup()` (or track `warmup_bucket_counts` separately) and document batch vs slice semantics cleanly (optionally exposing additive `rec_slice_calls` without breaking existing keys).

---

### Finding D-04 — Strong Reference Cycle (`AIVisionPipeline ↔ ImageProcessor / VideoProcessor`) & Missing `.close()` Retain OpenVINO GPU Sessions Until `gc.collect()`

- **Classification:** `Remaining confirmed defect`
- **Locations:**
  - [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) — `AIVisionPipeline.__init__` (`lines 268–269`)
  - [src/image_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/image_processor.py) — `ImageProcessor.__init__` (`line 199`)
  - [src/video_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/video_processor.py) — `VideoProcessor.__init__` (`line 97`)
  - [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) — `NumberPlateOCR`, `_OpenVINOOCRSessAdapter` (no `.close()` teardown method)
  - [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) — `VisionGuardRuntime.update_settings` (`lines 402–404`)
- **Problem:** `AIVisionPipeline` holds strong references to `ImageProcessor` and `VideoProcessor`, both of which hold strong references back to `self.pipeline`. Dropping or deleting `pipe` (`del pipe`) leaves the entire pipeline—including `ObjectDetector`, `PlateDetector`, `NumberPlateOCR`, `3` `ov.Core` instances, and `7` `ov.InferRequest` handles—alive in memory until a cyclic `gc.collect()` sweeps them.
- **Reproduction Evidence ([session_lifecycle_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/session_lifecycle_audit.json)):**
  - **Standalone `NumberPlateOCR` (3 cycles):** `del ocr` released all `ov.Core` (`1 → 0`), `ov_ocr_adapters` (`2 → 0`), and `ov.InferRequest` (`5 → 0`) *immediately before* `gc.collect()`, though repeated `uss_mb` drifted slightly (`707.51 → 712.05 → 719.90 MB`, `+12.39 MB`).
  - **`AIVisionPipeline` (3 cycles):** Across every cycle, **immediately after `del pipe` (before `gc.collect()`)**: `ai_vision_pipeline=1`, `number_plate_ocr=1`, `ov_ocr_adapters=2`, `ov_core=3`, `ov_infer_request=7`, and working set stayed trapped (`1248.42 / 1252.20 / 1266.43 MB`) until `gc.collect()` ran (dropping to `0` live objects and `1001.23 / 1208.15 / 1027.57 MB`).
- **Proposed Minimal Correction:** Use `weakref.proxy(pipeline)` (or store only non-cyclic refs) in `ImageProcessor` and `VideoProcessor`, and add deterministic `.close()` methods on `_OpenVINOOCRSessAdapter`, `NumberPlateOCR`, and `AIVisionPipeline` invoked cleanly by `VisionGuardRuntime.update_settings()`.

---

### Finding D-05 — Visual Crop Signature (`MAE`) Never Triggers Early Re-OCR Inside Cooldown or on Unreadable Tracks, and `best_crop_sharpness == 0.0` Blocks Sharpness Retries

- **Classification:** `Remaining confirmed defect`
- **Location:** [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) — `TrackPlateState.should_run_ocr` (`lines 142–170`)
- **Problem:**
  1. `sig` (`8x16` uint8 crop signature) is computed on every call (`line 145`), yet `mae` (`lines 165–167`) is ONLY checked after `elapsed >= ocr_interval` and `ocr_calls >= 2` (solely to extend cooldown when `mae <= 5.0`), never to re-trigger OCR inside cooldown when an occluded/blank crop changes into a readable plate at the same height without a `1.15x` box growth.
  2. Line `149` requires `self.best_crop_sharpness > 0`, so a track initialized on a completely flat/uniform crop (`sharp == 0.0`) can never trigger early retry via sharpness jump.
- **Reproduction Evidence ([defect_reproductions.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/defect_reproductions.json) `cache_edge_cases`):**
  - `unreadable_flat_crop_changed_at_f1_triggered_ocr: false`
  - `unreadable_flat_crop_sharp0_blocks_improved_at_f2: false`
  - `uncertain_changed_crop_high_mae_at_f2_triggered_ocr: false`
- **Proposed Minimal Correction:** For non-`Confirmed` tracks with `elapsed >= 2`, trigger re-OCR when normalized `mae` vs `last_crop_sig` exceeds a clear visual-change threshold (e.g. `>= 18.0`), and treat `best_crop_sharpness == 0.0 and sharp > 6.0` as valid sharpness improvement.

---

### Finding D-06 — Cache Execution Metadata, Uncertain Status Handling, and `realtime` ROI-Skip `cache_hits` Accounting Inconsistencies

- **Classification:** `Remaining confirmed defect`
- **Location:** [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) — `AIVisionPipeline.process_frame` (`lines 435–473`, `575–596`, `632–644`)
- **Problem:**
  1. `D1` (`lines 608–609`) sets `execution_backend="cached"` and `execution_device="Track Negative Cache"`, whereas positive cache reuse (`lines 583–593`), `realtime` ROI-skip cache (`lines 460–470`), and temporal carryover (`lines 634–644`) leave default `execution_backend="unknown"` and `execution_device=""`.
  2. Positive cache (`line 577`) forces `status="LOW_CONFIDENCE"` for any non-Confirmed cached plate even when `cached.best_confidence >= ocr_engine.min_confidence` (whereas live `recognize()` returns `status="OK"`, `recognition_status="Uncertain"`).
  3. Locked `realtime` ROI-skip (`lines 435–473`) increments `FrameResult.ocr_cache_hits` (`line 542`) without incrementing `TrackPlateState.cache_hits` (and projects `last_plate_bbox` blindly across `< max(4, ocr_interval)` frames, counting synthetic projected plates in `total_plate_detections` and `confirmed_reads`).
- **Reproduction Evidence:**
  - [video_telemetry_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/video_telemetry_audit.json): `cache_execution_backend_tags = {"neg:cached": 18, "pos:unknown": 141}`; `uncertain_cached_status_flips_ok_to_low_conf = 7`.
  - [defect_reproductions.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/defect_reproductions.json) (`realtime_roi_skip_accounting`): `frame_ocr_cache_hits = 1`, `frame_roi_vehicles_skipped = 1`, `tracker_summary_total_ocr_cache_hits = 0`, `plate_validation_reason = "track_roi_cache"`, `plate_execution_backend = "unknown"`.
- **Proposed Minimal Correction:** Populate `execution_backend="cached"` and honest `execution_device` on all cached paths, align `status` with `cached.best_confidence >= self.ocr_engine.min_confidence`, and increment `st.cache_hits += 1` inside the `realtime` ROI-skip path.

---

### Finding D-07 — `reset_camera`, Mid-Stream Camera Reconnect (`frame_idx > 0`), Backward `frame_idx`, and Non-Vehicle `track_history` Cleanup Gaps

- **Classification:** `Remaining confirmed defect`
- **Locations:**
  - [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) — `reset_ocr_telemetry` (`lines 268–272`), `run_frame_and_update` (`lines 559–567`), `ws_stream` (`lines 1424–1429`, `1497–1505`)
  - [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) — `TrackPlateState.should_run_ocr` (`line 140`), `ObjectTracker.update` (`lines 317–340`)
- **Problem:**
  1. `reset_camera` clears `tracker` and `_ocr_metrics`, yet leaves `self._plate_by_track`, `self._seen_classes_by_track`, `self.state["plate_records"]`, and `self.state["alerts"]` uncleared; and a camera client starting at `frame_idx > 0` bypasses `reset_tracking()` / `_fresh_ocr_metrics()`.
  2. If `frame_idx` steps backward without `reset()`, `elapsed = frame_idx - self.last_ocr_frame` goes negative, suppressing OCR updates until `frame_idx` recovers.
  3. Non-vehicle `track_history` entries (`person`, `bicycle`) and `total_tracks_seen` are never pruned when `len(track_plate_cache) > 500` evicts stale vehicle entries.
- **Reproduction Evidence ([defect_reproductions.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/defect_reproductions.json)):**
  - `after_reset_camera_plate_records_remaining = 1` (with `total_plate_detections = 0`); `backward_frame_idx_without_reset_suppressed_ocr = true`; `non_vehicle_track_history_len = 1105` and `total_tracks_seen_len = 1105` across `frame_idx=0..2000`.
- **Proposed Minimal Correction:** Clear `_plate_by_track`, `_seen_classes_by_track`, and `state["plate_records"]` in `reset_camera` (and on fresh `_camera_consumer` start when `processed == 0`), clamp negative `elapsed` in `should_run_ocr`, and prune stale non-vehicle `track_history` entries by age.

---

### Finding D-08 — API `ocr_success_rate` Conflates Cached Frame Re-Emissions & `/api/health` Drops Engine GPU Counters

- **Classification:** `Remaining confirmed defect`
- **Location:** [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) — `_build_ocr_telemetry` (`lines 243–266`), `_sync_hardware_state` (`lines 310–333`)
- **Problem:** `ocr_success_rate = confirmed_reads / total_plate_detections` mixes repeated cached frame detections (`confirmed_reads = 17` vs `total_plate_detections = 32` while `unique_plates_processed = 1` and `total_ocr_attempts = 8`), and `ocr_execution_stats` returned by `AIVisionPipeline.get_system_info()` (`det_gpu_calls`, `rec_gpu_calls`, fallbacks) is discarded in `_sync_hardware_state`.
- **Reproduction Evidence ([defect_reproductions.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_0/defect_reproductions.json)):**
  - After 15 video frames: `total_plate_detections = 32`, `total_ocr_attempts = 8`, `cached_ocr_hits = 24`, `confirmed_reads = 17`, `rejected_unreadable = 15`, `unique_plates_processed = 1`, `ocr_success_rate = 0.5312`.
- **Proposed Minimal Correction:** Preserve all existing API keys for backward compatibility, clearly define `ocr_success_rate` vs attempt/unique rates, and optionally surface additive `ocr_execution_stats` if approved in F2.4.

---

## 5. Potential Issues Requiring Further Reproduction & Existing Test Gaps

### 5.1 Potential Issues

1. **Unserialized Concurrent Calls Directly to `NumberPlateOCR.recognize()` (`src/ocr_engine.py`, lines `152–200`, `694`, `1349–1468`):** Protected in `backend/server.py` by `runtime._infer_lock`, but direct concurrent callers share mutable `_BoundedDetPreProcess.last_*`, `self._clahe`, and cumulative `d0 -> d1` adapter counter deltas without a lock inside `NumberPlateOCR`.
2. **Stationary Unreadable/Uncertain Track Retry Horizon (`src/object_tracker.py`, lines `129–170`):** Unreadable tracks retry every `ocr_interval // 2` frames (`Track 4`: `13` calls over 75 frames) without a hard cap on 1,000+ frame stationary streams.
3. **`ocr_runtime="auto"` with `strict_gpu=True` Exception Guard (`src/ocr_engine.py`, line `965`) & ORT-Fallback Pass Counter (`lines 1388–1396`):** Line `965` checks `rt == "ov_gpu"` instead of `target == "GPU"`; `AIVisionPipeline` always sets `ocr_runtime="ov_gpu"` for `INTEL_GPU`.
4. **OpenVINO `InferRequest` Tensor Slice Aliasing (`src/ocr_engine.py`, lines `468–522`) & Minor Native Heap Growth (`+12.39 MB` over 3 OCR cycles):** Output slices borrow OpenVINO tensor memory until consumed by postprocessing.

### 5.2 Existing Test Coverage Gaps

Existing tests (`tests/*.py`) cover GPU bucketing, ORT=0/CTC parity, E5b accuracy, `INTEL_GPU` backend switches, and basic E2E flows, but **lack regression assertions** for: negative-cache reuse (`D1`), crop MAE retriggering, gated-skip exclusion from `ocr_calls_made`, per-call OCR P95 calculation, `AIVisionPipeline` teardown without `gc.collect()`, `realtime` ROI-skip `cache_hits` parity, and `reset_camera` state cleanup.

---

## 6. Recommended Implementation Order for Phase F2.4

1. **Stage F2.4-1 — Session Boundaries & Deterministic Cleanup (Safest Infrastructure Win):**
   - Replace strong back-references in `ImageProcessor` / `VideoProcessor` with `weakref.proxy` (breaking ref cycle) and implement `.close()` on `_OpenVINOOCRSessAdapter`, `NumberPlateOCR`, and `AIVisionPipeline`; invoke `pipe.close()` in `VisionGuardRuntime.update_settings()` and isolate mutable per-call state inside `NumberPlateOCR.recognize()`.
2. **Stage F2.4-2 — Cache & Retry Accounting Semantics:**
   - Separate gated skips (`execution_backend == "skipped"`) from real OCR executions (`ocr_calls_made`, `TrackPlateState.ocr_calls`); add crop-signature `MAE` visual-change retrigger & `best_crop_sharpness == 0.0` handling + negative `elapsed` clamp; unify `execution_backend="cached"`, `status`, and `st.cache_hits` across positive/negative/`realtime` ROI-skip paths; bound non-vehicle `track_history`.
3. **Stage F2.4-3 — Telemetry Precision & Reset Consistency:**
   - Reset `warmup` bucket counts cleanly post-warmup; collect individual per-attempt OCR latencies instead of frame-averaged `ocr_ms / ocr_calls_made`; clear `_plate_by_track`/`plate_records` cleanly on `reset_camera` & fresh camera start without changing existing API schema keys.
4. **Stage F2.4-4 — Unit + GPU Regression Tests & Full E2E Revalidation:**
   - Add dedicated tests covering every fixed invariant above, verify `75`-crop & `75`-frame parity (`0` diffs, `100%` GPU, `0` fallbacks, `0` ORT sessions), and verify live server health.

---

## 7. Mandatory Stop Notice

This concludes **Phase F2.4 — Stage 0 (Read-Only Audit)**. Zero production files were modified. Implementation of F2.4 will begin **only after explicit user approval** of this report and plan.

