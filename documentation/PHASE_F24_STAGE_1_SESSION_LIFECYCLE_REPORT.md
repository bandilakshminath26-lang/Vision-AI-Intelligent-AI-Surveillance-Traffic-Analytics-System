# VisionGuard Phase F2.4-1 — Controlled Session Lifecycle & Deterministic Cleanup Report

**Date:** 2026-12-08  
**Project:** AI-VISION-SYSTEM (VisionGuard)  
**Git HEAD (`AI-VISION-SYSTEM`):** `3964069bcb96d63f574a52c819a2b636dda11f28`  
**Scope:** Authorized Phase F2.4-1 only (`D1` weakref processor cycle fix, `D2` idempotent `.close()`, `D3` `VisionGuardRuntime.update_settings()` safe teardown, `D4` direct concurrent `NumberPlateOCR.recognize()` reproduction & minimal thread-state isolation). F2.4-2, F2.4-3, and F2.4-4 were **not** started.  
**Power Condition:** All probes, parity validations, lifecycle tests, and regression suites executed sequentially on **AC Power** (`PowerLineStatus=Online`, `Win32_Battery.BatteryStatus = 2`, charge `100%`).

---

## 1. Root Cause & Implemented Changes

### 1.1 Root Cause Verification (`D1` / `D2` / `D4`)

Before modifying production code, Stage 1 probes ([baseline_d4_and_referrers.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_1/baseline_d4_and_referrers.json) and `task-4134`) proved:
1. **Reference Cycle Root Cause:** `gc.get_referrers(pipe)` returned strictly `['ImageProcessor', 'VideoProcessor']`. Manually breaking only `pipe.image_processor` and `pipe.video_processor` back-references immediately caused `del pipe` (without `gc.collect()`) to drop `AIVisionPipeline`, `NumberPlateOCR`, `ov.Core` (`3`), `ov.InferRequest` (`7`), and Ultralytics wrappers to `0`.
2. **D4 Direct Concurrency Race Root Cause:** Running `40` concurrent `ocr.recognize()` calls across 4 threads on one `NumberPlateOCR` instance reproduced severe shared mutable-state races:
   - `reported_ocr_det_gpu_calls = 140` vs `actual_det_adapter_gpu_calls = 40` (**`det_counter_drift = +100`**).
   - `reported_ocr_rec_gpu_calls = 100` vs `actual_rec_adapter_gpu_calls = 40` (**`rec_counter_drift = +60`**).
   - **`30/40` metadata mismatches** across `det_input_hw` / `det_tensor_shape` / `det_bucket_shape` due to shared `_BoundedDetPreProcess.last_*` and adapter `last_*` fields (`text_mismatches = 0`).

### 1.2 Implemented Changes

- **`D1` — Break Processor Reference Cycles ([src/image_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/image_processor.py), [src/video_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/video_processor.py)):**
  - Replaced strong `self.pipeline = pipeline` references with non-owning `self._pipeline_ref = weakref.ref(pipeline)` and `@property def pipeline(self)`, raising a clear `RuntimeError` if the parent `AIVisionPipeline` is closed or garbage-collected.
- **`D2` — Idempotent Deterministic Cleanup ([src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py), [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py)):**
  - `_OpenVINOOCRSessAdapter.close()`: Acquires `threading.RLock()` (`self._infer_lock`) so active `.infer()` calls finish cleanly, sets `_closed = True`, clears `_reqs`, `_cpu_fb_req`, and `core`. Closed adapter calls raise `RuntimeError`.
  - `NumberPlateOCR.close()` + `__enter__`/`__exit__`: Uses `self._lifecycle_cond` (`_active_calls` / `_closing`) to wait until all in-flight `warmup()`/`recognize()` calls finish before tearing down RapidOCR wrapper refs, closing owned adapters in order, snapshots bucket metadata (`_closed_bucket_snapshot`) so `get_execution_stats()` remains valid post-close, clears `_ov_*_adapter`, `_engine`, `_det_preprocess_op`, and `_clahe`. Added partial-init cleanup (`created_adapters` closed + local `shared_core` cleared on exception) and `_fallback_to_ort_cpu()` cleanup.
  - `AIVisionPipeline.close()` + `__enter__`/`__exit__`: Uses `self._lifecycle_cond` active-call gating, closes owned `ocr_engine`, clears Ultralytics `predictor`/`ov_compiled_model`/`model` references via `_release_yolo_detector()`, clears tracker dicts, sets component refs to `None`, handles partial constructor failure via `except Exception: self.close(); raise`, and rejects post-close `process_frame()`, `process_image()`, `process_video()`, `warmup()`, and `reset_tracking()` with `RuntimeError`.
- **`D3` — Safe Runtime Settings Teardown ([backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py)):**
  - Updated `VisionGuardRuntime.ensure_pipeline()` to call `pipe.close()` if `pipe.warmup()` raises.
  - Updated `VisionGuardRuntime.update_settings()` to hold `self._infer_lock`, extract `old_pipe = self.pipeline; self.pipeline = None` inside `self._lock`, invoke `old_pipe.close()` deterministically **outside `self._lock`** (zero deadlock risk with snapshot readers and no `gc.collect()` reliance), and cleanly roll back/restore previous working settings on initialization failure.
- **`D4` — Minimal Thread-State Isolation ([src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py)):**
  - Switched `_BoundedDetPreProcess` (`last_input_hw`, `last_output_hw`, `last_aspect_distortion_pct`) to per-thread `threading.local()` properties.
  - Added per-thread `cv2.CLAHE` cache (`_get_clahe()` via `self._clahe_tls`).
  - Added per-thread counters & shape tracking on `_OpenVINOOCRSessAdapter` (`_tls`, `get_thread_counters()`, `get_thread_last_shapes()`) updated under `_infer_lock`, plus a fast `self._stats_lock` around shared `NumberPlateOCR` stats updates — eliminating cross-thread drift without serializing preprocessing.
- **Dedicated Regression Test Suite Added:** [tests/test_f2_4_1_session_lifecycle.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_4_1_session_lifecycle.py).

---

## 2. Modified Files & SHA-256 Checksums (Before / After)

| File | Pre-Stage-1 SHA-256 | Post-Stage-1 SHA-256 | Status |
| --- | --- | --- | --- |
| [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) | `f3536386787c2b7b0c46a811613533eb878ff5c36f55c2ea212b30e263c2cb95` | `9d36d64db63383ed083ddebb069cb87db8b58499b528958323c15bddd5a12468` | Modified (`D2`) |
| [src/image_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/image_processor.py) | `7b9a05b2cd464cb1c166b0d286aed1b37310bfd768f68691936df8fdef25d577` | `5fb3d29067addef884a94f38ae0d5688d33930a7f76385e137824e341d60edf4` | Modified (`D1`) |
| [src/video_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/video_processor.py) | `2fd8be4a16e39c06e8e8cf5a26059d874e6a5c71fc3d41fb6741ef31c96b3a9d` | `28ca644e1fcc04a56d1d2caa765e772e26184c1d5f5ad347d16e878dffa89bd9` | Modified (`D1`) |
| [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) | `ff26fe3f542e332dd493a2f402303cffcd61ce8adab9adf9e2f874941922225a` | `b5845b280c660d8975769b71ffa08e15e1d422e8332155c8b32b82deb65034b5` | Modified (`D2`, `D4`) |
| [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) | `a37dd6b101e1a39ad735179f9e537e0bd04335a5c72f3378fd94779f7a631849` | `06335b56e2140220aba5d0c676c1d3b228c21901bd516c11ad9de5e28994b9e2` | Modified (`D3`) |
| [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) | `838ab68a6d72447c4e37d13149ef91dc96d0d2112a6f66eb1fea8ddc058826cf` | `838ab68a6d72447c4e37d13149ef91dc96d0d2112a6f66eb1fea8ddc058826cf` | Unchanged |
| [src/accel_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/accel_backend.py) | `ec6205d27e19606c27637633f32ed3be75f83228f3a094506190d37c67c65436` | `ec6205d27e19606c27637633f32ed3be75f83228f3a094506190d37c67c65436` | Unchanged |

---

## 3. Session Lifecycle Verification (3 Repeated Cycles Without `gc.collect()`)

Source: [stage1_lifecycle_and_d4.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_1/stage1_lifecycle_and_d4.json)

| Cycle & Checkpoint | `AIVisionPipeline` | `NumberPlateOCR` | Adapters (`ov_ocr`) | `ov.Core` | `ov.InferRequest` | ORT Sessions | Working Set (`ws_mb`) | USS (`uss_mb`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Cycle 1 — Before Init** | `0` | `0` | `0` | `0` | `0` | `0` | `840.82` | `721.71` |
| **Cycle 1 — After Init + Warmup + Infer** | `1` | `1` | `2` | `3` | `7` | `0` | `1132.10` | `1000.10` |
| **Cycle 1 — After `.close()`** | `1` | **`0`** | **`0`** | **`0`** | **`0`** | `0` | `901.45` (`-230.65`) | `782.20` (`-217.90`) |
| **Cycle 1 — After `del pipe` (Pre-GC)** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | `0` | `902.19` | `782.20` |
| **Cycle 1 — After `gc.collect()`** | `0` | `0` | `0` | `0` | `0` | `0` | `902.18` | `782.19` |
| **Cycle 2 — Before Init** | `0` | `0` | `0` | `0` | `0` | `0` | `902.18` | `782.19` |
| **Cycle 2 — After Init + Warmup + Infer** | `1` | `1` | `2` | `3` | `7` | `0` | `1124.97` | `993.18` |
| **Cycle 2 — After `.close()`** | `1` | **`0`** | **`0`** | **`0`** | **`0`** | `0` | `910.59` (`-214.38`) | `791.34` (`-201.84`) |
| **Cycle 2 — After `del pipe` (Pre-GC)** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | `0` | `911.32` | `791.34` |
| **Cycle 2 — After `gc.collect()`** | `0` | `0` | `0` | `0` | `0` | `0` | `911.31` | `791.33` |
| **Cycle 3 — Before Init** | `0` | `0` | `0` | `0` | `0` | `0` | `911.31` | `791.33` |
| **Cycle 3 — After Init + Warmup + Infer** | `1` | `1` | `2` | `3` | `7` | `0` | `1159.47` | `1027.44` |
| **Cycle 3 — After `.close()`** | `1` | **`0`** | **`0`** | **`0`** | **`0`** | `0` | `916.03` (`-243.44`) | `796.65` (`-230.79`) |
| **Cycle 3 — After `del pipe` (Pre-GC)** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | `0` | `916.64` | `796.65` |
| **Cycle 3 — After `gc.collect()`** | `0` | `0` | `0` | `0` | `0` | `0` | `916.52` | `796.53` |

- **Key Result:** Immediately on `.close()`, every OpenVINO GPU `ov.Core` (`3 → 0`), `ov.InferRequest` (`7 → 0`), adapter (`2 → 0`), and `NumberPlateOCR` (`1 → 0`) was destroyed deterministically (`~202–231 MB` USS freed before `del pipe`), and immediately after `del pipe` **prior to `gc.collect()`**, `AIVisionPipeline` dropped to **`0`** in all 3 cycles (`gc.collect()` freed `0` additional objects).
- Also verified in `tests/test_f2_4_1_session_lifecycle.py`: dropping `pipe` *without* calling `.close()` immediately freed `AIVisionPipeline`, `ov.Core`, and `ov.InferRequest` to `0` (`no gc.collect()` needed); repeated `.close()`, partial-init failures (`PlateDetector` and `rec` adapter failures), active-inference `ocr.close()` blocking until `recognize()` exited, and `POST /api/settings` replacement + invalid settings rollback all passed cleanly.

---

## 4. D4 Concurrency Reproduction Before vs After (`4` Threads, `40` Calls)

| Metric | Before Fix ([baseline_d4_and_referrers.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_1/baseline_d4_and_referrers.json)) | After Stage 1 Fix ([stage1_lifecycle_and_d4.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_1/stage1_lifecycle_and_d4.json)) |
| --- | --- | --- |
| Concurrent Calls | `40` | `40` |
| Actual DBNet GPU Adapter Calls | `40` | `40` |
| Reported `ocr.det_gpu_calls` (`Drift`) | `140` (**`+100`**) | **`40`** (**`0` drift**) |
| Actual CRNN GPU Adapter Calls | `40` | `40` |
| Reported `ocr.rec_gpu_calls` (`Drift`) | `100` (**`+60`**) | **`40`** (**`0` drift**) |
| Per-Call Metadata Mismatches | **`30 / 40`** | **`0 / 40`** |
| Text Mismatches vs Single-Thread | `0 / 40` | **`0 / 40`** |

---

## 5. Image, Video, OCR Parity, GPU Integrity & Model Verification

Source: [stage1_parity_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_1/stage1_parity_metrics.json)

### 5.1 Image & Video Functionality

- **Image Processing (`test_processor_weakref_and_functional_image_video`):** `img_proc.process(Datacluster_number_plates (22).jpg)` detected `TN18D1866` cleanly.
- **75-Frame Street Video (`pipe.process_video(multi_vehicle_indian_street_gt.mp4)`):**
  - `processed_frames = 75`, `processing_fps = 6.17`, `mean_frame_latency_ms = 153.37`, `total_ocr_calls = 31`, `ocr_calls_saved_by_cache = 159`, `recognized_plates = {'1': 'KL35F4337', '3': 'KL34A465', '5': 'KL35', '14': 'KL34A465'}`, `active_backend = "INTEL_GPU"`, `det_gpu_coverage_pct = 100.0`, `rec_gpu_coverage_pct = 100.0`, `cpu_fallbacks = 0`.

### 5.2 Model, Dictionary & GPU Integrity Checksums

- **PP-OCRv4 `det.onnx` SHA-256:** `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9` (unchanged)
- **PP-OCRv4 `rec.onnx` SHA-256:** `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b` (unchanged)
- **CTC Dictionary (`character`):** `6,625` tokens, SHA-256 `7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b` (unchanged)
- **75-Crop OCR GPU Telemetry:** `det_gpu_calls = 88` (`100.0%`), `rec_gpu_calls = 90` (`100.0%`), `det_cpu_fallback_calls = 0`, `rec_cpu_fallback_calls = 0`, `ort_cpu_calls = 0`, `ort_sessions_live = 0`, `rejected_shapes_count = 0`, `fallback_used = false`, static buckets `[(1,3,192,352), (1,3,352,352), (1,3,416,416)]` & `[(1,3,48,320), (1,3,48,480)]`.

### 5.3 Sample-by-Sample OCR Parity (`0 / 75` Diffs vs Stage D `D3_complete.json`)

- **Clean:** `22/25` raw, **`23/25` repaired** (`CER = 0.0390`, `0/25` diffs vs D3)
- **Low-Light:** `19/25` raw, **`20/25` repaired** (`CER = 0.1688`, `0/25` diffs vs D3)
- **Motion-Blur:** `18/25` raw, **`20/25` repaired** (`CER = 0.1688`, `0/25` diffs vs D3)

| Idx | Ground Truth | Low-Light (`Pred == D3`) | Clean (`Pred == D3`) | Motion-Blur (`Pred == D3`) |
| --- | --- | --- | --- | --- |
| 0 | `KL34A465` | `""` (`match=True`) | `KL34A465` (`match=True`) | `KL34A465` (`match=True`) |
| 1 | `KL34A465` | `""` (`match=True`) | `""` (`match=True`) | `""` (`match=True`) |
| 2 | `KL34F` | `""` (`match=True`) | `KL34F` (`match=True`) | `""` (`match=True`) |
| 3 | `KL35F4337` | `KL35F4337` (`match=True`) | `KL35F4337` (`match=True`) | `KL35F4337` (`match=True`) |
| 4 | `KL35H5834` | `KL35H5834` (`match=True`) | `KL35H5834` (`match=True`) | `KL35H5834` (`match=True`) |
| 5 | `KL03S6894` | `""` (`match=True`) | `XL03S6894` (`match=True`) | `""` (`match=True`) |
| 6 | `UP84AE9889` | `UP84AE9889` (`match=True`) | `UP84AE9889` (`match=True`) | `UP84AE9889` (`match=True`) |
| 7 | `GJ01DY6855` | `GJ01DY6855` (`match=True`) | `GJ01DY6855` (`match=True`) | `6316153` (`match=True`) |
| 8 | `KL498262` | `KL498262` (`match=True`) | `KL498262` (`match=True`) | `KL498262` (`match=True`) |
| 9 | `WB42AX7446` | `WB42AX7446` (`match=True`) | `WB42AX7446` (`match=True`) | `WB42AX7446` (`match=True`) |
| 10 | `MP07L7524` | `MP07L7524` (`match=True`) | `MP07L7524` (`match=True`) | `MP07L7524` (`match=True`) |
| 11 | `MP04PA0434` | `MP04PA0434` (`match=True`) | `MP04PA0434` (`match=True`) | `""` (`match=True`) |
| 12 | `RJ11GB1829` | `RJ11GB1829` (`match=True`) | `RJ11GB1829` (`match=True`) | `RJ11GB1829` (`match=True`) |
| 13 | `KL41L7001` | `KL41L7001` (`match=True`) | `KL41L7001` (`match=True`) | `KL41L7001` (`match=True`) |
| 14 | `TN58D5353` | `TN58D5353` (`match=True`) | `TN58D5353` (`match=True`) | `TN58D5353` (`match=True`) |
| 15 | `KL07BX7197` | `KL07BX7197` (`match=True`) | `KL07BX7197` (`match=True`) | `KL07BX7197` (`match=True`) |
| 16 | `UP84AE6664` | `UP84AE6664` (`match=True`) | `UP84AE6664` (`match=True`) | `UP84AE6664` (`match=True`) |
| 17 | `KL10AG7249` | `KL10AG7249` (`match=True`) | `KL10AG7249` (`match=True`) | `KL10AG7249` (`match=True`) |
| 18 | `TN58AP5280` | `TN58AP5280` (`match=True`) | `TN58AP5280` (`match=True`) | `TN58AP5280` (`match=True`) |
| 19 | `DL3CD1210` | `DL3CD1210` (`match=True`) | `DL3CD1210` (`match=True`) | `DL3CD1210` (`match=True`) |
| 20 | `RJ11GB8850` | `RJ11GB8850` (`match=True`) | `RJ11GB8850` (`match=True`) | `RJ11GB8850` (`match=True`) |
| 21 | `MP13GA9462` | `MP13GA9462` (`match=True`) | `MP13GA9462` (`match=True`) | `MP13GA9462` (`match=True`) |
| 22 | `KA09C2763` | `KA09C2763` (`match=True`) | `KA09C2763` (`match=True`) | `KA09C2763` (`match=True`) |
| 23 | `MH18AA1002` | `MH18AA1002` (`match=True`) | `MH18AA1002` (`match=True`) | `MH18AA1002` (`match=True`) |
| 24 | `KA01AJ7533` | `XAOUTER` (`match=True`) | `KA01AJ7533` (`match=True`) | `KA01AJ7533` (`match=True`) |

---

## 6. Regression Test Suite Results (Post-Final Edit, AC Power)

| Test Suite | Result | Duration / Run Notes |
| --- | --- | --- |
| [tests/test_f2_4_1_session_lifecycle.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_4_1_session_lifecycle.py) | **PASS (`5/5`, exit `0`)** | Passed in `task-4194` (`131s`), `task-4200` (`112.74s`), and `task-4206` (`117.03s`) |
| [tests/test_f2_2_ocr_memory_hygiene.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_2_ocr_memory_hygiene.py) | **PASS (`4/4`, exit `0`)** | Passed in `task-4200` (`45.31s`) and `task-4206` (`38.34s`) |
| [tests/test_f2_1_2_e5b_integration.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_2_e5b_integration.py) | **PASS (`2/2`, exit `0`)** | Passed in `task-4200` (`39.0s`) and `task-4206` (`31.61s`) |
| [tests/test_f2_1_gpu_execution_integrity.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_gpu_execution_integrity.py) | **PASS (`4/4`, exit `0`)** | Passed in `task-4200` (`41.36s`) and `task-4206` (`33.85s`) |
| [tests/test_ocr_phase_e.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_ocr_phase_e.py) | **PASS (`7/7`, exit `0`)** | Passed in `task-4200` (`54.78s`) and `task-4206` (`47.90s`) |
| [tests/test_intel_gpu_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_intel_gpu_backend.py) | **PASS (`4/4`, exit `0` in `task-4213`)** | Passed all 4 test groups cleanly in standalone run (`task-4213`). *Note:* In two earlier batch runs (`task-4200`, `task-4206`), its 3-thread concurrent `POST /api/infer/image` call hit a pre-existing filename overwrite race in `backend/server.py:911-913` (`PIL.UnidentifiedImageError` reading the shared `dc_auto_image_000021_bMXgvtud5K.jpg` upload path on Windows/OneDrive — see Section 8). |
| [tests/test_system.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_system.py) | **PASS (`6/6`, exit `0`)** | Passed cleanly in `task-4213` |
| [tests/test_visionguard_api.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_visionguard_api.py) | **PASS (`5/5` groups, exit `0`)** | Passed cleanly in `task-4213` |

---

## 7. Exact Rollback Procedure

Backups saved prior to Stage 1 modification under:
`C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f24_stage_1_backup_20261208_2150\`

```powershell
$bdir = "C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f24_stage_1_backup_20261208_2150"
Copy-Item "$bdir\src_pipeline.py.pre_f24_1" "AI-VISION-SYSTEM\src\pipeline.py" -Force
Copy-Item "$bdir\src_image_processor.py.pre_f24_1" "AI-VISION-SYSTEM\src\image_processor.py" -Force
Copy-Item "$bdir\src_video_processor.py.pre_f24_1" "AI-VISION-SYSTEM\src\video_processor.py" -Force
Copy-Item "$bdir\src_ocr_engine.py.pre_f24_1" "AI-VISION-SYSTEM\src\ocr_engine.py" -Force
Copy-Item "$bdir\backend_server.py.pre_f24_1" "AI-VISION-SYSTEM\backend\server.py" -Force
Remove-Item "AI-VISION-SYSTEM\tests\test_f2_4_1_session_lifecycle.py" -ErrorAction SilentlyContinue
```

---

## 8. Unresolved Limitations (Outside Stage 1 Scope or Environmental)

1. **Pre-existing Same-Filename Concurrent Upload Collision in `backend/server.py` (`lines 911–913`):** In `infer_image()`, `save_p = up_dir / Path(file.filename).name` followed by `save_p.write_bytes(raw_bytes)` + `load_image_bgr(save_p)` has no per-request unique filename or in-memory decode, causing a timing-sensitive `PIL.UnidentifiedImageError` when multiple requests upload the exact same filename simultaneously (observed during `tests/test_intel_gpu_backend.py` batch runs `task-4200`/`task-4206`). Left untouched strictly to respect Stage 1 scope.
2. **Native C++ / OpenVINO Allocator Arena Retention (`+7–14 MB` across repeated cycles):** While 100% of Python `AIVisionPipeline`, `NumberPlateOCR`, `ov.Core`, and `ov.InferRequest` handles dropped deterministically to `0` before `gc.collect()`, process USS drifted modestly across 3 cycles (`721.71 → 782.20 → 791.34 → 796.65 MB`, tapering `+60.5 → +9.1 → +5.3 MB`) due to OpenVINO/Windows native heap arena retention.
3. **Traceback Frame Shell on Constructor Failure:** When `AIVisionPipeline.__init__` raises inside caller code, `.close()` immediately frees all `ov.Core` (`0`), `ov.InferRequest` (`0`), and OCR objects before unwinding, though the exception's own `__traceback__` frame retains the closed empty shell until the exception leaves scope / `gc.collect()` runs.
4. **Deferred to Stage F2.4-2 / F2.4-3 (Not Modified):** Gated skip counting (`skipped_too_small`/`skipped_severely_blurry`), crop MAE retrigger & `best_crop_sharpness == 0.0` retry, `realtime` ROI-skip `cache_hits` parity, per-attempt `avg_ocr_ms`/`p95_ocr_ms`, warmup bucket counter separation, and `reset_camera` state cleanup remain deferred per the mandatory Stage 1 stop rule.

---

## 9. Mandatory Stop Notice

Phase **F2.4-1 is complete**. Execution stops cleanly here awaiting explicit user review and approval before beginning F2.4-2.
