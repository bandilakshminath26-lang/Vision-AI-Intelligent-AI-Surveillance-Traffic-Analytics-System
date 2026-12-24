# VisionGuard — Phase F2.1: GPU Execution Integrity & DBNet Preprocessing Report

**Date:** 2026-12-07  
**Subphase:** F2.1 ONLY (GPU Execution Integrity, Telemetry Truthfulness & DBNet Preprocessing)  
**Environment:** Windows 11 | Python 3.11.18 (`.venv`) | OpenVINO 2026.5.0 | Intel Core i7-13620H | Intel UHD Integrated Graphics (`GPU.0`)  

---

## 1. Problem

During the Phase F.1 read-only audit, profiling showed that **PP-OCRv4 DBNet (`text_det`) was silently falling back to OpenVINO CPU execution** on wide crops (`24.56%` in F1.3; **`29.67%` in the matched F2.1 pre-fix baseline**) despite VisionGuard reporting `"OpenVINO GPU.0 FP32/FP16 (PP-OCRv4)"` and `fallback_used=False`. CRNN (`text_rec`) also hit occasional CPU fallback on inputs wider than `480 px` (`0.62%` in F2.1 pre-fix baseline).

This created two integrity failures:
1. **Silent OpenVINO CPU execution inside the GPU OCR pipeline:** Wide tensors outside compiled static OpenVINO GPU shapes (`(1, 3, 192, 352)`, `(1, 3, 352, 352)`, `(1, 3, 416, 416)`) routed through `_get_cpu_fallback_req()` on CPU.
2. **Misleading telemetry:** `OCRResult` and `/api/health` (`get_system_info()`) reported GPU execution with `fallback_used=False` even when CPU fallback executed.

---

## 2. Root Cause

Inspection of `rapidocr_onnxruntime==1.4.4` (`ch_ppocr_det/text_detect.py` and `ch_ppocr_det/utils.py`) verified two exact causes:

1. **`DetPreProcess` ignores configured `limit_side_len` when `limit_type="max"`:**  
   In `TextDetector.get_preprocess()`, passing `det_limit_side_len=320` or `384` with `det_limit_type="max"` is ignored; `rapidocr_onnxruntime` forces `960 / 1500 / 2000 px` caps instead. Wide license-plate crops resized above `352 px` (up to `896 px` wide across 21 off-bucket shapes from `160..224 x 384..896`) and missed the compiled DBNet OpenVINO GPU buckets (`(1, 3, 192, 352)`, `(1, 3, 352, 352)`, `(1, 3, 416, 416)`).
2. **Missing per-call & cumulative GPU/CPU telemetry propagation:**  
   `_OpenVINOOCRSessAdapter` silently fell back via `_get_cpu_fallback_req()` without exposing cumulative GPU/CPU counters, per-call execution backend/device, or `strict_gpu` enforcement when `INTEL_GPU` was explicitly requested.

### Rejected Alternative (Tested & Reverted)
- Aspect-preserving letterbox resize + `BORDER_REPLICATE` bottom/right mod-32 padding inside `DetPreProcess` was tested before settling on bounded direct scaling and rejected: clean 25-crop exact accuracy dropped from **`23/25` (`92.0%`) to `17/25` (`68.0%`, `CER 0.0909`)** because RapidOCR's `DBPostProcess` maps normalized box coordinates assuming the full tensor dimensions `(H, W)` correspond directly to `(ori_h, ori_w)`.

---

## 3. Files Changed

### Modified (Phase F2.1 scope)
- [`src/ocr_engine.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) — Added bounded DBNet preprocessing, honest per-call/cumulative GPU vs CPU execution tracking, and `strict_gpu` / fallback reporting.
- [`src/pipeline.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) — Passes `strict_gpu=(self.requested_backend == "INTEL_GPU")` into `NumberPlateOCR` and surfaces `ocr_last_device` and `ocr_execution_stats` in `get_system_info()`.

### Added
- [`tests/test_f2_1_gpu_execution_integrity.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_gpu_execution_integrity.py) — Dedicated Phase F2.1 regression and GPU/CPU telemetry verification suite.
- [`documentation/PHASE_F2_1_GPU_EXECUTION_INTEGRITY_REPORT.md`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/documentation/PHASE_F2_1_GPU_EXECUTION_INTEGRITY_REPORT.md) — This report.

### Git Diff Summary
Note that `HEAD` (`3964069`) precedes uncommitted Phase E work, so `git diff --stat` reflects combined uncommitted Phase E + Phase F2.1 edits in the working tree:
- `src/ocr_engine.py | 779 +++++++++++++++++++++++++++++++++++++++++++++++++++---`
- `src/pipeline.py   |  51 +++-`
- Combined summary across those 2 files: `2 files changed, 783 insertions(+), 47 deletions(-)`

Pre-existing uncommitted Phase E files (`backend/server.py`, `frontend/...`, `src/object_tracker.py`, `tests/test_intel_gpu_backend.py`) and all YOLO26 / PP-OCRv4 model weights were preserved untouched during F2.1.

---

## 4. Implementation Details

1. **Bounded DBNet Preprocessing (`_BoundedDetPreProcess` & `_install_bounded_det_preprocess()`):**
   - Replaces RapidOCR's unconstrained `get_preprocess` behavior so input dimensions are strictly bounded to `<= max_side` (`cv2.INTER_AREA` downscaling) with mod-32 alignment (`<= 320 px` in balanced mode, matching compiled GPU bucket `(1, 3, 192, 352)` / `(1, 3, 352, 352)`).
   - Installed via `_install_bounded_det_preprocess()` both in `NumberPlateOCR.__init__()` and `_fallback_to_ort_cpu()` so fallback paths remain dimensionally safe too.

2. **OpenVINO Session Adapter Instrumentation (`_OpenVINOOCRSessAdapter`):**
   - Added execution mode & counters: `allow_cpu_fallback`, `gpu_bucket_calls`, `cpu_fallback_calls`, `ov_cpu_calls`, `failed_calls`, `last_call_backend`, `last_call_device`, and `last_bucket_shape`.

3. **Pipeline & OCR Telemetry Truthfulness (`NumberPlateOCR`, `OCRResult`, `AIVisionPipeline`):**
   - `NumberPlateOCR` tracks `_ov_det_adapter`, `_ov_rec_adapter`, `strict_gpu`, `det_gpu_calls`, `det_cpu_calls`, `det_cpu_fallback_calls`, `rec_gpu_calls`, `rec_cpu_calls`, `rec_cpu_fallback_calls`, `ort_cpu_calls`, `failed_calls`, and `fallback_count`, exposed via `get_execution_stats()`.
   - `OCRResult` records `execution_backend`, `execution_device`, `det_backend`, `rec_backend`, and `used_cpu_fallback`.
   - When an off-bucket CPU fallback occurs (in non-strict/allow-fallback paths), both `OCRResult` and `execution_device_label` / `fallback_used` report CPU execution explicitly instead of claiming GPU.
   - `AIVisionPipeline` initializes `NumberPlateOCR` with `strict_gpu=(self.requested_backend == "INTEL_GPU")` and exposes `ocr_last_device` and `ocr_execution_stats` inside `get_system_info()`.

---

## 5. Verification & Test Results (Post-Final Edit)

| Suite / Command | Latest Observed Result | Notes |
|---|---|---|
| `tests/test_f2_1_gpu_execution_integrity.py` (`task-3215`) | **4 / 4 PASSED** | Verified `test_bounded_det_preprocess_enforces_max_side`, `test_invalid_crops_and_cpu_telemetry`, `test_strict_intel_gpu_and_auto_cpu_modes`, `test_gpu_all_buckets_crop_variants_and_off_bucket_telemetry` |
| `tests/test_ocr_phase_e.py` (`task-3215`) | **7 / 7 PASSED** | Full Phase E OCR functionality & validation suite |
| `tests/test_system.py` (`task-3215`) | **6 / 6 PASSED** | Core system integration checks |
| `tests/test_visionguard_api.py` (`task-3215`) | **5 / 5 PASSED** | FastAPI API endpoints & health/telemetry schema checks |
| `tests/test_intel_gpu_backend.py` (`task-3215` -> `task-3226`) | **`task-3215`: 3 / 4 passed (1 failed)** <br> **`task-3226` retry: 4 / 4 PASSED** | In `task-3215`, `test_frontend_dist_and_api_intel_gpu_default_e2e` failed at line 294 during `ThreadPoolExecutor(max_workers=3)` uploading the same filename concurrently due to a pre-existing filename overwrite race in [`backend/server.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py#L900-L901) (`save_p.write_bytes(raw_bytes)` / `load_image_bgr(save_p)`). Left untouched per F2.1 scope (scheduled for F2.4); passed `4/4` on clean re-run in `task-3226`. |

---

## 6. Before / After Execution & Tensor Measurements

Combined workload measured across: `25x3` GT crop variants (clean, low_light, motion_blur), `5` multi-plate images, `54` DataCluster test images, and `multi_vehicle_indian_street_gt.mp4`.

| Metric | Pre-F2.1 Baseline (`task-3177`) | Post-F2.1 Final (`task-3226` & `task-3246`) | Change |
|---|---:|---:|---|
| DBNet (`det`) total calls | `246` | `249` | — |
| DBNet GPU bucket calls | `173` (`70.33%`) | **`249` (`100.00%`)** | **`+29.67 pp` GPU coverage** |
| DBNet CPU fallback calls | **`73` (`29.67%`)** | **`0` (`0.00%`)** | **Eliminated (`-73` calls)** |
| DBNet input tensor shapes | `21` off-bucket CPU shapes (`160..224 x 384..896`) + 2 GPU buckets (`192x352`: 151, `352x352`: 22) | `18` bounded mod-32 shapes all `<= 224 x 320` -> 100% routed to 2 GPU buckets: `(1, 3, 192, 352)`: `227`, `(1, 3, 352, 352)`: `22` | Zero off-bucket shapes |
| CRNN (`rec`) GPU vs CPU fallback | `325` boxes: `323` GPU (`99.38%`), **`2` CPU fallbacks (`0.62%`: `(1,48,553)`, `(1,48,535)`)** | **`256` calls (`312` boxes): `256` GPU (`100.00%`), `0` CPU fallbacks (`0.00%`)** (buckets: `(1, 3, 48, 320)`: 250 calls / 306 boxes; `(1, 3, 48, 480)`: 6 calls / 6 boxes) | **`+0.62 pp` -> `100.00%` GPU coverage** |
| `ort_cpu_calls` / `failed_calls` / `fallback_used` | `fallback_used=False` (misreported) | `0` / `0` / `False` (truthful) | Honest telemetry enforced |

*Note on observed DBNet input shapes (`task-3246`, all 249 calls):*  
`in=(1,3,128,192)`: 44, `(1,3,128,320)`: 42, `(1,3,192,320)`: 20, `(1,3,160,192)`: 19, `(1,3,160,320)`: 18, `(1,3,96,192)`: 18, `(1,3,96,320)`: 17, `(1,3,224,320)`: 12, `(1,3,160,224)`: 11, `(1,3,160,256)`: 10, `(1,3,160,96)`: 8, `(1,3,224,288)`: 8, `(1,3,128,256)`: 6, `(1,3,192,288)`: 5, `(1,3,160,160)`: 4, `(1,3,192,224)`: 3, `(1,3,224,256)`: 2, `(1,3,160,128)`: 2.

---

## 7. OCR Accuracy Comparison (25 GT Plate Crops x 3 Conditions)

| Condition | Pre-F2.1 Exact (`task-3177`) | Post-F2.1 Exact (`task-3226`) | Pre-F2.1 Raw Exact | Post-F2.1 Raw Exact | Pre-F2.1 CER | Post-F2.1 CER |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | `23 / 25` (`92.0%`) | **`23 / 25` (`92.0%`)** | `22 / 25` (`88.0%`) | `22 / 25` (`88.0%`) | `0.0390` | `0.0390` |
| `low_light` | `20 / 25` (`80.0%`) | `19 / 25` (`76.0%`) | `19 / 25` (`76.0%`) | `18 / 25` (`72.0%`) | `0.1688` | `0.1732` |
| `motion_blur` | `20 / 25` (`80.0%`) | **`20 / 25` (`80.0%`)** | `19 / 25` (`76.0%`) | `19 / 25` (`76.0%`) | `0.1645` | `0.1645` |

- **Clean and motion-blur accuracy remained completely unchanged** (`23/25` and `20/25`, identical CERs `0.0390` and `0.1645`).
- **Low-light trade-off disclosed:** Synthetic `low_light` shifted by 1 crop (`20/25 -> 19/25`, `WB42AX7446 -> WB22AX7446`, `CER 0.1688 -> 0.1732`) because wide DBNet crops previously received full-res CPU fallback (`~672 px` wide) rather than `<= 320 px` `INTER_AREA` downscaled GPU inference.

---

## 8. Memory Comparison

- **Post-F2.1 Process RSS Trajectory (`task-3238`, balanced `INTEL_GPU`):**
  - Process startup (before pipeline load): **`250.20 MB`**
  - After `pipe.warmup()`: **`885.54 MB`**
  - After `25x3` GT crop evaluations: **`902.75 MB`** (`+17.21 MB` over warmup)
  - After `5` multi-plate images + `54` DataCluster images + `multi_vehicle_indian_street_gt.mp4` + `gc.collect()`: **`948.91 MB`** (`+63.37 MB` over warmup)
- **Pre-F2.1 vs Post-F2.1 note:** Matched per-stage RSS was not captured in the `task-3177` F2.1 baseline run, so no pre/post RSS delta is claimed here. Memory hygiene (unbounded crop/track/plate caches, OpenVINO inference request caching, and RSS stabilization under sustained load) is the dedicated objective of **F2.2 / F2.4**.

---

## 9. Performance Comparison

*Power note:* Both runs executed on battery (`task-3177`: `{'battery_status': 1, 'charge_pct': 63}`; `task-3226`: `{'battery_status': 1, 'charge_pct': 53}`).

| Workload | Metric | Pre-F2.1 (`task-3177`) | Post-F2.1 (`task-3226`) | Change |
|---|---|---:|---:|---:|
| `clean` (25 crops) | Mean / p50 / p95 (ms) | `167.17` / `132.96` / `359.03` | **`104.97` / `70.81` / `304.18`** | **`-37.2%` mean** (`-46.7%` p50) |
| `low_light` (25 crops) | Mean / p50 / p95 (ms) | `116.50` / `94.87` / `267.48` | **`102.04` / `79.05` / `212.98`** | **`-12.4%` mean** (`-16.7%` p50) |
| `motion_blur` (25 crops) | Mean / p50 / p95 (ms) | `85.83` / `73.04` / `161.46` | **`83.21` / `61.16` / `200.83`** | **`-3.1%` mean** (`-16.3%` p50) |
| 5 multi-plate full images | Mean total / Mean OCR (ms) | `465.46` / `194.66` | **`441.43` / `165.01`** | **`-5.2%` total / `-15.2%` OCR** |

---

## 10. Known Limitations (Deferred Beyond F2.1)

1. **Duplicate-filename upload race (`backend/server.py` lines 900–901):** Exposed under concurrent same-filename requests in `test_intel_gpu_backend.py` line 294 during `task-3215`; left untouched in F2.1 (scoped for F2.4).
2. **Thread safety / lock granularity & memory growth (F2.2 / F2.4):** Bounded caches, session lock hygiene, and sustained-load RSS leak prevention remain queued for subsequent F2 subphases (`F2.2+`).
3. **1-crop low-light sensitivity (`WB42AX7446 -> WB22AX7446`):** Trade-off from removing silent full-res CPU fallback on wide DBNet crops in favor of strict `<= 320 px` GPU bucket execution.
