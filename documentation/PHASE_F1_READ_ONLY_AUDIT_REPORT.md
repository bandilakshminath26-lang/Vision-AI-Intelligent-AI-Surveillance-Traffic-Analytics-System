# VisionGuard — Phase F.1: Read-Only Technical Audit Report

**Audit Date:** 2026-12-07  
**Workspace:** `AI-VISION-SYSTEM` (Python `.venv` `3.11.18`, OpenVINO `2026.5.0-23836-f36b4c17f38-releases/2026/5`, `rapidocr-onnxruntime==1.4.4`, `onnxruntime==1.32.0`, Windows 11, Intel Core i7-13620H, Intel(R) UHD Graphics (iGPU), 15.70 GB RAM)  
**Pre-Phase-E Git HEAD:** `3964069` (*"Phase D Intel iGPU default activation and pre-Phase-E audit checkpoint"*)  
**Audit Scope:** Strictly read-only inspection (`Stage One`). Zero modifications to production source files, weights, configs, frontend assets, or tests.

---

## 1. Executive Summary

A read-only forensic inspection of the VisionGuard Phase E codebase, live Python object references (`gc.get_objects()`), memory counters (`WorkingSetSize` / `PrivateUsage` / `PeakWorkingSetSize`), OpenVINO static bucket tensor traces, CPU fallback logic, 10-minute stability logs, and cache/retry telemetry produced **five decisive findings**:

1. **Phase E Duplicate-ORT-Memory Hypothesis Partially Disproven (`ISSUE FOUND` in prior documentation + `CONFIRMED` smaller waste):** Contrary to `PHASE_E_OCR_OPTIMIZATION_REPORT.md` (§17/§18), `ch_PP-OCRv4_det_infer.onnx` and `ch_PP-OCRv4_rec_infer.onnx` ONNX Runtime CPU sessions are **NOT** permanently duplicated alongside OpenVINO GPU adapters—overwriting `self._engine.text_det.infer` and `self._engine.text_rec.session` already allows Python GC to reclaim them (`ort_live` drops from `3` to `1`). However, **`ch_ppocr_mobile_v2.0_cls_infer.onnx` (`OrtInferSession`) remains permanently resident (`ort_live = 1`)** even when `use_cls = False` (`balanced` / `realtime`), and `RapidOCR.__init__()` eagerly allocates all three ORT sessions (`+41.6 MB` transient RSS / `+37.7 MB` commit) before discarding `det` and `rec`. The real `+300–375 MB` steady/peak RAM increase (`292.1 MB` ORT OCR -> `643.7 MB` OV GPU OCR) is **Normal Model + OpenVINO Intel GPU Plugin / OpenCL / L0 Driver Memory**, not duplicate ORT sessions.
2. **Critical Silent Off-Bucket DBNet CPU Fallback (`ISSUE FOUND` — High Severity):** Because `rapidocr_onnxruntime`'s `TextDetector.get_preprocess()` checks `if self.limit_type == "min": ... else: 960/1500/2000`, passing `det_limit_side_len=320, det_limit_type="max"` **completely ignores `320` / `384`** and permits DBNet inputs up to `W = 896 px`. Empirically across real workloads (`25` GT crops + `47` DataCluster images + `75` video frames), **`24.56%` (`42 / 171`) of `balanced` DBNet calls** (`384..896 px`) and **`33.33%` (`20 / 60`) of `accuracy` DBNet+synthetic calls** silently fell back to OpenVINO CPU (`_get_cpu_fallback_req()`) while `execution_device_label` and `fallback_used` still claimed `"OpenVINO GPU.0 FP32/FP16 (PP-OCRv4)"` and `False`.
3. **Cache Hit Telemetry & Empty-Text Bypass Bug (`ISSUE FOUND` — Medium Severity):** Inside `TrackPlateState.should_run_ocr()`, returning `False` when `not self.best_text` increments `self.cache_hits += 1`, but `src/pipeline.py` (`if cached and cached.best_text:`) refuses to reuse empty text and falls through to call `ocr_engine.recognize()` anyway—causing **double-inconsistency** (`cache_hits` increments even though OCR actually executed, while `FrameResult.ocr_cache_hits` does not). Separately, `realtime` mode's ROI-skip cache increments `FrameResult.ocr_cache_hits` without incrementing `TrackPlateState.cache_hits`.
4. **Stability Evidence Incomplete for Leak Proof (`PARTIALLY VERIFIED`):** The 10-minute run (`phase_e_stability_10min.json`, `3,618` frames, `0` errors) proved zero crash drift through the real `AIVisionPipeline`, **but** measured only `WorkingSetSize` (`rss_mb`: `1159.1 -> 506.6 MB` as Windows trimmed standby working-set pages) rather than `PrivateUsage` (committed private bytes), and never logged `ocr_device`, `ocr_running_on_gpu`, `ocr_fallback_used`, `ocr_calls_made`, `ocr_cache_hits`, `ocr_retries`, or accuracy per checkpoint.
5. **F3 Four-Corner Perspective Prerequisite Check (`VERIFIED` Prerequisite Missing):** `src/plate_detector.py` (`YOLO` `task="detect"`) returns strictly axis-aligned `(x1, y1, x2, y2)` rectangles (`results[0].boxes.xyxy`), providing no OBB, mask, or 4-corner polygon coordinates; meanwhile `TextDetector` (`ch_PP-OCRv4_det`) outputs text-region 4-point boxes inside each cropped plate.

---

## 2. Baseline Workspace, Checksums & Current OCR Architecture (`VERIFIED`)

### 2.1 Git State & Uncommitted Phase E Working Tree
From `git status -s`, `git log -n 5 --oneline`, and `git diff --stat`:
- **Base Commit:** `3964069` (*"Phase D Intel iGPU default activation and pre-Phase-E audit checkpoint"*; prior checkpoints `6ab8fb7`, `bd29c5b`).
- **Modified Tracked Files (`758 insertions(+), 68 deletions(-)`):** `src/ocr_engine.py`, `src/object_tracker.py`, `src/pipeline.py`, `backend/server.py`, `frontend/src/App.jsx`, `frontend/src/components/LiveView.jsx`, `frontend/src/components/SecondaryViews.jsx`, `tests/test_intel_gpu_backend.py`.
- **Untracked Phase E Artifacts Preserved:** `tests/test_ocr_phase_e.py`, `scripts/exp_phase_e_ocr_ablations.py`, `scripts/exp_phase_e_ocr_baseline_and_eval.py`, `results/metrics/phase_e_*.{json,csv}`, `documentation/PHASE_E_OCR_OPTIMIZATION_REPORT.md`, plus local `frontend/dist/`, `models/benchmarks/`, `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/`, `models/object_detection/yolo26s_640_openvino_model/`.

### 2.2 Production & OCR Model Checksums (`SHA-256` First 16 Hex Chars Verified)

| Model Artifact | Size | SHA-256 Prefix | Role |
|---|---:|---|---|
| `models/object_detection/yolo26n.pt` | 5.54 MB | `9b09cc8bf347f0fc` | General COCO CPU / fallback PyTorch weights |
| `models/object_detection/yolo26s.pt` | 20.42 MB | `646f8bc3fe0a6568` | Accuracy-mode COCO PyTorch weights |
| `models/object_detection/yolo26n_640_openvino_model/yolo26n.bin` | 9.74 MB | `88e7bd3cdfa8d185` | Default `INTEL_GPU` object detector IR |
| `models/object_detection/yolo26s_640_openvino_model/yolo26s.bin` | 38.09 MB | `bda4c7cf861fa477` | Accuracy `INTEL_GPU` object detector IR |
| `models/number_plate/best.pt` | 20.28 MB | `5af05bed92129d9a` | Custom IURS plate detector (`exp6_yolo26s`) |
| `models/number_plate/best_416_openvino_model/best.bin` | 37.91 MB | `ece9774d8fc722e7` | Accuracy plate detector IR |
| `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best.pt` | 5.42 MB | `1363bb933f18dc5e` | Balanced/Real-Time plate detector `.pt` |
| `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best_416_openvino_model/best.bin` | 9.60 MB | `04458810d9f148a9` | Balanced/Real-Time `INTEL_GPU` plate IR |
| `.venv/.../ch_PP-OCRv4_det_infer.onnx` | 4.75 MB | `d2a7720d45a54257` | PP-OCRv4 DBNet text detector ONNX |
| `.venv/.../ch_PP-OCRv4_rec_infer.onnx` | 10.86 MB | `48fc40f24f6d2420` | PP-OCRv4 CRNN text recognizer ONNX |
| `.venv/.../ch_ppocr_mobile_v2.0_cls_infer.onnx` | 0.59 MB | `e47acedf663230f8` | PP-OCR angle classifier ONNX |

### 2.3 Active Execution Path & Runtime Configuration
Observed live on `GET /api/health` (`200 OK`):
- `settings`: `processing_mode="balanced"`, `object_model="auto"`, `accel_backend="INTEL_GPU"`, `tracker_type="bytetrack"`, `obj_conf=0.25`, `plate_conf=0.25`, `ocr_min_conf=0.45`, `ocr_interval=6`.
- `hardware`: `active_backend="INTEL_GPU"`, `object_detector_device="OpenVINO GPU.0 FP16"`, `plate_detector_device="OpenVINO GPU.0 FP16"`, `ocr_device="OpenVINO GPU.0 FP32/FP16 (PP-OCRv4)"`, `fallback_used=False`.
- Flow in `src/pipeline.py`: `ObjectDetector` -> `ObjectTracker.update()` -> `PlateDetector.detect_in_vehicle_rois_batched()` (+ selective full-frame) -> `associate_plate_to_vehicle()` -> `TrackPlateState.should_run_ocr(crop_bgr)` -> `NumberPlateOCR.recognize()` (`preprocess_crop()` + optional `dark_gamma_0.72` / `upscaled_plain` retry -> `RapidOCR` using `_OpenVINOOCRSessAdapter` for `det`/`rec` -> `validate_and_repair_indian_plate()`) -> `TrackPlateState.update()`.

---

## 3. F1.1 — ONNX Runtime Session Ownership & Memory Analysis

### 3.1 Inspected Ownership & Live `gc.get_objects()` Measurement
Inspection of `rapidocr_onnxruntime` (`RapidOCR.__init__`, `OrtInferSession`, `TextRecognizer.__init__`) and isolated clean-scope memory profiling (`task-3097`, zero global variable leak) produced:

| Probe State | Working Set (`rss`) | Private Commit (`priv`) | Peak RSS (`peak`) | Live `ort.InferenceSession` Count & Models |
|---|---:|---:|---:|---|
| `0_imports_done` (`src.*` + `ort`) | 246.4 MB | 724.8 MB | 246.4 MB | `0` `[]` |
| `1a_ocr_ort_cpu_init` (`ort_cpu`) | 288.0 MB | 762.5 MB | 290.5 MB | `3` (`det`, `cls`, `rec`) |
| `1b_ocr_ort_cpu_post_warmup` | 292.1 MB | 763.6 MB | 295.6 MB | `3` (`det`, `cls`, `rec`) |
| `1c_ocr_ort_cpu_deleted` (`gc.collect`) | 267.8 MB | 743.0 MB | 295.6 MB | `0` `[]` |
| `2a_ocr_ov_cpu_init` (`ov_cpu`) | 391.1 MB | 860.4 MB | 409.7 MB | `1` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) |
| `2b_ocr_ov_cpu_post_warmup` | 455.0 MB | 1047.0 MB | 456.1 MB | `1` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) |
| `2c_ocr_ov_cpu_deleted` | 342.4 MB | 815.1 MB | 461.1 MB | `0` `[]` |
| `3a_ocr_ov_gpu_init` (`ov_gpu`) | 555.9 MB | 1045.6 MB | 588.7 MB | `1` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) |
| `3b_ocr_ov_gpu_post_warmup` | 643.7 MB | 1159.5 MB | 645.3 MB | `1` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) |
| `3c_ocr_ov_gpu_deleted` (`gc.collect`) | 514.5 MB | 1001.7 MB | 649.5 MB | `0` `[]` |
| `4b_pipeline_igpu_post_warmup` | 965.8 MB | 1491.7 MB | 967.4 MB | `1` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) |
| `4c_pipeline_igpu_deleted` | 726.2 MB | 1228.1 MB | 973.5 MB | `0` `[]` |

### 3.2 Classification of Memory Findings
- **Disproven Duplicate (`VERIFIED`):** `ch_PP-OCRv4_det_infer.onnx` (`text_det.infer`) and `ch_PP-OCRv4_rec_infer.onnx` (`text_rec.session`) do **NOT** remain resident in memory after `_init_accelerated_sessions()` overwrites those attributes with `_OpenVINOOCRSessAdapter` instances (`ort_live` drops immediately from `3` to `1` after `gc.collect()`).
- **Confirmed Memory Duplication — Unused `text_cls` Session (`ISSUE FOUND` / Minor ~4–6 MB):** `self._engine.text_cls.infer` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`, 0.59 MB) is **never** replaced and remains permanently resident in `NumberPlateOCR(ov_gpu)` and `AIVisionPipeline`, even in `balanced`/`realtime` modes where `use_cls=False` (note: `RapidOCR.__init__` sets `self.use_cls = True` from default YAML config regardless, then `use_cls=False` is only passed per call).
- **Confirmed Memory Duplication — Transient Initialization Spike (`ISSUE FOUND` / ~37–42 MB):** `NumberPlateOCR.__init__()` instantiates `RapidOCR(**ocr_kwargs)` first—building ORT `det` + `cls` + `rec` sessions (+41.6 MB RSS / +37.7 MB commit)—and immediately discards `det` and `rec` inside `_init_accelerated_sessions()`. Notice also `TextRecognizer.__init__` reads the 6625-char CTC dictionary from `OrtInferSession.get_character_list()` (`rec_onnx` metadata), so skipping ORT `rec` creation requires reading ONNX `custom_metadata_map` (e.g. via `onnxruntime` metadata or `onnx` / lightweight extraction) or extracting the dictionary before release.
- **Normal Model & OpenVINO Driver Memory (`VERIFIED` — Dominant `+351.6 MB` Cause):** Loading `openvino_intel_gpu_plugin`, OpenCL/Level-Zero compiler heaps, and compiling static `GPU.0` models (`det` `(1,3,192,352) f32`, `(1,3,352,352) f32` [+ `(1,3,416,416)` in Accuracy], `rec` `(1,3,48,320) f16`, `(1,3,48,480) f16`) adds `+351.6 MB` RSS (`+395.9 MB` private commit) relative to ORT CPU (`643.7 MB` vs `292.1 MB`).
- **Native Heap Retention Across Re-Initialization (`ISSUE FOUND` — Medium):** Deleting `NumberPlateOCR(ov_gpu)` (`514.5 MB` vs `246.4 MB` import baseline -> `+268.1 MB` RSS / `+276.9 MB` commit) and deleting `AIVisionPipeline(INTEL_GPU)` (`726.2 MB` -> `+479.8 MB` RSS / `+503.3 MB` commit) leaves native C++/OpenVINO GPU/driver allocations unreturned to the OS; repeated `update_settings()` re-initializations in `backend/server.py` (which sets `self.pipeline = None` even when only `object_model` or `processing_mode` or `accel_backend` changes) risk irreversible private commit growth.
- **CPU Fallback Independence (`VERIFIED`):** `_fallback_to_ort_cpu()` constructs a fresh `RapidOCR(**ocr_kwargs)` from package ONNX files on disk and does **not** use the pre-init ORT `det`/`rec` sessions at all. Deleting or skipping eager ORT sessions in `ov_gpu`/`ov_cpu` modes **cannot** break `_fallback_to_ort_cpu()`.

---

## 4. F1.2 — CPU Fallback Correctness Audit

| Fallback Sub-Check | Status | Detailed Audit Finding |
|---|---|---|
| **Init Fallback (`ov_gpu`, GPU unavailable)** | `VERIFIED` | `_init_accelerated_sessions` shifts `target = "CPU"`, sets `fallback_used = True`, `ocr_running_on_gpu = False`, `execution_device_label = "OpenVINO CPU (PP-OCRv4)"` (`test_ocr_phase_e.py` also verifies `ov_probe` missing GPU path). |
| **`CPU` / `AUTO` selection** | `VERIFIED` | `AIVisionPipeline` maps `CPU -> ort_cpu` (`ONNX Runtime CPUExecutionProvider`), `AUTO -> auto` (`GPU` if available else `CPU`), `INTEL_GPU -> ov_gpu`. |
| **Lazy CPU Fallback inside Adapter (`_get_cpu_fallback_req`)** | **`ISSUE FOUND` (High)** | Inside `_OpenVINOOCRSessAdapter.__call__()` (`src/ocr_engine.py:243-245`), when an off-bucket tensor fails static GPU bucket lookup, `_get_cpu_fallback_req()` lazily compiles the full dynamic ONNX model on OpenVINO **`CPU`** (`compile_model(fb_model, "CPU")`), executes inference on CPU, **never updates `exec_devices`, `ocr.ocr_running_on_gpu`, `ocr.fallback_used`, or `ocr.execution_device_label`**. Measured in `task-3136`: `det _cpu_fb_req compiled?: True` while `ocr.execution_device_label == "OpenVINO GPU.0 FP32/FP16 (PP-OCRv4)"` and `ocr.fallback_used == False`. **Violates no-silent-CPU-reporting requirement.** |
| **Exception Runtime Fallback (`_fallback_to_ort_cpu`)** | `PARTIALLY VERIFIED` / `ISSUE FOUND` | If an OpenVINO adapter raises an exception inside `recognize()`, `_fallback_to_ort_cpu()` cleanly replaces `self._engine = RapidOCR(...)`, sets `ocr_running_on_gpu = False`, `fallback_used = True`, updates `execution_device_label = "CPU (ONNX Runtime CPUExecutionProvider)"`, and retries cleanly (`test_ocr_openvino_to_cpu_fallback` passes). **However:** (1) `NumberPlateOCR.recognize()` lacks a mutex around `_fallback_to_ort_cpu()` so direct multi-threaded callers outside `VisionGuardRuntime._infer_lock` could race during `self._engine` swap; (2) under `INTEL_GPU` strict mode, if OpenVINO OCR falls back to CPU at runtime, `AIVisionPipeline.process_frame()` logs `self.ocr_engine.fallback_reason` into `_fallback_reasons` (`fallback_used=True` in `get_system_info`), **unlike** strict detector fallback which raises `RuntimeError`—inconsistent strictness policy. |
| **Transient Recovery & Repeated Fallback** | `VERIFIED` | Switching `_engine` to `RapidOCR` is permanent for that pipeline instance (preventing repeated failing GPU calls); no auto-recovery to GPU occurs until pipeline reset/restart. |
| **`text_cls` Availability After Fallback** | `VERIFIED` | `_fallback_to_ort_cpu()` constructs a complete `RapidOCR(**ocr_kwargs)`, so `text_det`, `text_cls`, and `text_rec` are all valid ORT sessions afterward. |
| **Input / Output Parity on Fallback** | `VERIFIED` | Returns standard `[np.ndarray]` shape `(1, H, W)` or `(N, T, 6625)` matching `OrtInferSession` (`KL35F4337` read accurately during simulated GPU exception). |

---

## 5. F1.3 — OpenVINO OCR Static Bucket Coverage Audit

### 5.1 Root-Cause Discovery in Preprocessing (`ISSUE FOUND` — High Severity)
Inspection of `TextDetector.get_preprocess()` and `DetPreProcess.resize()` in `.venv/Lib/site-packages/rapidocr_onnxruntime/ch_ppocr_det/` proved:
- `NumberPlateOCR` passes `det_limit_side_len=320` (`balanced`/`realtime`) or `384` (`accuracy`) with `det_limit_type="max"`.
- **Actual library code:**
  ```python
  if self.limit_type == "min":
      limit_side_len = self.limit_side_len
  elif max_wh < 960:
      limit_side_len = 960
  elif max_wh < 1500:
      limit_side_len = 1500
  else:
      limit_side_len = 2000
  ```
- Consequently, `det_limit_type="max"` **ignores `limit_side_len=320/384` completely** and allows images up to `960 px` without downscaling.
- In `NumberPlateOCR._resize_to_target_range()`, small crops (`h < 112`) are capped to `max_upscaled_w = det_limit_side_len - 36 = 284 px`, keeping tiny plates inside `<= 320 px` (`<= 352 px` after 18 px border). **Any naturally wide plate crop (`w >= 352 px` before border -> `w >= 384 px` after border) passes straight through `DetPreProcess` at full `384..896 px` width!**

### 5.2 Empirical Bucket Coverage Measurements (`task-3125`)
Measured across **25 GT DataCluster padded crops** + **47 full DataCluster street images** + **75-frame H.264 street video** (`233` YOLO-detected crops spanning `w: 16..2482 px`, `h: 18..1557 px`):

| Component & Workload | Total Calls / Boxes | Handled by GPU Static Buckets | Silent CPU Fallback (`_get_cpu_fallback_req`) | Observed Shape Range |
|---|---:|---:|---:|---|
| **`balanced` DBNet (`det_limit_type='max'`)** | **171 calls** | **129 (75.44%)**<br>*(113× `(1,3,192,352)`, 16× `(1,3,352,352)`)* | **42 (24.56%)**<br>*(21 distinct off-bucket shapes: `H=96..224`, `W=384..896`)* | `H: 96..224`, **`W: 96..896`** |
| **`balanced` CRNN (`rec_buckets`: `320`, `480`)** | **218 boxes** | **217 (99.54%)**<br>*(208× `(1,3,48,320)`, 9× `(1,3,48,480)`)* | **1 (0.46%)**<br>*(`CPU_FALLBACK(1, 48, 553)`)* | `H: 48`, `W: p50=320, p95=320, max=553` |
| **`accuracy` DBNet (25 GT + 5 synth)** | **60 calls** | **40 (66.67%)**<br>*(18× `(1,3,192,352)`, 6× `(1,3,352,352)`, 16× `(1,3,416,416)`)* | **20 (33.33%)**<br>*(`W=448..736`)* | `H: 64..416`, `W: up to 736` |
| **`accuracy` CRNN (25 GT + 5 synth)** | **88 boxes** | **84 (95.45%)**<br>*(75× `320`, 9× `480`)* | **4 (4.55%)**<br>*(`W=484..560`)* | `W: 320..560` |

### 5.3 Aspect Ratio & Four-Corner Check
- Standard one-line Indian plates (`~4:1`) fit `(1,3,48,320)` (`99.54%` CRNN GPU coverage in Balanced; only extreme wide boxes `W/H > 10` hit `> 480`, `1/218 = 0.46%`), whereas **DBNet suffers `24.56%`–`33.33%` off-bucket CPU fallback solely because `TextDetector.get_preprocess` ignores `limit_side_len=320/384` when `limit_type="max"`**.
- Two-line square plates (`140×140`) fit `(1,3,192,352)`/`(1,3,352,352)` in DBNet and `(1,3,48,320)` in CRNN cleanly (`det_fb=0, rec_fb=0`).
- **Four-corner prerequisite (`F3`):** `src/plate_detector.py` yields strictly axis-aligned bounding boxes `(x1, y1, x2, y2)` with no quadrilateral corners, masks, or OBB output. Any Phase F3 perspective correction cannot rely on `PlateDetector` corners directly without either an external corner/quad detector or cautious contour/DBNet text-quad validation.

---

## 6. F1.4 — Stability Test Evidence Audit (`PARTIALLY VERIFIED`)

Inspecting `scripts/exp_phase_d_full_validation.py:535-660` (`run_phase5_stability`) and `results/metrics/phase_e_stability_10min.json`:

| Criterion | Status | Evidence & Gap |
|---|---|---|
| Real full pipeline exercised | `VERIFIED` | Executed `AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")` continuously over 150-frame video loops (`track=True`) + 5 diverse DataCluster images (`track=False` every 25th frame) for `600.0 s` (`3,618` frames). |
| Regular-interval RSS, Peak RSS, Throughput & Latency | `VERIFIED` | Logged every ~30 s (`20` checkpoints): `peak_rss_mb=1318.8 MB`, `early_mean=143.34 ms`, `late_mean=157.62 ms`, `thermal_drift=+10.0%`, `errors_count=0`, zero process restarts. |
| Distinction between leak vs OS working-set trimming | **`NOT VERIFIED` (`ISSUE FOUND`)** | `get_rss_mb()` called Win32 `GetProcessMemoryInfo` and recorded ONLY `WorkingSetSize` (`rss_mb`), omitting **`PrivateUsage` (committed private bytes)**. Between `t=165.9 s` (`sys_avail_ram=0.95->1.89 GB`) and `t=196.1 s`, `rss_mb` plunged `1163.3 -> 688.4 -> 506.6 MB`, giving `rss_growth_mb = -652.5 MB`. On Windows, working-set drops under system memory pressure prove OS page trimming—**not** absence of private-byte leaks! |
| OCR device, runtime CPU fallbacks, cache hits, retries | **`NOT VERIFIED`** | `phase_e_stability_10min.json` recorded `object_detector_device` and `plate_detector_device`, **omitted `ocr_device`**, never recorded `ocr_cache_hits`, `ocr_retries`, `ocr_calls_made`, per-checkpoint recognition accuracy, or silent `_cpu_fb_req` events! (Thus `fallback_used=False` in `phase_e_stability_10min.json` missed silent off-bucket DBNet CPU calls!) |
| Explicit resource teardown inside loop | `PARTIALLY VERIFIED` | `pipe.reset_tracking()` ran every 150 frames (so eviction > 500 / 1500 frames in `ObjectTracker` was **never stress-tested** over the 10-minute run!), and `pipe` teardown RSS was never measured at the end. |

---

## 7. F1.5 — OCR Cache & Retry Telemetry Audit

Inspecting `src/object_tracker.py:26-159, 379-404`, `src/pipeline.py:416-455, 575-625`, `src/ocr_engine.py:720-887`, `backend/server.py:260-310, 510-795`, and `frontend/src/components/{LiveView,SecondaryViews}.jsx`:

### 7.1 Exact Counter Definitions Verified in Code
- **`compute_crop_signature()`** (`src/object_tracker.py:26-34`): Note documentation discrepancy (`ISSUE FOUND`): code resizes grayscale crop to `(16, 8)` (`8×16`, **not** `24×8` stated in `PHASE_E_OCR_OPTIMIZATION_REPORT.md`!) with Laplacian sharpness. Duplicate skip triggers at `MAE <= 5.0` inside `2 * ocr_interval` unless height grows `>= 1.15x` or sharpness `>= 1.25x`; early retry unlocks at `elapsed >= 2` when `best_status != "Confirmed"` and quality improves (`>= 1.15x` height or `>= 1.25x` sharpness).
- **`total_plate_detections` (`backend/server.py`):** Cumulative frame-level `len(res.plates)` across analyzed frames (includes cached carry-overs!).
- **`total_ocr_attempts`:** Cumulative `res.ocr_calls_made` (actual calls to `ocr_engine.recognize()`). Does **not** inflate on cache hits (`VERIFIED`).
- **`unique_plates_processed`:** `len(unique_texts)` — distinct non-empty validated `plate_text` strings in session.
- **`confirmed_reads` / `uncertain_reads` / `rejected_unreadable`:** Cumulative **frame-level plate record counts** summed across `res.plates` (`confirmed + uncertain + rejected == total_plate_detections`).
- **`ocr_success_rate`:** `round(confirmed_reads / total_plate_detections, 4)` (`None` when `0`).
- **`avg_ocr_ms` / `p95_ocr_ms`:** Computed over `res.ocr_ms / res.ocr_calls_made` strictly on frames where `ocr_calls_made > 0` (`None` when `0`), capped to last 500 samples—not polluted by `0 ms` cached frames (`VERIFIED`).

### 7.2 Telemetry Invariants & Discovered Bugs (`ISSUE FOUND` vs `VERIFIED`)

| Telemetry Invariant Checked | Verdict | Exact Finding |
|---|---|---|
| Cache hits genuinely skip OCR inference | **`ISSUE FOUND` (Medium)** | In `TrackPlateState.should_run_ocr()`, when `not self.best_text` and `elapsed < ocr_interval // 2`, it increments `self.cache_hits += 1` and returns `False`; however `pipeline.py:582` (`if cached and cached.best_text:`) evaluates `False`, **does not skip**, and runs `ocr_engine.recognize()` anyway (`ocr_calls_made += 1`), leaving `tracker.cache_hits` inflated while OCR actually executed! |
| Tracker `cache_hits` vs `FrameResult.ocr_cache_hits` consistency | **`ISSUE FOUND` (Medium)** | In `realtime` mode (`pipeline.py:417-453`), track ROI skipping increments `FrameResult.ocr_cache_hits`, **never** increments `TrackPlateState.cache_hits`; conversely empty-text cooldown increments `TrackPlateState.cache_hits` without incrementing `FrameResult.ocr_cache_hits`. |
| Retries never inflate frame counts & count extra passes accurately | `VERIFIED` / `PARTIAL` | `ocr_retries` accumulates `max(0, passes_run - 1)` from `NumberPlateOCR.recognize()` without altering frame counts; note `balanced` dual-candidate calls on noise/unreadable crops increment `ocr_retries` (`17/20` attempts in Live Camera WS). |
| Success rate / confirmed counts ambiguity on video | `PARTIALLY VERIFIED` | On video/webcam, cached frame repetitions increment `confirmed_reads` on every frame without running OCR, so `ocr_success_rate = confirmed_reads / total_plate_detections` weights stationary confirmed vehicles heavily rather than measuring per-attempt or per-unique-track recognition success. |
| Session boundary reset consistency | **`ISSUE FOUND` (Low-Med)** | `backend/server.py:512` resets `_ocr_metrics` only when `source_mode == "image" or frame_idx == 0`. If live webcam connects without sending `frame_idx=0` or calling `reset_camera`, prior session telemetry bleeds into the camera session. Also, `stats_breakdown["cumulative_unique"]` resets `plate_confirmed` counts differently from `_ocr_metrics`. |
| Backend <-> Frontend telemetry alignment | `VERIFIED` | `LiveView.jsx` and `SecondaryViews.jsx` bind directly to `state.ocr_telemetry`, rendering `'N/A'` / `'Unavailable'` cleanly when `null`. |

---

## 8. Ranked Risks & Severity Matrix

| ID | Risk / Finding | Severity | Category |
|---|---|---|---|
| **R1** | `TextDetector.get_preprocess()` ignores `limit_side_len=320/384` under `limit_type="max"`, causing `24.6%` Balanced / `33.3%` Accuracy DBNet calls (`384..896 px`) to silently execute on CPU via `_get_cpu_fallback_req()` while reporting GPU | **High** | Correctness / Performance / Telemetry |
| **R2** | `TrackPlateState.should_run_ocr()` (`best_text == ""`) vs `pipeline.py` fallback contradiction + `realtime` ROI skip desync between `TrackPlateState.cache_hits` and `FrameResult.ocr_cache_hits` | **Medium** | Telemetry Correctness |
| **R3** | Native OpenVINO/driver heap retention across `AIVisionPipeline` re-initializations (`+479.8 MB` RSS / `+503.3 MB` commit after `del` in `task-3097`), threatening multi-switch OOM / paging under 16 GB RAM | **Medium** | Memory Lifecycle |
| **R4** | Unneeded ORT session instantiation in `RapidOCR()` (`~41.6 MB` transient allocation + permanent `text_cls` ORT session when `use_cls=False`) + Phase E report overclaiming `150–200 MB` savings | **Low–Medium** | Memory Hygiene |
| **R5** | Stability benchmark omits `PrivateUsage` commit bytes, `ocr_device`, silent fallback count, and never exercises `>500` track eviction | **Medium** | Verification Quality |
| **R6** | `NumberPlateOCR.recognize()` has no lock guarding `_fallback_to_ort_cpu()`, and `INTEL_GPU` strict mode logs OCR CPU fallback rather than raising | **Low–Medium** | Concurrency / Contract |
| **R7** | `backend/server.py` fails to reset `_ocr_metrics` cleanly on `camera_frame` stream start if `frame_idx != 0` | **Low** | Telemetry Boundary |

---

## 9. Summary of Memory Classification & Decision on Optimization

- **Confirmed Memory Duplication:** Unused live `ch_ppocr_mobile_v2.0_cls_infer.onnx` `OrtInferSession` (`~4–6 MB`), plus eager transient construction & immediate discard of `det` + `rec` ORT sessions inside `NumberPlateOCR.__init__()` (`+41.6 MB` transient RSS / `+37.7 MB` private commit peak).
- **Normal Model Memory:** `+351.6 MB` RSS (`+395.9 MB` commit) for OpenVINO Intel GPU plugin, OpenCL/L0 shaders, and static GPU `det` + `rec` graphs—cannot be removed without losing OpenVINO GPU acceleration.
- **Unexplained / Native Driver Retention:** `+268–480 MB` native RSS (`+277–503 MB` commit) remaining allocated after `del` + `gc.collect()` of GPU OCR/pipeline objects.

### **Final Stage One Recommendation: OPTION A — Implement Scoped Memory Cleanup & High-Priority Phase F Fixes (Do NOT Expect 200 MB from ORT Removal Alone)**
Do **not** chase phantom `150–200 MB` ORT deletion gains (`det` and `rec` ORT sessions are already released by GC). Instead, proceed with **Option A** focused on real, evidence-backed wins:
1. Eliminate eager unused ORT `det`/`rec`/`cls` session creation on OpenVINO paths while extracting the 6625-char dictionary cleanly (`~42 MB` transient peak reduction + removes permanent `text_cls` ORT session + faster startup, zero impact to `_fallback_to_ort_cpu()`).
2. Fix the **High-Severity** `DetPreProcess` max-side cap bypass & silent `_get_cpu_fallback_req()` CPU reporting bug (recovering 100% honest GPU DBNet execution for `384..896 px` plates!).
3. Enforce partial/in-place pipeline updates (or `NumberPlateOCR` reuse) in `backend/server.py` when mode switches do not require destroying OpenVINO GPU state.
4. Fix cache/retry telemetry parity, add `PrivateUsage` + OCR telemetry to a >=30-minute stability harness, and evaluate **F3** / **F4** only after honest prerequisite checks (`PlateDetector` outputs bboxes only -> F3 must inspect text-quad/contour gating cleanly without fabricating corners!).

---

## 10. Prioritized Phase F Implementation Plan (Pending Approval)

1. **F2 (Memory Hygiene, Bucket Fix & Telemetry Parity):**
   - Skip eager ORT `det`/`rec`/`cls` construction when using OpenVINO OCR (extracting `ch_PP-OCRv4_rec_infer.onnx` CTC character metadata directly; releasing/not creating `cls` when `use_cls=False`).
   - Fix `DetPreProcess` `limit_type="max"` enforcement so `det_limit_side_len` actually bounds long side <= `320`/`384` (bringing Balanced DBNet GPU coverage from `75.4%` toward `~100%`), AND make `_OpenVINOOCRSessAdapter` report any runtime `_get_cpu_fallback_req()` invocation transparently rather than silently claiming GPU.
   - Add thread-safe locking around `_fallback_to_ort_cpu()`, fix `should_run_ocr` vs `pipeline.py` empty-text cache parity + `TrackPlateState.cache_hits` vs `FrameResult.ocr_cache_hits` sync, and clean session reset on camera start.
   - Measure before/after `PrivateUsage`, `WorkingSetSize`, and `PeakWorkingSetSize` identically on AC power.
2. **F3 (Perspective Correction Feasibility & Bounded Implementation):**
   - Because `PlateDetector` provides bbox-only `(x1, y1, x2, y2)`, evaluate whether reliable text/plate quadrilaterals (e.g., DBNet text polygon / validated contour quad strictly passing convexity, aspect ratio, & angle thresholds without distorting frontal plates) beat original crops when comparing raw/validated confidence, preserving original crop fallback cleanly.
3. **F4 & F5 (Specialized Recognizer Evaluation + Multi-Category Benchmark & >=30-min Stability):**
   - Benchmark a lightweight OpenVINO-compatible `[A-Z0-9]` / LPR recognizer on CPU + Intel GPU against PP-OCRv4 on identical multi-category GT plates (preserving raw vs repaired metrics separately) and run >=30-minute stability tracking `PrivateUsage`, `WorkingSetSize`, `ocr_device`, cache hits, retries, and zero silent CPU fallbacks.

---

**STOPPING HERE FOR STAGE ONE REVIEW.** No files other than this audit report have been created or modified.
