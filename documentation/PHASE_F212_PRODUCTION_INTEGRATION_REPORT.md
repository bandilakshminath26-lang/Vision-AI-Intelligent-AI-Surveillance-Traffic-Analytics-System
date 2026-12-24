# VisionGuard — Phase F2.1.2: Controlled Production Integration of `E5b_416_aspect_up284` Report

**Date:** 2026-12-07  
**Subphase:** F2.1.2 ONLY (Production Integration of Validated `E5b_416_aspect_up284`)  
**Hardware & Runtime (AC Power):** Windows 11 | Python 3.11.18 (`.venv`) | OpenVINO `2026.5.0-23836-f36b4c17f38-releases/2026/5` | Intel Core i7-13620H | Intel(R) UHD Graphics (`GPU.0`) | Verified AC power (`battery_status: 2`, `68% -> 81%`)  
**Git Base Commit (`HEAD`):** `3964069` (*"Phase D Intel iGPU default activation and pre-Phase-E audit checkpoint"*)  

---

## 1. Files Modified & Added

### Modified Production Files
1. [`src/ocr_engine.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) (`+154 / -24` lines relative to pre-F2.1.2 backup; combined diff vs `HEAD`: `911` changed summary lines across Phase E + F2.1 + F2.1.2)
2. [`src/pipeline.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) (`+6 / -2` lines relative to pre-F2.1.2 backup) — **Justification for touching a second file:** `AIVisionPipeline.__init__()` explicitly overrides `NumberPlateOCR`'s `det_limit_side_len` from `PROCESSING_MODE_CONFIGS` (`"balanced"` previously hardcoded `320`, `"accuracy"` hardcoded `384`). Without updating `PROCESSING_MODE_CONFIGS` (`balanced: 416`, `accuracy: 416`) and passing `upscale_max_width=284`, default production pipeline runs would continue running at `320 px` (`19/25` low-light) unless `NumberPlateOCR` silently ignored caller arguments. `"realtime"` keeps `det_limit_side_len=320` for lowest memory/latency while inheriting `preserve_aspect=True` (`E1b_320_aspect`).

### Added Verification & Report Artifacts
- [`tests/test_f2_1_2_e5b_integration.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_2_e5b_integration.py)
- [`documentation/PHASE_F212_PRODUCTION_INTEGRATION_REPORT.md`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/documentation/PHASE_F212_PRODUCTION_INTEGRATION_REPORT.md)

### Untouched Protection Checklist & Model SHA-256 Checksum Comparison
YOLO detectors, plate detector weights, PP-OCRv4/cls ONNX weights, `ObjectTracker`, backend server architecture, frontend assets, Phase E metrics, and datasets were **not modified**. Every model SHA-256 prefix matched **100% bit-for-bit before and after implementation**:

| Model Artifact | Before SHA-256[:16] | After SHA-256[:16] |
|---|---|---|
| `models/object_detection/yolo26n.pt` | `9b09cc8bf347f0fc` | `9b09cc8bf347f0fc` |
| `models/object_detection/yolo26s.pt` | `646f8bc3fe0a6568` | `646f8bc3fe0a6568` |
| `models/object_detection/yolo26n_640_openvino_model/yolo26n.bin` | `88e7bd3cdfa8d185` | `88e7bd3cdfa8d185` |
| `models/object_detection/yolo26s_640_openvino_model/yolo26s.bin` | `bda4c7cf861fa477` | `bda4c7cf861fa477` |
| `models/number_plate/best.pt` | `5af05bed92129d9a` | `5af05bed92129d9a` |
| `models/number_plate/best_416_openvino_model/best.bin` | `ece9774d8fc722e7` | `ece9774d8fc722e7` |
| `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best.pt` | `1363bb933f18dc5e` | `1363bb933f18dc5e` |
| `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best_416_openvino_model/best.bin` | `04458810d9f148a9` | `04458810d9f148a9` |
| `rapidocr_onnxruntime/models/ch_PP-OCRv4_det_infer.onnx` | `d2a7720d45a54257` | `d2a7720d45a54257` |
| `rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx` | `48fc40f24f6d2a20` | `48fc40f24f6d2a20` |
| `rapidocr_onnxruntime/models/ch_ppocr_mobile_v2.0_cls_infer.onnx` | `e47acedf663230f8` | `e47acedf663230f8` |

---

## 2. Exact Preprocessing & GPU Execution Changes (`E5b_416_aspect_up284`)

1. **Independent Control Parameters (`NumberPlateOCR.__init__`, `PROCESSING_MODE_CONFIGS`):**
   - `det_limit_side_len: int = 416` (`balanced`: `416`, `accuracy`: `416`, `realtime`: `320`).
   - Added explicit `upscale_max_width: int = 284` (`self.upscale_max_width = max(64, int(upscale_max_width))`).
   - Preserved `max_plate_height: int = 200`.
2. **Decoupled Small-Plate Upscaling (`_resize_to_target_range()`):**
   - Changed `max_upscaled_w` from `det_limit_side_len - 36` (`380 px` at `416`) to `min(self.upscale_max_width, max(64, self.det_limit_side_len - 36))` (`284 px`), preventing over-upscaling on tiny low-light plates (`GJ01DY6855` stays at `2.63x` / `131x320`).
3. **Aspect-Preserving DBNet Resizing (`_BoundedDetPreProcess` & `_install_bounded_det_preprocess()`):**
   - Enabled `preserve_aspect=True` automatically when `_ov_det_adapter` has static OpenVINO GPU buckets (`(1,3,192,352)`, `(1,3,352,352)`, `(1,3,416,416)`).
   - Downscales plates `> 416 px` via `cv2.INTER_AREA` preserving exact aspect ratio (`round(h * ratio)`, `round(w * ratio)`, clamping min `16 px`), keeps crops `<= 416 px` undistorted without resampling, and lets `_OpenVINOOCRSessAdapter` zero-pad into the smallest matching mod-32 GPU static bucket and slice `[out[:, :, :h, :w]]`.
   - Retains `preserve_aspect=False` (mod-32 alignment) on dynamic ONNX CPU (`ort_cpu`, `ov_cpu`, or after `_fallback_to_ort_cpu()`). Also guards `_get_cpu_fallback_req()` in non-strict mode by zero-padding non-mod-32 tensors to mod-32 before slicing back.
4. **Strict Off-Bucket Rejection & Debug Metadata (`_OpenVINOOCRSessAdapter`, `OCRResult`, `get_execution_stats()`):**
   - Passed `allow_cpu_fallback=(not self.strict_gpu)` into BOTH `ov_det` and `ov_rec` inside `_init_accelerated_sessions()`.
   - When `strict_gpu=True`, any off-bucket input records `[input_shape, static_buckets, reason]` into `rejected_shapes` (and `[orig_crop_hw, preprocessed_hw, det_last_input_shape, rec_last_input_shape, reason]` inside `recognize()`) and raises `ValueError` -> `RuntimeError` rather than falling back to CPU.
   - Added `OCRResult.preprocessing_metadata` preserving `orig_crop_hw`, per-pass `preprocessed_hw`, `det_input_hw`, `det_aspect_distortion_pct`, `det_tensor_shape`, `det_bucket_shape`, `rec_tensor_shape`, `rec_bucket_shape`; added `det_bucket_counts`, `rec_bucket_counts`, `rejected_shapes`, `det_limit_side_len`, `upscale_max_width`, `preserve_aspect` to `get_execution_stats()`.
5. **Exact Diff Summary (Pre-F2.1.2 Backup vs Post-F2.1.2):**
   - `src/pipeline.py`:
     - `"accuracy"`: `"ocr_det_limit_side_len": 384` -> `416`, `"ocr_upscale_max_width": 284`
     - `"balanced"`: `"ocr_det_limit_side_len": 320` -> `416`, `"ocr_upscale_max_width": 284`
     - `"realtime"`: added `"ocr_upscale_max_width": 284` (`ocr_det_limit_side_len`: unchanged `320`)
     - `AIVisionPipeline.__init__`: passes `upscale_max_width=int(mode_cfg.get("ocr_upscale_max_width", 284))`
   - `src/ocr_engine.py`: `+154 / -24` lines (`_BoundedDetPreProcess` `preserve_aspect` + debug stats, `_OpenVINOOCRSessAdapter` `_record_bucket_hit`/`_record_rejected_shape` + strict rejection + mod-32 CPU fallback pad, `OCRResult.preprocessing_metadata`, `NumberPlateOCR` `det_limit_side_len=416` & `upscale_max_width=284`, `allow_cpu_fallback=(not self.strict_gpu)`).

---

## 3. Before / After Tensor Shapes & Aspect Preservation (Low-Light 25 Crops)

| Plate / Metric | Pre-F2.1.2 Production (`cap=320`, `mod32`) | Post-F2.1.2 Production (`E5b`, `416`, `aspect`, `up284`) |
|---|---|---|
| **DBNet Static Buckets Compiled** | `[(1,3,192,352), (1,3,352,352)]` | **`[(1,3,192,352), (1,3,352,352), (1,3,416,416)]`** *(no `(1,3,224,416)`)* |
| **Plate 9 (`WB42AX7446`, `[238, 758]`)** | `[1, 3, 128, 320]` -> bucket `[1, 3, 192, 352]` (`12.33%` AR distort -> **`WB22AX7446`**) | **`[1, 3, 146, 416]` -> bucket `[1, 3, 416, 416]`** (`0.08%` AR distort -> **`WB42AX7446`**) |
| **Plate 7 (`GJ01DY6855`, `[36, 108]`)** | `[1, 3, 128, 320]` (`up284`, `2.34%` AR distort -> `GJ01DY6855`) | **`[1, 3, 131, 320]` -> bucket `[1, 3, 192, 352]`** (`0.00%` AR distort -> **`GJ01DY6855`**) |
| **Plate 11 (`MP04PA0434`, `[664, 2343]`)** | `[1, 3, 96, 320]` (`5.71%` AR distort) | **`[1, 3, 132, 416]` -> bucket `[1, 3, 416, 416]`** (`0.24%` AR distort -> **`MP04PA0434`**) |
| **Max / Mean Aspect Distortion (all 3 datasets)** | Up to `12.33%` max / `~4.9%` mean | **`0.36%` max / `0.04–0.05%` mean** |

All observed post-F2.1.2 Low-Light DBNet input shapes (zero off-bucket inputs, zero CPU fallback):  
`[1,3,148,188]:2`, `[1,3,148,96]:2`, `[1,3,136,272]:2`, `[1,3,141,320]:1`, `[1,3,236,401]:1`, `[1,3,148,210]:2`, `[1,3,184,340]:1`, `[1,3,131,320]:2`, `[1,3,154,379]:1`, `[1,3,146,416]:1`, `[1,3,120,416]:1`, `[1,3,132,416]:1`, `[1,3,180,303]:1`, `[1,3,133,416]:1`, `[1,3,236,353]:1`, `[1,3,236,387]:1`, `[1,3,236,408]:1`, `[1,3,236,296]:1`, `[1,3,236,327]:1`, `[1,3,150,416]:1`, `[1,3,134,416]:1`, `[1,3,212,416]:1`, `[1,3,121,323]:1`, `[1,3,236,391]:1`, `[1,3,177,416]:2`.

---

## 4. GPU Execution Verification (`strict_gpu=True`, `allow_cpu_fallback=False`)

- **Compiled Execution Devices Verified:**
  - DBNet (`text_det.infer`): `OpenVINO GPU.0 FP32` (`[(1,3,192,352), (1,3,352,352), (1,3,416,416)]`)
  - CRNN (`text_rec.session`): `OpenVINO GPU.0 FP16` (`[(1,3,48,320), (1,3,48,480)]`)
- **25-Crop x 3-Dataset Production Run (`task-3439`, `AIVisionPipeline.ocr_engine`):**
  - Low-Light: **`31/31` DBNet GPU (`100.0%`)**, **`32/32` CRNN GPU (`100.0%`)**, **`0` CPU fallbacks**, `0` rejected shapes.
  - Clean: **`28/28` DBNet GPU (`100.0%`)**, **`29/29` CRNN GPU (`100.0%`)**, **`0` CPU fallbacks**, `0` rejected shapes.
  - Motion-Blur: **`29/29` DBNet GPU (`100.0%`)**, **`29/29` CRNN GPU (`100.0%`)**, **`0` CPU fallbacks**, `0` rejected shapes.
- **Full End-to-End Stress Workload (`task-3439`, `strict_gpu=True`: `5` Multi-Plate + `54` DataCluster Test Images + `75`-Frame H.264 Video):**
  - **`det_gpu_calls = 158`, `det_cpu_calls = 0`, `det_cpu_fallback_calls = 0`, `det_gpu_coverage_pct = 100.0%`** (buckets: `1x3x192x352=149`, `1x3x352x352=23`, `1x3x416x416=78` cumulative)
  - **`rec_gpu_calls = 163`, `rec_cpu_calls = 0`, `rec_cpu_fallback_calls = 0`, `rec_gpu_coverage_pct = 100.0%`** (buckets: `1x3x48x320=305`, `1x3x48x480=13` cumulative)
  - **`ort_cpu_calls = 0`, `failed_calls = 0`, `rejected_shapes_count = 0`, `fallback_used = False`**
- **Strict GPU Off-Bucket Rejection Check (`test_f2_1_2_e5b_integration.py`):** Confirmed simulated off-bucket DBNet shape `[1, 3, 224, 512]` raises `RuntimeError` under `strict_gpu=True` (`allow_cpu_fallback=False`) and records the rejected shape & reason in `ocr.rejected_shapes`.

---

## 5–7. Accuracy, CER & Latency Comparison (All on AC Power `battery_status: 2`)

| Configuration | Dataset (25 crops) | Raw Exact | Repaired Exact | Raw CER | Repaired CER | DBNet / CRNN GPU % | CPU FB | Mean / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Pre-F2.1.2 Baseline** (`cap=320 mod32`, `task-3419`) | Low-Light | `18/25` (`72%`) | `19/25` (`76%`) | `0.1732` | `0.1732` | `100% / 100%` | `0` | `75.80 / 130.54` |
| **Post-F2.1.2 Integrated Pipeline** (`AIVisionPipeline`, `task-3439`) | **Low-Light** | **`19/25` (`76%`)** | **`20/25` (`80%`)** | `0.1732` | **`0.1688`** | **`100% / 100%`** | **`0`** | `82.05 / 158.71` |
| **Post-F2.1.2 OCR-Only** (`NumberPlateOCR`, `task-3445`) | Low-Light | **`19/25` (`76%`)** | **`20/25` (`80%`)** | `0.1732` | **`0.1688`** | `100% / 100%` | `0` | `82.06 / 207.21` |
| **Pre-F2.1.2 Baseline** (`cap=320 mod32`, `task-3419`) | Clean | `22/25` (`88%`) | `23/25` (`92%`) | `0.0433` | `0.0390` | `100% / 100%` | `0` | `89.79 / 301.73` |
| **Post-F2.1.2 Integrated Pipeline** (`AIVisionPipeline`, `task-3439`) | **Clean** | **`22/25` (`88%`)** | **`23/25` (`92%`)** | `0.0433` | **`0.0390`** | **`100% / 100%`** | **`0`** | **`66.51 / 144.30`** |
| **Pre-F2.1.2 Baseline** (`cap=320 mod32`, `task-3419`) | Motion-Blur | `19/25` (`76%`) | `20/25` (`80%`) | `0.1645` | `0.1645` | `100% / 100%` | `0` | `58.95 / 103.33` |
| **Post-F2.1.2 Integrated Pipeline** (`AIVisionPipeline`, `task-3439`) | **Motion-Blur** | `18/25` (`72%`) | **`20/25` (`80%`)** | `0.1818` | `0.1688` | **`100% / 100%`** | **`0`** | `63.49 / 98.51` |

- **End-to-End 5 Multi-Plate Full Images (`task-3439`):** `mean_total_ms = 401.01 ms`, `mean_ocr_ms = 137.92 ms` (faster than pre-F2.1.2 `441.43 ms` total / `165.01 ms` OCR).
- **Cold-start (separated from warm steady-state, `task-3439`):** Full pipeline cold first `recognize()` before warmup = `250.49 ms` (`pred="WB42AX7446"`).

---

## 8. Memory Comparison (Matched AC Power)

| Measurement Scope | Peak Working Set | Working Set (End) | Private Commit (Baseline -> End) | USS (End) |
|---|---:|---:|---|---:|
| **Pre-F2.1.2 OCR-Only (`E1` `B_352`, `task-3419`)** | `770.70 MB` | `592.32 MB` | `761.27 -> 1,028.60 MB` (`+267.33 MB`) | `489.47 MB` |
| **Post-F2.1.2 OCR-Only (`E5b` `B_416_sq`, `task-3445`)** | **`849.56 MB`** (`+78.86 MB`) | `672.82 MB` | `718.12 -> 1,115.42 MB` (`+397.30 MB`) | `570.12 MB` (`+80.65 MB`) |
| **Post-F2.1.2 Full Pipeline (`AIVisionPipeline`, `task-3439`)** | `1,160.04 MB` | `1,085.94 MB` *(after 59 imgs + 75f vid)* | `718.33 -> 1,564.39 MB` (`+723.17 MB` after warmup crops) | `968.59 MB` |

Adding `(1, 3, 416, 416)` adds `~79–81 MB` working set / USS relative to `B_352` (`320` cap), consistent with Phase F2.1.1's `~80–82 MB` measurement.

---

## 9. Regression Test Results (Post-Final Edit)

| Test Suite | Result | Details |
|---|---|---|
| [`tests/test_f2_1_2_e5b_integration.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_2_e5b_integration.py) (`task-3439`) | **2 / 2 PASSED** | Verified `416` / `284` / `200` params, `preserve_aspect=True`, `B_416_sq` buckets (no `224x416`), `20/25` lowlight + `23/25` clean + `20/25` motion-blur `100%` GPU, strict off-bucket `RuntimeError` & `rejected_shapes` logging |
| [`tests/test_f2_1_gpu_execution_integrity.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_gpu_execution_integrity.py) (`task-3431`) | **4 / 4 PASSED** | Bounded preprocessing & GPU/CPU telemetry invariants |
| [`tests/test_ocr_phase_e.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_ocr_phase_e.py) (`task-3431`) | **7 / 7 PASSED** | Indian plate validation, anti-hallucination, ORT/OV GPU stress & fallback, tracking, telemetry |
| [`tests/test_system.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_system.py) (`task-3431`) | **6 / 6 PASSED** | Unit & geometry checks |
| [`tests/test_visionguard_api.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_visionguard_api.py) (`task-3431`) | **6 / 6 PASSED** | FastAPI REST, SPA, WebSocket video/camera, HITL & benchmark endpoints |
| [`tests/test_intel_gpu_backend.py`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_intel_gpu_backend.py) (`task-3431` -> `task-3439`) | **`task-3431`: 3 / 4 passed** <br> **`task-3439` retry: 4 / 4 PASSED** | Initial batch hit the pre-existing `backend/server.py:900-901` concurrent duplicate-filename upload race during `ThreadPoolExecutor(max_workers=3)` (left untouched per F2.1.2 scope, queued for F2.4); passed cleanly `4/4` in `task-3439`. |

---

## 10. Known Limitations

1. **Pre-existing duplicate-filename upload race (`backend/server.py:900-901`):** Left untouched per F2.1.2 scope; still queued for F2.4.
2. **Motion-blur Plate 7 raw/CER difference (`18/25` raw / `0.1688` CER vs `19/25` / `0.1645` pre-F2.1.2):** Post-repair exact match remains `20/25` (`80%`), and failing Plate 7 (`GJ01DY6855`) fails in both configurations with 1 extra character difference in `E5b`.
3. **Hard low-light plates (`0, 1, 2, 5, 24`):** Remain unrecovered at `20/25` due to extreme darkness / tiny pixel size / truck stylized font (identical to uncapped CPU `E0`).
4. **Memory hygiene & F2.2+ scope:** ORT `text_cls` retention, cache-hit telemetry desyncs, `PrivateUsage` sustained stability harness, and `backend/server.py` concurrency remain untouched for **F2.2–F2.5**.

---

## 11. Rollback Instructions

Exact pre-F2.1.2 snapshots of both modified source files were archived cleanly in conversation scratch before editing. To restore pre-F2.1.2 production state **without touching existing Phase E / F2.1 uncommitted changes**:

```powershell
Copy-Item "C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f212_backup\ocr_engine.py.pre_f212" "AI-VISION-SYSTEM\src\ocr_engine.py" -Force
Copy-Item "C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f212_backup\pipeline.py.pre_f212" "AI-VISION-SYSTEM\src\pipeline.py" -Force
Remove-Item "AI-VISION-SYSTEM\tests\test_f2_1_2_e5b_integration.py" -ErrorAction SilentlyContinue
```

Then re-run `tests/test_f2_1_gpu_execution_integrity.py` to confirm clean pre-F2.1.2 (`cap=320`) state.
