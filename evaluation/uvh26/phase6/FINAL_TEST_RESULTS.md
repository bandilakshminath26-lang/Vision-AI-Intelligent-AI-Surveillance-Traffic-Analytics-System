# VisionGuard AI — Final Consolidated Test Results (`FINAL_TEST_RESULTS.md`)

**Report Date:** `2026-12-24`  
**Post-Fix Verification Run:** [master_final_regression.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/master_final_regression.json)  
**App Feature & Repro Run:** [master_validation_results.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/master_validation_results.json)  
**Classification Legend:** `PASS` | `PASS WITH LIMITATIONS` | `FAILED` | `BLOCKED` | `NOT AVAILABLE` | `NOT APPLICABLE`

---

## 1. Post-Fix Production Regression Suite (`10/10 PASSED` after `backend/server.py` Edit)

Executed sequentially in `.\.venv\Scripts\python.exe` after the final `_resolve_object_weights` / `update_settings` validation fix (`backend/server.py` SHA-256 `A04C2EAB4CF1DC8A775C65F50E049B82E84C22C4CD95931C1D1CC1886814D94A`; `BatteryStatus=1`, `38%` DC; total wall time `954.17 s`):

| Test Suite | Status | Duration (s) | Return Code | Warnings | Verified Coverage |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tests/test_stage6_fixes.py` | **PASS** | 156.01 | 0 | 6 (`pi-heif` optional offline fallback logged) | Concurrent identical-filename uploads, EXIF, JPEG/PNG/HEIC fallback, camera reset/reconnect isolation, per-call OCR latency, health telemetry, stationary retry cap |
| `tests/test_visionguard_api.py` | **PASS** | 90.98 | 0 | 0 | React SPA root `/`, `/api/state`, `/api/infer/image`, `/ws/stream` video MP4 + live camera reset, HITL API, `/api/export/csv`, `/api/settings` |
| `tests/test_intel_gpu_backend.py` | **PASS** | 283.94 | 0 | 0 | `INTEL_GPU` default on `GPU.0`, explicit `CPU` mode, `AUTO` no-GPU CPU fallback, runtime failure CPU fallback, misreport block, `23/25` (`<= 0.0476` CER) OCR check |
| `tests/test_ocr_phase_e.py` | **PASS** | 112.45 | 0 | 0 | Plate regex normalization, preprocessing anti-hallucination, OV->CPU fallback, track cache & plate-vehicle geometry |
| `tests/test_f2_1_gpu_execution_integrity.py` | **PASS** | 82.58 | 0 | 0 | Bounded det preprocessing, static bucket enforcement, invalid crop rejection, strict `INTEL_GPU` vs `AUTO` telemetry |
| `tests/test_f2_1_2_e5b_integration.py` | **PASS** | 46.45 | 0 | 0 | Production E5B defaults (`det_gpu_coverage=100%`, `rec_gpu_coverage=100%`, `ort_cpu_calls=0`, `rejected_shapes=0`), lowlight `20/25`, clean `23/25`, motion blur `20/25` |
| `tests/test_f2_2_ocr_memory_hygiene.py` | **PASS** | 32.12 | 0 | 1 (`torch.distributed.reduce_op` `FutureWarning`) | 6,625 CTC char dictionary exact parity, `0` ORT sessions under OV paths, explicit ORT CPU fallback parity |
| `tests/test_f2_4_1_session_lifecycle.py` | **PASS** | 95.19 | 0 | 8 (`torch.distributed.reduce_op` `FutureWarning`) | Weakref processor cycle breaking, repeated lifecycle without `gc.collect()`, partial-init close safety, `update_settings` teardown, thread-local OCR isolation |
| `tests/test_f2_4_2_cache_correctness.py` | **PASS** | 44.00 | 0 | 0 | Crop-signature change detection + jitter invariance, `zero_sharpness` retry protection, realtime ROI skip separation, retry state consistency |
| `tests/test_system.py` | **PASS** | 10.45 | 0 | 0 | Levenshtein/CER unit checks, vehicle-plate containment math, Colab notebook structure, EXIF loader, extension validators |

---

## 2. Master Section 9 Application Validation & Reproducibility Suite (`master_validation_results.json`)

- **Application Matrix (`all_sec9_checks_passed = True`, `133.38 s`, `BatteryStatus=1`):**
  - `cpu_inference`: **PASS** (`PyTorch CPU`, `2` objects, plate `TN18D1866`).
  - `intel_gpu_inference`: **PASS** (`OpenVINO GPU.0 FP16`, `64` EUs, `2` objects, `TN18D1866`, `visual_overlay_mean_abs_pixel_delta = 1.2942`).
  - `auto_and_cpu_fallback`: **PASS** (`AUTO` -> `INTEL_GPU` with iGPU; `AUTO` -> `CPU` with `fallback_used=True` when iGPU mocked unavailable).
  - `missing_and_invalid_model_handling`: **PASS (`8/8` cases)**: missing `.pt`, missing IR on `INTEL_GPU`, corrupt `.pt`, corrupt `bad_640_openvino_model/` XML+BIN on `CPU` & `INTEL_GPU`, and `POST /api/settings` with `"object_model": "nonexistent_invalid_model"` cleanly returning HTTP `400` and preserving active `INTEL_GPU` runtime.
  - `video_realtime_tracking_anpr`: **PASS** (`realtime` mode, `10` video frames, `4` track IDs, plates `["9447568804", "KL34A465"]`, `pipeline_closed_cleanly=True`).
- **Reproducibility Matrix (`all_sec10_checks_passed = True`):**
  - `dataset_and_split_reproducibility`: **PASS** (`1285 == 1285` vehicles, `58 == 58` ignores, `97` confounders, Phase 5 disjoint `True`).
  - `metrics_consistency_cross_stage`: **PASS** (`TP=470`, `FN=815` match across Stage 2 & Stage 7; `-14 FP` diff explained precisely).
  - `evaluation_inference_repeatability`: **PASS** (`exact_bitwise_detection_match = True` across repeated `GPU.0` runs).
  - `seeded_training_loss_reproducibility`: **PASS** (exact identical `hier=599.478577`, `nwd=0.895399`, `distill=35.748207` across two `seed=42` runs).

---

## 3. Categorized Overall Status Ledger

| Item / Experiment | Category | Details & Evidence Source |
| :--- | :---: | :--- |
| Production `YOLO26n` + E5B ANPR App & API Suite (`10/10`) | **PASS** | `master_final_regression.json`, `master_validation_results.json` |
| AC-Power Candidate Soak (`440` inf, `-0.7 MB` RSS) & Phase E `600 s` (`3,618` frames, `0` errors) | **PASS** | `stage6_full_regression_report.json`, `results/metrics/phase_e_stability_10min.json` |
| Stage 7 COCO 2-Step Group D Plumbing Dry-Run (`_NWDAwareBboxLoss` + checkpoint export) | **PASS** | `stage7_environment_readiness.json` (mechanical smoke check only; `is_real_v8_plus_training=false`) |
| Stage 1 Independent Ground Truth (`1,285` GT, `0` errors) | **PASS WITH LIMITATIONS** | `stage1_integrity_manifest.json` (`independent_human_reviewer = "NOT AVAILABLE"`, secondary agent visual QA used) |
| Stage 4 Zero-Retrain Ablations (`COMB1 + E3`) & Group B `800x800` | **PASS WITH LIMITATIONS** | Verified on `GPU.0` AC power (`stage4/experiment_comparison_report.md`, `stage7_detection_comparison.json`); Group A2/evaluation on `V1–V7` labeled `EXPLORATORY` without `V8+` clips |
| Stage 7 Acceptance Gates for Production `UVH-26` Integration (`8/9` gates failed) | **FAILED** | `stage7_regression_report.json` (`NOT APPROVED`: un-retrained `mAP50=0.2114 < 0.45`, `mAP75=0.0377 < 0.15`, `confounder_FP/frame=0.2955 > 0.15`) |
| `EXP_S7_DUAL_PERSON_GUARD` (External `YOLO26n` person veto on `UVH-26`) | **FAILED** | `stage7_detection_comparison.json` (`bicycle AP50` halved `0.3096 -> 0.1413`, `6.845 FPS`) |
| Group D Full 80-Epoch `V8+` Fine-Tuning & Teacher Distillation | **BLOCKED** | Zero `V8+` clips on disk (`0` clips), no `yolo11l.pt`, and local CPU only (`torch.cuda.is_available() == False`) |
| Night / Rain General Vehicle Detection Validation & Full Multi-Frame MOT IDF1/HOTA | **NOT AVAILABLE** | No night/rain highway clips or multi-frame tracking identity GT in repository (`F-03`) |
| Per-Class AP for Absent Taxa (`tempo-traveller = 0`, `Others = 0`) | **NOT APPLICABLE** | Excluded cleanly (`N/A`) from 12-supported-class mAP denominators |
