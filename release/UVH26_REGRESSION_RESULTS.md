# VisionGuard AI — Full Integration & Production Regression Results

**Execution Timestamp:** `2026-12-24T21:56:05+05:30`  
**Runner:** `.venv\Scripts\python.exe` (`Python 3.11.18`, `torch 2.15.0+cpu`, `ultralytics 8.4.226`, `openvino 2026.5.0`, `onnx 1.23.2`)  
**Power State During Suite:** Battery (`power_plugged=false`, `BatteryStatus=1`, `74% -> 62%`)  
**Overall Result:** **`11 / 11` TEST SUITES PASSED (`100%`)** in **`1,459.09 s`** ([uvh26_regression_results.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/integration/uvh26_regression_results.json))

---

## 1. Test Suite Matrix

| # | Test Suite | Status | Duration (s) | Warnings | Verified Coverage |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `tests/test_uvh26_integration.py` | **PASS** | `195.85` | `0` | UVH-26 SHA-256 & 14-class taxonomy, corrupted `.pt`/OpenVINO IR & invalid API `400` refusal (no silent fallback), CPU/AUTO/`INTEL_GPU` Dual Detector execution, `GPU.0` determinism, unified ByteTrack IDs, semantic `People` vs `Hatchback` counting, WS streaming (`uvh26`), rebuilt Black+Gold UI markers |
| 2 | `tests/test_stage6_fixes.py` | **PASS** | `148.14` | `6` *(optional `pi-heif` log)* | Concurrent same-filename uploads, EXIF/HEIC fallback, camera reset/reconnect state isolation, per-call OCR P95 latency, `/api/health` stats, stationary retry cap |
| 3 | `tests/test_visionguard_api.py` | **PASS** | `98.15` | `0` | FastAPI SPA root (`Vision`), `/api/state`, `.jpg/.png/.webp` inference, `/ws/stream` video ByteTrack + MP4 download, live camera reset, HITL, CSV export, `/api/settings` |
| 4 | `tests/test_intel_gpu_backend.py` | **PASS** | `305.07` | `0` | `INTEL_GPU` default, explicit `CPU`, `AUTO` fallback, runtime fallback protection, `yolo26s` accuracy switch, `23/25` (`CER <= 0.0476`) OCR check |
| 5 | `tests/test_ocr_phase_e.py` | **PASS** | `112.09` | `0` | Indian plate syntax normalization, anti-hallucination, OV->CPU fallback, track cache & plate-vehicle containment |
| 6 | `tests/test_f2_1_gpu_execution_integrity.py` | **PASS** | `93.66` | `0` | Bounded DBNet preprocessing, static bucket enforcement, invalid crop gating, strict `INTEL_GPU` vs `AUTO` |
| 7 | `tests/test_f2_1_2_e5b_integration.py` | **PASS** | `53.09` | `0` | `100%` GPU coverage (`0` ORT CPU calls, `0` rejected shapes), Low-Light `20/25`, Clean `23/25`, Motion-Blur `20/25` |
| 8 | `tests/test_f2_2_ocr_memory_hygiene.py` | **PASS** | `137.59` | `1` *(upstream torch `FutureWarning`)* | `6,625` CTC dictionary parity, zero live ORT sessions under OV GPU/CPU |
| 9 | `tests/test_f2_4_1_session_lifecycle.py` | **PASS** | `214.04` | `8` *(upstream torch `FutureWarning`)* | Processor weakrefs, `.close()` resource teardown without `gc.collect()`, `update_settings` cleanup, concurrent OCR thread safety |
| 10 | `tests/test_f2_4_2_cache_correctness.py` | **PASS** | `82.08` | `0` | Crop-signature change detection, `zero_sharpness` protection, realtime ROI-skip separation, retry bounds |
| 11 | `tests/test_system.py` | **PASS** | `19.32` | `0` | Levenshtein/CER unit checks, containment geometry, Colab notebook syntax, EXIF & extension validators |

---

## 2. Frontend Build Verification

- **`npm run lint` (`oxlint`):** `0` errors (`3` pre-existing `react(set-state-in-effect)` warnings in `App.jsx:73`, `LiveView.jsx:100`, `SecondaryViews.jsx:676`).
- **`npm run build` (`vite v8.4.1`):** Built cleanly into `frontend/dist/index.html` (`0.48 kB`), `assets/index-BSSIveuk.css` (`31.83 kB`), and `assets/index-DaEsvV4I.js` (`767.68 kB` / `219.17 kB` gzip) in `17.03 s`.
- Zero regressions in any existing API endpoint, ANPR/OCR pipeline, ByteTrack tracking, or Phase 6 frozen holdout assets (`evaluation/uvh26/phase6/` untouched).
