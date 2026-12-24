# VisionGuard Phase F2.3 — Stage D: Controlled Production Integration Report

**Date:** 2026-12-08  
**Project:** AI-VISION-SYSTEM (VisionGuard)  
**Git HEAD (`AI-VISION-SYSTEM`):** `3964069bcb96d63f574a52c819a2b636dda11f28`  
**Selected Production Configuration:** `C1 = B1 + B4 + B2b + B3b` (`B5`, `B6a`, `B6b`, and Phase F2.4 explicitly excluded)  
**Power Condition Throughout Integration & Validation:** AC Power (`Win32_Battery.BatteryStatus = 2`, charge `91%–97%`)  
**Strict Execution Constraint:** `strict_gpu=True`, 100% OpenVINO GPU execution (`GPU.0`), 0 silent CPU fallbacks, 0 ONNX/CTC/bucket/detector/tracker/API/frontend changes.

---

## 1. Executive Summary

Phase F2.3 Stage D sequentially integrated and verified the Stage C winning optimization set **`C1 = B1 + B4 + B2b + B3b`** into VisionGuard production code across only two files: [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) (`+18` net lines) and [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) (`+32` net lines).

Key verified outcomes across Stage D incremental checks (`D1`, `D2.1`, `D2.2`, `D2.3`), combined production validation (`D3`), all 7 automated test suites, and live server verification (`D4`):

- **Exact OCR Accuracy Parity (`75/75` benchmark samples):**
  - Clean: `23/25` repaired (`22/25` raw, `CER = 0.0390`)
  - Low-Light: `20/25` repaired (`19/25` raw, `CER = 0.1688`)
  - Motion-Blur: `20/25` repaired (`18/25` raw, `CER = 0.1688`)
  - **`0/75` sample prediction diffs** vs both Stage C baseline (`C0`) and Stage C candidate (`C1`).
- **End-to-End 75-Frame Street Video Reductions:**
  - Actual OCR executions reduced **`49 → 31` (`-36.7%`)** with `159` total cache hits (`141` positive + `18` negative cache hits).
  - Track 4 redundant OCR executions reduced **`31 → 13` (`-58.1%`)**.
  - Video DBNet & CRNN OpenVINO GPU calls reduced **`85/85 → 49/49` (`-42.4%`)**.
  - Video OCR stage latency dropped **`27.33 ms/frame` (`C0`) → `16.40–16.84 ms/frame` (`D3`)** (`-38.4% to -40.0%`), with identical tracked outputs (`{1: "KL35F4337", 3: "KL34A465", 5: "KL35", 14: "KL34A465"}`).
  - Video throughput reached **`5.55 FPS`** (`round_1`, mean frame `167.92 ms`) and **`7.17 FPS`** (`round_2`, mean frame `129.59 ms`).
- **OCR Compute Latency (`D3`):**
  - Settled 75-crop rounds improved successively across thermal warm runs (`4476.60`, `4149.38`, `3956.15`, `3707.76 ms`), averaging **`4072.47 ms`** (`54.30 ms/crop`, `-14.4%` vs `Stage C C0` `4757.23 ms`; round 4 reaching `3707.76 ms` vs `Stage C C1` `3531.64 ms`).
- **GPU Execution & Model Integrity:** `100.0%` DBNet GPU (`88/88` in D3 OCR), `100.0%` CRNN GPU (`90/90` in D3 OCR), `0` CPU fallbacks, `0` rejected GPU shapes, `0` ONNX Runtime (`ort`) sessions even during `use_cls=True` sanity check, unchanged ONNX weights and 6,625-character CTC dictionary.
- **Full Regression & Live Server Health (`D4`):** All `7/7` scripts in `tests/` exited `0`, and live `uvicorn` (`127.0.0.1:8080`, `task-3916`) passed `/api/health`, `/`, `/api/state`, `/api/infer/image`, `/api/upload/video` + `/ws/stream` video streaming, `/ws/stream` live camera frames + reset, and auxiliary endpoints with `0` server log errors and `24/32` live cache hits (`avg_ocr_ms = 21.8 ms`).

---

## 2. Rule 1 — Baseline Preservation, Checksums & Modified Scope

Before editing production code, Stage D verified working-tree correspondence with Stage A backups (`cur_eq_stageA = True` across all 4 inspected files) and created clean pre-Stage-D backups in:
- `C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f23_stage_d_backup_20261208_1855\`

### 2.1 Production Code Checksums & Scope

| File | Pre-Stage-D SHA-256 | Post-Stage-D SHA-256 | Status | Line Delta |
| --- | --- | --- | --- | --- |
| [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) | `575F50B05DAADA9A8B2E24935C9162E687900DE82B1F13FEC67A17E4F4066361` | `f3536386787c2b7b0c46a811613533eb878ff5c36f55c2ea212b30e263c2cb95` | **Modified (`D1`)** | `720 → 738` (`+18`) |
| [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) | `57DF7B85E5094605D4FEEE8AD27FB5ABD1FFFFBB4FF6D8EDAA4C7E1ECBF8B66B` | `ff26fe3f542e332dd493a2f402303cffcd61ce8adab9adf9e2f874941922225a` | **Modified (`D2.1–D2.3`)** | `1556 → 1588` (`+32`) |
| [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) | `838AB68A6D72447C4E37D13149EF91DC96D0D2112A6F66EB1FEA8DDC058826CF` | `838ab68a6d72447c4e37d13149ef91dc96d0d2112a6f66eb1fea8ddc058826cf` | **Unchanged** | `0` |
| [src/accel_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/accel_backend.py) | `EC6205D27E19606C27637633F32ED3BE75F83228F3A094506190D37C67C65436` | `ec6205d27e19606c27637633f32ed3be75f83228f3a094506190d37c67c65436` | **Unchanged** | `0` |

### 2.2 Model & Dictionary Integrity (`D3_complete.json`)

- **PP-OCRv4 `det.onnx` SHA-256:** `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9` (unchanged)
- **PP-OCRv4 `rec.onnx` SHA-256:** `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b` (unchanged)
- **CTC Dictionary (`ppocr_keys_v1.txt`):** `6,625` characters, SHA-256 `7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b` (unchanged)
- **YOLO Plate & Object ONNX Weights:** `best_416.onnx` (`79d73889...`), `yolo26n_640.onnx` (`e3010670...`), `yolo26n_416.onnx` (`30ca8b7a...`), `yolo11n_640.onnx` (`eab53f6b...`), `yolo11n_416.onnx` (`8540818a...`) — all intact.
- **Preserved Static DBNet GPU Buckets & E5b Config:** `(1,3,192,352)`, `(1,3,352,352)`, `(1,3,416,416)`, DBNet cap `416`, upscale width cap `284`, height threshold `200`, FP32 DBNet + FP16 CRNN.

---

## 3. Sequential Integration & Per-Step Validation (`D1 → D2.1 → D2.2 → D2.3`)

Every optimization component was integrated in isolation and verified immediately before applying the next change:

| Step | Component & Target | Key Change | Observed Parity / Equivalence Check | Observed GPU / Latency / Test Result | Artifact JSON |
| --- | --- | --- | --- | --- | --- |
| **D1** | **`B1`** ([src/pipeline.py#L597-L614](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py#L597-L614)) | Explicitly honor cached negative tracks (`if cached is not None and cached.ocr_calls > 0:`) when `should_run_ocr()` defers OCR, returning `UNREADABLE` (`track_negative_cache_reuse`) & incrementing `ocr_cache_hits` | Identical tracks `{1: KL35F4337, 3: KL34A465, 5: KL35, 14: KL34A465}`; `changed_crop_retrigger_ok=True` | `31` OCR execs, `159` saved (`141` pos / `18` neg), Track 4 `13` calls, `49/49` GPU, `0` fallbacks; `test_ocr_phase_e.py` & `test_system.py` passed | [D1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_d/D1.json) |
| **D2.1** | **`B4`** ([src/ocr_engine.py#L1027-L1045](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L1027-L1045), [#L1313-L1338](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L1313-L1338)) | Added `precomputed_gray` (`gray_ro` read-only view when unscaled) to `preprocess_crop`; switched blur check to `cv2.Laplacian(..., cv2.CV_32F)` + `cv2.meanStdDev` and luma to `cv2.mean` | `b4_classification_agreement = "75/75"` (`FP=0, FN=0`), `0/75` diffs vs `C0` & `C1` | Clean `31.05`, Low `51.52`, Blur `26.86 ms` (note: warm sequence immediately post-init); `100%` GPU, `0` fallbacks; `test_f2_2_ocr_memory_hygiene.py` (`4/4`) passed | [D2_1_B4.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_d/D2_1_B4.json) |
| **D2.2** | **`B2b`** ([src/ocr_engine.py#L21](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L21), [#L1275-L1287](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L1275-L1287), [#L1339-L1365](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L1339-L1365)) | Precomputed 256-byte `_GAMMA_072_LUT` + lazy `_build_retry_candidate` only invoked on Pass-1 when Pass-0 does not early-exit | `gamma_lut_max_pixel_diff = 0`, `0/75` diffs vs `C0` & `C1` | Clean `63.28`, Low `74.27`, Blur `53.55 ms`; `100%` GPU (`88` det, `90` rec), `0` fallbacks; `test_f2_1_2_e5b_integration.py` (`2/2`) passed | [D2_2_B2b.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_d/D2_2_B2b.json) |
| **D2.3** | **`B3b`** ([src/ocr_engine.py#L157-L164](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L157-L164), [#L204-L211](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L204-L211)) | Precomputed `_norm_lut_f32` (for uniform-channel `uint8` inputs) and `_alpha_f32`/`_beta_f32` in `_BoundedDetPreProcess`, avoiding float64 promotion | `b3b_max_abs_tensor_diff = 0.0`, `0/75` diffs vs `C0` & `C1` | Clean `59.74`, Low `86.40`, Blur `53.26 ms`; `100%` GPU (`88` det, `90` rec), `0` fallbacks; `test_f2_1_gpu_execution_integrity.py` (`4/4`) passed | [D2_3_B3b.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_d/D2_3_B3b.json) |

---

## 4. Rule 4 — Combined Production Validation (`D3`) vs Stage C Baseline (`C0`) & Benchmark (`C1`)

Source: [D3_complete.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_d/D3_complete.json) (all Stage D metrics freshly recorded after final edit).

### 4.1 OCR Accuracy & Latency Comparison (75 Benchmark Crops)

| Subset (25 each) | Stage C `C0` Baseline (Accuracy / CER / Mean ms) | Stage C `C1` Paired Benchmark (Accuracy / CER / Mean ms [Iso / Paired]) | Stage D `D3` Final Production (Raw Exact / Repaired Exact / CER / Mean / P50 / P95 ms) | Parity Diff vs `C0` & `C1` |
| --- | --- | --- | --- | --- |
| **Clean** | `23/25` / `0.0390` / `79.81 ms` | `23/25` / `0.0390` / `23.61 ms` (iso) / `44.58 ms` (paired) | `22/25` raw / **`23/25`** rep / **`0.0390`** / `53.87 ms` / `48.58 ms` / `88.78 ms` | **`0/25` diffs** |
| **Low-Light** | `20/25` / `0.1688` / `92.67 ms` | `20/25` / `0.1688` / `26.43 ms` (iso) / `60.51 ms` (paired) | `19/25` raw / **`20/25`** rep / **`0.1688`** / `76.52 ms` / `62.63 ms` / `109.75 ms` | **`0/25` diffs** |
| **Motion-Blur** | `20/25` / `0.1688` / `63.02 ms` | `20/25` / `0.1688` / `21.61 ms` (iso) / `43.96 ms` (paired) | `18/25` raw / **`20/25`** rep / **`0.1688`** / `60.13 ms` / `54.04 ms` / `118.03 ms` | **`0/25` diffs** |
| **Settled 75-Crop Suite** | `4757.23 ms` (`63.43 ms`/crop) | `3531.64 ms` (`47.09 ms`/crop, `-25.8%`) | **`4072.47 ms`** (`54.30 ms`/crop mean; rounds `[4476.60, 4149.38, 3956.15, 3707.76] ms`) | **`0/75` diffs** |

> [!NOTE]
> *Thermal & clock-state observation:* During `D3` standalone execution, isolated single-pass latency (`53.87–76.52 ms`) and early settled rounds (`4476.60 → 3707.76 ms`) reflect dynamic Intel UHD Graphics clock ramp-up/thermal state on AC power without back-to-back paired alternating execution against `C0`. Even within `D3`, Round 4 (`3707.76 ms`, `49.44 ms/crop`) approached the Stage C interleaved `C1` paired mean (`3531.64 ms`), while all three per-subset means (`53.87`, `76.52`, `60.13 ms`) remained well below Stage C `C0` (`79.81`, `92.67`, `63.02 ms`).

### 4.2 Production 75-Frame Street Video Comparison (`multi_vehicle_indian_street_gt.mp4`)

| Metric | Stage C `C0` (Baseline) | Stage C `C1` Benchmark | Stage D `D3` Run 1 | Stage D `D3` Run 2 | Delta (`D3` vs `C0`) |
| --- | --- | --- | --- | --- | --- |
| **Total Elapsed** | `—` | `—` | `13.52 s` | `10.46 s` | `—` |
| **Processing FPS** | `5.83` (paired) / `8.11` (cold) | `6.10` (paired) / `7.25` & `5.47` | `5.55` | **`7.17`** | Steady on `round_2` (`obj_det=32.74 ms`) |
| **Mean Frame Latency** | `—` | `—` | `167.92 ms` | **`129.59 ms`** | `—` |
| **Mean Obj / Plate / OCR Stage** | `— / — / 27.33 ms` (paired) | `— / — / 16.39 ms` (paired) | `65.41 / 86.09 / 16.40 ms` | `32.74 / 79.98 / 16.84 ms` | **`-38.4%` to `-40.0%` OCR stage** |
| **Actual OCR Executions** | `49` | `31` | **`31`** | **`31`** | **`-36.7%` (`-18` calls)** |
| **OCR Calls Saved by Cache** | `—` | `—` | **`159`** (`141` pos + `18` neg) | **`159`** (`141` pos + `18` neg) | `18` negative hits recovered |
| **Track 4 OCR Calls** | `31` | `13` | **`13`** | **`13`** | **`-58.1%`** |
| **DBNet / CRNN GPU Calls** | `85 / 85` | `49 / 49` | **`49 / 49`** | **`49 / 49`** | **`-42.4%` GPU calls** |
| **CPU Fallbacks** | `0` | `0` | **`0`** | **`0`** | `0` fallbacks |
| **Recognized Tracks** | `KL35F4337, KL34A465, KL35, KL34A465` | `KL35F4337, KL34A465, KL35, KL34A465` | `{1: KL35F4337, 3: KL34A465, 5: KL35, 14: KL34A465}` | `{1: KL35F4337, 3: KL34A465, 5: KL35, 14: KL34A465}` | **100% Track Parity** |

### 4.3 GPU Integrity, Init/Warmup, and Process Memory Lifecycle (`D3`)

- **Init & Warmup:** `init_ms = 6532.39 ms`, `warmup_ms = 262.16 ms`.
- **OCR Dataset GPU Execution:** `det_gpu_calls = 88` (`100.0%`), `rec_gpu_calls = 90` (`100.0%`), `cpu_fallbacks = 0`, `rejected_shapes_count = 0`, `ort_sessions_live = 0`.
  - **DBNet Bucket Distribution:** `1x3x192x352: 41`, `1x3x352x352: 7`, `1x3x416x416: 43`.
  - **CRNN Bucket Distribution:** `1x3x48x320: 113`, `1x3x48x480: 10`.
- **Memory Trajectory (MB):**

| Phase Checkpoint | Working Set (`ws_mb`) | Peak WS (`peak_ws_mb`) | Private Bytes (`priv_mb`) | Unique Set Size (`uss_mb`) |
| --- | --- | --- | --- | --- |
| `baseline` | `250.54` | `250.54` | `706.68` | `199.89` |
| `post_init` | `592.36` | `603.49` | `1075.34` | `498.99` |
| `post_warmup` | `640.14` | `642.12` | `1095.26` | `544.15` |
| `end_ocr` | `709.09` | `836.05` | `1154.97` | `610.72` |
| `post_del_ocr` | `917.93` | `1218.48` | `1309.41` | `766.49` |
| `end_video` | `1219.82` | `1320.06` | `1622.94` | `1024.89` |

*(Note: `end_ocr` peak working set `836.05 MB` aligns closely with Stage C `C0` `831.70 MB` and Stage C `C1` `830.03–830.72 MB`. `post_del_ocr` increased to `917.93 MB` inside the D3 script because `D3` immediately initialized a secondary `use_cls=True` OpenVINO GPU classifier sanity check before releasing handles.)*

---

## 5. Rule 5 — Regression Test Suite Verification

All 7 repository test scripts ran sequentially after the final production edits (`D1 + D2.1 + D2.2 + D2.3`) and exited with code `0`:

1. [test_f2_2_ocr_memory_hygiene.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_2_ocr_memory_hygiene.py) — **PASS (`4/4`):** `ORT=0`, clean `use_cls=True` GPU lifecycle, monotonic/bounded 100-crop memory, zero GPU/CPU leaks.
2. [test_f2_1_2_e5b_integration.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_2_e5b_integration.py) — **PASS (`2/2`):** `E5b_416_aspect_up284` settings, `20/25` low-light exact match, `0` fallbacks.
3. [test_f2_1_gpu_execution_integrity.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_gpu_execution_integrity.py) — **PASS (`4/4`):** `strict_gpu=True` enforcement, static bucket conformance, `100%` GPU execution.
4. [test_ocr_phase_e.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_ocr_phase_e.py) — **PASS (`7/7`):** Preprocessing pipeline, Indian format heuristics, Clean `23/25` / Blur `20/25` parity, `100%` GPU.
5. [test_intel_gpu_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_intel_gpu_backend.py) — **PASS:** OpenVINO `GPU.0` selection, YOLO object/plate OpenVINO GPU execution, health telemetry contract.
6. [test_system.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_system.py) — **PASS (`6/6`):** End-to-end 75-frame video & ByteTrack pipeline verification.
7. [test_visionguard_api.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_visionguard_api.py) — **PASS (`5/5` groups):** SPA, `/api/state`, `/api/infer/image`, `/api/upload/video` + `/ws/stream`, `/ws/stream` live camera + reset, HITL & `/api/settings`.

---

## 6. Rule 6 — Live Server Verification (`D4`)

A live server instance (`uvicorn backend.server:app --host 127.0.0.1 --port 8080`, background task `task-3916`, PID `28008`) was started against the updated codebase and exercised end-to-end via [D4_live_server.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_d/D4_live_server.json):

| Endpoint / Flow | HTTP / WS Status | Verified Live Payload Highlights |
| --- | --- | --- |
| **`GET /api/health` (Initial)** | `200 OK` | `ok: true`, `active_backend: "INTEL_GPU"`, `object_detector_device: "OpenVINO GPU.0 FP16"`, `plate_detector_device: "OpenVINO GPU.0 FP16"`, `ocr_device: "OpenVINO GPU.0 FP32/FP16 (PP-OCRv4)"`, `openvino_version: "2026.5.0-23836-f36b4c17f38-releases/2026/5"`, `fallback_used: false`, `fallback_reason: null` |
| **`GET /` (React SPA)** | `200 OK` | Serves built bundle containing `"AI VisionGuard"` |
| **`GET /api/state`** | `200 OK` | Full 29-key VisionGuard state schema preserved |
| **`POST /api/infer/image`** | `200 OK` (`696.37 ms` HTTP round-trip) | `source_mode: "image"`, `number_plates: 1`, `plates: ["TN18D1866"]` |
| **`WS /ws/stream` (`camera_frame` × 3 + `reset_camera`)** | `frame` × 3, `reset_ok` | `source_mode: "camera"`, `analyzed_frames: [1, 2, 3]`, `plates: ["TN18D1866"]`, clean reset |
| **`POST /api/upload/video` + `WS /ws/stream` (`stream_video`, 15 frames)** | `200 OK` + `completed` | Uploaded `75`-frame street video, streamed `15` frames (`skipped_frames: 0`), `unique_tracks: 5`, `KL34A465` recognized, exported readable `997,302`-byte MP4 (`GET /api/recordings/...` `200 OK`); temporary test video & output recording deleted after check |
| **Auxiliary Endpoints (`/api/benchmarks`, `/api/reports`, `/api/recordings`, `/api/export/csv`)** | `200 OK` | `reports: 30`, `recordings: 8`, valid CSV header |
| **`GET /api/health` (Post-Requests)** | `200 OK` | `fallback_used: false`, `total_plate_detections: 32`, `total_ocr_attempts: 8`, **`cached_ocr_hits: 24`**, `rejected_unreadable: 15`, `avg_ocr_ms: 21.8`, `p95_ocr_ms: 23.7` |
| **Uvicorn Server Logs (`task-3916.log`)** | Clean (`28` lines) | Every HTTP request returned `200 OK`; both YOLO models loaded in `LATENCY` mode on `GPU.0`; **zero exceptions, warnings, or CPU fallbacks** |

*(Environment note: In this Windows PowerShell environment, loopback HTTP checks require bypassing ambient shell proxy variables via `requests.Session.trust_env = False`.)*

---

## 7. Explicit Exclusions, Residual Risks & Rollback Plan

- **Explicitly Excluded:** `B5` (`C2` candidate), `B6a`, `B6b`, and Phase F2.4 work were **not** modified or integrated. Frontend, API schemas, object/plate detectors, ByteTrack/BotSORT tracker configs, ONNX weights, and CTC dictionary remain untouched by Stage D.
- **Thermal / Clock Caveat:** Under sustained single-GPU workloads (`YOLO26n` + `YOLO416` + `PP-OCRv4`), integrated iGPU clock frequency varies with recent GPU load, explaining why settled 75-crop rounds improved monotonically from `4476.60 ms` to `3707.76 ms` while initial cold/single-pass latency varied slightly across standalone runs (`53.87–76.52 ms`). Functional correctness, cache behavior, and `100%` GPU residency remained invariant.
- **Exact Rollback Procedure:** To revert `src/pipeline.py` and `src/ocr_engine.py` to exact pre-Stage-D production state:

```powershell
Copy-Item "C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f23_stage_d_backup_20261208_1855\pipeline.py.pre_f23_d" "AI-VISION-SYSTEM\src\pipeline.py" -Force
Copy-Item "C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f23_stage_d_backup_20261208_1855\ocr_engine.py.pre_f23_d" "AI-VISION-SYSTEM\src\ocr_engine.py" -Force
```

---

## 8. Final Stop Notice

Phase F2.3 **Stage D is complete**. All production files, benchmarks, tests, live server verification, and Stage D documentation are finalized. Execution stops here awaiting user review and explicit approval before any future phase.
