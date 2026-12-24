# VisionGuard Phase F2.2 — OCR Memory Hygiene & Initialization Report

**Scope:** Phase F2.2 ONLY — Elimination of unnecessary eager ONNX Runtime (`ort.InferenceSession`) initialization in `NumberPlateOCR` while preserving the verified `E5b_416_aspect_up284` Intel GPU OCR pipeline, 6,625-character CTC dictionary, `accuracy` mode orientation classifier (`use_cls=True`), and CPU fallback paths.

**Test / Benchmark Environment:**
- Workspace: `AI-VISION-SYSTEM`, Python `3.11.18` (`.venv`)
- Accelerator: Intel integrated graphics (`OpenVINO GPU.0`, DBNet `FP32` static buckets `[1,3,192,352]`, `[1,3,352,352]`, `[1,3,416,416]`; CRNN `FP16` static buckets `[1,3,48,320]`, `[1,3,48,480]`)
- Power state verified for pre- and post-change benchmarks: AC power (`Win32_Battery` `BatteryStatus=2`; `87%` pre-F2.2, `90%` post-F2.2)

---

## 1. Problem

Even when `NumberPlateOCR` was configured to run entirely on OpenVINO (`ov_gpu`, `ov_cpu`, or `auto` selecting OpenVINO), initializing `NumberPlateOCR` eagerly instantiated `RapidOCR(**ocr_kwargs)`, allocating three ONNX Runtime (`ort.InferenceSession`) CPU inference sessions (`det`, `cls`, `rec`), discarding `det` and `rec`, and leaving a live `OrtInferSession` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) allocated in process memory even when `use_cls=False` (`fast_mode=True`, `balanced`, `realtime`). This added transient memory spikes, unnecessary ORT thread-pool/session setup work, and over `2.3 seconds` of wasted cold OCR startup latency.

---

## 2. Root Cause

1. **Unconditional `RapidOCR(**ocr_kwargs)` call in `NumberPlateOCR.__init__`:**
   Previously, [ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) constructed a full native `RapidOCR` engine (which synchronously constructs `TextDetector` -> `OrtInferSession`, `TextClassifier` -> `OrtInferSession`, and `TextRecognizer` -> `OrtInferSession` + `CTCLabelDecode`) before calling `_init_accelerated_sessions()`.
2. **Leaked `text_cls` ORT session and discarded `det`/`rec` ORT sessions:**
   `_init_accelerated_sessions()` only replaced `self._engine.text_det.infer` and `self._engine.text_rec.session` with `_OpenVINOOCRSessAdapter` instances. `self._engine.text_cls.infer` remained an active `ort.InferenceSession` pointing to `ch_ppocr_mobile_v2.0_cls_infer.onnx` even in `fast_mode=True` (`use_cls=False`).
3. **Duplicate `RapidOCR(**ocr_kwargs)` call in `_fallback_to_ort_cpu()`:**
   `_fallback_to_ort_cpu()` executed `RapidOCR(**ocr_kwargs)` inside `try:` and immediately executed `self._engine = RapidOCR(**ocr_kwargs)` a second time unconditionally, allocating 6 `OrtInferSession` instances instead of 3 on runtime fallback.

---

## 3. Files Changed

| File | Action | Summary |
|---|---|---|
| [ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) | Modified (`1332` -> `1556` lines) | Extracted PP-OCRv4 CTC dictionary directly from OpenVINO `rt_info` / ONNX `metadata_props` without ORT; added ORT-free RapidOCR skeleton builder (`_build_openvino_rapidocr`), OpenVINO `cls` support when `use_cls=True`, shared `_build_ort_rapidocr()` helper, fixed duplicate call in `_fallback_to_ort_cpu()`, and added `cls_enabled`/`cls_loaded` to `get_execution_stats()`. |
| [test_f2_2_ocr_memory_hygiene.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_2_ocr_memory_hygiene.py) | Created | Verifies 6,625-char CTC dictionary SHA-256 parity, zero `ort.InferenceSession` constructions/live objects across OpenVINO paths (`fast_mode=True`, `use_cls=True`, `ov_cpu`, `auto`, `strict_gpu`), explicit `ort_cpu` + `_fallback_to_ort_cpu()` (3 sessions), and Clean 25-plate parity. |
| [PHASE_F2_2_OCR_MEMORY_OPTIMIZATION_REPORT.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/documentation/PHASE_F2_2_OCR_MEMORY_OPTIMIZATION_REPORT.md) | Created | Phase F2.2 engineering report. |

---

## 4. Implementation

1. **ORT-Free Character Dictionary Extraction ([ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L197-L288)):**
   - Added pure-stdlib ONNX protobuf `ModelProto.metadata_props` parser (`_read_varint`, `_skip_proto_field`, `_read_onnx_metadata_props`) and `_extract_onnx_character_list(onnx_path, ov_model=None, key="character")`.
   - Primary extraction reads `ov_model.get_rt_info()["framework"]["character"]` directly from the OpenVINO model already loaded by `_OpenVINOOCRSessAdapter.__init__` (`extract_char_dict=True` on CRNN), with `_read_onnx_metadata_props` as fallback.
   - Added `have_key()` and `get_character_list()` on `_OpenVINOOCRSessAdapter` ([ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L372-L386)) so RapidOCR's `CTCLabelDecode` builds the exact 6,625-entry character map (`6,623` model entries + `" "` appended + `"blank"` inserted at index `0`) without `OrtInferSession`.
2. **ORT-Free RapidOCR Pipeline Assembly ([ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L724-L813)):**
   - Added `_build_openvino_rapidocr(ov_det, ov_rec, ov_cls=None)` constructing `RapidOCR`, `TextDetector` (`DBPostProcess`), `TextRecognizer` (`CTCLabelDecode`), and optional `TextClassifier` (`ClsPostProcess`) skeletons wired directly to `_OpenVINOOCRSessAdapter` instances.
   - When `self.use_cls` is `False` (`balanced`, `realtime`, default `fast_mode=True`), `text_cls` is set to `None` and `ch_ppocr_mobile_v2.0_cls_infer.onnx` is never loaded or compiled.
   - When `self.use_cls` is `True` (`accuracy` mode), `ch_ppocr_mobile_v2.0_cls_infer.onnx` compiles cleanly onto OpenVINO (`GPU.0` FP16 under `ov_gpu`, `CPU` FP32 under `ov_cpu`), keeping `ort.InferenceSession` count at `0`.
3. **Preserved Lazy ORT CPU Fallback ([ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L724-L729), [ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L1199-L1214)):**
   - Moved `RapidOCR(**self._ocr_kwargs)` creation into `_build_ort_rapidocr()`, invoked **only** when `ocr_runtime="ort_cpu"`, when non-strict OpenVINO init fails/is unavailable, or during `_fallback_to_ort_cpu()`.
   - Removed the duplicate unconditional `RapidOCR(**ocr_kwargs)` call in `_fallback_to_ort_cpu()` and cleared `self._ov_cls_adapter = None`.

---

## 5. Tests

All 7 test suites in `AI-VISION-SYSTEM/tests` ran and passed (`exit code 0`) after the final edit:

| Test Suite | Result | Verified Scope |
|---|---|---|
| [test_f2_2_ocr_memory_hygiene.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_2_ocr_memory_hygiene.py) | PASS (4/4 checks) | `6625`-char CTC SHA-256 parity (`rt_info` + protobuf fallback vs ORT), `0` `ort.InferenceSession.__init__` calls and `0` live ORT objects across `ov_cpu`, `ov_gpu` (`fast_mode=True` and `use_cls=True`), `auto`, and `strict_gpu=True` failure guard; explicit `ort_cpu` (`3` ORT sessions) and `_fallback_to_ort_cpu()` (`0 -> 3` ORT sessions); Clean `23/25` parity with `0` ORT sessions. |
| [test_f2_1_2_e5b_integration.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_2_e5b_integration.py) | PASS | `E5b_416_aspect_up284` production `AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")`: Clean `23/25`, Low-Light `20/25`, Motion-Blur `20/25`, `100.0%` GPU coverage, strict off-bucket rejection (`[1,3,224,512]`). |
| [test_f2_1_gpu_execution_integrity.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_gpu_execution_integrity.py) | PASS | Bounded `det` preprocess, invalid crops, strict vs auto modes, GPU bucket coverage and off-bucket telemetry. |
| [test_ocr_phase_e.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_ocr_phase_e.py) | PASS | Indian plate regex/validation, anti-hallucination, GT & stress conditions, OpenVINO->CPU fallback, track cache & voting, vehicle-plate geometry, streaming API telemetry. |
| [test_intel_gpu_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_intel_gpu_backend.py) | PASS | Default `INTEL_GPU` backend, CPU fallback, runtime GPU error protection, frontend/API E2E. |
| [test_system.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_system.py) | PASS (6/6 checks) | Levenshtein/CER, geometry association, track cache, Colab notebook structure, EXIF loader, validators. |
| [test_visionguard_api.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_visionguard_api.py) | PASS | FastAPI `/`, `/api/state`, `/api/infer/image`, WebSocket `/ws/stream` video & live camera, benchmarks/reports/recordings/CSV/HITL/settings endpoints. |

---

## 6. Before / After Measurements

Measured on AC power in clean isolated Python subprocesses running `NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)` over all `25 x 3` (`Clean`, `Low-Light`, `Motion-Blur`) benchmark samples (`pre_f22_baseline.json` vs `post_f22_baseline.json`):

| Metric | Pre-F2.2 | Post-F2.2 | Delta |
|---|---|---|---|
| Eager `OrtInferSession.__init__` calls on init | `3` (`det`, `cls`, `rec`) | `0` | `-3` (`-100%`) |
| Live `ort.InferenceSession` count (post-init & post-warmup) | `1` (`ch_ppocr_mobile_v2.0_cls_infer.onnx`) | `0` | `-1` (`-100%`) |
| Live `ort.InferenceSession` in `use_cls=True` (`accuracy`) | `1` (leaked ORT `cls`) | `0` (OpenVINO `GPU.0`) | `-1` (`-100%`) |
| CTC dictionary length | `6625` | `6625` | Identical |
| CTC dictionary SHA-256 (`"\n".join(chars)`) | `7a5562d5...57594506b` | `7a5562d5...57594506b` | Bit-exact match |
| First 5 / Last 5 CTC tokens | `['blank', "'", '疗', '绚', '诚']` / `['緖', '續', '紹', '懮', ' ']` | Identical | Bit-exact match |
| DBNet / CRNN GPU coverage (75-sample run) | `100%` / `100%` | `100%` (`88/88`) / `100%` (`90/90`) | `0` CPU fallbacks |
| `cls_enabled` / `cls_loaded` (`fast_mode=True`) | `False` / leaked `True` (ORT) | `False` / `False` | Unused classifier eliminated |

---

## 7. Accuracy Comparison

Exact per-sample prediction (`pred`) and raw OCR text (`raw`) comparison across all 75 plates (25 Clean + 25 Low-Light + 25 Motion-Blur):

| Dataset (N=25) | Pre-F2.2 Exact / Raw / CER | Post-F2.2 Exact / Raw / CER | Sample Diffs (`pred` or `raw`) |
|---|---|---|---|
| Clean | `23/25` (`92.0%`) / `22/25` / `0.0390` | `23/25` (`92.0%`) / `22/25` / `0.0390` | `0` (`[]`) |
| Low-Light | `20/25` (`80.0%`) / `19/25` / `0.1688` | `20/25` (`80.0%`) / `19/25` / `0.1688` | `0` (`[]`) |
| Motion-Blur | `20/25` (`80.0%`) / `18/25` / `0.1688` | `20/25` (`80.0%`) / `18/25` / `0.1688` | `0` (`[]`) |
| **Total (75 plates)** | **`63/75` (`84.0%`)** | **`63/75` (`84.0%`)** | **`0` diffs (`100%` output parity)** |

---

## 8. Memory Comparison

Captured via `psutil.Process` (`working_set_mb`, `peak_working_set_mb`, `private_committed_mb`, `uss_mb`) in identical harness processes on AC power (`pre_f22_baseline.json` vs `post_f22_baseline.json`):

| Checkpoint | Pre-F2.2 WS / Peak WS / Priv / USS (MB) | Post-F2.2 WS / Peak WS / Priv / USS (MB) | Raw Delta (WS / Priv / USS) |
|---|---|---|---|
| `baseline` (post-imports) | `263.68` / `263.70` / `713.34` / `206.83` | `249.59` / `249.74` / `705.70` / `198.78` | `-14.09` / `-7.64` / `-8.05` |
| `peak_during_init` (5 ms poll) | `635.14` / `—` / `1109.03` / `—` | `602.73` / `—` / `1087.72` / `—` | `-32.41` WS / `-21.31` Priv |
| `post_init` | `601.70` / `637.45` / `1076.56` / `504.86` | `591.58` / `602.73` / `1076.27` / `497.51` | `-10.12` (`-34.72` Peak WS) / `-0.29` / `-7.35` |
| `post_warmup` | `654.70` / `656.22` / `1102.17` / `554.41` | `639.29` / `641.26` / `1096.15` / `542.66` | `-15.41` / `-6.02` / `-11.75` |
| `end` (after 75 plates) | `673.09` / `849.85` / `1109.65` / `570.43` | `657.42` / `829.36` / `1105.21` / `558.38` | `-15.67` (`-20.49` Peak WS) / `-4.44` / `-12.05` |
| `post_del` (`del ocr; gc.collect()`) | `566.20` / `849.85` / `1014.20` / `473.64` | `548.72` / `829.36` / `1001.50` / `459.80` | `-17.48` / `-12.70` / `-13.84` |

Additionally, in a standalone import probe (without `torch` / evaluation script imports):
- Python startup (`psutil` only): `17.82 MB` WS / `9.61 MB` Priv (`onnxruntime` not imported)
- After `from src.ocr_engine import NumberPlateOCR`: `234.53 MB` WS / `690.82 MB` Priv (`onnxruntime` imported transitively by `rapidocr_onnxruntime`)
- After `NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)` (`1648.75 ms`): `579.01 MB` WS / `590.11 MB` Peak WS / `1063.20 MB` Priv
- After `ocr.warmup()` (`89.94 ms`): `626.85 MB` WS / `628.82 MB` Peak WS / `1083.11 MB` Priv

---

## 9. Performance Comparison

Measured on AC power with warm OpenVINO GPU cache (`visionguard_ov_ocr_cache`):

| Operation / Benchmark | Pre-F2.2 (ms) | Post-F2.2 (ms) | Improvement |
|---|---|---|---|
| Cold `NumberPlateOCR` `__init__` (`fast_mode=True`) | `4133.16 ms` | `1818.01 ms` | **`-2315.15 ms` (-56.0% / 2.27x faster)** |
| Cold `NumberPlateOCR` `warmup()` | `201.41 ms` | `68.30 ms` | **`-133.11 ms` (-66.1%)** |
| Cold `use_cls=True` (`accuracy`) `__init__` / `warmup()` | `—` | `1565.88 ms` / `169.49 ms` | `0` ORT sessions |
| Clean per-plate latency (mean / p50 / p95) | `63.95 / 46.51 / 172.65` | `33.08 / 23.85 / 75.45` | `-48.3%` mean / `-56.3%` p95 |
| Low-Light per-plate latency (mean / p50 / p95) | `59.69 / 49.44 / 112.48` | `30.45 / 26.80 / 55.22` | `-49.0%` mean / `-50.9%` p95 |
| Motion-Blur per-plate latency (mean / p50 / p95) | `54.39 / 49.70 / 91.71` | `28.25 / 23.82 / 49.95` | `-48.1%` mean / `-45.5%` p95 |

*(Eliminating three eager ORT CPU sessions and their intra-op thread pools alongside uncontended OpenVINO GPU execution substantially improved init and per-plate latency while keeping identical outputs.)*

---

## 10. Known Limitations

1. **Module-level `import onnxruntime` inside `rapidocr_onnxruntime`:** Importing `from rapidocr_onnxruntime import RapidOCR` in [ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py#L16) still causes Python to import the `onnxruntime` module/DLL at import time (`ort_imported=True`), even though zero `ort.InferenceSession` instances are allocated or kept alive under OpenVINO modes. Eliminating the eager package-level `onnxruntime` DLL load completely would require lazy-importing or decoupling `rapidocr_onnxruntime` helpers (intentionally avoided here to keep RapidOCR preprocessing/postprocessing upgrades clean and low-risk).
2. **Thread-safe fallback locking & remaining Phase F2.3–F2.5 items:** Phase F2.2 intentionally leaves `_fallback_to_ort_cpu` locking, strictness unification (F2.3), ByteTrack/LRU tracking & frontend/server fixes (F2.4), and `AIVisionPipeline` object reuse (F2.5) untouched for subsequent phases.
3. **Standalone `ort_cpu` fallback retains 3 ORT sessions:** By design, explicit `ocr_runtime="ort_cpu"` and runtime `_fallback_to_ort_cpu()` continue to construct native `RapidOCR(**self._ocr_kwargs)` (`det`, `cls`, `rec` = `3` ORT sessions) so fallback semantics remain 100% intact.
