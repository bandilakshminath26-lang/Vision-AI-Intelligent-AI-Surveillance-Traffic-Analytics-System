# VisionGuard Phase F2.3 — Stage B: Isolated OCR & Pipeline Optimization Report

**Scope:** Phase F2.3 **Stage B ONLY** — Isolated single-variable optimization experiments (`B1`–`B6b`) evaluated against unmodified Control (`C0`, `C0_video`) on AC power without modifying any production source files (`src/`, `backend/`, `frontend/`, `tests/` verified unchanged via SHA-256 against Stage A backups).

**Raw Measurements:** Saved under [results/metrics/phase_f23_stage_b/](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_b)  
**Experiment Runners:**
- Standalone subprocess runner: [exp_phase_f23_stage_b.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/scripts/exp_phase_f23_stage_b.py)
- Thermal-stabilized paired A/B runner: [exp_phase_f23_stage_b_paired.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/scripts/exp_phase_f23_stage_b_paired.py)

---

## 1. Stage A & Stage B Control Baselines (AC Power, `strict_gpu=True`)

- **Model Checksums Verified Unchanged Throughout:**
  - `ch_PP-OCRv4_det_infer.onnx`: `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9`
  - `ch_PP-OCRv4_rec_infer.onnx`: `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b`
  - 6,625-char CTC dictionary SHA-256: `7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b` (`0` ORT sessions)
- **Power State:** AC Power verified (`Win32_Battery` `BatteryStatus=2`) for every run (`charge 21% -> 38%`).

### Control `C0` (`NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)`)
Note on thermal behavior observed during sequential isolated runs: the first cold-to-warm subprocess (`C0` initial run and `B2a`) executed during laptop initial boost (`~28–31 ms` mean OCR), whereas all sustained subsequent subprocesses (`B2b`–`B6b`, and the refreshed warmed-cache `C0` trials in `stage_b_paired.json`) settled into steady laptop PL1 clocks (`~54–85 ms` OCR, `~2648–3305 ms` init). Consequently, **paired alternating A/B trials (`stage_b_paired.json`)** are reported alongside single-subprocess runs so latency deltas reflect real algorithmic savings rather than laptop PL2->PL1 thermal shifts.

- **Standalone Steady-State `C0.json`:** `init=2648.01 ms`, `warmup=131.60 ms`, `post_init` (`ws=594.71`, `peak=605.86`, `priv=590.98`, `uss=501.38 MB`), `end` (`ws=653.72`, `peak=831.39`, `priv=613.83`, `uss=555.44 MB`):
  - **Low-Light (25):** raw `19/25` (`CER=0.1732`), repaired `20/25` (`CER=0.1688`), `mean=76.72`, `p50=63.51`, `p95=196.13 ms`
  - **Clean (25):** raw `22/25` (`CER=0.0433`), repaired `23/25` (`CER=0.0390`), `mean=65.94`, `p50=51.30`, `p95=163.35 ms`
  - **Motion-Blur (25):** raw `18/25` (`CER=0.1818`), repaired `20/25` (`CER=0.1688`), `mean=64.00`, `p50=47.02`, `p95=80.42 ms`
- **Video Control `C0_video` (`multi_vehicle_indian_street_gt.mp4`, 75 frames):**
  - `processing_fps=7.46` (cold boost) / paired steady-state `5.20–5.23 FPS` (`mean_ocr_ms = 29.53–31.80 ms/frame`)
  - `ocr_attempts=184` tracker checks (`190` plate evaluations total), `actual_ocr_executions=49`, `positive_cache_hits=141`, `negative_cache_hits=27` (ignored in `pipeline.py:575`!), `retry_count=36`, `det_gpu_calls=85`, `rec_gpu_calls=85`, `0` fallbacks.
  - Tracks: `1: KL35F4337` (`2` calls), `2: ""` (`1`), `3: KL34A465` (`2`), `4: ""` (`31` calls despite `27` tracker cache hits), `5: KL35` (`6`), `14: KL34A465` (`1`).

---

## 2. Experiment-by-Experiment Implementation & Measurements

### B1 — Unreadable-Track Cache Correction (`pipeline.py:571-596`)
- **Variable Changed:** When `self.tracker.should_run_ocr(...)` returns `False`, handle valid negative cache hits (`cached is not None and cached.ocr_calls > 0` with `best_text == ""`) by returning a cached `UNREADABLE` `OCRResult` (`validation_reason="track_negative_cache_reuse"`) and skipping `ocr_engine.recognize()` instead of falling through because `cached.best_text` is empty. Retry intervals (`ocr_interval // 2 = 3`, `2 * ocr_interval`, and early retry when `improved`) remain unchanged and unreadable tracks are never permanently locked.
- **Standalone (`B1.json`):** `actual_ocr_executions: 49 -> 31` (`-36.7%`), `det_gpu_calls: 85 -> 49` (`-42.4%`), `rec_gpu_calls: 85 -> 49` (`-42.4%`), `retry_count: 36 -> 18` (`-50.0%`), `negative_cache_hits=18` (`cache_hits_actual_skipped: 141 -> 159`), Track `4` calls: `31 -> 13` (`-58.1%`). Standalone FPS dipped (`7.46 -> 5.28`) solely because `YOLO26n` `obj_det_ms` slowed (`44.34 -> 68.46 ms`) under post-cold thermal shift.
- **Paired Steady-State Alternating Video (`stage_b_paired.json`, 2 rounds each):**

| Run | Processing FPS | Frame ms | Obj Det ms | Plate Det ms | OCR ms | Actual OCR Execs | Pos / Neg Skips | Retries | Recognized Tracks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `C0_r1` | `5.20` | `181.39` | `64.60` | `84.95` | `31.80` | `49` | `141` / `0` (`27` ignored) | `36` | `1:KL35F4337, 3:KL34A465, 5:KL35, 14:KL34A465` |
| `C0_r2` | `5.23` | `179.28` | `65.21` | `84.52` | `29.53` | `49` | `141` / `0` (`27` ignored) | `36` | Same |
| `B1_r1` | `4.95` | `189.14` | `67.97` | `102.90` | `18.21` | **`31`** | `141` / **`18`** | **`18`** | Same |
| `B1_r2` | **`5.79`** | **`162.58`** | `60.60` | `84.72` | **`17.05`** | **`31`** | `141` / **`18`** | **`18`** | Same |

- **Result:** **PASS — Strong Winner.** Mean per-frame OCR time dropped **`30.67 -> 17.63 ms` (`-42.5%`)**, actual GPU OCR calls dropped **`-36.7%`**, GPU DBNet/CRNN executions dropped **`-42.4%`**, with `100%` recognized track parity and `0` fallbacks.

---

### B2a / B2b — Lazy Candidate-1 Preprocessing & 256-Entry Gamma LUT (`ocr_engine.py`)
- **Variables Changed:**
  - `B2a`: Defer Candidate-1 resize + gamma/border build until Candidate-0 fails early-exit (retaining `np.power(..., 0.72)`).
  - `B2b`: Same lazy Candidate-1 build + replace float32 `np.power(plain_up/255.0, 0.72)` with a precomputed 256-entry `cv2.LUT`.
- **Standalone (`B2a.json`, `B2b.json`):**
  - `cand1_constructed_count` fell **`74 -> 14` (`-81.1%` builds across 75 crops; `14/14` actually used)**.
  - `B2b` `gamma_build_ms` on the actual retries: `2.86–3.70 ms` (vs `9.35 ms` `B2a` `np.power`).
  - `B2b` `gamma_max_pixel_diff = 0`, `gamma_mean_pixel_diff = 0.0` (exact 3-channel uint8 LUT equivalence).
  - Note: an earlier first pass of `B2b` reported a spurious `255` pixel diff due to `(1, 256)` vs `(1, 256, 1)` broadcasting in the test helper; fixed and re-verified on 3-channel data (`0` max diff).
  - Standalone `B2a` (early cool window) hit `25.56–31.05 ms`, `B2b` (warm window) hit Low-Light `73.53 ms`, Clean `57.39 ms`, Motion-Blur `52.42 ms`; `0/75` sample diffs vs `C0`.
- **Paired Steady-State E2E (`b2_e2e_75crops`, 4 alternating rounds x 75 crops):**
  - `Orig Eager`: `median 4950.03 ms`, `mean 4958.70 ms`, `min 4613.93 ms`
  - `B2a (Lazy + pow)`: `median 4621.55 ms` (`-6.6%`), `mean 4612.55 ms` (`-7.0%`), `min 4494.29 ms`
  - `B2b (Lazy + LUT)`: `median 4663.96 ms` (`-5.8%`), `mean 4624.40 ms` (`-6.7%`), `min 4223.17 ms` (`-8.5%`)
- **Result:** **PASS — Winner (`B2b` preferred)** for eliminating 81% of Candidate-1 prep + pixelwise `pow()`.

---

### B3a / B3b — Float32 DBNet Normalization (`_BoundedDetPreProcess`)
- **Variables Changed:**
  - `B3a`: Replace `DetPreProcess.normalize` (`float64` `mean`/`std` promotion) with in-place `float32` linear transform `resized.astype(float32) * alpha_f32 + beta_f32` followed by CHW contiguous copy.
  - `B3b`: Precomputed 256-entry `float32` 1D lookup `lut_f32[resized]` (falling back to `B3a` if channel stats are non-uniform) + CHW contiguous copy.
- **Numerical & Accuracy Parity:** Both `B3a` and `B3b` recorded **`max_abs_tensor_diff = 0.0`**, **`mean_abs_tensor_diff = 0.0`**, exact `(1, 3, H, W) float32` shapes, and **`0/75` OCR output diffs** (`100%` DBNet & CRNN GPU).
- **Standalone Micro / E2E (`B3a.json`, `B3b.json`):**
  - `B3a`: `det_norm_mean_ms = 2.37 ms` (vs `5.25 ms` ref), E2E Low-Light `65.12 ms`, Clean `57.90 ms`, Motion-Blur `71.18 ms`.
  - `B3b`: `det_norm_mean_ms = 1.87 ms` (vs `4.36 ms` ref), E2E Low-Light `77.45 ms`, Clean `69.63 ms`, Motion-Blur `61.64 ms`.
- **Paired Steady-State Micro (`b3_det_norm_75crops`, 15 alternating rounds x 75 crops):**
  - `Orig (float64)`: `median 296.69 ms`, `mean 320.49 ms`, `min 252.29 ms` (`~4.0–4.3 ms`/crop)
  - `B3a (float32 math)`: `median 131.11 ms` (**`-55.8%`**), `mean 144.05 ms` (`-55.1%`), `min 112.66 ms` (`~1.75 ms`/crop)
  - **`B3b (float32 LUT)`**: **`median 86.77 ms` (`-70.8%` / `3.42x faster`)**, **`mean 106.23 ms` (`-66.9%`)**, **`min 77.99 ms`** (`~1.16 ms`/crop)
- **Result:** **PASS — Winner (`B3b` with `B3a` non-uniform fallback)** with bit-exact `0.0` tensor difference.

---

### B4 — `CV_32F` + `cv2.meanStdDev` Blur/Luma & Grayscale Reuse (`ocr_engine.py`)
- **Variable Changed:** Replace `cv2.Laplacian(gray_q, cv2.CV_64F).var()` + `np.mean(gray_q)` with `cv2.Laplacian(gray_q, cv2.CV_32F)` + `cv2.meanStdDev(lap)` (`std^2`) + `cv2.mean(gray_q)[0]`, and reuse `gray_q` inside `preprocess_crop` skew estimation whenever `_resize_to_target_range` does not resize the crop.
- **Accuracy & Blur Classification Parity (`B4.json`):**
  - **`classification_agreement = 75/75` (`100%`)**, **`false_positives = 0`**, **`false_negatives = 0`**, **`max_rel_blur_diff_pct = 0.0%`**, **`0/75` OCR output diffs**.
  - Standalone `bench_75`: `561.06 ms` (`CV_64F`) -> `213.32 ms` (`CV_32F`, `-62.0%`), E2E Low-Light `85.75 ms`, Clean `55.41 ms`, Motion-Blur `53.66 ms`.
- **Paired Steady-State Micro (`b4_blur_luma_75crops`, 15 alternating rounds x 75 crops):**
  - `Orig (CV_64F)`: `median 654.86 ms`, `mean 661.77 ms`, `min 457.72 ms`
  - **`B4 (CV_32F + meanStdDev)`**: **`median 263.36 ms` (`-59.8%` / `2.49x faster`)**, **`mean 284.84 ms` (`-57.0%`)**, **`min 226.12 ms`** (saves `~5.0–5.2 ms`/crop plus avoided `cvtColor` in `preprocess_crop`).
- **Result:** **PASS — Winner.** Safe mathematical equivalence (`0.0%` max rel diff) and huge CPU savings.

---

### B5 — OpenVINO Initialization Optimization (`ocr_engine.py`)
- **Variable Changed:** Reuse a single `ov.Core()` across device probing and model compilation; call `core.read_model()` **once per ONNX file** (`5 -> 2` calls) and `base_model.clone()` per static GPU bucket while preserving `5/5` `compile_model` calls, `CACHE_DIR`, precision hints, and `GPU.0` devices.
- **Standalone (`B5.json`):** `read_model_calls: 5 -> 2`, `compile_model_calls: 5 -> 5`, `det_exec_devices: ['GPU.0'] f32`, `rec_exec_devices: ['GPU.0'] f16`, `0/75` OCR diffs.
- **Paired Cold Subprocess Init (`init_paired`, 3 alternating pairs):**
  - `Orig C0`: `init_ms = [2935.29, 3305.40, 2648.01]` -> **mean `2962.90 ms`**, median `2935.29 ms`, `peak_ws mean = 605.86 MB`, `priv mean = 591.04 MB`
  - `B5`: `init_ms = [2837.50, 2971.98, 2414.48]` -> **mean `2741.32 ms` (`-221.58 ms` / `-7.5%`)**, median `2837.50 ms` (`-97.79 ms`), `peak_ws mean = 605.91 MB`, `priv mean = 591.36 MB`
- **Result:** **PASS — Modest Benefit / Low Risk.** Eliminates redundant ONNX disk reads and duplicate `ov.Core()` initialization cleanly (~`222 ms` mean init savings, neutral RAM).

---

### B6a / B6b — InferRequest Buffer Optimization (`_OpenVINOOCRSessAdapter`)
- **Variables Changed:**
  - `B6a (Persistent Preallocated Pad)`: Replace per-call `np.zeros(chosen)` with persistent preallocated per-bucket buffers under `_infer_lock`, explicitly zeroing dirty bottom/right strips whenever input `h`/`w` shrinks, passed via `req.infer({0: buf})`.
  - `B6b (Direct Tensor Write/Read)`: Write directly into `req.get_input_tensor(0).data` (with shrink strip zeroing), call `req.infer()`, and copy `req.get_output_tensor(0).data`.
- **Safety & Equivalence (`B6a.json`, `B6b.json`):**
  - `det_shrink_grow_max_abs_diff = 0.0`, `rec_shrink_grow_max_abs_diff = 0.0` (verified on growing/shrinking random shapes `(192,352)->(100,220)->(350,350)->(120,240)` and widths `460->180->310->140`).
  - `concurrent_safety_passed = True` (2-thread `ThreadPoolExecutor` over 12 mixed-size crops).
  - `0/75` OCR output diffs vs `C0`.
  - End memory (`end.peak_ws_mb`: `833.71 MB` B6a, `831.97 MB` B6b vs `831.39 MB` C0 — neutral).
- **Paired Steady-State Adapter Benchmark (`b6_det_and_rec_tensor_paths`, 5 rounds x `88` DBNet & `90` CRNN tensors):**

| Adapter / Mode | Orig (`np.zeros`) Median / Mean (ms) | `B6a` (`Persist Pad`) Median / Mean (ms) | `B6b` (`Direct Tensor`) Median / Mean (ms) |
|---|---|---|---|
| **DBNet (`88` calls)** | `1074.87` / `975.73` (`min 631.55`) | `978.68` (`-8.9%`) / `923.46` (`-5.4%`) | **`854.61` (`-20.5%`) / `814.00` (`-16.6%`)** |
| **CRNN (`90` calls)** | `1040.75` / `941.75` (`min 672.03`) | `1001.86` (`-3.7%`) / `940.46` (`-0.1%`) | **`1062.91` (`+2.1%`) / `1037.96` (`+10.2%` SLOWER)** |

- **Result:** **Mixed / Reject Unified `B6b`.** `B6b` significantly accelerates DBNet (`-16.6%` mean), **but regressed CRNN by `+10.2%` mean (`+96.2 ms`)**, likely due to OpenVINO host-device synchronization overhead on small dynamic-slice FP16 tensors. `B6a` is safe and modest on DBNet (`-8.9%` median), neutral on CRNN.

---

## 3. Consolidated Dataset, Memory & GPU Integrity Summary

Across **all** isolated runs (`C0`, `B2a`, `B2b`, `B3a`, `B3b`, `B4`, `B5`, `B6a`, `B6b`):
- **Low-Light Exact / CER:** `20/25` repaired (`19/25` raw), `CER=0.1688` (`0` diffs vs Control)
- **Clean Exact / CER:** `23/25` repaired (`22/25` raw), `CER=0.0390` (`0` diffs vs Control)
- **Motion-Blur Exact / CER:** `20/25` repaired (`18/25` raw), `CER=0.1688` (`0` diffs vs Control)
- **GPU Integrity:** `100.0%` DBNet GPU coverage, `100.0%` CRNN GPU coverage, `0` CPU fallbacks, `0` ORT sessions
- **Memory Range (`end`):** Working Set `653.07–658.64 MB`, Peak WS `831.19–833.71 MB`, Private `613.25–618.70 MB` (stable within +/-`5 MB` of `C0`).

*(Note on `tests/`: No production files were modified during Stage B, so production codebase remains on the verified F2.2 baseline where all 7 suites pass; full end-to-end test execution of integrated changes belongs to Stage D/E.)*

---

## 4. Ranking, Rejections & Stage C Recommendation

### Ranked by Measured Benefit & Safety
1. **Rank 1 — `B1` (Unreadable-track negative cache correction):** Highest end-to-end video impact (`-42.5%` OCR stage time, `-36.7%` OCR calls, `-42.4%` GPU OCR executions, fixes skipped-call telemetry). Risk: **Low**. -> **Recommend for Production**.
2. **Rank 2 — `B4` (`CV_32F` + `meanStdDev` blur check + grayscale reuse):** Largest guaranteed single-plate CPU savings (`~5.0–5.2 ms/crop`, `2.49x` faster blur check, `75/75` agreement, `0.0%` diff). Risk: **Very Low**. -> **Recommend for Production**.
3. **Rank 3 — `B2b` (Lazy Candidate-1 + 256-LUT gamma):** Eliminates `81.1%` of Candidate-1 builds and speeds gamma `~2.5–3.3x` (`0` uint8 pixel diff, `-6.7%` E2E 75-crop mean). Risk: **Very Low**. -> **Recommend for Production**.
4. **Rank 4 — `B3b` (Float32 256-LUT DBNet norm + Float32 math fallback):** **`3.42x` faster normalization (`-70.8%` median, saves `~2.8 ms/crop`)**, `0.0` tensor diff. Risk: **Very Low**. -> **Recommend for Production**.
5. **Rank 5 — `B5` (Single `ov.Core` + single `read_model` + `model.clone()`):** Saves `~222 ms` cold init (`3/5` fewer ONNX reads), identical runtime & accuracy. Risk: **Low**. -> **Optional Low-Risk Production Inclusion**.
6. **Rank 6 — `B6a` (Persistent zero-padded buffer):** Modest DBNet gain (`-8.9%` median), neutral CRNN, adds stateful buffer dirty-region tracking under lock. Risk: **Low–Med**. -> **Defer (optional unless further DBNet latency needed)**.
7. **Rank 7 — Rejected / Research Needed:**
   - **`B6b` on CRNN:** **REJECTED** (`+10.2%` mean regression vs baseline).
   - **`B6b` on DBNet-only:** **FURTHER RESEARCH** (`-16.6%` mean gain measured in paired runs, but mixed CRNN behavior warrants driver/OpenVINO version validation and careful `direct_tensor` isolation before production).

### Recommended Smallest High-Value Bundle for Stage C Verification
Combine **`B1 + B4 + B2b + B3b`** (plus optional **`B5`** for startup) into a unified Stage C candidate evaluation prior to Stage D production integration.

---

**Stopped at end of Stage B as instructed. No production files were modified. Awaiting your approval to proceed to Stage C (Best Validated Configuration Selection & Combined Benchmark).**
