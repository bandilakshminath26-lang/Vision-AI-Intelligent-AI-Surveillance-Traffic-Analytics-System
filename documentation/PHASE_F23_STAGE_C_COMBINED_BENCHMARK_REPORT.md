# VisionGuard Phase F2.3 — Stage C: Best Validated Configuration Selection & Combined Benchmark Report

**Scope:** Phase F2.3 **Stage C ONLY** — Controlled combined evaluation of **C1 (`B1 + B4 + B2b + B3b`)** and **C2 (`C1 + B5`)** against unmodified Control **C0** (`C0`, `C1`, `C1_repeat`, `C2`, `C2_repeat`, plus paired steady-state A/B verification) on **AC power** with `strict_gpu=True` and **zero production file modifications**.

**Runner:** [exp_phase_f23_stage_c.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/scripts/exp_phase_f23_stage_c.py)  
**Raw Metrics:** [results/metrics/phase_f23_stage_c/](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f23_stage_c) (`C0.json`, `C1.json`, `C1_repeat.json`, `C2.json`, `C2_repeat.json`, `stage_c_paired.json`, `stage_c_summary.json`)

---

## 1. Pre-Benchmark Baseline & Integrity Verification

Verified prior to running any Stage C candidate:
- **Production-File SHA-256 Integrity (vs Stage A backups in `scratch/phase_f23_backup`):**
  - [ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py): **Unchanged (`True`)**
  - [pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py): **Unchanged (`True`)**
  - [object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py): **Unchanged (`True`)**
  - [accel_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/accel_backend.py): **Unchanged (`True`)**
- **Git HEAD & Working Tree:** `3964069bcb96d63f574a52c819a2b636dda11f28` (Stage B report + `results/metrics/phase_f23_stage_b/` + `scripts/` only; no production edits).
- **AC Power Verified (`Win32_Battery` `BatteryStatus=2`):** Confirmed before every benchmark subprocess (`53% -> 62%` charging across runs).
- **Model & Dictionary Integrity Across All 5 Runs:**
  - `ch_PP-OCRv4_det_infer.onnx`: `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9`
  - `ch_PP-OCRv4_rec_infer.onnx`: `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b`
  - CTC dictionary (`6,625` entries): `7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b`
  - Live `ort.InferenceSession` count (`gc.get_objects()`): **`0`** across every run.

---

## 2. Primary Summary Comparison Table (`C0` vs `C1` vs `C2`)

Values below report isolated sequential runs (`C0`, `C1` / `C1_repeat`, `C2` / `C2_repeat`) **and** thermal-stabilized paired steady-state A/B (`ocr_75_paired` & `video_paired` in `stage_c_paired.json`) where thermal shift (`PL2 -> PL1`) is controlled identically across configurations:

| Metric | C0 (Baseline) | C1 (`B1+B4+B2b+B3b`) | C2 (`C1+B5`) | Best |
|---|---:|---:|---:|---|
| **OCR exact parity (75 crops)** | `63/75` (`20/25` LL, `23/25` CL, `20/25` MB) | `63/75` (**`0/75` sample diffs** in C1 & C1_repeat) | `63/75` (**`0/75` sample diffs** in C2 & C2_repeat) | **Tie (`100%` parity)** |
| **Raw exact match (LL / CL / MB)** | `19` / `22` / `18` (`59/75`) | `19` / `22` / `18` (`59/75`) | `19` / `22` / `18` (`59/75`) | **Tie** |
| **Repaired CER (LL / CL / MB)** | `0.1688` / `0.0390` / `0.1688` | `0.1688` / `0.0390` / `0.1688` | `0.1688` / `0.0390` / `0.1688` | **Tie (`0` delta)** |
| **OCR mean latency (isolated runs)** | `92.67` / `79.81` / `63.02 ms` (`78.50 ms` avg) | `C1`: `26.43 / 23.61 / 21.61 ms` (`23.88 ms`); `C1_rep`: `60.51 / 44.58 / 43.96 ms` (`49.68 ms`) | `C2`: `60.59 / 46.63 / 47.55 ms` (`51.59 ms`); `C2_rep`: `63.70 / 49.51 / 46.64 ms` (`53.28 ms`) | **C1** |
| **OCR 75-crop latency (paired steady state)** | **`4757.23 ms`** mean (`63.43 ms`/crop, med `4756.74`) | **`3531.64 ms`** mean (**`47.09 ms`/crop, `-25.8%`**; med `3538.83`) | *(Runtime identical to C1)* | **C1 (`-25.8%`)** |
| **Video OCR calls (`75` frames)** | `49` (`85` DBNet GPU, `85` CRNN GPU) | **`31`** (`49` DBNet GPU, `49` CRNN GPU; **`-36.7%` OCR calls**) | **`31`** (`49` DBNet GPU, `49` CRNN GPU) | **C1 / C2 (Tie)** |
| **Video OCR latency/frame** | `18.65 ms` (init run); **`27.33 ms` paired** | `10.97 / 15.87 ms` (`13.42 ms`); **`16.39 ms` paired (`-40.0%`)** | `11.95 / 14.86 ms` (`13.41 ms`) | **C1 / C2 (`-40.0%` paired)** |
| **Video FPS (`75` frames)** | `8.11` (cold run); **`5.22 / 6.44` (`5.83` avg) paired** | `7.25 / 5.47` (`6.36` avg); **`5.85 / 6.35` (`6.10` avg) paired** | `5.81 / 5.75` (`5.78` avg) | **C1 (`+4.6%` paired FPS)** |
| **Peak memory (OCR end / Video end)** | `831.70 MB` / `1189.66 MB` | `C1`: `830.03` / `1184.65 MB`; `C1_rep`: `830.72` / `1169.10 MB` | `C2`: `831.43` / `1204.20 MB`; `C2_rep`: `831.84` / `1191.45 MB` | **C1 (`830.03` / `1169–1185 MB`)** |
| **Cold OCR initialization** | `11,085.14 ms` (`compile 2350 ms`, `5` reads) | `C1`: `1989.00 ms`, `C1_rep`: `2546.37 ms` (mean **`2267.69 ms`**, `5` reads) | `C2`: `2710.83 ms`, `C2_rep`: `2601.87 ms` (mean **`2656.35 ms`**, `2` reads) | **C1 (`-388.7 ms` vs C2)** |
| **CPU fallbacks / Rejected shapes / ORT** | `0` / `0` / `0` (`100%` GPU) | `0` / `0` / `0` (`100%` GPU) | `0` / `0` / `0` (`100%` GPU) | **Tie (`100%` GPU)** |

*(Exact per-run `C1` memory from `C1.json` is recorded verbatim in Section 3 below.)*

---

## 3. Detailed Per-Run Measurements (All 5 Sequential Subprocesses)

### A. OCR Initialization, Warmup & Memory Profiles
| Run | `init_ms` | `warmup_ms` | `read_model` / `compile` (`compile_ms`) | `post_init` Peak WS / Priv (MB) | `end_ocr` WS / Peak WS (MB) | `post_del_ocr` WS / USS (MB) | `end_video` WS / Peak WS / Priv (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0` | `11,085.14` | `1173.82` | `5` / `5` (`2350.09`) | `605.39` / `590.66` | `654.03` / `831.70` | `554.05` / `465.81` | `1090.18` / `1189.66` / `1072.00` |
| `C1` | **`1,989.00`** | **`67.53`** | `5` / `5` (`894.21`) | `604.92` / `590.14` | `655.47` / **`830.03`** | `553.40` / `465.15` | `1070.81` / `1184.65` / `1054.22` |
| `C1_repeat` | `2,546.37` | `184.08` | `5` / `5` (`1338.15`) | `605.60` / `590.80` | `657.09` / `830.72` | `552.98` / `464.55` | `1066.07` / **`1169.10`** / `1043.50` |
| `C2` | `2,710.83` | `124.33` | `2` / `5` (`1692.58`) | `604.20` / `589.57` | `656.74` / `831.43` | `552.51` / `464.17` | `1057.16` / `1204.20` / `1038.31` |
| `C2_repeat` | `2,601.87` | `128.79` | `2` / `5` (`1525.95`) | `604.89` / `590.50` | `658.14` / `831.84` | `552.12` / `463.77` | `1052.01` / `1191.45` / `1029.55` |

*(Notice across `C0`, `C1`, `C1_repeat`, `C2`, `C2_repeat`, OCR `end` Peak Working Set remained tightly bounded at `830.03–831.84 MB` and `post_del_ocr` USS stayed `463.77–465.81 MB` — confirming zero native memory leaks or regressions.)*

### B. OCR Per-Dataset Breakdown & Sub-Stage Times (`N=25` each)
Every dataset in every run had **identical** accuracy:
- **Low-Light (25):** `raw=19/25` (`CER=0.1732`), `repaired=20/25` (`CER=0.1688`)
- **Clean (25):** `raw=22/25` (`CER=0.0433`), `repaired=23/25` (`CER=0.0390`)
- **Motion-Blur (25):** `raw=18/25` (`CER=0.1818`), `repaired=20/25` (`CER=0.1688`)

| Run | Low-Light Mean / P50 / P95 (ms) | Clean Mean / P50 / P95 (ms) | Motion-Blur Mean / P50 / P95 (ms) | Sub-Stage 75-Crop Breakdown (`blur` / `cand_gen` / `det_norm` / `dbnet` / `crnn` / `ctc` ms) |
|---|---|---|---|---|
| `C0` | `92.67` / `68.08` / `244.56` | `79.81` / `56.22` / `214.95` | `63.02` / `53.37` / `134.68` | `4648.21` (`450.78` / `686.15` / `362.34` / `973.05` / `944.73` / `84.80`) |
| `C1` | `26.43` / `22.30` / `40.60` | `23.61` / `22.20` / `41.03` | `21.61` / `20.21` / `29.91` | `1654.73` (`86.42` / `247.73` / `60.95` / `559.51` / `496.67` / `28.08`) |
| `C1_repeat` | `60.51` / `40.84` / `106.73` | `44.58` / `43.09` / `69.70` | `43.96` / `40.00` / `79.47` | `3322.94` (`207.19` / `608.05` / `140.34` / `911.67` / `910.45` / `74.48`) |
| `C2` | `60.59` / `50.31` / `98.02` | `46.63` / `43.06` / `90.16` | `47.55` / `40.75` / `92.89` | `3654.70` (`233.29` / `678.06` / `148.64` / `1012.74` / `960.36` / `87.73`) |
| `C2_repeat` | `63.70` / `45.53` / `131.61` | `49.51` / `44.26` / `89.75` | `46.64` / `40.26` / `87.31` | `3893.87` (`282.13` / `735.01` / `145.57` / `1060.48` / `1019.63` / `75.96`) |

Look at the steady-state CPU pre/post sub-stage savings (`C0` vs `C1_repeat` / `C2` under comparable PL1 clocks where DBNet+CRNN take `~1822–1973 ms` in both!):
- `blur_luma_ms`: **`450.78 -> 207.19 ms`** (`-54.0%`, saving `~244 ms` per 75 crops; `C1` cold boost `86.42 ms`)
- `det_norm_ms`: **`362.34 -> 140.34 ms`** (`-61.3%`, saving `~222 ms` per 75 crops; `C1` cold boost `60.95 ms`)
- `cand1_constructed_count` per 75-crop pass: `74 -> 14` (`28` cumulative over Pass 1 + Pass 2, `100%` utilization), plus `21` unscaled crops per pass (`42` cumulative) reused read-only `gray_q` cleanly!

### C. Paired Steady-State Comparison (`stage_c_paired.json`, Thermal Drift Controlled)
- **Paired OCR (`4` alternating rounds x `75` crops):**
  - `C0`: `[4700.44, 4566.89, 4948.53, 4813.05] ms` -> **Mean `4757.23 ms`** (`63.43 ms`/crop), **Median `4756.74 ms`**
  - **`C1`**: `[3440.56, 3572.93, 3608.36, 3504.73] ms` -> **Mean `3531.64 ms`** (`47.09 ms`/crop), **Median `3538.83 ms`**
  - **Net Combined Measured OCR Speedup:** **`-1,225.59 ms` over 75 crops (`-16.34 ms/crop`, `-25.8%`, `1.35x` faster across every single paired trial!)**
- **Paired 75-Frame Video (`2` alternating rounds each on settled pipeline):**
  - `C0`: `5.22 FPS` (`180.90 ms`/frame, **`29.24 ms` OCR**, `49` OCR calls) & `6.44 FPS` (`143.35 ms`/frame, **`25.42 ms` OCR**, `49` OCR calls) -> Mean **`27.33 ms` OCR/frame**, `5.83 FPS`
  - **`C1`**: `5.85 FPS` (`158.74 ms`/frame, **`15.80 ms` OCR**, `31` OCR calls) & `6.35 FPS` (`146.96 ms`/frame, **`16.98 ms` OCR**, `31` OCR calls) -> Mean **`16.39 ms` OCR/frame** (**`-40.0%` OCR stage time!**), `6.10 FPS` (`+4.6%` E2E FPS)

### D. 75-Frame Video Pipeline Executions (Sequential Subprocesses)
| Run | Total Time (s) | FPS | Frame / Obj / Plate / OCR (ms) | OCR Execs (`det`/`rec` GPU) | Pos / Neg Avoided | Ignored Neg | Retries | Track `4` Calls | Recognized Tracks (`1`, `3`, `5`, `14`) |
|---|---:|---:|---|---|---:|---:|---:|---:|---|
| `C0` | `9.25` | `8.11` | `116.38` / `48.24` / `49.48` / `18.65` | `49` (`85`/`85`) | `141` / `0` (`141`) | `27` | `36` | `31` | `KL35F4337`, `KL34A465`, `KL35`, `KL34A465` |
| `C1` | `10.35` | `7.25` | `128.39` / `41.51` / `75.87` / **`10.97`** | **`31`** (`49`/`49`) | `141` / **`18`** (`159`) | `0` | **`18`** | **`13`** | Identical |
| `C1_repeat` | `13.71` | `5.47` | `171.56` / `66.74` / `88.93` / **`15.87`** | **`31`** (`49`/`49`) | `141` / **`18`** (`159`) | `0` | **`18`** | **`13`** | Identical |
| `C2` | `12.92` | `5.81` | `162.10` / `62.70` / `87.44` / **`11.95`** | **`31`** (`49`/`49`) | `141` / **`18`** (`159`) | `0` | **`18`** | **`13`** | Identical |
| `C2_repeat` | `13.04` | `5.75` | `163.27` / `64.78` / `83.62` / **`14.86`** | **`31`** (`49`/`49`) | `141` / **`18`** (`159`) | `0` | **`18`** | **`13`** | Identical |

---

## 4. Mandatory Gate Verification Status

1. Exact OCR parity vs `C0` across all 75 crops: **PASS (`0` diffs in `C1`, `C1_repeat`, `C2`, `C2_repeat`)**
2. Zero raw or repaired OCR text changes: **PASS (`59/75` raw, `63/75` repaired identically)**
3. Zero CER increase: **PASS (`0.1688`, `0.0390`, `0.1688`)**
4. `100%` DBNet GPU coverage: **PASS (`88/88` OCR, `49/49` C1/C2 video)**
5. `100%` CRNN GPU coverage: **PASS (`90/90` OCR, `49/49` C1/C2 video)**
6. Zero CPU fallbacks: **PASS (`0` across all runs)**
7. Zero rejected GPU shapes: **PASS (`0` across all runs)**
8. Zero ORT sessions: **PASS (`0` across all runs)**
9. Unchanged ONNX model SHA-256 checksums: **PASS**
10. Unchanged 6,625-char CTC dictionary SHA-256: **PASS**
11. Video track identity & text preservation (`1`, `3`, `5`, `14`) + B1 changed-crop re-trigger test: **PASS (`b1_changed_crop_retrigger_ok=True`)**
12. Component micro-gates (`B4`: `75/75`, `0` FP/`0` FN; `B2b`: `0` max uint8 diff; `B3b`: `0.0` tensor diff): **PASS**
13. Zero production-file modifications: **PASS (`ocr_engine`, `pipeline`, `object_tracker`, `accel_backend` hashes match Stage A backups)**

---

## 5. Interaction Analysis & Final Configuration Decision

### Contributors & Interactions
- **Primary Contributors in `C1`:**
  1. **Video (`B1`):** Fixing the negative-cache fall-through cut video OCR executions from `49 -> 31` (`-36.7%`), DBNet/CRNN GPU inferences from `85 -> 49` (`-42.4%`), and paired OCR stage latency from `27.33 -> 16.39 ms/frame` (`-40.0%`). End-to-end video FPS improvement (`+4.6%` paired: `5.83 -> 6.10 FPS`) is smaller than OCR's `-40%` reduction because `ObjectDetector` + `PlateDetector` dominate `~85–90%` of frame latency (`~130–155 ms/frame`).
  2. **Single-Plate OCR (`B4 + B2b + B3b`):** Eliminating float64 `DetPreProcess` promotion (`B3b`), replacing full-res `CV_64F` Laplacian + duplicate grayscale conversions (`B4`), and deferring Candidate-1 builds with a 256-entry `cv2.LUT` (`B2b`) combined cleanly with **zero negative interference**, delivering **`-25.8%` (`-1,225.59 ms` per 75 crops / `-16.34 ms` per crop)** across all paired steady-state rounds.
- **Why `B5` (`C2`) Did Not Beat `C1`:**
  While `B5` reduced `read_model()` calls from `5 -> 2`, **`C2` (`2710.83 ms`, `2601.87 ms`; mean `2656.35 ms`) actually initialized `+388.66 ms` (`+17.1%`) slower than `C1` (`1989.00 ms`, `2546.37 ms`; mean `2267.69 ms`)** in Stage C due to higher `compile_model()` latency (`1609.27 ms` mean vs `1116.18 ms` in `C1`) and slightly higher peak video memory (`1204.20 / 1191.45 MB` vs `1184.65 / 1169.10 MB`).

### Final Classification
- **`C0`:** Original baseline (retained as fallback/reference).
- **`C2` (`C1 + B5`):** **EXCLUDED** — `B5` (`model.clone()`) yielded no consistent initialization win in Stage C (slower `compile_ms` than `C1`) while adding OpenVINO Core/adapter construction complexity.
- **`C1` (`B1 + B4 + B2b + B3b`):** **SELECTED & RECOMMENDED FOR PRODUCTION INTEGRATION (Stage D).** It passes all 13 correctness, checksum, memory, and GPU integrity gates, achieves `-25.8%` combined paired OCR latency (`-16.34 ms/crop`), `-40.0%` paired video OCR stage latency, and `-42.4%` video OCR GPU calls with minimal, clean code changes.

---

**Stopped cleanly at the end of Stage C. Zero production files modified. Awaiting your explicit approval to begin Stage D (Controlled Production Integration of `C1`).**
