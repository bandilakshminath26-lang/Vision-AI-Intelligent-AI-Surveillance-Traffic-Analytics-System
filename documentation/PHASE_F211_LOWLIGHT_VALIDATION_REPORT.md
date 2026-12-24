# VisionGuard — Phase F2.1.1: Low-Light OCR Accuracy Validation & DBNet GPU Bucket Optimization Report

**Date:** 2026-12-07  
**Experiment Scope:** Controlled Read-Only / Isolated Investigation (Zero modifications to production `src/`, `backend/`, `frontend/`, model weights, or Phase E artifacts)  
**Hardware & Runtime:** Windows 11 | Python 3.11.18 (`.venv`) | OpenVINO `2026.5.0-23836-f36b4c17f38-releases/2026/5` | Intel Core i7-13620H | Intel(R) UHD Graphics (`GPU.0`) | `rapidocr-onnxruntime==1.4.4`  
**Power Discipline:** Stage 1 tensor/image reproduction ran on battery (`battery_status: 1`, `42–43%`); **all Stage 2 & Stage 3 latency, compilation, memory, and cross-condition benchmark comparisons (`E0`–`E5c`) ran cleanly in isolated subprocesses on verified AC power (`battery_status: 2`, `charge_pct: 45% -> 59%`)**. Hardware power states were never mixed.

---

## 1. Executive Summary & Root Cause of the Low-Light Regression

Evaluating `det_limit_side_len` caps (`320`, `352`, `384`, `416`), aspect-preserving vs mod-32 preprocessing, small-plate upscaling, and static GPU bucket topologies across all 75 benchmark crops (`25` low-light, `25` clean, `25` motion-blur) uncovered **three interacting root causes** rather than a single cap defect:

1. **Silent Full-Resolution CPU Fallback in Phase E (`WB42AX7446` Masked):**
   - In Phase E (`E0_uncapped_phase_e`), RapidOCR's native `TextDetector.get_preprocess()` ignored `det_limit_side_len=320` when `limit_type="max"`, emitting `384..736 px` DBNet tensors (`[1, 3, 224, 672]` on Plate 9 `WB42AX7446`).
   - Across the 25 low-light plates, **`14 / 31` (`45.16%`) DBNet calls** (spanning 13 plates) and `1 / 33` CRNN call silently executed on OpenVINO CPU (`_get_cpu_fallback_req()`), inflating private committed memory to **`1,145.96 MB`** and mean low-light latency to **`162.53 ms`** while reporting GPU execution.
2. **DBNet Spatial Resolution Loss + Mod-32 Aspect Distortion + `'IND'` Merge at `<= 384 px`:**
   - Bounding DBNet to `max_side = 320` (`E1_320_mod32`) routed 100% of calls to GPU, dropping `low_light` from `20/25` to **`19/25`** strictly on **Plate 9 (`WB42AX7446`, `238x758`)**.
   - At `320 px` (`[1, 3, 128, 320]`), `_BoundedDetPreProcess` introduced **`12.33%` aspect distortion** (`236x673` -> `128x320`) and caused DBNet to **merge the `'IND'` hologram badge (`x1=85`) into the plate text box (`[85, 55, 604, 172]`)**, degrading CRNN recognition near specular glare (`WBZ2AX7446` -> syntax-repaired `WB22AX7446`).
   - In `E0` (`[1, 3, 224, 672]`) and `cap=416` (`E4_416_mod32`, `E4b_416_aspect_sq`, `E5a`, `E5b`), DBNet cleanly separated or excluded `'IND'` (`x1 = 106..111`, `[108, 61, 601, 167]` in `E5b`), recovering **`WB42AX7446`** cleanly.
   - Independently, on **Plate 11 (`MP04PA0434`, `664x2343`, AR `3.53:1`)** at `cap=352`, forced mod-32 rounding (`[1, 3, 96, 352]`) caused **`16.62%` aspect distortion**, collapsing DBNet confidence (`0.7535 -> 0.5870`) and truncating the box (`x2 = 536` vs `654`), dropping `'34'` -> `'MP04PA04'`. Aspect-exact preprocessing (`E2b_352_aspect`, `[1, 3, 112, 352]`, `0.04%` distortion) recovered `MP04PA0434` immediately.
3. **Coupled Small-Plate Over-Upscaling Bug (`max_upscaled_w = det_limit_side_len - 36`) in `_resize_to_target_range()`:**
   - Simply raising `det_limit_side_len` from `320` to `352`, `384`, or `416` (`E2`, `E3`, `E4`, `E4b`) unintentionally raised `max_upscaled_w` (`src/ocr_engine.py:688`) from `284 px` -> `316 / 348 / 380 px`, over-upscaling tiny noisy low-light **Plate 7 (`GJ01DY6855`, `36x108`)** from `2.63x` (`[131, 320]`) to `2.93x–3.11x` (`[148, 372]`), breaking the noisy `'G'` stroke into `'6'` (`6J010Y6855` / `63010Y6855`).
   - **Resolution (`E5b_416_aspect_up284`):** Decoupling small-plate upscaling (`max_upscaled_w = 284`) from DBNet long-side cap (`416`) while using exact-aspect resizing + existing `B_416_sq` static-bucket zero-padding (`[(1,3,192,352), (1,3,352,352), (1,3,416,416)]`) achieves **`20/25` (80%) Low-Light (`raw=19/25`), `23/25` (92%) Clean (`raw=22/25`), `20/25` (80%) Motion-Blur (`raw=18/25`), `100.0%` GPU execution (`0` CPU fallbacks), `74.83 ms` low-light mean (`-54.0%` vs Phase E), and `632.05 MB` private commit (`-513.91 MB` vs Phase E)**.

---

## 2. Original (Stage A) vs Resized (Stage B) vs DBNet Tensor (Stage C) Comparisons

Artifacts saved in [`results/metrics/phase_f211_lowlight/`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f211_lowlight) and `visuals/` (`_A_orig.png`, `_B_resized.png`, `_C_dbnet_p*.png`). Key affected / sensitive plates:

| Plate (`plate_idx`) | GT | Stage A: Original Padded (`H x W`, `SHA-256[:10]`, `AR`, Clean/Low Luma, Contrast, Sharpness) | Stage B: `_resize_to_target_range` + `18px` Border | Stage C: Phase E Uncapped (`E0`) | Stage C: Current Cap `320` (`E1`) | Stage C: Winning `E5b_416_aspect_up284` |
|---|---|---|---|---|---|---|
| **Plate 9** | `WB42AX7446` | `238x758`, `47456d2ec8`, `AR=3.185`, luma `129.25 -> 37.36`, std `27.38`, sharp `137.98` | `area_0.84x` -> `200x637` -> border `236x673` | `(1,3,224,672)` **`CPU_FB`** (`5.2%` AR dist); DBNet box `[111,63,600,167]` + IND `[68,101,115,135]` -> **`WB42AX7446`** | `(1,3,128,320)` GPU `[192,352]` (`12.33%` AR dist); box merged IND `[85,55,604,172]` -> **`WB22AX7446`** | `(1,3,146,416)` GPU `[416,416]` (`0.08%` AR dist); tight box `[108,61,601,167]` -> **`WB42AX7446`** |
| **Plate 7** | `GJ01DY6855` | `36x108`, `1695b53f8b`, `AR=3.000`, luma `72.28 -> 13.91`, std `8.72`, sharp `236.37` | `up284`: `lanczos_2.63x` -> `95x284` -> `131x320` *(vs `352..416` un-decoupled `141x352` / `148x372`)* | `(1,3,128,320)` GPU `[192,352]` (`2.34%` AR dist) -> **`GJ01DY6855`** | `(1,3,128,320)` GPU `[192,352]` (`2.34%` AR dist) -> **`GJ01DY6855`** | `(1,3,131,320)` GPU `[192,352]` (`0.00%` AR dist) -> **`GJ01DY6855`** *(without `up284`: `[148,372]` failed as `6J010Y6855`)* |
| **Plate 11** | `MP04PA0434` | `664x2343`, `a5a9cd5c05`, `AR=3.529`, luma `54.66 -> 7.71`, std `8.72`, sharp `89.17` | `area_0.30x` -> `200x706` -> border `236x742` | `(1,3,224,736)` **`CPU_FB`** (`2.2%` AR dist) -> `MP04PA0434` | `(1,3,96,320)` GPU `[192,352]` (`5.71%` AR dist) -> `MP04PA0434` | `(1,3,132,416)` GPU `[416,416]` (`0.24%` AR dist) -> **`MP04PA0434`** *(in `E2_352_mod32`: `96x352`, `16.62%` dist -> `MP04PA04`!)* |
| **Plate 0** | `KL34A465` | `53x72`, `d7a0aba8f3`, `AR=1.358`, luma `86.57 -> 14.69`, std `8.29`, sharp `164.94` | `lanczos_2.11x` -> `112x152` -> `148x188` | `(1,3,160,192)` GPU (`raw='AL'`, `pred=''`) | `(1,3,160,192)` GPU (`raw='AL'`, `pred=''`) | `(1,3,148,188)` GPU `[192,352]` (`raw='AL'`, `pred=''`) |
| **Plate 1** | `KL34A465` | `62x33`, `054d616e6b`, `AR=0.532`, luma `77.14 -> 11.59`, std `7.98`, sharp `185.05` | `lanczos_1.81x` -> `112x60` -> `148x96` | `(1,3,160,96)` GPU (`pred=''`) | `(1,3,160,96)` GPU (`pred=''`) | `(1,3,148,96)` GPU `[192,352]` (`pred=''`) |
| **Plate 2** | `KL34F` | `25x59`, `89794d6e72`, `AR=2.360`, luma `90.52 -> 15.04`, std `7.82`, sharp `162.26` | `lanczos_4.00x` -> `100x236` -> `136x272` | `(1,3,128,256)` GPU (`pred=''`) | `(1,3,128,256)` GPU (`pred=''`) | `(1,3,136,272)` GPU `[192,352]` (`pred=''`) |
| **Plate 5** | `KL03S6894` | `54x84`, `8e31cac8b7`, `AR=1.556`, luma `84.75 -> 12.30`, std `4.38`, sharp `144.88` | `lanczos_2.07x` -> `112x174` -> `148x210` | `(1,3,160,224)` GPU (`pred=''`) | `(1,3,160,224)` GPU (`pred=''`) | `(1,3,148,210)` GPU `[192,352]` (`pred=''`) |
| **Plate 24** | `KA01AJ7533` | `161x427`, `4bad5bddf2`, `AR=2.652`, luma `75.36 -> 11.12`, std `9.61`, sharp `140.10` | No scale -> border `197x463` | `(1,3,192,448)` **`CPU_FB`** (`pred='XAOUTER'`) | `(1,3,128,320)` GPU (`pred='XAOUTER'`) | `(1,3,177,416)` GPU `[416,416]` (`pred='XAOUTER'`) |

**Note on persistent unrecovered plates (`0, 1, 2, 5, 24`):** All five fail identically even on full-resolution CPU (`E0`), caused by extreme synthetic darkness (`mean gray = 11.12–15.04`, `std = 4.38–9.61`), tiny vertical resolution (`25–62 px`, including vertical Plate 1 `33x62`), or truck font style (`Plate 24`). They are **not** caused by GPU bucketing or DBNet downscaling.

---

## 3. Complete 25-Plate Low-Light Recognition Results (`E5b_416_aspect_up284`)

Full CSVs across all 14 configurations are in [`lowlight_per_plate_results.csv`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f211_lowlight/lowlight_per_plate_results.csv), [`clean_per_plate_results.csv`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f211_lowlight/clean_per_plate_results.csv), and [`motion_blur_per_plate_results.csv`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f211_lowlight/motion_blur_per_plate_results.csv). For the winning configuration **`E5b_416_aspect_up284`** (`100%` GPU, `0` CPU fallback):

| # | GT | Orig `HxW` | `SHA-256[:10]` | `AR` | Low Luma / Std / Sharp | Predicted | Raw Clean | Char Diff | Exact / CER | DBNet Tensor -> Bucket |
|---:|---|---|---|---:|---|---|---|---|:---:|---|
| 0 | `KL34A465` | `53x72` | `d7a0aba8f3` | `1.358` | `14.69 / 8.29 / 164.9` | `""` | `AL` | EMPTY (missing 8) | False (`1.0`) | `[1,3,148,188]` -> `[1,3,192,352]` |
| 1 | `KL34A465` | `62x33` | `054d616e6b` | `0.532` | `11.59 / 7.98 / 185.0` | `""` | `""` | EMPTY (missing 8) | False (`1.0`) | `[1,3,148,96]` -> `[1,3,192,352]` |
| 2 | `KL34F` | `25x59` | `89794d6e72` | `2.360` | `15.04 / 7.82 / 162.3` | `""` | `""` | EMPTY (missing 5) | False (`1.0`) | `[1,3,136,272]` -> `[1,3,192,352]` |
| 3 | `KL35F4337` | `50x135` | `f836d16239` | `2.700` | `25.44 / 10.65 / 206.9` | `KL35F4337` | `KL35F4337` | EXACT | **True** (`0.0`) | `[1,3,141,320]` -> `[1,3,192,352]` |
| 4 | `KL35H5834` | `252x460` | `35e9020e4a` | `1.825` | `34.90 / 35.29 / 197.1` | `KL35H5834` | `KL35H5834` | EXACT | **True** (`0.0`) | `[1,3,236,401]` -> `[1,3,416,416]` |
| 5 | `KL03S6894` | `54x84` | `8e31cac8b7` | `1.556` | `12.30 / 4.38 / 144.9` | `""` | `""` | EMPTY (missing 9) | False (`1.0`) | `[1,3,148,210]` -> `[1,3,192,352]` |
| 6 | `UP84AE9889` | `148x304` | `a14fef03ef` | `2.054` | `8.57 / 10.02 / 100.7` | `UP84AE9889` | `UP84AE9889` | EXACT | **True** (`0.0`) | `[1,3,184,340]` -> `[1,3,192,352]` |
| 7 | `GJ01DY6855` | `36x108` | `1695b53f8b` | `3.000` | `13.91 / 8.72 / 236.4` | `GJ01DY6855` | `GJO10Y6855` | EXACT *(repaired)* | **True** (`0.0`) | `[1,3,131,320]` -> `[1,3,192,352]` |
| 8 | `KL498262` | `118x343` | `ee71a68bab` | `2.907` | `60.85 / 41.40 / 278.2` | `KL498262` | `KL498262` | EXACT | **True** (`0.0`) | `[1,3,154,379]` -> `[1,3,416,416]` |
| 9 | `WB42AX7446` | `238x758` | `47456d2ec8` | `3.185` | `37.36 / 27.38 / 138.0` | `WB42AX7446` | `WB42AX7446` | EXACT | **True** (`0.0`) | `[1,3,146,416]` -> `[1,3,416,416]` |
| 10 | `MP07L7524` | `111x472` | `6e951f230d` | `4.252` | `53.09 / 38.70 / 553.4` | `MP07L7524` | `MP07L7524` | EXACT | **True** (`0.0`) | `[1,3,120,416]` -> `[1,3,416,416]` |
| 11 | `MP04PA0434` | `664x2343` | `a5a9cd5c05` | `3.529` | `7.71 / 8.72 / 89.2` | `MP04PA0434` | `MP04PA0434` | EXACT | **True** (`0.0`) | `[1,3,132,416]` -> `[1,3,416,416]` |
| 12 | `RJ11GB1829` | `96x178` | `73f0d0e7d5` | `1.854` | `53.18 / 35.52 / 736.6` | `RJ11GB1829` | `RJ11GB1829` | EXACT | **True** (`0.0`) | `[1,3,180,303]` -> `[1,3,192,352]` |
| 13 | `KL41L7001` | `157x567` | `b106e197d6` | `3.611` | `22.21 / 18.64 / 128.7` | `KL41L7001` | `KL41L7001` | EXACT | **True** (`0.0`) | `[1,3,133,416]` -> `[1,3,416,416]` |
| 14 | `TN58D5353` | `634x1006` | `9b6c974060` | `1.587` | `12.94 / 16.88 / 120.3` | `TN58D5353` | `TN58D5353` | EXACT | **True** (`0.0`) | `[1,3,236,353]` -> `[1,3,416,416]` |
| 15 | `KL07BX7197` | `291x511` | `68424a0df1` | `1.756` | `41.22 / 34.14 / 374.5` | `KL07BX7197` | `KL07BX7197` | EXACT | **True** (`0.0`) | `[1,3,236,387]` -> `[1,3,416,416]` |
| 16 | `UP84AE6664` | `1254x2331` | `665fc72498` | `1.859` | `36.54 / 29.21 / 129.6` | `UP84AE6664` | `UP84AE6664` | EXACT | **True** (`0.0`) | `[1,3,236,408]` -> `[1,3,416,416]` |
| 17 | `KL10AG7249` | `471x612` | `1229481474` | `1.299` | `58.07 / 49.28 / 377.6` | `KL10AG7249` | `KL10AG7249` | EXACT | **True** (`0.0`) | `[1,3,236,296]` -> `[1,3,352,352]` |
| 18 | `TN58AP5280` | `237x345` | `b75278d903` | `1.456` | `44.64 / 37.63 / 232.9` | `TN58AP5280` | `TN58AP5280` | EXACT | **True** (`0.0`) | `[1,3,236,327]` -> `[1,3,352,352]` |
| 19 | `DL3CD1210` | `123x404` | `b87e868b74` | `3.285` | `40.71 / 28.25 / 577.9` | `DL3CD1210` | `DL3CD1210` | EXACT | **True** (`0.0`) | `[1,3,150,416]` -> `[1,3,416,416]` |
| 20 | `RJ11GB8850` | `409x1420` | `da37110da9` | `3.472` | `50.94 / 29.69 / 215.9` | `RJ11GB8850` | `RJ11GB8850` | EXACT | **True** (`0.0`) | `[1,3,134,416]` -> `[1,3,416,416]` |
| 21 | `MP13GA9462` | `210x448` | `6481b74802` | `2.133` | `20.44 / 16.70 / 206.4` | `MP13GA9462` | `MP13GA9462` | EXACT | **True** (`0.0`) | `[1,3,212,416]` -> `[1,3,416,416]` |
| 22 | `KA09C2763` | `85x287` | `b5bf5b6fbc` | `3.376` | `30.53 / 20.81 / 240.0` | `KA09C2763` | `KA09C2763` | EXACT | **True** (`0.0`) | `[1,3,121,323]` -> `[1,3,192,352]` |
| 23 | `MH18AA1002` | `214x380` | `b6b5935089` | `1.776` | `10.75 / 7.75 / 117.4` | `MH18AA1002` | `MH18AA1002` | EXACT | **True** (`0.0`) | `[1,3,236,391]` -> `[1,3,416,416]` |
| 24 | `KA01AJ7533` | `161x427` | `4bad5bddf2` | `2.652` | `11.12 / 9.61 / 140.1` | `XAOUTER` | `XAOUTER` | 9 edits (`cer=0.9`) | False (`0.9`) | `[1,3,177,416]` -> `[1,3,416,416]` |

---

## 4–8. 320 / 352 / 384 / 416 Cross-Condition Accuracy & CER Comparison (AC Power)

All 14 isolated configurations evaluated identically across Low-Light (25), Clean (25), and Motion-Blur (25):

| Config | Cap | Preprocess | Buckets | Low-Light Exact (Raw) | Low-Light CER (Raw) | Clean Exact (Raw) | Clean CER (Raw) | Motion-Blur Exact (Raw) | Motion-Blur CER (Raw) | Max AR Distort % |
|---|---:|---|---|---|---|---|---|---|---|---:|
| `E0_uncapped_phase_e` | 320 | Uncapped CPU fallback | `B_352` | `20/25` `80%` (`19`) | `0.1688` (`0.1688`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`17`) | `0.1645` (`0.1905`) | `10.89%` |
| `E1_320_mod32` | 320 | `mod32_bounded` | `B_352` | `19/25` `76%` (`18`) | `0.1732` (`0.1732`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`19`) | `0.1645` (`0.1645`) | `12.33%` |
| `E1b_320_aspect` | 320 | `aspect_bucket_pad` | `B_352` | `19/25` `76%` (`18`) | `0.1732` (`0.1775`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`19`) | `0.1688` (`0.1688`) | `0.44%` |
| `E2_352_mod32` | 352 | `mod32_bounded` | `B_352` | `17/25` `68%` (`17`) | `0.1948` (`0.1905`) | `23/25` `92%` (`21`) | `0.0390` (`0.0519`) | `20/25` `80%` (`18`) | `0.1645` (`0.1732`) | **`16.62%`** |
| `E2b_352_aspect` | 352 | `aspect_bucket_pad` | `B_352` | `18/25` `72%` (`18`) | `0.1775` (`0.1732`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`19`) | `0.1688` (`0.1688`) | `0.35%` |
| `E3_384_mod32` | 384 | `mod32_bounded` | `B_416_sq` | `18/25` `72%` (`18`) | `0.1861` (`0.1818`) | `23/25` `92%` (`21`) | `0.0390` (`0.0519`) | `20/25` `80%` (`18`) | `0.1645` (`0.1732`) | `15.75%` |
| `E3b_384_aspect_sq` | 384 | `aspect_bucket_pad` | `B_416_sq` | `18/25` `72%` (`18`) | `0.1818` (`0.1775`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`19`) | `0.1645` (`0.1645`) | `0.25%` |
| `E3c_384_aspect_wide` | 384 | `aspect_bucket_pad` | `B_416_wide` | `18/25` `72%` (`18`) | `0.1818` (`0.1775`) | `22/25` `88%` (`21`) | `0.0433` (`0.0476`) | `20/25` `80%` (`19`) | `0.1645` (`0.1645`) | `0.25%` |
| `E4_416_mod32` | 416 | `mod32_bounded` | `B_416_sq` | `19/25` `76%` (`18`) | `0.1818` (`0.1861`) | `23/25` `92%` (`20`) | `0.0390` (`0.0606`) | `20/25` `80%` (`17`) | `0.1645` (`0.2035`) | `10.89%` |
| `E4b_416_aspect_sq` | 416 | `aspect_bucket_pad` | `B_416_sq` | `19/25` `76%` (`19`) | `0.1775` (`0.1732`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`18`) | `0.1645` (`0.1775`) | `0.36%` |
| `E4c_416_aspect_wide` | 416 | `aspect_bucket_pad` | `B_416_wide` | `18/25` `72%` (`18`) | `0.1818` (`0.1775`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`18`) | `0.1645` (`0.1775`) | `0.36%` |
| `E5a_416_mod32_up284` | 416 | `mod32_bounded` (`up284`) | `B_416_sq` | **`20/25` `80%`** (`18`) | `0.1688` (`0.1775`) | `23/25` `92%` (`20`) | `0.0390` (`0.0606`) | `20/25` `80%` (`17`) | `0.1645` (`0.2035`) | `10.89%` |
| **`E5b_416_aspect_up284`** | **416** | **`aspect_bucket_pad` (`up284`)** | **`B_416_sq`** | **`20/25` `80%` (`19`)** | **`0.1688` (`0.1732`)** | **`23/25` `92%` (`22`)** | **`0.0390` (`0.0433`)** | **`20/25` `80%` (`18`)** | `0.1688` (`0.1818`) | **`0.36%`** |
| `E5c_416_aspect_up284_noh200` | 416 | `aspect_bucket_pad` (`up284`, `no h200`) | `B_416_sq` | `20/25` `80%` (`19`) | `0.1688` (`0.1732`) | `23/25` `92%` (`22`) | `0.0390` (`0.0433`) | `20/25` `80%` (`18`) | `0.1688` (`0.1818`) | `0.31%` |

- **Why `E5b` beats `E5a` cleanly:** Both achieve `20/25` Low-Light, `23/25` Clean, `20/25` Motion-Blur. However, `E5b` preserves exact geometry (`0.36%` max AR error vs `10.89%`), outperforms `E5a` on **raw exact reads across every dataset** (`19/25 vs 18/25` Low-Light, `22/25 vs 20/25` Clean, `18/25 vs 17/25` Motion-Blur), and executes faster across all three datasets (`74.83 vs 81.17 ms` Low-Light, `70.77 vs 74.57 ms` Clean, `67.05 vs 84.59 ms` Motion-Blur). Notice `E5a`'s `0.1645` vs `E5b`'s `0.1688` CER in Motion-Blur comes solely from 1 extra character difference on failing Plate 7 (`630116153` [9 chars, 6 edits] vs `6316153` [7 chars, 7 edits]), while Plate 7 fails in both.

---

## 9 & 10. GPU Execution Coverage & CPU Fallback Analysis

- **Uncapped Phase E (`E0`):** `det_gpu_coverage_pct = 54.84%` Low-Light (`17` GPU, `14` CPU fallback across `13` plates up to `[1,3,224,736]`), `53.57%` Clean (`15` GPU, `13` CPU fallback), `58.62%` Motion-Blur (`17` GPU, `12` CPU fallback), plus `1` CRNN CPU fallback (`rec_gpu_coverage_pct = 96.97%` Low-Light, `96.55%` Clean).
- **All Bounded GPU Candidates (`E1`–`E5b`):** **`100.0%` DBNet GPU coverage (`0` CPU fallbacks)** and **`100.0%` CRNN GPU coverage (`0` CPU fallbacks)** across all 75 crops (`88 / 88` det + `90 / 90` rec calls in `E5b`).
  - Bucket breakdown in `E5b` Low-Light (`31` DBNet calls): `(1,3,192,352)`: `14`, `(1,3,352,352)`: `2`, `(1,3,416,416)`: `15`.
- **`E5c` (`max_plate_height=0`):** Triggered **`1` CRNN CPU fallback** on Plate 11 (`MP04PA0434`, `[664, 2343]`, `96.88%` rec GPU coverage) because bypassing `max_plate_height=200` allowed a box wider than CRNN's `(1, 3, 48, 480)` bucket (`total_ms = 1,212.05 ms`). Keeping `max_plate_height=200` is mandatory.
- **Extra Rectangular Bucket `(1, 3, 224, 416)` (`B_416_wide`):** Empirically **rejected**. It failed Plate 9 Clean in `E3c` (`88%`), failed Plate 9 Low-Light in `E4c` (`72%`), inflated cold compile to `19.48 s`, and increased memory by `+180–220 MB`. Existing `B_416_sq` (`(1, 3, 416, 416)`) produces superior DBNet boundary accuracy on wide plates.

---

## 11 & 12. Latency & Memory Comparison (AC Power)

Measured strictly on AC power (`battery_status: 2`, `45% -> 59%`) in isolated processes:

| Config / Layout | Uncached Bucket Compile | Cold 1st Infer (Plate 9) | Warmup | Low-Light Mean / P50 / P95 (detPre + detInf + recInf) | Clean Mean / P50 / P95 | Motion-Blur Mean / P50 / P95 | Peak Working Set | Private Commit |
|---|---:|---:|---:|---|---|---|---:|---:|
| `E0_uncapped_phase_e` (`B_352`) | `4,083.19 ms` | `793.37 ms` | `312.37 ms` | `162.53 / 125.72 / 277.49 ms` (`15.62+32.81+57.41`) | `108.79 / 66.58 / 231.60 ms` | `69.04 / 62.92 / 113.78 ms` | `971.45 MB` | **`1,145.96 MB`** |
| `E1_320_mod32` (`B_352`) | `4,083.19 ms` | `256.28 ms` | `160.51 ms` | `86.01 / 57.32 / 212.44 ms` (`6.73+12.14+15.24`) | `61.77 / 53.74 / 131.24 ms` | `56.52 / 45.83 / 117.22 ms` | `772.37 MB` | `549.89 MB` |
| `E1b_320_aspect` (`B_352`) | `4,083.19 ms` | `247.31 ms` | `174.61 ms` | `67.81 / 50.59 / 141.74 ms` (`6.08+13.57+15.67`) | `57.47 / 51.40 / 108.51 ms` | `74.29 / 56.74 / 218.79 ms` | `771.80 MB` | `548.84 MB` |
| `E4_416_mod32` (`B_416_sq`) | `5,345.64 ms` | `266.48 ms` | `246.26 ms` | `79.61 / 64.86 / 157.03 ms` (`8.13+17.64+16.91`) | `84.46 / 76.37 / 154.70 ms` | `64.02 / 55.92 / 100.08 ms` | `851.07 MB` | `631.76 MB` |
| `E5a_416_mod32_up284` (`B_416_sq`) | `5,345.64 ms` | `252.70 ms` | `280.16 ms` | `81.17 / 66.17 / 153.95 ms` (`8.25+16.44+17.34`) | `74.57 / 73.24 / 131.26 ms` | `84.59 / 61.27 / 179.39 ms` | `852.16 MB` | `631.58 MB` |
| **`E5b_416_aspect_up284` (`B_416_sq`)** | **`5,345.64 ms`** | **`257.32 ms`** | **`264.07 ms`** | **`74.83 / 61.50 / 156.45 ms` (`7.51+15.57+15.56`)** | **`70.77 / 55.54 / 140.82 ms`** | **`67.05 / 52.95 / 147.39 ms`** | **`852.88 MB`** | **`632.05 MB`** |
| `E4c_416_aspect_wide` (`B_416_wide`) | `19,478.91 ms` | `293.13 ms` | `318.20 ms` | `72.01 / 57.99 / 145.08 ms` (`7.93+13.58+14.53`) | `75.77 / 61.16 / 154.71 ms` | `70.94 / 48.35 / 217.52 ms` | `1,032.21 MB` | `714.19 MB` |
| `E5c_416_aspect_up284_noh200` | `5,345.64 ms` | `234.33 ms` | `293.83 ms` | `160.42 / 71.25 / 798.04 ms` (`9.51+16.38+46.66`) | `107.52 / 51.40 / 431.38 ms` | `92.20 / 61.21 / 242.92 ms` | `905.90 MB` | `696.96 MB` |

- **Pass 0 vs Retry separation (Low-Light, `E5b`):** Mean initial Pass 0 latency = **`39.94 ms`**; retry pass (`dark_gamma_0.72` / `upscaled_plain`, triggered only on uncertain/unreadable crops) mean = **`29.47 ms`**.
- **Cold-start memory savings:** Eliminating `E0`'s silent OpenVINO dynamic CPU fallback (`_get_cpu_fallback_req()`) saves **`513.91 MB` private committed memory (`1,145.96 -> 632.05 MB`)** and **`118.57 MB` peak working set (`971.45 -> 852.88 MB`)** while running `2.17x` faster on Low-Light.

---

## 13. Best Configuration & Justification

**Selected Recommended Configuration:** **`E5b_416_aspect_up284`** (`det_limit_side_len=416` with decoupled `max_upscaled_w=284`, exact-aspect preprocessing + `_OpenVINOOCRSessAdapter` bucket zero-pad, `B_416_sq` GPU buckets).

Following Section 10 priority order:
1. **Recognition Accuracy:** Hits **`20/25` (80%) Low-Light (`raw=19/25`)**, **`23/25` (92%) Clean (`raw=22/25`)**, and **`20/25` (80%) Motion-Blur (`raw=18/25`)** — matching Phase E's reference exact accuracy with **zero regression** across all three conditions and highest raw exact counts across Low-Light & Clean.
2. **Honest Telemetry & Zero CPU Fallback:** Achieves **`100.0%` GPU execution (`0` CPU fallback)** for all DBNet & CRNN calls on all supported plate crops inside existing `B_416_sq` buckets (`[(1,3,192,352), (1,3,352,352), (1,3,416,416)]`).
3. **Geometry Preservation:** `0.04%` mean / `0.36%` max aspect distortion (eliminating mod-32 truncation like `MP04PA0434 -> MP04PA04`).
4. **Latency & Memory:** `74.83 ms` Low-Light (`-54.0%` vs `E0`), `70.77 ms` Clean (`-34.9%` vs `E0`), `67.05 ms` Motion-Blur, and `-513.91 MB` private commit vs `E0`.

*(Alternative for strict lowest-RAM devices only: `E1_320_mod32` / `E1b_320_aspect` uses `549 MB` vs `632 MB` commit [`-82 MB`] and `772 MB` peak working set, at the known cost of `1` low-light plate regression [`19/25` on `WB42AX7446`].)*

---

## 14. Remaining Technical Limitations

1. **Five unreadable/hard low-light plates (`0, 1, 2, 5, 24`):** Inherently limited by extreme low pixel height (`25–62 px`, vertical `33x62`) or heavy synthetic darkening (`luma 11.1–15.0`) / stylized lettering (`KA01AJ7533 -> XAOUTER`). These fail identically on uncapped CPU too.
2. **Motion-blur Plate 7 (`GJ01DY6855`):** `E5b` and `E5a` both achieve `20/25` (`80%`) on motion-blur, failing only on Plate 7 raw/final with `6316153` vs `630116153` (`CER 0.1688` vs `0.1645`).
3. **Dynamic ONNX CPU Compatibility:** Because `_AspectExactDetPreProcess` can emit non-mod-32 dimensions `(1, 3, rh_exact, rw_exact)`, OpenVINO `GPU` static buckets handle it seamlessly (`pad` -> `infer` -> slice `[:rh_exact, :rw_exact]`), whereas an unbucketed dynamic ONNX session (`ov_cpu` / `ort_cpu` / off-bucket fallback) requires mod-32 padding (`((h+31)//32)*32`) inside its session wrapper or keeping `_BoundedDetPreProcess` when `static_buckets` is empty.
4. **Memory Cost of `(1, 3, 416, 416)` Bucket:** Adds `+82 MB` private commit and `+1.26 s` one-time cold compile compared to `B_352` (`320` cap).

---

## 15. Recommended Production Implementation Plan (Pending Explicit User Approval)

Once approved for production:
1. **Decouple small-plate upscaling in `NumberPlateOCR._resize_to_target_range()` (`src/ocr_engine.py:688`):** Add an explicit parameter `upscale_max_width: int = 284` (instead of coupling `self.det_limit_side_len - 36`) so small plates stop over-upscaling past `284 px` when DBNet cap rises to `416`.
2. **Replace mod-32 pixel stretching in `_BoundedDetPreProcess` (`src/ocr_engine.py:132-161`) when OpenVINO static GPU buckets are active (or handle mod-32 pad+slice inside `_OpenVINOOCRSessAdapter` dynamic CPU fallback too):**
   - Preserve exact aspect ratio (`round(h * ratio)`, `round(w * ratio)`, `ratio = max_side / max(h, w)`) on resize (`INTER_AREA`).
   - Pad cleanly into the smallest mod-32 GPU static bucket `(1,3,192,352)`, `(1,3,352,352)`, or `(1,3,416,416)` (and pad to `((h+31)//32)*32` + slice if ever executing on dynamic CPU).
3. **Update Balanced & Real-Time `ocr_det_limit_side_len` in `PROCESSING_MODE_CONFIGS` (`src/pipeline.py`):** Evaluate setting `balanced` `ocr_det_limit_side_len = 416` (while `realtime` can stay `320` for lowest memory/latency or move to `416` — note full-frame latency on 5 multi-plate images + 75-frame video for Balanced `416` vs `320` should be benchmarked cleanly during implementation!), and validate end-to-end tests (`test_f2_1_gpu_execution_integrity.py`, `test_ocr_phase_e.py`, `test_intel_gpu_backend.py`) **only after approval**.
4. **Do NOT add `(1, 3, 224, 416)`** to `det_buckets`: keep `B_416_sq = [(1,3,192,352), (1,3,352,352), (1,3,416,416)]`.

---

**STOPPING HERE FOR REVIEW.** Zero production source files, weights, configs, frontend assets, live server settings, or Phase E benchmark files were modified during Phase F2.1.1. Waiting for explicit approval before implementing the recommended configuration in production or proceeding to **Phase F2.2**.
