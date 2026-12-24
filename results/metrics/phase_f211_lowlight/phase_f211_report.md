# Phase F2.1.1 Experimental Summary (`results/metrics/phase_f211_lowlight`)

**Power Condition:** All Stage 2 & Stage 3 isolated runs executed strictly on AC power (`battery_status: 2`, `charge_pct: 45% -> 59%`). Stage 1 reproduction (`stage1_reproduction.json`) executed read-only on battery (`battery_status: 1`, `charge_pct: 42–43%`) for diagnostic A/B/C tensor capture; matching `E0_uncapped_phase_e` & `E1_320_mod32` AC-power timings were then freshly collected inside the AC matrix.

## Best Candidate: `E5b_416_aspect_up284`
- **Settings:** `det_limit_side_len = 416`, `max_upscaled_w = 284` (decoupled from DBNet cap), `max_plate_height = 200`, `_AspectExactDetPreProcess(416)` + `_OpenVINOOCRSessAdapter` static-bucket zero-padding & output slicing, `B_416_sq` buckets (`[(1,3,192,352), (1,3,352,352), (1,3,416,416)]`).
- **Low-Light (25 crops):** **`20 / 25` (`80.0%`)**, `raw = 19 / 25`, `CER = 0.1688`, **`100.0%` GPU (`31 / 31` det, `32 / 32` rec, `0` CPU fallbacks)**, `mean = 74.83 ms`, `p95 = 156.45 ms`.
- **Clean (25 crops):** **`23 / 25` (`92.0%`)**, `raw = 22 / 25`, `CER = 0.0390`, **`100.0%` GPU (`28 / 28` det, `29 / 29` rec, `0` CPU fallbacks)**, `mean = 70.77 ms`, `p95 = 140.82 ms`.
- **Motion-Blur (25 crops):** **`20 / 25` (`80.0%`)**, `raw = 18 / 25`, `CER = 0.1688`, **`100.0%` GPU (`29 / 29` det, `29 / 29` rec, `0` CPU fallbacks)**, `mean = 67.05 ms`, `p95 = 147.39 ms`.
- **Memory & Compilation:** `peak_working_set_mb = 852.88 MB` (vs `971.45 MB` uncapped Phase E), `private_committed_end_mb = 632.05 MB` (vs `1,145.96 MB` uncapped Phase E, `-513.91 MB`), uncached `B_416_sq` compile = `5,345.64 ms`.

See full analysis and recommendations in [`PHASE_F211_LOWLIGHT_VALIDATION_REPORT.md`](file:///C:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/documentation/PHASE_F211_LOWLIGHT_VALIDATION_REPORT.md).
