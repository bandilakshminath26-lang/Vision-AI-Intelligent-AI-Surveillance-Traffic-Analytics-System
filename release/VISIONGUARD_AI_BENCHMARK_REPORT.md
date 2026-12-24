# VisionGuard AI — Consolidated Benchmark Report (`VISIONGUARD_AI_BENCHMARK_REPORT.md`)

**Report Scope:** Verified hardware, detection, tracking, ANPR, and stability measurements across identical controlled environments. Heterogeneous power states or evaluation subsets are separated explicitly.

---

## 1. General Object Detection Accuracy (`GPU.0` FP16, AC Power — Phase 6 Holdout)

Evaluated uniformly on frozen Stage 1 `phase6_detection_gt_v1` (`44` frames, `1,285` countable Indian road vehicles, `58` ignore regions, `97` confounders; `12` supported exact classes with `Mini-bus` `n=8` low-support and `tempo-traveller`/`Others` `0` GT excluded as `N/A`; from [stage7_detection_comparison.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage7/stage7_detection_comparison.json)):

| Configuration | E2E (ms / FPS) | Coarse F1 | Coarse `mAP@50` | Exact F1 | Exact `mAP@50` | Exact `mAP@75` | Distant Geom R | Confounder FPs | Duplicate FPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO26n_PROD_025` *(Production Default)* | 72.26 / 13.84 | 0.2440 | 0.1649 | N/A | N/A | N/A | 0.0303 | **0** | **17** |
| `YOLO26n_LOWCONF_010_BIKE` | 88.13 / 11.35 | 0.2734 | 0.1642 | N/A | N/A | N/A | 0.0774 | 7 | 62 |
| `YOLO26s_PROD_025` *(Prod Accuracy Preset)* | 69.81 / 14.32 | 0.3235 | 0.2093 | N/A | N/A | N/A | 0.0943 | 1 | 34 |
| `UVH26_BASE_640` *(Isolated Baseline)* | **59.07 / 16.93** | **0.4814** | **0.3537** | 0.3715 | 0.1859 | 0.0346 | 0.2357 | 26 | 85 |
| `EXP_S7_COMB1` *(Dual-Aspect + D4Fix)* | 73.83 / 13.55 | 0.4789 | 0.3522 | 0.3770 | **0.2114** | 0.0303 | 0.2727 | 22 | 40 |
| `EXP_S7_DUAL_PERSON_GUARD` *(Rejected)* | 146.09 / 6.85 | 0.4719 | 0.3467 | 0.3693 | 0.1961 | 0.0257 | 0.2727 | 21 | 36 |
| `EXP_S7_COMB2_800` *(`800×800` IR)* | 80.94 / 12.36 | 0.4709 | 0.3489 | 0.3743 | 0.2080 | **0.0377** | **0.2761** | 25 | 38 |
| `EXP_S7_COMB1_E3_TRACKED` *(Causal Stream)* | 80.49 / 12.42 | 0.4771 | 0.3109 | **0.3913** | 0.1944 | 0.0251 | 0.2626 | 13 | **17** |

> [!NOTE]
> Protocol difference: COCO 2017 stratified baseline (`README.md`, 400 Western val2017 images) scored `yolo26n mAP@50 = 0.5745`, `yolo26s = 0.6670`; Indian highway holdout (`1,285` vehicles with dense `Two-wheeler`/`Three-wheeler` queues) exposes the real domain gap motivating future `V8+` Group D training.

---

## 2. Production ANPR & OCR Acceleration (`GPU.0` vs CPU Fallback)

- **E5B PP-OCRv4 on DataCluster `25`-Crop Corpus (`test_f2_1_2_e5b_integration.py`):**
  - Clean: **`23/25` exact match (`92.0%`)**, **`CER = 0.0390`** (`det` GPU coverage `100.0%`, `rec` GPU coverage `100.0%`, `ort_cpu_calls = 0`, `rejected_shapes = 0`).
  - Low-light (`gamma=2.15`): `20/25` exact, `CER = 0.1688`. Motion blur: `20/25` exact, `CER = 0.1688`.
- **Stage 7E Matched `CPU` vs `INTEL_GPU` Full-Pipeline Comparison (`BatteryStatus=2 AC`, 5-run steady-state mean on 5-plate 8MP street image):**
  - `CPU` (`PyTorch + ORT`): Obj `448.08 ms`, End-to-End **`2,776.61 ms` (`0.36 FPS`)**.
  - `INTEL_GPU` (`OpenVINO GPU.0`): Obj **`36.64 ms`** (**`12.23×` faster**), End-to-End **`579.90 ms` (`1.72 FPS`, `4.79×` faster E2E)** with `0` accuracy divergence (`6/6` objects, `5/5` plates identical).

---

## 3. Stability, Memory & Optimization Speedups

- **Phase E `600.0 s` Continuous `INTEL_GPU` Stability Test ([phase_e_stability_10min.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_e_stability_10min.json)):** `3,618` frames processed continuously over `600.0 s`, **`0` errors**, `RSS_end = 506.6 MB`, `peak_rss = 1318.8 MB`.
- **Stage 6 Experimental Vectorized Soak (`AC Power`):** `440` inferences (`10×44` passes) at `13.699 FPS`, RSS drift **`-0.7 MB`**; on `REF_P34` (`299` 4K->540p frames), vectorized D4Fix + FastKalman sped up postprocessing `4.81×` (`79.584 -> 16.536 ms`) and end-to-end video throughput **`+74.62%`** (`5.225 -> 9.124 FPS`).
