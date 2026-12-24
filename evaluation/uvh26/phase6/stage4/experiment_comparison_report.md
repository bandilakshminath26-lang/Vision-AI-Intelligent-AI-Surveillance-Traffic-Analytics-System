# VisionGuard AI — Phase 6, Stage 4: Controlled Experiment Comparison Report

## 1. Experimental Governance & Baseline Protection
- **Evaluation Holdout:** Frozen Phase 6 Stage 1 dataset ([phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json)) — **44 frames**, **1,285 vehicles** across 14 UVH-26 classes (12 supported classes; `tempo-traveller = 0` GT, `Others = 0` GT; `Mini-bus = 8` GT low-support), **58 ignore regions**, **97 non-vehicle confounders**.
- **Video Stream Evaluation Scope (Group E + Combined Temporal):** `3,334` contiguous frames across `REF_P34_highway` (`299` frames) and `V1–V7` (`3,035` frames). Per Phase 5 Forensic Audit (`F-03`), no independent multi-frame ground-truth tracking IDs exist on disk; multi-frame metrics measure trajectory continuity, class-flicker rate, and duplicate co-moving track pairs strictly separately from single-frame raw detector TPs.
- **Disclosed Dataset Limitation (`Missing V8+`):** Zero unseen `V8+` training/tuning videos exist in the workspace. Group A2 threshold calibration sweeps therefore used **7-Fold Leave-One-Video-Out Cross-Validation (LOVO-CV)** across `V1–V7` and are explicitly tagged **`exploratory`**. Group D `V8+` fine-tuning is marked **`NOT EXECUTED — TRAINING DATA UNAVAILABLE`**.
- **AC Power & GPU Integrity:** Verified `BatteryStatus = 2` (AC mains) prior to every GPU benchmark group. OpenVINO `EXECUTION_DEVICES = ['GPU.0']` verified with **0 CPU fallbacks** across all `GPU` and `AUTO` runs on **Intel(R) UHD Graphics (iGPU)** (`Intel i7-13620H`, `OpenVINO 2026.5.1`).
- **Immunity of Production & Prior Stages:** `src/`, `backend/`, `frontend/`, `models/`, Stage 0 (`277` files), Stage 1 (`60` files), Stage 2 (`65` files), and Stage 3 (`103` files) remain 100% unmodified.

---

## 2. Section 10 Mandatory Configuration Comparison Table

| Configuration | Precision | Recall | F1 | mAP@50 | mAP@75 | mAP@50:95 | Coarse F1 | Distant Exact Recall | Distant Geom Recall | Dup FP Count | Same-Class Dup Pairs | GPU Pure Infer FPS | GPU E2E FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Original Baseline (`640×640` Agnostic)** | 0.3733 | 0.3658 | 0.3695 | 0.1865 | 0.0342 | 0.0640 | 0.4788 | 0.1684 | 0.2357 | 100 | 68 | 31.385 | 17.291 |
| **1. Class-Aware Controlled D4Fix (`640×640`)** | 0.3879 | 0.3650 | 0.3761 | 0.1872 | 0.0338 | 0.0642 | **0.4868** | 0.1684 | 0.2357 | 48 | 3 | **31.385** | **17.291** |
| **2. Resolution Opt: Dual-Aspect (`960×544 / 544×960`, Agnostic)** | 0.3592 | 0.3852 | 0.3718 | 0.2121 | 0.0293 | 0.0726 | 0.4716 | 0.1886 | 0.2727 | 95 | 64 | 27.408 | 14.241 |
| **3. Targeted Tiling: `EXP-C2` Half-Overlap (`2-pass`)** | 0.3437 | **0.3868** | 0.3640 | **0.2169** | 0.0321 | 0.0735 | 0.4592 | 0.1785 | 0.2660 | 43 | 21 | 18.317 | 9.455 |
| **4. Best Single-Pass Combined (`EXP-COMB1`: Dual-Aspect + D4Fix + Sliver)** | 0.3713 | 0.3829 | 0.3770 | 0.2114 | 0.0303 | 0.0725 | 0.4789 | 0.1886 | 0.2727 | 40 | **2** | 30.954 | 15.506 |
| **4b. High-Res Square Combined (`EXP-COMB2`: `800×800` + D4Fix + Sliver)** | 0.3661 | 0.3829 | 0.3743 | 0.2080 | **0.0377** | **0.0758** | 0.4709 | 0.1886 | **0.2761** | 38 | 8 | 26.092 | 12.798 |
| **5. Combined Pipeline + Temporal ByteTrack (`EXP-COMB_TEMPORAL_B3_E3`)** | **0.4122** | 0.3728 | **0.3915** | 0.1943* | 0.0251* | 0.0641* | 0.4773 | **0.1953** | 0.2626 | **16** | **2** | **31.752**† | **15.506** |

*\*Note on Row 5:* `EXP-COMB_TEMPORAL_B3_E3` AP@50/75 uses active-track confidence at the operational `conf >= 0.10` threshold (`>= 0.01` unranked long-tail curve is unavailable after ByteTrack filtering), whereas Rows `0–4b` evaluate full ranked `>= 0.01` curves. Tracked F1 (`0.3915`), Precision (`0.4122`, `+0.0389`), Distant Exact Recall (`0.1953`, `+0.0269`), and Dup FPs (`16`, `-84%`) represent true end-to-end stream improvements with raw detector separated from coasting (`coasting disabled`). †Stream infer speed measured across all `3,334` video frames (`27.818 ms` base / `31.49 ms` = `31.752 FPS` B3 GPU infer).

---

## 3. Group-by-Group Quantitative Synthesis

### Group A — Zero-Retrain Optimization (`A1`–`A3`)
1. **Group A1 — NMS Variants (`nms_optimization_results.json`):**
   - `EXP-A1-1_CLASS_AWARE` recovered **+33 exact TPs** (`470 -> 503`, Recall `0.3914`, `mAP@50 = 0.2200`), proving agnostic NMS suppressed valid cross-class overlapping detections. However, raw class-aware NMS exploded cross-class duplicate pairs (`28 -> 255`, dup FPs `100 -> 290`) and lowered Precision (`0.3733 -> 0.3476`).
   - `EXP-A1-3_TOP2_PROB_RETENTION` pushed Recall to **`0.4148`** (`533` TPs, `mAP@50 = 0.2329`, `Van AP@50: 0.0396 -> 0.3126`) by proving the correct vehicle class sits immediately at Top-2 when Top-1 is wrong, but emitting raw Top-2 as duplicate boxes dropped Precision to `0.3472` (`378` dup FPs).
   - **`EXP-A1-4_CTRL_INTRA_D4FIX` (Winner):** Replaced Phase 5's defective `conf_delta >= 0.04` and `ar <= 0.80` rule with class-aware NMS followed by controlled same-class (`IoU >= 0.50` / `IoS >= 0.82`) and intra-group (`4W-4W`, `HC-HC`) duplicate suppression while shielding vulnerable road users (`Two-wheeler`, `bicycle`). Same-class duplicates dropped **95.6%** (`68 -> 3`), dup FPs dropped **52.0%** (`100 -> 48`), Exact Precision rose (`0.3733 -> 0.3879`), Exact F1 rose (`0.3695 -> 0.3761`), and Coarse F1 rose (`0.4788 -> 0.4868`) at **zero latency penalty**.
2. **Group A2 — Confidence & NMS Calibration (`confidence_calibration_results.json`, *Exploratory LOVO-CV*):**
   - In-sample 81-point grid peaked at `conf=0.25, iou=0.40` (`F1=0.3818`), **but failed to generalize out-of-fold**: 7-fold LOVO-CV global threshold (`EXP-A2_LOVO_OOF_GLOBAL`) scored `F1 = 0.3685` (`-0.0010` below baseline).
   - Class-specific LOVO + D4Fix (`EXP-A2_LOVO_OOF_CLASS_D4`) shifted operating balance toward high Precision (`0.4291`, `F1 = 0.3775`, `dup_fp = 25`), at the cost of Recall (`0.3658 -> 0.3370`) and Distant Exact Recall (`0.1684 -> 0.1616`).
   - Sub-0.10 recovery (`0.05..0.10`) recovered `+5` exact TPs (`+1.0%` distant recall) but added `+96` FPs (`F1 = 0.3592`) — **REJECTED**.
3. **Group A3 — Boundary & Localization Correction (`localization_optimization_results.json`):**
   - Synthetic unit tests (`truncated_vehicle_preserved`, `degenerate_sliver_rejected`, `portrait_540x960_letterbox_inverse_exact`) passed `3/3`.
   - **`EXP-A3-1_SLIVER_BORDER_FILTER`** cleanly rejected impossible `<= 1.5 px` border slivers (`min_side < 6 px` or `aspect > 8.5`) while preserving truncated edge vehicles (`470` TP retained).
   - `EXP-A3-2_WBF_ANCHOR_BLENDING` nudged `mAP@75` (`0.0342 -> 0.0363`, `F1 = 0.3703`) but more than doubled CPU postprocessing time (`108.9 ms -> 277.7 ms` per 44 frames) — kept optional.

### Group B — Multi-Resolution OpenVINO FP16 Scaling (`resolution_experiments.json`)
| Variant | Exact F1 | mAP@50 | mAP@50:95 | Distant Exact R | GPU Infer (ms / FPS) | GPU E2E (ms / FPS) | CPU E2E FPS | AUTO E2E FPS | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EXP-B0_640x640_BASE` | 0.3715 | 0.1870 | 0.0644 | 0.1684 | 31.863 / 31.385 | 57.835 / 17.291 | 5.482 | 16.268 | 554.93 |
| `EXP-B1_800x800` | 0.3701 | **0.2139** | **0.0793** | **0.1886** | 39.860 / 25.088 | 75.244 / 13.290 | 4.716 | 11.915 | 722.35 |
| `EXP-B2_960x544_LAND` | 0.3695 | 0.1998 | 0.0714 | 0.1717 | 34.165 / 29.270 | 64.070 / 15.608 | 4.319 | 15.931 | 688.63 |
| **`EXP-B3_DUAL_ASPECT`** | **0.3718** | **0.2121** | 0.0726 | **0.1886** | 36.486 / **27.408** | 70.220 / **14.241** | 4.778 | **14.637** | 844.00 |

- **`EXP-B3_DUAL_ASPECT_960x544_544x960` (`COMB1` live GPU E2E = `15.506 FPS`)** preserves landscape (`16:9`) AND portrait (`9:16`) geometry without squeezing portrait streams down to `360 px` width, capturing nearly identical `mAP@50` (`0.2121` vs `0.2139`) and identical `Distant Exact Recall` (`0.1886`) to `800×800` while running noticeably faster and scaling better under `AUTO`.
- **`EXP-B1_800x800`** remains the best choice when tight `mAP@75` (`0.0418`) / `mAP@50:95` (`0.0793`) matters more than `2.5–2.7 FPS`.

### Group C — Targeted Tiling vs Full SAHI Ceiling (`tiling_experiments.json`)
- **`EXP-C3_FULL_SAHI_5PASS` (Latency Ceiling):** Raised `mAP@50` to **`0.2380`** (`+0.0531`), `Distant Exact Recall` to **`0.1953`**, `Near Exact Recall` to **`0.6429`**, and `Heavy Occlusion` to **`0.2405`**, **proving scale resolution limits the backbone**, **BUT** at `275.822 ms/frame` (**`3.626 E2E FPS`**) and `1,067` FPs — completely unusable for real-time edge inference.
- **`EXP-C2_HALF_OVERLAP_2PASS`:** Reached `mAP@50 = 0.2169` at `105.764 ms` (`9.455 E2E FPS`) — **`EXP-COMB1` achieves `97.5%` of `C2`'s `mAP@50` (`0.2114` vs `0.2169`), higher F1 (`0.3770` vs `0.3640`), better `Distant Exact Recall` (`0.1886` vs `0.1785`), and runs `64%` faster (`15.506` vs `9.455 FPS`) in a single GPU pass.**

### Group D — Controlled Model Training Research (`NOT EXECUTED — TRAINING DATA UNAVAILABLE`)
- Full feasibility matrix and training YAML specifications saved in [group_d_training_feasibility_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/training_research_and_configurations/group_d_training_feasibility_report.md), [exp_d1_hardneg_person_balanced.yaml](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/training_research_and_configurations/exp_d1_hardneg_person_balanced.yaml), and [exp_d2_hierarchical_nwd_distill.yaml](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/training_research_and_configurations/exp_d2_hierarchical_nwd_distill.yaml). Zero model training runs or synthetic metrics were generated.

### Group E — Temporal & ByteTrack Improvements (`3,334` Contiguous Frames, `temporal_experiments.json`)
| Temporal Variant | Total Tracks | Short Tracks (`<=3f`) | Mean Track Length (f) | Switches / 100 Obs | Active Track Overlap (`IoU>=0.45`) | Stage 1 Tracked P / R / F1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `EXP-E0_BASE_BYTETRACK` | 899 | 51 | 111.88 | 3.703 (`3,725`) | 1,734 | 0.4175 / 0.3409 / 0.3753 | Severe label flicker & dup tracks |
| `EXP-E1_CONF_AWARE_D4FIX` | 767 | 28 | 130.16 | 3.794 (`3,788`) | 375 (`-78.4%`) | 0.4226 / 0.3377 / 0.3754 | Input dedup cuts dup tracks |
| `EXP-E2_CONF2_AREA_TOP2_SMOOTH` | 767 | 28 | 130.16 | **0.322** (`321`, `-91.3%`) | 375 | 0.4362 / 0.3486 / 0.3875 | `conf^2 * sqrt(area)` + soft Top-2 vote |
| **`EXP-E3_DUP_ORPHAN_SUPPRESS`** | **750** | **21** (`-58.8%`) | **132.98** | **0.314** (`313`, **`-91.5%`**) | **278** (`-84.0%`) | **0.4366 / 0.3486 / 0.3877** | Adds persistent co-moving track dedup |
| `EXP-E4_SHORT_TERM_COAST_3F` | 750 | 21 | 132.98 | 0.314 | 278 | Coasted F1 = 0.3874 | **Rejected:** `+261` fills gave `+1` TP / `+6` FPs |
| **`EXP-COMB_TEMPORAL_B3_E3` (`COMB1+E3`)** | **808** | **20** | **143.93** (`+28.6%`) | **0.287** (`334`, **`-92.2%`**) | **454** (`116,299` obs) | **0.4122 / 0.3728 / 0.3915** | Highest overall F1 (`+0.0220`) & distant R (`0.1953`) |

---

## 4. Class-Level & Condition-Level Performance Comparison (`Baseline` vs `EXP-COMB1`)

### Per-Class AP@50 Deltas (12 Supported Classes)
- **Major Gains (`EXP-COMB1` vs `A1-0 Baseline`):**
  - `SUV`: `0.0586 -> 0.2191` (**`+0.1605`, +274%**)
  - `Truck`: `0.1133 -> 0.2838` (**`+0.1705`, +150%**)
  - `Sedan`: `0.1170 -> 0.2257` (**`+0.1087`, +93%**)
  - `MUV`: `0.2987 -> 0.3277` (`+0.0290`)
- **Regressions / Unresolved Weaknesses:**
  - `Two-wheeler`: `0.3672 -> 0.3335` (`-0.0337`), `bicycle`: `0.3540 -> 0.3096` (`-0.0444`), `Bus`: `0.2693 -> 0.2437`, `LCV`: `0.1458 -> 0.1340`
  - `Van`: `0.0396 -> 0.0000` (fragile single-GT boundary shift under portrait `544×960` aspect ratio; preserved at `0.1683` under square `EXP-B1_800x800`)
  - `Mini-bus`: `0.0000 -> 0.0000` (`8` GT instances — fundamentally missing in weights without retraining)
  - `tempo-traveller` (`0` GT) and `Others` (`0` GT): `N/A`

### Scene-Condition Breakdown (`Baseline` -> `EXP-COMB1`)
| Condition | Baseline P / R / F1 | `EXP-COMB1` P / R / F1 | Key Shift |
| :--- | :---: | :---: | :--- |
| **`V1` Daytime Urban Gantry (`378` GT)** | 0.2310 / 0.2169 / 0.2237 | 0.2289 / **0.2434** / **0.2359** | `+10` TPs (`+0.0122` F1), residual small-horizon misses |
| **`V2` Highway 60 FPS (`89` GT)** | 0.5333 / 0.4494 / **0.4878** | 0.5278 / 0.4270 / 0.4720 | `-2` TPs (`38` vs `40`) |
| **`V3` Dense Auto Junction (`373` GT)** | 0.4901 / 0.5335 / 0.5109 | **0.5000 / 0.5523 / 0.5248** | `+7` TPs, `+0.0139` F1 |
| **`V4` Portrait Highway `9:16` (`213` GT)** | **0.3009** / 0.3192 / 0.3098 | 0.2744 / **0.3427** / 0.3048 | `+5` TPs but `+35` portrait background FPs |
| **`V5` Portrait Dense Market `9:16` (`209` GT)** | 0.5166 / 0.3732 / 0.4333 | **0.5510 / 0.3876 / 0.4551** | `+3` TPs, `-7` FPs (**`+0.0218` F1**) |
| **`V6` Close-Up (`19` GT)** | 0.0857 / 0.1579 / 0.1111 | **0.1000** / 0.1053 / 0.1026 | FPs reduced `32 -> 18` (`-43.8%`) |
| **`V7` Overhead Sparse & Neg (`4` GT)** | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | FPs reduced `11 -> 6` (`-45.5%`); **`0` FPs on `V7_F0140`** |

---

## 5. Diagnostic Visual Plates
- [01_pareto_accuracy_vs_fps.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/experimental_visualizations/01_pareto_accuracy_vs_fps.png)
- [02_nms_duplicate_suppression_V4_F0020_V2_F0290.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/experimental_visualizations/02_nms_duplicate_suppression_V4_F0020_V2_F0290.png)
- [03_resolution_tiling_distant_horizon_V1_F0240.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/experimental_visualizations/03_resolution_tiling_distant_horizon_V1_F0240.png)
- [04_temporal_stability_and_per_class_ap.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/experimental_visualizations/04_temporal_stability_and_per_class_ap.png)
