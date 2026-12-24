# VisionGuard AI — Phase 6, Stage 7: Experiment Protocol & Acceptance Gates

**Date:** 2026-12-23 / 2026-12-24  
**Phase:** Phase 6, Stage 7 — Detection Accuracy Improvement & Controlled Model Integration  
**Scope:** Strictly isolated experimentation (`evaluation/uvh26/phase6/_work/stage7/` and `evaluation/uvh26/phase6/stage7/`). Zero modification to production weights (`models/object_detection/yolo26n*`), `src/`, `backend/`, or frozen Stage 1–6 evidence.

---

## 1. Experimental Variables & Controls

To ensure fair, leak-free comparison against production `YOLO26n` and Stage 2 baseline `UVH-26`, all eight runs share:
- **Hardware & Power Policy:** Single sequential process on Intel Core i7-13620H + Intel UHD `GPU.0` under verified AC power (`BatteryStatus = 2`).
- **Evaluation Holdout:** Frozen `phase6_detection_gt_v1.json` (`44` frames across `V1–V7`, `1,285` countable vehicles, `58` ignore regions, `97` non-vehicle confounders). Zero threshold calibration or training occurred on these 44 frames or any `V1–V7` clip.
- **Matching Rules:** Greedy 1-to-1 confidence-ranked matching at IoU `0.50`..`0.95` (COCO 101-point AP); detections overlapping `ignore` boxes (`IoA >= 0.50`) excluded from countable FP counts; `Mini-bus` (`n=8`) explicitly flagged `low_support=True`; `tempo-traveller` (`0 GT`) and `Others` (`0 GT`) marked `N/A` and excluded from 12-class mAP denominators.
- **COCO Fairness Mapping:** `YOLO26n` and `YOLO26s` predict COCO-80 classes (`bicycle`, `car`, `motorcycle`, `bus`, `truck`) and cannot distinguish Indian sub-types (`Hatchback` vs `Sedan` vs `SUV`, or `Three-wheeler`). Therefore COCO models are scored fairly on **Coarse 4-Group** (`passenger_vehicle`, `two_wheeler`, `three_wheeler`, `heavy_commercial`) and **Class-Agnostic Geometry**.

---

## 2. Evaluated Configurations (8 Runs)

| Run ID | Model / Pipeline | Input Shape(s) | Conf / NMS IoU | NMS / Postproc Mode | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `YOLO26n_PROD_025` | `yolo26n.xml` (FP16) | `640x640` | `0.25` / E2E `[1,300,6]` | End-to-end built-in NMS | Current production Balanced baseline (`13.84 FPS`) |
| `YOLO26n_LOWCONF_010_BIKE` | `yolo26n.xml` (FP16) | `640x640` | `0.10` / E2E + bicycle | Class-1 bicycle added | Test conf lowering + bicycle recovery |
| `YOLO26s_PROD_025` | `yolo26s.xml` (FP16) | `640x640` | `0.25` / E2E `[1,300,6]` | End-to-end built-in NMS | Larger capacity production Accuracy mode |
| `UVH26_BASE_640` | `UVH-26-MV-YOLOv11-S.xml` | `640x640` | `0.10` / `0.60` | Agnostic NMS only | Immutable Stage 2 UVH-26 baseline |
| `EXP_S7_COMB1` | Dual-aspect UVH-26 IRs | `544x960` / `960x544` | `0.10` / `0.60` | Vectorized Class-Aware + D4Fix + Sliver | Stage 4/6 optimized zero-retrain detector |
| `EXP_S7_DUAL_PERSON_GUARD` | `EXP_S7_COMB1` + `YOLO26n` (`person >= 0.30`) | `544x960`/`960x544` + `640x640` | `0.10` + person veto (`0.30`) | Suppresses `<0.65` Two-wheeler/bicycle inside person box | Test whether Stage 6 dual-model veto cuts pedestrian FPs safely |
| `EXP_S7_COMB2_800` | `ov_fp16_800x800` UVH-26 | `800x800` | `0.10` / `0.60` | Vectorized Class-Aware + D4Fix + Sliver | Higher-resolution localization (`mAP75`) & small-object test |
| `EXP_S7_COMB1_E3_TRACKED` | `EXP_S7_COMB1` + `ByteTrack E3` | `544x960` / `960x544` | `0.10` / `0.60` | Causal 3,035-frame track-smoothed (`coasting=False`) | Evaluate track confirmation & temporal smoothing on GT frames |

Additional verification runs:
- **AUTO / CPU Fallback Verification:** Checked `ExperimentalUVH26Pipeline` under `device="AUTO"` (`strict_gpu=True` -> resolved `GPU.0` on both portrait/landscape branches) and `device="CPU"` (`strict_gpu=False` -> executed cleanly on `CPU` with identical 45 detections on `V1_urban_gantry__F0030` vs `GPU.0`, `318.059 ms` vs `97.367 ms`).
- **Exploratory Unannotated Stream (`REF_P34`):** 60 frames of 4K daytime highway `1796829077_13269027_3840_2160_30fps.mp4` (`960x540 INTER_AREA`) verifying sustained `26.584 FPS` (`37.617 ms/frame`), zero stalls, and `132` tracked IDs.

---

## 3. Group D Retraining Protocol & Remediation Modules

Even with optimal postprocessing (`EXP_S7_COMB1` / `COMB2_800` / `E3`), zero-retrain inference cannot fix training-distribution blind spots (`0` pedestrian class, weak `Hatchback`/`Sedan`/`SUV`/`Van` separation, `0` overhead/close-up/night/rain footage). Stage 7 therefore authored and validated the training plumbing in:
- [uvh26_custom_losses.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/_work/stage7/uvh26_custom_losses.py)
- [colab_uvh26_group_d_trainer.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/_work/stage7/colab_uvh26_group_d_trainer.py)

Key architectural remediations verified via 2-step COCO dry-run (`stage7_environment_readiness.json`):
1. **Hybrid CIoU + NWD Box Loss (`0.55 * CIoU + 0.45 * NWD(c=12.8)`):** Replaces `BboxLoss` in Ultralytics 8.4.231 cleanly without modifying global `site-packages`.
2. **Hierarchical Coarse + Seesaw Loss:** Maps 14/15 classes onto coarse super-groups plus inverse-frequency tail boost (`r_c` cap `2.5`) with FP32 `.float()` AMP safety for CUDA FP16 training.
3. **CWD + KL Teacher-Student Distillation Loss:** Ready for Colab GPU (`YOLOv11-L` -> `YOLOv11-S` once `yolo11l.pt` teacher is downloaded in Colab).
4. **Hard SHA-256 Holdout Leak Blocker (`assert_zero_holdout_leakage`):** Programmatically blocks training if any frame filename or SHA-256 hash matches quarantined `V1–V7` or Stage 1 BMPs.

---

## 4. Controlled Production Integration Acceptance Gates

Every candidate must pass **all 9 quantitative gates** before any production integration is authorized:
1. Independent `V8+` training & leak-free validation footage completed (`>= 29` clips).
2. `Exact 14-class mAP@50 >= 0.45`.
3. `Coarse 4-group F1 >= 0.65`.
4. `Exact 14-class mAP@75 >= 0.15` (localization gate).
5. `Distant vehicle recall >= 0.45` (geometric or exact threshold verified).
6. `bicycle AP50 >= 0.50` and `Three-wheeler` vs `Hatchback` confusion strongly suppressed.
7. `Confounder FP/frame <= 0.15` (pedestrian & roadside-fixture FPs controlled).
8. Overhead (`V7`) & Close-up (`V6`) exact/coarse accuracy shows no catastrophic regression plus night/rain validation passed.
9. Sustained Intel `GPU.0` E2E Balanced FPS `>= 12 FPS` (`<= 83.3 ms/frame`) with `0` CPU fallbacks and `10/10` production regressions passing.
