# VisionGuard AI — Phase 6, Stage 7: Comprehensive Per-Class, Per-Video & Error Analysis

**Benchmark Source:** [stage7_detection_comparison.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage7/stage7_detection_comparison.json)  
**Ground Truth:** Frozen Stage 1 Holdout (`44` frames, `1,285` vehicles, `58` ignore regions, `97` confounders)  
**Execution Device:** Intel `GPU.0` FP16 under AC power (`0` CPU fallbacks)

---

## 1. End-to-End Experimental Comparison Matrix

| Experiment | E2E Mean (ms) | FPS | Exact F1 | Coarse F1 | Exact mAP50 (12 supp) | Exact mAP75 (12 supp) | Coarse mAP50 | Agnostic Geom R | Distant Geom R | Confounder FPs | Duplicate FPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO26n_PROD_025` (COCO) | 72.263 | 13.838 | N/A (`0.1162`*) | 0.2440 | N/A (`0.0468`*) | N/A (`0.0095`*) | 0.1649 | 0.2397 | 0.0303 | **0** | 17 |
| `YOLO26n_LOWCONF_010_BIKE` | 88.131 | 11.347 | N/A (`0.1338`*) | 0.2734 | N/A (`0.0469`*) | N/A (`0.0095`*) | 0.1642 | 0.3214 | 0.0774 | 7 | 62 |
| `YOLO26s_PROD_025` (COCO) | 69.811 | 14.324 | N/A (`0.1673`*) | 0.3235 | N/A (`0.0631`*) | N/A (`0.0138`*) | 0.2093 | 0.3463 | 0.0943 | 1 | 34 |
| `UVH26_BASE_640` | **59.073** | **16.928** | 0.3715 | **0.4814** | 0.1859 | 0.0346 | **0.3537** | 0.5113 | 0.2357 | 26 | 85 |
| `EXP_S7_COMB1` (Dual-Aspect + D4Fix) | 73.827 | 13.545 | 0.3770 | 0.4789 | **0.2114** | 0.0303 | 0.3522 | 0.5097 | 0.2727 | 22 | 40 |
| `EXP_S7_DUAL_PERSON_GUARD` | 146.090 | 6.845 | 0.3693 | 0.4719 | 0.1961 | 0.0257 | 0.3467 | 0.5004 | 0.2727 | 21 | 36 |
| `EXP_S7_COMB2_800` (`800x800`) | 80.935 | 12.356 | 0.3743 | 0.4709 | 0.2080 | **0.0377** | 0.3489 | **0.5222** | **0.2761** | 25 | 38 |
| `EXP_S7_COMB1_E3_TRACKED` | 80.489 | 12.424 | **0.3913** | 0.4771 | 0.1944 | 0.0251 | 0.3109 | 0.4747 | 0.2626 | 13 | **17** |

*\*Note:* COCO-80 models cannot output UVH-26 subtypes (`Hatchback`/`Sedan`/`SUV`/`MUV`/`LCV`/`Van`/`Three-wheeler`); evaluate them via `Coarse F1`, `Coarse mAP50`, and `Agnostic Geom Recall`.

---

## 2. Full 14-Class AP@50 Breakdown (Supported vs Low-Support / Absent)

| Class Name | GT Instances | `UVH26_BASE_640` | `EXP_S7_COMB1` | `EXP_S7_COMB2_800` | `EXP_S7_COMB1_E3` | Support Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hatchback` | 242 | 0.1060 | 0.1043 | **0.1084** | 0.0889 | Severe Sedan/SUV confusion |
| `Sedan` | 53 | 0.1170 | **0.2257** | 0.1499 | 0.1369 | Dual-aspect helped `COMB1` (+0.109) |
| `SUV` | 44 | 0.0591 | **0.2191** | 0.0938 | 0.1267 | High improvement from portrait/landscape |
| `MUV` | 62 | 0.2897 | 0.3277 | 0.3308 | **0.3613** | Temporal smoothing stabilizes MUV labels |
| `Bus` | 30 | **0.2696** | 0.2437 | 0.2434 | 0.2639 | Moderate precision/localization gap |
| `Truck` | 44 | 0.1237 | 0.2838 | 0.1187 | **0.3291** | Temporal class voting rescues `Truck` (+0.205) |
| `Three-wheeler` | 312 | 0.3623 | **0.3560** | 0.3502 | 0.3558 | Strong vs COCO (`0.000`), distant recall limited |
| `Two-wheeler` | 349 | 0.3649 | 0.3335 | **0.3684** | 0.2547 | Rider/pedestrian FPs & dense overlap remain |
| `LCV` | 81 | 0.1447 | 0.1340 | **0.1753** | 0.1699 | `800x800` recovers cargo body features |
| `Mini-bus` | **8** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **`low_support=true` (n=8 < 15)** |
| `tempo-traveller` | **0** | `N/A` | `N/A` | `N/A` | `N/A` | **Absent (`0 GT`) — excluded from mAP** |
| `bicycle` | 29 | 0.3540 | 0.3096 | **0.3891** | 0.2252 | Tiny thin frames gain at `800x800` |
| `Van` | 31 | 0.0396 | 0.0000 | **0.1683** | 0.0198 | Poor low-res separation; `+0.129` at 800px |
| `Others` | **0** | `N/A` | `N/A` | `N/A` | `N/A` | **Absent (`0 GT`) — excluded from mAP** |

*(Also observe `EXP_S7_DUAL_PERSON_GUARD`: `Two-wheeler` dropped `0.3335 -> 0.3183` and `bicycle` collapsed `0.3096 -> 0.1413` while vetoing only `1` confounder FP (`22 -> 21`), confirming that naive `YOLO26n` person-box overlap suppression wrongly deletes real two-wheeler riders!)*

---

## 3. Coarse 4-Group AP@50 & Distance / Occlusion Subsets

| Metric | `YOLO26n_PROD_025` | `YOLO26s_PROD_025` | `UVH26_BASE_640` | `EXP_S7_COMB1` | `EXP_S7_COMB2_800` | `EXP_S7_COMB1_E3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `passenger_vehicle` AP50 | 0.2710 | 0.3196 | **0.3648** | 0.3624 | 0.3499 | 0.2898 |
| `two_wheeler` AP50 | 0.0990 | 0.1294 | 0.3685 | 0.3414 | **0.3765** | 0.2583 |
| `three_wheeler` AP50 | 0.0000 | 0.0000 | **0.3623** | 0.3560 | 0.3502 | 0.3558 |
| `heavy_commercial` AP50 | 0.2896 | **0.3882** | 0.3191 | 0.3491 | 0.3190 | 0.3397 |
| **Near Geom Recall (`>= 6400 px^2`)** | 0.6464 | 0.7321 | **0.8286** | 0.8071 | 0.7857 | 0.7429 |
| **Mid Geom Recall (`1024..6399`)** | 0.1667 | 0.2994 | 0.5014 | 0.4915 | **0.5212** | 0.4576 |
| **Distant Geom Recall (`< 1024`)** | 0.0303 | 0.0943 | 0.2357 | 0.2727 | **0.2761** | 0.2626 |
| **Small (`< 2500 px^2`) Exact R** | N/A | N/A | 0.2371 | 0.2629 | **0.2675** | **0.2675** |
| **Heavy Occlusion Exact Recall** | N/A | N/A | **0.2025** | 0.1392 | **0.2025** | 0.1013 |
| **Truncated Exact Recall** | N/A | N/A | **0.4762** | 0.4524 | 0.4286 | 0.4226 |
| **Negative Frame `V7_F0140` FPs** | 0 | 0 | 0 | 0 | 0 | 0 |

---

## 4. Per-Video Analysis Across All 7 Scenes (`V1–V7`)

| Video Scene (Frames / GT) | `YOLO26n` Coarse F1 | `YOLO26s` Coarse F1 | `UVH26_BASE` Exact / Coarse F1 | `COMB1` Exact / Coarse F1 | `COMB2_800` Exact / Coarse F1 | `COMB1_E3` Exact / Coarse F1 | Key Diagnostic Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `V1_urban_gantry` (`8` / `378`) | 0.2292 | 0.2954 | 0.2244 / 0.3228 | **0.2359** / **0.3385** | 0.2157 / 0.2995 | 0.2302 / 0.3273 | Ultra-dense small lane queue; high FP/frame (`32.5–40.6`) from background crowds |
| `V2_highway_street_60fps` (`8` / `89`) | 0.5139 | 0.5660 | **0.5063** / 0.6203 | 0.4720 / 0.5714 | 0.4938 / **0.6296** | 0.4459 / 0.5000 | Cleanest UVH-26 scene (`66.3%` geom recall at `800x800`) |
| `V3_dense_auto_junction` (`8` / `373`) | 0.1850 | 0.2375 | 0.5109 / 0.5905 | 0.5248 / 0.5936 | 0.5136 / 0.5881 | **0.5623** / **0.6286** | Massive advantage over COCO (`0.562` exact F1 vs `0.185` coarse F1) on autos |
| `V4_portrait_highway` (`6` / `213`) | 0.3003 | 0.4389 | 0.3098 / **0.4875** | 0.3048 / 0.4635 | 0.3162 / 0.4658 | **0.3377** / 0.4737 | Portrait aspect `960x544` + E3 lifts exact F1 (`+0.028` over BASE) |
| `V5_portrait_dense_market` (`6` / `209`) | 0.1157 | 0.2059 | 0.4333 / 0.5056 | 0.4551 / 0.5112 | **0.4719** / **0.5169** | 0.4404 / 0.4893 | Slow market bikes & rickshaws need high resolution (`800x800`) |
| `V6_indian_street_closeup` (`4` / `19`) | 0.6154 | **0.6842** | **0.1224** / 0.4490 | 0.1026 / 0.4103 | 0.1026 / **0.5128** | 0.1212 / 0.1818 | UVH-26 close-up domain gap: misses/confuses truncated close-ups |
| `V7_overhead_sparse_road` (`4` / `4`) | 0.0000 | **1.0000** | 0.0000 / 0.4286 | 0.0000 / **0.8000** | 0.0000 / 0.4000 | 0.0000 / 0.2222 | Only 4 overhead cars; E3 drops short track before `hit_streak`, `YOLO26s` gets `4/4` |

---

## 5. Key Diagnostic Conclusions

1. **Zero-Retrain Wins:** `EXP_S7_COMB1` raised `Exact mAP50` (`0.1859 -> 0.2114`) and `Distant Geom Recall` (`0.2357 -> 0.2727`) while slashing duplicate FPs (`85 -> 40`). `EXP_S7_COMB2_800` lifted `Exact mAP75` (`0.0303 -> 0.0377`) and `bicycle`/`Van` AP50 (`0.3891`/`0.1683`). Adding `ByteTrack E3` (`EXP_S7_COMB1_E3`) achieved peak `Exact F1 = 0.3913`, halved confounder FPs (`26 -> 13`), and reduced duplicate FPs by **80%** (`85 -> 17`).
2. **Failed Experiment Lesson (`EXP_S7_DUAL_PERSON_GUARD`):** Running `YOLO26n` in parallel (`6.85 FPS`) to filter overlapping `Two-wheeler`/`bicycle` detections harmed legitimate riders (`bicycle AP50` halved `0.3096 -> 0.1413`) and only caught 1 extra confounder (`22 -> 21`). Native `person` background supervision inside the model (`Group D`, class 14) is mandatory.
3. **Why Production Swap Remains `NOT APPROVED`:** Without `V8+` retraining, even the best experimental pipeline (`EXP_S7_COMB1`) has `Exact mAP50 = 0.2114` (target `>= 0.45`), `Coarse F1 = 0.4789` (target `>= 0.65`), `Exact mAP75 = 0.0303` (target `>= 0.15`), `22` confounder FPs (`0.50/frame`), poor `V6`/`V7` exact localization, and `0` night/rain validation.
