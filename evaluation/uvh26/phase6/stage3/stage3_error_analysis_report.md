# VisionGuard AI — Phase 6, Stage 3: Deep Detection Error Analysis & Improvement Research Report

## 1. Executive Summary & Overall Detection Failure Breakdown

This Stage 3 investigation diagnoses why **UVH-26 (`UVH-26-MV-YOLOv11-S`, OpenVINO FP16 `GPU.0`, `conf=0.10, iou=0.60, agnostic_nms=True`)** achieves **`0.1865` exact 14-class `mAP@50`** (`0.3695` exact F1; `0.4788` coarse 4-group F1; `0.5165` class-agnostic localization F1) on the frozen Stage 1 independent ground truth ([phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json): `44` frames, `1,285` vehicles, `58` ignore regions, `97` confounders).

- **Measured Detection Outcome (`1,285` GT vs `1,265` Baseline Preds):** **`470` Exact TPs** (`36.58%`), **`815` Exact FNs** (`63.42%`), **`789` Countable FPs** (`17.93 FP/frame`), and **`6` Ignore-Excluded FPs** (`IoA >= 0.50` over tiny crowd / dense overlap zones).
- **Fundamental Structural Split:** Under class-agnostic matching (`IoU >= 0.50`), UVH-26 physically locates **`657` (`51.13%`)** ground-truth vehicles, meaning **roughly half of all precision/recall loss occurs *after* physical object discovery** through fine-grained label confusion (`187` exact FNs) and loose/shifted bounding-box drift (`233` localization-failure FNs; `406` localization FPs).

| Failure / Error Source | False Negatives (`n=815`) | % of FNs | Countable False Positives (`n=789`) | % of FPs | Supporting Evidence Artifact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Weak Box Localization (`0.30..0.50` / `0.10..0.50`)** | 233 | 28.59% | 406 | 51.46% | [stage3_false_negative_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_false_negative_analysis.json) |
| **Wrong Class Label (`IoU >= 0.50` physical hit)** | 187 | 22.94% | 187 | 23.70% | [stage3_class_confusion_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_class_confusion_analysis.json) |
| **Dense Traffic Overlap / Duplicate Hypothesis** | 94 | 11.53% | 93 | 11.79% | [fp_07_V4_portrait_highway__F0020_duplicate_triple_truck_V4.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/fp_examples/fp_07_V4_portrait_highway__F0020_duplicate_triple_truck_V4.png) |
| **Distant Vehicle (`< 1024 px²`) / Small Mid (`< 2500 px²`)** | 90 + 44 (`134`) | 16.44% | — | — | [fn_01_V1_F0030_A016_distant_small_V1.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/fn_examples/fn_01_V1_F0030_A016_distant_small_V1.png) |
| **Sub-Threshold Raw Candidates (`conf in [0.005, 0.10)`)** | 79 | 9.69% | — | — | [fn_05_V3_F0035_A001_low_conf_raw_V3.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/fn_examples/fn_05_V3_F0035_A001_low_conf_raw_V3.png) |
| **Occlusion (`Heavy` / `Partial`) & Frame Truncation** | 39 + 19 + 22 (`80`) | 9.82% | — | — | [fn_02_V1_F0030_A004_heavy_occlusion_gantry_V1.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/fn_examples/fn_02_V1_F0030_A004_heavy_occlusion_gantry_V1.png) |
| **Confounders (`Pedestrian`, `Group`, `Roadside fixture`)** | — | — | 11 + 10 + 5 (`26`) | 3.30% | [fp_05_V3_dense_auto_junction__F0595_roadside_fixture_V3_CF002.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/fp_examples/fp_05_V3_dense_auto_junction__F0595_roadside_fixture_V3_CF002.png) |
| **Static Background / Border Phantoms / Unknown** | 5 (`FN`) | 0.61% | 45 + 32 (`77`) | 9.76% | [fp_11_V7_overhead_sparse_road__F0080_border_sliver_V7_F0080.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/fp_examples/fp_11_V7_overhead_sparse_road__F0080_border_sliver_V7_F0080.png) |
| **FP16 vs PyTorch FP32 Coordinate Boundary Drops** | 3 | 0.37% | — | — | [loc_06_V4_F0370_A029_fp16_boundary_0498_V4.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/localization_examples/loc_06_V4_F0370_A029_fp16_boundary_0498_V4.png) |

---

## 2. Most Frequently Missed Vehicle Classes (Measured Separately: Classification vs Localization)

From [stage3_class_confusion_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_class_confusion_analysis.json) (`classification_vs_localization_separation_by_class`):

| Class | GT (`n`) | Exact TP | Fn Rate | Localized (`IoU>=0.50`) | Loc Miss Rate | Class Error Rate (given Loc) | Primary Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Mini-bus`** *(Low Support)* | 8 | 0 | **1.0000** | 5 (`62.5%`) | 0.3750 | **100.0%** (`5/5 -> Bus`) | Low support + severe `Bus` collapse |
| **`Van`** | 31 | 1 | **0.9677** | 22 (`71.0%`) | 0.2903 | **95.45%** (`15->Hatch`, `6->MUV`) | **Classification collapse** (not loc!) |
| **`SUV`** | 44 | 4 | **0.9091** | 27 (`61.4%`) | 0.3864 | **85.19%** (`10->Sedan`, `9->Hatch`, `4->MUV`) | Severe intra-passenger confusion |
| **`LCV`** | 81 | 17 *(16 diag)* | **0.7901** | 26 (`32.1%`) | **0.6790** | 38.46% (`8->3W`) | **Localization/scale miss** + `3W` swap |
| **`Hatchback`** | 242 | 60 | **0.7521** | 90 (`37.2%`) | **0.6281** | 33.33% (`17->Sedan`, `6->3W`) | **Distant/small miss** + `Sedan` bleed |
| **`Sedan`** | 53 | 14 | **0.7358** | 31 (`58.5%`) | 0.4151 | **54.84%** (`16->Hatchback`) | Bidirectional `Hatchback` ambiguity |
| **`Truck`** | 44 | 12 | **0.7273** | 28 (`63.6%`) | 0.3636 | **57.14%** (`12->LCV`) | **`LCV` size boundary drift** |
| **`MUV`** | 62 | 19 | **0.6935** | 52 (`83.9%`) | 0.1613 | **63.46%** (`11->Hatch`, `7->tempo`) | Best loc (`83.9%`), **high label swap** |
| **`bicycle`** | 29 | 9 | **0.6897** | 14 (`48.3%`) | 0.5172 | 35.71% (`5->Two-wheeler`) | Tiny size + `Two-wheeler` bleed |
| **`Two-wheeler`** | 349 | 168 | 0.5186 | 172 (`49.3%`) | 0.5072 | **2.33%** | Best classifier (`97.7%`), small misses |
| **`Three-wheeler`** | 312 | 149 | 0.5224 | 167 (`53.5%`) | 0.4647 | 10.78% (`7->2W`, `6->Truck`) | Dense queue bleed + cargo `Truck` swap |
| **`Bus`** | 30 | 17 | **0.4333** | 23 (`76.7%`) | 0.2333 | 26.09% (`4->LCV`, `1->tempo`) | Strongest overall class (`56.7%` R) |
| **`tempo-traveller`** / **`Others`** | **0 / 0** | N/A | N/A | N/A | N/A | N/A (`9` spurious FPs) | Excluded from AP (`0` GT support) |

---

## 3. Most Frequently Confused Classes (`188` Off-Diagonal Localized Swaps on `657` Hits)

- **`Hatchback <-> Sedan` (`33` swaps: `17` + `16`):** `51.6%` of localized `Sedan`s were called `Hatchback` (`avg_conf=0.45`), and `18.9%` of localized `Hatchback`s were called `Sedan` (`avg_conf=0.53`).
- **`Van` Collapse (`21/22` localized mislabeled):** `15` Mumbai Omni/Eeco `Van`s (`68.2%`) labeled `Hatchback` ([cls_07](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/class_confusion_examples/cls_07_V3_F0035_A012_Van_to_Hatchback_V3.png)), `6` labeled `MUV`.
- **`Truck <-> LCV` (`13` swaps: `12` `Truck -> LCV` + `1` `LCV -> Truck`):** `42.9%` of localized trucks down-classified to `LCV` (`avg_conf=0.55`).
- **`Sedan <-> SUV` (`11`: `10 SUV->Sedan`, `1 Sedan->SUV`) & `MUV <-> SUV` (`9`: `5+4`):** Compact SUVs/MUVs fold into `Sedan`/`Hatchback` (`19/27` localized SUVs).
- **`MUV -> tempo-traveller` (`7`) + `Bus -> tempo-traveller` (`1`) `[ZERO-SUPPORT CLASS]`:** `9` total FPs emitted on `tempo-traveller` despite `0` GT instances — and in `5` sampled `V3` frames, the true `MUV` hypothesis was **actively suppressed by `agnostic_nms=True`!**
- **`LCV -> Three-wheeler` (`8`, `30.8%` of localized LCVs)** & **`Three-wheeler -> Two-wheeler/Truck` (`7` + `6`)**: Covered cargo autos look like mini-trucks from behind (`avg_conf=0.65`), while compact three-wheel goods carriers (`LCV`) pull `Three-wheeler`.
- **`bicycle -> Two-wheeler` (`5/14`, `35.7%`)** & **`Mini-bus -> Bus` (`5/5`, `[LOW SUPPORT n=8]`, `avg_conf=0.9294`)**.
- **Agnostic NMS Suppression (`33` exact hits lost):** Class-agnostic NMS (`iou=0.60`) deleted `33` valid exact predictions hidden directly beneath higher-scoring sibling labels (e.g., `Van`, `MUV`, `Sedan`, `SUV`).

---

## 4. Main False-Positive Sources & Negative-Frame Audit (`789` Countable FPs = `17.93 FP/frame`)

From [stage3_false_positive_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_false_positive_analysis.json):
1. **Localization Drift (`406` = `51.46%`):** Over half of all FPs overlap genuine vehicles weakly (`0.10 <= IoU < 0.50`) due to queue bleed (`V3`, `V1`) and box inflation (`V4`).
2. **Wrong-Class Detections (`187` = `23.70%`):** Counterpart of localized class swaps.
3. **Duplicates (`93` = `11.79%`):** Multi-label cross-class residuals (`0.45..0.60`), plus stacked commercial boxes evading `D4`'s `0.04` confidence-delta threshold (e.g., triple `Truck` `0.863/0.858/0.852` in `V4_F0020`, `4`-stack `MUV` in `V2_F0290`).
4. **Static Background (`45` = `5.70%`) & `Unknown` (`32` = `4.06%`):** **`27` stationary cross-frame hotspots** (repeating lampposts, signs, barrier edges across `V1`, `V3`, `V4`) plus frame-edge slivers (`V7_F0080` `[630.6, 0.0, 768.0, 4.2]`) and portrait margin `LCV` phantom (`V4_F0020` `[0.0, 611.6, 184.5, 960.0]`).
5. **Non-Vehicle Confounders (`26` = `3.30%`):** `11` single `Pedestrian` + `10` `Pedestrian group` (almost all `Two-wheeler`, led by `V1_CF001` sidewalk in all 8 `V1` frames because UVH-26 has no `person` class) + `5` `Roadside fixture` (`V3_CF002` `Three-wheeler` `conf=0.11..0.64`) + `0` `Handcart`.
6. **Negative Frame `V7_overhead_sparse_road__F0140` Audit:** **`0` false positives emitted across all tested confidence thresholds (`0.05, 0.10, 0.15, 0.25`)** ([fp_12](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/fp_examples/fp_12_V7_overhead_sparse_road__F0140_negative_frame_0_fps.png)).

---

## 5. Most Difficult Video Conditions, Resolution Scaling, Distance & Occlusion

From [stage3_difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_difficulty_analysis.json):

- **Hardest Videos by Metric:**
  - *Worst Dense Urban Throughput & Highest FP Load:* **`V1_urban_gantry`** (`378` GT: `F1=0.2237`, `34.12` FP/frame, `geom_recall=0.3386`) due to distant upper-flyover lanes, gantry beam bisection, and sidewalk pedestrians.
  - *Worst Viewpoint Classification Collapse:* **`V6_indian_street_closeup`** (`19` GT: `geom_recall=0.8947`, `exact_recall=0.1579`, `F1=0.1111`) and **`V7_overhead_sparse_road`** (`4` GT: `geom_recall=0.75`, `IoU=0.8782`, `exact_recall=0.0`) — camera pitch severely breaks fine classification despite strong localization.
  - *Lowest Precision / Box Tightness in Portrait Mode:* **`V4_portrait_highway`** (`213` GT: `mean IoU=0.6338`, `F1=0.3098`, `26.33` FP/frame). Portrait `540×960` inputs (`geom_recall=0.4858`, `IoU=0.6612`) underperform landscape `960×540` (`geom_recall=0.5238`, `IoU=0.6981`).
- **Small-Object & Resolution Cliff (`640×640` Letterbox Bottleneck):**
  - Static letterboxing scales both `960×540` and `540×960` by `0.667×` (`640×360` or `360×640`). A `20×20` px car drops to `13.3×13.3` px (`~1.6` stride-8 P3 grid cells), contributing to **`73` FNs with letterbox min-dimension `< 12 px`**.
  - Across `1,285` GTs, `log10(bbox_area)` shows the strongest observed correlation with localization IoU (**Spearman `r = +0.5008`**) and geometric hit (**`r = +0.4429`**):
    - `< 400 px²` (`n=70`): `0.1143` geom / `0.1000` exact recall
    - `400–1024 px²` (`n=227`): `0.2731` geom / `0.1894` exact
    - `1024–2500 px²` (`n=361`): `0.3961` geom / `0.2936` exact
    - `2500–6400 px²` (`n=347`): `0.6110` geom / `0.4409` exact
    - `>= 15000 px²` (`n=85`): `0.9176` geom / `0.5412` exact
- **Occlusion & Simpson's Paradox Warning on Truncation:**
  - Geometric recall drops monotonically (`r = -0.2274`): **`0.6211` (`none`, `n=615`) -> `0.4349` (`partial`, `n=591`) -> `0.2278` (`heavy`, `n=79`)**. Even foreground `V5_F0065_A007` (`12,312 px²`, tagged `occ=none`) failed because a foreground pedestrian stood directly in front of the auto's lower cab.
  - *Correlation vs Causation Check (`Truncation`):* Unstratified `truncated=True` shows *higher* recall (`0.6667` geom) than `non_truncated` (`0.4879`, Spearman `+0.1206`) strictly because truncated edges sit on large foreground vehicles; stratified within `near`, `truncated_near` (`0.5567` exact) is **worse** than `non_truncated_near` (`0.5847`).

---

## 6. Improvement Opportunities, Dataset Expansion & Roadmap Summary

Full hardware-scoped strategy evaluations (`A–L` on `13th Gen Intel i7-13620H` + `Intel UHD Graphics iGPU`, **`GPU.0` FP16 `24.32 ms` pure infer / `29.34 FPS` e2e**, no CUDA, shared with OCR) and collection plans are documented in:
- [stage3_model_improvement_research.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_model_improvement_research.md)
- [stage3_dataset_gap_analysis.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_dataset_gap_analysis.md)
- [stage3_recommendations.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_recommendations.md)

**Top Measured Action Plan:**
1. **Zero-Retrain Next Validation (Tier 1):** Hybrid intra-group NMS keeping top-2 class probabilities (`33` suppressed hits) + fix `D4`'s `0.04` score-tie bypass + geometric border filter + AC-power Pareto benchmark of `800×800` / `960×960` / 2-pass horizon crop tiling on `Intel UHD GPU.0`.
2. **Disjoint `V8+` Data Expansion (Tier 2):** Capture unseen videos covering `tempo-traveller` (`>=60`), `Mini-bus` (`>=60`), `Van/SUV/Sedan` (`>=120` each), explicit `person` hard-negatives (`>=250`), plus night/rain & multi-frame tracking GT — keeping the `44`-frame Stage 1 set permanently frozen as `test_holdout_v1`.
3. **Retraining & Architecture (Tier 3):** Explicit `person` negative class + Seesaw/Hierarchical `4-Coarse + 14-Fine` loss + `CIoU + NWD` loss (`0 ms` overhead) + CutOut/pedestrian-bisection & portrait-aspect augmentation + `YOLOv11-L -> YOLOv11-S` distillation, paired with track-keyframe class voting (`>=0.45` `mAP@50`, `>=0.65` coarse F1, `<=35 ms` `GPU.0` promotion gates).

---

## 7. Complete Stage 3 Deliverable Index

1. [stage3_execution_log.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_execution_log.md)
2. [stage3_error_analysis_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_error_analysis_report.md)
3. [stage3_false_negative_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_false_negative_analysis.json)
4. [stage3_false_positive_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_false_positive_analysis.json)
5. [stage3_class_confusion_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_class_confusion_analysis.json)
6. [stage3_difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_difficulty_analysis.json)
7. Visual Error Atlas ([atlas_index.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_visual_error_atlas/atlas_index.json)): `44` `all_frames/*.png`, `12` `fn_examples`, `12` `fp_examples`, `12` `class_confusion_examples`, `12` `localization_examples` spanning all `7` videos
8. [stage3_dataset_gap_analysis.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_dataset_gap_analysis.md)
9. [stage3_model_improvement_research.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_model_improvement_research.md)
10. [stage3_recommendations.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_recommendations.md)
11. [stage3_integrity_manifest.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_integrity_manifest.json)
