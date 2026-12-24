# VisionGuard AI — Phase 6, Stage 6: Detection Accuracy Investigation & Error Analysis

> **Governance Notice:** Production `src/` continues to run the verified baseline `YOLO26n` (`yolo26n_640_openvino_model`) detector (`conf=0.25, iou=0.45`). Per Phase 6 Stage 6 authorization rules, **no production detector weight replacement (`UVH-26`), `src/` detector swap, or unapproved retraining was performed in Stage 6.** All findings below synthesize independently verified measurements on the frozen Stage 1 ground-truth dataset ([phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json): `44` frames, `1,285` countable vehicle instances, `58` ignore regions, `97` non-vehicle confounders) from Stage 2, Stage 3, and Stage 4 artifacts.

---

## 1. Side-by-Side Quantitative Comparison (`YOLO26n Production` vs `UVH-26 Baseline` vs `EXP-COMB1 + E3`)

From [stage2_baseline_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_baseline_metrics.json) and [experiment_comparison_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/experiment_comparison_report.md):

| Configuration / Detector | Scope (`n=1,285`) | Precision | Recall | F1 | `mAP@50` | `mAP@75` | `mAP@50:95` | Distant Exact / Geom Recall (`n=297`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Production `YOLO26n`** (`conf=0.25, iou=0.45`, `{2,3,5,7}`) | Coarse 4-Group | 0.4817 | 0.1634 | **0.2440** | 0.1672 | 0.0285 | 0.0570 | 0.0303 / 0.0303 |
| **Production `YOLO26n`** (matched `0.10/0.60`, `+bicycle`) | Coarse 4-Group | 0.3471 | 0.2163 | 0.2665 | 0.1812 | — | — | — |
| **Production `YOLO26n`** (`conf=0.25`, `{2,3,5,7}`) | Class-Agnostic Loc | **0.7064** | 0.2397 | 0.3579 | 0.3196 | 0.0617 | 0.1118 | 0.0303 |
| **`UVH-26` Baseline** (`640x640`, `conf=0.10`, agn NMS) | Exact 14-Class (12 supp) | 0.3733 | 0.3658 | 0.3695 | 0.1865 | 0.0342 | 0.0640 | 0.1684 / 0.2357 |
| **`UVH-26` Baseline** (`640x640`, `conf=0.10`, agn NMS) | Coarse 4-Group | 0.4837 | 0.4739 | 0.4788 | 0.3556 | 0.0510 | 0.1107 | 0.2121 / 0.2357 |
| **`UVH-26` Baseline** (`640x640`, `conf=0.10`, agn NMS) | Class-Agnostic Loc | 0.5218 | 0.5113 | 0.5165 | 0.3919 | **0.0709** | 0.1202 | 0.2357 |
| **`UVH-26` Single-Pass `EXP-COMB1`** (`Dual-Aspect + D4Fix + Sliver`) | Exact 14-Class | 0.3713 | **0.3829** | 0.3770 | **0.2114** | 0.0303 | **0.0725** | 0.1886 / **0.2727** |
| **`UVH-26` Combined Tracked `EXP-COMB1 + E3`** | Exact Tracked (`conf>=0.10`) | 0.4122 | 0.3728 | **0.3915** | 0.1943* | 0.0251* | 0.0641* | **0.1953** / 0.2626 |

*\*Note:* Tracked `E3` filters active outputs at `conf >= 0.10` (`40` dup FPs -> `16`), whereas single-frame `mAP` rows evaluate full ranked curves down to `conf=0.01`.

---

## 2. Detailed Root-Cause Investigation (All 8 Questions)

### 2.1 Why Production `YOLO26n` Misses Three-Wheelers, Bicycles, and Distant Traffic
- **Evidence:** [stage2_evaluation_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_evaluation_report.md), [error_analysis_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/error_analysis_report.md), [object_detector.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_detector.py).
- **Root Causes:**
  1. **COCO-80 Taxonomy Mismatch (`VEHICLE_CLASS_IDS = {2: car, 3: motorcycle, 5: bus, 7: truck}`):** COCO has **no three-wheeler / auto-rickshaw class**, so across `312` GT `Three-wheeler`s `YOLO26n` misclassifies **`79` (`25.3%`) as `car`**, **`8` (`2.6%`) as `truck`**, and misses **`225` (`72.1%`)** outright.
  2. **Bicycle Exclusion (`class_id == 1`):** `YOLO26n` produced **`0 / 29` (`0%`)** matches on `bicycle` in production `{2,3,5,7}` mode, while Stage 2 showed low confidence even when `{1: bicycle}` is enabled in matched `0.10` sweeps.
  3. **Extreme Small-Object & Two-Wheeler Loss at `640` + `conf=0.25`:** Production `YOLO26n` captures only **`27 / 349` (`7.7%`)** of Indian two-wheelers (`6.78x` fewer than UVH-26's `183`) and **`9 / 297` (`3.03%`)** of distant vehicles (`< 1024 px²`), emission count totaling `436` detections vs `1,265` for UVH-26 across `44` dense frames. Even at `conf=0.10` (`+bicycle`), coarse F1 reaches only `0.2665` (`R=0.2163`).

### 2.2 Why `UVH-26` Confuses Pedestrians and Fixtures with Vehicles
- **Evidence:** [stage3_false_positive_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_false_positive_analysis.json), [stage3_error_analysis_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_error_analysis_report.md) (Sec 4).
- **Root Causes:**
  1. **Missing `person` / Negative Class in UVH-26 14-Class Head:** `UVH-26` was trained exclusively on 14 vehicle categories without a `person` / pedestrian negative class. Standing pedestrians share strong vertical stroke and wheel-adjacent aspect cues with riders, triggering **`21` Pedestrian/Group confounder FPs (`11` single Pedestrian + `10` Pedestrian Group, mostly `Two-wheeler`, `27` total confounder hits at `IoU/IoA >= 0.30` in Stage 2)** — typified by recurring sidewalk pedestrian `V1_CF001` across all 8 `V1` frames (`conf=0.13..0.63`). By contrast, COCO-pretrained `YOLO26n` fires **`39` explicit `person` detections** over those pedestrians and emits **`0` vehicle FPs on confounders at `conf=0.25`**.
  2. **Roadside Fixtures & Static Hotspots:** `5` FPs triggered on roadside fixtures (dominated by electrical utility box / sign `V3_CF002` repeatedly classified as `Three-wheeler` `conf=0.11..0.64`) alongside `45` static background FPs across `27` cross-frame hotspots (lampposts, barrier edges) and border slivers removed by `EXP-A3-1`.

### 2.3 Why Distant Vehicle Recall Remains Limited (`< 1024 px²`)
- **Evidence:** [stage3_difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_difficulty_analysis.json), [experiment_comparison_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/experiment_comparison_report.md) (Groups B & C).
- **Root Causes:**
  1. **Downscaling Feature Collapse:** Standard `640x640` letterboxing scales `960x540` frames by `0.667x` (`640x360`, portrait `540x960 -> 360x640`), reducing a `20x20 px` distant vehicle to `13.3x13.3 px` (`~1.6` stride-8 P3 grid cells). Stage 3 identified **`73` FNs whose letterbox min-dimension dropped `< 12 px`**, and geometric recall falls monotonically to **`0.1143`** (`0.1000` exact) below `400 px²` (`Spearman r = +0.5008` with `log10(bbox_area)`).
  2. **Backbone Capacity & Scale Proof:** Dual-Aspect (`960x544 / 544x960` in `EXP-COMB1 + E3`) lifted distant exact recall from `0.1684 -> 0.1953` (`0.2727` geom at single pass), and 5-pass full SAHI (`EXP-C3`) pushed `mAP@50` to `0.2380` (`distant exact=0.1953`), proving input resolution helps—but `EXP-C3` runs at `3.626 FPS` (`275.8 ms`) and still misses heavily merged distant horizon clusters without finer feature strides / `NWD` training.

### 2.4 Why `mAP@75` (`0.0342`) and High-IoU Localization Are Weak
- **Evidence:** [stage2_baseline_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_baseline_metrics.json), [stage3_error_analysis_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_error_analysis_report.md).
- **Root Causes:**
  1. **Localization Drift Error Pair (`233` FNs + `406` FPs):** Over **`51.46%` of all countable FPs (`406/789`)** and `28.59%` of FNs (`233/815`) sit in weak localization bands (`0.30..0.50`), with `IoU >= 0.75` true positives dropping to only `154 / 1,285` (`mAP@75 = 0.0342`, agnostic `0.0709`).
  2. **Queue Bleed & Box Inflation:** Dense Indian queues (`V3`, `V1`) cause `15–30%` box boundary shift onto adjacent scooters/autos; truncated boxes average `+9.1%` oversized (`area ratio = 1.0911`), while `544x960` portrait squeeze in `V4` drops mean matched IoU to `0.6338`. Higher resolution (`800x800` `EXP-COMB2`) nudged `mAP@75` (`0.0377`) & `mAP@50:95` (`0.0758`), showing sub-cell localization jitter requires training-time loss refinement (`CIoU + NWD`).

### 2.5 Why Heavy Occlusion Causes Misses
- **Evidence:** [stage2_per_class_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_per_class_metrics.json), [stage3_difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_difficulty_analysis.json).
- **Root Causes:**
  1. **Monotonic Occlusion Degradation (`Spearman r = -0.2274`):** UVH-26 geometric recall drops sharply: **`0.6211` (`none`, `n=615`) -> `0.4349` (`partial`, `n=591`) -> `0.2278` (`heavy`, `n=79`)**, accounting for `80` structural occlusion/truncation FNs (`39` heavy + `19` partial + `22` truncated) plus `94` dense-overlap FNs.
  2. **Gantry Bisection & Crowd Masks:** Overhead gantry girders (`V1`) bisect cab roofs horizontally (`fn_02`), while standing pedestrians/buyers in markets (`V5`) split visible vehicle silhouettes into un-fired fragments (e.g., foreground `V5_F0065_A007`, `12,312 px²` auto missed because a pedestrian stood in front of its lower cab). Only training-time CutOut / RandomErasing + temporal tracking recovery addresses persistent bisecting occlusion.

### 2.6 Why `Mini-bus`, `Van`, `SUV`, `Truck/LCV`, and `tempo-traveller` Struggle
- **Evidence:** [stage3_class_confusion_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_class_confusion_analysis.json), [stage3_dataset_gap_analysis.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_dataset_gap_analysis.md).
- **Root Causes (`187` Localized Label Swaps out of `657` Hits + `33` Agnostic-NMS Drops):**
  - **`Mini-bus` (`n=8`, Low Support):** `0/8` exact TP; `5/5` localized hits were confidently predicted as `Bus` (`avg_conf=0.9294`).
  - **`Van` (`n=31`, Marginal Support):** Extreme subtype collapse (`1/31` exact TP, `95.45%` localized error rate): Mumbai black/yellow Maruti Omni & Eeco cabs match at `IoU > 0.80` yet are classified **`15x` as `Hatchback`** (`cls_07`) and **`6x` as `MUV`**. Under `EXP-A1-3` Top-2 retention, `Van AP@50` jumped `0.0396 -> 0.3126`, proving the correct class sits at Rank-2 behind an uncalibrated subtype logit.
  - **`SUV` (`4/44` TP, `85.2%` localized error):** Folded heavily into `Sedan` (`10`), `Hatchback` (`9`), and `MUV` (`4`), though Dual-Aspect `EXP-COMB1` raised `SUV AP@50` from `0.0586 -> 0.2191` (`+274%`).
  - **`Truck <-> LCV` (`12 Truck->LCV`, `1 LCV->Truck`) & `LCV -> Three-wheeler` (`8`):** `42.9%` of localized heavy trucks down-labeled as `LCV` (`avg_conf=0.55`); Dual-Aspect lifted `Truck AP@50` `0.1133 -> 0.2838` (`+150%`).
  - **`tempo-traveller` (`0` GT in Stage 1):** Absent in held-out GT (`AP = N/A`), yet emits `9` spurious FPs (`7` on `MUV`, `1` on `Bus`), while `agnostic_nms=True` deleted valid underlying `MUV` boxes in `5` `V3` frames (recovered by `EXP-A1-4` `D4Fix` + `E3`).

### 2.7 Why `V6` (Close-Up) and `V7` (Overhead) Behave Differently
- **Evidence:** [stage3_difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_difficulty_analysis.json), [stage2_visual_qa_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_visual_qa_report.md).
- **Root Causes:**
  - **`V6_indian_street_closeup` (`19` GT across `4` frames):** Achieves very high physical localization recall (**`0.8947`**, `17/19` found), yet exact subtype classification collapses (**`0.1579` exact recall, `F1=0.1111`**) because extreme ground-level camera proximity distorts hood/trunk perspective cues between `Hatchback`, `Sedan`, `SUV`, `MUV`, and `Van`.
  - **`V7_overhead_sparse_road` (`4` GT vehicles + `V7_F0140` empty negative across `4` frames):** Strong geometric recall (**`0.75`, `mean IoU=0.8782`**), yet **`0/4` exact recall** under steep top-down roof pitch (`3/4` passenger cars shifted subtype). Critically, **`V7_F0140` produced `0` false positives across ALL tested confidence thresholds (`0.05..0.50`)** for both UVH-26 and YOLO26n — proving background FPs arise from urban clutter/pedestrians rather than bare asphalt instability.

---

## 3. Clear Separation: Production System vs Research Pipeline & Next Improvement Backlog

| Track | Current Status | Improvements Available Without Retraining (Validated in Stage 4/6) | Requires Group D Retraining on Unseen `V8+` Data |
| :--- | :--- | :--- | :--- |
| **Production Pipeline (`src/`)** | Runs `YOLO26n_640` (`conf=0.25`) + `best_416` plate det + `PP-OCRv4` on `INTEL_GPU` | Backend & OCR bug fixes completed cleanly in Stage 6 (concurrency, camera state, telemetry, warmup isolation, `strict_gpu`, stationary retry cap) | Replacing `YOLO26n` or lowering/tuning vehicle classes requires explicit Stage 7 integration approval |
| **Isolated UVH-26 Research (`EXP-COMB1 + E3`)** | Exact F1 `0.3915`, Coarse F1 `0.4773`, Precision `0.4122`, Dup FPs `16` (`-84%`), `90.3%` flicker cut (`GPU.0` FP16) | Dual-Aspect (`960x544 / 544x960`), Vectorized `D4Fix` + Sliver Filter, ByteTrack `E3` Top-2 `conf^2 * sqrt(area)` smoothing (vectorized in Stage 6 Sec 4) | 1. Explicit class `14='person'` hard-negative mining<br>2. `V8+` data (`Mini-bus`, `tempo-traveller`, `Van`, `SUV`, `V6/V7` pitch, night/rain)<br>3. `CIoU + NWD` loss (`AP@75` & distant `<1024px^2`)<br>4. Hierarchical 4-Coarse + 14-Fine Seesaw logits & `YOLOv11-L -> S` distill |
