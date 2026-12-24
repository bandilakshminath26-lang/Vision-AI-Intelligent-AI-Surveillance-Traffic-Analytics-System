# VisionGuard AI — Phase 6, Stage 2: Detailed Error Analysis Report (`UVH-26` & `YOLO26n`)

## 1. Error Attribution Framework

This report analyzes where and why the primary candidate (**UVH-26**, `UVH-26-MV-YOLOv11-S`, baseline `conf=0.10, iou=0.60, agnostic_nms=True`) and the production reference (**YOLO26n**, `conf=0.25, iou=0.45, VEHICLE_CLASS_IDS={2,3,5,7}`) fail on the frozen Stage 1 dataset (`44` frames, `1,285` countable vehicles, `58` ignore regions, `97` confounders). Metrics come from [difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/difficulty_analysis.json), [confusion_matrix.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/confusion_matrix.json), and [stage2_error_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_error_analysis.json).

### Root-Cause Decomposition of UVH-26 Misses (`1,285` GT Vehicles at `conf=0.10, iou=0.60`)
- **`470` (`36.6%`) Exact-Class True Positives (`IoU >= 0.50`, exact label).**
- **`187` (`14.6%`) Localized-but-Misclassified Errors (`IoU >= 0.50` geometry match, wrong UVH-26 label):** `139` within the same coarse group (`Van -> Hatchback`, `Hatchback <-> Sedan`, `Truck -> LCV`, `Mini-bus -> Bus`), `48` cross-group (`LCV -> Three-wheeler`, `MUV -> tempo-traveller`, `Hatchback -> Three-wheeler`).
- **`260` (`20.2%`) Weak-Localization Near-Misses (`0.30 <= IoU < 0.50`):** Physically detected by UVH-26 yet rejected by the `IoU >= 0.50` gate due to boundary drift — simultaneously creating `FN` + unmatched `FP` penalties.
- **`120` (`9.3%`) Low-Confidence Candidate Misses (`IoU >= 0.50` raw box exists in `conf in [0.005, 0.10)`):** `23` `near`, `70` `mid`, `27` `distant`.
- **`248` (`19.3%`) Complete Structural/Resolution Misses (`IoU < 0.30` even at `conf=0.005`):** Concentrated in dense queues and tiny `<1024 px²` distant lanes.

---

## 2. Distance, Scale & Input Resolution Degradation

| Scale / Distance Bin (`px²`) | GT Count | UVH-26 Exact Rec | UVH-26 Coarse Rec | UVH-26 Geom Rec (`Mean IoU`) | YOLO26n Coarse Rec | YOLO26n Geom Rec (`Mean IoU`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`near` (`>= 6400`)** | 280 | **0.5750** | **0.7679** | **0.8286** (`0.7430`) | 0.3857 | 0.6464 (`0.7553`) |
| **`mid` (`1024–6400`)** | 708 | **0.3658** | **0.4675** | **0.5014** (`0.6597`) | 0.1314 | 0.1667 (`0.6710`) |
| **`distant` (`< 1024`)** | 297 | **0.1684** | **0.2121** | **0.2357** (`0.6363`) | 0.0303 | 0.0303 (`0.5798`) |
| *Sub-bin `< 400 px²`* | 70 | 0.1000 | — | 0.1143 | — | — |
| *Sub-bin `400–1024 px²`* | 227 | 0.1894 | — | 0.2731 | — | — |

- **Evidence (`visual_01`, `vis_01`):** Static `640×640` letterboxing downscales `960×540` landscape images to `640×360` (`0.667×`) and `540×960` portrait frames (`V4`, `V5`) to `360×640`. A distant `24×24 px` vehicle becomes `16×16 px` (`<= 2` stride-8 P3 grid cells), cutting UVH-26 distant recall to `16.8%` exact (`11.4%` below `400 px²`) and causing matched distant boxes to shrink (`median pred/gt area ratio = 0.8294`).
- **YOLO26n Comparison:** Production `YOLO26n` virtually goes blind below `6400 px²`, catching only **`3.03%`** (`9/297`) of distant vehicles and **`16.67%`** of mid-distance vehicles (`visual` gaps confirmed in [vis_01_V1_urban_gantry_F0240_gt_vs_uvh26_vs_yolo26n.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/vis_01_V1_urban_gantry_F0240_gt_vs_uvh26_vs_yolo26n.png) and [vis_04_V5_portrait_dense_market_F0145_gt_vs_uvh26_vs_yolo26n.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/vis_04_V5_portrait_dense_market_F0145_gt_vs_uvh26_vs_yolo26n.png)).

---

## 3. Occlusion, Truncation & Ambiguity Effects

| Condition Subset | GT Count | UVH-26 Exact Rec | UVH-26 Coarse Rec | UVH-26 Geom Rec (`IoU`) | YOLO26n Coarse Rec | YOLO26n Geom Rec (`IoU`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Occlusion: `none`** | 615 | **0.4472** | **0.5756** | **0.6211** (`0.6944`) | 0.2276 | 0.3382 (`0.7195`) |
| **Occlusion: `partial`** | 591 | **0.3029** | **0.4027** | **0.4349** (`0.6775`) | 0.1083 | 0.1591 (`0.7131`) |
| **Occlusion: `heavy`** | 79 | **0.2025** | **0.2152** | **0.2278** (`0.6515`) | 0.0759 | 0.0759 (`0.7364`) |
| **Truncated: `true`** | 168 | **0.4762** | **0.5774** | **0.6667** (`0.7460`) | 0.2262 | 0.4524 (`0.8209`) |
| **Truncated: `false`** | 1,117 | **0.3491** | **0.4584** | **0.4879** (`0.6744`) | 0.1540 | 0.2077 (`0.6841`) |
| **`ambiguous=true`** | 304 | **0.1480** | **0.3684** | **0.3947** (`0.6641`) | 0.1809 | 0.1974 (`0.7099`) |
| **`ambiguous=false`** | 981 | **0.4332** | **0.5066** | **0.5474** (`0.6917`) | 0.1580 | 0.2528 (`0.7198`) |

- **Occlusion Impact (`visual_03`):** Moving from `none` to `heavy` cuts UVH-26 geometric recall from `62.1%` to `22.8%`. Overhead beams (`V1` gantry) bisect riders/vehicles vertically, and stacked intersection queues (`V3`, `V5`) suppress trailing bikes behind auto-rickshaws.
- **Ambiguity Decomposition:** On `304` `ambiguous=True` instances, exact primary recall drops to `0.1480` (vs `0.4332` non-ambiguous), yet granting annotator `candidate_classes` doubles recall to `0.3026` (`coarse = 0.3684`). Almost two-thirds of localized ambiguity hits represent genuine borderline body types (`Mini-bus` vs `Bus`, `MUV` vs `SUV`, distant `Hatchback` vs `Sedan`).
- **Truncation Behavior (`visual_04`):** Large truncated cars/trucks raise average truncated recall, but narrow edge motorcycles and sliced taxi cabs fail at border margins, and matched UVH-26 truncated boxes average `9.1%` oversized (`pred/gt area ratio = 1.0911` vs `1.0030` non-truncated).

---

## 4. Box Localization Drift, Duplicate Predictions & `D4` Failure Analysis

1. **High-IoU Localization Cliff (`chart_04`, `visual_07`, `visual_09`):**
   - UVH-26 class-agnostic F1 drops from **`0.5165` (`IoU >= 0.50`)** to **`0.3702` (`IoU >= 0.60`)**, **`0.2300` (`IoU >= 0.70`)**, and **`0.1777` (`IoU >= 0.75`)** (`yolo26n` achieves higher tail `AP@85..95` on its confident foreground matches!).
   - Visual inspection ([visual_07_low_iou_localization.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/visual_07_low_iou_localization.png)) shows queue bleed: bounding boxes shift `15–30%` onto neighboring autos/scooters in `V3` and `V1`.
2. **Duplicate Boxes & Class-Aware vs Agnostic NMS (`visual_02`, `vis_02`, `visual_09`):**
   - **`agnostic_nms=False`** generates `1,453` predictions (`224` cross-class overlapping pairs at `IoU >= 0.60`). `agnostic_nms=True` cuts predictions to `1,265` (`-188` FPs) while accidentally deleting `33` true-label boxes (`503 -> 470` TP, dropping `mAP@50` from `0.2200 -> 0.1865`).
   - Even with `agnostic_nms=True`, **`31` GT objects** retain `>=2` overlapping predictions (`IoU >= 0.45`), and **`319` (`53.0%`) of UVH-26's `602` unmatched FPs** overlap an already-annotated GT object at `IoU >= 0.30`.
   - **Exposed `D4_Spatial` Bug (`V4_F0020`, `V2_F0290`):** In [vis_02_V2_highway_street_F0290_gt_vs_uvh26_vs_yolo26n.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/vis_02_V2_highway_street_F0290_gt_vs_uvh26_vs_yolo26n.png), UVH-26 emits `4` stacked duplicate commercial labels (`Bus 0.22, Bus 0.16, LCV 0.52, Truck 0.22`) on a single foreground `MUV`, whereas YOLO26n emits 1 box. In [visual_09_portrait_dense_market_audit.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/visual_09_portrait_dense_market_audit.png) (`V4_F0020`), UVH-26 emits triple `Truck` duplicates at **`conf=0.863, 0.858, 0.852`** — all within `0.011 < 0.04`, evading Phase 5 `D4`'s `conf_delta >= 0.04` threshold!

---

## 5. Cross-Model Taxonomy Confusion (`visual_05`, `chart_03`, `vis_03`)

- **UVH-26 Fine-Grained Collisions (`137` within-group, `51` cross-group errors on `657` localized GTs):**
  - `Van` collapses almost completely (`1/31` correct; `15` predicted `Hatchback` — notably Mumbai black/yellow Maruti Omni/Eeco taxis — and `6` `MUV`).
  - `Hatchback <-> Sedan` (`17` and `16`), `Truck -> LCV` (`12`), `MUV -> Hatchback` (`11`), `SUV -> Sedan/Hatchback` (`10`/`9`), `LCV -> Three-wheeler` (`8`), `MUV -> tempo-traveller` (`7` spurious labels on absent class!), `Three-wheeler -> Two-wheeler/Truck` (`7`/`6`), `Hatchback -> Three-wheeler` (`6`), `bicycle -> Two-wheeler` (`5`), `Mini-bus -> Bus` (`5`).
  - Close-up `V6` (`17/19` geom TP, `3/19` exact TP = `82%` label failure) and overhead `V7` (`3/4` geom TP, `0/4` exact) demonstrate extreme sensitivity of UVH-26's fine subtype classifier to non-standard camera elevation.
- **YOLO26n Structural Taxonomy Failure (`312` Three-wheelers + `349` Two-wheelers):**
  - On `312` GT `Three-wheeler`s, YOLO26n predicts **`79` as `car` (`25.3%`)**, **`8` as `truck` (`2.6%`)**, and **misses `225` (`72.1%`)** ([vis_03_V3_dense_auto_junction_F0260_gt_vs_uvh26_vs_yolo26n.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/vis_03_V3_dense_auto_junction_F0260_gt_vs_uvh26_vs_yolo26n.png)).
  - On `349` GT `Two-wheeler`s, YOLO26n catches only **`27` (`7.7%`)**; on `29` GT `bicycle`s, **`0/29` (`0%`)**!

---

## 6. Confounders, Ignore Regions & Negative Frame (`visual_06`, `vis_05`)

- **Confounder False Positives (`97` annotated confounders):**
  - **UVH-26:** `27` baseline vehicle FPs overlapped confounders at `conf=0.10` (`21` `Two-wheeler` over `11` pedestrians + `11` pedestrian groups mainly along `V1`'s left sidewalk; `6` `Three-wheeler` dominated by `V3` junction sign/fixture `CF002`; drops to `14` at `conf=0.25`). Root cause: UVH-26 lacks a `person` background class to absorb upright pedestrians cleanly.
  - **YOLO26n (`conf=0.25`):** **`0` vehicle FPs on confounders** (its `person` head fires **`39` explicit `person` detections** over those pedestrians, protecting vehicle outputs; lowering YOLO26n to `conf=0.10` leaks `8` vehicle FPs on pedestrians).
- **Ignore Regions (`58` regions):** Excluded `6` unmatched UVH-26 FPs (`IoA >= 0.50`) and `0` YOLO26n FPs cleanly per `annotation_guidelines.md` Section 7 without affecting countable GT misses.
- **Negative Frame (`V7_overhead_sparse_road__F0140`, `0` GT):** Both UVH-26 and YOLO26n emitted **`0` FPs across all tested thresholds (`0.05..0.50`)** ([vis_05_V7_negative_F0140_gt_vs_uvh26_vs_yolo26n.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/vis_05_V7_negative_F0140_gt_vs_uvh26_vs_yolo26n.png)).
