# VisionGuard AI — Phase 6, Stage 3: Dataset Gap Analysis & Future Expansion Proposal

## 1. Current Frozen Evaluation Dataset Inventory (`phase6_detection_gt_v1`)

The frozen Stage 1 dataset (`v1.1`, revision `1.1.2`, [phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json)) establishes zero-circularity evaluation across **`44` frames, `1,285` countable vehicle instances, `58` ignore regions, and `97` non-vehicle confounders**. Because it serves strictly as an independent held-out benchmark, its exact class, viewpoint, and weather imbalances expose clear gaps that govern both what Stage 2/3 can reliably measure and what any future training/validation dataset expansion (`V8+`) must supply.

---

## 2. Quantitative Class-Support Imbalances

From [dataset_statistics_and_class_distribution.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/dataset_statistics_and_class_distribution.json) and [stage3_class_confusion_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_class_confusion_analysis.json):

| Taxonomy Class | GT Instances (`n`) | % of GT | Support Status | Stage 3 Observed Model Gap |
| :--- | :---: | :---: | :--- | :--- |
| `Two-wheeler` | 349 | 27.16% | Well-supported | High recall (`0.4814`), but triggers `213` FPs (`19` on pedestrians/groups) |
| `Three-wheeler` | 312 | 24.28% | Well-supported | Strongest AP (`0.3687`), yet absorbs LCV (`8`) & Kaali-Peeli cabs (`6`) |
| `Hatchback` | 242 | 18.83% | Well-supported | Heavy bidirectional collision with `Sedan` (`17`) and swallows `Van` (`15`) |
| `LCV` | 81 | 6.30% | Well-supported | `67.9%` localization miss rate; `8/26` localized LCVs mislabeled `Three-wheeler` |
| `MUV` | 62 | 4.82% | Well-supported | Highest geometric recall (`0.8387`) but `7` labeled spurious `tempo-traveller` |
| `Sedan` | 53 | 4.12% | Moderate | `51.6%` (`16/31`) localized Sedans predicted as `Hatchback` |
| `SUV` | 44 | 3.42% | Moderate | Only `4/44` (`9.09%`) exact recall; `19/27` localized swapped to `Sedan`/`Hatchback`/`MUV` |
| `Truck` | 44 | 3.42% | Moderate | `42.9%` (`12/28`) localized Trucks down-labeled to `LCV` |
| `Van` | 31 | 2.41% | Marginal | Extreme label collapse (`1/31` exact TP; `15` `Hatchback`, `6` `MUV` on `22` loc matches) |
| `Bus` | 30 | 2.33% | Moderate | Good coarse recall (`0.7667`), occasional `Bus -> LCV` (`4`) |
| `bicycle` | 29 | 2.26% | Moderate | `5/14` localized bicycles absorbed into motorized `Two-wheeler` |
| **`Mini-bus`** | **8** | **0.62%** | **`LOW SUPPORT` (`<15`)** | **`0/8` exact TP; `5/5` localized instances predicted as `Bus` (`conf ~ 0.93`)** |
| **`tempo-traveller`** | **0** | **0.00%** | **`ABSENT (N/A)`** | **Zero GT coverage; model still emits `9` spurious FPs (`7` on `MUV`)** |
| **`Others`** | **0** | **0.00%** | **`ABSENT (N/A)`** | **Zero GT coverage (`0` FPs emitted; includes auto-trailers, tractors, e-carts)** |

### Key Taxonomy Findings
1. **Zero-Support Classes Cannot Verify Recall/AP:** `tempo-traveller` (`0` GT) and `Others` (`0` GT) cannot be scored for precision/recall in the current 44-frame holdout, yet UVH-26 still hallucinates `tempo-traveller` over `MUV`s and a `Bus`.
2. **`Mini-bus` Sample Size Warning (`n=8`):** All `8` `Mini-bus` ground truths appear across a single recurring vehicle context in `V1_urban_gantry`, yielding zero independent generalization power and consistently losing `5/5` localized matches to `Bus`.
3. **Minority Commercial & Passenger Subtypes (`29–44` instances):** `Van`, `SUV`, `Truck`, `Bus`, and `bicycle` each have `<= 44` samples concentrated in 1–2 clips (e.g., Mumbai black-and-yellow Omni/Eeco `Van` taxis in `V3`), making per-class validation confidence intervals wide (`±10–15%`).

---

## 3. Scenario, Viewpoint & Environmental Coverage Gaps

From [stage3_difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_difficulty_analysis.json) (`by_video_source` & `scene_attributes`):

| Video Clip | Orientation (`W×H`) | Frames | GT Vehicles | Scene Condition | Critical Coverage / Failure Pattern |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `V1_urban_gantry` | `960×540` | 8 | 378 | Daytime multi-lane urban gantry | Heavy distant traffic (`<1024 px²`), gantry beam occlusion, left-sidewalk pedestrians |
| `V2_highway_street_60fps` | `960×540` | 8 | 89 | Daytime arterial highway | Multi-label truck/MUV duplicate stacks (`F0290`), truncated fast scooters |
| `V3_dense_auto_junction` | `960×540` | 8 | 373 | Daytime market/bridge junction | Dense auto/two-wheeler queue bleed, roadside fixture `CF002`, `Van` taxis |
| `V4_portrait_highway` | `540×960` | 6 | 213 | Daytime elevated bridge (portrait) | Extreme `360×640` horizontal squeeze (`IoU` drop to `0.6338`), triple `Truck` duplicates |
| `V5_portrait_dense_market` | `540×960` | 6 | 209 | Daytime congested market street (portrait) | Heavy pedestrian-vehicle intermingling (`handcarts`, standing buyers) |
| `V6_indian_street_closeup` | `960×540` | 4 | **19** | Daytime ground-level close-up | High loc recall (`89.5%`), severe subtype failure (`15.8%` exact recall, `3` TP / `16` FN) |
| `V7_overhead_sparse_road` | `960×540` | 4 | **4** | Daytime steep overhead sparse road | Includes empty negative `F0140` (`0` FP); steep overhead cars `0/4` exact (`IoU=0.88`) |

### Missing Operational Conditions (Measured Absence)
1. **Night & Low-Light Headlight Glare (`0` frames):** VisionGuard operates in mixed illumination (`Phase F2.3` low-light OCR tests already showed contrast degradation), yet zero held-out detection frames test nighttime sodium/LED streetlighting, blooming tail-lights, or unlit motorcycles/carts.
2. **Rain, Wet Road Reflections & Monsoon Wiper/Spray (`0` frames):** Water streaks, headlight specular glare on wet asphalt, and raincoats on two-wheelers are completely untested.
3. **Dawn / Dusk / Backlit Sun Glare & Tunnel Transitions (`0` frames):** High dynamic range silhouette failure modes remain unmeasured.
4. **Heavy Highway Freight, Tractors & Rural Construction Vehicles (`0` instances in `Others`):** Multi-trailer trucks, JCBs/tractors, e-rickshaws, and passenger `tempo-traveller`s (Force Traveller vans common on Indian highways) lack benchmark support.
5. **Confounder Underrepresentation (`Handcart = 6`, `Roadside fixture = 15`):** Stationary pushcarts and street vendor stalls occur densely in Indian streets (`V5`) and triggered frequent confusion in dense junctions (`V3_CF002`).

---

## 4. Non-Contamination & Future Split Hygiene Rules

To preserve scientific validity and prevent overfitting to evaluation benchmarks:

1. **Frozen Holdout Sanctity (`test_holdout_v1`):**
   - The **`44` Stage 1/2 frames** in `phase6_detection_gt_v1.json` **PLUS all `3,035` frames from videos `V1–V7`** (including the `10` Phase 5 frames) **MUST NEVER BE USED FOR TRAINING OR HYPERPARAMETER OVERFITTING**.
   - Even selecting other frames from `V1–V7` for training introduces temporal/background camera leakage (same background gantry, lighting, static shop signs, recurring vehicles).
2. **Strict Video-Level Splitting Rule (`train / val / test`):**
   - All future data must be collected from **brand-new, geographically disjoint cameras and videos (`V8+`)** and partitioned **strictly by `video_id` / camera location**, never by random frame shuffling.
   - Recommended split balance across `V8+`: **70% `train_v2`** (new cameras), **15% `val_v2`** (new held-out cameras for threshold tuning, calibration, NMS tuning, and early stopping), **15% `test_extended_v2`** (night/rain/rare-class evaluation complement) alongside untouched **`test_holdout_v1` (the `44` Stage 1 frames)**.

---

## 5. Prioritized Dataset Expansion Proposal (`Phase 6+ Collection Targets`)

| Priority | Target Collection Bucket (`V8+` Unseen Cameras) | Target Additional Frames | Target Annotated Instances | Primary Stage 3 Defect Targeted |
| :---: | :--- | :---: | :---: | :--- |
| **P0** | **`tempo-traveller` & `Mini-bus` Highway/Feeder Clips** (airport shuttles, Force Travellers, school/staff buses) | 40–60 frames across `>= 6` unseen videos | `>= 60` `Mini-bus`, `>= 60` `tempo-traveller` | Eliminates `0`-support `N/A` gap on `tempo-traveller` (`9` FPs) and low-support `Mini-bus` (`n=8`, `0/8` TP) |
| **P0** | **`Van` (Omni/Eeco/Bolero/Cargo), `SUV`, & `Sedan` Diversity Clips** (multi-angle white/silver/yellow cabs, overhead + eye-level) | 50–80 frames across `>= 8` unseen videos | `>= 120` each for `Van`, `SUV`, `Sedan` | Cures `95.5%` localized `Van` collapse and `Hatchback <-> Sedan <-> SUV` cross-bleed |
| **P0** | **Explicit Negative & Pedestrian/Fixture Crowd Clips** (annotated `person` / `bicycle` / `handcart` / sidewalk scenes) | 40–60 frames (incl. empty night/rain roads) | `>= 250` explicit `person` hard-negatives (`background=True` or auxiliary head) | Targets the `21` Pedestrian + `5` Roadside Fixture FPs where UVH-26 fires `Two-wheeler` / `Three-wheeler` |
| **P1** | **Nighttime Urban & Highway Traffic** (headlight glare, dim LED/sodium streets, wet-asphalt reflection) | 40–60 frames across `>= 6` unseen night videos | `>= 600` mixed vehicles | Closes complete zero-coverage gap in night/low-light VisionGuard deployments |
| **P1** | **Monsoon Rain / Hazy Fog / Backlit Glare Traffic** (rain-streaked windshields, wet road specular reflections) | 30–50 frames across `>= 5` unseen clips | `>= 400` mixed vehicles | Validates robustness outside Stage 1's 100% clear-daytime sample |
| **P1** | **Steep Overhead Bridge (`V7`-style) & Ground-Level Close-up (`V6`-style) Cameras** + `Others` (e-carts, tractors, trailers) | 30–50 frames across `>= 5` unseen viewpoints | `>= 150` steep/closeup + `>= 40` `Others` | Fixes severe camera-elevation domain shift seen in `V6` (`15.8%` exact recall) and `V7` (`0/4` exact) |
| **P2** | **Hard Occlusion & Dense Expressways** (toll plazas, bus bays, market intersections with gantry/tree occlusion) | 40–60 frames (`>= 5` portrait + `>= 5` landscape) | `>= 800` distant/partial/heavy cases | Provides training/validation balance across portrait `9:16` vs landscape `16:9` aspect ratios |

### Annotation Protocol Alignment
All new expansion sets (`V8+`) must adhere verbatim to [annotation_guidelines.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/annotation_guidelines.md) (`v1.1` — zero detector-bootstrapped coordinates, exact tightness without mirror inflation, separate `ignore_regions` & `non_vehicle_confounders`, explicit Mumbai `Kaali-Peeli` rules separating compact cabs from `Van`s and `MUV`s) and pass multi-pass independent QA before any `val_v2` / `test_extended_v2` freeze.
