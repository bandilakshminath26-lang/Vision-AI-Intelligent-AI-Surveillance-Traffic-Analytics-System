# VisionGuard AI — Phase 6 Stage 2: Visual QA & Error Diagnosis Report

## 1. Visual QA Scope & Inspection Artifacts

Nine diagnostic visualization overlays were generated under [visualizations/](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_qa_manifest.json) from frozen Stage 1 independent ground truth ([phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json)) and baseline UVH-26 OpenVINO FP16 `GPU.0` (`conf=0.10, iou=0.60, agnostic_nms=True`) predictions ([baseline_uvh26_ov_fp16_gpu_conf010_iou060.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/predictions/baseline_uvh26_ov_fp16_gpu_conf010_iou060.json)), and every generated panel was directly inspected at pixel level.

Color legend across overlays:
- **Green solid:** Exact True Positive (`GT class == Pred class`, `IoU >= 0.50`).
- **Orange solid:** Localized Class Error (`IoU >= 0.50` physical match, wrong UVH-26 label).
- **Red dashed:** False Negative (missed countable GT vehicle).
- **Magenta solid:** Genuine False Positive (or redundant shifted duplicate).
- **Cyan solid/dashed:** Non-vehicle confounder box or FP triggered over a labeled confounder.
- **Gray:** Ignore region or FP suppressed inside an ignore region (`IoA >= 0.50`).

---

## 2. Visual Findings Across All Error Categories

### 2.1 Small, Distant & Occluded Traffic Misses (`Visual 1` & `Visual 3`)
- **Artifact:** [visual_01_worst_distant_small_miss.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_01_worst_distant_small_miss.png) / [visual_03_occlusion_failures.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_03_occlusion_failures.png) (`V1_urban_gantry__F0240`, `76` GT objects).
- **Visual Observations:**
  - UVH-26 detects foreground vehicles cleanly (green TPs on the foreground white sedan, Kaali-Peeli taxi, scooters, left-lane auto-rickshaw, and mid-lane sedan), achieving `75%` exact recall on `near` (`>=6400 px²`) objects in this frame.
  - Above `y ≈ 230` (mid-to-far elevated flyover lanes), dozens of tightly packed `Hatchback`, `LCV`, and `Two-wheeler` instances (`area < 1024 px²` and `< 400 px²`) disappear under static `640×640` letterbox downscaling (`960×540 -> 640×360` effective area, cutting sub-20px cars below ~13px feature stride!). Notice the distant red dashed wall (`FN:Hatchback(D,P)`, `FN:LCV(D,P)`).
  - Structural foreground occlusion from the yellow overhead gantry beam (`y ~ 280–340`) splits or hides mid-distance vehicles (`FN:LCV(M,P)` behind the beam, `FN:Truck(N,P)` behind right-side BEST buses) and generates a large spurious low-confidence magenta hallucination (`FP:Truck 0.10`) spanning across multiple upper-right lanes and roof structures.

### 2.2 Class-Aware vs Class-Agnostic Dense NMS (`Visual 2`)
- **Artifact:** [visual_02_dense_traffic_and_duplicates.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_02_dense_traffic_and_duplicates.png) (`V1_urban_gantry__F0240`, Left `agnostic_nms=False` `51` preds vs Right `agnostic_nms=True` `42` preds).
- **Visual Observations:**
  - Without class-agnostic NMS (Left panel), UVH-26 emits redundant cross-class hypothesis boxes on single vehicles — e.g., both a `Hatchback` box and a duplicate `FP:Three-wheeler 0.12` on the bottom-left Kaali-Peeli cab, plus an extra `FP:Sedan 0.20` on the bottom-left maroon car.
  - Enabling `agnostic_nms=True` (Right panel) cleanly drops `9` redundant FPs on this frame (`23 -> 14` FPs) and `188` across the dataset (`1453 -> 1265` preds) while preserving exact `TP=21`, though dataset-wide `agnostic_nms=True` also suppresses some true minority-class labels (`503 -> 470` exact TP across all 44 frames when overlapping a higher-scoring wrong-class hypothesis).

### 2.3 Truncated Boundary Vehicles (`Visual 4`)
- **Artifact:** [visual_04_truncated_edge_clipping.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_04_truncated_edge_clipping.png).
- **Visual Observations:**
  - Dataset-wide `truncated` objects actually show *higher* average recall (`0.4762` exact, `0.6667` geom) than interior vehicles (`0.3491` exact) because truncated vehicles sit in large foreground regions.
  - However, partially visible edge crops—especially narrow vertical two-wheelers at left/right margins (`V1_F0030`, `V1_F0120`, `V1_F0300`, `V1_F0600`, `V2_F0725`), half-cut taxis behind the gantry girder (`V1_F0500`), and heavy truck rears/sides sliced at frame edges (`V1_F0240`, `V2_F0725`)—fail to fire above `conf=0.10`. When matched, truncated predictions average slightly oversized boxes (`mean pred/gt area ratio = 1.0911` vs `1.0030` non-truncated).

### 2.4 Fine-Grained Class Confusion Hotspots (`Visual 5`)
- **Artifact:** [visual_05_class_confusion_hotspots.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_05_class_confusion_hotspots.png).
- **Visual Observations:**
  - **Passenger Subtype Collisions:** Hyundai i10 (`V1_F0030`, `conf=0.85`) and Maruti WagonR tallboy (`V1_F0120`, `conf=0.44`) are predicted `Sedan` while GT is `Hatchback`; conversely compact sedans (`V1_F0030`, `V1_F0240`) are labeled `Hatchback`.
  - **`Van` Collapse into `Hatchback` / `MUV`:** Both `V3_F0035` and `V3_F0195` black-and-yellow Maruti Omni/Eeco taxis (canonical `Van`) are cleanly localized (`IoU=0.84, 0.85`) yet confidently misclassified as `Hatchback` (`conf=0.52, 0.65`). Dataset-wide, only `1/31` (`3.2%`) `Van` instances were classified correctly.
  - **Commercial Scale Confusion:** Cement mixer (`V1_F0030`) and multi-axle highway truck (`V2_F0030`) are misclassified as `LCV` (`conf=0.39, 0.31`), mirroring dataset-wide `Truck -> LCV` (`12`) and `LCV -> Three-wheeler` (`8`) errors.

### 2.5 Non-Vehicle Confounder False Positives (`Visual 6`)
- **Artifact:** [visual_06_confounder_fps.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_06_confounder_fps.png).
- **Visual Observations:**
  - **Standing Pedestrians Mistaken for `Two-wheeler`:** All 8 frames of `V1_urban_gantry` show the exact same left-sidewalk pedestrian / pedestrian cluster (`V1_F*_CF001`) firing recurring `Two-wheeler` FPs (`conf=0.13..0.63`, `IoU=0.38..0.73`), accounting for the bulk of the `19` confounder-triggered `Two-wheeler` FPs across the dataset (plus walking pedestrians in `V4`, `V3`).
  - **Roadside Sign/Electrical Box Confounder:** In `V3_dense_auto_junction`, roadside sign/utility fixture `CF002` (with background auto color behind it) repeatedly triggers `Three-wheeler` FPs (`conf=0.11..0.64`) across 5 frames.

### 2.6 Loose Boundary Localization (`Visual 7`) & Portrait/Large-Box Duplicates (`Visual 9`)
- **Artifacts:** [visual_07_low_iou_localization.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_07_low_iou_localization.png) & [visual_09_portrait_dense_market_audit.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_09_portrait_dense_market_audit.png).
- **Visual Observations:**
  - `Visual 7` reveals why `AP@75` collapses (`0.0342`) and `260` vehicles sit in weak localization `0.30 <= IoU < 0.50`: dense-queue auto-rickshaws (`V3_F0035`, `V3_F0260`, `V3_F0315`) and scooters (`V3_F0595`, `V3_F0315`) exhibit systematic 15–30% box boundary drift into adjacent occluded vehicles behind or ahead of them.
  - `Visual 9` (`V4_portrait_highway__F0020`, `540×960` portrait resized to `360×640` inside `640×640` letterbox) uncovers a critical portrait/close-range failure mode: a single foreground cargo `Truck` (`V4_F0020_A001`) emits **three near-equal-confidence overlapping boxes** (`conf=0.863, 0.858, 0.852`) extending wide across empty road on the left—so wide that the highest-confidence oversized box `[253.5, 514.7, 540.0, 899.8]` claims the GT match while the much tighter box `[315.0, 576.2, 540.0, 856.3]` (`conf=0.858`) becomes a FP, AND `D4` fails to suppress either because its `conf_delta >= 0.04` condition does not trigger when duplicate boxes tie within `0.005–0.011`. Simultaneously, a phantom `FP:LCV 0.23` spans empty left pavement bordering the vertical letterbox margin `[0.0, 611.6, 184.5, 960.0]`.

### 2.7 Clean Empty Road Specificity (`Visual 8`)
- **Artifact:** [visual_08_negative_frame_V7_F0140.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/visualizations/visual_08_negative_frame_V7_F0140.png) (`V7_overhead_sparse_road__F0140`, `0` GT vehicles).
- **Visual Observations:** Zero false positives emitted on empty overhead asphalt across all tested thresholds (`conf=0.05, 0.10, 0.15, 0.25`), confirming that UVH-26 FPs stem from real scene clutter, pedestrian confounders, and duplicate shifted boxes rather than empty-road texture noise.
