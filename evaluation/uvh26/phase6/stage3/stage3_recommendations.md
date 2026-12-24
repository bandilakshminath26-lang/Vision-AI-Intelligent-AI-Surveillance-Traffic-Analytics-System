# VisionGuard AI — Phase 6, Stage 3: Prioritized Improvement Roadmap & Go/No-Go Recommendations

## 1. Executive Decision Statement

**Production Status Recommendation: HOLD — DO NOT INTEGRATE INTO `src/` AT THIS TIME.**

Measured Stage 2 & Stage 3 evidence shows a sharp capability split:
- **Proven Advantage Over `YOLO26n`:** UVH-26 detects **`2.90×` more vehicles at coarse-group level (`47.39%` vs `16.34%` recall, `F1=0.4788` vs `0.2440`)**, adds critical Indian **`Three-wheeler`** (`47.8%` exact recall vs YOLO26n `0%` exact / `79` mislabeled as `car`) and **`Two-wheeler`** (`168` TPs vs `27`) coverage, and sustains **`29.34 FPS` (`34.08 ms` end-to-end, `24.32 ms` infer)** on Intel UHD `GPU.0` (`FP16`).
- **Blocking Deficiencies Precluding Immediate Production Integration:**
  1. **Exact 14-class `mAP@50 = 0.1865` (`F1 = 0.3695`)** with `63.42%` exact FN rate (`815/1,285`).
  2. **Localization precision collapse at higher IoU (`AP@75 = 0.0342`):** `233` localization-failure FNs and `406` (`51.5%`) countable FPs sit cleanly near real vehicles with drifted boxes.
  3. **Severe fine-subtype confusion (`187` exact errors; `Van` 1/31 TP, `SUV` 4/44 TP, `Truck` 12/44 TP, `Mini-bus` 0/8 TP)** + `9` spurious FPs on absent `tempo-traveller`.
  4. **Pedestrian & static-background false alarms (`789` FPs = `17.93/frame`)**: notably `21` pedestrian/group `Two-wheeler` FPs, `5` roadside fixture `Three-wheeler` FPs, `45` static-background/border FPs, and near-tied commercial duplicate stacks (`V4_F0020`, `V2_F0290`).
  5. **Untested Night & Rain Robustness:** `0/44` held-out frames cover night, headlight glare, or monsoon rain.

> **Important Distinction:** All Stage 2 & Stage 3 metrics above are **measured observations**. Projected gains in Sections 2–4 are **engineering hypotheses** requiring controlled A/B verification before adoption.

---

## 2. Prioritized Engineering & Research Roadmap

### Priority Tier 1 (Immediate — Zero Retraining / Post-Processing & Resolution Bench Tests)
*Run next in an isolated Stage 4 benchmark harness using unseen `val_v2` tuning + `stage1` holdout test (on **AC power `BatteryStatus=2`** alongside OCR load checks).*

1. **Semantic/Hybrid NMS & Multi-Hypothesis Preservation (Targets: `33` suppressed exact TPs + `93` duplicates)**
   - Replace brute `agnostic_nms=True` (`0.60`) with **tiered semantic NMS**: keep class-aware separation for close intra-group label hypotheses or retain **top-2 class probabilities per surviving anchor box** so downstream classification/tracking isn't blinded when `tempo-traveller` (`0.39`) slightly outscores `MUV` (`0.37`).
   - Patch Phase 5 `D4`'s `conf_delta >= 0.04` bypass by strictly deduplicating any same-coarse-group boxes at `IoU >= 0.65` regardless of confidence tie magnitude (fixing `V4_F0020` `0.863/0.858/0.852` triple `Truck` duplicates).
   - **Estimated GPU Cost:** `+0.1 ms` CPU postprocessing (`GPU.0` inference stays `24.3 ms`).

2. **Edge/Border & Zero-Support Calibration Guardrails (Targets: `45` Static FPs, `9` `tempo-traveller` FPs, `213` `Two-wheeler` FPs)**
   - Evaluate post-hoc **per-class temperature calibration** & **class-specific thresholds** (`Two-wheeler` floor tuning against sidewalk chatter; demoting `tempo-traveller` when `MUV/Bus` alternative logit is competitive) tuned strictly on disjoint `val_v2` frames.
   - Add geometric border-sliver rejection (filtering degenerate `min(w, h) < 8 px` edge artifacts like `V7_F0080` `[630.6, 0.0, 768.0, 4.2]`).
   - **Estimated GPU Cost:** `+0.05 ms` CPU.

3. **Resolution & Aspect Pareto Sweep on `Intel UHD GPU.0` (Targets: `247` distant misses + `73` `<12 px` letterbox drops + `V4/V5` portrait squeeze)**
   - Export and benchmark static OpenVINO FP16 IRs at **`800×800`**, **`960×960`**, dual aspect **`960×544` / `544×960`**, and **2-Pass Targeted Horizon ROI Tiling** (1 global `640×640` + 1 single upper-road zoom crop) on AC power alongside `AIVisionPipeline`'s OCR engine to measure exact throughput vs distant `<1024 px²` recall.

---

### Priority Tier 2 (Dataset Expansion — Prerequisite for Safe Fine-Tuning)
*Do NOT reuse any frame or clip from `V1–V7` (`test_holdout_v1` must remain permanently isolated).*

4. **Collect & Independently Annotate `V8+` Disjoint Camera Dataset ([stage3_dataset_gap_analysis.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_dataset_gap_analysis.md))**
   - **P0 Targets:** `>= 60` `Mini-bus`, `>= 60` `tempo-traveller`, `>= 120` each of `Van`/`SUV`/`Sedan`, and `>= 250` annotated `person`/`handcart`/`fixture` hard negatives across unseen Indian junctions & highways.
   - **P1 Targets:** Nighttime illumination + monsoon wet roads + steep overhead/street close-up viewpoints + `Others` (`e-carts/tractors`).
   - **P2 Targets:** Multi-frame contiguous **Ground-Truth Track ID clips** so ByteTrack temporal smoothing can be validated with true MOTA/IDF1/HOTA metrics (resolving Audit Finding `F-03`).

---

### Priority Tier 3 (Targeted Fine-Tuning & Edge Architecture Upgrades — External Training)

5. **Hard-Negative Supervision + Fine-Class Loss Upgrade + Localization Tightening (`0 to +0.1 ms` runtime penalty)**
   - Add an explicit **`person` background/auxiliary class** (or hard-negative penalty) to eliminate the `21` pedestrian `Two-wheeler` FPs without losing true two-wheelers.
   - Re-balance rare classes (`Van`, `SUV`, `Mini-bus`, `Truck`, `tempo-traveller`) using **Seesaw/Class-Balanced Focal Loss + Hierarchical `4-Coarse + 14-Fine` multi-task loss** (`eliminates cross-group collisions like MUV->tempo-traveller`).
   - Replace pure CIoU with **`CIoU + NWD` loss** and extend un-mosaicked clean fine-tuning (`close_mosaic=20`) + `9:16/16:9` aspect mix + **CutOut / pedestrian-bisection occlusion augmentation** to recover `AP@75` and occluded autos (`V5_F0065_A007`).

6. **Knowledge Distillation (`YOLOv11-L -> YOLOv11-S` or `YOLO26n`-size Indian Student) (`0 ms` runtime overhead or speedup)**
   - Train a high-res (`960 px`) `YOLOv11-L` teacher on clean `V8+` data and distill logit + FPN neck representations into `YOLOv11-S` (`24.3 ms` `GPU.0`) or `YOLO26n`-class lightweight student (`~16 ms` `GPU.0`), keeping `GPU.0` headroom wide open for VisionGuard OCR.

7. **Tracking-Integrated Temporal Fusion & Track-Keyframe Crop Classifier (Video Pipeline)**
   - Pair confidence²×area weighted **ByteTrack temporal class voting** (with optional asynchronous FP16 `MobileNetV3` crop refinement once per confirmed track) on confirmed video tracks — ensuring systematic single-frame biases (`Van->Hatchback`) are resolved by Path #5/6 before temporal aggregation locks them in.

---

## 3. Recommended Promotion Criteria (Go/No-Go Gates for Any Future `src/` Integration)

A future candidate model/pipeline should ONLY advance from isolated research to VisionGuard `src/` integration trial if ALL measured criteria pass simultaneously on **`test_holdout_v1` (44 frames) + `test_extended_v2` (night/rain/rare) on AC power (`BatteryStatus=2`)**:

| Dimension | Minimum Quantitative Promotion Gate | Baseline UVH-26 (Stage 2/3) |
| :--- | :--- | :---: |
| **Exact 14-Class Detection (`mAP@50`)** | `>= 0.45` (across supported classes with `Mini-bus` & `tempo-traveller >= 50` GT) | `0.1865` (`12` supp) |
| **Coarse 4-Group F1** | `>= 0.65` (with zero group below `0.55` F1) | `0.4788` |
| **Localization Tightness (`mAP@50:95` / `AP@75`)** | `AP@75 >= 0.20`, `mAP@50:95 >= 0.22` | `0.0342` / `0.0640` |
| **Distant Recall (`<1024 px²`)** | Exact `>= 0.35`, Geometric `>= 0.50` | `0.1684` / `0.2357` |
| **Confounder & Empty-Road Specificity** | Negative frame `= 0` FPs; Pedestrian/Fixture FP rate `<= 0.15 / frame` | `0` negative / `0.59 / frame` (`26/44`) |
| **Overall Countable FP Density** | `<= 6.0 FP / frame` (`>= 65%` reduction from `17.93/frame`) | `17.93 / frame` |
| **Intel UHD `GPU.0` Latency (AC Power)** | `<= 35 ms` end-to-end (`>= 28 FPS`) isolated AND `>= 15 FPS` full pipeline w/ PP-OCRv4 active | `34.08 ms` (`29.34 FPS`, Battery) |
| **Night & Rain Validation** | Validated on `>= 70` night/rain unseen frames (`coarse F1 >= 0.55`) | Untested (`0` frames) |
| **Execution Integrity** | `strict_gpu=True`, `100%` `GPU.0`, zero CPU fallback, deterministic `.close()` teardown | Verified `100% GPU.0` |
