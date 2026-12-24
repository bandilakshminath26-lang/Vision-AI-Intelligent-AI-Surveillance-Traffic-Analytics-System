# VisionGuard AI — Phase 6, Stage 4 (Group D): Controlled Model Training Research & Feasibility Report

## 1. Status Declaration
- **Execution Status:** **`NOT EXECUTED — TRAINING DATA UNAVAILABLE`**.
- Verified against repository filesystem: zero unseen **`V8+`** training or validation videos exist on disk, and strict holdout protection prohibits training on any frame from `V1–V7` (including the 44 Stage 1 frames).
- Per Section 6 & Section 11, no training was launched and no synthetic/fabricated training checkpoints or validation curves were created.

---

## 2. Feasibility Analysis Against Stage 3 Failure Evidence

| Training Technique | Stage 3 Root Defect Addressed (`Count`) | Data Requirement Beyond Current Repo | Compute / Runtime Cost | Feasibility on VisionGuard Hardware (`Intel i7-13620H` + `Intel UHD`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Explicit `person` Hard-Negative Class (`exp_d1`)** | `21` Pedestrian/Group `Two-wheeler` FPs + `5` Fixture FPs (`V3_CF002`) | `>= 250` annotated `person` / `handcart` / sidewalk crops in `V8+` (zero leakage with `V1–V7`) | `+0.1 ms` GPU output tensor (`[1,19,8400]` discarded before NMS) | **Offline train only (CUDA GPU server needed)**; **100% compatible** on Intel UHD inference |
| **2. Class-Balanced / Repeat-Factor Sampling** | `Van` (`1/31` TP), `Mini-bus` (`0/8`), `SUV` (`4/44`), `tempo-traveller` (`0` GT / `9` FPs) | `>= 60` `Mini-bus` & `tempo-traveller`, `>= 120` each `Van`/`SUV`/`Sedan`/`Truck` from unseen `V8+` clips | `0.0 ms` inference cost | **High ROI** once `V8+` minimum counts are met; useless without `tempo-traveller` / `Mini-bus` labels |
| **3. Hierarchical `4-Coarse + 14-Fine` + Seesaw Loss (`exp_d2`)** | `51` cross-group errors (`MUV->tempo 7`, `LCV->3W 8`) + `137` intra-group swaps | Full `V8+` 14-class labels mapped natively to the `4` coarse groups | `~0.1 ms` if dual-head, `0.0 ms` if Hierarchical/Seesaw training loss only | **100% compatible** with OpenVINO `GPU.0` FP16 deployment |
| **4. Hybrid `CIoU + NWD` Regression Loss** | `233` localization FNs, `406` shifted FPs, `AP@75=0.0342`, `90` `<1024 px²` distant misses | No extra labels required beyond `V8+` tight `annotation_guidelines v1.1` XYXY boxes | **`0.0 ms` inference cost** (training loss only) | **Highest zero-cost localization payoff**; preserves `29 FPS` `640×640` GPU speed |
| **5. CutOut & Pedestrian-Bisection Augmentation** | `39` heavy + `19` partial occlusion FNs + `V5_F0065_A007` pedestrian-bisected auto | Can harvest masked pedestrian cutouts from `coco2017_val_stratified` (`on disk`) pasted over `V8+` vehicles | **`0.0 ms` inference cost** | **High feasibility**; directly prevents pedestrian foreground strips from destroying `Three-wheeler` confidence |
| **6. Portrait (`9:16`) + Landscape (`16:9`) Multi-Scale Aug** | `V4` portrait squeeze (`IoU=0.6338`, `F1=0.3098`) + scale correlation (`r=+0.5008`) | `>= 35%` portrait/vertical `V8+` clips paired with `close_mosaic=20` fine-tuning | **`0.0 ms` inference cost** | Crucial before deploying portrait mobile/CCTV streams |
| **7. Knowledge Distillation (`YOLOv11-L@960 -> YOLOv11-S@640`)** | Backbone representational limit (`9.43M` params handling small scales + 14 fine subtypes) | Converged `YOLOv11-L` teacher trained on clean `V8+` split (`>= 400–600` frames across `>= 15` unseen videos) | **`0.0 ms` student runtime overhead** (fixed `24.3 ms` GPU infer) | **Optimal edge path** for Intel UHD (`16 GB` UMA RAM prohibits running `YOLOv11-L` live) |

---

## 3. Recommended Disjoint Split Blueprint for `V8+` Collection
- **`train_v2` (70% by `video_id`):** Newly collected `V8..V25+` clips across urban arterial, market, highway, night, rain, steep overhead, and close-up angles (~350–500 independent high-density frames).
- **`val_v2` (15% by `video_id`):** Strict unseen camera clips used for early stopping, LR scheduling, class-specific confidence calibration, and Group A threshold optimization.
- **`test_extended_v2` (15% by `video_id`):** Unseen night/rain/rare-class test set (~75+ frames).
- **`test_holdout_v1` (FROZEN `44` Stage 1 frames across `V1–V7`):** **Never touched during training, augmentation prototyping, or threshold fitting.**

## 4. Saved Experimental Specs
1. [exp_d1_hardneg_person_balanced.yaml](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/training_research_and_configurations/exp_d1_hardneg_person_balanced.yaml)
2. [exp_d2_hierarchical_nwd_distill.yaml](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/training_research_and_configurations/exp_d2_hierarchical_nwd_distill.yaml)
