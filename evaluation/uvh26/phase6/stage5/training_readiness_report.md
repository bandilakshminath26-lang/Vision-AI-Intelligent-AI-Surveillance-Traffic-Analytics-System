# VisionGuard AI — Phase 6, Stage 5: Group D Retraining Readiness Report

## 1. Execution Status & Hard Blockers
**Group D Retraining Status:** **`NOT EXECUTED — BLOCKED PENDING V8+ DATA & CUDA COMPUTE`**  
Supporting programmatic audit: [group_d_readiness_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage5/group_d_readiness_audit.json).

Three verified hard blockers prohibit running training in this Stage 5 environment:
1. **`BLOCKER-1 (Missing Independent Dataset):** Zero `V8+` training, validation (`val_v2`), or extended test (`test_extended_v2`) footage or labels exist on disk (`stage5_preflight_audit.json` confirmed only the `8` original Stage 1/Phase 5 clips).
2. **`BLOCKER-2 (Local Accelerator):** Local Python environment (`.venv-uvh-test`) runs `torch 2.15.0+cpu` with **`torch.cuda.is_available() = False`**. Intel UHD Graphics (`15.7 GB` shared UMA) supports OpenVINO FP16 inference (`~15 FPS`) cleanly but is unsuited for 80-epoch backprop/distillation of `YOLOv11-S` / `YOLOv11-L`. An offline CUDA GPU workstation (`>= 12–16 GB` VRAM) is required (`118.16 GB` free local disk space is sufficient for artifact staging).
3. **`BLOCKER-3 (Framework Extensions for `EXP-D2`):** While `EXP-D1` hyperparameters are 100% natively supported, stock `ultralytics 8.4.231` does **not** ship native NWD box loss, hierarchical 4-coarse + Seesaw loss, or teacher-student distillation, and no `yolo11l.pt` (`UVH-26-YOLOv11-L`) checkpoint exists locally in `models/`.

---

## 2. Software, Dependency & Configuration Verification Matrix

| Component | Audit Result | Details & Action Needed Before Training |
| :--- | :---: | :--- |
| **`UVH-26-MV-YOLOv11-S.pt` Checksum** | **READY** | Verified present (`12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150`) |
| **`ultralytics 8.4.231` Config Parser** | **READY (NOTE)** | Built-in `ultralytics.utils.YAML` works cleanly (`ultralytics_yaml_loader_ok = True`), **however standalone `import yaml` (`PyYAML`) is NOT installed in `.venv-uvh-test`** — training server env should explicitly include `PyYAML` |
| **`EXP-D1` (`exp_d1_hardneg_person_balanced.yaml`)** | **100% NATIVE** | All `17/17` core keys (`epochs`, `batch`, `imgsz`, `close_mosaic`, `optimizer`, `lr0`, `lrf`, `cos_lr`, `warmup_epochs`, `mosaic`, `mixup`, `copy_paste`, `scale`, `perspective`, `hsv_h`, `hsv_s`, `hsv_v`) plus `erasing` & `rect` exist natively in `DEFAULT_CFG_DICT` |
| **Person CutOut Pool (`datasets/coco`)** | **READY** | Verified **`793` `person` (class `0`) boxes across `204` local COCO images** (`datasets/coco/`) for `EXP-D1/D2` pedestrian-bisection CutOut augmentation (use strictly inside `train_v2`!) |
| **`EXP-D2` Custom Loss & Distillation** | **CUSTOM CODE NEEDED** | Verified `v8DetectionLoss` has `NWD: False`, `DetectionTrainer` has `DISTILL: False`; custom isolated subclass (`UVHDetectionTrainer`, `HybridCIoUNWDLoss`, `HierarchicalSeesawLoss`) must be implemented outside `src/` before running `EXP-D2` |
| **Teacher Model (`YOLOv11-L`)** | **MISSING** | `yolo11l.pt` is not on disk (only `yolo11s.pt`, `yolo11m.pt`, `yolo26m.pt`, `rtdetr-l.pt` exist locally); train `YOLOv11-L` teacher on `train_v2` first OR distill from trained `YOLOv11-M` / `RTDETR-L` |

---

## 3. Standalone Prototype Mathematics Verification (PyTorch Dry-Run Tests)

Verified on synthetic tensors inside `_work/stage5/step3_group_d_readiness.py` (`0` training executed):

1. **Hybrid `CIoU + NWD` Localization Check (`c = 12.8`):**
   - On disjoint `16×16` tiny boxes with **`0.0` IoU overlap** (`[100,100,116,116]` vs `[124,100,140,116]`): NWD produced `loss = 0.8466` with smooth non-zero gradient norm **`0.008472`** (`grad.isfinite = True`), dropping monotonically to **`0.2684`** when shifted near alignment (`[104,100,120,116]`) — directly resolving Stage 3's `90` `<1024 px²` distant small-box vanishing gradient defect at **`0.0 ms` inference cost**.
2. **Hierarchical `14-Fine -> 4-Coarse` Projection Check:**
   - Softmax probability summing over the exact Stage 1 taxonomy projection matrix `(14, 4)` yielded `coarse_prob_sum_mean = 1.0000` (`loss = 1.8149`), with `100%` finite backward gradients (`grad_finite = True`).
3. **Repeat-Factor Formula Verification (`r_c = max(1, sqrt(0.05 / f_c))`):**
   - Demonstrated on Stage 1 imbalance ratios strictly as an arithmetic check: dominant `Hatchback`/`Three-wheeler`/`Two-wheeler` stay `1.000x`, `Sedan`=`1.101x`, `SUV`/`Truck`=`1.208x`, `Van`=`1.440x`, `Bus`=`1.463x`, `bicycle`=`1.488x`, `Mini-bus`=`2.834x`, while absent classes (`tempo-traveller`, `Others`) correctly flag **`MISSING_DATA_CANNOT_OVERSAMPLE`**.

---

## 4. Schema & Quality Validator Dry-Run Readiness
Stage 1's canonical-vs-COCO parity & structural validator (`annotation_validation_report.json`) confirms `validation_passed = True`, **`0` errors, `0` warnings, `0` ignore-vs-GT conflicts, and 100% XYWH roundtrip parity**, paired with `_work/stage5/validate_v8_dataset.py` which adds cross-split video/cluster/SHA-256 leakage checks prior to Group D ingestion.

---

## 5. Sequenced Retraining Execution Checklist (Awaiting Authorization + `V8+`)
1. Collect, deduplicate (SHA-256 + pHash), and annotate `V8+` dataset (`train_v2`, `val_v2`, `test_extended_v2`) per `v8_data_collection_protocol.md`.
2. Run `_work/stage5/validate_v8_dataset.py` confirming `0` schema errors and `0` video/SHA leakage with quarantined `V1–V7` & `REF_P34`.
3. Transfer isolated training workspace to CUDA workstation (`PyYAML` + `torch+cu12x` + `ultralytics`), run **`EXP-D1` (15-class `+ person` hard-neg + repeat-factor balanced baseline)** first to validate native baseline gain on `val_v2`.
4. Implement & unit-test isolated `HybridCIoUNWDLoss`, `HierarchicalSeesawLoss`, multi-aspect `9:16 + 16:9` batch sampler, pedestrian-bisection CutOut using `datasets/coco` (`793` person boxes), and `YOLOv11-L/M -> YOLOv11-S` CWD distillation (**`EXP-D2`**).
5. Export retrained FP16 OpenVINO IRs (`544×960` landscape + `960×544` portrait) and validate once on frozen **`test_holdout_v1`** + unseen **`test_extended_v2`** under `EXP-COMB1 + E3` prior to any integration decision.
