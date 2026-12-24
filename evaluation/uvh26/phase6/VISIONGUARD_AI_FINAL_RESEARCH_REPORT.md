# VisionGuard AI — Final Research Report
## Evidence-Driven Evaluation, Optimization & System Validation of Vehicle Detection, Tracking & ANPR in Complex Indian Traffic

**Project:** VisionGuard AI (`AI-VISION-SYSTEM`)  
**Phase Completed:** Phase 6 (Stages 0–7 + Master System & Reproducibility Closeout)  
**Date:** `2026-12-24`  

---

## 1. Abstract
This report documents the complete, auditable execution of Phase 6 for **VisionGuard AI**, an OpenVINO Intel iGPU-accelerated vehicle detection, multi-object tracking, and automatic number plate recognition (ANPR) application targeting dense Indian road environments. Following an independent forensic audit of earlier Phase 5 evaluations (`F-01`..`F-09`) that exposed circular ground-truth reuse (`253/314` boxes matching predictions at `IoU=1.000`), we constructed a prediction-free `44`-frame holdout benchmark (`phase6_detection_gt_v1`: `1,285` vehicles across `14` UVH-26 classes, `58` ignore regions, `97` confounders, `0` errors). Evaluating production COCO `YOLO26n` against `UVH-26-MV-YOLOv11-S` proved `UVH-26` delivers `2.9×` higher coarse recall (`47.39%` vs `16.34%`) and essential Indian auto-rickshaw (`Three-wheeler AP50 = 0.3623`) coverage vs COCO's `0.0000`, yet revealed substantial gaps (`0.1865` exact `mAP@50`, `0.0342` `mAP@75`, `26` confounder FPs). Controlled zero-retrain optimizations (`EXP_S7_COMB1`: dual-aspect `544×960 / 960×544` + controlled D4Fix + sliver rejection) lifted exact `mAP@50` to `0.2114` (`13.545 FPS` on Intel `GPU.0`), `EXP_S7_COMB2_800` raised `mAP@75` to `0.0377` (`12.356 FPS`), and causal `ByteTrack E3` achieved peak exact `F1 = 0.3913` while halving confounders (`26 -> 13`) and cutting duplicates by `80%` (`85 -> 17`). Simultaneously, `UVH-26` failed `8/9` production-integration gates (`V8+ = 0` clips blocked Group D retraining), so production default **remains safely on `YOLO26n OpenVINO FP16`** paired with `10/10` passing application, API, lifecycle, memory, and ANPR (`23/25` exact, `CER 0.0390`, `100%` GPU coverage) regression suites.

## 2. Problem Statement
Standard COCO-80 object detectors (`YOLO26n`/`YOLO26s`) fail on mixed Indian urban and highway footage: auto-rickshaws (`Three-wheeler`) are absorbed into `car`/`truck` or missed (`225/312` missed), dense two-wheelers suffer low recall, and downstream ANPR suffers when tracks drop or flicker. Conversely, off-the-shelf `UVH-26-MV-YOLOv11-S` suffers from weak small-object recall under `640×640` squashing, class-agnostic NMS suppressing overlapping vehicles, lack of a `person` background class, duplicate hypotheses, and uncalibrated temporal label switching — compounded locally by Intel UHD iGPU hardware without CUDA training capacity or unseen `V8+` video data.

## 3. Research Objectives
1. Eliminate Phase 5 GT circularity via a strictly prediction-free `44`-frame `14`-class dataset (`phase6_detection_gt_v1`).
2. Benchmark production `YOLO26n`/`YOLO26s` vs `UVH-26` uniformly on Intel `GPU.0` FP16 under AC power.
3. Diagnose failure modes quantitatively across size, occlusion, truncation, viewpoint (`V1–V7`), and confounder dimensions.
4. Design and isolate zero-retrain NMS/resolution/tiling/tracker improvements without mutating production inference or holdout truth.
5. Remediate Group D training code gaps (`NWD`, `Hierarchical Seesaw`, `CWD Distillation`, SHA-256 leakage blocking) and verify via CPU smoke run.
6. Execute full production bug fixes, invalid/missing model error handling, reproducibility checks, and `10/10` suite verification.

## 4. Related Technical Background
- **One-Stage Anchor-Free Detectors & Small-Object Losses:** YOLOv11-S (`9.43M` params) and YOLO26n/s depend on stride-8 `P3` grids where `< 1024 px²` vehicles shrink below `~13×13` pixels at `640px`. Pure `CIoU` degenerates when predicted and tiny target boxes share zero overlap; Normalized Wasserstein Distance (`NWD`) models boxes as 2D Gaussians to retain smooth gradients at `IoU=0`.
- **ByteTrack Association:** High/low confidence two-stage association recovers occluded objects when detector scores dip into `[0.10, 0.25)`.

## 5. Dataset Description
Canonical dataset ([phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json)):
- **Frames (`44`):** `V1_urban_gantry` (`8`, `378` veh), `V2_highway_street_60fps` (`8`, `89` veh), `V3_dense_auto_junction` (`8`, `373` veh), `V4_portrait_highway` (`6`, `213` veh), `V5_portrait_dense_market` (`6`, `209` veh), `V6_indian_street_closeup` (`4`, `19` veh), `V7_overhead_sparse_road` (`4` incl. empty negative `F0140`, `4` veh).
- **Instances (`1,285`):** `Two-wheeler` (`349`), `Three-wheeler` (`312`), `Hatchback` (`242`), `LCV` (`81`), `MUV` (`62`), `Sedan` (`53`), `SUV` (`44`), `Truck` (`44`), `Van` (`31`), `Bus` (`30`), `bicycle` (`29`), `Mini-bus` (`8`, low support), `tempo-traveller` (`0`, absent), `Others` (`0`, absent).
- **Metadata:** `280` near (`>= 6400 px²`), `708` mid (`1024..6399 px²`), `297` distant (`< 1024 px²`); occlusion `615` none / `591` partial / `79` heavy; `168` truncated; `304` ambiguous; `58` ignore regions (`42` tiny crowd, `12` dense overlap, `4` uncertain); `97` confounders (`59` pedestrian, `17` pedestrian_group, `15` roadside_fixture, `6` handcart).
- **External Secondary Pools:** `datasets/coco/coco2017_val_stratified` (`400` COCO images for synthetic plumbing smoke test only); `datasets/indian_number_plates` (Datacluster + IURS ANPR evaluation/stress crops); `REF_P34_highway` (`299` unannotated daytime highway frames, exploratory streaming speed only).

## 6. Ground-Truth Annotation Methodology
Authored pre-annotation specification (`annotation_guidelines.md v1.1`) enforcing tight visible-body `XYXY` boxes, hard `IoA < 0.50` ignore disjointness, border-touch truncation (`<= 1 px`), overhead gantry beam bisection rules, and multi-pass secondary agent visual QA (`Pilot v1.1`, Stage 1C Pass 1 `17` overlays, Pass 2 `14` overlays, Pass 3 `v1.1.2` reconciling `1,283 -> 1,285` vehicles with `0` errors and `0` warnings). Independent human second reviewer recorded honestly as `"NOT AVAILABLE"`.

## 7. Data Integrity and Leakage Prevention
All `13` `.mp4` files deduplicate via SHA-256 into `8` streams (`V1–V7` + `REF_P34`). Stage 1 `44` frames are `100%` disjoint from all `10` Phase 5 frames (`excluded_phase5_frames`). Zero `V1–V7` clips were touched during training (`assert_zero_holdout_leakage()` verifies filenames and BMP SHA-256s). Five stage integrity manifests plus [FINAL_INTEGRITY_MANIFEST.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/FINAL_INTEGRITY_MANIFEST.json) cryptographically protect Stages 0–7 and production weights.

## 8. Model Architectures
- **Production General Detector:** `YOLO26n` (`yolo26n.pt` / OpenVINO FP16 `yolo26n_640_openvino_model`, E2E `[1,300,6]` output, COCO-80, `VEHICLE_CLASS_IDS={2,3,5,7}`) and `YOLO26s` (`yolo26s_640_openvino_model`).
- **Experimental Indian Traffic Detector:** `UVH-26-MV-YOLOv11-S` (`9,433,210` params, `181` layers, `21.69 GFLOPs`, `14` classes, exported cleanly to OpenVINO FP16 at `640×640`, `544×960`, `960×544`, `800×800`).
- **Production ANPR Stack:** `exp5_yolo26n_416_sgd` plate detector (OpenVINO FP16 `GPU.0`) + RapidOCR PP-OCRv4 `ov_gpu` E5B engine (`det` static buckets `192×352`, `352×352`, `416×416`; `rec` static buckets `48×320`, `48×480`; `6,625`-character CTC dictionary).

## 9. Training Methodology (Remediated Infrastructure & Dry-Run Status)
Full `V8+` UVH-26 training was **NOT EXECUTED** (`V8+ = 0` clips, `cuda = False`, `yolo11l.pt` absent). Stage 7 engineered and verified all Group D training components cleanly inside `_work/stage7/`:
- `uvh26_custom_losses.py`: `_NWDAwareBboxLoss(0.55*CIoU + 0.45*NWD, c=12.8)`, AMP-safe FP32 `HierarchicalCoarseSeesawLoss`, `TeacherStudentCWDKLDistillLoss`, `compute_repeat_factor_weights`, and PyYAML-free serializer.
- `colab_uvh26_group_d_trainer.py`: `UVH26GroupDTrainer` with leak blocker and pure Ultralytics EMA checkpoint export, proven via isolated 1-epoch COCO 2017 CPU dry-run (`21.13 s`, `box=2.087`, `cls=6.325`, `dfl=1.372`, saved `last.pt` / `best.pt` = `5,457,434` bytes).

## 10. Experimental Setup
- Hardware: `13th Gen Intel Core i7-13620H` (`16` logical cores, `15.7 GB` RAM), integrated **Intel(R) UHD Graphics (`64` EUs, arch `v12.3.0`, OpenVINO `2026.5.0`/`2026.5.1`)**, Windows 11, `.venv` (prod `ultralytics 8.4.226`) & `.venv-uvh-test` (eval `ultralytics 8.4.231`).
- Sequential execution on **AC power (`BatteryStatus=2`)** enforced for all Stage 4, Stage 6 soak, and Stage 7 comparative GPU latency benchmarks.

## 11. Evaluation Metrics
- Ignore-aware COCO 101-point greedy 1-to-1 matching (`IoU = 0.50..0.95`). Detections hitting ignore zones (`IoA >= 0.50`) excluded from countable FPs.
- Reported separately across **Exact 12-Supported Classes** (`tempo-traveller` & `Others` `N/A`; `Mini-bus` flagged `low_support=True`), **Coarse 4-Group**, and **Class-Agnostic Geometry** (allowing fair cross-taxonomy comparison with COCO `YOLO26n/s`).

## 12. Baseline Results
On `phase6_detection_gt_v1` (`44` frames, `1,285` GT, AC `GPU.0` from `stage7_detection_comparison.json` / `stage2_baseline_metrics.json`):
- **`YOLO26n_PROD_025`:** Coarse `P=0.4817, R=0.1634, F1=0.2440, mAP@50=0.1649`, Agnostic geom `R=0.2397`, Distant geom `R=0.0303`, `Three-wheeler AP50=0.0000`, `0` confounder FPs, `13.838 FPS` (`72.263 ms`).
- **`YOLO26s_PROD_025`:** Coarse `P=0.4537, R=0.2514, F1=0.3235, mAP@50=0.2093`, Agnostic geom `R=0.3463`, Distant geom `R=0.0943`, `14.324 FPS` (`69.811 ms`).
- **`UVH26_BASE_640` (Stage 7 / Stage 2):** Exact `F1=0.3715` (Stage 2 `0.3695`), Exact `mAP@50=0.1859` (Stage 2 `0.1865`), Exact `mAP@75=0.0346` (Stage 2 `0.0342`), Coarse `F1=0.4814` (`mAP@50=0.3537`), `470` TPs / `815` FNs, `26` confounder FPs, `85` duplicate FPs, `16.928 FPS` (`59.073 ms`).

## 13. Training Results
Real Indian `V8+` UVH-26 model fine-tuning did **not** run (`BLOCKED: V8+ = 0 clips`, no local CUDA GPU). Synthetic Group D mechanical validation succeeded cleanly on CPU (`colab_uvh26_group_d_trainer.py --dry-run-plumbing`: finite gradients across `NWD`, `HierarchicalCoarseSeesawLoss = 455.0084`, `TeacherStudentCWDKLDistillLoss = 238.0644`, `last.pt` saved cleanly).

## 14. Generalization Results
No unseen `V8+` holdout generalization claims are made.
- Across `7` held-out `V1–V7` scenes (`EXP_S7_COMB1`), UVH-26 improves dense junctions (`V3` exact `F1 = 0.5248`, `E3 = 0.5623`), highways (`V2` `0.4720–0.4938`), and markets (`V5` `0.4551–0.4719`), yet collapses on close-ups (`V6` `0.1026–0.1224` exact F1) and overhead views (`V7` `0.0000` exact F1).
- Unannotated `REF_P34_highway` exploratory stream (`60` frames in Stage 7; `299` frames in Stage 6): verified sustained `26.584 FPS` detector / `9.124 FPS` full 4K+tracker+smooth throughput on `GPU.0` (`+74.6%` video speedup from Stage 6 vectorization).

## 15. Holdout Limitations
Because zero independent `V8+` calibration clips existed, Stage 4 Group A2 threshold sweeps (`LOVO-CV` over `V1–V7`) are explicitly categorized as **EXPLORATORY — NOT INDEPENDENT GENERALIZATION EVIDENCE**. Furthermore, Stage 1 itself excludes night, rain, `tempo-traveller` (`0`), and `Others` (`0`) conditions.

## 16. Ablation Studies (Single-Variable & Combined Findings)
1. **NMS Variants (Group A1):** Class-aware NMS recovers `+33` exact hits (`mAP@50: 0.1865 -> 0.2200`) but inflates cross-class duplicates (`100 -> 290`). Controlled D4Fix (`EXP-A1-4`) keeps precision gain (`0.3879`), boosts Coarse `F1=0.4868`, and slashes same-class dup pairs `-95.6%` (`68 -> 3`).
2. **Resolution Scaling (Group B):** `800×800` raises `mAP@75` (`0.0303 -> 0.0377`) and `bicycle`/`Van` AP50 (`0.3891`/`0.1683`) at `12.356 FPS`; Dual-Aspect `544×960 / 960×544` preserves portrait streams cleanly (`13.545–15.506 FPS`).
3. **Tiling (Group C):** Full 5-pass SAHI hits `mAP@50=0.2380` at unusable `3.626 FPS`; Dual-Aspect delivers `~97.5%` of 2-pass tiling `mAP@50` in 1 GPU pass.
4. **Confounder Veto Negative Ablation (`EXP_S7_DUAL_PERSON_GUARD`):** External `YOLO26n` pedestrian overlap filtering halved `bicycle AP50` (`0.3096 -> 0.1413`) and cut FPS to `6.845 FPS` by deleting genuine cyclists/riders — confirming native background training is required.
5. **Temporal ByteTrack (`EXP_S7_COMB1_E3`):** `conf^2 * sqrt(area)` + soft Top-2 track voting (`coasting=False`) cuts label switches `-92.2%`, duplicate FPs `-80%` (`85 -> 17`), and confounder FPs `-50%` (`26 -> 13`), achieving peak Exact `F1 = 0.3913` (`12.424 FPS`).

## 17. Error Analysis
Detailed `815` FN / `789` FP breakdown (Stage 3):
- `28.59%` FNs (`233`) + `51.46%` FPs (`406`) stem from weak IoU drift (`0.10..0.50`).
- `22.94%` FNs (`187`) stem from intra-group class confusion (`Van->Hatchback 15/22`, `SUV->Sedan/Hatchback 19/27`, `Truck->LCV 12/28`, `Mini-bus->Bus 5/5` low-support).
- `16.44%` FNs (`134`) occur on `< 2500 px²` / `< 1024 px²` distant small vehicles (`r = +0.5008` IoU correlation with `log10(area)`).
- `3.30%` FPs (`26`) originate on pedestrians (`21`) and roadside fixtures (`5`), led by missing `person` class in UVH-26.
- Negative frame `V7_F0140`: `0` FPs across all tested configurations and thresholds.

## 18. Final Model Selection
**Production Model Selected (Retained Unchanged):** **`YOLO26n OpenVINO FP16 (640×640)` + `exp5_yolo26n_416` ANPR + `PP-OCRv4 ov_gpu`**.  
UVH-26 replacement rejected (`1/9` acceptance gates passed; `NOT APPROVED FOR PRODUCTION INTEGRATION`), while `EXP_S7_COMB1 + ByteTrack E3` is preserved in isolated `evaluation/uvh26/phase6/_work/stage5/` as the starting architecture once `V8+` training completes.

## 19. Hardware and Software Environment
- OS: Windows 11 (`x86_64`), Intel Core i7-13620H, Intel UHD Graphics (`64` EUs).
- Production Venv (`.venv`): Python `3.11`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.226`, OpenVINO `2026.5.0`, FastAPI + React/Vite.
- Eval Venv (`.venv-uvh-test`): Python `3.11.18`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.231`, OpenVINO `2026.5.1`.

## 20. Inference Performance
- **Detection Engine (`GPU.0` FP16, AC Power):** `YOLO26n_PROD_025`: `13.838 FPS` (`72.263 ms`); `YOLO26s_PROD_025`: `14.324 FPS`; `UVH26_BASE_640`: `16.928 FPS` (`59.073 ms`); `EXP_S7_COMB1`: `13.545 FPS` (`73.827 ms`, `15.506 FPS` isolated vectorized runner); `EXP_S7_COMB2_800`: `12.356 FPS`; `EXP_S7_COMB1_E3`: `12.424 FPS`. Zero CPU fallbacks (`strict_gpu=True`).
- **Full Application ANPR Stability (`Phase E / F2.1.2 / Stage 6`):** `600.0 s` continuous `INTEL_GPU` run (`3,618` frames, `0` errors); `10×44` candidate soak (`13.699 FPS`, `-0.7 MB` RSS drift); OCR E5B `100%` DBNet/CRNN `GPU.0` coverage (`23/25` clean exact, `CER 0.0390`).

## 21. Reproducibility
Audited and passed `9/9` criteria ([FINAL_REPRODUCIBILITY_REPORT.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/FINAL_REPRODUCIBILITY_REPORT.md)): bitwise identical repeated `GPU.0` inference, deterministic seeded (`seed=42`) custom Group D losses, reconcilable `-14` FP Stage 2 vs Stage 7 delta (`470 TP == 470 TP`), exact `1,283 -> 1,285` GT audit trace, and full cryptographically verified manifests.

## 22. Limitations
See [KNOWN_LIMITATIONS.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/KNOWN_LIMITATIONS.md): zero `V8+` footage, no night/rain detection clips, absent `tempo-traveller`/`Others` (`0`) & low-support `Mini-bus` (`8`), no CUDA GPU locally, no multi-frame tracking GT (`IDF1/HOTA`), and offline agent QA (`independent_human_reviewer = "NOT AVAILABLE"`).

## 23. Future Work
1. Collect & independently annotate `>= 29` diverse `V8+` Indian clips covering night, rain, overhead, close-up, `Mini-bus >= 60`, `tempo-traveller >= 60`, and `person` hard-negatives.
2. Train `UVH26GroupDTrainer` (`imgsz=800`, 15 classes incl. `person`, NWD+Hierarchical Seesaw + `yolo11l.pt` CWD distillation) on Colab L4/A100.
3. Export trained OpenVINO FP16 dual-aspect/800px IRs and re-run all 9 acceptance gates before production promotion.

## 24. Conclusion
Phase 6 successfully eliminated prior evaluation circularity, delivered an honest, fully audited comparison between COCO `YOLO26n` and `UVH-26` across `14` Indian traffic classes, improved isolated UVH-26 + ByteTrack E3 performance (`+0.025` Exact `mAP@50`, `-80%` duplicates, `+74.6%` video speed), resolved backend invalid-model silent fallback and concurrency/lifecycle/cache bugs (`10/10` passing suites), and enforced rigorous scientific governance by refusing unvalidated production replacement while delivering complete Group D retraining infrastructure.

## 25. References (Repository Artifacts)
- Stage 1 GT & QA: `evaluation/uvh26/phase6/annotations/{phase6_detection_gt_v1.json, annotation_quality_report.md, reviewer_feedback.json}`
- Stage 2–7 Reports: `evaluation/uvh26/phase6/stage{2..7}/`
- Production Modules & Tests: `src/{pipeline.py, accel_backend.py, object_detector.py, object_tracker.py, ocr_engine.py, image_processor.py, video_processor.py}`, `backend/server.py`, `tests/*.py`
- Master Closeout & Verification: `evaluation/uvh26/phase6/{PHASE6_CURRENT_STATE_AUDIT.md, master_validation_results.json, master_final_regression.json, final_model_selection_report.md, FINAL_REPRODUCIBILITY_REPORT.md, FINAL_TEST_RESULTS.md, KNOWN_LIMITATIONS.md, PHASE6_FINAL_COMPLETION_REPORT.md, FINAL_INTEGRITY_MANIFEST.json}`
