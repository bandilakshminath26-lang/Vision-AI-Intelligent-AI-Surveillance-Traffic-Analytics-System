# VisionGuard AI — Technical Release Report (`VISIONGUARD_AI_RELEASE_REPORT.md`)

**Release Version:** `1.0.0` (Phase 7 Production Release & Research Handoff)  
**Date:** `2026-12-24`  
**Active Production Model:** `YOLO26n OpenVINO FP16 (640)` + `ByteTrack` + `exp5_yolo26n_416 OpenVINO FP16` + `PP-OCRv4 (ov_gpu)`

---

## 1. Problem Statement
Real-world intelligent traffic analytics in India requires detecting small/occluded vehicles across dense heterogeneous lanes, tracking multi-object trajectories persistently without ID fragmentation, localizing inclined or small license plates, and recognizing dual-line Indian alphanumeric strings cleanly at low edge latency on integrated GPUs — without trusting leaky benchmarks or sacrificing CPU fallback reliability.

## 2. Research Objectives
1. Deliver a production-ready, OpenVINO Intel iGPU-accelerated FastAPI + React surveillance & ANPR application.
2. Eliminate cross-split leakage in plate datasets (`IURS NPDS-v2`) and remove circular ground-truth bias discovered in earlier `UVH-26` Phase 5 evaluations (`F-01`..`F-09`).
3. Measure Indian vehicle detection accurately across `14` fine categories, optimize inference without regressing accuracy, and isolate unproven experimental weights strictly behind quantitative promotion gates.

## 3. Dataset Methodology
- **Plate Detection (`iurs_clean`):** Source-grouped split eliminating `train ∩ test` leakage (`train=2,516`, `val=503`, untouched `test=335` with `355` plates) plus EXIF-corrected DataCluster high-res RGB street evaluation (`47` images, `25` OCR GT plates).
- **Phase 6 Independent Vehicle Holdout (`phase6_detection_gt_v1`):** `44` prediction-free frames across `V1–V7` (`1,285` vehicles, `58` ignore regions, `97` confounders, `0` errors / `0` warnings, `100%` disjoint from Phase 5; `tempo-traveller=0` & `Others=0` excluded `N/A`; `Mini-bus=8` flagged `low_support`). Zero `V8+` unseen training videos currently exist on disk (`0` clips).

## 4. Model Development
- **Production General Object Detectors:** Pretrained `YOLO26n` (Balanced default) and `YOLO26s` (Accuracy preset) OpenVINO FP16 IRs (`640×640`).
- **Custom Indian Plate Detectors:** `exp5_yolo26n_416_sgd` (`val mAP@50 = 0.9041`) and `exp6_yolo26s_416_sgd` (`val mAP@50 = 0.9367, mAP@50-95 = 0.6175`; untouched `iurs_clean` test `mAP@50 = 0.9162`).
- **Proposed Future Group D Infrastructure (*Not Yet Trained on `V8+`*):** Isolated PyTorch/Ultralytics trainer (`colab_uvh26_group_d_trainer.py`) implementing Hybrid `0.55*CIoU + 0.45*NWD(c=12.8)`, AMP-safe `HierarchicalCoarseSeesawLoss`, `TeacherStudentCWDKLDistillLoss`, and SHA-256 holdout leak blocking — verified strictly via a 1-epoch synthetic COCO CPU dry-run (`last.pt = 5,457,434` bytes).

## 5. Experimental Methodology
Every Phase 6/7 benchmark executed sequentially under verified AC power (`BatteryStatus=2`) on fixed inputs using identical ignore-aware COCO 1-to-1 matching (`IoU=0.50..0.95`), `strict_gpu=True` Intel `GPU.0` checks, and full failure disclosure. Threshold tuning on `V1–V7` without unseen `V8+` footage is explicitly labeled `EXPLORATORY`.

## 6. Ablation Studies (Completed)
- **ANPR OCR (Phase E–F2.3):** Replacing raw `det_limit_type=min (736)` with `det_limit_type=max (320/384)`, static OpenVINO E5B buckets (`det: 192×352, 352×352, 416×416`; `rec: 48×320, 48×480`), negative-cache reuse (`B1`), lazy Candidate-1 + OpenCV LUT (`B2b`), float32 DBNet norm (`B3b`), and `CV_32F` blur (`B4`) raised DataCluster Clean Exact Match `76% -> 92%` (`23/25`, `CER = 0.0390`), cutting video OCR calls `-36.7%` and paired OCR latency `-25.8%` with `100%` GPU coverage (`0` ORT sessions).
- **UVH-26 Zero-Retrain Detector Ablations (Phase 6 Stages 4 & 7):** Dual-aspect IR + Controlled D4Fix + Sliver (`EXP_S7_COMB1`) lifted Exact `mAP@50` (`0.1859 -> 0.2114`, `13.545 FPS`); `800×800` (`EXP_S7_COMB2_800`) lifted `mAP@75` (`0.0377`); causal `ByteTrack E3` reached `Exact F1 = 0.3913` (`-80%` duplicates, `-50%` confounders). Negative ablation `EXP_S7_DUAL_PERSON_GUARD` (external `YOLO26n` pedestrian veto) harmed genuine riders (`bicycle AP50` halved `0.3096 -> 0.1413`).

## 7. Final Model Selection
**Production Model Retained:** **`YOLO26n OpenVINO FP16 (640)`** + **`exp5_yolo26n_416 OpenVINO FP16`** + **`PP-OCRv4 (ov_gpu)`**. Experimental `UVH-26` replacement failed `8/9` quantitative gates (`NOT APPROVED FOR PRODUCTION INTEGRATION`) due to absent `V8+` training footage (`0` clips), `0.2114 < 0.45` exact `mAP@50`, and pedestrian confounders (`0` on production `YOLO26n`).

## 8. Hardware Acceleration
- Default `INTEL_GPU` runs 100% of Object Detection, Plate Detection, and PP-OCRv4 inference on `Intel(R) UHD Graphics` (`GPU.0`, `64` EUs).
- `AUTO` cleanly falls back to `CPU` if iGPU is absent or fails mid-stream (`test_intel_gpu_backend.py`); Stage 7E matched comparison demonstrated `12.23×` object-detector speedup (`448.08 -> 36.64 ms`) and `4.79×` full multi-plate E2E speedup (`2,776.61 -> 579.90 ms`) with exact detection/OCR parity.

## 9. API Architecture & 10. Frontend Architecture
Documented completely in [VISIONGUARD_AI_ARCHITECTURE.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/release/VISIONGUARD_AI_ARCHITECTURE.md). Stage 7B/C resolved corrupt video upload disk cleanup (`dest.unlink`), FastAPI `lifespan` pipeline cleanup (`runtime.close()`), configurable CORS (`VISIONGUARD_CORS_ORIGINS`), WebSocket unmount/camera-timer cleanup (`App.jsx`), tracker state derivation & live hardware pill (`LiveView.jsx`), and invalid `object_model` HTTP `400` enforcement (`backend/server.py`).

## 11. Testing Methodology & 12. Reproducibility
Post-release **Stage 7G** verified **`10/10` production test suites (`644.79 s`, AC `BatteryStatus=2`)**, **`8/8` Stage 7E reproducible demo scenarios (`59.63 s`, AC)**, missing/corrupt model rejection (`8/8` cases), `100%` immutable Phase 1–6 SHA-256 verification, bitwise repeatable `GPU.0` detections, and exact seeded (`seed=42`) Group D loss determinism.

## 13. Limitations & 14. Future Research Directions
Full disclosure in [VISIONGUARD_AI_LIMITATIONS.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/release/VISIONGUARD_AI_LIMITATIONS.md). Next authorized future milestone (strictly external to this release): collect & independently annotate `>= 29` diverse `V8+` Indian clips (day/night/rain/overhead/close-up + rare classes & pedestrians), execute `colab_uvh26_group_d_trainer.py` on Colab CUDA L4/A100 (`imgsz=800`, 15th `person` class + `yolo11l` distillation), export OpenVINO FP16 IRs, and re-test against all 9 integration gates before promotion.
