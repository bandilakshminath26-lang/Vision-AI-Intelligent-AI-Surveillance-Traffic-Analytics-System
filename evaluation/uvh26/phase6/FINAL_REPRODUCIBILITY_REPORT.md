# VisionGuard AI — Final Reproducibility Verification Report (`FINAL_REPRODUCIBILITY_REPORT.md`)

**Verification Date:** `2026-12-24`  
**Primary Automated Check Output:** [master_validation_results.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/master_validation_results.json)  
**Post-Fix Test Run Output:** [master_final_regression.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/master_final_regression.json)

---

## 1. Reproducibility Pillars Summary (`9/9` Audited)

| Pillar | Status | Measured Evidence & Variance |
| :--- | :---: | :--- |
| **1. Dataset Reproducibility** | **PASS** | `phase6_detection_gt_v1.json` <-> `phase6_detection_gt_v1_coco.json` <-> `dataset_statistics_and_class_distribution.json` agree bit-for-bit (`1,285` vehicles, `58` ignores, `97` confounders, `0` errors / `0` warnings). |
| **2. Split Reproducibility** | **PASS** | Deterministic SHA-256 video dedup collapses `13` `.mp4` files -> `8` unique streams; Stage 1 `44` frames are `100%` disjoint from all `10` Phase 5 frames (`phase5_disjoint = True`); `assert_zero_holdout_leakage()` blocks training access programmatically. |
| **3. Training Reproducibility** | **PASS WITH LIMITATIONS** | Seeded loss math (`seed=42`) reproduced exact values across independent runs (`hier=599.478577`, `nwd=0.895399`, `distill=35.748207`) and 1-epoch COCO dry run completed (`last.pt = 5,457,434 bytes`). Full 80-epoch `V8+` training remains `BLOCKED` due to `0` `V8+` clips & CPU-only local torch. |
| **4. Evaluation Reproducibility** | **PASS** | Consecutive Stage 1/6 parity tests (`0` box diffs, `0` class diffs, `0.0 px` max bbox diff on `EXP-COMB1 + E3`) plus repeated production pipeline evaluations reproduce exact counts. |
| **5. Model Loading** | **PASS** | OpenVINO IR + PyTorch checkpoints verify unchanged SHA-256 hashes; missing `.pt`, missing IR dir, corrupt `.pt`, corrupt IR dir, and unknown `/api/settings` `object_model` names all fail deterministically with clean exceptions / HTTP `400`. |
| **6. Inference Consistency** | **PASS (QUANTIFIED TOLERANCE)** | Same-backend repeated `GPU.0` inference achieves **`exact_bitwise_detection_match = True`**. Expected cross-backend precision delta (`OpenVINO FP16 GPU.0` vs `PyTorch FP32 CPU`) is explicitly measured in Stage 2 (`607/1265` detections within `IoU >= 0.99`, `98.74%` within `IoU >= 0.90`, `F1: 0.3695 vs 0.3712`), and CPU fallback parity in Stage 7 (`45 == 45` detections on `V1_F0030`). |
| **7. Metrics Consistency** | **PASS** | Reconciled both historical discrepancies across disk artifacts (Section 2 below). |
| **8. Artifact Integrity** | **PASS** | Stages 0–7 manifests + `FINAL_INTEGRITY_MANIFEST.json` cryptographically confirm immutable files remain untouched. |
| **9. Configuration Completeness** | **PASS** | `PROCESSING_MODE_CONFIGS` (`accuracy`, `balanced`, `realtime`), OpenVINO static OCR/detector shapes, Group A/B/C/D/E YAML/JSON configs, and `SettingsPayload` constraints are fully persisted and tested. |

---

## 2. Explicit Discrepancy Resolutions

1. **Stage 1 Vehicle Count (`1,283` vs `1,285`):**
   - Historical Pass 2 QA (`version 1.1.1`) held `1,283` vehicles.
   - Final Stage 1 QA (`version 1.1.2`, verified in `phase6_detection_gt_v1.json["revision_history"][3]` and `reviewer_feedback.json`) removed `1` ghost false positive (`V1_F0300_A020`), split `1` occluded Hatchback behind `V1_F0600_A036` LCV (`+1`), added `1` missed Two-wheeler (`V1_F0120`, `+1`), and separated left-lane cars in `V1_F0500` (`+1`) -> net `+2` = **`1,285` vehicles**, matching `phase6_detection_gt_v1_coco.json` and `dataset_statistics_and_class_distribution.json` 100%.
2. **Stage 2 vs Stage 7 `UVH26_BASE_640` Prediction Count (`1,265` vs `1,251`):**
   - Both runs evaluate identical checkpoint `UVH-26-MV-YOLOv11-S.xml` at `conf=0.10, iou=0.60, agnostic_nms=True` on OpenVINO `GPU.0` FP16 and produce **identical `TP = 470` and `FN = 815`**.
   - The `-14` FP delta (`789 -> 775` countable FPs; `mAP50: 0.1865 -> 0.1859`) occurs strictly because Stage 2 executed `cv2.dnn.NMSBoxes` inside raw `640×640` letterbox space with Ultralytics `LetterBox` (`0.005` ranked floor), whereas Stage 7 executed `cv2.dnn.NMSBoxes` *after* `scale_boxes` clipping onto original image space using `letterbox_hw` (`0.01` ranked floor).
