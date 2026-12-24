# VisionGuard AI — Phase 6 Known Limitations & Honest Disclosure (`KNOWN_LIMITATIONS.md`)

**Report Date:** `2026-12-24`  
**Phase Scope:** End-to-End Phase 6 Discovery, Evaluation, Optimization, Training Readiness & Application Validation

---

## 1. Dataset & Ground-Truth Limitations

1. **Zero `V8+` Unseen Video Clips (`0` clips on disk):**
   - All `13` `.mp4` files inside `datasets/` map by SHA-256 to `8` unique videos: `7` held-out evaluation clips (`V1–V7`, frozen permanently against training/tuning) plus `1` unannotated 4K daytime highway clip (`REF_P34_highway`, `299` frames).
   - **Consequence:** Group D model retraining on unseen Indian traffic footage (`>= 29` clips recommended) is **BLOCKED / NOT EXECUTED**. Un-retrained UVH-26 remains `NOT APPROVED FOR PRODUCTION INTEGRATION`.
2. **Absent & Low-Support Taxonomy Classes:**
   - **`tempo-traveller`:** `0` ground-truth instances in Stage 1 (`44` frames). Excluded (`N/A`) from macro mAP; observed `9` spurious false positives.
   - **`Others`:** `0` ground-truth instances in Stage 1 (`44` frames). Excluded (`N/A`) from macro mAP.
   - **`Mini-bus`:** Only `8` ground-truth instances across Stage 1 (`< 15` statistical support threshold). Flagged `low_support=true`; `0/8` exact TP (`5/5` localized instances absorbed into `Bus`).
3. **Environmental Blind Spots (Night, Rain, Glare):**
   - All `44` held-out Stage 1 frames represent clear/overcast daytime Indian traffic. No night low-light, rain, wiper-glare, or fog vehicle-detection validation clips exist in `V1–V7` (note: low-light synthetic/crop testing covered ANPR OCR under Phase F2.1.1/F2.1.2, not general highway object detection).
4. **Independent Human Second Reviewer Not Available:**
   - Per [reviewer_feedback.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/reviewer_feedback.json), `"independent_human_reviewer": "NOT AVAILABLE"`. Visual overlay QA was performed via multi-pass independent agent visual audits (`db0582fc...` Pass 1 `17` overlays, `0c12b71c...` Pass 2 `14` overlays, and Pass 3 direct verification `v1.1.2`). Automated/agent QA is explicitly distinguished from human independent annotation review.
5. **Tracking Ground Truth Limitation (`F-03`):**
   - No continuous clip-wide multi-frame identity GT (`IDF1`, `HOTA`, `MOTA`) exists across `V1–V7` (`3,035` frames) or `REF_P34` (`299` frames). Group E tracking improvements (`EXP-E3`) measure track fragmentation, label switch reduction (`-92.2%`), duplicate track pair suppression (`-84.0%`), and confirmed accuracy on the `44` Stage 1 frames.

---

## 2. Model & Training Hardware Limitations

1. **Production `YOLO26n` COCO Taxonomy Gap:**
   - The active production default (`yolo26n.xml`, OpenVINO FP16 `GPU.0`) uses COCO-80 classes (`car`, `motorcycle`, `bus`, `truck`) and maps neither auto-rickshaws (`Three-wheeler`: `0.0000` AP50; `79/312` misclassified as `car`, `225` missed) nor Indian commercial sub-types (`LCV`, `Van`, `Mini-bus`), while `src/object_detector.py` marks COCO `bicycle` as `is_vehicle=False`.
2. **Un-retrained `UVH-26` Production Gate Failures (`8/9` gates failed):**
   - Even with `EXP_S7_COMB1` / `COMB2_800` / `E3` optimizations, un-retrained `UVH-26` lacks a native `person` class (emitting `13–26` confounder FPs on pedestrians and fixtures over 44 frames), suffers fine-grained confusion (`Van`, `SUV`, `Hatchback`, `Sedan`), shows low tight localization (`Exact mAP@75 = 0.0303–0.0377` vs `>= 0.15` gate), fails `V6` close-up (`0.1224` exact F1) & `V7` overhead (`0.0000` exact F1) domain shifts, and fails naive external `YOLO26n` person-veto filtering (`bicycle AP50` halved `0.3096 -> 0.1413`).
3. **Local CUDA Hardware & Teacher Checkpoint Unavailable:**
   - Local machine has Intel Core i7-13620H + Intel UHD iGPU (`OpenVINO GPU.0`) and `torch 2.15.0+cpu` (`cuda=False`, `~3.13 s/frame` PyTorch CPU forward). Full 80-epoch `UVH-26` Group D retraining with `yolo11l.pt` teacher distillation (`yolo11l.pt` absent on disk) cannot run locally and requires an external CUDA GPU (Google Colab L4/A100).

---

## 3. Experimental, Hardware & Telemetry Caveats

1. **Historical Power-State Heterogeneity:**
   - Early Stage 2 hardware benchmarks (`performance_benchmark.json`) ran on battery (`BatteryStatus=1`, `70% -> 57%`), and Master Section 9/10 functional repeatability & post-fix 10-suite regression runs (`2026-12-24`) ran on battery (`BatteryStatus=1`). All **formal Stage 4, Stage 6 soak, and Stage 7 comparative GPU latency/FPS benchmarks** were verified under **AC power (`BatteryStatus=2`)**.
2. **Minor Cross-Stage Numerical Variations (Explained):**
   - Stage 2 vs Stage 7 `UVH-26` baseline matches identical `470` TPs and `815` FNs, differing by `-14` FPs (`789` vs `775`) solely due to Stage 7 applying `cv2.dnn.NMSBoxes` after `scale_boxes` clipping (`0.01` rank floor) vs Stage 2 pre-scale letterbox NMS (`0.005` rank floor).
   - OpenVINO `GPU.0` (`FP16`) vs PyTorch (`FP32` CPU) exhibits small quantization tolerances (`607/1265` detections `IoU >= 0.99`; `F1: 0.3695 vs 0.3712`), whereas repeated `GPU.0` runs on identical inputs are bitwise deterministic (`exact_bitwise_detection_match = true`).
3. **Non-Blocking Library Deprecation Warning:**
   - Ultralytics / PyTorch emits `FutureWarning: torch.distributed.reduce_op is deprecated` in tests inspecting live PyTorch objects (`test_f2_2_ocr_memory_hygiene.py`, `test_f2_4_1_session_lifecycle.py`). Logged verbatim without suppression.
