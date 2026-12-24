# VisionGuard AI — Phase 6, Stage 2: Independent Detector Evaluation Protocol

## 1. Objective, Preflight & Immutability

This protocol governs the reproducible, read-only execution of **Phase 6 Stage 2: Independent Object Detection Evaluation & Benchmarking** comparing:
- **Primary Candidate:** **UVH-26 (`UVH-26-MV-YOLOv11-S`)** — 14-class Indian highway/urban vehicle detector (`YOLOv11-S`, `Detect` head).
- **Reference Production Baseline:** **YOLO26n (`yolo26n.pt` / `yolo26n_640_openvino_model`)** — 80-class COCO general detector currently deployed in VisionGuard production (`src/pipeline.py` Balanced preset + `src/object_detector.py`).

### Preflight Integrity Check Note
- Stage 1 canonical dataset: [phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json) (`v1.1`, final QA revision `1.1.2`, `44` frames, `1,285` vehicles, `58` ignore regions, `97` confounders, `0` errors / `0` warnings).
- Stage 1 integrity manifest location: `evaluation/uvh26/phase6/manifests/stage1_integrity_manifest.json` (while the prompt referenced `annotations/stage1_integrity_manifest.json`, the frozen Stage 1 manifest sits under `manifests/`, and all `60` Stage 1 deliverables plus `277` protected Stage 0 files are verified before and after Stage 2 execution).
- Never modify Stage 1 annotations, Pilot annotations, model checkpoints/IR files, Phase 3–5/Audit history, or `src/`/`backend/`/`frontend/`/`requirements.txt`.

---

## 2. Detector Configurations & Preprocessing Differences

1. **UVH-26 Primary Configuration (`Phase 5 G4`):**
   - Checkpoints: `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` & `evaluation/uvh26/intel_gpu/UVH-26-MV-YOLOv11-S_openvino_model/UVH-26-MV-YOLOv11-S.{xml,bin}` (FP16 IR, `[1,3,640,640] -> [1,18,8400]`).
   - Runtime / Device: OpenVINO `GPU.0` (`PERFORMANCE_HINT=LATENCY`, priority hints; PyTorch `.pt` FP32 CPU evaluated for quantization/runtime parity).
   - Preprocessing: `LetterBox((640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)`, `BGR->RGB`, `CHW`, `/255.0 float32`.
   - Operating Baseline: `conf=0.10`, `iou=0.60`, `agnostic_nms=True`, `max_det=1000` (with `D4_Spatial`, `agnostic_nms=False`, and `conf=0.25/iou=0.45` evaluated cleanly as diagnostic comparison arms).
2. **YOLO26n Production Reference Configuration:**
   - Checkpoints: `models/object_detection/yolo26n.pt` & `models/object_detection/yolo26n_640_openvino_model/yolo26n.{xml,bin}` (`[1,3,640,640] -> [1,84,8400]`, OpenVINO compiles to FP16 on `GPU.0`; production `Balanced` uses `imgsz=640`, `conf=0.25`, `iou=0.45`, `agnostic_nms=False`, `max_det=300`).
   - Preprocessing Differences Documented: Static OpenVINO IR requires square `640×640` (`auto=False`), whereas PyTorch `.pt` Ultralytics `.predict()` defaults to rectangular `LetterBox(auto=True, 384×640)` on landscape frames. Both OpenVINO `GPU.0` (`auto=False`) and PyTorch FP32 (`rect=False` & `rect=True`) are evaluated transparently without forcing artificial modifications.
   - COCO Vehicle Filtering:
     - Production `VEHICLE_CLASS_IDS` (`src/object_detector.py`): `{2: car, 3: motorcycle, 5: bus, 7: truck}` (`is_vehicle=True`).
     - Expanded road-vehicle evaluation also includes `{1: bicycle}` (`ALL_ROAD_CLASS_IDS` bicycle mapped to `two_wheeler`), and `{0: person}` is retained separately for non-vehicle confounder attribution.

---

## 3. Taxonomy Alignment & Evaluation Rules

- **UVH-26 14-Class Exact Evaluation:** Evaluated natively against canonical IDs `0..13`.
  - **`tempo-traveller` (`0` GT) & `Others` (`0` GT):** Explicitly marked `"N/A"` and excluded from macro `mAP` / Recall / F1 denominators (never reported as `AP=0` failure); any spurious FPs emitted on those labels are tracked separately.
  - **`Mini-bus` (`8` GT):** Flagged `low_support: true` (`< 15` instances); reported separately from `well_supported_11` (`support >= 15`).
- **Coarse-Group Cross-Model Alignment:**
  - `passenger_vehicle`: `{Hatchback, Sedan, SUV, MUV, Van}` (`432` GT) ← YOLO26n `2: car`.
  - `two_wheeler`: `{Two-wheeler, bicycle}` (`378` GT) ← YOLO26n `3: motorcycle`, `1: bicycle`.
  - `three_wheeler`: `{Three-wheeler}` (`312` GT) ← **Unrepresented in COCO-80** (no YOLO26n class maps here natively).
  - `heavy_commercial`: `{Bus, Truck, LCV, Mini-bus, tempo-traveller}` (`163` GT) ← YOLO26n `5: bus`, `7: truck`.
  - **Fair Comparison Scopes for YOLO26n vs UVH-26:** Report (a) all `4` coarse groups (`1,285` GT, quantifying the real-world gap from missing `Three-wheeler`), (b) the **3 COCO-representable coarse groups (`973` GT, excluding `three_wheeler`)**, and (c) **class-agnostic vehicle localization (`IoU >= 0.50` across all `1,285` GTs)** which reveals whether YOLO26n localizes auto-rickshaws under wrong COCO classes (e.g., `car`).
- **COCO 1-to-1 Matching & Metrics:**
  - Confidence-descending greedy 1-to-1 matching per frame and label across all `10` IoU thresholds `0.50, 0.55, ..., 0.95`.
  - Ranked `AP@50`, `AP@75`, and `mAP@50:95` use un-censored confidence rankings (`conf >= 0.005`, `max_det=3000`).
- **Ignore Regions & Ambiguity (`annotation_guidelines.md v1.1` Section 7):**
  - Unmatched predictions overlapping any `ignore_region` with `IoA = area(pred ∩ ignore) / area(pred) >= 0.50` are excluded from FP counts (`FP_IGNORED`); both ignore-aware (primary) and raw un-ignored counts are preserved.
  - `ambiguous=True` (`304`) vs `ambiguous=False` (`981`) GTs are evaluated separately for Recall, Mean IoU, and `candidate_classes` agreement without altering canonical exact-class AP.
- **Controlled Confidence & NMS Sweep:** `[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]` across NMS IoU `[0.45, 0.50, 0.55, 0.60, 0.65, 0.70]`, clearly separating diagnostic sweeps from predefined operating configurations.
