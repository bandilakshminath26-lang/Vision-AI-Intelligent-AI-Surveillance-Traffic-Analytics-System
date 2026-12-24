# VisionGuard AI — Hugging Face UVH-26 & Dual-Detector Integration Report

**Date:** `2026-12-24`  
**Source Repository:** `https://huggingface.co/iisc-aim/UVH-26`  
**Checkpoint:** `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` (`57,142,241` bytes, SHA-256 `12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150`, matched Hugging Face LFS hash)  
**Architecture:** `YOLOv11-S` (Majority Voting, 14 Indian Vehicle Classes) paired optionally with `YOLO26n` (COCO People + General Objects)

---

## 1. Summary of Integration

Integrated `UVH-26-MV-YOLOv11-S` into VisionGuard AI across the model loader, dual-detector fusion, OpenVINO FP16 Intel GPU/CPU runtime, ByteTrack/BoT-SORT tracking, semantic telemetry counters, FastAPI settings API, and the Pure Black + Graphite + Gold React dashboard — while **preserving all existing capabilities (`YOLO26n`, ANPR, OCR, ByteTrack, FastAPI/WebSocket endpoints)**.

Per Section 7 acceptance governance (*"Do not change the default production model until the new model passes the required acceptance gates"*), **`YOLO26n (Existing)` remains the safe default** (`object_model = "auto"`) while **`UVH-26 YOLOv11-S`** (`uvh26`) and **`Dual Detector (UVH-26 + YOLO26n)`** (`uvh26_dual`) are fully selectable in Live View and Settings.

---

## 2. Implemented Architecture

### 2.1 Detector A — `UVH-26 YOLOv11-S` (`src/object_detector.py`)
- Preserves the exact 14 Hugging Face classes loaded from checkpoint `model.names`:  
  `{0: Hatchback, 1: Sedan, 2: SUV, 3: MUV, 4: Bus, 5: Truck, 6: Three-wheeler, 7: Two-wheeler, 8: LCV, 9: Mini-bus, 10: tempo-traveller, 11: bicycle, 12: Van, 13: Others}`.
- Assigns `is_vehicle=True` to all 13 motorized UVH-26 classes (excluding `bicycle`, matching COCO bicycle exclusion from ANPR plate cropping).
- Runs `iou=0.60, agnostic_nms=True` plus vectorized `filter_uvh26_duplicates_and_slivers()` (`D4Fix` intra-group/same-class duplicate suppression with Small-VRU protection and border-sliver removal).

### 2.2 Detector B + Fusion — `DualObjectDetector` (`src/object_detector.py`)
- **Detector A (`vehicle_detector`):** Runs UVH-26 (`OpenVINO FP16 GPU.0` in `INTEL_GPU`/`AUTO` mode, `.pt` in `CPU` mode) for the 14 Indian vehicle categories.
- **Detector B (`general_detector`):** Runs `YOLO26n` for `person` (`class_id=0`) and general non-vehicle COCO objects (`traffic light`, `handbag`, etc.).
- **Anti-Duplicate Fusion (`_combine_detections`):** Drops Detector B's generic motorized COCO vehicle predictions (`{2: car, 3: motorcycle, 5: bus, 7: truck}`) and deduplicates overlapping `bicycle` predictions (`IoU >= 0.45`) so an auto-rickshaw (`Three-wheeler`) never emits competing `car` or `truck` duplicate boxes.
- **Unified Tracking (`DualObjectDetector.track_frame`):** Feeds fused detections cleanly through Ultralytics' `BYTETracker` / `BOTSORT` using disjoint tracker class IDs (`0..13` for UVH-26, `100+cid` for YOLO26n) so vehicles and pedestrians keep persistent track IDs in one unified stream.

### 2.3 Pipeline, Semantic Counters & Frontend (`src/pipeline.py`, `src/image_processor.py`, `backend/server.py`, `frontend/`)
- Fixed integer `class_id` collision across taxonomies via `classify_detection_bucket()` so UVH-26 `class_id=0` (`Hatchback`) counts cleanly under `cars` / `vehicles` (never under `people`), `Three-wheeler` counts under `three_wheelers` and `vehicles`, and `People Search` / `Vehicle Search` filter by semantic class names.
- Extended `SettingsPayload`, `VisionGuardRuntime`, `LiveView.jsx`, and `SecondaryViews.jsx` (`SettingsView`) with **YOLO26n (Existing)**, **UVH-26 YOLOv11-S**, and **Dual Detector (UVH-26 + YOLO26n)** selectors plus live display of Active Model, Architecture, Device, Latency, Detection FPS, and Model Loading Status in the Pure Black + Graphite + Gold theme.
- Corrupted checkpoints and missing OpenVINO IR directories fail cleanly with `HTTP 400` / exceptions — zero silent fallback to another model.
