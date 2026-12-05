# System Architecture Specification — AI VisionGuard

> **In Simple Terms:** AI VisionGuard splits visual understanding into four clear stages—spot general road users (`ObjectDetector`), track their IDs across time (`ObjectTracker`), zoom into vehicle bumpers to locate license plates (`PlateDetector`), and clean up the plate image before reading text (`NumberPlateOCR`). Everything connects cleanly to a React + FastAPI web dashboard locally, or a standalone GPU notebook in Google Colab.

## 1. End-to-End Pipeline Flow

Every input—uploaded photo (`JPG`, `JPEG`, `PNG`, `WebP`), uploaded video (`MP4`, `AVI`, `MOV`), or browser webcam frame—passes through orientation-safe loading before entering `AIVisionPipeline.process_frame()`.

![Diagram 1: Overall 10-stage AI Vision System Architecture](../results/graphs/diagrams/diag_01_overall_system.png)

| Stage | Module / Function | Input | Output | Plain-English Role |
| --- | --- | --- | --- | --- |
| 1. Image Prep | `src/object_detector.py` (`load_image_bgr`) | Path / Array / PIL | Upright BGR uint8 image | Fixes rotated smartphone EXIF photos automatically before inference. |
| 2. General Detection | `src/object_detector.py` (`ObjectDetector`) | BGR frame | `List[DetectedObject]` | Detects 80 COCO classes (`YOLO26n/s` or `YOLO11n/s/m`) and flags vehicles. |
| 3. Multi-Object Tracking | `src/object_tracker.py` (`ObjectTracker`) | Frame + YOLO detections | Persistent `track_id`s | Tracks each person/vehicle across frames via ByteTrack or BoT-SORT. |
| 4. Plate Localization | `src/plate_detector.py` (`PlateDetector`) | Frame + vehicle boxes | `List[DetectedPlate]` + crops | Runs batched custom Indian plate detection (`YOLO26s best.pt`) inside +8% padded vehicle ROIs plus full-frame fallback. |
| 5. Enhancement & OCR | `src/ocr_engine.py` (`NumberPlateOCR`) | Plate crop BGR | `OCRResult` + status | Lanczos upscaling, Canny deskew, LAB CLAHE, row-sorted PP-OCRv4 (`det_limit_type='max'`), HSRP filtering, and `Confirmed`/`Uncertain`/`Unreadable` status. |
| 6. Geometry Link & Cache | `src/object_tracker.py` | Plates + tracked vehicles | Verified links + cache | Links plates inside vehicle bumpers (`containment >= 0.65`) and locks plate strings via weighted voting so OCR is skipped on subsequent frames. |
| 7. Rendering & API | `src/image_processor.py`, `backend/server.py`, `frontend/` | `FrameResult` | Annotated UI / MP4 / CSV | Draws colored boxes, tracking IDs, plate thumbnails, analytics charts, and streams updates over WebSocket. |

## 2. Selectable Operating Presets (`PROCESSING_MODE_CONFIGS`)

Because running multiple C++ inference runtimes (`OpenVINO TBB + PyTorch libomp + ONNX Runtime`) in the same process caused thread-pool contention, VisionGuard pins OpenMP idle behavior (`OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0`) and offers three contention-free execution modes selectable live in the dashboard:

| Mode | COCO Detector | Plate Detector | Image Size | OCR Mode | Best Used For |
| --- | --- | --- | --- | --- | --- |
| **Accuracy** | `yolo26s.pt` | `models/number_plate/best.pt` | 960 / 416 | Dual-pass (`det_limit=384`, enhanced + plain) | Inspecting complex scenes or auditing small/difficult plates. |
| **Balanced (Default)** | `yolo26n.pt` | `models/number_plate/best.pt` | 640 / 416 | Fast early-exit (`det_limit=320`) | Daily mixed image, video, and live webcam workloads. |
| **Real-Time** | `yolo26n.pt` | `best_416.onnx` (`YOLO26n`) | 416 / 416 | Single-candidate fast OCR (`320 max`) | Lowest CPU latency and smoothest webcam/video FPS. |

## 3. Subsystem Architecture Diagrams

![Diagram 2: COCO Object Detection Pipeline](../results/graphs/diagrams/diag_02_object_detection.png)

![Diagram 3: Custom Indian Number Plate Detection](../results/graphs/diagrams/diag_03_plate_detection.png)

![Diagram 4: Plate Enhancement & PP-OCRv4 Workflow](../results/graphs/diagrams/diag_04_ocr_workflow.png)

![Diagram 5: Multi-Object Tracking & Geometry Association](../results/graphs/diagrams/diag_05_tracking_workflow.png)

## 4. Input Workflows, Dashboard & Controlled Human-in-the-Loop (HITL)

![Diagram 6: Image Workflow](../results/graphs/diagrams/diag_06_image_workflow.png)

![Diagram 7: Video Workflow](../results/graphs/diagrams/diag_07_video_workflow.png)

![Diagram 8: Live Camera Capture Workflow](../results/graphs/diagrams/diag_08_live_camera_workflow.png)

![Diagram 9: Module Dataflow](../results/graphs/diagrams/diag_09_module_dataflow.png)

- **VisionGuard Web Dashboard (`backend/server.py` + `frontend/`):** Serves Live View, Analytics (confidence histograms, stage latency breakdown), People/Vehicle/Plate Search, Reports, Recordings, and Settings on `http://127.0.0.1:8080`. Live webcam streaming uses a non-blocking latest-frame drop-oldest WebSocket slot so slow frames never pile up in memory.
- **Controlled HITL Curation:** Uncertain or misread plates can be flagged from the UI (`/api/hitl/flag`). Samples enter a pending human review queue and move into versioned `datasets/hitl_curated/v1/` only after explicit human approval—never mutating model weights silently.

## 5. Coordinate Geometry & Measured Subsystem Summary

To avoid linking a license plate to a neighboring vehicle in heavy traffic, `associate_plate_to_vehicle()` checks asymmetric containment (`Area(Plate ∩ Vehicle) / Area(Plate) >= 0.65`) and vertical lower-body alignment (`0.15 <= rel_y <= 1.05`). ROI detections at offset `(rx1, ry1)` shift cleanly back into global image coordinates `(bx1 + rx1, by1 + ry1, ...)` and merge via `IoU >= 0.45` NMS.

| Subsystem | Measured Performance (Local Intel i7-13620H CPU) | Deployment / GPU Notes |
| --- | --- | --- |
| General Detector | `yolo26n`: mAP@50=0.5745, mAP@50-95=0.4155, 63.96 ms | Google Colab T4 GPU supports `yolo26s/m` in real time with FP16. |
| Plate Detector | `exp6_yolo26s_416_sgd`: IURS Test mAP@50=0.9162, DataCluster mAP@50=0.6241 | Saved at `models/number_plate/best.pt` plus ONNX/OpenVINO exports. |
| OCR Engine | Fast Early-Exit (`320 max`): 21/25 (84.0% exact), CharAcc=95.2%, Mean=800.9 ms | Includes HSRP (`IND`, `SUZUKI`, `AA20...`) filtering and blur/size gates. |
| MOT & Cache | ByteTrack IDF1=0.8849, MOTA=0.7398, ID Switches=0 | Track voting skips redundant OCR passes once confidence weight accumulates. |
| End-to-End 8 MP Scene | Real-Time: 2779.9 ms (2.37x warm / 12.6x cold speedup) | Single-plate scenes run in ~885–1245 ms in Balanced mode. |
