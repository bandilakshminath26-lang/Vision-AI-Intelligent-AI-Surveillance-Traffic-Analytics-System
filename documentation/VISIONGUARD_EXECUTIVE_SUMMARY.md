# VisionGuard — Executive Status Summary

**Audit Date:** December 6, 2026  
**Project Root:** `AI-VISION-SYSTEM/` (managed via Python `3.11.18` `.venv` at workspace root)  
**Overall Stage:** **Late-Stage Prototype / Pre-Production Beta (~70% complete toward a full production surveillance product)** — core AI vision pipeline and Intel iGPU acceleration are working and validated locally, while data persistence, security/API hardening, cross-domain Indian plate recall, and CPU-bound OCR speed remain the primary gaps.

---

## 1. What VisionGuard Currently Does

VisionGuard is a local browser-and-server computer vision application built with **FastAPI**, **WebSockets**, **React 19**, and **OpenVINO/Ultralytics YOLO**. It analyzes **uploaded photos**, **uploaded videos**, and **browser webcam feeds** to:
1. Detect 80 general object classes (focusing on people, cars, motorcycles, buses, trucks, bicycles, traffic lights, and stop signs).
2. Assign persistent multi-object tracking IDs across video/camera frames.
3. Localize Indian vehicle license plates inside vehicle regions (with full-frame fallback).
4. Read and validate Indian registration strings (e.g., `KL35F4337`, `TN18D1866`, `KL34A465`), link plates geometrically to vehicles, export annotated H.264 MP4s and CSV logs, and queue flagged detections for human review (Human-in-the-Loop).

---

## 2. Which AI Models Are Used (Verified Active vs. Benchmarking)

| Role | Production Model | Execution Runtime | Notes |
|---|---|---|---|
| **General Objects** | **YOLO26n** (`640px` Balanced, `416px` Real-Time) & **YOLO26s** (`640px` Accuracy) | **Intel UHD Graphics (`OpenVINO GPU.0 FP16`)** by default | Legacy `YOLO11n/s/m` & `RT-DETR-L` remain offline benchmark/override weights only. |
| **Indian Number Plates** | Custom-trained **`exp5_yolo26n`** (`balanced`/`realtime`) & **`exp6_yolo26s`** (`accuracy`) | **Intel UHD Graphics (`OpenVINO GPU.0 FP16`)** by default | Trained on leakage-free IURS NPDS-v2 (`25%` subset, `3` epochs locally on CPU). |
| **OCR Text Recognition** | Pretrained **PaddleOCR PP-OCRv4 ONNX** via `rapidocr-onnxruntime` | **Intel Core i7 CPU (`ONNX Runtime CPUExecutionProvider`)** | Runs 3 ONNX stages (`det`, optional `cls`, `rec`) with a **6,625-class Chinese+English dictionary**. |
| **Multi-Object Tracking** | **ByteTrack** (default) or **BoT-SORT** via Ultralytics + `lapx` | **CPU** | Temporal voting cache locks confirmed plates across frames to skip redundant OCR calls. |
| **Unused Experimental Classifier** | `MobileNetV3-Large` (`imagenet_vehicle23_mobilenetv3.pt`) | Offline script only | Not connected to VisionGuard inference server (`exp_coco_and_imagenet.py` only). |
| **Legacy Prototype UI** | 3-tab **Gradio** app (`src/app.py`) | Unused by FastAPI server | Retains stale `yolo11n.pt` default for optional Colab/fallback launch. |

---

## 3. What Is Fully Working (Verified by Live Inspection & Tests)

- **Default Intel Integrated GPU Acceleration (`INTEL_GPU`)**: Both YOLO26 object detection and custom plate detection genuinely execute on `OpenVINO GPU.0 FP16` (verified via compiled `EXECUTION_DEVICES` telemetry and live `GET http://127.0.0.1:8080/api/health`).
- **End-to-End Inference Speedups (`balanced` & `realtime`)**:
  - `balanced` 75-frame H.264 video: `0.74 FPS` mean CPU -> **`5.95 FPS` mean / `8.37–8.64 FPS` steady Intel GPU** (~`8–10x` speedup).
  - `realtime` 75-frame video: `0.91 FPS` CPU -> **`12.42 FPS` Intel GPU** (`13.6x` speedup).
  - `balanced` mixed-resolution image median latency: `1,794.1 ms` CPU -> **`150.9 ms` Intel GPU** (`11.9x`).
- **10-Minute Sustained Thermal & Memory Stability**: Processed **4,344 frames over 600.0s uninterrupted** on battery (`BatteryStatus=1`) with **`0` errors**, `fallback_used=false`, peak process RSS `1,053.1 MB`, and final checkpoint `9.25 FPS`.
- **Accuracy & OCR Parity Under Intel GPU**: Zero meaningful accuracy degradation (`yolo26s` COCO mAP@50 `0.6675 -> 0.6669`; IURS test `exp5` mAP@50 `0.8775 -> 0.8781`; `84.0%` OCR exact match / `4.76%` CER on 25 DataCluster crops; `8/8` and `10/10` vehicle-plate associations preserved).
- **Dashboard & Export**: React SPA (`frontend/dist/`), WebSocket video streaming with browser-playable H.264 MP4 download, CSV export (`/api/export/csv`), and strict runtime CPU fallback (`AUTO`) all pass automated checks.

---

## 4. Main Bottlenecks & What Is Incomplete or Problematic

1. **Biggest Performance Bottleneck — CPU-Bound OCR**: Even with both neural detectors running on Intel GPU at `~13–50 ms/frame`, **RapidOCR PP-OCRv4 executes entirely on CPU** (`CPUExecutionProvider`) using a heavyweight 6,625-character multilingual dictionary. On dense multi-plate or large scenes (`accuracy` mode or 12MP images), CPU OCR dominates runtime (`562 ms/frame` on video, `2,818 ms/img` on stills), causing `accuracy` 75f video on iGPU (`81.98s`) to trail CPU (`73.90s`).
2. **Zero Database Persistence**: There is **no database** (no SQLite/Postgres). All detection counts, plate logs, alerts, analytics history, and settings reset when the server restarts. HITL curation stores flat JSON files (`datasets/hitl_curated/` has `0` verified samples on disk).
3. **External Cross-Domain Plate Recall Gap (`46.2%–50.0%`)**: Because plate detectors (`exp1–exp6`) were trained on `25%` (`629` images, `3` epochs) of `640×640` grayscale Roboflow frames, recall drops sharply on high-resolution color Indian street scenes (`mAP@50` `0.9162` on IURS vs `0.6241` on DataCluster RGB). Small-crop OCR also hits only `50%` exact match.
4. **Live Browser Camera & UI Bugs**: Live camera streaming was verified via FastAPI WebSocket API mocks, not real hardware browser E2E automation; React Chart 4 silently drops all YOLO26 bars due to a mismatched JSON key (`yolo26_coco_models` vs `coco_yolo26_comparison`); changing the backend URL in Settings doesn't reconnect the WebSocket.
5. **Security & Upload Hardening Missing**: No authentication, permissive wildcard CORS with credentials enabled, no upload byte limits, unhandled `500` crash on corrupt uploaded images, and documentation files in `documentation/*.md/*.pdf` are out of date relative to the new Phase D Intel GPU implementation.

---

## 5. Recommended Next Steps (Phase E Priorities)

1. **Immediate Fixes (P0/P1)**: Fix the React Chart 4 key & WebSocket URL reconnect bugs, add SQLite persistence + upload size/decode validation + safe CORS defaults, and repair `server.py` lock gaps & `source_status` post-stream state.
2. **Close Domain & Speed Bottlenecks (P1/P2)**: Fine-tune plate detectors (`100%` IURS + color Indian plates/HITL on GPU with dynamic batch IR export) and accelerate/specialize OCR (e.g., compile PP-OCRv4 ONNX onto OpenVINO CPU/GPU INT8/FP16 or train an alphanumeric `[A-Z0-9]` recognizer).
3. **Refresh Docs & Browser E2E Tests (P2)**: Regenerate PDFs/README to document Phase D Intel GPU activation and add real browser + long-video regression tests.
