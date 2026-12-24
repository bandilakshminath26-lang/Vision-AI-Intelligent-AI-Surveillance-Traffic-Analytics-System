# VisionGuard AI — Release Architecture Specification (`VISIONGUARD_AI_ARCHITECTURE.md`)

**Release Version:** `1.0.0` (Phase 7 Production Handoff)  
**Active Default Stack:** `YOLO26n OpenVINO FP16 (640)` + `ByteTrack` + `exp5_yolo26n_416 OpenVINO FP16` + `PP-OCRv4 OpenVINO (ov_gpu)`

---

## 1. End-to-End System Topology

```text
  [React 19 + Tailwind + Recharts SPA]  (frontend/src/ -> compiled frontend/dist/)
         |  REST (/api/health, /api/state, /api/infer/image, /api/upload/video, /api/settings, /api/hitl/*, /api/export/csv)
         v  WebSocket (/ws/stream -> stream_video, camera_frame, reset_camera, stop)
  [FastAPI + Uvicorn Server (backend/server.py)]
         |  VisionGuardRuntime (RLock + Lock, lifespan cleanup, BytesIO memory decode, per-camera slot isolation)
         v
  [AIVisionPipeline (src/pipeline.py)]  (idempotent .close(), weakref ImageProcessor/VideoProcessor)
     ├── Accel Resolver (src/accel_backend.py)  --> INTEL_GPU (strict GPU.0) | AUTO (GPU -> explicit CPU fallback) | CPU
     ├── ObjectDetector (src/object_detector.py) --> YOLO26n OpenVINO FP16 (640, E2E [1,300,6]) / Accuracy: YOLO26s
     ├── ObjectTracker  (src/object_tracker.py)  --> ByteTrack / BoT-SORT + TrackPlateState signature/retry cache
     ├── PlateDetector  (src/plate_detector.py)  --> exp5_yolo26n_416_sgd / exp6_yolo26s_416_sgd (ROI batch + selective fallback)
     └── NumberPlateOCR (src/ocr_engine.py)      --> PP-OCRv4 OpenVINO GPU.0 static buckets (det: 192x352/352x352/416x416, rec: 48x320/48x480)
```

---

## 2. Backend Architecture (`backend/server.py`)

- **Memory-Safe Upload & Decoding:** `_decode_uploaded_image_bgr()` decodes bytes cleanly in RAM (`io.BytesIO` + `ImageOps.exif_transpose` + OpenCV fallback + optional HEIF lookup) preventing concurrent same-filename races. `POST /api/upload/video` cleans up failed/corrupt uploads (`dest.unlink(missing_ok=True)`).
- **Concurrency & Lifecycle:**
  - `VisionGuardRuntime` separates inference serialization (`_infer_lock: RLock`) from state reads (`_lock: Lock`).
  - `update_settings()` validates `accel_backend` and `_resolve_object_weights(object_model)` BEFORE detaching/closing `self.pipeline`, rolls back safely on initialization errors, and `@asynccontextmanager lifespan` invokes `runtime.close()` on server shutdown.
  - Configurable CORS origins via `VISIONGUARD_CORS_ORIGINS` (defaults to `*` for local/Colab flexibility).
- **WebSocket Streaming (`/ws/stream`):**
  - Video mode decodes sequential frames (`max_stream_dim=960` CPU/iGPU), streams frame-by-frame previews/telemetry, and writes annotated `.mp4` recordings (`/api/recordings/...`).
  - Live browser webcam uses bounded per-camera queues (`cam_slots`) dropping older waiting frames when overloaded while accurately tracking `received`, `dropped`, and `analyzed` counts and isolating `reset_camera(cam_id)` state cleanly.

---

## 3. Frontend Architecture (`frontend/`)

- **UI Technology:** React `19.3.1`, Vite `8.4.0`, Tailwind CSS `4.3.5`, Lucide React, Recharts `3.11.3`.
- **Views (`App.jsx`, `TopHeader.jsx`, `Sidebar.jsx`, `LiveView.jsx`, `SecondaryViews.jsx`):**
  - **Live Monitoring:** Annotated canvas (`object-contain`), drag-and-drop image/video picker (`.jpg/.png/.webp/.bmp/.heic/.mp4/.mov/.mkv`), derived `ByteTrack`/`BoT-SORT` tracker selector, `1x/2x/4x` stride, `Accuracy / Balanced / Real-Time` switcher, live `HW:` active-backend pill linking to Settings, stage latency telemetry (`Obj • Plate • OCR`), scoped `8`-card counters (`Current Frame` vs `Unique Tracked`), `Recent Detections` with `Track ID`, `Number Plate Recognition` with `Confirmed / Uncertain / Unreadable` status & Plate Inspector HITL modal.
  - **Secondary Tabs:** `Connected Input Pipelines`, `Real-Time & Benchmark Analytics` (5 live Recharts visualizations + CSV export), `Alerts`, `Recordings`, `Search Gallery` (People / Vehicles / Plates), `Reports`, and `Settings + HITL Review Queue`.

---

## 4. Acceleration & Memory Hygiene (`src/accel_backend.py`, `src/ocr_engine.py`)

- **OpenVINO Static Bucketing (OCR E5B):** Eliminates dynamic Intel GPU kernel recompiles & silent CPU fallbacks (`det_gpu_coverage=100%`, `rec_gpu_coverage=100%`, `ort_cpu_calls=0`, `rejected_shapes=0`). Uses shared `ov.Core` instance per engine, thread-local preprocessing buffers, and `6,625`-character PP-OCRv4 CTC dictionary.
- **Deterministic Cleanup (Phase F2.4-1):** `ImageProcessor` and `VideoProcessor` hold `weakref.ref` to `AIVisionPipeline`; `.close()` is idempotent, thread-safe with active inference waiting, and releases all `ov.Core` / `ov.InferRequest` handles without requiring `gc.collect()`.

---

## 5. Experimental Isolation (`evaluation/uvh26/`)

- All **UVH-26** Indian-class experiments (`stage1`..`stage7`, `_work/stage5/isolated_candidate_pipeline.py`, `_work/stage7/colab_uvh26_group_d_trainer.py`) reside outside `src/` and `backend/` and are **not** loaded by production routes until future `V8+` retraining meets all acceptance gates.
