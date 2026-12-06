# VisionGuard — Technical System Architecture (`AI-VISION-SYSTEM`)

**Audit Date:** December 6, 2026  
**Verified Active Runtime Entry Point:** `backend/server.py` (FastAPI `1.0.0` + Uvicorn on `127.0.0.1:8080`) serving compiled React SPA (`frontend/dist/`)  
**Default Accelerator Configuration:** `INTEL_GPU` (`OpenVINO GPU.0 FP16` for Object & Plate Detectors; ONNX `CPUExecutionProvider` for RapidOCR; CPU for ByteTrack/BoT-SORT, Geometry Association, & Video Encoding)

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Client["React 19 + Vite 8 + Tailwind 4 Dashboard (frontend/dist/)"]
        UI_Live["LiveView.jsx (Image/Video Upload, Webcam Capture @ 450ms, Annotated Viewer, Plate Inspector)"]
        UI_Sec["SecondaryViews.jsx (Cameras, Recharts Analytics, Alerts, Recordings, Search, Reports, Settings, HITL)"]
        UI_App["App.jsx (HTTP Fetch + WebSocket Client /ws/stream)"]
        UI_Live --> UI_App
        UI_Sec --> UI_App
    end

    subgraph Backend["FastAPI Server (backend/server.py)"]
        HTTP["HTTP REST Routes (/api/health, /api/state, /api/settings, /api/infer/image, /api/upload/video, /api/hitl/*, /api/export/csv, /api/benchmarks, /api/reports, /api/recordings)"]
        WS["WebSocket (/ws/stream: stream_video + camera_frame drop-oldest single-slot worker)"]
        RT["VisionGuardRuntime Singleton (_infer_lock RLock -> _lock Lock, _bootstrap_lock)"]
        HTTP --> RT
        WS --> RT
    end

    subgraph Core["Modular AI Pipeline (src/pipeline.py)"]
        ACC["accel_backend.py (OV Probe, IR Lookup, EXECUTION_DEVICES Verify)"]
        OBJ["ObjectDetector (src/object_detector.py — YOLO26n/s OpenVINO GPU.0 FP16 or PyTorch CPU)"]
        TRK["ObjectTracker (src/object_tracker.py — ByteTrack / BoT-SORT via Ultralytics + lapx)"]
        PLT["PlateDetector (src/plate_detector.py — exp5_yolo26n / exp6_yolo26s OpenVINO GPU.0 FP16)"]
        OCR["NumberPlateOCR (src/ocr_engine.py — RapidOCR PP-OCRv4 ONNX CPUExecutionProvider)"]
        ASSOC["associate_plate_to_vehicle (Containment >= 0.65 + Lower-Bumper Score) & TrackPlateState Vote Cache"]
        IMG["ImageProcessor (EXIF Load, Annotations, Plate Inset)"]
        VID["VideoProcessor (Stride/MaxFrames, MSMF/FFMPEG H.264 Writer)"]

        ACC --> OBJ
        ACC --> PLT
        OBJ --> TRK
        TRK --> PLT
        PLT --> ASSOC
        ASSOC --> OCR
        IMG --> RT
        VID --> RT
    end

    subgraph Storage["Local Flat-File & In-Memory Persistence (No SQL/NoSQL DB)"]
        MEM["Volatile Python Dicts (runtime.state, _plate_by_track, _seen_classes_by_track)"]
        DISK["Uploaded Media, H.264 MP4s (results/videos/), Metrics JSONs (results/metrics/), Docs (documentation/), HITL JSON/YOLO (datasets/hitl_curated/)"]
        RT --> MEM
        RT --> DISK
    end

    UI_App <-- "HTTP JSON / Multipart + WebSocket JSON Frames" --> Backend
    RT --> Core
```

---

## 2. Execution Device & Model Allocation Matrix

| Pipeline Stage | Active Production Model / Algorithm | Code Module | Default Execution Device | Fallback / Override Modes |
|---|---|---|---|---|
| **Image Preprocessing** | EXIF Transpose (`PIL.ImageOps`), Area Downscale (`max_infer_dim`: `1280` Balanced, `960` Real-Time, `0` Accuracy) | `src/object_detector.py`, `src/pipeline.py` | **CPU** | Configurable by preset |
| **80-Class Object Detection** | **COCO `yolo26n` @ 640** (`balanced`), `yolo26n` @ 416 (`realtime`), `yolo26s` @ 640 (`accuracy`) via Companion OpenVINO IR | `src/object_detector.py` | **`OpenVINO GPU.0 FP16`** | `CPU` (`PyTorch CPU`), `AUTO` (`GPU.0` with runtime CPU fallback), `yolo26n_ov` / `yolo26n_ov640` / `yolo26m` / `yolo11*` |
| **Multi-Object Tracking** | **ByteTrack** (`bytetrack.yaml`, default) or **BoT-SORT** (`botsort.yaml`) via Ultralytics + `lapx` | `src/object_tracker.py` | **CPU** | Per-stream toggle (`track=True/False`) |
| **Number Plate Localization** | **`exp5_yolo26n_416_sgd`** (`balanced`/`realtime`) or **`exp6_yolo26s`** (`best.pt`, `accuracy`) via Companion OpenVINO IR (`batch=1`) | `src/plate_detector.py` | **`OpenVINO GPU.0 FP16`** | Batched ROI helper falls back to sequential `batch=1` calls on IR because `metadata.yaml` has `batch: 1` |
| **Vehicle-Plate Association** | Geometric intersection containment (`>= 0.65`) + vertical bumper plausibility + aspect projection cache | `src/object_tracker.py` | **CPU** | Pure NumPy/Python math |
| **Plate Crop Preprocessing** | Lanczos4 upscale (`< 112px`), Area downscale (`> 200px`), Canny `minAreaRect` deskew (`3–26°`), LAB CLAHE, unsharp mask, 18px replicate border | `src/ocr_engine.py` | **CPU** (OpenCV) | Dual-candidate (`accuracy`) vs Fast Early-Exit (`balanced`/`realtime`) |
| **Scene Text Recognition (OCR)** | **RapidOCR (`PP-OCRv4` ONNX)**: DBNet (`det`), optional MobileNetV2 (`cls`), CRNN (`rec`, 6,625-char CJK+EN dict) | `src/ocr_engine.py` | **CPU (`ONNX Runtime CPUExecutionProvider`, 4 intra-op threads)** | `paddleocr` option (unused locally; Colab extra) |
| **Plate Validation & Track Cache** | Indian regex + HSRP noise token filter + `IND` prefix strip + `TrackPlateState` confidence-weighted majority vote & early-lock | `src/ocr_engine.py`, `src/object_tracker.py` | **CPU** | `Confirmed` / `Uncertain` / `Unreadable` |
| **Annotation & Video Encoding** | OpenCV BGR box/label drawing + Windows Media Foundation `CAP_MSMF` H.264 / `CAP_FFMPEG` MP4 writer | `src/image_processor.py`, `src/video_processor.py`, `backend/server.py` | **CPU** | Streams annotated frame directly from memory (`_last_annotated_bgr`) without JPEG decode roundtrip |

---

## 3. End-to-End Request Flows

### A. Single-Image Inference Flow (`POST /api/infer/image`)
1. **Ingress (`backend/server.py`)**: Validates filename extension against `ALLOWED_UI_IMAGE_EXTS`; saves uploaded bytes into `datasets/uploaded_media/images/` (or opens `sample_name` in `datasets/indian_number_plates/datacluster_eval/images/test/`).
2. **Decode (`src/object_detector.py`)**: `load_image_bgr()` applies `ImageOps.exif_transpose()` and converts RGB/Gray/BGRA cleanly to BGR NumPy array.
3. **Serialized Pipeline (`VisionGuardRuntime.run_frame_and_update`, `track=False`)**:
   - Acquires `_infer_lock` -> `ensure_pipeline()` -> `AIVisionPipeline.process_frame()`.
   - Optionally resizes mega-res photo to `max_infer_dim` (`1280px` in `balanced`).
   - Runs `ObjectDetector.detect()` on `OpenVINO GPU.0 FP16`.
   - Filters motor vehicles (`car=2, motorcycle=3, bus=5, truck=7`), inspects top `max_roi_vehicles` (`8` in `balanced`) meeting `min_veh_px` (`40px`).
   - Runs `PlateDetector.detect_in_vehicle_rois_batched()` on `OpenVINO GPU.0 FP16` (note: sequential `batch=1` forward passes inside OpenVINO when `len(rois) > 1` due to static `batch: 1` IR export); if `full_frame_policy == "if_no_plates"` finds 0 plates (or `always` in `accuracy`), runs full-frame `PlateDetector.detect()`. Deduplicates boxes via IoU (`0.45`).
   - Maps object and plate coordinates back to full original resolution (`inv_scale`), crops high-resolution plates directly from full-res `frame_bgr`.
   - Links each plate via `associate_plate_to_vehicle()`, then executes `NumberPlateOCR.recognize()` on CPU ONNX Runtime.
4. **Render & Respond**: `draw_frame_annotations()` paints boxes and labels; encodes frame & crop thumbnails to Base64 data URIs; updates `runtime.state` under `_lock`; returns JSON `{"ok": true, "state": ...}` to React `App.jsx` -> `LiveView.jsx`.

### B. Recorded Video Streaming Flow (`POST /api/upload/video` -> `WS /ws/stream`)
1. **Upload (`server.py`)**: Checks `ALLOWED_UI_VIDEO_EXTS`, saves `{ts}_{filename}` into `datasets/uploaded_media/videos/`, reads Frame 0 for UI preview. *(Bug noted in audit: `list_samples()` filters by `.mp4/.avi/.mov`, hiding uploaded `.mkv/.webm` files.)*
2. **Stream Loop (`_run_video_stream` in `server.py`)**:
   - Acquires `_infer_lock` briefly to update tracker (`bytetrack` / `botsort`) & call `reset_tracking()`.
   - Downscales >960px frames (`1280px` on CUDA) for stream throughput, opens `_open_video_writer` (`CAP_MSMF` `H264`/`avc1` -> `CAP_FFMPEG`), sends Frame 0 instant `preview` WS JSON before heavy inference completes.
   - Per non-skipped frame (`frame_idx % stride == 0`, capped by `max_frames` — hardcoded `120` in React `LiveView.jsx` unless altered via API/WS):
     - Runs `process_frame(..., track=True)` on threadpool (`asyncio.to_thread`).
     - In `realtime` mode: skips `PlateDetector` ROI forward pass completely on already-`Confirmed` & `locked` vehicle tracks within `max(4, ocr_interval)` frames, projecting `last_plate_bbox` via relative vehicle box geometry.
     - For non-locked tracks: skips `NumberPlateOCR` between `ocr_interval` frames (`6` in `balanced`), carrying forward weighted majority-vote `TrackPlateState` text/status (`Confirmed` locks when `conf >= 0.85 & vote_total >= 2.2` or `conf >= 0.88 & vote_total >= 1.75`).
     - Reads cached `runtime._last_annotated_bgr` directly from RAM (`0` redundant JPEG decode) -> writes frame to MP4 -> streams `{"type": "frame", "state": ...}` over WebSocket with accurate `analyzed_frames` & `skipped_frames`.
   - Closes `VideoCapture`/`VideoWriter` in `try/finally` and emits `{"type": "completed", "output_video_url": "/api/recordings/...", ...}`.

### C. Live Browser Camera Flow (`LiveView.jsx` -> `WS /ws/stream`)
```mermaid
sequenceDiagram
    participant Cam as Browser MediaDevices (getUserMedia 960x540)
    participant React as LiveView.jsx (450ms interval + camInFlightRef 6s gate)
    participant WS as FastAPI WS /ws/stream Receive Loop
    participant Worker as Async _camera_consumer (Single-Slot Drop-Oldest)
    participant AI as AIVisionPipeline (OpenVINO GPU + CPU OCR)

    Cam->>React: Video frame captured onto hidden <canvas>
    React->>WS: {action: "camera_frame", image_b64, frame_idx, track}
    WS->>WS: cv2.imdecode(base64) + cam_slot.received++
    alt Previous frame still unprocessed in cam_slot.latest
        WS->>WS: Overwrite latest slot & increment cam_slot.dropped++
    end
    WS-->>Worker: cam_event.set()
    Worker->>AI: asyncio.to_thread(runtime.run_frame_and_update)
    AI-->>Worker: Annotated frame Base64 + stats + dropped/received/analyzed counts
    Worker-->>React: {type: "frame", state} -> updates LiveView <img> & resets camInFlightRef
```

---

## 4. Accelerator Selection, Verification & Fallback State Machine

```mermaid
flowchart TD
    Req["Requested accel_backend (Default: INTEL_GPU)"] --> Norm["normalize_accel_backend()"]
    Norm -- "CPU" --> RunCPU["PyTorch CPU (YOLO .pt) + Verified Labels"]
    Norm -- "INTEL_GPU or AUTO" --> Probe["probe_openvino_devices()"]
    Probe -- "GPU missing & req == INTEL_GPU" --> Err1["Raise RuntimeError / HTTP 400 (Never Misreport)"]
    Probe -- "GPU missing & req == AUTO" --> AutoCPU["Fallback to CPU (fallback_used=True)"]
    Probe -- "GPU.0 Available" --> FindIR["find_openvino_ir_companion(weights, imgsz)"]
    FindIR -- "IR Missing & strict INTEL_GPU" --> Err2["Raise RuntimeError / HTTP 400"]
    FindIR -- "IR Missing & AUTO" --> AutoCPU
    FindIR -- "IR Found (.xml/.bin)" --> Warmup["detector.warmup() -> inspect_detector_execution_device()"]
    Warmup -- "EXECUTION_DEVICES != GPU* & INTEL_GPU" --> Err3["Raise RuntimeError (Strict Anti-Misreport)"]
    Warmup -- "EXECUTION_DEVICES == GPU*" --> ActiveGPU["Active: INTEL_GPU (OpenVINO GPU.0 FP16)"]
    ActiveGPU -- "Runtime Exception on Object/Plate under AUTO" --> RT_FB["Fallback to PyTorch CPU (both detectors if obj fails) + fallback_used=True"]
    ActiveGPU -- "Runtime Exception under INTEL_GPU" --> Err4["Propagate RuntimeError (No Silent Masking)"]
```

---

## 5. Threading, Locking & Memory Model

- **Lock Hierarchy (`backend/server.py`)**: `_infer_lock` (`threading.RLock`) -> `_lock` (`threading.Lock`). `ensure_pipeline()`, `update_settings()`, `run_frame_and_update()`, and tracker resets always acquire `_infer_lock` first so concurrent HTTP requests, WebSocket streams, and OpenVINO `InferRequest` instances cannot mutate shared model or ByteTrack state simultaneously. `_bootstrap_lock` serializes cold-start sample inference.
- **Identified Gaps**: `_bootstrap_if_empty()` mutates `state["source_previews"]` outside `_lock`; `post_settings()` reads `runtime.state["hardware"]` outside `_lock`; HITL JSON queues (`pending_queue.json`, `annotations.json`) have no file lock; `ObjectTracker.track_plate_cache` / `track_history` accumulate unboundedly during infinitely long live streams without periodic eviction.
