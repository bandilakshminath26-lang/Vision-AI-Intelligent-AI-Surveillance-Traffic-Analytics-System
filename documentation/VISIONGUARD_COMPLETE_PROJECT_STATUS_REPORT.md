# VisionGuard — Complete Technical Project Status Audit Report

**Audit Scope:** Full Read-Only Technical Audit of `AI-VISION-SYSTEM` (Sections 1–17)  
**Audit Date:** December 6, 2026  
**Audited Environment:** Windows 11 (`10.0.26300-SP0`), Python `3.11.18` (`.venv`), Intel Core i7-13620H, Intel(R) UHD Graphics (`Driver 32.0.101.7076`, `64` EUs), `15.70 GB` RAM, OpenVINO `2026.5.0`, FastAPI `0.165.1`, Ultralytics `8.4.226`, Torch `2.15.0+cpu`, RapidOCR-ONNXRuntime `1.4.4`, React `19.3.1` / Vite `8.4.0`.  
**Strict Rule Compliance:** Read-only audit; zero production source files, models, weights, datasets, or configurations modified.

---

## 1. Project Structure Audit

The active VisionGuard codebase lives inside `AI-VISION-SYSTEM/`. The `.venv` virtual environment (`Python 3.11.18`, managed without `pip`) resides at the parent workspace root alongside raw source `.zip` archives and standalone pretrained weights downloaded during exploration (`IMAGENET DATASET.zip` [11.79 GB], `Indian Number Plate Dataset (IURS) - NPDS.zip` [1.20 GB], `NUMBERPLATE DATASET -1.zip` [152 MB], `IMAGE RECOGNIZATION TEXT USEFUL.pdf`, `yolo11n/s/m.pt`, `yolov8n.pt`, `.rtdetr-l.pt...part`).

### Active Repository Tree (`AI-VISION-SYSTEM/`)
```text
AI-VISION-SYSTEM/
├── backend/
│   ├── __init__.py                        [Active - empty package marker]
│   └── server.py (1,451 lines)            [Active - FastAPI REST + WS production server & SPA host]
├── src/
│   ├── __init__.py (33 lines)             [Active - sets OMP_WAIT_POLICY=PASSIVE & KMP_BLOCKTIME=0; exports core symbols]
│   ├── accel_backend.py (177 lines)       [Active - OpenVINO device probe, IR resolver, EXECUTION_DEVICES check]
│   ├── pipeline.py (681 lines)            [Active - AIVisionPipeline presets, GPU fallback & end-to-end orchestrator]
│   ├── object_detector.py (295 lines)     [Active - Ultralytics YOLO 80-class wrapper + EXIF loader]
│   ├── plate_detector.py (404 lines)      [Active - Custom plate YOLO wrapper, batched ROI & trainer]
│   ├── ocr_engine.py (501 lines)          [Active - RapidOCR PP-OCRv4 wrapper, CLAHE/deskew & Indian validator]
│   ├── object_tracker.py (323 lines)      [Active - ByteTrack/BoT-SORT, geometry association & TrackPlateState cache]
│   ├── image_processor.py (251 lines)     [Active - Single-image validation, CV2 annotation & JSON export]
│   ├── video_processor.py (222 lines)     [Active - Video file loop, H.264 MSMF/FFMPEG writer & summary]
│   └── app.py (211 lines)                 [Legacy/Deprecated UI - Gradio 3-tab interface; unused by server.py]
├── frontend/
│   ├── package.json, vite.config.js       [Active - React 19.3.1, Vite 8.4, Tailwind 4.3.5, Recharts 3.11.3]
│   ├── index.html, src/main.jsx, config.js[Active - Vite SPA entry & URL/WS helper]
│   ├── src/App.jsx (12.4 KB)              [Active - Root state, API calls, WebSocket manager]
│   ├── src/components/TopHeader.jsx       [Active - Search input, alerts bell, static 'V' avatar]
│   ├── src/components/Sidebar.jsx         [Active - 10-view navigation menu + alert badge]
│   ├── src/components/LiveView.jsx        [Active - Media stage, drag-drop uploads, cam capture, 8 stat cards, HITL modal]
│   ├── src/components/SecondaryViews.jsx  [Active - Cameras, Recharts Analytics, Alerts, Recordings, Search, Reports, Settings/HITL]
│   ├── src/App.css, assets/{hero,react,vite}.* [Unused Vite template leftovers]
│   └── dist/                              [Active - Compiled production bundle served by backend/server.py]
├── models/
│   ├── object_detection/                  [Mixed: Active YOLO26 IR/.pt + Legacy YOLO11 + Experimental RT-DETR / MobileNetV3]
│   ├── number_plate/                      [Mixed: Active exp5 & exp6/best.pt + IR/.onnx + Archived exp1..exp4]
│   └── benchmarks/igpu_eval/              [Benchmark-only OpenVINO FP16/FP32 IR variants & export_times.json]
├── datasets/
│   ├── coco/coco2017_val_stratified/      [Benchmark dataset - 400 val images + labels + coco2017labels.zip]
│   ├── indian_number_plates/
│   │   ├── iurs_clean/                    [Active Training/Val/Test split - 2,516 / 503 / 335 images]
│   │   ├── datacluster_eval/              [Active External Test + 25 OCR GT crops (47 images)]
│   │   └── raw_iurs/, raw_datacluster/    [Raw archive/source data]
│   ├── imagenet/                          [Experimental classification datasets - 500-class & 23-class vehicle subset]
│   ├── hitl_curated/                      [Active storage target (currently empty: pending_queue.json = [])]
│   ├── sample_videos/                     [Test/Demo videos - 75f street MP4 + 377f overhead traffic MP4]
│   └── uploaded_media/                    [Runtime upload storage - 6 images, 1 video]
├── notebooks/AI_Vision_System_Colab.ipynb [Colab GPU runner - AST tested, partially stale defaults]
├── scripts/ (20 Python files)             [Offline utility, training, Phase 1–5/10/D benchmarks & doc builders]
├── tests/ (3 Python test suites)          [Active QA: test_system.py, test_visionguard_api.py, test_intel_gpu_backend.py]
├── results/                               [Metrics JSONs (22), Graphs/Diagrams (27+24 eval PNGs), Sample Annotated Media]
├── documentation/                         [Legacy-to-Phase-10 docs (.md/.html/.pdf) + THIS AUDIT DELIVERABLE SET]
├── .gitignore (18 lines)                  [Excludes .venv, datasets/{coco,imagenet,plates,uploaded}, models weights, dist, mp4/jpg]
├── requirements.txt (40 lines)
└── README.md (201 lines)                  [Pre-Phase D project overview]
```

### Module Usage Matrix (`src/`, `backend/`, `scripts/`)
- **Actively Used in Production**: `backend/server.py`, `src/{__init__,accel_backend,pipeline,object_detector,plate_detector,ocr_engine,object_tracker,image_processor,video_processor}.py`, `frontend/dist/`.
- **Legacy / Unused by Production Server**: `src/app.py` (Gradio UI, still defaults to `yolo11n.pt`; optionally referenced in `Colab.ipynb`).
- **Offline Experimental / Research Only**: `models/object_detection/{rtdetr-l.pt, yolo11*, yolo26m.pt, imagenet_vehicle23_mobilenetv3.pt}`, `scripts/exp_*.py`, `scripts/prepare_datasets.py`, `scripts/generate_*.py`, `scripts/build_*.py`.

---

## 2. Current Project Architecture

Detailed system diagrams (Mermaid flowcharts & sequence diagrams), lock hierarchy, and component device tables are also delivered standalone in [VISIONGUARD_ARCHITECTURE.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/documentation/VISIONGUARD_ARCHITECTURE.md).

### Execution Trace Summary
- **A. Image Processing (`POST /api/infer/image` -> `LiveView.jsx`)**:
  `Upload/Sample` -> save to `uploaded_media/images` -> `load_image_bgr()` EXIF transpose -> `_infer_lock` `AIVisionPipeline.process_frame(..., track=False)` -> Area downscale (`1280px` in `balanced`) -> `ObjectDetector.detect()` (**`OpenVINO GPU.0 FP16`**) -> filter motor vehicles -> `PlateDetector.detect_in_vehicle_rois_batched()` (**`OpenVINO GPU.0 FP16`**, sequential `batch=1` calls per ROI) + `if_no_plates` full-frame check -> map boxes back to original resolution & crop full-res plates -> `associate_plate_to_vehicle()` (CPU) -> `NumberPlateOCR.recognize()` (**CPU ONNX Runtime**) -> `draw_frame_annotations()` -> Base64 data URI -> JSON `state` response.
- **B. Recorded Video Processing (`POST /api/upload/video` -> `WS /ws/stream stream_video`)**:
  `Upload` -> save `{ts}_{name}` -> Frame 0 preview -> `_run_video_stream()` sets tracker & `reset_tracking()` -> downscale >960px -> `cv2.VideoWriter` (`CAP_MSMF H264/avc1`) -> instant Frame 0 WS preview -> per non-skipped frame (`stride`, capped `max_frames=120` in UI): `process_frame(..., track=True)` on worker thread (ByteTrack/BoT-SORT on CPU; skips plate ROI pass on locked Confirmed tracks in `realtime`; skips OCR between `ocr_interval` frames using `TrackPlateState` majority vote) -> writes cached `runtime._last_annotated_bgr` directly to MP4 (`0` extra JPEG decode) -> emits WS `frame` & `completed` -> downloadable via `/api/recordings/{filename}`.
- **C. Live Camera Processing (`LiveView.jsx` -> `WS /ws/stream camera_frame`)**:
  Browser `navigator.mediaDevices.getUserMedia` (`960×540`) draws hidden `<canvas>` JPEG (`q=0.8`) every `450 ms` gated by `camInFlightRef` (`6s` fallback timeout) -> WS decodes JPEG -> single-slot drop-oldest queue (`cam_slot["latest"]`, counting `received`, `dropped`, `processed`) -> `_camera_consumer()` runs `process_frame(..., track=True)` -> emits annotated Base64 WS `frame` + stats back to `<img>` viewer.
  - **Implemented & Verified**: API/WS flows pass automated tests (`test_visionguard_api.py`, `test_intel_gpu_backend.py`); real physical browser webcam automation not verified.

---

## 3. Object Detection Audit

| Model Weight | Arch / Variant | Framework | Location | Native / Test Res | Default? | CPU / iGPU Verified | Status |
|---|---|---|---|---:|---|---|---|
| `yolo26n.pt` + IR (`416`/`640`) | YOLO26-Nano (2.57M, 5.29 MB) | Ultralytics / OpenVINO IR | `models/object_detection/yolo26n*.{pt,openvino_model}` | 640 / 416 | **Yes (`balanced` @640, `realtime` @416)** | **Both (`GPU.0 FP16`)** | **Active Production** |
| `yolo26s.pt` + IR (`640`) | YOLO26-Small (10.01M, 19.48 MB) | Ultralytics / OpenVINO IR | `models/object_detection/yolo26s*.{pt,openvino_model}` | 640 | **Preset (`accuracy`)** | **Both (`GPU.0 FP16`)** | **Active Production** |
| `yolo26m.pt` | YOLO26-Medium (21.9M, 42.21 MB) | PyTorch Only | `models/object_detection/yolo26m.pt` | 640 | Override only | CPU yes / **iGPU HTTP 400 (no IR)** | Experimental / Override |
| `yolo11n.pt` + IR (`416`/`640`) | YOLO11-Nano (2.62M, 5.35 MB) | PyTorch / OpenVINO / ONNX | `models/object_detection/yolo11n*` | 640 / 416 | Override / Legacy `app.py` | Both | Legacy Baseline |
| `yolo11s.pt`, `yolo11m.pt` | YOLO11-S/M (9.46M / 20.11M) | PyTorch Only | `models/object_detection/yolo11{s,m}.pt` | 640 | Override (`yolo11s` only in UI) | CPU yes / **no IR** | Benchmark / Legacy |
| `rtdetr-l.pt` | RT-DETR-Large (32.97M, 63.43 MB) | Transformer (`RTDETR`) | `models/object_detection/rtdetr-l.pt` | 640 | Never in prod | CPU only (`0.22 FPS`) | Offline Benchmark Only |
| `imagenet_vehicle23_mobilenetv3.pt` | MobileNetV3-Large (16.34 MB) | `torchvision` | `models/object_detection/` | 224 | Never in prod | CPU | Experimental Training |

- **Classes & Thresholds**: Full 80 COCO classes; `VEHICLE_CLASS_IDS = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}` (`bicycle=1` tracked as object, excluded from ANPR). Defaults: `conf_threshold = 0.25`, `iou_threshold = 0.45` (Ultralytics NMS).
- **COCO 400-Image Benchmarks**: `yolo26n` mAP@50 = `0.5745` (`0.4155` mAP@50-95, `15.63 FPS` val); `yolo26s` mAP@50 = `0.6670` (`0.4961`, `8.40 FPS` CPU PT; verified OpenVINO GPU.0 parity mAP@50 = `0.6669`, mAP@50-95 = `0.4960`); `yolo26m` mAP@50 = `0.7153` (`0.92 FPS`); `rtdetr-l` mAP@50 = `0.7070` (`0.20 FPS`).

---

## 4. Number Plate Detection Audit

- **Architecture & Weights**:
  - `balanced` & `realtime` default (`src/pipeline.py:L61,84`): **`exp5_yolo26n_416_sgd/weights/best.pt`** (`5.17 MB`, YOLO26n) + OpenVINO IR **`best_416_openvino_model`** (`9.16 MB .bin`, `GPU.0 FP16`).
  - `accuracy` preset (`src/pipeline.py:L39`): **`models/number_plate/best.pt`** (`19.34 MB`, SHA-256 verified identical to `exp6_yolo26s_416_sgd/weights/best.pt`) + OpenVINO IR **`best_416_openvino_model`** (`36.15 MB .bin`, `GPU.0 FP16`) + `best_416.onnx`.
  - Earlier `exp1`–`exp4` (`yolo11n`, `yolov8n`, `yolo11s`) archived under `models/number_plate/experiments/`.
- **Training & Evaluation Data**: Trained locally on CPU using `fraction=0.25` (**629** of `2,516` `iurs_clean` images), `3` epochs (`mosaic=0.0`, `SGD lr0=0.01`) on `416×416` grayscale Roboflow frames; evaluated on untouched IURS `test` (`335` imgs / `355` boxes) + external RGB `datacluster_eval` (`47` imgs / `52` boxes).
- **Pipeline Coupling & Thresholds**: ROI padded `±8%` width/height (`pad_ratio=0.08`, confidence `max(0.15, conf * 0.85)`, NMS IoU `0.45`, vehicle min dimension gate `36/40/44 px`, max vehicles `16/8/4` per preset), deduplicated (`iou=0.45`), then cropped from full-resolution `frame_bgr` with `6%` X / `8%` Y padding (`crop_plate()`) before passing directly into `NumberPlateOCR.recognize()`.
- **Verified Accuracy Metrics (`plate_yolo26_eval.json` & `phase_d_validation_eval.json`)**:
  - **`exp6` (`best.pt`, PyTorch CPU)**: IURS Test Precision `0.9213`, Recall `0.8592`, **mAP@50 `0.9162`**, **mAP@50-95 `0.6372`** (small plates `rel_area < 0.02`: mAP@50 `0.9216`); DataCluster RGB Precision `0.9830`, **Recall `0.4615`**, **mAP@50 `0.6241`**, mAP@50-95 `0.4553`; OpenVINO iGPU parity: IURS mAP@50 `0.9120` / DC `0.6039`.
  - **`exp5` (Production `balanced`/`realtime`)**: IURS Val P `0.9172`, R `0.8256`, mAP@50 `0.9041`, mAP@50-95 `0.5505`; IURS Test (`335`) PyTorch vs iGPU FP16: mAP@50 `0.8775 -> 0.8781`, mAP@50-95 `0.5303 -> 0.5279` (`11.5x` faster val); DataCluster (`47`) PyTorch vs iGPU FP16: **Recall `0.5000`**, mAP@50 `0.5705 -> 0.5699`.
- **Weaknesses**:
  1. **Severe grayscale-to-RGB domain gap**: Recall drops from ~`83–86%` (IURS) to **`46–50%`** on high-res color Indian street scenes (`fraction=0.25`, `3` epochs, grayscale source).
  2. **Static `batch=1` IR Bottleneck**: All exported `best_416_openvino_model/metadata.yaml` specify `batch: 1`, so `detect_in_vehicle_rois_batched()` falls back to `for r in rois:` sequential calls on multi-vehicle frames instead of true batched GPU inference.

---

## 5. OCR System Audit

- **Framework & Verified Runtime Execution**:
  - `NumberPlateOCR` (`src/ocr_engine.py`) wraps `rapidocr-onnxruntime==1.4.4` (`onnxruntime==1.32.0`).
  - **Runtime Probe Verified**: `ort.get_available_providers()` is `['AzureExecutionProvider', 'CPUExecutionProvider']`; both `text_det` and `text_rec` sessions bind **`['CPUExecutionProvider']` (100% CPU)** — never Intel GPU.
- **Packaged ONNX Models & Character Dictionary**:
  - Detection: `models/ch_PP-OCRv4_det_infer.onnx` (`4.75 MB`, DBNet; tuned to `det_limit_type='max'`, `det_limit_side_len=320` in `balanced`/`realtime` and `384` in `accuracy` instead of RapidOCR default `min=736`).
  - Classifier: `models/ch_ppocr_mobile_v2.0_cls_infer.onnx` (`0.59 MB`, `use_cls=False` in `balanced`/`realtime`, `True` in `accuracy`).
  - Recognition: `models/ch_PP-OCRv4_rec_infer.onnx` (`10.86 MB`, `rec_image_shape=[3, 48, 320]`, **dictionary size = `6,625` classes** including CJK characters + symbols, massive overkill vs 36 `[A-Z0-9]` characters).
- **Preprocessing & Recognition Logic**:
  - Size & blur gates: skips `<12×24 px` crops and `Laplacian(gray).var() < 6.0` (in `fast_mode`).
  - `preprocess_crop()`: Lanczos4 upscale (`<112px`, up to `4x`) or AREA downscale (`>200px`), Canny `minAreaRect` skew estimation (`3°–26°` rotation only so 2-row plates aren't flipped `90°`), LAB `CLAHE` (`2.2`, `4×4`), unsharp mask (`1.35 / -0.35`), and `18px` replicate border padding.
  - Runs DBNet+Rec (`_run_rapidocr_candidate`) with automatic `use_det=False` CTC fallback if DBNet misses; `_sort_and_merge_boxes()` clusters rows (`row_tol = 0.48 * median_h`) and sorts left-to-right for 2-line Indian plates while filtering `_NOISE_PLATE_TOKENS` (`IND`, `SUZUKI`, `HONDA`, `TATA`, etc.) and `_HSRP_SERIAL_RE` (`AA/BB/AB + >=7 digits`). Strips fused `"IND"` prefix (`len >= 11`).
  - `balanced` / `realtime` early-exits after candidate 1 (`enhanced`) if valid Indian regex + conf `>= 0.80` (`balanced`), `0.72` (`realtime`, plus >=0.72 secondary guard), or `0.96` (`accuracy`). Otherwise evaluates `upscaled_plain` candidate 2 too!
- **Validation & Caching**: `INDIAN_PLATE_REGEX = ^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$`; status: `Confirmed` (`OK`, valid regex, `len >= 7`, `conf >= 0.70`), `Uncertain`, or `Unreadable`.
- **Benchmarked Accuracy & Latency (`ocr_phase5_eval.json`, `phase_d_validation_eval.json`)**:
  - Clean 25 DataCluster crops: Baseline raw (`min=736`): `19/25` (`76.0%`), CER `0.0996`, mean `13,328.4 ms`; **Fast Early-Exit (`max=320`)**: **`21/25` (`84.0%`), CER `0.0476` (95.2% char acc)**, mean `800.93 ms` (P50 `306.27 ms`, later `91.4 ms` cached warm run in `phase2_optimization_eval.json`).
  - Small crops (`6` plates): `50.0%` exact match (`20.41%` CER); Low-light stress: `72.0%` (`18/25`, CER `0.1861`); Motion blur stress: `72.0%` (`fast`) / `76.0%` (`dual_pass`).
- **OCR Limitations**: #1 latency bottleneck (`CPUExecutionProvider`, 6,625-class dict, dual-candidate DBNet retry on uncertain crops); no custom Indian plate fine-tuning; regex rejects valid India `BH`-series (`22BH1234AA`).

---

## 6. Object Tracking Audit

- **Algorithm & Defaults**: `ObjectTracker` (`src/object_tracker.py`) wraps Ultralytics `model.track(persist=True)` with `lapx==0.13.1`, defaulting to **`bytetrack.yaml`** (`track_high_thresh=0.25`, `track_low_thresh=0.1`, `new_track_thresh=0.25`, `track_buffer=30`, `match_thresh=0.8`, `fuse_score=True`). Optional **`botsort.yaml`** (`sparseOptFlow` GMC; **`with_reid: False`** — Re-ID is disabled cleanly).
- **Track Persistence, Association & Reset**:
  - Only `reset()` (`object_tracker.py:223`) clears `track_plate_cache`, `track_history`, `total_tracks_seen`, and `detector.model.predictor.trackers = []`. Switching video files or triggering `reset_camera` resets tracking cleanly; Frame 0 clears `server.py` track dicts.
  - `TrackPlateState` prevents uncertain/partial reads from locking (`best_status == "Confirmed"` AND `conf >= 0.85, votes >= 2.2` OR `conf >= 0.88, votes >= 1.75` required). Confidence-weighted `Counter` prevents single-frame noise from flipping an established track plate.
  - `associate_plate_to_vehicle()` enforces intersection containment `>= 0.65` and vertical center `rel_y in [0.15, 1.05]` weighted toward lower bumper (`0.72`).
- **ID Stability & Stale Risk**: `ocr_and_tracking_eval.json` (75-frame pan/zoom street test) recorded **`0` ID switches**, **ByteTrack `IDF1 = 0.8849`, `MOTA = 0.7398`**, vs **BoT-SORT `IDF1 = 0.8734`, `MOTA = 0.7100`**. On `realtime` tracking, locked tracks skip `PlateDetector` within `max(4, ocr_interval)` frames and project `last_plate_bbox` — if a track jumps during severe occlusion (`track_buffer=30`), a stale cached bbox briefly projects until refreshed. Additionally, `track_plate_cache` and `track_history` have **no LRU/TTL eviction**, growing monotonically over infinite live streams.

---

## 7. Intel GPU Acceleration Audit

- **Verified Environment**: OpenVINO `2026.5.0`, `available_devices = ['CPU', 'GPU']`, `Intel(R) UHD Graphics (iGPU)` (`arch=v12.3.0`, `64` EUs, `Driver 32.0.101.7076`, FP32 `1536` / FP16 `3072` / INT8 `6144` GOPS).
- **Default Configuration (`INTEL_GPU`)**: Set consistently across `normalize_accel_backend`, `AIVisionPipeline`, `SettingsPayload`, React UI, and verified live on `:8080`.
- **Actual Device Verification (Not Trusting Labels)**:
  - `inspect_detector_execution_device()` reads `ov_compiled_model.get_property("EXECUTION_DEVICES")` and `INFERENCE_PRECISION_HINT` directly.
  - Live `GET /api/health` (`task-2614` on `PID 26444`) and Phase 4 validation confirmed **both `ObjectDetector` and `PlateDetector` execute on `OpenVINO GPU.0 FP16`**, while **`NumberPlateOCR` executes on `CPU (ONNX Runtime CPUExecutionProvider)`**.
  - Strict `INTEL_GPU` refuses silent CPU fallback (`RuntimeError` / `HTTP 400` tested with mocked `EXECUTION_DEVICES=["CPU"]` and missing-IR `yolo26m`). `AUTO` cleanly executes `GPU.0` when available and falls back to verified `PyTorch CPU` on missing iGPU/IR or runtime GPU exceptions on either detector.
- **Limitation Summary**: Static `batch=1` IR models cause sequential multi-ROI GPU passes; initial OpenVINO compilation adds `~6–20s` cold-start cost; CPU OCR bounds `accuracy` throughput (`81.98s` video vs `73.90s` CPU despite GPU detectors running `1.5–2.2x` faster).

---

## 8. Backend & API Audit (`backend/server.py`, 1,451 lines)

- **Framework**: FastAPI `1.0.0` (`uvicorn`, single-process singleton `runtime = VisionGuardRuntime()`). No SQL/NoSQL DB (`in-memory dict` + flat files).
- **Complete Route Inventory (16 HTTP + 1 WebSocket = 17 endpoints)**:

| Route | Method | Input / Validation | Output / Behavior | Tested? | Audit Issues Found |
|---|---|---|---|---|---|
| `/api/health` | `GET` | None | Bootstraps if empty; `{ok, hardware, settings, plate_weights_exists}` | Live `200 OK` + E2E | None critical |
| `/api/state` | `GET` | None | Full snapshot (frame, stats, breakdown, history, HITL, settings, hw) | Live `200 OK` + E2E | `_bootstrap_if_empty` reads/writes `state` outside `_lock` |
| `/api/settings` | `POST` | `SettingsPayload` JSON (`normalize_accel_backend`) | Applies settings/pipeline with rollback on `(ValueError, RuntimeError)` (`400`) | E2E tested (`test_intel_gpu_backend.py`) | Unbounded `obj_conf`/`ocr_interval`; returns `runtime.state["hardware"]` outside `_lock`; `processing_mode` coerces silently in `ensure_pipeline` |
| `/api/samples` | `GET` | None | Lists sample `.jpg` + sample & uploaded `.mp4/.avi/.mov` | Live `200 OK` | Filters uploaded videos by `.mp4/.avi/.mov`, hiding `.mkv/.webm` accepted by `/api/upload/video` |
| `/api/samples/image/{filename}` | `GET` | Path param (`Path(filename).name`) | JPEG `FileResponse` (`404` if missing) | Code-inspected only | Unused by React UI |
| `/api/infer/image` | `POST` | Multipart `file` or Form `sample_name` | Saves upload, EXIF-loads, runs `_infer_lock` inference, returns `state` | Tested `.jpg/.png/.webp` + `.txt` `400` | No max byte limit (`file.read()`); corrupt image bytes raise unhandled `500` (`UnidentifiedImageError`); overwrites identical filenames |
| `/api/upload/video` | `POST` | Multipart `file` (`ALLOWED_UI_VIDEO_EXTS`) | Saves `{ts}_{name}`, grabs Frame 0 preview, returns `video_id` & `state` | Tested in `test_visionguard_api.py` | No max byte limit; writes file before checking `cap.read()` (orphans corrupt files on `400`); sets `PROCESSING` before streaming |
| `/api/benchmarks` | `GET` | None | Parses 10 JSONs under `results/metrics/` | Live `200 OK` | Does not expose newer `phase_d_*` or `intel_gpu_*` JSONs |
| `/api/export/csv` | `GET` | None | Streams `visionguard_detections.csv` from `plate_records` & `recent_detections` | Live `200 OK` + E2E | Only current session memory (no date/query filter) |
| `/api/hitl/flag` | `POST` | `HITLFlagPayload` JSON | Saves full frame JPEG to `pending_images/` + `pending_queue.json` (cap 100) | Tested in `test_visionguard_api.py` | No file lock; `hitl_{ms}` ID collision possible; truncated >100 items orphan JPEGs |
| `/api/hitl/samples` | `GET` | None | Lists `pending` & `verified` + promotion gate (`0.6175`, min 25) | Live `200 OK` + E2E | Returns empty `[]` currently (`v1/` absent on disk) |
| `/api/hitl/verify` | `POST` | `HITLVerifyPayload` (`sample_id`, `action`, edits) | `reject` removes entry; else moves JPEG -> `v1/images` + YOLO `.txt` -> `v1/labels` | Tested `reject` in `test_visionguard_api.py` | Approve path untested in live API suite; rejected JPEG never deleted; any `action != "reject"` approves |
| `/api/recordings` | `GET` | None | Lists `results/videos/*.mp4` sorted newest first | Live `200 OK` | Only `.mp4` listed |
| `/api/recordings/{filename}` | `GET` | Path param (`Path(filename).name`) | MP4 `FileResponse` | Tested in E2E MP4 download | None |
| `/api/reports` | `GET` | None | Lists `documentation/*.{md,html,pdf}` | Live `200 OK` + E2E | None |
| `/api/reports/{filename}` | `GET` | Path param (`Path(filename).name`) | Inline `FileResponse` (`.pdf`, `.html`, `.md`) | Code-inspected only | `.json` deliverables cannot be viewed inline unless served separately |
| `/ws/stream` | `WS` | JSON `{action: stop \| stream_video \| camera_frame \| reset_camera}` | Streams preview/frame/completed/error/stopped/reset_ok | Tested video + mock camera in E2E | Malformed base64 exits receive loop; `runtime.state["source_status"]` stays `"PROCESSING"` after video ends; `WebSocketDisconnect` doesn't await/cancel `stream_task` |

*(Plus static mounts `/api/results` -> `results/` and `/` -> `frontend/dist/` HTML SPA.)*

---

## 9. Frontend & Dashboard Audit (`frontend/src/`)

- **Framework & Build**: React `19.3.1`, Vite `8.4.0` (proxy `/api` & `/ws` -> `:8080`), Tailwind `4.3.5`, Lucide React `1.87.0`, Recharts `3.11.3`. Production build (`frontend/dist/`, `755 KB` JS + `39 KB` CSS) is present and served at `/`.
- **Views Audited**:
  - `LiveView.jsx` (`887 lines`): Drag-and-drop & Photo/Video pickers (`<label>`-wrapped file inputs), Sample selectors, Processing Mode switch (`accuracy`/`balanced`/`realtime`), Stage Latency bar, live webcam capture (`450 ms`, `960×540`), bottom 3-card source preview strip, 8 StatCards (`Current Frame` vs `Unique Tracked`), Recent Detections + hover `Flag` button, Plate Inspector + HITL Modal, CSV download & H.264 MP4 download.
  - `SecondaryViews.jsx` (`852 lines`): `CamerasView`, `AnalyticsView` (5 Recharts charts + CSV button), `AlertsView`, `RecordingsView` (download cards, no in-page video player), `SearchGalleryView` (`People`/`Vehicles`/`Plates`), `ReportsView` (KPI summary + docs opener), `SettingsView` (pipeline config, `Actual Active Hardware Status` card, HITL pending review queue & promotion progress bar).
- **Verified Frontend Defects**:
  1. **Broken Chart 4 (`SecondaryViews.jsx:105`)**: Queries `benchmarks?.coco_yolo26?.yolo26_coco_models`, while `/api/benchmarks` returns `"coco_yolo26_comparison"` -> **all YOLO26 COCO bars are silently missing**.
  2. **Settings `backendUrl` WS Desync (`App.jsx:73–106`)**: Changing `Inference Backend URL` updates HTTP URL immediately but never recreates `wsRef` until full reload.
  3. **Missing Model Override (`SecondaryViews.jsx:631–645`)**: `yolo26n_ov_gpu` supported by `server.py` is absent in Settings `<select>`.
  4. **Silent Boot Failures & Missing `res.ok` Checks (`App.jsx:55,70,117+`)**: Initial fetch errors stay stuck without retry; non-JSON error responses trigger raw `SyntaxError` before `res.ok` is checked.
  5. **State & UX Gaps**: `LiveView` `videoTracker` doesn't sync via `useEffect`; video auto-stream hardcodes `max_frames = 120`; backend `active_tracked` stat scope isn't exposed; `stopCameraStream` never notifies WS `stop`; hover-only `Flag` button fails touch screens; `SettingsView` omits verified HITL entries and bbox editor; `TopHeader` `"V"` avatar is a non-functional static div; `src/` retains unused Vite template assets (`hero.png`, `react.svg`, `vite.svg`, `App.css`).

---

## 10. Database and Data Management Audit

- **Database Technology**: **NONE (Zero SQL/NoSQL/ORM database installed or used)**.
- **Actual Persistence Mechanism**:
  - Runtime results (`recent_detections <= 60`, `plate_records <= 40`, `alerts <= 30`, `analytics_history <= 80`, stats, settings) live exclusively in volatile Python dicts (`VisionGuardRuntime.state`) and **reset on every server restart**.
  - **Flat-file persistence on disk**:
    - Media uploads: `datasets/uploaded_media/{images,videos}/` (6 images, 1 video `29.2 MB`, unbounded retention).
    - Annotated recordings: `results/videos/*.mp4` (7 MP4s, `~27.8 MB` total, unbounded retention).
    - Annotated sample stills & JSONs: `results/images/` (24 files).
    - Benchmark JSONs: `results/metrics/*.json` (22 JSONs).
    - HITL curation files: `datasets/hitl_curated/pending_queue.json` (currently `[]`, capped at `100` records, no file locking; `v1/` does not yet exist on disk).
    - CSV export: On-the-fly streaming of current in-memory `plate_records` + `recent_detections` via `/api/export/csv`.

---

## 11. Datasets and Model Training Audit

| Dataset | Location | Images / Media | Format & Classes | Splits / Role |
|---|---|---:|---|---|
| **IURS NPDS-v2 Clean** | `datasets/indian_number_plates/iurs_clean/` | `3,354` (`3,586` boxes; audited from `19,309` raw leaky frames -> `0` source overlap) | YOLO `.txt`, `nc=1` (`number_plate`), `640×640` grayscale | `train: 2,516`, `val: 503`, `test: 335` (Model training & clean test) |
| **DataCluster RGB** | `datasets/indian_number_plates/datacluster_eval/` | `47` (`52` boxes; `13` EXIF-transposed) + `50` OCR crops (`25` GT plates across `20` XMLs) | YOLO `.txt` + `ocr_ground_truth.json` | `test: 47` only (External RGB domain-shift & OCR GT benchmark) |
| **COCO 2017 Stratified** | `datasets/coco/coco2017_val_stratified/` | `400` (`val2017` subset) | YOLO `.txt`, `nc=80` + `coco2017labels.zip` | `val: 400` only (Pretrained YOLO11/YOLO26/RT-DETR eval) |
| **ImageNet-500 Val** | `datasets/imagenet/imagenet500_val_sample/` | `2,000` (`500` classes `00500`–`00999` × 4) | Folder-per-class + `manifest.json` | Zero-shot MobileNetV3 / ResNet-50 eval |
| **ImageNet Vehicle-23** | `datasets/imagenet/imagenet_vehicles_23/` | `3,450` (`23` vehicle/traffic classes) | Folder-per-class | `train: 2,300`, `val: 575`, `test: 575` (`MobileNetV3` transfer learning) |
| **Sample Videos** | `datasets/sample_videos/` | `2` MP4s (`75f` street `960×576 @15fps`, `377f` top-down `768×432 @12.5fps`) | H.264 / FMP4 | MOT/Video/WS benchmarks (`real_traffic_sample.mp4` shows perspective mismatch) |
| **HITL Curated** | `datasets/hitl_curated/` | `0` images (`pending_queue.json == []`, `v1/` absent) | YOLO + `annotations.json` | Inactive until operator flags & approves samples |

- **Model Classification**:
  - **Pretrained**: `yolo26n`, `yolo26s`, `yolo26m`, `yolo11n/s/m`, `rtdetr-l`, RapidOCR `PP-OCRv4`, ImageNet `ResNet-50`/`MobileNetV3`.
  - **Custom-Trained**: `exp1`–`exp6` plate detectors (`fraction=0.25` = `629` train imgs, `3–4` epochs locally on CPU); fine-tuned `imagenet_vehicle23_mobilenetv3.pt` (`Top-1 = 76.52%`, unused in server).
  - **Exported ONNX / OpenVINO**: `yolo11n_{416,640}`, `yolo26n_{416,640}`, `yolo26s_640`, `best` (`exp6`) `416` ONNX/IR, `exp5` `416` IR, plus `models/benchmarks/igpu_eval/` FP16/FP32 test exports. **All IRs export `batch=1`.**

---

## 12. Performance Benchmark Audit

### A. Historical Pre-Phase-D CPU Baselines vs. Phase D Intel iGPU Results

> Note: Phase 1–10 runs ran on PyTorch/ONNX/OpenVINO CPU; Phase D runs (`exp_phase_d_full_validation.py`) ran in clean isolated subprocesses separating Load, Compile+Warmup, First Inference, Detector FPS, and E2E Application FPS. Battery vs AC power transitions occurred during some Windows Balanced runs (explicitly noted).

| Benchmark Stage / Preset | Backend / Hardware | Detector FPS | Application FPS | Mean Latency | Median / P95 | Peak RSS |
|---|---|---:|---:|---:|---|---:|
| **Phase 1 Cold Baseline** (8 MP 5-plate still) | PyTorch CPU (unwarmed) | 0.08–1.02 | 0.03–0.15 | `35,014 ms` cold / `6,583 ms` warm | `81.1%` OCR share | — |
| **Phase 10 `realtime`** (8 MP 5-plate still) | PyTorch CPU | — | 0.36 | `2,779.9 ms` warm | P50 `2,841.2 ms` | `617.2 MB` |
| **Phase D `balanced` Image (15x mixed)** | `CPU` (3 runs, PyTorch) | 2.45 | 0.95 | `3,477.36 ms` | Med `1,794.1` / P95 `15,724.5 ms` | `948.6 MB` |
| **Phase D `balanced` Image (15x mixed)** | `INTEL_GPU` (3 runs, `GPU.0 FP16`) | **25.26** (run3: 53.33) | **2.05** (run3: **5.17**) | `1,464.91 ms` (run3: `193.6`) | Med **`150.86`** / P95 `7,548.7 ms` | `1,051.7 MB` |
| **Phase D `balanced` `AUTO` (`-> GPU.0`)** | `AUTO` (`GPU.0 FP16`) | **63.01** | **7.01** | **`142.63 ms`** | Med **`116.81`** / P95 `313.09 ms` | `1,058.3 MB` |
| **Phase D `realtime` Image (15x mixed)** | `CPU` -> `INTEL_GPU` (`GPU.0 FP16`) | 2.85 -> **73.76** | 0.88 -> **3.87** | `1,135.25 -> 258.11 ms` | Med `1,390.2 -> 116.12 ms` | `909.8 -> 1,013.6 MB` |
| **Phase D `balanced` 75f Video** | `CPU` (3 runs: 72.7/228.4/87.1s) | 2.23 | 0.74 | `129.36 s` wall | — | `948.6 MB` |
| **Phase D `balanced` 75f Video** | `INTEL_GPU` (3 runs: 89.9*/8.96/8.68s) | **33.74** (**45.4–47.4** steady) | **5.95** (**8.37–8.64** steady) | **`35.83 s`** (**`8.68–8.96 s`** steady) | — | `1,051.7 MB` |
| **Phase D `realtime` 75f Video** | `CPU` -> `INTEL_GPU` | 2.89 -> **55.37** | 0.91 -> **12.42** | `82.53 s` -> **`6.04 s`** | — | `909.8 -> 1,013.6 MB` |
| **Phase D `accuracy` 75f Video** | `CPU` -> `INTEL_GPU` | 3.59 -> **7.90** | 1.01 -> `0.91` | `73.90 s -> 81.98 s` | Obj & Plate 1.5–2.2x faster; **CPU OCR spiked (`562.5 ms`)** | `1,171.4 -> 1,267.3 MB` |

- **Cold Init / Compile / First-Infer (`Phase D`)**: `balanced INTEL_GPU` model load `2,718.4 ms`, OpenVINO compile + warmup `19,194.2 ms`, first inference `8,160.3 ms` (`balanced AUTO` steady warm cache: `765.7 / 6,289.6 / 535.2 ms`).
- **RAM & GPU%**: Peak RSS stays `1.01–1.27 GB` on `15.70 GB` system RAM (`2.9–4.9 GB` free). Intel UHD Graphics utilization peaked **`21.8–22.7%`** (burst) and **`7.5–13.9%`** (Phase 5 steady windows).
- **10-Minute Sustained Stability (`phase_d_stability_10min.json`)**: `balanced INTEL_GPU` ran **`600.0 s`** uninterrupted on battery (`4,344` frames, `0` errors, `fallback_used=false`), RSS `923.5 MB` -> **`516.8 MB`** (`-406.7 MB` drift, peak `1,053.1 MB`), starting at `108.0 ms` (`8.20–9.28 FPS`) and ending at **`101.20 ms` (`9.25 FPS`)**. *(Earlier battery run `phase_d_stability_10min_with_win_standby.json` entered OS Modern Standby at `452.5s` for `573s` and resumed cleanly onto `GPU.0` with 0 errors.)*

---

## 13. Testing and Code Quality Audit

### Executed Verification Status
| Check | Timing / Scope | Exact Outcome |
|---|---|---|
| `tests/test_system.py` | Executed fresh **during this audit** (`task-2680`) | **6 / 6 PASSED** (CER, association geometry, track vote locking, Colab AST, EXIF transpose, validators) |
| Intel GPU Read-Only Unit Tests (`test_intel_gpu_backend.py`: 3 unit/fallback fns) | Executed fresh **during this audit** (`task-2685`) | **3 / 3 PASSED** (default `INTEL_GPU` + `CPU` + `AUTO` unavailable fallback + object runtime & plate ROI/full-frame runtime fallback + CPU misreport & compile rejection) |
| Live FastAPI Read-Only Endpoints (`:8080`, `PID 26444`) | Executed fresh **during this audit** (`task-2614`, `task-2680`, `task-2685`) | **`200 OK` on all 8 GET routes**: `/api/health` (`INTEL_GPU`, `OpenVINO GPU.0 FP16` x2, `fallback_used=false`), `/api/state`, `/api/samples`, `/api/benchmarks`, `/api/reports`, `/api/recordings`, `/api/hitl/samples`, `/api/export/csv` |
| Full E2E Suites (`test_visionguard_api.py` [5 checks] & `test_intel_gpu_backend.py` [all 4 tests incl. `test_frontend_dist_and_api_intel_gpu_default_e2e`]) | Executed right after final Phase D edit (`task-2581`); **skipped re-run during read-only audit** per Rule 19 because `test_visionguard_api.py` creates/unlinks temp upload/HITL/MP4 files | **PASSED (`exit 0`) in pre-audit post-edit run (`task-2581`)** — full browser DOM + real hardware webcam E2E remain **NOT VERIFIED** |
| Frontend Build (`vite build`) | Built pre-audit (`task-2543`), bundle verified on disk (`task-2663`) | **PASSED (`7.25 s`, `2812` modules -> `frontend/dist/`)** |

- **Missing Tests & Code Quality / Debt**:
  - `pytest` is **not installed** in `.venv` (`No module named pytest`).
  - Zero tests cover `src/app.py` (Gradio), Playwright browser DOM / Chart rendering (which hid the `SecondaryViews.jsx:105` Chart 4 key bug), real USB webcam capture, corrupt image/video upload `400` vs `500` handling, HITL `approve` disk output, concurrent WS + HTTP mutations, or `BH`-series plates.
  - Known debt: duplicate/contradictory preset labels in `src/pipeline.py` docstrings (`"PyTorch @ 640px"` while running OpenVINO GPU), broken hardcoded Phase 1 key lookup in `scripts/exp_phase10_benchmarks.py`, dead Vite template files in `frontend/src/`.

---

## 14. Security and Reliability Audit

| Category | Current Posture & Findings | Risk Level | Recommended Fix |
|---|---|---|---|
| **CORS & Auth** | `allow_origins=["*"]` with `allow_credentials=True` (`server.py:749`); no auth tokens/RBAC anywhere. | **High** (if exposed beyond `127.0.0.1`) | Replace `"*"` with explicit allowlist env var + optional API key for mutating routes. |
| **Upload Validation & Limits** | Extension whitelist (`ALLOWED_UI_*`) + `Path(filename).name` traversal sanitization cleanly applied; **HOWEVER no byte size limit (`await file.read()`) and no magic-byte verification**. | **High** | Enforce streaming size cap (e.g., 25 MB image / 500 MB video) and check image/video header decode safely. |
| **Corrupt File / WS Input Faults** | Bad image raises unhandled `500` (`PIL`); bad video leaves orphaned file before `cap.read()` raises `400`; bad WS base64 exits socket loop. | **Medium** | Wrap decode inside `try/except -> 400 / WS error`, validate video in temp path before persisting. |
| **Secrets & Logs** | `.gitignore` excludes weights/datasets; zero hardcoded API keys/secrets found in `src/` or `backend/`; logs contain local file paths and internal tracebacks only. | **Low** | Maintain clean logging without returning stack traces to clients. |
| **Long-Running Stability & Leaks** | 10-minute `4,344`-frame GPU test passed (`0` errors, negative RSS growth); **HOWEVER** `ObjectTracker.track_plate_cache`/`track_history` accumulate infinitely without eviction, and uploads/MP4s/rejected HITL JPEGs never expire on disk. | **Medium** | Add max-track TTL/LRU eviction + scheduled cleanup for `uploaded_media/`, `pending_images/`, and `results/videos/`. |

---

## 15. Development Completion Status Matrix

Strict assessment across 20 core + discovered capabilities (**Overall Estimate: `68.8%` [`69–72%` band]** = `9 Complete [9.0] + 9 Partial [4.5] + 1 Not Verified [0.25] + 1 Not Implemented [0.0]` out of `20.0`):

| Feature | Status | Verified Evidence | Missing Work |
|---|---|---|---|
| **Image object detection** | **COMPLETE** | `object_detector.py`, `image_processor.py`, `POST /api/infer/image`, live `:8080`, COCO + Phase D 15x parity | Byte-size upload limit + corrupt decode `400` handler |
| **Video object detection** | **COMPLETE** | `video_processor.py`, `WS stream_video`, H.264 MP4 output, `8.37–12.42 FPS` iGPU | Remove UI `max_frames=120` cap; sync `.mkv/.webm` in `/api/samples` |
| **Live camera detection** | **PARTIAL** | WS `camera_frame` drop-oldest worker + `reset_camera` verified via mock API tests | Live browser physical webcam E2E test; clean UI WS `stop` on unmount; base64 try/catch |
| **Multi-object tracking** | **COMPLETE** | ByteTrack (`IDF1=0.8849, MOTA=0.7398, 0 ID switches`) & BoT-SORT; `TrackPlateState` cache | TTL/LRU eviction for multi-hour continuous streams |
| **Number plate detection** | **PARTIAL** | `exp5`/`exp6` IR on `GPU.0 FP16`; IURS test `mAP@50 = 0.878–0.916` | Fix external RGB recall gap (`46–50%`); dynamic batch OpenVINO IR |
| **Number plate OCR** | **PARTIAL** | RapidOCR PP-OCRv4 `21/25 (84.0%)`, CER `0.0476` | Accelerate/replace CPU 6,625-class model; improve small-plate (`50%`) & blur/low-light (`72%`) accuracy |
| **Indian plate validation** | **COMPLETE** | Regex, HSRP noise tokens, `'IND'` strip, `Confirmed/Uncertain/Unreadable` gating | Support `BH`-series plates (`22BH1234AA`) |
| **Vehicle-plate association** | **COMPLETE** | Containment `>= 0.65` + bumper geometry; `8/8` & `10/10` CPU/iGPU parity | Dense multi-motorcycle occlusion evaluation |
| **Intel GPU acceleration** | **COMPLETE** | Default `INTEL_GPU`, `OpenVINO GPU.0 FP16` verified for both detectors, `600s` soak pass | Static `batch=1` ROI dispatch overhead & CPU OCR bottleneck |
| **CPU fallback** | **COMPLETE** | Explicit `CPU`/`AUTO`, strict `INTEL_GPU` enforcement, ROI/full-frame/object runtime fallbacks verified | Graceful boot policy on CPU-only hosts |
| **Dashboard analytics** | **PARTIAL** | Real session timeline, latency, conf bands, plate ablation Recharts render | Fix Chart 4 key (`coco_yolo26_comparison`), expose `active_tracked`, persist history |
| **Performance monitoring** | **COMPLETE** | Stage timings, wall vs frame FPS, analyzed/skipped/dropped counts, real device status | Stream live RSS / GPU% into `/api/state` |
| **Database persistence** | **NOT IMPLEMENTED** | Zero SQL/NoSQL DB; volatile dicts + flat JSON/media files only | Add SQLite/Postgres schema & persistent settings/logs |
| **CSV export** | **COMPLETE** | `/api/export/csv` streams downloadable session CSV (`200 OK` live & tested) | Query/date filtering over persisted DB records |
| **Error handling** | **PARTIAL** | Validation `400`/`404`, settings rollback, WS worker try/except | Upload size caps, image decode `500 -> 400`, frontend `res.ok`/retry guards |
| **Testing** | **PARTIAL** | `test_system.py` (6/6), `test_visionguard_api.py` (5), `test_intel_gpu_backend.py` (4), `vite build` | Install `pytest`, add Playwright UI/webcam E2E, approve HITL & bad-upload tests |
| **HITL curation workflow** | **PARTIAL** | Flag modal + queue + `/api/hitl/*` writing YOLO labels to `hitl_curated/v1` | `v1/` empty on disk (`0` samples); lock JSONs, clean rejected JPEGs, touch Flag button, retrain script |
| **Security & API hardening** | **NOT IMPLEMENTED** | Wildcard CORS + `allow_credentials=True`; no auth or rate limits | Lock down CORS, add optional auth token & upload caps |
| **Legacy Gradio & Colab** | **NOT VERIFIED** | `src/app.py` compiles & notebook AST checks out | Stale `yolo11n.pt` default lacks Phase D mode/iGPU parity |
| **Documentation & reports portal** | **PARTIAL** | `/api/reports` serves 18 `.md/.html/.pdf` docs cleanly | Docs lag behind Phase D GPU default & contain metric/path discrepancies |

---

## 16. Remaining Work Roadmap Summary

Full task breakdown with dependencies, risks, and verification criteria is in [VISIONGUARD_DEVELOPMENT_ROADMAP.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/documentation/VISIONGUARD_DEVELOPMENT_ROADMAP.md):
- **P0 (Critical)**: Fix `server.py` locking & post-video `source_status="LIVE"` sync; add upload size caps & corrupt decode `400` handling; restrict CORS & optional auth; safe startup fallback policy if Intel GPU absent on external host.
- **P1 (High)**: Accelerate/specialize CPU-bound PP-OCRv4 (eliminating `accuracy` regression); close external RGB plate recall (`46–50% -> >=80%`) on GPU training; implement SQLite persistence; fix Chart 4 `coco_yolo26_comparison` & `App.jsx`/`LiveView.jsx` WS/UI bugs.
- **P2 (Medium)**: Benchmark dynamic-batch OpenVINO IR exports; add `ObjectTracker` LRU/TTL eviction + HITL file locking/cleanup; refresh outdated docs/PDFs & Colab notebook; expand pytest + Playwright browser E2E suite.
- **P3 (Future)**: Multi-camera RTSP worker pool; RBAC + disk retention policies; elevated overhead CCTV / night domain generalization.

---

## 17. Phase History (Verified Implementation vs. Documentation Claims)

| Phase / Effort | Documented Claim / Goal | Verified Repo Evidence & Discrepancies |
|---|---|---|
| **Baseline Setup & Dataset Audit** (`prepare_datasets.py`, `exp_coco_and_imagenet.py`, `exp_ocr_and_tracking.py`) | Leakage-free IURS split (`0` overlap from `19,309` raw), COCO-400 YOLO11 baselines, ImageNet-500 & Vehicle-23 fine-tuning, initial ByteTrack vs BoT-SORT & Gradio UI. | **Verified**: `iurs_clean`, `datacluster_eval`, `imagenet_vehicles_23`, `dataset_audit_summary.json`, `coco_eval.json`, `imagenet_eval.json`, `ocr_and_tracking_eval.json`, Git checkpoint `bd29c5b` (`Phase 2 checkpoint`). |
| **Phase 1–3 Optimization & YOLO26 Adoption** (`exp_phase1..3`, `coco_yolo26_and_accel_eval.json`, `coco_rtdetr_vs_yolo_eval.json`) | 6-thread PyTorch tuning, YOLO26n/s/m evaluation replacing YOLO11, RT-DETR-L benchmark (rejected for production), initial OpenVINO CPU latency comparison. | **Verified**: `src/pipeline.py` uses YOLO26n/s; `rtdetr-l.pt` (`0.22 FPS`) offline only. **Doc Gap**: Docs completely omit RT-DETR evaluation; `exp_phase10_benchmarks.py` references wrong JSON key `cold_run_0_total_ms`. |
| **Phase 4–5 Number Plate & OCR Tuning** (`exp_phase4_plate_yolo26.py`, `exp_phase5_ocr_benchmark.py`, `before_after_and_matrix_eval.json`) | Trained `exp5_yolo26n` & `exp6_yolo26s` (promoted to `best.pt`), optimized RapidOCR (`max=320/384`, HSRP/IND filters, `Confirmed/Uncertain/Unreadable`, `84%` exact match), replaced Gradio with React+FastAPI Dashboard + HITL. | **Verified**: Weights & code live cleanly on disk. **Discrepancies**: `exp_phase4_audit_and_eval.py` output JSON/PNG absent; `README.md` L199 still claims `IND` prefix stripping & `v1/` curated data are future/present inaccurately (`v1/` has 0 items). |
| **Intel iGPU Investigation & Phase D Validation + Default Activation** (`src/accel_backend.py`, `exp_phase_igpu_*.py`, `exp_phase_d_full_validation.py`) | Investigated OpenVINO `GPU.0` (`FP16`), exported `exp5` & `yolo26s` companion IRs, fixed `server.py`/`pipeline.py`/UI concurrency & fallback bugs, passed 3x multi-run parity + 10-min `4,344`-frame stability + regression suites, switched default backend `CPU -> INTEL_GPU`. | **Verified Active & Running** (uncommitted changes atop Git `6ab8fb7`): Live `:8080` confirms `INTEL_GPU` default & `OpenVINO GPU.0 FP16` execution. **Doc Gap**: Existing 6 `documentation/*.md/*.pdf` + `README.md` + `Colab.ipynb` predate Phase D and still claim CPU-only execution. |
