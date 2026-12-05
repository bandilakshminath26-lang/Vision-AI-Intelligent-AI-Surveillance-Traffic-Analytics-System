# AI-VISION-SYSTEM: Real-Time Object Detection, Multi-Object Tracking & Indian ANPR

An end-to-end, modular computer vision and **Automatic Number Plate Recognition (ANPR)** system built for **Google Colab (CUDA GPU)** and **local Windows/CPU verification**, covering uploaded images (`JPG`, `JPEG`, `PNG`, `WebP`), uploaded videos (`MP4`, `AVI`, `MOV`), and live browser camera feeds.

---

## Key Capabilities & Engineering Contributions

1. **80-Class General Object Detection ([src/object_detector.py](src/object_detector.py)):**
   - Pretrained Ultralytics **YOLO26** (`yolo26n`, `yolo26s`, `yolo26m`) and **YOLO11** (`yolo11n`, `yolo11s`, `yolo11m`) benchmarked across a stratified 400-image `COCO val2017` subset (`3,495` instances), plus isolated PyTorch FP32 vs. ONNX Runtime vs. OpenVINO CPU runtime evaluations.
   - EXIF-safe image loading (`PIL.ImageOps.exif_transpose`) and unified OpenMP passive wait configuration (`OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0`) with optimal 6-thread CPU scheduling.
2. **Leakage-Free Dataset Auditing & Remediation ([scripts/prepare_datasets.py](scripts/prepare_datasets.py)):**
   - Audited **IURS NPDS-v2** (`19,309` raw grayscale `640×640` Roboflow frames across `3,354` unique `V_P_I_<id>_jpg` sources, CC BY 4.0) and discovered severe cross-split data leakage (`train ∩ valid = 1,096`, `train ∩ test = 599` of `736`, `valid ∩ test = 244`).
   - Built a clean **source-grouped split** (`0` cross-split overlap): `train = 2,516` (`2,692` plates), `val = 503` (`539` plates), untouched `test = 335` (`355` plates).
   - Audited **DataCluster Labs** external high-res RGB benchmark (`47` images, `52` plate boxes, `25` ground-truth OCR plate strings) and applied EXIF orientation transposition (`13` transposed during export, `47/47` aligned with XML bounds).
3. **Custom Indian Number Plate Detector ([src/plate_detector.py](src/plate_detector.py)):**
   - Six controlled training experiments comparing `yolo11n/s`, `yolov8n`, `yolo26n`, and `yolo26s` (`exp1`–`exp6`), selected strictly by `val_map50_95` and evaluated on untouched IURS test, small plates (`rel_area < 0.02`), external DataCluster RGB, low-light (`gamma=2.15`), and horizontal motion-blur stress sets.
   - Executes size-gated batched vehicle-ROI detection (`detect_in_vehicle_rois_batched`) plus selective `640px` full-frame fallback and IoU deduplication (`0.45`).
4. **Optimized Two-Line-Aware OCR & Anti-Hallucination Engine ([src/ocr_engine.py](src/ocr_engine.py)):**
   - Uses pretrained **PaddleOCR PP-OCRv4 ONNX** (`rapidocr-onnxruntime`) tuned with `det_limit_type="max"` (`320–384 px` instead of default `min=736 px`), `4` ONNX intra-op threads, smart HSRP/dealer token filtering (`AA2013...`, `'IND'`, `'SUZUKI'`), confident early exit, and explicit **`Confirmed` / `Uncertain` / `Unreadable`** status classification (`84.0%` Exact Match, `95.2%` Char Accuracy).
5. **Multi-Object Tracking, Geometry Linking & Selectable Processing Modes ([src/pipeline.py](src/pipeline.py)):**
   - Supports **ByteTrack** and **BoT-SORT** via Ultralytics + `lapx`, benchmarked using `motmetrics` (`IDF1`, `MOTA`, `ID_Switches`).
   - Provides three runtime modes: **`Accuracy`** (`yolo26s` + `exp6_yolo26s` + dual-pass OCR), **`Balanced`** (`yolo26n` @ 640 + `exp5_yolo26n` + fast OCR), and **`Real-Time`** (`yolo26n` @ 416 + `exp5_yolo26n` + single-candidate OCR, up to `2.37x` faster vs warm baseline and `12.60x` vs cold).
6. **VisionGuard Dashboard & Controlled HITL Curation ([backend/server.py](backend/server.py), [frontend/](frontend/)):**
   - React + Tailwind + Lucide + Recharts dashboard backed by FastAPI + WebSocket (`/ws/stream` with non-blocking latest-frame drop-oldest live camera queue), `8` stat cards (`Current Frame` vs `Unique Tracked`), Plate Inspector modal, CSV export (`/api/export/csv`), and Human-in-the-Loop curation queue (`datasets/hitl_curated/v1/`, zero silent weight mutation).

---

## Model Provenance (Pretrained vs. Custom-Trained vs. Original Engineering)

| Component | Category | Details |
| :--- | :--- | :--- |
| COCO 80-Class Detection (`yolo11n/s/m`) | **Pretrained** | Official COCO weights used directly & benchmarked on stratified `val2017`. |
| ImageNet-500 Evaluators (`MobileNetV3-Large`, `ResNet-50`) | **Pretrained / Fine-Tuned** | Zero-shot 500-class eval using `IMAGENET1K_V2` + custom **fine-tuned** `imagenet_vehicle23_mobilenetv3.pt` on 23 vehicle classes. |
| Custom Plate Detector (`models/number_plate/best.pt`) | **Custom-Trained** | Initialized from COCO-pretrained YOLO weights and trained on source-grouped IURS `iurs_clean`. |
| Scene-Text Recognition (`PP-OCRv4` via `rapidocr-onnxruntime`) | **Pretrained + Custom Engineering** | Pretrained PP-OCRv4 weights + original preprocessing (Lanczos, deskew, CLAHE), two-line row sorting, and anti-hallucination gating. |
| Tracking (`ByteTrack` / `BoT-SORT`) & Orchestration | **Algorithm + Original Logic** | Standard Kalman/Hungarian/CMC trackers integrated with original geometry containment and confidence-weighted `TrackPlateState` cache. |

---

## Verified Experimental Results

All local experiments were executed deterministically (`seed=42`) in `.venv` (`Python 3.11.18`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `ultralytics==8.4.226`, `opencv-python==5.1.0.95`, `rapidocr-onnxruntime==1.4.4`, `onnxruntime==1.32.0`, `gradio==6.33.0`, `motmetrics==1.4.0`, `lapx==0.13.1`) on Windows 11 (`Intel Core i7-13620H`, 16 GB RAM, CPU execution without CUDA GPU).

### 1. General Object Detection — COCO 2017 (`400` Stratified `val2017` Images, `3,495` Instances)

| Model | Params (M) | Precision | Recall | mAP@50 | mAP@50-95 | CPU Latency (ms/img) | CPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo26n` (**Phase 3 Winner - Nano**) | `2.57` | `0.6734` | `0.5201` | `0.5745` | `0.4155` | `63.96` *(19.83 OpenVINO @ 416)* | `15.63` *(50.44 OpenVINO @ 416)* |
| `yolo26s` (**Phase 3 Accuracy Tier**) | `10.01` | `0.6912` | `0.6091` | `0.6670` | `0.4961` | `119.01` | `8.40` |
| `yolo26m` | `21.90` | `0.7481` | `0.6456` | `0.7153` | `0.5389` | `1083.67` | `0.92` |
| `yolo11n` *(Legacy Baseline)* | `2.62` | `0.6262` | `0.5061` | `0.5544` | `0.3992` | `626.36` | `1.60` |
| `yolo11s` | `9.46` | `0.6895` | `0.5903` | `0.6426` | `0.4735` | `930.05` | `1.08` |
| `yolo11m` | `20.11` | `0.7053` | `0.6595` | `0.6979` | `0.5289` | `25526.45` *(RAM paging)* | `0.04` |

### 2. Custom Number Plate Detection — YOLO11/YOLOv8/YOLO26 Ablation & Stress Evals

| Experiment | Weights / ImgSz | Optimizer / Epochs | Train Time | Val Precision | Val Recall | Val mAP@50 | Val mAP@50-95 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`exp6_yolo26s_416_sgd` (Promoted Winner)** | `yolo26s` / `416` | `SGD` (`lr0=0.01`), `3 ep` | `9786.9s` | `0.8951` | **`0.8551`** | **`0.9367`** | **`0.6175`** |
| **`exp1_yolo11n_416_sgd`** *(Prior Winner)* | `yolo11n` / `416` | `SGD` (`lr0=0.01`), `3 ep` | `1099.1s` | `0.8796` | `0.8540` | `0.9221` | `0.5648` |
| `exp5_yolo26n_416_sgd` *(Real-Time Plate)* | `yolo26n` / `416` | `SGD` (`lr0=0.01`), `3 ep` | `733.6s` | **`0.9172`** | `0.8256` | `0.9041` | `0.5505` |
| `exp2_yolo11n_640_adamw` | `yolo11n` / `640` | `AdamW` (`lr0=0.002`), `4 ep` | `2729.4s` | `0.8706` | `0.8312` | `0.9064` | `0.5322` |
| `exp4_yolo11s_416_adamw` | `yolo11s` / `416` | `AdamW` (`lr0=0.0015`), `3 ep` | `814.1s` | `0.8831` | `0.7705` | `0.8672` | `0.4773` |
| `exp3_yolov8n_416_adamw` | `yolov8n` / `416` | `AdamW` (`lr0=0.002`), `3 ep` | `1183.5s` | `0.8457` | `0.6409` | `0.7945` | `0.4210` |

- **Untouched IURS Clean Test (`335` unseen-source images, `355` plates):** `Precision = 0.9213`, `Recall = 0.8592`, **`mAP@50 = 0.9162`, `mAP@50-95 = 0.6372`** (small-plate subset `rel_area < 0.02`: `mAP@50 = 0.9216, mAP@50-95 = 0.6569`).
- **External Cross-Domain DataCluster RGB Test (`47` unseen street RGB images, `52` plates):** `Precision = 0.9830`, `Recall = 0.4615`, `mAP@50 = 0.6241`, `mAP@50-95 = 0.4553`; controlled low-light `mAP@50 = 0.6227`; horizontal motion blur `mAP@50 = 0.6581`.

### 3. OCR Optimization & Before/After End-to-End Speedup (`25` GT Plates + 8 MP Multi-Plate Scene)

| OCR Configuration | Exact Match | Char Accuracy (`1 - CER`) | CER | Mean Latency (ms) | P50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Raw PP-OCRv4 (`det_limit_type=min, 736`) | `19/25 (76.0%)` | `90.0%` | `0.0996` | `13328.38` | `13020.31` |
| Dual-Pass Enhanced (`det_limit_type=max, 384`, Accuracy) | **`21/25 (84.0%)`** | **`95.2%`** | **`0.0476`** | `1201.45` | **`244.99`** |
| **Fast Early-Exit (`det_limit_type=max, 320`, Balanced)** | **`21/25 (84.0%)`** | **`95.2%`** | **`0.0476`** | **`800.93`** *(low-light 123.9 / blur 91.7)* | `306.27` |
| CTC Direct-Rec (`use_det=False`, Negative Ablation) | `2/25 (8.0%)` *(Rejected)* | `42.4%` | `0.5758` | `42.71` | `40.46` |

- **End-to-End Pipeline Before vs. After (8 MP `3264×2448` 5-Plate Street Scene):** Cold baseline `35,014.2 ms` / Warm baseline `6,583.1 ms` -> **`Balanced`: `4,572.3 ms` (`1.44x` warm / `7.66x` cold)** -> **`Real-Time`: `2,779.9 ms` (`2.37x` warm / `12.60x` cold)** (`885–1,203 ms` on single-plate scenes; **`11/11` E2E test scenarios passed**).

### 4. Multi-Object Tracking (`75`-Frame Pan/Zoom Indian Street Sequence, `motmetrics`)

| Tracker | IDF1 | MOTA | ID Switches | Unique Pred Tracks | Mean Track Span | Pipeline CPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ByteTrack** | **`0.8849`** | **`0.7398`** | **`0`** | `9` | `37.67` frames | **`0.37`** (`2729.0 ms/frame`) |
| **BoT-SORT** | `0.8734` | `0.7100` | **`0`** | `7` | **`49.57`** frames | `0.10` (`9737.8 ms/frame`) |

- **Real Public Traffic Video ([real_traffic_sample.mp4](datasets/sample_videos/real_traffic_sample.mp4)):** `180` frames processed in `16.05s` (`11.22 FPS` CPU, `86.78 ms` mean latency). Note on domain gap: this downloaded Intel IoT DevKit clip shows distant top-down overhead CCTV vehicles, causing the side-view COCO model to record only `1` track (`{'cell phone': 1}`) — demonstrating why camera perspective matching matters.

### 5. ImageNet-1K (`00500`–`00999`, `312,386` Archive Images) Classification Study

- **Zero-Shot 500-Class (`2,000` val images, 4/class):** `MobileNetV3-Large` achieved `Top-1 = 82.50%`, `Top-5 = 96.45%` (`34.55 img/s`); `ResNet-50` achieved `Top-1 = 90.15%`, `Top-5 = 98.20%` (`2.22 img/s`).
- **Transfer Learning on 23 Vehicle/Traffic Classes (`2,300` train / `575` val / `575` test, `MobileNetV3-Large`, 4 epochs):** `Best Val Acc = 77.04%`; **Untouched Test Set:** `Top-1 = 76.52%`, `Top-5 = 95.13%`, `Macro-F1 = 0.7623`.

---

## Project Structure

```text
AI-VISION-SYSTEM/
├── notebooks/
│   └── AI_Vision_System_Colab.ipynb       # 14-section modular Colab notebook + JS webcam bridge
├── src/
│   ├── object_detector.py                 # COCO-80 YOLO detector & EXIF image loader
│   ├── plate_detector.py                  # Custom Indian plate detector & trainer
│   ├── ocr_engine.py                      # Enhancement + two-line PP-OCRv4 + guard
│   ├── object_tracker.py                  # ByteTrack/BoT-SORT + geometry link + cache
│   ├── image_processor.py                 # JPG/JPEG/PNG/WebP pipeline & drawing
│   ├── video_processor.py                 # MP4/AVI/MOV tracking & MP4 writer
│   ├── pipeline.py                        # Unified AIVisionPipeline orchestrator
│   └── app.py                             # 3-tab Gradio Blocks web application
├── backend/
│   └── server.py                          # FastAPI + WebSocket inference server & SPA host
├── frontend/                              # React + Tailwind + Lucide + Recharts VisionGuard UI
│   ├── src/
│   │   ├── App.jsx
│   │   └── components/                    # TopHeader, Sidebar, LiveView, SecondaryViews
│   └── dist/                              # Built production frontend bundle served at /
├── scripts/
│   ├── prepare_datasets.py                # Dataset extraction, leakage audit & splits
│   ├── exp_coco_and_imagenet.py           # COCO & ImageNet classification experiments
│   ├── exp_plate_detector.py              # Plate training grid & untouched test eval
│   ├── exp_ocr_and_tracking.py            # OCR ablation, MOT benchmark & sample exports
│   ├── generate_diagrams.py               # 9 vector workflow/architecture diagrams
│   ├── generate_plots.py                  # 16 evaluation plots & confusion matrices
│   ├── build_colab_notebook.py            # Reproducible notebook generator
│   ├── build_pdfs_docs.py                 # Builds Architecture, Code & Viva PDFs
│   └── build_pdfs_handbook.py             # Builds Research Paper & Handbook (PDF/MD)
├── tests/
│   ├── test_system.py                     # Unit & Colab notebook compilation tests
│   └── test_visionguard_api.py            # FastAPI & WebSocket Image/Video/Camera E2E tests
├── models/                                # Saved COCO, ImageNet & custom best.pt weights
├── datasets/                              # Audited splits & benchmark crops/videos
├── results/                               # Metrics JSONs, 25 visuals, annotated images/videos
├── documentation/                         # All 5 academic PDFs + Markdown handbook
└── requirements.txt
```

---

## Reproducible Setup & Execution Commands

### Local Execution (from Workspace Root)

```powershell
# 1. Verify unit, notebook & VisionGuard API/WebSocket tests
.venv\Scripts\python.exe AI-VISION-SYSTEM\tests\test_system.py
.venv\Scripts\python.exe AI-VISION-SYSTEM\tests\test_visionguard_api.py

# 2. Run dataset preparation & leakage audit (requires raw zip archives in workspace root)
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\prepare_datasets.py

# 3. Run COCO & ImageNet benchmarks
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\exp_coco_and_imagenet.py

# 4. Train custom Indian plate detector & evaluate untouched IURS + DataCluster splits
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\exp_plate_detector.py

# 5. Run OCR ablation, ByteTrack/BoT-SORT MOT evaluation & video/image exports
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\exp_ocr_and_tracking.py

# 6. Regenerate diagrams, evaluation plots, and all 5 PDFs + MD handbook
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\generate_diagrams.py
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\generate_plots.py
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\build_pdfs_docs.py
.venv\Scripts\python.exe AI-VISION-SYSTEM\scripts\build_pdfs_handbook.py

# 7. Launch the AI VisionGuard Dashboard (React + FastAPI + WebSocket) at http://127.0.0.1:8080
Push-Location AI-VISION-SYSTEM
..\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8080
Pop-Location

# Optional: Launch the legacy 3-tab Gradio Web UI
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'AI-VISION-SYSTEM'); from src.app import build_gradio_app; build_gradio_app().launch()"
```

### Google Colab Execution (Recommended GPU Mode)

1. Open [notebooks/AI_Vision_System_Colab.ipynb](notebooks/AI_Vision_System_Colab.ipynb) in Google Colab and switch runtime to **T4 GPU** (`Runtime > Change runtime type`).
2. Upload the `AI-VISION-SYSTEM` directory and raw `.zip` dataset archives into Google Drive (`MyDrive`).
3. Run Sections **1 through 14** sequentially—GPU training automatically scales `exp_plate_detector.py` to `fraction=1.0`, `mosaic=0.8`, and `15–25` epochs, saves weights to Drive, enables the browser JavaScript `MediaDevices.getUserMedia` camera capture bridge in Section 13, and launches the shareable Gradio 3-tab interface in Section 14.

---

## Documentation Deliverables ([documentation/](documentation/))

- [Research_Paper.pdf](documentation/Research_Paper.pdf) — 26-section academic engineering paper (with YOLO26 & runtime optimization results).
- [Performance_Optimization_Report.pdf](documentation/Performance_Optimization_Report.pdf) — Phase 1–10 latency audit, OpenVINO/ONNX/PyTorch thread contention analysis, OCR ablation, Before-vs-After speedup & 11-scenario verification matrix.
- [Complete_Code_Explanation.pdf](documentation/Complete_Code_Explanation.pdf) — Verbatim source snippets & line-by-line code walkthroughs across `src/`.
- [Architecture_Document.pdf](documentation/Architecture_Document.pdf) — All 9 system diagrams, ROI/geometry math, and hardware trade-offs.
- [Viva_Preparation.pdf](documentation/Viva_Preparation.pdf) — 2-minute script, 5-minute deep dive, layman explanation & 15 technical Q&As.
- [Complete_AI_Vision_Project_Documentation.pdf](documentation/Complete_AI_Vision_Project_Documentation.pdf) & [Complete_AI_Vision_Project_Documentation.md](documentation/Complete_AI_Vision_Project_Documentation.md) — Unified student learning handbook (Sections A–L).

---

## Known Limitations & Future Improvements

- **Grayscale-to-RGB Domain Shift:** IURS training frames are `640×640` grayscale Roboflow exports, causing mAP@50 to drop from `0.8937` (IURS test) to `0.5837` on high-resolution color DataCluster photos; adding annotated color Indian street scenes into training will directly close this gap.
- **Ultra-Small / Combined-Token Plates:** Plates smaller than `~30 px` height remain challenging, and when DBNet merges the `'IND'` sticker with a 10-character plate into a `13`-character string (e.g., `INDWB42AX7446`), the `max_chars=12` safety rule marks the read `UNREADABLE` rather than risking false text (`IND` prefix stripping before length gating is a straightforward future refinement).
- **OCR Fine-Tuning & Edge Latency:** PP-OCRv4 uses pretrained weights without custom character-level fine-tuning (only `25` GT OCR plates were available locally). Deploying TensorRT/ONNX FP16 on Colab GPUs lifts end-to-end throughput far above CPU (`0.37–11.2 FPS`).
- **Colab Live Camera Transport Latency:** Cloud VMs have no physical USB webcam access; frames capture inside the user's browser and serialize via `eval_js` / WebSocket (`~2–8 FPS` depending on network bandwidth).
