# Complete AI Vision Project Documentation

Single Student Learning & Implementation Handbook for `AI-VISION-SYSTEM`.


## A. Complete Project Overview

AI VisionGuard is an end-to-end Object Detection, Multi-Object Tracking, and Automatic Number Plate Recognition (ANPR) system processing uploaded images (JPG/JPEG/PNG/WebP), uploaded videos (MP4/AVI/MOV), and live browser camera feeds via a FastAPI + React dashboard and a modular Google Colab GPU notebook.


- **Tech Stack:** Python 3.11, PyTorch, Torchvision, Ultralytics YOLO26/YOLO11, OpenCV, RapidOCR (PP-OCRv4 ONNX), FastAPI, WebSockets, React + Tailwind CSS, Recharts, ReportLab, Matplotlib.

| Feature / Component | Status | Implementation Details |
| --- | --- | --- |
| 80-Class General Detection | Implemented & Evaluated | Ultralytics YOLO26n/s/m & YOLO11 COCO models evaluated on 400 stratified val2017 images. |
| Custom Indian Plate Detector | Custom-Trained (YOLO26s) | Trained on 2,516 leakage-free IURS scenes; tested on 335 IURS test + 47 DataCluster RGB images. |
| Optimized Plate OCR | Implemented & Evaluated | PP-OCRv4 with 320px/384px DBNet max-limit, HSRP token filtering & Confirmed/Uncertain/Unreadable gating. |
| MOT Tracking + OCR Cache | Implemented & Evaluated | ByteTrack (IDF1=0.8849) & BoT-SORT with geometry containment (>=0.65) and weighted vote locking. |
| ImageNet-1K 500-Class Study | Implemented & Evaluated | Zero-shot eval (2,000 images / 500 classes) + fine-tuned MobileNetV3-Large on 23 vehicle classes. |
| VisionGuard Full-Stack App | Running Locally & Tested | React + Tailwind dashboard + FastAPI + WebSocket latest-frame camera queue + CSV export + HITL curation. |
| Colab GPU Notebook | Implemented & Verified | 14-section Colab notebook for T4 GPU training and standalone experiments. |


## B. Complete System Architecture (All 9 Diagrams)

Below are all nine architectural and data-flow diagrams showing how raw pixels flow through frame preprocessing, object detection, tracking, ROI plate localization, crop enhancement, OCR, geometry association, and final annotation.

#### Diagram 1: Overall end-to-end system architecture.
![Diagram 1: Overall end-to-end system architecture.](../results/graphs/diagrams/diag_01_overall_system.png)

#### Diagram 2: General 80-class COCO YOLO object detection pipeline.
![Diagram 2: General 80-class COCO YOLO object detection pipeline.](../results/graphs/diagrams/diag_02_object_detection.png)

#### Diagram 3: Custom Indian number plate training & vehicle-ROI detection.
![Diagram 3: Custom Indian number plate training & vehicle-ROI detection.](../results/graphs/diagrams/diag_03_plate_detection.png)

#### Diagram 4: Crop enhancement (Lanczos, deskew, CLAHE) & PP-OCRv4 recognition.
![Diagram 4: Crop enhancement (Lanczos, deskew, CLAHE) & PP-OCRv4 recognition.](../results/graphs/diagrams/diag_04_ocr_workflow.png)

#### Diagram 5: ByteTrack/BoT-SORT tracking, geometry linking & OCR cache.
![Diagram 5: ByteTrack/BoT-SORT tracking, geometry linking & OCR cache.](../results/graphs/diagrams/diag_05_tracking_workflow.png)

#### Diagram 6: Complete single-image inference workflow.
![Diagram 6: Complete single-image inference workflow.](../results/graphs/diagrams/diag_06_image_workflow.png)

#### Diagram 7: Frame-by-frame video tracking & annotated MP4 export.
![Diagram 7: Frame-by-frame video tracking & annotated MP4 export.](../results/graphs/diagrams/diag_07_video_workflow.png)

#### Diagram 8: Browser WebSocket / Colab live camera capture workflow.
![Diagram 8: Browser WebSocket / Colab live camera capture workflow.](../results/graphs/diagrams/diag_08_live_camera_workflow.png)

#### Diagram 9: Python module dependency & data flow across AI-VISION-SYSTEM/src/.
![Diagram 9: Python module dependency & data flow across AI-VISION-SYSTEM/src/.](../results/graphs/diagrams/diag_09_module_dataflow.png)


## C. Complete Implementation Explanation (Modules, Backend & UI)

Every file inside AI-VISION-SYSTEM/ has one clear job (see Complete_Code_Explanation.md for step-by-step plain-English explanations and code walkthroughs).


| Module | Key Symbols | Plain-English Role |
| --- | --- | --- |
| src/__init__.py | OpenMP / TBB env pins | Sets OMP_WAIT_POLICY=PASSIVE & KMP_BLOCKTIME=0 to avoid CPU thread contention. |
| src/object_detector.py | ObjectDetector, DetectedObject, load_image_bgr() | Fixes rotated EXIF photos -> detects 80 COCO classes & motor vehicles. |
| src/plate_detector.py | PlateDetector, DetectedPlate | Batched vehicle-ROI & full-frame custom plate localization + crop extraction. |
| src/ocr_engine.py | NumberPlateOCR, OCRResult, levenshtein_distance() | 320px/384px max DBNet, Lanczos/CLAHE/deskew, HSRP filtering, status gating. |
| src/object_tracker.py | ObjectTracker, TrackPlateState, associate_plate_to_vehicle() | Persistent ByteTrack/BoT-SORT IDs, >=0.65 containment link & vote OCR cache. |
| src/image_processor.py | ImageProcessor, draw_frame_annotations() | Validates images, renders color boxes + zoomed plate insets + telemetry. |
| src/video_processor.py | VideoProcessor, VideoProcessingResult | Processes MP4/AVI/MOV videos, reports analyzed vs skipped frames & FPS. |
| src/pipeline.py | AIVisionPipeline, PROCESSING_MODE_CONFIGS | Coordinates Accuracy / Balanced / Real-Time execution across all 4 models. |
| backend/server.py | FastAPI app, /api/infer/image, /ws/stream, /api/hitl/* | Streams WebSocket video/webcam frames, serves React SPA, CSV export & HITL queue. |
| frontend/src/ | App.jsx, LiveView.jsx, SecondaryViews.jsx | Dark-navy VisionGuard React UI with Live View, Search, Analytics, Reports & Settings. |


### Notebook Section Execution Order (notebooks/AI_Vision_System_Colab.ipynb)

The Colab notebook contains 14 sequential code sections covering GPU/VRAM verification, Google Drive mounting, dependency installation, leakage-free dataset preparation, COCO & ImageNet benchmarks, custom plate detector training sweep, untouched test evaluation, OCR/tracking benchmarks, image/video inference, and browser JS webcam capture.


## D. Deep Learning and Mathematical Foundations


### Computer Vision & CNNs

Computer vision enables software to extract semantic meaning from pixel arrays. A Convolutional Neural Network (CNN) slides learnable filter kernels K across an image I: (I * K)(i,j) = sum_m sum_n I(i+m, j+n) K(m,n), building hierarchical representations from edges to vehicle silhouettes and character strokes.


### Image Classification vs. Object Detection

Classification predicts one label for the whole image (e.g., 'sports car'). Object detection predicts a set of boxes [x1, y1, x2, y2], objectness/class confidences, and category IDs per instance.


### How YOLO Works

YOLO divides an image into multi-scale grids (P3/P4/P5 strides 8/16/32) and predicts class probabilities plus anchor-free bounding-box distances from each grid center in a single forward pass.


### Transfer Learning

Instead of training millions of weights from random noise, we initialize from COCO-80 (for YOLO) or ImageNet-1K (for MobileNetV3-Large), adapting high-level feature maps to Indian number plates or 23 road-vehicle classes with far less data.


### Bounding Boxes, Confidence & NMS

A box is parameterized by corners (x1, y1, x2, y2) or center/size (cx, cy, w, h). Confidence reflects P(class) * IoU. Non-Maximum Suppression keeps the highest-scoring box and removes overlapping duplicates exceeding IoU > 0.45.


### Image Preprocessing & Data Augmentation

Preprocessing ensures clean input distributions (EXIF transpose, Lanczos upscaling, CLAHE). Augmentation (mosaic, random rotation, HSV jitter) synthesizes diverse variations ONLY inside the training split to curb overfitting.


## E. Dataset & Training Documentation

Four datasets were audited and utilized strictly according to their annotation capabilities. In IURS NPDS-v2 (CC BY 4.0), raw Roboflow splits contained 19,309 augmented 640x640 grayscale frames derived from 3,354 original sources (V_P_I_*), causing 599/736 test sources to leak into train. Grouping by source prefix yielded 2,516 train (2,692 boxes), 503 val (539 boxes), and 335 untouched test (355 boxes) with 0 overlap. In DataCluster Labs (47 RGB images, 52 plates, 25 OCR ground-truth strings), 13 images required EXIF transposition to align pixels with XML annotations. In ImageNet-1K (00500–00999; 312,386 images across 500 classes), we extracted 2,000 zero-shot validation images (4/class) plus 3,450 images across 23 road-vehicle/traffic classes (100 train / 25 val / 25 test per class).


| Experiment | Weights | ImgSz | Batch | Epochs | Optimizer | LR0 | Val mAP@50 | Val mAP@50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp1_yolo11n_416_sgd | yolo11n.pt | 416 | 8 | 3 | SGD | 0.01 | 0.9221 | 0.5648 |
| exp2_yolo11n_640_adamw | yolo11n.pt | 640 | 8 | 4 | AdamW | 0.002 | 0.9064 | 0.5322 |
| exp3_yolov8n_416_adamw | yolov8n.pt | 416 | 8 | 3 | AdamW | 0.002 | 0.7945 | 0.4210 |
| exp4_yolo11s_416_adamw | yolo11s.pt | 416 | 4 | 3 | AdamW | 0.0015 | 0.8672 | 0.4773 |
| exp5_yolo26n_416_sgd | yolo26n.pt | 416 | 8 | 3 | SGD | 0.01 | 0.9041 | 0.5505 |
| exp6_yolo26s_416_sgd | yolo26s.pt | 416 | 4 | 3 | SGD | 0.01 | 0.9367 | 0.6175 |

Training Steps: (1) Prepare leakage-free YAML splits -> (2) Validate [0,1] boxes -> (3) Initialize COCO-pretrained weights -> (4) Configure mosaic/rotation/HSV augmentations (Colab GPU: fraction=1.0, mosaic=0.8, 15-25 epochs; local CPU run: controlled fraction=0.25 [629 imgs/epoch], mosaic=0.0, 3-4 epochs) -> (5) Optimize CIoU + DFL + BCE losses via backpropagation -> (6) Monitor val loss & patience early stopping -> (7) Select best checkpoint strictly via val mAP@50-95 -> (8) Evaluate once on untouched 335 IURS test and 47 DataCluster RGB -> (9) Export best.pt to models/number_plate/.


## F. Model Results & Experimental Analysis

Every number below was directly measured during local script execution. Custom Plate Detector (exp6_yolo26s_416_sgd) achieved IURS Test Precision=0.9213, Recall=0.8592, mAP@50=0.9162, mAP@50-95=0.6372, and generalized cross-domain to full-color DataCluster RGB photos with Precision=0.9830, Recall=0.4615, mAP@50=0.6241. Optimized OCR exact full-plate match increased to 84.00% with Character Accuracy 95.24% (CER 4.76%). ByteTrack achieved IDF1=0.8849, MOTA=0.7398, ID Switches=0 at 0.37 CPU FPS; BoT-SORT achieved IDF1=0.8734, MOTA=0.7100, ID Switches=0 at 0.1 CPU FPS. ImageNet 23-class fine-tuned MobileNetV3-Large reached 76.52% Top-1 and 95.13% Top-5 accuracy.

![COCO 2017 multi-scale comparison and key traffic per-class AP.](../results/graphs/02_coco_model_comparison.png)

![ImageNet-500 zero-shot and Vehicle-23 transfer-learning convergence.](../results/graphs/03_imagenet_benchmarks.png)

![Plate detector ablation and cross-domain RGB test generalization.](../results/graphs/04_plate_detector_experiments.png)

![Training/validation loss and metric trajectories.](../results/graphs/04b_plate_training_curves.png)

![OCR raw vs enhanced ablation and ByteTrack vs BoT-SORT.](../results/graphs/06_ocr_and_tracking_benchmarks.png)

![OCR correct predictions vs difficult/small error cases.](../results/graphs/06b_ocr_examples_grid.png)

![End-to-end annotated sample predictions.](../results/graphs/07_end_to_end_prediction_gallery.png)

![Runtime acceleration comparison and YOLO26 plate training ablation.](../results/graphs/09_yolo26_and_runtime_accel.png)

![Phase 5 OCR optimization and Before vs. After end-to-end latency.](../results/graphs/10_before_after_and_ocr_optimization.png)


## G. Complete Execution Guide (Local & Google Colab)

To run locally: activate .venv, launch python -m uvicorn backend.server:app --host 127.0.0.1 --port 8080 inside AI-VISION-SYSTEM/, and open http://127.0.0.1:8080 in your browser. To train or evaluate on GPU in Google Colab: open notebooks/AI_Vision_System_Colab.ipynb, select Runtime > T4 GPU, mount Drive, and run Sections 1 through 14 sequentially.


### Common Errors & Troubleshooting

- cv2.VideoCapture(0) fails inside headless cloud VMs: Expected behavior on Colab because remote VMs have no physical webcam; use local VisionGuard browser webcam WebSocket streaming or Colab Section 13 JS bridge.
- Rotated phone photos yield wrong boxes or vertical OCR: Always load images through load_image_bgr() which applies PIL ImageOps.exif_transpose().
- Multiple CPU runtimes (OpenVINO + PyTorch + ONNX Runtime) slow down OCR: Fixed automatically by src/__init__.py (OMP_WAIT_POLICY=PASSIVE, KMP_BLOCKTIME=0) and Balanced/Real-Time presets.

## H. Project Folder & File Structure

```text
AI-VISION-SYSTEM/
├── backend/server.py                  # FastAPI REST API + WebSocket + HITL endpoints
├── frontend/src/                      # React + Tailwind CSS VisionGuard Dashboard
├── notebooks/AI_Vision_System_Colab.ipynb
├── src/                               # __init__, object_detector, plate_detector, ocr_engine,
│                                      # object_tracker, image_processor, video_processor, pipeline
├── scripts/                           # prepare_datasets, exp_* benchmarks, generate_plots, build_pdfs_*
├── models/                            # yolo26n/s, yolo11n/s/m & number_plate/best.pt + ONNX/OpenVINO
├── datasets/                          # coco, imagenet, indian_number_plates & hitl_curated/v1
├── results/                           # metrics/*.json, graphs/*.png, images/*.jpg, videos/*.mp4
└── documentation/                     # Human-readable .md, .html, and .pdf files
```


## I. Practical End-to-End Walkthrough (Real Image & Video)

Trace on real 8 MP sample dc_auto_image_000021_bMXgvtud5K.jpg (3264x2448, 6 vehicles, 4 GT plates): (1) load_image_bgr fixes EXIF orientation -> (2) YOLO26 detects vehicles and people -> (3) PlateDetector runs batched ROI scan inside vehicle bumpers -> (4) NumberPlateOCR reads KL35H5834, KL35F4337, KL34A465, XL03S6894 cleanly -> (5) Balanced mode completes in 4572.3 ms and Real-Time mode completes in 2779.9 ms (vs 6583.1 ms warm / 35014.2 ms cold baseline). In video mode (multi_vehicle_indian_street_gt.mp4), ByteTrack maintains persistent track IDs and track-level OCR voting saves repeated inference.


## J. Original Contributions, Limitations & Future Improvements

Pretrained models reused: COCO-80 YOLO26/YOLO11 weights, ImageNet-1K MobileNetV3/ResNet-50 backbones, PaddleOCR PP-OCRv4 ONNX text models, ByteTrack/BoT-SORT trackers. Custom-trained / fine-tuned models: IURS Indian Plate YOLO26s detector (models/number_plate/best.pt) and Vehicle-23 classifier (imagenet_vehicle23_mobilenetv3.pt). Original engineering: Roboflow source-leakage audit & grouped splitter, DataCluster EXIF alignment, DBNet max-side & OpenMP thread-contention resolution, HSRP filtering, Confirmed/Uncertain/Unreadable gating, controlled HITL v1 queue, and full-stack VisionGuard FastAPI + React dashboard.


## K. Student Learning & Viva Preparation Summary

See documentation/Viva_Preparation.md (or Viva_Preparation.html) for the 2-minute pitch, 5-minute deep dive, zero-background analogy, and all 15 technical Q&As.


## L. Reproducibility & Verification Checklist

- Unit & notebook syntax tests: tests/test_system.py (6/6 passing) and End-to-End FastAPI/WebSocket API suite: tests/test_visionguard_api.py (6/6 passing).
- Saved metric JSONs in results/metrics/: dataset_audit_summary.json, coco_eval.json, coco_yolo26_and_accel_eval.json, imagenet_eval.json, plate_yolo26_eval.json, ocr_phase5_eval.json, ocr_and_tracking_eval.json, before_after_and_matrix_eval.json.
- Visual artifacts & readable docs: all evaluation charts in results/graphs/, architecture diagrams in results/graphs/diagrams/, and Markdown (.md) + Web HTML (.html) + printable PDFs in documentation/.
