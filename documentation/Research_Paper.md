# AI-Powered Real-Time Object Detection, Multi-Object Tracking and Automatic Number Plate Recognition Using Deep Learning

*Academic Engineering Research Report • AI-VISION-SYSTEM / AI VisionGuard (Local Intel Core i7-13620H CPU & Google Colab CUDA T4 Ready)*

## 1. Abstract
Real-time visual scene understanding and Automatic Number Plate Recognition (ANPR) under heterogeneous Indian road conditions require accurate multi-scale object detection, persistent multi-object tracking, tilted/two-line plate localization, and noise-tolerant OCR. We present a modular four-stage deep learning architecture integrating COCO-80 Ultralytics YOLO26/YOLO11 detection, ByteTrack/BoT-SORT tracking with confidence-weighted OCR caching, a custom Indian number plate `YOLO26s` detector trained on a leakage-free source-grouped split of IURS NPDS-v2 (3354 unique source scenes out of 19309 raw Roboflow frames), and an optimized PP-OCRv4 recognition engine (`det_limit_type='max'`, HSRP token filtering, two-line row sorting, `Confirmed`/`Uncertain`/`Unreadable` status gating).
An initial data audit exposed 599/736 test source IDs leaking across raw Roboflow IURS splits and EXIF-orientation swaps in 13/47 DataCluster images. On untouched IURS test scenes (`335` images), `exp6_yolo26s_416_sgd` achieves Precision=`0.9213`, Recall=`0.8592`, mAP@50=`0.9162`, and mAP@50-95=`0.6372`; cross-domain on full-color DataCluster RGB photos (`47` images) it generalizes at Precision=`0.9830`, mAP@50=`0.6241`. Our Phase 5 OCR optimization lifts exact full-plate match on DataCluster ground-truth plates from `76.00%` to `84.00%` while reducing Character Error Rate from `9.96%` to `4.76%`, and Real-Time end-to-end latency speeds up `2.37x` over warm baseline (`12.60x` over cold). Separately, fine-tuning ImageNet-1K classes 00500–00999 (`312,386` images) reaches `76.52%` Top-1 accuracy across 23 fine-grained road-vehicle categories.

## 2. Introduction, Problem Statement & Objectives (Sections 2–4)
- **Challenge:** Generic COCO detectors do not detect license plates; raw PP-OCRv4 upscales tiny plates excessively (`13.3s/plate`) and misreads stacked two-line bike plates or `'IND'` holograms; raw Roboflow splits leak near-duplicate augmented frames between train and test.
- **Core Objectives:** Leakage-free IURS splitting, EXIF alignment on smartphone RGB images, YOLO26 + runtime thread-contention elimination, DBNet max-side OCR acceleration, ByteTrack/BoT-SORT track caching, strict separation of ImageNet-1K classification from bounding-box detection, and delivery of the VisionGuard React + FastAPI web application.

## 3. Literature Review & Related Work (Sections 5–7)
Single-stage YOLO architectures (Redmon et al., 2016; Ultralytics YOLO11/YOLO26), MS COCO (Lin et al., 2014), ImageNet (Deng et al., 2009), MobileNetV3 (Howard et al., 2019), ByteTrack (Zhang et al., 2022), BoT-SORT (Aharon et al., 2022), and PP-OCRv3/v4 DBNet+SVTR (Li et al., 2022).

## 4. Audited Datasets & Preprocessing (Sections 8–9)
| Dataset | Source / License | Role | Audit & Split Notes |
| --- | --- | --- | --- |
| COCO 2017 (Stratified Val) | cocodataset.org / CC BY 4.0 | 80-class general detection eval | 400 stratified val2017 images covering person, bicycle, car, motorcycle, bus, truck, etc. |
| ImageNet-1K (00500–00999) | IMAGENET DATASET.zip | Zero-shot 500-cls & 23-cls vehicle transfer learning | 312386 images; classification ONLY (never mixed into detection). |
| IURS NPDS-v2 | Roboflow Universe / CC BY 4.0 | Custom Indian plate train/val/test | 19,309 raw frames from 3,354 unique sources (`599` test sources leaked). Clean source split: 2,516 train / 503 val / 335 test. |
| DataCluster Indian Plates | NUMBERPLATE DATASET -1.zip | External RGB test & GT OCR | 47 high-res photos (`52` plates, `25` GT plate strings); `13` EXIF-transposed. |

![Figure 1: Dataset Audit & Clean Splits](../results/graphs/01_dataset_audit_and_splits.png)

## 5. Methodology, Architecture & Mathematical Foundations (Sections 10–16)
- **Pipeline Stages:** EXIF transpose -> COCO YOLO26/11 detection -> ByteTrack/BoT-SORT tracking -> padded (`+8%`) vehicle ROI batched plate detection + full-frame fallback -> Lanczos/deskew/CLAHE + row-sorted PP-OCRv4 -> containment (`>=0.65`) & vertical bumper plausibility link -> track-level weighted vote cache -> FastAPI/WebSocket/UI output.
- **Metrics:** `IoU = Area(A∩B)/Area(A∪B)`, `Precision = TP/(TP+FP)`, `Recall = TP/(TP+FN)`, `CER = (S+D+I)/N_gt`, and `IDF1 = 2*IDTP / (2*IDTP + IDFP + IDFN)`.

![Figure 2: End-to-End Architecture](../results/graphs/diagrams/diag_01_overall_system.png)

## 6. Experimental Hyperparameters & Results (Sections 17–21)
| Experiment | Init Weights | ImgSz | Batch | Epochs | Opt | LR0 | Val mAP50 | Val mAP50-95 | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp1_yolo11n_416_sgd | yolo11n.pt | 416 | 8 | 3 | SGD | 0.01 | 0.9221 | 0.5648 | 1099s |
| exp2_yolo11n_640_adamw | yolo11n.pt | 640 | 8 | 4 | AdamW | 0.002 | 0.9064 | 0.5322 | 2729s |
| exp3_yolov8n_416_adamw | yolov8n.pt | 416 | 8 | 3 | AdamW | 0.002 | 0.7945 | 0.4210 | 1184s |
| exp4_yolo11s_416_adamw | yolo11s.pt | 416 | 4 | 3 | AdamW | 0.0015 | 0.8672 | 0.4773 | 814s |
| exp5_yolo26n_416_sgd | yolo26n.pt | 416 | 8 | 3 | SGD | 0.01 | 0.9041 | 0.5505 | 734s |
| exp6_yolo26s_416_sgd | yolo26s.pt | 416 | 4 | 3 | SGD | 0.01 | 0.9367 | 0.6175 | 9787s |

| YOLO26 COCO Model | Params (M) | Precision | Recall | mAP@50 | mAP@50-95 | CPU Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| yolo26n | 2.57 | 0.6734 | 0.5201 | 0.5745 | 0.4155 | 63.96 |
| yolo26s | 10.01 | 0.6912 | 0.6091 | 0.6670 | 0.4961 | 119.01 |
| yolo26m | 21.9 | 0.7481 | 0.6456 | 0.7153 | 0.5389 | 1083.67 |

| Evaluation Benchmark | Key Measured Metrics |
| --- | --- |
| IURS Untouched Test (`exp6_yolo26s_416_sgd`, 335 imgs) | Precision=0.9213, Recall=0.8592, mAP@50=0.9162, mAP@50-95=0.6372 |
| DataCluster External RGB (47 imgs) | Precision=0.9830, Recall=0.4615, mAP@50=0.6241, mAP@50-95=0.4553 |
| Phase 5 OCR (25 GT plates) | Baseline `76.00%` (`13,328 ms`) -> Fast Early-Exit `84.00%` (`800.9 ms`, CER `4.76%`) |
| MOT Tracking | ByteTrack IDF1=`0.8849`, ID Switches=`0` \| BoT-SORT IDF1=`0.8734`, ID Switches=`0` |
| End-to-End 8 MP Scene (`dc_auto_image_000021`) | Before: Cold `35,014 ms` / Warm `6,583 ms` -> Balanced `4572.3 ms` \| Real-Time `2779.9 ms` (`2.37x` warm speedup) |

![YOLO26 & Runtime Acceleration](../results/graphs/09_yolo26_and_runtime_accel.png)

![OCR Optimization & Before vs After Speedup](../results/graphs/10_before_after_and_ocr_optimization.png)

## 7. Discussion, Limitations, Future Work & Conclusion (Sections 22–26)
- **Key Findings:** YOLO26 surpassed YOLO11 across COCO and IURS ANPR (`0.5757 -> 0.6372` test mAP@50-95); preventing Roboflow cross-split leakage eliminated inflated accuracy; capping DBNet at `det_limit_type='max' (320px)` + `OMP_WAIT_POLICY=PASSIVE` removed multi-runtime CPU bottlenecks.
- **Honest Limitations:** Grayscale IURS training leaves a color domain gap on wide RGB photos (`46.15%` DataCluster recall), `<30px` blurry crops remain conservatively marked `Unreadable`, and CPU execution on 8 MP images stays multi-second (Colab T4 GPU recommended for high-FPS HD streams).
- **Original Contributions:** Leakage-free IURS split, DataCluster EXIF correction, YOLO26 + runtime contention tuning, two-line Indian plate OCR optimization, geometry-verified track caching, controlled HITL queue (`datasets/hitl_curated/v1/`), and full-stack FastAPI + React VisionGuard application.
