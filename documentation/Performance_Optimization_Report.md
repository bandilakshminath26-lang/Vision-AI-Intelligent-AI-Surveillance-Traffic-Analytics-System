# Performance Audit & Optimization Report — AI VisionGuard

> **Quick Summary in Plain English:** Originally, processing one 8 MP street photo took **35.0 seconds cold (6.6 seconds warm)** because OCR upscaled tiny plate crops to huge resolutions (`736px` min-side) using unconstrained threads (`81.1%` of total runtime). After fixing DBNet scaling (`320px` max-side), filtering `IND`/`SUZUKI` stickers, pinning OpenMP thread pools, upgrading detectors to YOLO26, and adding Accuracy/Balanced/Real-Time presets, Real-Time mode processes the same 8 MP photo in **2.78 s** (**2.37x** faster than warm / **12.60x** faster than cold) while OCR exact match jumped from **76.0% to 84.0%**.

## 1. Initial Bottleneck Breakdown (Phase 1 Audit)

Profiling the baseline pipeline on `dc_auto_image_000021_bMXgvtud5K.jpg` (`3264x2448`, 6 vehicles, 4 GT plates) measured **35014.2 ms cold** and **6583.1 ms warm** latency:
- Object Detection: `981.6 ms`
- Sequential ROI + Full-Frame Plate Detection: `260.3 ms`
- OCR Recognition: **`5341.1 ms` (`81.1%` of warm runtime)**

Four root causes drove slowdowns and misreads:
1. **OCR Upscaling Explosion:** RapidOCR DBNet defaulted to `det_limit_type='min', det_limit_side_len=736`, blowing up tiny wide plate crops to `~736x2100 px`.
2. **Wasted Second Pass:** Enhancement always ran both enhanced and plain candidates even after reading a valid Indian plate above `0.86` confidence.
3. **HSRP Sticker Pollution:** `'IND'`, `'SUZUKI'`, and `'AA2013...'` laser codes concatenated onto plates, overflowing `max_chars=12`.
4. **Un-warmed Runtimes & Sequential Plate Calls:** First-frame JIT compilation overhead plus per-vehicle sequential YOLO calls.

## 2. CPU Thread Scaling & Multi-Runtime Contention Finding

| PyTorch Threads | Mean Latency (ms) | P95 (ms) | FPS | Process RSS (MB) |
| --- | --- | --- | --- | --- |
| 4 | 34.62 | 35.85 | 28.88 | 428.1 |
| 6 | 34.42 | 36.07 | 29.06 | 445.3 |
| 8 | 35.25 | 37.57 | 28.37 | 452.3 |
| 10 | 36.19 | 38.68 | 27.63 | 465.6 |

| Model Weight / Export | ImgSz | Runtime Backend | Isolated Mean (ms) | P95 (ms) | FPS |
| --- | --- | --- | --- | --- | --- |
| yolo11n.pt | 640 | PyTorch FP32 CPU | 34.78 | 35.67 | 28.75 |
| yolo11n_640.onnx | 640 | ONNX Runtime CPU | 47.5 | 82.42 | 21.05 |
| yolo11n_640_openvino_model | 640 | OpenVINO FP32 CPU | 47.0 | 51.17 | 21.28 |
| yolo11n.pt | 416 | PyTorch FP32 CPU | 50.95 | 102.99 | 19.63 |
| yolo11n_416.onnx | 416 | ONNX Runtime CPU | 90.61 | 96.18 | 11.04 |
| yolo11n_416_openvino_model | 416 | OpenVINO FP32 CPU | 28.94 | 33.55 | 34.55 |
| yolo26n.pt | 640 | PyTorch FP32 CPU | 68.55 | 172.92 | 14.59 |
| yolo26n_640.onnx | 640 | ONNX Runtime CPU | 260.5 | 326.44 | 3.84 |
| yolo26n_640_openvino_model | 640 | OpenVINO FP32 CPU | 38.79 | 45.06 | 25.78 |
| yolo26n.pt | 416 | PyTorch FP32 CPU | 30.27 | 45.35 | 33.03 |
| yolo26n_416.onnx | 416 | ONNX Runtime CPU | 23.13 | 37.5 | 43.23 |
| yolo26n_416_openvino_model | 416 | OpenVINO FP32 CPU | 19.83 | 21.75 | 50.44 |

> **Critical Engineering Finding:** In isolated single-model tests, `OpenVINO FP32` (`yolo26n_416_openvino_model`) ran at **19.83 ms (50.44 FPS)** vs PyTorch **30.27 ms**. However, loading OpenVINO (TBB threads), PyTorch (libomp), and RapidOCR (ONNX Runtime) concurrently in one process caused severe thread-pool contention, inflating OCR from `~0.77 s` to `9.9 s`. Setting `OMP_WAIT_POLICY=PASSIVE`, `KMP_BLOCKTIME=0`, and running contention-free PyTorch + RapidOCR (`det_limit_type='max'`, `intra_op=4`) restored deterministic speed.

![Isolated CPU Runtime Acceleration & Plate Ablation](../results/graphs/09_yolo26_and_runtime_accel.png)

## 3. YOLO26 Upgrades & Stress Evaluations

| COCO Model | Params (M) | Precision | Recall | mAP@50 | mAP@50-95 | Latency (ms) | Peak RSS (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolo26n | 2.57 | 0.6734 | 0.5201 | 0.5745 | 0.4155 | 63.96 | 790.5 |
| yolo26s | 10.01 | 0.6912 | 0.6091 | 0.667 | 0.4961 | 119.01 | 1009.7 |
| yolo26m | 21.9 | 0.7481 | 0.6456 | 0.7153 | 0.5389 | 1083.67 | 1081.3 |

| Plate Stress / Test Split | Images | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- | --- |
| Untouched IURS Test (`exp6_yolo26s`) | 335 | 0.9213 | 0.8592 | 0.9162 | 0.6372 |
| IURS Small Plates (`rel_area < 0.02`) | 208 | 0.9294 | 0.8634 | 0.9216 | 0.6569 |
| External DataCluster RGB Test | 47 | 0.983 | 0.4615 | 0.6241 | 0.4553 |
| Stress: Low-Light (`gamma=2.15, gain=0.52`) | 47 | 0.778 | 0.5385 | 0.6227 | 0.4363 |
| Stress: Motion Blur (`7px` horizontal) | 47 | 0.9842 | 0.4615 | 0.6581 | 0.4693 |

## 4. Phase 5 OCR Optimization & Negative Ablation

| OCR Configuration | Exact Match | Char Acc | CER | Mean (ms) | P50 (ms) | Conf / Unc / Unr |
| --- | --- | --- | --- | --- | --- | --- |
| Raw PP-OCRv4 (736 min) | 19/25 (76.0%) | 90.0% | 0.0996 | 13328.4 | 13020.3 | 20 / 3 / 2 |
| Dual-Pass Enhanced (384 max) | 21/25 (84.0%) | 95.2% | 0.0476 | 1201.5 | 245.0 | 22 / 2 / 1 |
| Fast Early-Exit (320 max) | 21/25 (84.0%) | 95.2% | 0.0476 | 800.9 | 306.3 | 22 / 2 / 1 |
| CTC Direct-Rec (No DBNet) | 2/25 (8.0%) | 42.4% | 0.5758 | 42.7 | 40.5 | 4 / 14 / 7 |

![OCR Ablation & Before/After Speedup](../results/graphs/10_before_after_and_ocr_optimization.png)

## 5. Before vs. After Benchmark & 11-Scenario End-to-End Matrix

| Mode / Baseline | ObjDet ms | Plate ms | OCR ms | Warmup ms | Total ms | Speedup vs Warm | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Before (Cold Baseline) | - | - | - | - | 35014.2 | - | - |
| Before (Warm Baseline) | - | - | - | - | 6583.1 | 1.00x | - |
| After: Accuracy | 1814.0 | 1904.9 | 10230.3 | 13864.7 | 13949.2 | 0.47x (2.51x cold) | 679.8 MB |
| After: Balanced | 723.3 | 532.7 | 3043.0 | 3042.8 | 4572.3 | 1.44x (7.66x cold) | 553.0 MB |
| After: Realtime | 548.4 | 560.4 | 1515.5 | 2772.4 | 2779.9 | 2.37x (12.6x cold) | 617.2 MB |

| ID | Scenario | Mode | Pass | Latency (ms) | Key Measured Output |
| --- | --- | --- | --- | --- | --- |
| S1 | Single Image Clean Close-Up | balanced | PASS | 1203.2 | TN18D1866 [Confirmed, 0.99] |
| S2 | Multi-Object Urban Road (Person + Vehicles + Plates) | balanced | PASS | 4721.2 | KL35H5834 [Confirmed, 0.99]; KL35F4337 [Confirmed, 0.98]; KL34F [Uncertain, 0.87]; KL34A465 [Confirmed, 0.98]; XL03S6894 [Confirmed, 0.94] |
| S3 | Short Video (15 frames, stride=1, ByteTrack) | balanced | PASS | 2298.9 | unique_tracks=5, ocr_saved=15 |
| S4 | Full Video Stream (75 source frames, stride=2, Real-Time) | realtime | PASS | 1214.7 | analyzed=38/75 (skipped=37), ocr_saved=64 |
| S5 | Daylight Outdoor Scene (Tempo Van) | balanced | PASS | 1087.2 | MP13GA9462 [Confirmed, 0.97] |
| S6 | Night / Low-Light Condition (Gamma=2.15, Gain=0.52) | balanced | PASS | 885.6 | MP13GA9462 [Confirmed, 0.98] |
| S7 | Motion-Blurred Scene (5px horizontal kernel) | balanced | PASS | 969.6 | UP84AE9889 [Confirmed, 0.99] |
| S8 | Distant / Small Vehicles (Size-Gated ROI Skip) | realtime | PASS | 3711.7 | roi_skipped=2/6; plates=KL35H5834, KL35F4337, KL34A465 |
| S9 | Clear Indian Plate Batch (RJ11GB8850, TN58AP5280, MH18AA1002) | balanced | PASS | 1245.0 | exact_plate_hits=2/3 |
| S10 | Partial / Difficult Small Plate (Conservative Uncertainty) | balanced | PASS | 3430.6 | P172152 [Uncertain, 0.82]; AMTS [Uncertain, 0.98]; ? [Unreadable, 0.35] |
| S11 | Live Camera WebSocket (Latest-Frame Drop-Oldest Queue) | balanced | PASS | 10968.2 | frames_returned=1, stale_dropped=1 |
