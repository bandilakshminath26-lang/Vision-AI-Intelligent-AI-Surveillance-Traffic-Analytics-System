# VisionGuard AI — UVH-26 OpenVINO Export & Numerical Parity Validation

**Date:** `2026-12-24`  
**Source Evidence JSON:** [openvino_export_and_parity.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/integration/openvino_export_and_parity.json)  
**Consolidated Metrics JSON:** [UVH26_MODEL_METRICS.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/release/UVH26_MODEL_METRICS.json)

---

## 1. Export Pipeline Summary (`PyTorch .pt -> ONNX -> OpenVINO IR FP16 -> Intel GPU.0`)

| Artifact / Step | Path / Details | Size / Checksum | Duration |
| :--- | :--- | :--- | :---: |
| **Source Checkpoint (`.pt`)** | `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` | `57,142,241` B • SHA-256 `12DBEB8F...1D0150` (Matches HF) | `355.85 ms` load |
| **ONNX Export (`.onnx`)** | `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx` (static `1x3x640x640`, opset 18 + `onnxslim`) | `37,948,644` B • SHA-256 `661E6393...3504430` | `10,679.58 ms` |
| **OpenVINO IR FP16 (`.xml/.bin`)** | `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S_640_openvino_model/` (`compress_to_fp16=True` + `metadata.yaml`) | `.xml`: `413,510` B • `.bin`: `18,887,184` B | `3,655.65 ms` |
| **Verified Runtime Devices** | Available `["CPU", "GPU"]` • CPU exec `["CPU"]` • GPU exec `["GPU.0"]` (`<Type: 'float16'>`) | Intel Core i7-13620H / Intel UHD `GPU.0` | Verified |

---

## 2. Raw Output Tensor Parity (Frame 0: `dc_auto_image_000021_bMXgvtud5K.jpg`, `(1, 18, 8400)`)

| Comparison Pair | Max Abs Diff | Mean Abs Diff | Cosine Similarity |
| :--- | :---: | :---: | :---: |
| **PyTorch FP32 vs ONNX FP32** | `0.001022` | `0.000007` | **`1.00000000`** |
| **PyTorch FP32 vs OpenVINO FP16 (`CPU`)** | `1.861801` | `0.006283` | **`0.99999998`** |
| **PyTorch FP32 vs OpenVINO FP16 (`GPU.0`)** | `23.699814` | `0.088147` | **`0.99999454`** |
| **OpenVINO FP16 (`CPU`) vs OpenVINO FP16 (`GPU.0`)** | `23.826324` | `0.089305` | **`0.99999437`** |

---

## 3. End-to-End 5-Image Detection Parity (`conf=0.25, iou=0.60, agnostic_nms=True`)

Tested across 5 real traffic images (`dc_auto_image_000021_bMXgvtud5K.jpg`, `V1_urban_gantry__F0030`, `V2_highway_street_60fps__F0030`, `V3_dense_auto_junction__F0035`, `V5_portrait_dense_market__F0015`):

- **PyTorch CPU vs OpenVINO FP16 CPU:** `100 / 101` boxes matched at `IoU >= 0.50` (`95 / 101` at `IoU >= 0.90`), `98 / 101` exact class agreement.
- **PyTorch CPU vs OpenVINO FP16 `GPU.0`:** **`100 / 101`** boxes matched at `IoU >= 0.50` (`95 / 101` at `IoU >= 0.90`), **`99 / 101`** exact class agreement; `GPU.0` inference ran at **`69.71–84.22 ms`** vs PyTorch CPU **`219.19–349.06 ms`** (`~3–4.5x` detector speedup on battery power `BatteryStatus=1`).

---

## 4. Device Modes & Error-Handling Preservation

- **`CPU`:** Explicitly runs PyTorch `.pt` CPU for `UVH-26`, `Dual Detector`, `YOLO26n`, and ORT CPU OCR (`0` GPU fallback errors).
- **`AUTO`:** Compiles OpenVINO FP16 on `GPU.0` when available; explicitly falls back to CPU with `fallback_used=True` and human-readable `fallback_reason` when iGPU is unavailable or errors at runtime.
- **`INTEL_GPU`:** Requires `GPU.0` for all loaded OpenVINO FP16 detectors and PP-OCRv4; raises `RuntimeError` immediately if GPU or IR is unavailable or corrupted — zero silent CPU fallback.
