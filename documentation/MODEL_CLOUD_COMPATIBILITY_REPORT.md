# VisionGuard AI — Model Cloud Compatibility & Parity Report (`MODEL_CLOUD_COMPATIBILITY_REPORT.md`)

**Report Timestamp:** 2026-12-25 16:01 IST (`CLOUD_PERFORMANCE_BENCHMARKS.json`)  
**Phase 6 Sealed Integrity:** `71` checked items, `0` mismatches (`ok: true`)  
**Local Measurement Power State:** Battery (`BatteryStatus=1`, `is_ac_power=false`)

---

## 1. Model Asset Inventory & Cryptographic Verification

All production and candidate model weights remained completely intact and uncorrupted throughout cloud migration:

| Model / Role | File Path | Size (Bytes) | Verified SHA-256 | Cloud Target Runtime |
| :--- | :--- | ---: | :--- | :--- |
| **YOLO26n (General + COCO Vehicles, PyTorch)** | `models/object_detection/yolo26n.pt` | 5,544,453 | `9B09CC8BF347F0FC8A5F7657480587F25DB09B34BF33B0652110FB03A8AD4FEF` | PyTorch CUDA (`cuda:0`) / OpenVINO FP16 |
| **YOLO26n 640 OpenVINO IR (XML / BIN)** | `models/object_detection/yolo26n_640_openvino_model/yolo26n.{xml,bin}` | 364,755 / 9,736,752 | `71CA8586C3C14DA217D26B6732BD2D57852325A497E4026271955E65ED1B71CB` / `88E7BD3CDFA8D1859C5A4DED9364CF520916ACEEC482266031B42D4F53657F37` | OpenVINO `GPU.0` / `CPU` |
| **YOLO26s (Accuracy Mode, PyTorch)** | `models/object_detection/yolo26s.pt` | 20,422,725 | `646F8BC3FE0A656803D95C294F7852321748CB29D13466A1AF8862E2DB384A1B` | PyTorch CUDA (`cuda:0`) / OpenVINO FP16 |
| **UVH-26 YOLOv11-S (14 Indian Classes, PyTorch)** | `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` | 57,142,241 | `12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150` | PyTorch CUDA (`cuda:0`) / OpenVINO FP16 |
| **UVH-26 640 OpenVINO IR (XML)** | `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S_640_openvino_model/UVH-26-MV-YOLOv11-S.xml` | 413,510 | `2F7D9C2ECB5B9E32CA7A02D58A496A0F244D39F4D6F7C39176B8884F063C8AFB` | OpenVINO `GPU.0` / `CPU` |
| **Number Plate Detector (Default Base)** | `models/number_plate/best.pt` | 20,275,333 | `5AF05BED92129D9A81FC75893C55618457C8D4C5C3FA35FB243D6517AD7456AE` | PyTorch CUDA (`cuda:0`) |
| **Number Plate Detector (`exp5_yolo26n_416_sgd`)** | `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best.pt` | 5,422,341 | `1363BB933F18DC5E5F18322F69870B85229CDEB79903905EAB6A4965B3FD7321` | PyTorch CUDA (`cuda:0`) / OpenVINO `best_416` |
| **Custom Fine-Grained Vehicle CNN (MobileNetV3-Large, 23 Classes)** | `models/object_detection/imagenet_vehicle23_mobilenetv3.pt` | 17,135,137 | `EFAC65F947426DAE3E88C04B2B4343F4D9FFF43CEDACEE1F957F606C36EFC31D` | PyTorch CUDA (`cuda:0`) / CPU via `VehicleClassifierCNN` & `/api/cnn/classify` |

---

## 2. Backend & Runtime Routing Compatibility

- **`src/hardware_manager.py`**: Detects Windows/Linux OS, CPU cores, system RAM, NVIDIA CUDA (`torch.cuda` + `nvidia-smi`), Intel OpenVINO (`CPU`, `GPU`), AMD ROCm / DirectML, ONNX Runtime execution providers (`CUDAExecutionProvider`, `DmlExecutionProvider`, `ROCMExecutionProvider`), and live GPU memory telemetry (`vram_total_mb`, `vram_allocated_mb`, `vram_used_mb`, `gpu_util_pct`).
- **`src/accel_backend.py`**: `VALID_ACCEL_BACKENDS = {"CPU", "INTEL_GPU", "CUDA", "NVIDIA_CUDA", "AUTO"}`.
  - When `CUDA` is requested without an NVIDIA CUDA runtime, `resolve_component_accel` raises `RuntimeError` immediately rather than silently falling back or faking GPU execution.
  - When `AUTO` is selected (cloud Docker default), it prioritizes `CUDA -> INTEL_GPU -> CPU`.
- **`src/ocr_engine.py`**: Adds `ort_cuda` path (`CUDAExecutionProvider`) alongside validated `ov_gpu`, `ov_cpu`, and `ort_cpu`, keeping the exact 6,625-character PP-OCRv4 CTC dictionary intact.
- **`src/object_detector.py`**: Adds `VehicleClassifierCNN` (`mobilenet_v3_large`, `224x224` RGB normalization, `cuda:0` when available else `cpu`) exposing all 23 classes (`00511_convertible` through `00920_traffic_light`) via `POST /api/cnn/classify`.

---

## 3. Measured Host Pipeline Latency (5-Sample `datacluster_eval/images/test`, Battery Power)

*(Recorded directly in `release/CLOUD_PERFORMANCE_BENCHMARKS.json`; `BatteryStatus=1`)*

| Pipeline Profile | Requested Backend | Object / Plate Devices | OCR Device | Mean E2E (ms) | Effective FPS | Objects / Plates Count |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `yolo26n_ov_gpu` | `INTEL_GPU` | `OpenVINO GPU.0 FP16` | `OpenVINO GPU.0 FP32/FP16` | **145.07** | **6.89** | `[1, 2, 2, 1, 1]` / `[1, 1, 0, 1, 1]` |
| `yolo26n_pt_cpu` | `CPU` | `PyTorch CPU` | `ONNX Runtime CPUExecutionProvider` | **345.89** | **2.89** | `[1, 2, 1, 1, 1]` / `[1, 1, 0, 1, 1]` |
| `uvh26_ov_gpu` | `INTEL_GPU` | `OpenVINO GPU.0 FP16` | `OpenVINO GPU.0 FP32/FP16` | **143.47** | **6.97** | `[0, 0, 1, 1, 2]` / `[1, 1, 0, 1, 1]` |
| `uvh26_pt_cpu` | `CPU` | `PyTorch CPU` | `ONNX Runtime CPUExecutionProvider` | **367.70** | **2.72** | `[0, 1, 1, 1, 1]` / `[1, 1, 0, 1, 1]` |
| `dual_ov_gpu` | `INTEL_GPU` | `OpenVINO GPU.0 FP16` | `OpenVINO GPU.0 FP32/FP16` | **186.44** | **5.36** | `[0, 1, 1, 1, 2]` / `[1, 1, 0, 1, 1]` |
| `custom_cnn_mobilenetv3` | `CPU` | `PyTorch cpu` (23 classes) | — | **75.22** | **13.29** | Top-1 sample: `00656_minivan` (`0.9451`) |

---

## 4. NVIDIA Cloud CUDA Benchmark Status (Explicit Blocker)

- **Status:** `BLOCKED` on local host (`torch=2.15.0+cpu`, `torch.cuda.is_available() == False`, `nvidia-smi` absent).
- Live NVIDIA CUDA GPU inference timings (T4 / L4 / A10 / RTX), `onnxruntime-gpu` PP-OCRv4 speed, and PyTorch-CUDA vs OpenVINO detection/plate/CNN parity MUST be measured directly inside the provisioned RunPod CUDA container by running `scratch/cloud_migration_bench.py` (or `/api/health` + `/api/hardware`) after container startup. Zero synthetic or extrapolated CUDA performance claims are made here.
