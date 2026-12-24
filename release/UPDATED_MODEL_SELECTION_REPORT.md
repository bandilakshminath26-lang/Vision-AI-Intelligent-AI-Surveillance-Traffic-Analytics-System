# VisionGuard AI — Updated Model Selection & Acceptance Evaluation Report

**Date:** `2026-12-24`  
**Metrics Source:** [UVH26_MODEL_METRICS.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/release/UVH26_MODEL_METRICS.json)  
**Test Environment Power State:** Battery (`power_plugged=false`, `BatteryStatus=1`, `77% -> 75%`) — battery throttling applies uniformly across this comparison.

---

## 1. Phase 6 Stage 1 Holdout Benchmark (`44` Frames, `1,285` Ground-Truth Vehicles, OpenVINO `GPU.0` FP16)

All arms were evaluated without training or threshold fitting on the frozen Stage 1 dataset:

| Metric | `YOLO26n (Existing)` (`conf=0.25`) | `UVH-26 YOLOv11-S` (`conf=0.25`) | `Dual Detector (UVH-26 + YOLO26n)` (`conf=0.25`) | `Dual Detector` (`conf=0.10`) |
| :--- | :---: | :---: | :---: | :---: |
| **People Detected (44 frames)** | **`172`** | `0` *(no `person` class)* | **`172`** *(100% preserved)* | **`320`** |
| **Coarse 4-Group Precision / Recall / F1** | `0.4784` / `0.1634` / `0.2436` | **`0.5678` / `0.4335` / `0.4916`** | `0.5661` / `0.4335` / `0.4910` | `0.5050` / **`0.4724`** / `0.4881` |
| **Exact 14-Class Precision / Recall / F1** | `0.2278` / `0.0778` / `0.1160` | **`0.4404`** / `0.3362` / **`0.3813`** | `0.4390` / `0.3362` / `0.3808` | `0.3902` / **`0.3650`** / `0.3772` |
| **Exact `mAP@50` (12 supported)** | `0.0469` | **`0.1870`** | `0.1799` | `0.1799` |
| **Exact `mAP@75` (12 supported)** | `0.0095` | **`0.0338`** | `0.0334` | `0.0334` |
| **`Three-wheeler` Recall / `AP@50` (`n=312`)** | `0.0000` (`0/312`) / `0.0000` | **`0.4455` (`139/312`) / `0.3592`** | **`0.4455` (`139/312`) / `0.3592`** | **`0.4744` (`148/312`) / `0.3592`** |
| **`Two-wheeler` Recall / `AP@50` (`n=349`)** | `0.0774` (`27/349`) / `0.1036` | **`0.4527` (`158/349`) / `0.3634`** | **`0.4527` (`158/349`) / `0.3634`** | **`0.4814` (`168/349`) / `0.3634`** |
| **Distant Geom Recall (`< 1024 px²`)** | `0.0303` | `0.1785` | `0.1785` | **`0.2357`** |
| **Dense Traffic Coarse Precision / Recall** | `0.5051` / `0.1441` | `0.4869` / `0.3523` | `0.4850` / `0.3523` | `0.4154` / **`0.3930`** |
| **Confounder FPs (44 frames)** | **`0`** | `13` | `13` | `25` |
| **Duplicate FPs (44 frames)** | **`17`** | **`17`** | `19` | `40` |
| **Mean Latency / Detector FPS (Battery GPU.0)** | **`27.95 ms` (`35.77 FPS`)** | `102.61 ms` (`9.75 FPS`) | `163.73 ms` (`6.11 FPS`) | `160.22 ms` (`6.24 FPS`) |
| **Process RSS End (MB)** | **`637.91`** | `663.03` | `769.10` | `773.05` |

---

## 2. Tracking, Auto-Rickshaw Video, CPU vs GPU & ANPR Validation

### 2.1 Indian Street Tracking Benchmark (`multi_vehicle_indian_street_gt.mp4`, OpenVINO `GPU.0` vs PyTorch `CPU`)
| Configuration | Frames | Device | Obj Det (ms / FPS) | E2E (ms / FPS) | Track IDs / Class Switches | Confirmed Plates | RSS End (MB) |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| **`YOLO26n`** | `30` | `OpenVINO GPU.0 FP16` | `134.53 ms` / `7.43 FPS` | `319.57 ms` / `3.13 FPS` | `6` / `2` | `KL34A465`, `KL35F433`, `KL35F4337` | `1104.36` |
| **`UVH-26`** | `30` | `OpenVINO GPU.0 FP16` | `178.63 ms` / `5.60 FPS` | `370.70 ms` / `2.70 FPS` | `11` / `3` | `KL34A465`, `KL35F433`, `KL35F4337` | `1129.15` |
| **`Dual Detector`** | `30` | `OpenVINO GPU.0 FP16` | `165.43 ms` / `6.04 FPS` | `329.77 ms` / `3.03 FPS` | `9` / `7` | `KL34A465`, `KL35F433`, `KL35F4337` | `1239.66` |
| **`YOLO26n`** | `15` | `PyTorch CPU` | `165.27 ms` / `6.05 FPS` | `587.46 ms` / `1.70 FPS` | `5` / `0` | `KL34A465` | `781.68` |
| **`UVH-26`** | `15` | `PyTorch CPU` | `273.16 ms` / `3.66 FPS` | `638.54 ms` / `1.57 FPS` | `7` / `0` | `KL34A465` | `900.42` |
| **`Dual Detector`** | `15` | `PyTorch CPU` | `406.95 ms` / `2.46 FPS` | `778.06 ms` / `1.29 FPS` | `5` / `0` | `KL34A465` | `871.82` |

### 2.2 Uploaded 4K Auto-Rickshaw Traffic Clip (`1798120829_13020032_3840_2160_30fps.mp4`, 30 frames @ 960p `GPU.0`)
- **`YOLO26n (Existing)`:** `0` `Three-wheeler` detections (`184` misclassified in `car` group), `230` `person` detections, `0` overlapping dup pairs, `67` plate hits (`5` unique confirmed plates). *(Note: battery thermal/page stall occurred on two early frames yielding `14,596.68 ms` mean obj latency during that run.)*
- **`Dual Detector (UVH-26 + YOLO26n)`:** **`95` `Three-wheeler` detections**, `112` `car`-group detections, **`230` `person` detections (`100%` preserved)**, **`0` overlapping duplicate vehicle pairs (`IoU >= 0.55`)**, `72` plate hits (`5` unique confirmed plates), `219.79 ms` mean detector latency (`4.55 FPS`), `596.64 ms` E2E (`1.68 FPS`).

---

## 3. Acceptance Gate Audit & Default Model Selection Decision

| Phase 6 Acceptance Gate | Required | Measured (`UVH-26` / `Dual Detector`) | Result |
| :--- | :--- | :--- | :---: |
| **Gate 1 (`V8+` Retraining)** | `>= 29` unseen `V8+` clips | `0` unseen annotated `V8+` training/val clips | **FAIL** |
| **Gate 2 (`Exact mAP@50`)** | `>= 0.45` | `0.1870` (`UVH-26`) / `0.1799` (`Dual`) | **FAIL** |
| **Gate 3 (`Coarse F1`)** | `>= 0.65` | `0.4916` (`UVH-26`) / `0.4910` (`Dual`) | **FAIL** |
| **Gate 4 (`Exact mAP@75`)** | `>= 0.15` | `0.0338` (`UVH-26`) / `0.0334` (`Dual`) | **FAIL** |
| **Gate 5 (`Distant Recall`)** | `>= 0.45` | `0.2357` geom (`conf=0.10`) | **FAIL** |
| **Gate 6 (`bicycle AP50`)** | `>= 0.50` | `0.3540` (`UVH-26`) / `0.2682` (`Dual`) | **FAIL** |
| **Gate 7 (`Confounder FP/frame`)** | `<= 0.15` | `0.2955/frame` (`13/44` @ `conf=0.25`) | **FAIL** |
| **Gate 9 (`GPU Speed >= 12 FPS`)** | `>= 12.0` detector FPS (Battery run) | `9.75 FPS` (`UVH-26`), `6.11 FPS` (`Dual`) on Battery `BatteryStatus=1` | **FAIL** *(Battery run)* |

### Final Decision (Compliant with Section 7)
1. **Default Model Unchanged (`auto` -> `YOLO26n OpenVINO FP16`):** Strictly honors *"Do not change the default production model until the new model passes the required acceptance gates."*
2. **Full UI & API Support Enabled:** Both **`UVH-26 YOLOv11-S`** (`uvh26`) and **`Dual Detector (UVH-26 + YOLO26n)`** (`uvh26_dual`) are integrated, OpenVINO FP16 GPU-accelerated, tracked with ByteTrack/BoT-SORT, verified across all `11/11` regression tests, and selectable anytime in **Live View** and **Settings** for Indian auto-rickshaw (`Three-wheeler`) and two-wheeler scenes.
3. **Path to Promote `Dual Detector (UVH-26 + YOLO26n)` to Default:** Collect/annotate `>= 29` diverse `V8+` clips (with 15th `person` class) and train Group D on Colab CUDA before re-running the acceptance gates.
