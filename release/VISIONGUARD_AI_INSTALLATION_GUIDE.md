# VisionGuard AI — Installation & Deployment Readiness Guide (`VISIONGUARD_AI_INSTALLATION_GUIDE.md`)

**Release Version:** `1.0.0` (Phase 7)  
**Target OS:** Windows 11 (verified) / Linux `x86_64` (portable Python + Vite)  
**Python Environment Policy:** Always use an isolated virtual environment (never install packages globally).

---

## 1. Hardware Compatibility Matrix

| Tier | CPU / Accelerator | Verified Runtime | Supported Features | Expected Performance Note |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Verified (Laptop Edge)** | 13th Gen Intel Core i7-13620H + Intel UHD Graphics (`64` EUs, arch `v12.3.0`) | OpenVINO `2026.5.0` (`INTEL_GPU` default, FP16 IRs) | Full Obj + Plate + PP-OCRv4 (`GPU.0`), Web UI | `13.84 FPS` detector-only (`AC`, `44` holdout), `~1.7–8.4 FPS` full Obj+Plate+OCR depending on scene plate count |
| **CPU Fallback / CPU-Only Hosts** | `x86_64` CPU (`>= 16 GB` RAM recommended) | PyTorch CPU `2.15.0+cpu` + OpenVINO CPU / ONNX Runtime CPU | `AUTO` falls back to `CPU`; explicit `CPU` mode works identically | `~0.36 FPS` on heavy 5-plate 8MP street scenes (`4.8–12.2x` slower than Intel iGPU) |
| **External Cloud Training (Optional)** | NVIDIA CUDA GPU (`>= 12–16 GB` VRAM, e.g. Colab L4 / A100) | CUDA PyTorch + `colab_uvh26_group_d_trainer.py` | Required ONLY for future 80-epoch `V8+` UVH-26 fine-tuning | Not present locally; zero local CUDA training |

---

## 2. Isolated Python Environment Setup (`.venv`)

Create a virtual environment using `uv` (recommended) or `python -m venv`, without modifying global packages:

```powershell
# From project parent or repository root:
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install pinned verified production dependencies cleanly:
python -m pip install -r AI-VISION-SYSTEM\release\requirements-prod.txt
# Or if using uv:
uv pip install --python .\.venv\Scripts\python.exe -r AI-VISION-SYSTEM\release\requirements-prod.txt
```

### OpenVINO & Intel iGPU Verification
Verify OpenVINO detects `CPU` and `GPU`:
```powershell
.\.venv\Scripts\python.exe -c "import openvino as ov; print(ov.__version__, ov.Core().available_devices)"
```
- **Expected on Intel iGPU host:** `2026.5.0-... ['CPU', 'GPU']`
- Ensure the latest **Intel Arc / Iris Xe / UHD Graphics Windows DCH driver** is installed if `GPU` is missing. If `GPU` is absent, use `AUTO` or `CPU` mode in UI Settings.

---

## 3. Model-Weight Verification Setup

Production expects these verified weights inside `AI-VISION-SYSTEM/models/` (never overwritten in Phase 6/7):
1. `models/object_detection/yolo26n_640_openvino_model/{yolo26n.xml, yolo26n.bin}` (`71CA8586...`, Balanced default)
2. `models/object_detection/yolo26s_640_openvino_model/yolo26s.{xml,bin}` (Accuracy preset)
3. `models/object_detection/yolo26n.pt` & `yolo26s.pt` (PyTorch / CPU fallback)
4. `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best_416_openvino_model/` & `models/number_plate/best.pt` (ANPR plate detector)
5. PP-OCRv4 models auto-managed locally by `rapidocr-onnxruntime==1.4.4` (`cls_enabled=False`, OpenVINO GPU adapter).

---

## 4. Environment Configuration & Startup Commands

Copy [release/.env.example](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/release/.env.example) if customizing CORS or host ports.

### Start Backend API + Built React Dashboard (Single Port)
```powershell
cd AI-VISION-SYSTEM
..\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8080
```
Then open **`http://127.0.0.1:8080`** in Chrome/Edge. FastAPI automatically serves the compiled SPA from `frontend/dist/`.

### Frontend Development / Rebuild (Optional — Node.js `v24+`)
```powershell
cd AI-VISION-SYSTEM\frontend
npm install
npm run lint
npm run build
```

---

## 5. Troubleshooting Guide

| Symptom | Likely Cause | Verified Resolution |
| :--- | :--- | :--- |
| `RuntimeError: Intel GPU requested... unavailable` | Intel Graphics driver missing or non-Intel host | Switch Accelerator Backend to `AUTO` or `CPU` in Settings (or check `ov.Core().available_devices`). |
| Slower inference on laptop | Running on DC battery (`BatteryStatus=1`) | Plug in AC power (`BatteryStatus=2`); DC battery throttles iGPU compilation and inference by `~2.3–2.5x`. |
| `.heic` image rejected with `HTTP 400` | Invalid image bytes or missing optional `pillow-heif` for non-JPEG payload | Convert image to JPG/PNG/WebP or install `pillow-heif` cleanly inside `.venv`. |
| `Unsupported object_model ...` (`HTTP 400`) | Invalid model override key sent to `/api/settings` | Select from supported keys (`auto`, `yolo26n_ov`, `yolo26n_ov640`, `yolo26n`, `yolo26s`, `yolo11n`, `yolo11s`). |
| Cloud deployment note | User local workstation handoff | **No cloud deployment was executed or claimed** in this release; packaged strictly for local FastAPI/Uvicorn & Colab research handoff. |
