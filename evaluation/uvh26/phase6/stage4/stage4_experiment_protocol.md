# VisionGuard AI — Phase 6, Stage 4: Controlled Improvement Experiment Protocol

## 1. Safety, Isolation & Baseline Anchors
- **Preflight Timestamp:** `2026-12-22T20:41:07+0530`
- **Power Verified:** `AC` (`BatteryStatus=2`, `29%`)
- **Hardware:** `13th Gen Intel(R) Core(TM) i7-13620H` + `Intel(R) UHD Graphics (iGPU)` (`No NVIDIA CUDA`)
- **Software:** Python `3.11.18`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.231`, OpenVINO `2026.5.1-23908-ab249a03430-releases/2026/5.1`, OpenCV `5.1.0`
- **Frozen Stage 3 Anchor (`UVH-26-MV-YOLOv11-S`, OpenVINO FP16 `GPU.0`, `640×640`, `conf=0.10`, `iou=0.60`, `agnostic_nms=True`):**
  - `1,285` GT vehicles (`44` frames, `58` ignore regions, `97` confounders)
  - `470` Exact TPs | `815` Exact FNs | `789` Countable FPs | `6` Ignore-excluded FPs
  - `P=0.3733`, `R=0.3658`, `F1=0.3695`, `mAP@50=0.1865` (`12` supp), `mAP@75=0.0342`, `mAP@50:95=0.0640`
  - Coarse 4-Group: `TP=609, FP=650, FN=676, P=0.4837, R=0.4739, F1=0.4788, mAP@50=0.3556`
- **Immutability:** Zero modifications to Stage 0 (`277`), Stage 1 (`60`), Stage 2 (`65`), Stage 3 (`103`), `models/`, `src/`, `backend/`, or `frontend/`. All experimental IR exports and results reside under `evaluation/uvh26/phase6/stage4/`.

## 2. Dataset Availability & Holdout Protection Rules (Section 8 Disclosure)
- Inspected all project datasets (`AI-VISION-SYSTEM/datasets/` and root). **Zero `V8+` videos exist on disk** (`only REF_P34_highway + V1–V7 + coco2017_val + 7 single images exist`).
- Therefore, strictly following Section 8 & Stage 4 Authorization:
  1. Fixed, non-tuned architectural rules (`Group A1 NMS variants`, `Group A3 geometric/clipping sanity fixes`, `Group B resolutions`, `Group C tiling geometry`) operate without parameter fitting on holdout labels.
  2. Threshold/calibration experiments (`Group A2`) evaluate via **7-Fold Leave-One-Video-Out Cross-Validation (LOVO-CV)** across `V1..V7` so fold parameter fitting never sees its test video, AND all `Stage 1` comparison metrics remain explicitly labeled **`exploratory (no independent V8+ tuning split)`**.
  3. `Group D` delivers experimental training research & reproducible YAML configs cleanly; actual `V8+` fine-tuning is documented as **`UNAVAILABLE (awaiting V8+ collection)`**.
  4. `Group E` temporal ByteTrack experiments evaluate contiguous `3,035`-frame `V1..V7` sequences + `REF_P34_highway` (`299` frames), keeping raw detector metrics strictly separate from tracker-assisted metrics.

## 3. Hardware Benchmark Rules (Section 9)
- Sequential isolated worker subprocesses with `OPENVINO_TELEMETRY_ENABLED=0`, Win32 `SetThreadExecutionState` sleep lock, explicit reverse teardown (`req -> cm -> ov_model -> core`), and active `BatteryStatus == 2` check per benchmark run.
- Verify `execution_devices == ['GPU.0']` for every GPU run (zero silent CPU fallback) alongside matched OpenVINO `CPU` and `AUTO` timings.