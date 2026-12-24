# VisionGuard AI — Phase 6, Stage 7: Mandatory Initial Audit Report

**Audit Date:** `2026-12-23T22:08+05:30`  
**Preflight Status:** `ALL_PROTECTED_CHECKS_PASSED = True` ([stage7_preflight.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage7/stage7_preflight.json))  
**Power State:** `BatteryStatus = 2` (`AC`, `82%`)

---

## 1. Verified Current Repository State (Direct Disk Inspection)

1. **Production Code & Stage 6 Fixes Verified Intact:**
   - [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py): `PROCESSING_MODE_CONFIGS` (`accuracy`, `balanced`, `realtime`), `FrameResult` with per-call `ocr_call_latencies_ms`, `ocr_successful_calls`, `ocr_failed_calls`, `strict_gpu` forwarding, `weakref` processor references, and deterministic `.close()`.
   - [src/accel_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/accel_backend.py): Defaults to `INTEL_GPU`, enforces OpenVINO IR existence when `strict_require_ir=True` (`resolve_component_accel`), probes `GPU.0` (`EXECUTION_DEVICES`), and never silently claims GPU on CPU fallback.
   - [src/object_detector.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_detector.py): Runs COCO-pretrained `yolo26n.pt` / `yolo26n_640_openvino_model` (`conf=0.25, iou=0.45, max_det=300`) with `VEHICLE_CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` (note `class_id=1 bicycle` has `is_vehicle=False`).
   - [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py): ByteTrack/BoT-SORT wrapper + geometry-gated plate association (`min_containment=0.65`) + backward `frame_idx` handling + stationary retry cap (`max_stationary_retries=3`).
   - [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py): Concurrent-safe `BytesIO` image decoding, per-camera state/tracker isolation (`reset_camera`), exact per-call OCR latencies, attempt-based `ocr_success_rate`, and `/api/health` exposing `ocr_execution_stats`.
   - [isolated_candidate_pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/_work/stage5/isolated_candidate_pipeline.py): Stage 6-vectorized `EXP-COMB1 + E3` achieving `9.124 FPS` video E2E (`12.862 FPS` detector E2E) on `REF_P34` (`GPU.0` FP16) with `0.0 px` golden parity.

2. **Verified Historical Stage 1–6 Manifests & Checkpoints (`0` unauthorized modifications):**
   - Stage 1 (`60` files), Stage 2 (`65` files), Stage 3 (`103` files), Stage 4 (`59` files), Stage 5 (`8` files), Stage 6 (`10` files), Stage 0 non-target files (`273`), and all model weights/IRs (`yolo26n.pt`, `yolo26n_640_openvino_model`, `yolo26s_640_openvino_model`, `UVH-26-MV-YOLOv11-S.pt`, `ov_fp16_h544_w960`, `ov_fp16_h960_w544`, `ov_fp16_h800_w800`) verified cryptographically intact.

3. **Verified Datasets & Envs on Disk:**
   - **Videos:** `13` `.mp4` files deduplicate cleanly to **8 unique SHA-256 groups**: `7` belong to held-out `V1–V7` (permanently frozen against training/tuning), `1` (`REF_P34_highway`, `299` unannotated frames) is diagnostic stream-only, and **`V8+ = 0` clips**.
   - **Secondary Disk Datasets:** `datasets/coco/coco2017_val_stratified` (`400` COCO images + YOLO labels, including `793` `person` boxes across `204` images — standard COCO categories only, zero Indian 3W/Auto/LCV/Van classes), `datasets/indian_number_plates` (ANPR OCR/plate crops), `datasets/imagenet/imagenet500_val_sample`.
   - **Python Venvs:** `.venv` (`torch 2.15.0+cpu, cuda=False, ultralytics 8.4.226, openvino 2026.5.0, yaml=True`) vs `.venv-uvh-test` (`torch 2.15.0+cpu, cuda=False, ultralytics 8.4.231, openvino 2026.5.1, yaml=False`).
   - **Colab Notebook:** `notebooks/AI_Vision_System_Colab.ipynb` (`43` cells) covers MS-COCO & ANPR workflows cleanly on Colab T4/L4 GPU, but currently contains no UVH-26 15-class / NWD / Seesaw / Distillation training pipeline.

---

## 2. Precise Root Causes for All 8 Detection Accuracy Failures

Synthesized directly from [stage2_evaluation_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_evaluation_report.md), [stage3_error_analysis_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage3/stage3_error_analysis_report.md), [stage4/experiment_comparison_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage4/experiment_comparison_report.md), and [stage6_detection_error_analysis.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage6/stage6_detection_error_analysis.md):

1. **Poor Distant-Object Recall (`< 1024 px²`, `n = 297`):**
   - `YOLO26n` captures only **`9/297` (`3.03%`)** distant vehicles at `conf=0.25`.
   - Baseline `UVH-26` (`640x640`) captures **`16.84%` exact / `23.57%` geometric** (`11.43%` geom below `400 px²`) because `0.667x` letterboxing compresses `20x20 px` vehicles to `< 13.3 px` (`~1.6` stride-8 P3 cells; `73` FNs have letterbox min-dim `< 12 px`, Spearman `r = +0.5008` with `log10(area)`). Single-pass Dual-Aspect (`EXP-COMB1`) recovers up to `18.86%` exact / `27.27%` geom (`19.53%` with `E3`), while full 5-pass SAHI (`3.63 FPS`) remains too slow for real-time edge use without `NWD` / higher-res training.
2. **Small-Object Detection Failures (`< 2500 px²` & Sub-Threshold Drops):**
   - `134` UVH-26 FNs (`90` distant + `44` small-mid) + `79` valid objects dropping into sub-`0.10` confidence (`0.005..0.10`) under weak CIoU gradients near `IoU = 0` on small boxes.
3. **Bicycle Detection Failures (`n = 29`):**
   - Production `YOLO26n` suppresses/excludes bicycles cleanly (`0/29` TPs under `VEHICLE_CLASS_IDS = {2,3,5,7}`, weak confidence even when enabled). Baseline `UVH-26` achieves `AP@50 = 0.3540`, `9/29` exact TP (`31.0%`), `14/29` geometric (`48.3%`), with `5/14` (`35.7%`) localized bicycles absorbed into `Two-wheeler`.
4. **Three-Wheeler Misclassification as Cars (`n = 312`):**
   - COCO taxonomy contains zero three-wheeler classes: production `YOLO26n` mislabels **`79/312` (`25.3%`)** three-wheelers as `car`, **`8`** as `truck`, and misses **`225`** outright. `UVH-26` reaches `149/312` exact (`167` geometric), losing dense queue/cargo autos mainly to `LCV`/`Truck` (`6`) or `Two-wheeler` (`7`).
5. **Mini-bus, Van, SUV, and LCV Classification Confusion (`187` Localized Label Swaps):**
   - `Mini-bus` (`n = 8`, **low-support warning**): `0/8` exact TP; `5/5` localized hits absorbed by `Bus` (`avg_conf = 0.9294`).
   - `Van` (`n = 31`): `1/31` exact TP (`95.45%` localized swap error — Mumbai black/yellow Omni & Eeco cabs predicted **`15x` `Hatchback`**, **`6x` `MUV`**, yet `Top-2` retention raised `Van AP@50` `0.0396 -> 0.3126`).
   - `SUV` (`n = 44`): `4/44` exact TP (`10->Sedan`, `9->Hatchback`, `4->MUV`); improved `0.0586 -> 0.2191 AP@50` via `EXP-COMB1`.
   - `LCV` (`n = 81`): `67.9%` loc miss + `8/26` localized swaps to `Three-wheeler`, while `12/28` localized `Truck`s down-classify to `LCV`.
   - `tempo-traveller` (`n = 0` GT — **absent class**): excluded from AP denominators, emits `9` spurious FPs (`7` on `MUV`).
6. **Pedestrian & Roadside-Fixture False Positives (`26` Confounder FPs):**
   - `UVH-26` has **no `person` class**, firing **`11` Pedestrian + `10` Pedestrian-Group FPs** (`Two-wheeler` on standing people, e.g. `V1_CF001` across 8 frames) plus **`5` Roadside-Fixture FPs** (utility box `V3_CF002 -> Three-wheeler`). `YOLO26n` emits **`39` valid `person` boxes** and `0` pedestrian vehicle FPs at `conf=0.25`.
7. **Poor Localization Quality at `IoU = 0.75` (`mAP@75 = 0.0342` exact / `0.0709` agnostic):**
   - `51.46%` of all UVH-26 countable FPs (`406/789`) sit in weak `0.10..0.50` drift (`233` FNs at `0.30..0.50`), dropping exact TP count from `470` (`IoU >= 0.50`) to **`154` (`IoU >= 0.75`)** due to dense-queue bleed (`V3`), portrait `360x640` squeeze (`V4`), truncated expansion (`+9.1%`), and lack of NWD/high-IoU training refinement.
8. **Sensitivity Across `V6` Close-Up and `V7` Overhead Footage:**
   - `V6` close-up (`n = 19`): high physical recall (`89.47%` geom) yet subtype collapse (`15.79%` exact recall, `F1 = 0.1111`) from close-up camera distortion.
   - `V7` overhead (`n = 4` + empty `V7_F0140`): strong localization (`75.0%` geom, `mean IoU = 0.8782`, **`0` FPs on `V7_F0140`**), yet `0/4` exact subtype match under top-down roof pitch.

---

## 3. Initial Audit Conclusion Before Section 2–6 Execution

- **Production weights (`yolo26n`) MUST NOT be swapped right now** without measured Stage 7 evidence passing every acceptance gate.
- **Zero full `V8+` retraining is possible on-box** until unseen `V8+` labeled data and CUDA compute are provided; however, Stage 7 MUST:
  1. Lock down dataset/holdout protection (**Sections 2 & 5**),
  2. Remediate training code/Colab workflow & verify environment constraints cleanly (**Section 3**),
  3. Execute legitimate isolated detection improvement experiments + complete model comparison (`YOLO26n 0.25` vs `YOLO26n 0.10+bike` vs `YOLO26s 0.25` vs `UVH-26 Base` vs `EXP-COMB1` vs `EXP-COMB1+E3` vs `EXP-COMB2 800x800` vs new **`EXP-S7-PERSON_GUARD Dual-Model Confounder Veto`**) on GPU.0 (**Sections 4 & 6**),
  4. Audit every integration acceptance gate transparently and record the exact **APPROVED / NOT APPROVED** determination (**Sections 7–10**).
