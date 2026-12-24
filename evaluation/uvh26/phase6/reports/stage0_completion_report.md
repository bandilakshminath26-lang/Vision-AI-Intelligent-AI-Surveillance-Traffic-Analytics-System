# VisionGuard AI — Phase 6 Stage 0: Repository & Baseline Inspection Report

**Generated At:** `2026-12-11T18:02:52+0530`  
**Phase Status:** Stage 0 ONLY (Read-Only Baseline Inspection — Awaiting Explicit Approval for Stage 1)  
**Phase 6 Workspace:** `evaluation/uvh26/phase6/`  
**Production Impact:** ZERO modifications to `src/`, `backend/`, `frontend/`, `requirements.txt`, model checkpoints, configs, or Phase 1–5 / Audit artifacts.

---

## 1. Repository Structure (`VERIFIED`)

Top-level layout of `AI-VISION-SYSTEM/`:
- **Production Core**:
  - `src/` (10 files): `pipeline.py`, `object_detector.py`, `object_tracker.py`, `plate_detector.py`, `ocr_engine.py`, `accel_backend.py`, `image_processor.py`, `video_processor.py`, `app.py`, `__init__.py`
  - `backend/` (2 files): `server.py`, `__init__.py`
  - `frontend/`: React/Tailwind dashboard (`src/App.jsx`, `src/components/{LiveView.jsx, SecondaryViews.jsx}`, compiled `dist/`)
- **Models (`models/`)**:
  - `object_detection/`: `yolo26n.pt` (+ 416/640 ONNX & OpenVINO IR), `yolo26s.pt` (+ 640 OpenVINO IR), `yolo26m.pt`, `yolo11{n,s,m}.pt`, `rtdetr-l.pt`, `imagenet_vehicle23_mobilenetv3.pt`
  - `uvh26/weights/YOLOv11-S/`: `UVH-26-MV-YOLOv11-S.pt`
  - `number_plate/`: `best.pt`, `best_416.onnx`, `best_416_openvino_model/`, `experiments/exp1..exp6/`
  - `benchmarks/igpu_eval/`: isolated OpenVINO FP32/FP16 exports + `export_times.json`
- **Datasets (`datasets/`)**:
  - `uploaded_media/` (`11` videos representing `6` unique H.264/HEVC clips + `5` duplicate uploads; `7` images)
  - `sample_videos/` (`multi_vehicle_indian_street_gt.mp4`, `real_traffic_sample.mp4`)
  - `coco/coco2017_val_stratified/` (`400` stratified COCO val images + labels), `imagenet/`, `indian_number_plates/`, `hitl_curated/` (empty pending queue)
- **Scripts, Tests & Docs**: `scripts/` (`26` `.py` scripts), `tests/` (`9` suites), `documentation/` (`35` reports/docs), `results/` (`experiments/`, `metrics/`, `images/`, `videos/`, `graphs/`)
- **UVH-26 Evaluation (`evaluation/uvh26/`)**:
  - Historical: `uvh26_*` (Phase 1), `intel_gpu/`, `phase2/`, `phase3/`, `phase4/`, `phase5/`, `phase5_audit/`, `_phase2_work`..`_phase4_work`
  - **New Phase 6 Workspace (adapted from `evaluation/phase6/` to repository convention)**: `evaluation/uvh26/phase6/` with subdirectories `baseline/`, `annotations/`, `detection/`, `tracking/`, `gpu_benchmarks/`, `environmental_validation/`, `reports/`, `manifests/`, and `_work/`.

---

## 2. Existing Model & Checkpoint Details (`VERIFIED`)

| Component / Artifact | Path | Format / Architecture | Size (bytes) | SHA-256 |
|---|---|---|---:|---|
| UVH-26 Evaluation Checkpoint | `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` | YOLOv11-S PyTorch (`181` layers, `9,433,210` params, `21.69 GFLOPs`, `14` Indian classes, `end2end=false`) | 57,142,241 | `12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150` |
| UVH-26 OpenVINO IR XML | `evaluation/uvh26/intel_gpu/UVH-26-MV-YOLOv11-S_openvino_model/UVH-26-MV-YOLOv11-S.xml` | OpenVINO FP16 (`[1,3,640,640]`, `quantize: 16`) | 431,369 | `C0DA0C9A4D6F8121F2FF68469D62C5098B1B724ECF96FD2299C1E9DB26C463C9` |
| UVH-26 OpenVINO IR BIN | `evaluation/uvh26/intel_gpu/UVH-26-MV-YOLOv11-S_openvino_model/UVH-26-MV-YOLOv11-S.bin` | OpenVINO FP16 weights | 18,887,152 | `1CBD05F8940A4C52EB6F822E48958AC0700B0ED9E780D15070669FE8FA7D932C` |
| Production Detector (`YOLO26n`) | `models/object_detection/yolo26n.pt` | YOLO26n PyTorch (`80` COCO classes) | 5,544,453 | `9B09CC8BF347F0FC8A5F7657480587F25DB09B34BF33B0652110FB03A8AD4FEF` |
| Production Detector IR (`640`) | `models/object_detection/yolo26n_640_openvino_model/yolo26n.{xml,bin}` | OpenVINO IR (`[1,3,640,640]`) | 364,755 / 9,736,752 | `71CA8586...71CB` / `88E7BD3C...7F37` |
| Production Accuracy (`YOLO26s`) | `models/object_detection/yolo26s.pt` | YOLO26s PyTorch (`80` COCO classes) | 20,422,725 | `646F8BC3FE0A656803D95C294F7852321748CB29D13466A1AF8862E2DB384A1B` |
| Production Plate Detector | `models/number_plate/best.pt` | Custom IURS plate detector | 20,275,333 | `5AF05BED92129D9A81FC75893C55618457C8D4C5C3FA35FB243D6517AD7456AE` |

UVH-26 `14`-class taxonomy (`metadata.yaml`): `0: Hatchback`, `1: Sedan`, `2: SUV`, `3: MUV`, `4: Bus`, `5: Truck`, `6: Three-wheeler`, `7: Two-wheeler`, `8: LCV`, `9: Mini-bus`, `10: tempo-traveller`, `11: bicycle`, `12: Van`, `13: Others`.

---

## 3. Detection Architecture (`VERIFIED`)

1. **Production Runtime (`src/object_detector.py`, `src/pipeline.py`, `src/accel_backend.py`)**:
   - `ObjectDetector` wraps `ultralytics.YOLO(model_path, task="detect")`. `resolve_component_accel()` enforces OpenVINO `INTEL_GPU` IR usage (`strict_require_ir=True`) and `_refresh_verified_devices()` validates `EXECUTION_DEVICES` at warmup.
   - Default balanced settings (`backend/server.py` & `src/pipeline.py`): `yolo26n_640_openvino_model`, `obj_conf=0.25`, `iou=0.45`, `imgsz=640`, COCO vehicle filter `{2: car, 3: motorcycle, 5: bus, 7: truck}` (cannot distinguish Indian auto-rickshaws / LCVs).
2. **UVH-26 Phase 4/5 Research Stack (`G4` + `D4`)**:
   - **Direct OpenVINO GPU.0 `G4` InferRequest (`run_phase5_gpu_passes.py`)**: Compiles `UVH-26-MV-YOLOv11-S.xml` with `PERFORMANCE_HINT=LATENCY`, `GPU_HOST_TASK_PRIORITY=HIGH`, `GPU_QUEUE_PRIORITY=HIGH` on `GPU.0` (`Intel(R) UHD Graphics`, `64` EUs, arch `v12.3.0`, OpenVINO `2026.5.1`). Decodes `[8400, 18]` raw outputs using `cv2.dnn.NMSBoxes(..., conf_th=0.10 or 0.15, iou=0.60, max_det=1000)` class-agnostically.
   - **`D4_GeoPlusTemporal` Post-Processing (`run_phase5_postproc_track_class.py`)**: Two-pass suppression: spatial class-aware/group rules (`same_nested ios>=0.80 & iou>=0.44 & ar<=0.80 & conf_gap>=0.04`; `cross_group iou>=0.48` or `ios>=0.80 & iou>=0.38`; `cross_other iou>=0.54` or `ios>=0.85 & iou>=0.45`; exempting `SMALL_VRU = {Two-wheeler, bicycle}` cross-class) + temporal orphan overlap filter (`conf < 0.22` & `overlap_iou >= 0.45` with no `>=0.35` match in `t-1`/`t+1`).

---

## 4. Tracking Architecture (`VERIFIED WITH LIMITATIONS`)

1. **Production Tracker (`src/object_tracker.py`)**:
   - `ObjectTracker` uses Ultralytics `model.track(..., tracker="bytetrack.yaml" | "botsort.yaml", persist=True)` plus `TrackPlateState` crop-signature OCR caching. Production `bytetrack.yaml` defaults: `track_high_thresh=0.25, track_low_thresh=0.10, new_track_thresh=0.25, track_buffer=30, match_thresh=0.80, fuse_score=True`.
2. **UVH-26 Phase 4/5 Research Stack (`B4d` + `S4a`)**:
   - Standalone `ultralytics.trackers.byte_tracker.BYTETracker` (backed by `lap==0.5.14` in `.venv-uvh-test`) reset per clip (`reset_id()` behavior) using `B4d`: `track_high_thresh=0.25, track_low_thresh=0.10, new_track_thresh=0.25, track_buffer=45, match_thresh=0.85, fuse_score=True`.
   - `S4a_MinObs3_ConfVote`: Causal per-track class stabilization requiring `>= 3` observations before locking/updating, accumulating `conf^2` weights with `1.15x` switching hysteresis (`93.79%` switch reduction, `47.31%` frame-weighted accuracy on 29 audited tracks, `17/29` incorrect final exact labels due to upstream detector bias).
3. **Limitation**: `9/10` Phase 5 scripts hardcode `B4D_CFG` / `D4` / `S4a` constants instead of parsing `config/phase5_configuration.json` at runtime (`F-06`), and no clip-wide multi-frame GT (`IDF1/HOTA/MOTA`) exists (`F-03`).

---

## 5. Preprocessing Pipeline (`VERIFIED WITH LIMITATIONS`)

1. **Standardized Evaluation Frames (`prepare_phase5_datasets.py`)**:
   - Sequential OpenCV decode -> `cv2.INTER_AREA` downscale to `960x540` (16:9 landscape `V1, V2, V3, REF_P34`) and `540x960` (9:16 portrait `V4, V5`); native `960x576` (`V6`) and `768x432` (`V7`); saved as lossless `.bmp`.
2. **Network Tensor Path (`run_phase5_gpu_passes.py:251-308`)**:
   - `ultralytics.data.augment.LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)` -> `cv2.COLOR_BGR2RGB` -> CHW transpose `(2,0,1)` -> `1.0 / 255.0` scaling into preallocated `float32` `[1, 3, 640, 640]` buffer; outputs mapped back via `scale_boxes((640, 640), ..., orig_hw)`.
3. **Production Server Path (`backend/server.py:1316-1345`, `src/pipeline.py:514-521`)**:
   - WebSocket video stream caps frames to `max_stream_dim=960` (non-CUDA) via `cv2.INTER_AREA`; `AIVisionPipeline` further applies `max_infer_dim` (`1280` balanced / `960` realtime / `0` accuracy).
4. **Limitation**: Runtime `input_parity_sha256` inside Phase 5 checked Frame `0` only (`7/3,035`), though the independent forensic audit verified bit-identical `.bmp` frames across re-decoding (`F-06`).

---

## 6. Existing Evaluation Scripts (`VERIFIED`)

- **Phase 5 (`evaluation/uvh26/phase5/run_20261210_210034/scripts/` — 10 files)**: `prepare_phase5_datasets.py`, `step1_manifest_and_parity.py`, `run_phase5_gpu_passes.py`, `run_phase5_gpu_soak.py`, `run_phase5_postproc_track_class.py`, `render_audit_sheets.py`, `inspect_gt_candidates_and_zoom.py`, `build_and_eval_manual_gt.py`, `run_phase5_track_gt_audit.py`, `build_phase5_visuals_and_comparison.py`.
- **Phase 2–4 & Audit**: `_phase2_work/*.py` (`4`), `_phase3_work/*.py` (`4`), `_phase4_work/*.py` (`5`), `phase5_audit/audit_20261211_173221/_work/audit_step*.py` (`4`).
- **General / Plate / OCR Benchmarks (`scripts/` — 26 files)**: `exp_coco_and_imagenet.py`, `exp_ocr_and_tracking.py` (uses synthetic pan over static DataCluster image), `exp_phase_igpu_audit_bench.py`, `exp_phase_igpu_pipeline_bench.py`, `exp_phase_d_full_validation.py`, `exp_phase_f211_lowlight.py`, `exp_phase_f23_stage_{b,c}*.py`.
- **Tests (`tests/` — 9 suites)**: `test_system.py`, `test_visionguard_api.py`, `test_intel_gpu_backend.py`, `test_ocr_phase_e.py`, `test_f2_*`.

---

## 7 & 8. Historical Evaluation & Independent Audit Artifact Locations (`VERIFIED`)

- **Phase 1**: `evaluation/uvh26/{uvh26_detections.json, uvh26_test_report.txt, uvh26_test_result.jpg}`
- **Intel GPU Export**: `evaluation/uvh26/intel_gpu/`
- **Phase 2**: `evaluation/uvh26/phase2/` (`7` files)
- **Phase 3**: `evaluation/uvh26/phase3/` (`16` files) & `_phase3_work/`
- **Phase 4**: `evaluation/uvh26/phase4/` (`14` files) & `_phase4_work/`
- **Phase 5**: `evaluation/uvh26/phase5/run_20261210_210034/` (`benchmarks/`, `classification/`, `config/`, `datasets/`, `detections/`, `diagnostic_images/`, `logs/`, `reports/`, `scripts/`, `tracking/`, `visualizations/`)
- **Phase 5 Independent Audit**: `evaluation/uvh26/phase5_audit/audit_20261211_173221/` (all `10` audit deliverables + `_work/` scripts & inventory)

---

## 9. Git Status (`VERIFIED WITH LIMITATIONS`)

- **Branch / HEAD**: `master` @ `3964069bcb96d63f574a52c819a2b636dda11f28` (`Phase D Intel iGPU default activation and pre-Phase-E audit checkpoint`).
- **Pre-existing Dirty Working Tree** (prior completed OCR/UI Phases E & F2.x, untouched in Stage 0):
  - `10` modified tracked files: `backend/server.py`, `frontend/src/App.jsx`, `frontend/src/components/{LiveView,SecondaryViews}.jsx`, `src/{image_processor,object_tracker,ocr_engine,pipeline,video_processor}.py`, `tests/test_intel_gpu_backend.py`.
  - `42` untracked paths: `documentation/PHASE_*.md`, `evaluation/`, `models/benchmarks/`, `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/`, `models/object_detection/yolo26s_640_openvino_model/`, `results/`, `scripts/exp_phase_*`, `tests/test_*`.

---

## 10. Stage 0 Integrity Manifest (`VERIFIED`)

Saved cleanly at:
- `evaluation/uvh26/phase6/manifests/stage0_integrity_manifest.json` (`SHA-256: E1C9A682DBEAA78C5DB1F3B5480EDEE2C6817E96300059B3178ADB912BBF76E7`)
- `evaluation/uvh26/phase6/manifests/stage0_integrity_manifest.txt`

All `7` trusted production and model anchors verified **`100% MATCH`** (`all_match: true`). Hardware probe verified AC power (`BatteryStatus=2`, `92%` charge), `13th Gen Intel Core i7-13620H`, `Intel(R) UHD Graphics` (`64` EUs, Driver `32.0.101.7076`), `15.70 GB` RAM (`2.44 GB` currently available), `125.17 GB` disk free, OpenVINO `2026.5.1` (`['CPU', 'GPU']`).

---

## 11. Missing Dependencies & Unavailable Datasets (`VERIFIED` Gaps / `NOT AVAILABLE` Items)

### A. Python Environment Gaps
- **Isolated `.venv-uvh-test` (`Python 3.11.18`, `ultralytics 8.4.231`, `openvino 2026.5.1`, `opencv-python 5.1.0.95`, `numpy 2.4.6`, `lap 0.5.14`, `psutil 7.2.2`)**:
  - `NOT AVAILABLE`: `motmetrics`, `scipy`, `pyyaml`, `pandas`, `scikit-learn`, `pycocotools`, `supervision`, `trackeval`, `lapx`.
- **Production `../.venv` (`Python 3.11.18`, `ultralytics 8.4.226`, `openvino 2026.5.0`)**:
  - Has `motmetrics==1.4.0`, `scipy==1.17.1`, `lapx==0.13.1`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `pyyaml==6.0.4`, `onnxruntime==1.32.0`, `rapidocr-onnxruntime==1.4.4`.
  - `NOT AVAILABLE` in either env: `pycocotools`, `supervision`, `trackeval`.
  - *(Note: Dependency changes remain strictly locked until authorized for Stages 2/3.)*

### B. Dataset, Label & Hardware Telemetry Gaps
- **Night Traffic Footage (`Scenario D`)**: `NOT AVAILABLE` (`0` clips across all `8` unique repo videos; sampled grayscale mean luma `96.3–140.0`; all `7` uploaded images `100.3–132.0`).
- **Rain / Fog / Glare Footage (`Scenario E`)**: `NOT AVAILABLE` (`0` clips; `V2` has overcast/damp patches only).
- **Sustained `30–60s` Indian Traffic Clips**: `NOT AVAILABLE` (`V1–V6` span `5.00–20.83s`; only sparse control `V7` is `30.16s`).
- **Independent Non-Circular Detection GT**: `NOT AVAILABLE` (`manual_gt_annotations.json` covers `10` frames / `314` boxes with `80.57%` detector coordinate reuse, `<= 5` instances in `SUV`, `Van`, `tempo-traveller`, `bicycle`, and `0` in `Mini-bus`, `Others`).
- **Multi-Frame Tracking Identity GT (`IDF1/HOTA/MOTA`)**: `NOT AVAILABLE` for real road videos (`scripts/exp_ocr_and_tracking.py` uses synthetic static-image pan; Phase 5 audited `10` high-IoU handoffs + `29` class tracks only).
- **WMI/OpenVINO GPU Die Temperature (`°C`)**: `NOT AVAILABLE` on this OS/driver.

---

## 12. Proposed Stage 1 Annotation Plan (Awaiting Explicit Approval)

To eliminate Phase 5's `F-01` box-reuse circularity and establish an audit-grade evaluation benchmark while keeping `phase5/.../manual_gt_annotations.json` untouched:

1. **Zero-Detector-Seed Bounding-Box Protocol**:
   - All Stage 1 detection bounding boxes will be drawn independently from raw frames (using native resolution + zoomed inspection crops for distant vehicles), with **zero** reuse or import of `detections_*.json` coordinates.
   - Standard schema fields per box: `annotation_id`, `video_id`, `frame_index`, `image_wh`, `bbox_xyxy`, `class_name` (14 UVH-26 classes), `coarse_group`, `distance_bin` (`near >= 80^2`, `mid [32^2, 80^2)`, `distant < 32^2`), `occlusion` (`none | partial | heavy`), `truncated` (`bool`), `ambiguous` (`bool` — e.g. black-yellow taxis, borderline SUV/MUV, heavy blur), `annotation_source` (`"independent_manual_from_scratch"`), `annotator`, `annotated_at`, `annotation_version`.
   - Unresolvable `<10 px` distant silhouettes / dense crowd blobs and visible walking pedestrians (known `Two-wheeler` confounders) will be recorded in a separate `ignore_regions` / `non_vehicle_confounders` list so Stage 2 mAP & FP diagnostics distinguish genuine vehicle misses from `person`-on-`Two-wheeler` errors.
2. **Stratified Multi-Video Frame Selection (`44` Frames across all `7` Held-Out Clips `V1–V7`)**:
   - `V1_urban_gantry` (`8` frames evenly sampled across `0..624`, e.g. excluding/distinct from `F150/F450` or recorded as distinct split)
   - `V2_highway_street_60fps` (`8` frames across `0..749` capturing motion & rapid close-up overlap)
   - `V3_dense_auto_junction` (`8` frames across `0..609` capturing auto-rickshaws & tandem occlusions)
   - `V4_portrait_highway` (`6` frames across `0..382` portrait highway + distant + commercial)
   - `V5_portrait_dense_market` (`6` frames across `0..214` portrait congested market + pedestrian clutter)
   - `V6_indian_street_closeup` (`4` frames across `0..74` covering close-up Cargo 3W & passenger auto)
   - `V7_overhead_sparse_road` (`4` frames across `0..376` empty road + isolated passing sedan FP checks)
   - Expected volume: ~`1,200–1,600` independently drawn boxes (`~4x` larger than Phase 5), explicitly reporting exact class support and flagging any rare classes with `< 15–20` instances.
3. **Annotation Tooling & Provenance Deliverables (`evaluation/uvh26/phase6/annotations/`)**:
   - `annotation_guidelines.md`, `phase6_detection_gt_v1.json`, `phase6_detection_gt_v1_coco.json`, `dataset_statistics_and_class_distribution.json`, visual verification overlay sheets (`_work/stage1_gt_verify/*.png`), and `annotation_quality_report.md` (explicitly enforcing separation from Phase 5's `314`-box circular set).
   - *(Note: Dense multi-frame physical-ID tracking ground truth across continuous `100–200`-frame subclips is scoped cleanly for Stage 3 per Execution Order.)*

---

**STAGE 0 COMPLETE. Stopping here per Phase 6 instructions — awaiting explicit user approval before starting Stage 1.**
