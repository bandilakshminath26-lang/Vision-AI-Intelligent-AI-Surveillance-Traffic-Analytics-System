# VisionGuard AI — Phase 6, Stage 5: Experiment & Independent Validation Protocol

## 1. Mission & Strict Scope Boundaries
Stage 5 bridges completed Stage 4 isolated optimizations (**`EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER + EXP-E3`**) and any future Phase 6 training/integration decision by establishing:
1. Protected preflight verification across Stages `0–4`, production source code (`src/`, `backend/`), production weights (`models/`), and Git state.
2. Hardware, contractual, and runtime validation of the isolated experimental candidate on Intel UHD `GPU.0` & `AUTO` under AC power.
3. Strict governance protocols for unseen **`V8+` dataset collection**, **leakage-resistant video/scene splitting**, **prediction-free annotation QA**, and **Group D retraining readiness**.

### Non-Negotiable Safety & Scientific Honesty Rules
- **Production Untouched:** Never modify `src/`, `backend/`, `frontend/`, `requirements.txt`, `models/`, or running VisionGuard services.
- **Stage 0–4 Immutability:** Never alter or regenerate frozen Stage 0 (`277`), Stage 1 (`60`), Stage 2 (`65`), Stage 3 (`103`), or Stage 4 (`59`) artifacts.
- **Zero-Leakage Holdout:** All `3,035` frames across `V1–V7` (including the `44` Stage 1 frames and `10` Phase 5 frames) + duplicate re-uploads on disk remain strictly off-limits for training, augmentation mining, or threshold tuning.
- **Detector vs Tracker Separation:** Raw single-frame detector detections (`raw_detections`) and causal ByteTrack E3 outputs (`tracked_detections`, `coasting=False`) are emitted and scored strictly separately.
- **No Fake Validation or Retraining:** Because `0` unseen `V8+` videos exist on disk and local `torch.cuda.is_available() == False`, Stage 5 explicitly blocks Group D training execution and marks existing `V1–V7` comparisons as **`exploratory_only`**, halting prior to any production integration or full retraining.

---

## 2. Candidate Under Validation (`EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER + EXP-E3`)
Implemented as a clean standalone module inside [isolated_candidate_pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/_work/stage5/isolated_candidate_pipeline.py):
- **Dual-Aspect OpenVINO FP16 Inference:**
  - Landscape (`width >= height`): `(544, 960)` (`ov_fp16_h544_w960`)
  - Portrait (`height > width`): `(960, 544)` (`ov_fp16_h960_w544`)
- **Zero-Retrain Detector Postprocessing:**
  - Class-aware NMS (`conf=0.10`, `iou=0.60`, `max_det=1000`), exact `scale_boxes` letterbox inversion.
  - Top-2 hypothesis capture stored passively as metadata for temporal voting.
  - Edge sliver rejection (`touches_edge <= 1.5 px` and `min_side < 6.0` or `aspect > 8.5`) preserving valid truncated edge vehicles.
  - Controlled `D4Fix` intra-group (`4W-4W`, `HC-HC`) and same-class (`IoU >= 0.50` / `IoS >= 0.82`) duplicate filter shielding Small VRUs (`Two-wheeler`, `bicycle`).
- **Causal ByteTrack E3 (`coasting=False`):**
  - `BYTETracker` (`track_high_thresh=0.25, track_low_thresh=0.10, new_track_thresh=0.25, track_buffer=45, match_thresh=0.85, fuse_score=True`).
  - Causal weighted class accumulation (`conf^2 * sqrt(area)` for Top-1 + `0.35 * top2_conf^2 * sqrt(area)` when `top2_conf >= 0.10`).

---

## 3. Validation Matrix & Pass Criteria

| Gate | Test Suite | Hardware / Data Scope | Acceptance Requirement |
| :--- | :--- | :--- | :--- |
| **G1** | Protected Integrity & Disk Audit | Stage 0–4 manifests, Git, `datasets/` | `0` hash mismatches, `0` missing baselines, explicit `V8+` presence audit |
| **G2** | Algorithmic & Contract Unit Tests | Synthetic geometry, slivers, `0.005` ties, VRU shield, reset | `100%` pass (`letterbox <= 0.6 px`, zero tracker state leakage across resets) |
| **G3** | Intel GPU / AUTO Device Integrity | `GPU` and `AUTO` with `strict_gpu=True` on AC power | `EXECUTION_DEVICES = ['GPU.0']` for both branches, **`0` CPU fallbacks** |
| **G4** | Exploratory Parity & Stream Continuity | `44` Stage 1 frames + `299` `REF_P34_highway` frames | Exact parity with Stage 4 `COMB1`, `>= 85%` flicker drop, `0` coasted hallucinations |
| **G5** | Sustained Soak & Lifecycle Cleanup | `10 × 44 = 440` GPU inferences + `5` `.close()` cycles | Flat RSS across soak (`|drift| <= 5 MB`), idempotent `.close()` drops RSS cleanly |
| **G6** | Training Readiness & Validator Dry Run | `ultralytics 8.4.231` + CUDA check + PyTorch prototype math | Exact native vs custom gaps identified, differentiable `NWD`/Hierarchical checks pass, `0` training run |
| **G7** | Stage 5 Post-Flight Manifest | All Stage 0–5 deliverables | Immutable SHA-256 verification recorded in `stage5_integrity_manifest.json` |

---

## 4. Authorized Stage 5 Deliverables (`evaluation/uvh26/phase6/stage5/`)
1. `stage5_experiment_protocol.md` (this protocol)
2. `v8_data_collection_protocol.md` (`V8+` acquisition, quality, diversity, and independent annotation + QA rules)
3. `dataset_split_strategy.md` (video/camera-level zero-leakage train/val/test split design + duplicate SHA-256 blocklist)
4. `training_readiness_report.md` (hardware, dependency, custom-loss math, and blocker readiness for Group D)
5. `candidate_pipeline_validation.json` (measured AC-power GPU/AUTO soak, stream, and unit validation outputs)
6. `stage5_execution_log.md` (chronological execution trace)
7. `stage5_integrity_manifest.json` (Stage 0–5 SHA-256 verification manifest)
