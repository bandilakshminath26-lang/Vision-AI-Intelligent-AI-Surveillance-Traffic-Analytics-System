# VisionGuard AI — Phase 6, Stage 4: Final Engineering Recommendations & Decision Criteria

## Executive Verdict
**Phase 6 Stage 4 Recommendation: HOLD PRODUCTION DEPLOYMENT — ADVANCE EXPERIMENTAL CANDIDATE TO STAGE 5 (`V8+` DATA COLLECTION & TARGETED RETRAINING) BEFORE INTEGRATING.**

Zero-retrain geometry, postprocessing, and temporal fixes yielded substantial, verified improvements on Intel UHD `GPU.0` (**Exact F1 `0.3695 -> 0.3915`**, **Precision `0.3733 -> 0.4122`**, **`mAP@50: 0.1865 -> 0.2114`**, **Duplicate FPs `-84%` (`100 -> 16`)**, **Class Flicker `-92.2%`**, sustained **`15.51 E2E FPS`**), **but** single-frame Exact F1 (`0.3770`) and localization (`mAP@75 = 0.0303–0.0377`) remain capped by pretrained `UVH-26-MV-YOLOv11-S` weights (absent `person` class, `Mini-bus = 0`, `SUV/Van/Truck` domain shift) until retrained on unseen `V8+` traffic clips.

---

## Mandatory 9-Point Section 12 Evaluation Answers

### 1. Which configuration achieves the best validated balance of accuracy and speed on Intel UHD hardware?
- **Best Single-Frame Real-Time Candidate (`EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER`):** Dual-Aspect `960×544` (Landscape) / `544×960` (Portrait) OpenVINO FP16 + Class-Aware `D4Fix` + Border Sliver Filter + Top-2 Track Metadata.
  - **Accuracy:** Exact Precision `0.3713`, Recall `0.3829` (`+1.71%`), F1 **`0.3770`**, `mAP@50 = 0.2114` (`+13.4%` rel), `mAP@50:95 = 0.0725`, `Distant Exact Recall = 0.1886`, `Duplicate FPs = 40` (`-60%`), `Same-Class Dup Pairs = 2` (`-97.1%`).
  - **Speed & Device Integrity (AC Power, `0` CPU fallbacks):** **`30.954 FPS` pure GPU infer** (`32.306 ms`), **`15.506 FPS` E2E GPU** (`64.490 ms`), **`14.113 FPS` E2E `AUTO` (`['GPU.0']`)**, **`4.824 FPS` E2E CPU**.
- **Best End-to-End Video Stream Stack (`EXP-COMB_TEMPORAL_B3_E3`):** Layering **`EXP-E3` ByteTrack** (`conf^2 * sqrt(area)` + soft Top-2 temporal class voting + persistent co-moving duplicate track pruning, coasting disabled) on `EXP-COMB1` pushes Exact F1 to **`0.3915`**, Precision to **`0.4122`**, `Distant Exact Recall` to **`0.1953`**, `Duplicate FPs` to **`16` (`-84%`)**, `Mean Track Length` to **`143.93` frames (`+28.6%`)**, and cuts class flicker by **`92.2%`** (`3.703 -> 0.287 switches / 100 obs`) at real-time speed.
- **Zero-Compute Fallback Option (`EXP-A1-4_CTRL_INTRA_D4FIX`):** If dual OpenVINO model compilation (`844 MB` peak RSS vs `555 MB`) is constrained, keeping `640×640` with `CTRL D4Fix + E3 ByteTrack` still achieves `F1 = 0.3761` single-frame / `0.3877` tracked, Coarse F1 `0.4868`, and `17.291 E2E FPS`.

### 2. Which optimizations should definitely be kept?
1. **Controlled Intra-Group & Tie-Safe Duplicate Filter (`EXP-A1-4_CTRL_INTRA_D4FIX`):** Definitely KEEP. Eliminates Phase 5's `conf_delta >= 0.04` / `ar <= 0.80` loophole, cuts same-class duplicate pairs `-95.6%` (`68 -> 3`), cuts total dup FPs `-52%`, and protects small VRUs (`Two-wheeler`, `bicycle`).
2. **Temporal `conf^2 * sqrt(area)` + Soft Top-2 Class Voting + Co-Moving Track Pruning (`EXP-E3`):** Definitely KEEP. Cuts class switching by `91.5–92.2%`, eliminates `1,734 -> 278` active overlap track pairs, and increases track Precision (`+0.02–0.04`) with zero raw-score alteration.
3. **Degenerate Border Sliver Filter (`EXP-A3-1`):** KEEP. Zero legitimate truncated vehicles dropped across synthetic unit tests and Stage 1 data (`470` TPs preserved).
4. **Dual-Aspect OpenVINO FP16 Inference (`EXP-B3`, `960×544 / 544×960`) — OR `800×800` (`EXP-B1`) when fine IoU tightness (`mAP@75`) is prioritized:** KEEP `EXP-B3` as the primary real-time resolution upgrade (`+2.49 mAP@50`, `+2.02%` distant exact recall, only `-1.78 E2E FPS`).

### 3. Which optimizations should be rejected or deferred?
1. **`EXP-A1-1_CLASS_AWARE` (without D4Fix) & `EXP-A1-3` raw multi-box Top-2 emission:** REJECT raw box duplication (`290–378` dup FPs, Precision drop `0.347`). Retain Top-2 strictly as hidden temporal metadata (`E2/E3`).
2. **`EXP-A2` Sub-0.10 confidence threshold (`0.05..0.10`):** REJECT (`+96` FPs, F1 dropped to `0.3592`).
3. **`EXP-A2` Global threshold retuning:** REJECT (`7-fold LOVO-CV OOF F1 = 0.3685` vs `0.3695` baseline — fails to generalize out-of-fold).
4. **`EXP-C1` Horizon 2-Pass & `EXP-C3` 5-Pass SAHI:** REJECT for real-time edge deployment (`3.626–9.349 E2E FPS`, heavy FP inflation `P = 0.3315–0.3408`); retain `C2` (`9.455 FPS`, `mAP@50 = 0.2169`) and `C3` (`mAP@50 = 0.2380`) solely as **offline batch/diagnostic upper bounds**.
5. **`EXP-E4` 3-Frame Track Coasting:** REJECT / DEFER (`+261` coasted boxes gave `+1` TP / `+6` FPs, dropping Coasted F1 `0.3877 -> 0.3874`).
6. **`EXP-A3-2` WBF Anchor Blending:** DEFER (`+0.0008` F1 did not justify doubling postprocessing latency `108.9 ms -> 277.7 ms`).

### 4. Does the improvement hold across conditions and classes, and where does it still fail?
- **Where it improves reliably:**
  - *Scenes:* Dense traffic junctions (`V3 F1: 0.5109 -> 0.5248`), portrait dense markets (`V5 F1: 0.4333 -> 0.4551`), daytime urban gantry recall (`V1 R: 0.2169 -> 0.2434`), and background false positives cut nearly in half on `V6` (`32 -> 18`) and `V7` (`11 -> 6`).
  - *Classes:* `SUV` (`AP@50: 0.0586 -> 0.2191`), `Truck` (`0.1133 -> 0.2838`), `Sedan` (`0.1170 -> 0.2257`), and `MUV` (`0.2987 -> 0.3277`).
- **Where it still fails or regresses:**
  - *Classes:* `Mini-bus` (`AP@50 = 0.0`, `8` GT), `Van` (`0.0` in portrait Dual-Aspect vs `0.1683` in `800×800`), `Two-wheeler` (`0.3672 -> 0.3335`), `bicycle` (`0.3540 -> 0.3096`), and unseen `tempo-traveller` (`0` GT / repeated commercial FPs).
  - *Conditions:* `V7_overhead_sparse` (`0/4` exact TPs — steep pitch angle unseen in pretrained UVH-26) and `V6_closeup` (`F1 = 0.1026`), plus **night, rain, and low-light footage** (still uncollected and untested per Audit `F-03`).

### 5. What runtime cost, memory impact, and latency overhead do the changes introduce?
- Relative to Baseline `640×640` on AC Intel UHD `GPU.0`:
  - **`EXP-COMB1` (`Dual-Aspect + D4Fix + Sliver`):** Pure GPU inference `+0.43 ms` (`31.86 -> 32.31 ms` for `44` mixed frames), E2E latency `+6.66 ms` (`57.84 -> 64.49 ms`, `17.29 -> 15.51 FPS`), peak process memory `+289 MB` (`554.9 -> 844.0 MB` due to holding landscape `544×960` + portrait `960×544` OpenVINO compiled blobs concurrently). On single-aspect streams (`landscape-only`), holding only one OpenVINO blob drops peak RSS back to `688.6 MB`.
  - **`EXP-E3` ByteTrack layer:** Adds purely CPU post-association smoothing/pruning (`~5–22 ms/frame` Python prototype across dense 60+ vehicle frames; vectorizable cleanly under `3 ms/f`).

### 6. What weaknesses cannot be solved without retraining?
Zero-retrain methods **cannot fix**:
1. **`97` Non-Vehicle Confounders (`26` persistent `Two-wheeler` FPs on pedestrians / handcarts / fixtures):** Pretrained UVH-26 lacks a `person` / `background-object` class head (`EXP-D1` needed).
2. **`Mini-bus = 0.0` AP & `SUV / LCV / Sedan / Van` Semantic Confusion (`188` class swaps in Stage 3):** No threshold can separate poorly clustered fine-grained visual boundaries without repeat-factor balanced training + hierarchical/Seesaw loss (`EXP-D1 + D2`).
3. **Weak Tight Box Regression (`mAP@75 = 0.0303–0.0377`) & Heavy Pedestrian/Occlusion Misses (`~80%` FN under heavy occlusion):** Requires hybrid `CIoU + NWD` loss and CutOut/pedestrian-bisection augmentation (`EXP-D2`).
4. **Severe Domain Shift on Steep Overhead (`V7`) and Unseen Night/Rain Traffic.**

### 7. What new data or labeling is required before retraining?
1. Collect **15+ new disjoint `V8..V25+` videos** (`>= 450–600` annotated frames): urban overhead gantry (`>= 100` frames), dense portrait `9:16` (`>= 150` frames), night/rain/glare (`>= 120` frames), and Indian street close-ups (`>= 100` frames).
2. Annotate explicit hard-negative **`person`**, **`handcart`**, and roadside-fixture classes (`>= 250` boxes) to suppress `Two-wheeler` human FPs.
3. Meet minimum class support (`>= 60` `Mini-bus`, `>= 60` `tempo-traveller`, `>= 120` each `Van` / `SUV` / `Sedan` / `Truck`) using strict `annotation_guidelines v1.1` tight visible-body XYXY boxes with **zero leakage into frozen `V1–V7` (`44` Stage 1 frames)**.
4. Annotate continuous multi-frame ground-truth IDs on dedicated tracking validation clips to close Audit `F-03`.

### 8. Is any candidate ready for Phase 6 Stage 5 integration evaluation or production integration?
- **Stage 5 Candidate Validation (`Controlled Shadow / Benchmark Integration`): YES** — specifically **`EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER` + `EXP-E3`** (single-pass dual-aspect OpenVINO FP16 + controlled D4Fix + sliver filter + `conf^2 * sqrt(area)` ByteTrack smoothing, coasting OFF) is mature, deterministic, strictly `GPU.0`-verified (`0` CPU fallbacks, `15.51 E2E FPS`), and ready to serve as the Stage 5 baseline/postprocessing harness alongside `V8+` dataset curation.
- **Production Integration (`src/` / `backend/` replacing `yolo26n` or UI defaults): NO — HOLD.** Do **not** replace production `yolo26n` until `EXP-D1/D2` retraining on `V8+` closes the localization (`mAP@75`), rare-class (`Mini-bus`, `Van`, `tempo-traveller`), and night/rain evaluation gaps, followed by a clean unseen final audit.

### 9. Concrete Next-Step Roadmap
1. **Curate & Label `V8+` Dataset Split (`train_v2`, `val_v2`, `test_extended_v2`)** including night, rain, steep overhead, portrait, and explicit `person` hard negatives while keeping Stage 1 `V1–V7` (`44` frames) completely untouched.
2. **Execute Group D Training (`exp_d1_hardneg_person_balanced.yaml` followed by `exp_d2_hierarchical_nwd_distill.yaml`)** on CUDA GPU hardware and export static OpenVINO FP16 IR (`544×960` / `960×544` dual-aspect and `800×800`).
3. **Evaluate Trained Model Against Stage 4 `EXP-COMB1 + E3`** on `val_v2` (for calibration) and only once on frozen `test_holdout_v1` (`44` frames) + unseen `test_extended_v2` before any Stage 5 integration sign-off.
