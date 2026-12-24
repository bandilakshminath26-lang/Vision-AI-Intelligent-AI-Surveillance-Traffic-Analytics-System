# VisionGuard AI — Phase 6, Stage 5: Leakage-Resistant Dataset Split Strategy

## 1. Fundamental Non-Leakage Principle
**Splitting randomly by frame across consecutive traffic video frames destroys evaluation independence**: background gantries, static shops/poles, lighting, weather, and exact slow-moving vehicles repeat identically across nearby timestamps. Every dataset assignment in VisionGuard Phase 6+ MUST be enforced at the **`location_cluster_id` / `video_id` level** after cryptographic SHA-256 and perceptual pHash deduplication.

---

## 2. Immutable Quarantine & Blocklist (All Existing Footage)

Verified on disk in [stage5_preflight_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage5/stage5_preflight_audit.json): ALL 13 `.mp4` files currently in `AI-VISION-SYSTEM/datasets/` resolve to only **8 unique videos**, all of which are **permanently blocked from `train_v2` and `val_v2`**:

| Assigned Role | Repository Clip(s) | Exact SHA-256 Prefix(es) Present | Action Under Split Policy |
| :--- | :--- | :--- | :--- |
| **`test_holdout_v1` (FROZEN)** | `V1_urban_gantry` (`13654799` ×3 copies) | `BB0DAFBA7C4B99E7...` | `8` Stage 1 frames frozen; all `625` frames **BLOCKED** from train/val |
| **`test_holdout_v1` (FROZEN)** | `V2_highway_street_60fps` (`14571103`) | `211207F2E3D1AA6D...` | `8` Stage 1 frames frozen; all `750` frames **BLOCKED** from train/val |
| **`test_holdout_v1` (FROZEN)** | `V3_dense_auto_junction` (`13275503` ×2 copies) | `6C739296AE47B9A2...` | `8` Stage 1 frames frozen; all `610` frames **BLOCKED** from train/val |
| **`test_holdout_v1` (FROZEN)** | `V4_portrait_highway` (`15035729` ×2 copies) | `5C458DD5BA0715DF...` | `6` Stage 1 frames frozen; all `383` frames **BLOCKED** from train/val |
| **`test_holdout_v1` (FROZEN)** | `V5_portrait_dense_market` (`14386292`) | `DDEA6F5567EA8D0A...` | `6` Stage 1 frames frozen; all `215` frames **BLOCKED** from train/val |
| **`test_holdout_v1` (FROZEN)** | `V6_indian_street_closeup` (`multi_vehicle_indian_street_gt.mp4`) | `5E3383DFBD3C25B5...` | `4` Stage 1 frames frozen; all `75` frames **BLOCKED** from train/val |
| **`test_holdout_v1` (FROZEN)** | `V7_overhead_sparse_road` (`real_traffic_sample.mp4`) | `D31E0EBF194CC16E...` | `4` Stage 1 frames frozen; all `377` frames **BLOCKED** from train/val |
| **Non-GT Stream Debug Only** | `REF_P34_highway` (`13269027` ×2 copies) | `9D87C61E8334C720...` | Diagnostic stream continuity checks only; **NEVER** labeled into `train_v2`/`val_v2` |

*Zero training, zero augmentation crop harvesting, and zero final threshold selection may ever sample frames from any clip above.*

---

## 3. Target `V8+` Four-Way Partition Architecture

Once `>= 29` brand-new, deduplicated `V8+` location clips (`480–600` frames) are collected under [v8_data_collection_protocol.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage5/v8_data_collection_protocol.md), partition strictly by **`location_cluster_id`** using stratified greedy bin packing across scene, orientation, lighting/weather, and rare-class counts:

| Split Name | Share of New `V8+` Clips | Approximate Scale | Strict Authorized Uses | Strictly Prohibited Uses |
| :--- | :---: | :---: | :--- | :--- |
| **`train_v2`** | **~65–70%** (`>= 19` location clusters) | ~330–400 frames (`~2,300+` boxes) | Weight optimization (`EXP-D1`, `EXP-D2`), CutOut/Copy-Paste, repeat-factor sampling | Threshold reporting, final checkpoint acceptance scoring |
| **`val_v2`** | **~15–18%** (`>= 5` distinct location clusters) | ~80–100 frames (`~600+` boxes) | Early stopping, LR schedule selection, Group A2 confidence/IoU calibration, D4 parameter check | Training backprop; overlapping cameras with `train_v2` or `test_*` |
| **`test_extended_v2`** | **~15–17%** (`>= 5` distinct location clusters, **blind holdout**) | ~80–100 frames (`~600+` boxes, **must include night, rain, `tempo-traveller`, `Mini-bus`, overhead, portrait**) | One-shot independent generalization benchmark covering weather, night, rare classes, and tracking GT | Any parameter iteration, threshold tweaking, or checkpoint selection |
| **`test_holdout_v1` (FROZEN)** | Existing `V1–V7` (`44` Stage 1 frames) | `44` frames, `1,285` vehicles | One-shot historical regression gate comparing retrained checkpoints directly against Stage 2/4 baselines | Training, calibration (`LOVO-CV` already retired once `val_v2` exists!) |

---

## 4. Mandatory Stratification & Overlap Guards
1. **Stratification Balance Check (`val_v2` & `test_extended_v2`):** Each validation and final test split MUST contain at least:
   - `>= 1` portrait `9:16` dense/highway clip AND `>= 3` landscape `16:9` clips;
   - `>= 1` nighttime low-light clip AND `>= 1` rain/wet-road clip;
   - `>= 15` instances each of `Mini-bus`, `tempo-traveller`, `Van`, `SUV`, `Truck`, and `>= 40` `person` confounders;
   - `>= 3` full-empty negative/background frames (`0` vehicles) to test false-positive suppression parity.
2. **Minimum Video Temporal Sampling Step:** Within any `train_v2` clip, extract training keyframes at `>= 1.0–2.0 s` intervals (never consecutive frames at `30–60 fps`) to prevent near-duplicate memorization inside epochs.
3. **COCO Person CutOut Hygiene (`datasets/coco`):** Verified `793` `person` boxes across `204` unique images in `AI-VISION-SYSTEM/datasets/coco/` may ONLY be composited onto `train_v2` images during `EXP-D1/D2` augmentation — never pasted onto `val_v2`, `test_extended_v2`, or `test_holdout_v1`.
4. **Automated Split Audit Gate:** Prior to launching Group D training, `validate_v8_dataset.py` enforces:
   - `set(train_videos) ∩ set(val_videos) == ∅`, `set(train_videos) ∩ set(test_videos) == ∅`, `set(val_videos) ∩ set(test_videos) == ∅`;
   - `set(all_location_clusters)` strictly disjoint across `train_v2`, `val_v2`, `test_extended_v2`, and `test_holdout_v1`;
   - Zero source SHA-256 intersection with the 8 quarantined `REF/V1–V7` hashes.
