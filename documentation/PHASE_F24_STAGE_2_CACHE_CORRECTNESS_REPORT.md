# VisionGuard Phase F2.4-2 — Cache Correctness & Retry Accounting Report

**Date:** 2026-12-09  
**Project:** AI-VISION-SYSTEM (VisionGuard)  
**Scope:** Authorized **Phase F2.4-2 only** (`C1` crop-signature MAE blind spot, `C2` `best_crop_sharpness == 0.0` retry guard & skipped tiny/blurry protection, `C3` `realtime` ROI-skip & cache metadata consistency, `C4` unattempted vs missing vs negative vs positive cache state & retry-state consistency). F2.4-3 and F2.4-4 were **not** started.

---

## 1. Initial Git HEAD & Environment

- **Git HEAD (`AI-VISION-SYSTEM`):** `3964069bcb96d63f574a52c819a2b636dda11f28`
- **Power State During Final Validation & Regressions:** **AC Power Online** (`Win32_Battery.BatteryStatus = 2`, charge `54%–64%`). *(Note: execution paused earlier on battery at `BatteryStatus=1`, `53%`, and resumed only after AC power was restored.)*
- **OpenVINO Runtime & Strict GPU Config:** `accel_backend="INTEL_GPU"`, `ocr_runtime="ov_gpu"`, `strict_gpu=True`, Intel GPU `GPU.0` (`FP32`/`FP16` buckets `[(1,3,192,352), (1,3,352,352), (1,3,416,416)]` for DBNet; `[(1,3,48,320), (1,3,48,480)]` for CRNN).
- **Stage 1 Baseline Continuity Verified:** `Weakref` processor references (`ImageProcessor`/`VideoProcessor`), idempotent `.close()` lifecycle hooks, and thread-local `NumberPlateOCR.recognize()` state remained intact before F2.4-2 edits began.

---

## 2. Defects Reproduced Before Changes

All four defects were reproduced against the live F2.4-1 baseline and saved to [baseline_repro.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_2/baseline_repro.json) (`task-4300`):

1. **`C1` — Crop-signature MAE blind spot & dimension/brightness sensitivity:**
   - `"KL35H5834"` vs `"KL35H5888"` (2-char change): `8x16` `MAE = 1.148 <= 5.0` -> `should_run_ocr(7)` returned `False` (`uncertain_at_interval_subtle_b_triggered_ocr = false`; incremental test failed before C1 fix in `task-4347`).
   - `"KL35H5834"` vs `"KL35H5839"` (1-char change): `8x16` `MAE = 0.812 <= 5.0` -> `should_run_ocr(7)` returned `False`.
   - Occlusion bars (`sharp = 11271.0`) -> `"MH12DE1433"` (`sharp = 4286.88`, `MAE = 65.469`) at `frame_idx=2` inside cooldown: `should_run_ocr` returned `False` for both `Unreadable` and `Uncertain` tracks.
   - Clipped width `60x90` (`"KL35"`) -> full width `60x210` (`"KL35H5834"`) at identical height `60`: `should_run_ocr(2)` returned `False`.
   - Unchanged `"KL35H5834"` with uniform `+20` brightness shift gave `8x16` `MAE = 20.0` (`17x` higher than a 2-digit plate edit).
2. **`C2` — `best_crop_sharpness == 0.0` retry guard & tiny/blurry skipped crops:**
   - Flat crop (`sharp = 0.0`) set `best_crop_sharpness = 0.0` -> crisp `"TN18D1866"` (`sharp = 4783.71`) at `frame_idx=2` returned `False` (`should_run_ocr_after_flat_sharp0_at_f2 = false`; pre-fix C2 test failed in `task-4369`).
   - Tiny `8x24` crop rejected at `NumberPlateOCR.recognize()` size gate (`validation_reason = "skipped_too_small"`, `execution_backend = "skipped"`) still caused `pipeline.py` to increment `frame_ocr_calls_made = 1` and `track.ocr_calls = 1`, converting frame `1`'s readable `"KL35F4337"` crop into a bogus `track_negative_cache_reuse` (`""`).
3. **`C3` — `realtime` ROI-skip & cache metadata inconsistencies:**
   - On a locked `Confirmed` track in `realtime` mode (`task-4300` & pre-fix C3 test `task-4392`), `FrameResult.ocr_cache_hits` counted ROI skips (`len(locked_cached_records)`) while `TrackPlateState.cache_hits` stayed unchanged (`tracker_summary != frame_sum`), `VideoProcessor.ocr_calls_saved_by_cache` subtracted skipped calls into cache savings, duplicate plate emissions occurred if `plates` also contained the ROI-skipped track, `execution_backend` remained `"unknown"` on positive cache & ROI skips, and `Uncertain` positive cache hits forced `status = "LOW_CONFIDENCE"` even at `conf = 0.85 >= min_confidence`.
4. **`C4` — Unattempted vs negative cache & stale uncertain vote retention:**
   - An unattempted `TrackPlateState` (`ocr_calls == 0`, `best_text == ""`) returned `should_run_ocr(0, ocr_interval=300) == False` (`task-4415` pre-fix failure) and incremented `cache_hits += 1`.
   - When an `Uncertain` track accumulated multiple weak partial votes (`"KL35"`), a subsequent major visual crop change yielding a distinct `Confirmed` plate (`"MH12DE1433"`) left `best_text = "KL35"` outvoting the new plate.
   - Non-vehicle entries in `ObjectTracker.track_history` grew unbounded (`2,600` entries across `0..2599` frames) when `len(track_plate_cache) <= 500`.

---

## 3. Root Cause for Each Defect

- **`C1` Root Cause:** [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) compressed plates into unnormalized `(8, 16)` `INTER_AREA` patches (washing out 1–2 character edits below `MAE <= 5.0` while inflating uniform exposure shifts), omitted width/aspect checks (`best_crop_width`), and never checked visual crop diffs inside cooldown.
- **`C2` Root Cause:** `TrackPlateState` used `best_crop_sharpness == 0.0` ambiguously for both uninitialized/missing crops (`crop_bgr=None`) and measured flat crops, and guarded sharpness improvement with `self.best_crop_sharpness > 0`, which always short-circuited to `False` when measured sharpness was `0.0`. Additionally, `AIVisionPipeline.process_frame()` treated `execution_backend == "skipped"` (`skipped_too_small` / `skipped_severely_blurry`) identically to real OCR executions, corrupting `ocr_calls`, `last_ocr_frame`, and `best_crop_sharpness`.
- **`C3` Root Cause:** [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) initialized `ocr_cache_hits = len(locked_cached_records)` (mixing ROI detection skips into OCR cache hits without incrementing `TrackPlateState.cache_hits`), left `execution_backend="unknown"` / `execution_device=""` on ROI-skip and positive cache paths, did not filter `roi_skipped_track_ids` out of Stage 4, and [src/video_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/video_processor.py) computed `saved_calls = max(0, vehicle_plate_hits - ocr_calls_actual)` instead of summing true `res.ocr_cache_hits`.
- **`C4` Root Cause:** `TrackPlateState.should_run_ocr()` did not short-circuit unattempted tracks (`ocr_calls == 0 and not best_text`), `TrackPlateState.update()` blindly summed `plate_votes` even after a confirmed visual crop replacement on an unconfirmed track, and `ObjectTracker.update()` only pruned `track_history` inside `if len(self.track_plate_cache) > 500:`.

---

## 4. Modified Files & SHA-256 Checksums (Before / After)

| File | Pre-Stage-2 SHA-256 | Post-Stage-2 SHA-256 | Role |
| --- | --- | --- | --- |
| [src/object_tracker.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/object_tracker.py) | `838ab68a6d72447c4e37d13149ef91dc96d0d2112a6f66eb1fea8ddc058826cf` | `645510b568b82034c23a8416e5554adef25c789bd16a76ed9850d0d421f3b652` | Modified (`C1`, `C2`, `C4`) |
| [src/pipeline.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/pipeline.py) | `9d36d64db63383ed083ddebb069cb87db8b58499b528958323c15bddd5a12468` | `92a2890b65ab5bc8e898669658ac040021d0c27e9434839acbdfb40214feaed9` | Modified (`C2`, `C3`) |
| [src/video_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/video_processor.py) | `28ca644e1fcc04a56d1d2caa765e772e26184c1d5f5ad347d16e878dffa89bd9` | `8ae28b44b3e672c4fd5989f1b6ce3fddfd0f2688cb7e0cfe42d1e5217ed51498` | Modified (`C3`) |
| [src/ocr_engine.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/ocr_engine.py) | `b5845b280c660d8975769b71ffa08e15e1d422e8332155c8b32b82deb65034b5` | `b5845b280c660d8975769b71ffa08e15e1d422e8332155c8b32b82deb65034b5` | Unchanged |
| [src/image_processor.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/image_processor.py) | `5fb3d29067addef884a94f38ae0d5688d33930a7f76385e137824e341d60edf4` | `5fb3d29067addef884a94f38ae0d5688d33930a7f76385e137824e341d60edf4` | Unchanged |
| [src/accel_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/src/accel_backend.py) | `ec6205d27e19606c27637633f32ed3be75f83228f3a094506190d37c67c65436` | `ec6205d27e19606c27637633f32ed3be75f83228f3a094506190d37c67c65436` | Unchanged |
| [backend/server.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/backend/server.py) | `06335b56e2140220aba5d0c676c1d3b228c21901bd516c11ad9de5e28994b9e2` | `06335b56e2140220aba5d0c676c1d3b228c21901bd516c11ad9de5e28994b9e2` | Unchanged |
| [tests/test_f2_4_2_cache_correctness.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_4_2_cache_correctness.py) | — | Added | Stage 2 tests |

**Unchanged OCR Model & CTC Dictionary Integrity:**
- `ch_PP-OCRv4_det_infer.onnx`: `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9`
- `ch_PP-OCRv4_rec_infer.onnx`: `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b`
- `ch_ppocr_mobile_v2.0_cls_infer.onnx`: `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c`
- CTC dictionary length & SHA-256: **`6,625` tokens**, `7a5562d5c30b843dd37112e77fdbbea11b7d633dfc67233bc1b14fb57594506b` (exact match).

---

## 5. Exact Implementation Changes

1. **`src/object_tracker.py` (`C1`, `C2`, `C4`):**
   - Added `_compute_norm_patch()` (zero-mean contrast-normalized `(16, 64)` float32 patch) and `_compare_norm_patches()` (`±1` row/column shift-aligned `aligned_mae`, `aligned_top36`, and 10-slot character-band `max_slot`/`med_slot`/`ratio_slot`) while keeping `compute_crop_signature()` intact.
   - Added `best_crop_width: int = 0`, `has_crop_measurement: bool = False`, and `last_crop_norm: Optional[np.ndarray] = None` to `TrackPlateState`.
   - Updated `should_run_ocr()`:
     - Short-circuit `if self.ocr_calls == 0 and not self.best_text: return True` before cooldown math (`C4`).
     - Added horizontal expansion trigger (`ch >= best_crop_height * 0.90 and cw >= best_crop_width * 1.25`), measured zero-sharpness retry (`has_crop_measurement and best_crop_sharpness <= 1.0 and sharp >= 12.0`), cooldown visual-change trigger (`aligned_mae >= 0.45 or top36 >= 1.65 or local_swap`), and localized character-slot check (`max_slot >= 0.18 and (max_slot - med_slot) >= 0.12 and ratio_slot >= 3.0`) at `ocr_interval <= elapsed < 2 * ocr_interval`.
   - Updated `update()` (`C4`): clears stale `Uncertain` `plate_votes` **only** when `not locked`, `best_status != "Confirmed"`, `crop_replaced_visually` holds, and a distinct `>= 7`-char `Confirmed` plate without shared 4-char prefix arrives.
   - Added bounded pruning in `ObjectTracker.update()` when `len(self.track_history) > 1000` for tracks with `(frame_idx - hlist[-1][0]) > 1500` not present in `track_plate_cache`.
2. **`src/pipeline.py` (`C2`, `C3`):**
   - Added `roi_cache_skips: int = 0` and `ocr_eligibility_skips: int = 0` to `FrameResult`.
   - `realtime` ROI-skip path (`lines 562–600`): requires `0 <= (frame_idx - st.last_plate_det_frame) < max(4, self.tracker.ocr_interval)`, sets `detection_mode="track_roi_skip"`, `validation_reason="track_roi_skip"`, `execution_backend="skipped"`, `execution_device="Skipped (Locked Track ROI)"`, sets `roi_cache_skips = len(locked_cached_records)`, initializes `ocr_cache_hits = 0` (removing ROI skips from `ocr_cache_hits`), and skips Stage 4 re-processing for tracks in `roi_skipped_track_ids`.
   - Positive cache reuse: sets `execution_backend="cached"`, `execution_device="Track Positive Cache"`, and aligns `status` with `cached.best_confidence >= self.ocr_engine.min_confidence`.
   - Executed vs skipped OCR handling: excludes `execution_backend == "skipped"` from `ocr_calls_made` and `tracker.record_ocr_result()`, increments `ocr_eligibility_skips += 1`, updates `state.last_seen_frame`, preserves `temporal_vote_carryover` telemetry (`cached` + `state.cache_hits += 1` + `ocr_cache_hits += 1` when skipped input reuses cached text; original GPU telemetry when live OCR executed).
3. **`src/video_processor.py` (`C3`):**
   - Replaced `saved_calls = max(0, vehicle_plate_hits - ocr_calls_actual)` with direct summation of `res.ocr_cache_hits` across processed frames (`saved_calls = ocr_cache_hits_actual`), ensuring ROI skips and eligibility skips are never misreported as OCR cache savings.

---

## 6. Before vs After Cache & Retry Behavior

Source: [stage2_before_after_matrix.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_2/stage2_before_after_matrix.json)

| Check / Scenario | Before Stage 2 (`baseline_repro.json`) | After Stage 2 (`stage2_before_after_matrix.json`) |
| --- | --- | --- |
| `C1`: 2-char swap (`KL35H5834`→`KL35H5888`) at interval | Suppressed (`False`, `MAE=1.148`) | **Invalidated (`True`)**; GPU re-reads `KL35H5888` |
| `C1`: 1-char swap (`KL35H5834`→`KL35H5839`) at interval | Suppressed (`False`, `MAE=0.812`) | **Invalidated (`True`)** |
| `C1`: Unreadable / Uncertain occlusion → plate in cooldown | Suppressed (`False`) | **Invalidated (`True`)** |
| `C1`: Width `2.3x` expansion at constant height | Suppressed (`False`) | **Invalidated (`True`)** |
| `C2`: Flat measured `sharp=0.0` → crisp crop at `f=2` | Blocked (`False`) | **Retry allowed (`True`)** (`missing` still `False`) |
| `C2`: `skipped_too_small` at `f=0` → valid crop at `f=1` | `f=0`: `calls=1, trk_calls=1`; `f=1`: bogus neg cache `""` | `f=0`: **`calls=0, elig_skips=1, trk_calls=0, sharp=0.0`**; `f=1`: **GPU OCR `KL35F4337`** |
| `C3`: `realtime` locked ROI skip accounting & metadata | `ocr_cache_hits=2`, `tracker=1`, `backend="unknown"`, dup risk | `roi_cache_skips=1`, **`ocr_cache_hits=0`**, `tracker=0`, **`backend="skipped"`**, **`reason="track_roi_skip"`** |
| `C3`: `balanced` locked cache reuse metadata | `ocr_cache_hits=1`, `backend="unknown"`, `device=""` | `ocr_cache_hits=1`, **`backend="cached"`**, **`device="Track Positive Cache"`** |
| `C4`: Unattempted (`ocr_calls=0`, `ocr_interval=300`) at `f=0` | Suppressed (`False`), `cache_hits=1` | **Runs OCR (`True`)**, `cache_hits=0` |
| `C4`: `Uncertain` (`KL35`) replaced by changed `Confirmed` crop (`MH12DE1433`) | Stale `KL35` outvoted `MH12DE1433` | `best_text` updates cleanly to **`MH12DE1433`** |
| `C4`: `2,600`-frame non-vehicle `track_history` | Unbounded linear growth (`1,105` in 2k) | Bounded **`<= 1,510`** (stale `>1500`-frame tracks pruned) |

---

## 7. Regression Test Results (Post-Final Edit, AC Power)

Sequential run via [stage2_regression_suites.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_2/stage2_regression_suites.json) (`task-4506`), plus standalone re-check of `tests/test_intel_gpu_backend.py` (`task-4515`):

| Test Suite | Result (`task-4506` / `task-4515`) | Notes |
| --- | --- | --- |
| [tests/test_f2_4_2_cache_correctness.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_4_2_cache_correctness.py) | **PASS (`4/4`, exit `0`, `68.63s`)** | All `C1`, `C2`, `C3`, `C4` unit + live GPU tests passed |
| [tests/test_f2_4_1_session_lifecycle.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_4_1_session_lifecycle.py) | **PASS (`5/5`, exit `0`, `124.21s`)** | Deterministic cleanup (`0` pre-GC objects), D4 concurrency & settings teardown intact |
| [tests/test_f2_2_ocr_memory_hygiene.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_2_ocr_memory_hygiene.py) | **PASS (`4/4`, exit `0`, `61.39s`)** | CTC parity & zero-ORT invariant intact |
| [tests/test_f2_1_2_e5b_integration.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_2_e5b_integration.py) | **PASS (`2/2`, exit `0`, `41.56s`)** | E5b buckets & accuracy summary intact (`20/25`, `23/25`, `20/25`) |
| [tests/test_f2_1_gpu_execution_integrity.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_1_gpu_execution_integrity.py) | **PASS (`4/4`, exit `0`, `46.29s`)** | Strict GPU, static buckets & fallback protections intact |
| [tests/test_ocr_phase_e.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_ocr_phase_e.py) | **PASS (`7/7`, exit `0`, `54.44s`)** | Cache similarity, association & WebSocket API telemetry intact |
| [tests/test_intel_gpu_backend.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_intel_gpu_backend.py) | **PARTIAL (`3/4` pass, exit `1` in `task-4506` `133.25s` & `task-4515` `123s`)** | `test_default_intel_gpu_and_explicit_cpu_preserved`, `test_intel_gpu_unavailable_errors_and_auto_fallback`, and `test_runtime_gpu_error_and_misreport_protection` **passed**; `test_frontend_dist_and_api_intel_gpu_default_e2e` failed on line 291's 3-thread concurrent upload to the identical filename (`backend/server.py:911-913` pre-existing `PIL.UnidentifiedImageError` / `pi_heif` fallback race — explicitly excluded in F2.4-2 Section 3). |
| [tests/test_system.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_system.py) | **PASS (`6/6`, exit `0`, `15.78s`)** | Tracker majority voting, EXIF & unit helpers passed |
| [tests/test_visionguard_api.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_visionguard_api.py) | **PASS (`5/5` groups, exit `0`, `59.94s`)** | Image, Video WS ByteTrack, Live Camera WS reset, HITL & Settings API passed |

---

## 8. 75-Crop Sample-Level Parity

Source: [stage2_ocr_parity.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_2/stage2_ocr_parity.json) (`task-4499`)

- **Low-Light (25):** Raw `19/25` (`CER 0.1732`), Repaired **`20/25` (`CER 0.1688`)**, mean `82.90 ms`, P50 `58.01 ms`, P95 `250.57 ms` — **`0/25` diffs vs F2.4-1 & Stage D**.
- **Clean (25):** Raw `22/25` (`CER 0.0433`), Repaired **`23/25` (`CER 0.0390`)**, mean `73.08 ms`, P50 `56.22 ms`, P95 `159.67 ms` — **`0/25` diffs vs F2.4-1 & Stage D**.
- **Motion-Blur (25):** Raw `18/25` (`CER 0.1818`), Repaired **`20/25` (`CER 0.1688`)**, mean `51.92 ms`, P50 `46.30 ms`, P95 `88.35 ms` — **`0/25` diffs vs F2.4-1 & Stage D**.
- **Aggregate Diffs:** **`0 / 75` per-sample differences** against both Stage 1 (`stage1_parity_metrics.json`) and Stage D (`D3_complete.json`).

| Idx | Ground Truth | Low-Light (`Pred == S1/D3`) | Clean (`Pred == S1/D3`) | Motion-Blur (`Pred == S1/D3`) |
| --- | --- | --- | --- | --- |
| 0 | `KL34A465` | `""` (`match=True`) | `KL34A465` (`match=True`) | `KL34A465` (`match=True`) |
| 1 | `KL34A465` | `""` (`match=True`) | `""` (`match=True`) | `""` (`match=True`) |
| 2 | `KL34F` | `""` (`match=True`) | `KL34F` (`match=True`) | `""` (`match=True`) |
| 3 | `KL35F4337` | `KL35F4337` (`match=True`) | `KL35F4337` (`match=True`) | `KL35F4337` (`match=True`) |
| 4 | `KL35H5834` | `KL35H5834` (`match=True`) | `KL35H5834` (`match=True`) | `KL35H5834` (`match=True`) |
| 5 | `KL03S6894` | `""` (`match=True`) | `XL03S6894` (`match=True`) | `""` (`match=True`) |
| 6 | `UP84AE9889` | `UP84AE9889` (`match=True`) | `UP84AE9889` (`match=True`) | `UP84AE9889` (`match=True`) |
| 7 | `GJ01DY6855` | `GJ01DY6855` (`match=True`) | `GJ01DY6855` (`match=True`) | `6316153` (`match=True`) |
| 8 | `KL498262` | `KL498262` (`match=True`) | `KL498262` (`match=True`) | `KL498262` (`match=True`) |
| 9 | `WB42AX7446` | `WB42AX7446` (`match=True`) | `WB42AX7446` (`match=True`) | `WB42AX7446` (`match=True`) |
| 10 | `MP07L7524` | `MP07L7524` (`match=True`) | `MP07L7524` (`match=True`) | `MP07L7524` (`match=True`) |
| 11 | `MP04PA0434` | `MP04PA0434` (`match=True`) | `MP04PA0434` (`match=True`) | `""` (`match=True`) |
| 12 | `RJ11GB1829` | `RJ11GB1829` (`match=True`) | `RJ11GB1829` (`match=True`) | `RJ11GB1829` (`match=True`) |
| 13 | `KL41L7001` | `KL41L7001` (`match=True`) | `KL41L7001` (`match=True`) | `KL41L7001` (`match=True`) |
| 14 | `TN58D5353` | `TN58D5353` (`match=True`) | `TN58D5353` (`match=True`) | `TN58D5353` (`match=True`) |
| 15 | `KL07BX7197` | `KL07BX7197` (`match=True`) | `KL07BX7197` (`match=True`) | `KL07BX7197` (`match=True`) |
| 16 | `UP84AE6664` | `UP84AE6664` (`match=True`) | `UP84AE6664` (`match=True`) | `UP84AE6664` (`match=True`) |
| 17 | `KL10AG7249` | `KL10AG7249` (`match=True`) | `KL10AG7249` (`match=True`) | `KL10AG7249` (`match=True`) |
| 18 | `TN58AP5280` | `TN58AP5280` (`match=True`) | `TN58AP5280` (`match=True`) | `TN58AP5280` (`match=True`) |
| 19 | `DL3CD1210` | `DL3CD1210` (`match=True`) | `DL3CD1210` (`match=True`) | `DL3CD1210` (`match=True`) |
| 20 | `RJ11GB8850` | `RJ11GB8850` (`match=True`) | `RJ11GB8850` (`match=True`) | `RJ11GB8850` (`match=True`) |
| 21 | `MP13GA9462` | `MP13GA9462` (`match=True`) | `MP13GA9462` (`match=True`) | `MP13GA9462` (`match=True`) |
| 22 | `KA09C2763` | `KA09C2763` (`match=True`) | `KA09C2763` (`match=True`) | `KA09C2763` (`match=True`) |
| 23 | `MH18AA1002` | `MH18AA1002` (`match=True`) | `MH18AA1002` (`match=True`) | `MH18AA1002` (`match=True`) |
| 24 | `KA01AJ7533` | `XAOUTER` (`match=True`) | `KA01AJ7533` (`match=True`) | `KA01AJ7533` (`match=True`) |

---

## 9. GPU Integrity Evidence

From [stage2_ocr_parity.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_2/stage2_ocr_parity.json):
- **DBNet GPU Calls:** `88` (`100.0%` GPU coverage, `det_cpu_calls = 0`, `det_cpu_fallback_calls = 0`), static buckets `1x3x192x352` (`41`), `1x3x352x352` (`7`), `1x3x416x416` (`43`).
- **CRNN GPU Calls:** `90` (`100.0%` GPU coverage, `rec_cpu_calls = 0`, `rec_cpu_fallback_calls = 0`), static buckets `1x3x48x320` (`113`), `1x3x48x480` (`10`).
- **Fallbacks & ORT Sessions:** `ort_cpu_calls = 0`, `ort_sessions_live = 0`, `failed_calls = 0`, `rejected_shapes_count = 0`, `fallback_used = false`.

---

## 10. 75-Frame Street Video Regression (`multi_vehicle_indian_street_gt.mp4`)

Source: [stage2_video_regression.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/results/metrics/phase_f24_stage_2/stage2_video_regression.json) (`task-4479`)

| Metric | `balanced` Mode | `realtime` Mode (`C3` Verification) |
| --- | --- | --- |
| Processed Frames | `75` | `75` |
| Actual OCR Calls Executed | **`31`** | **`25`** |
| Positive Cache Hits (`track_cache_reuse`) | `141` | `35` |
| Negative Cache Hits (`track_negative_cache_reuse`) | `18` | `24` |
| Sum `FrameResult.ocr_cache_hits` | **`159`** | **`59`** |
| `ObjectTracker.get_summary()["total_ocr_cache_hits"]` | **`159`** (exact match) | **`59`** (exact match) |
| `VideoProcessor.ocr_calls_saved_by_cache` | **`159`** | **`59`** (ROI skips excluded!) |
| ROI Cache Skips (`roi_cache_skips`) | `0` | **`94`** (`roi_vehicles_skipped` separate) |
| OCR Eligibility Skips (`ocr_eligibility_skips`) | `0` | `0` |
| Candidate Retry Attempts (`ocr_retries`) | `18` | `0` |
| Recognized Track Plates | `{1: KL35F4337, 3: KL34A465, 5: KL35, 14: KL34A465}` | `{1: KL34A465, 2: 9447568804, 4: KL35F4337, 5: KL35}` |
| DBNet / CRNN GPU Coverage | `100.0%` / `100.0%` | `100.0%` / `100.0%` |
| CPU Fallbacks / Rejected Shapes | `0` / `0` | `0` / `0` |
| E2E `VideoProcessor` FPS / Mean Latency | `4.20 FPS` / `223.53 ms` | `5.93 FPS` / `155.46 ms` |
| Breakdown `process_frame` FPS / Mean Latency | `4.96 FPS` / `196.05 ms` | `8.26 FPS` / `115.78 ms` |

---

## 11. Lifecycle Regression Results

[tests/test_f2_4_1_session_lifecycle.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/tests/test_f2_4_1_session_lifecycle.py) passed **`5/5` (`exit=0`, `124.21s`)** untouched after all F2.4-2 edits (`task-4506`), confirming `D1`–`D4` session teardown (`0` `ov.Core`/`ov.InferRequest`/`AIVisionPipeline` pre-`gc.collect()`), `.close()` safety, `update_settings()` replacement, and concurrent `recognize()` zero-drift invariants remain 100% preserved.

---

## 12. Remaining Limitations (Outside F2.4-2 Scope)

1. **Same-Filename Concurrent Image Upload Race (`backend/server.py:911–913`):** Uploading the exact same filename from 3 concurrent threads writes and opens the shared path `datasets/uploaded_media/images/dc_auto_image_000021_bMXgvtud5K.jpg`, causing intermittent `PIL.UnidentifiedImageError` -> `pi_heif` fallback failure inside `tests/test_intel_gpu_backend.py:291` (`test_frontend_dist_and_api_intel_gpu_default_e2e`). Explicitly excluded from F2.4-2.
2. **Deferred to F2.4-3 / F2.4-4:** Warmup bucket counter separation (`D-03`), per-attempt `avg_ocr_ms`/`p95_ocr_ms` precision (`D-02`), `reset_camera` & mid-stream reconnect cleanup / negative `frame_idx` handling (`D-07`), API `ocr_success_rate` refinement (`D-08`), and full E2E expansion remain intentionally untouched for F2.4-3 / F2.4-4.

---

## 13. Backup Locations & Exact Rollback Commands

Pre-Stage-2 clean backups are preserved at:  
`C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f24_stage_2_backup_20261208_2245\`

```powershell
$bdir = "C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\phase_f24_stage_2_backup_20261208_2245"
Copy-Item "$bdir\src_object_tracker.py.pre_f24_2" "AI-VISION-SYSTEM\src\object_tracker.py" -Force
Copy-Item "$bdir\src_pipeline.py.pre_f24_2" "AI-VISION-SYSTEM\src\pipeline.py" -Force
Copy-Item "$bdir\src_video_processor.py.pre_f24_2" "AI-VISION-SYSTEM\src\video_processor.py" -Force
Remove-Item "AI-VISION-SYSTEM\tests\test_f2_4_2_cache_correctness.py" -ErrorAction SilentlyContinue
```

---

## 14. Final Recommendation & Mandatory Stop Notice

- **Recommendation:** **Approve and retain Phase F2.4-2 (`C1`–`C4`)** changes. Every cache-correctness, retry-accounting, ROI-skip isolation, `75`-crop parity (`0/75` diffs), `75`-frame video accounting (`159==159` balanced, `59==59` realtime with `94` separately tracked ROI skips), GPU integrity (`100%` GPU, `0` fallbacks, `0` ORT sessions), and F2.4-1 lifecycle check passed on AC power, with the sole regression failure isolated to the pre-existing excluded `backend/server.py` concurrent upload race in `tests/test_intel_gpu_backend.py`.
- **Mandatory Stop Notice:** **F2.4-2 execution stops here.** F2.4-3 and F2.4-4 will not begin until explicitly approved.
