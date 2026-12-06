# VisionGuard — Prioritized Development Roadmap (`Phase E+`)

**Based on Technical Status Audit (December 6, 2026)**  
Each item lists root cause, exact files involved, benefit, dependencies, risk, and verification criteria.

---

## P0 — Critical (Fix Immediately Before Broader Use or Hosting)

### P0.1 — Fix Backend Concurrency, Locking & Post-Stream State Bugs
- **Why Needed:** Four state/sync flaws exist in `backend/server.py`:
  1. `_bootstrap_if_empty()` (`L382, L408`) mutates `runtime.state["source_previews"]["video"]["preview_b64"]` outside `_lock`.
  2. `post_settings()` (`L780`) reads `runtime.state["hardware"]` and `ws_stream` (`L1196`) reads `settings["tracker_type"]` outside `_lock`.
  3. `_run_video_stream()` (`L1313–L1318`) resets `final_state["source_status"] = "LIVE"` only on a temporary snapshot copy, leaving `runtime.state["source_status"] == "PROCESSING"` in memory after video completion.
  4. `ws_stream` `camera_frame` calls `base64.b64decode(b64_str)` outside `try/except`, allowing malformed WS payloads to terminate the socket loop.
- **Files Involved:** `backend/server.py`, `tests/test_visionguard_api.py`.
- **Expected Benefit:** Eliminates race conditions, accurate `LIVE` status after video finish, and resilient WS error frames on bad inputs.
- **Dependencies:** None.
- **Risk:** Low (localized lock/snapshot cleanups).
- **Verify:** Concurrent `TestClient` stress on `/api/state`, `/api/settings`, malformed WS `camera_frame` test returning `type: "error"`, and post-video `GET /api/state` confirming `source_status == "LIVE"`.

### P0.2 — Enforce File Upload Caps, Safe Decode Error Handling & Orphan Cleanup
- **Why Needed:** `/api/infer/image` and `/api/upload/video` read full file bytes into RAM unconditionally (`await file.read()`), crash with unhandled `500` on corrupt images (`PIL.UnidentifiedImageError`), write corrupt videos before probing `cap.read()`, and hide uploaded `.mkv`/`.webm` from `/api/samples` (`SUPPORTED_VIDEO_EXTENSIONS` mismatch vs `ALLOWED_UI_VIDEO_EXTS`).
- **Files Involved:** `backend/server.py`, `src/video_processor.py`, `tests/test_visionguard_api.py`.
- **Expected Benefit:** Prevents memory DoS via huge uploads, eliminates HTTP `500` on bad uploads, and removes orphaned files on rejected videos.
- **Dependencies:** None.
- **Risk:** Low.
- **Verify:** Automated tests sending corrupt bytes (`.jpg`), oversized mock payload (`413`), and `.mkv`/`.webm` upload + cleanup verification.

### P0.3 — Fix Security Posture (CORS Configuration & Optional Auth Guard)
- **Why Needed:** `CORSMiddleware` currently sets `allow_origins=["*"]` with `allow_credentials=True` (`server.py:L749–755`), while `/api/settings`, `/api/hitl/*`, and uploads have zero authentication or origin controls.
- **Files Involved:** `backend/server.py`, config/env loader.
- **Expected Benefit:** Eliminates invalid wildcard+credentials CORS spec violation and protects settings/HITL/upload endpoints if bound beyond localhost.
- **Dependencies:** Configurable `VISIONGUARD_ALLOWED_ORIGINS` & API key/bearer token env var.
- **Risk:** Low–Medium (must keep localhost dev `:5173` and `:8080` working out of the box).
- **Verify:** HTTP header checks verifying explicit origins without wildcard+credentials, and rejection (`401`/`403`) on unauthenticated remote mutations when auth token is enabled.

### P0.4 — Add Graceful Boot Policy for Hosts Without Intel GPU
- **Why Needed:** Default `SettingsPayload.accel_backend = "INTEL_GPU"` raises `RuntimeError` inside `ensure_pipeline()` if an external user runs VisionGuard on a CPU-only machine with no Intel GPU unless they manually switch settings to `AUTO`/`CPU` first. *(Note: explicit `POST /api/settings {"accel_backend": "INTEL_GPU"}` and explicit `AIVisionPipeline(accel_backend="INTEL_GPU")` must continue raising `RuntimeError`/`400` cleanly.)*
- **Files Involved:** `backend/server.py`, `tests/test_intel_gpu_backend.py`.
- **Expected Benefit:** Out-of-the-box startup on both Intel iGPU laptops and CPU-only servers without sacrificing strict `INTEL_GPU` enforcement on explicit requests.
- **Dependencies:** None.
- **Risk:** Low (must ensure UI and `/api/health` honestly show `CPU` + fallback notice if startup auto-adjusted).
- **Verify:** Mocked no-GPU startup test verifying initial boot resolves cleanly while explicit `POST /api/settings accel_backend="INTEL_GPU"` still returns `HTTP 400`.

---

## P1 — High Priority (Core Product Gaps, Accuracy & Primary Bottleneck)

### P1.1 — Accelerate or Replace CPU-Bound PP-OCRv4 OCR Engine
- **Why Needed:** **#1 runtime bottleneck.** RapidOCR uses `CPUExecutionProvider` with a heavyweight **6,625-character** Chinese+English dictionary (`dict_len=6625`). Multi-plate/high-res OCR stalls take `2.8–10.2s` per photo and `562 ms/frame` in `accuracy` video (causing `accuracy` 75f video to take `81.98s` on iGPU vs `73.90s` on CPU), while small plates (`50%`) and low-light/motion-blur (`72%`) suffer lower accuracy.
- **Files Involved:** `src/ocr_engine.py`, `models/` (new quantized/OpenVINO/alphanumeric OCR weights), `scripts/exp_phase5_ocr_benchmark.py`.
- **Expected Benefit:** Sub-`50 ms` OCR per frame, eliminating iGPU `accuracy` video regression and raising `balanced` E2E video toward `15–20+ FPS`.
- **Dependencies:** Benchmarking OpenVINO IR conversion of PP-OCRv4 `det`/`rec` (or lightweight alphanumeric `[A-Z0-9]` CTC/PARSeq model) against DataCluster GT + expanded Indian OCR validation set.
- **Risk:** Medium–High (must maintain >= `84%` exact match and `<= 4.76%` CER on `datacluster_eval/ocr_ground_truth.json`).
- **Verify:** Run OCR benchmark (`clean`, `low_light`, `motion_blur`) proving equal/better CER & exact match with verified >=2–5x lower latency.

### P1.2 — Close Cross-Domain RGB Indian Plate Recall Gap (`46.2%–50.0%` -> `>=80%`)
- **Why Needed:** Custom plate detectors (`exp1`–`exp6`) were trained on `25%` (`629` images, `3` epochs) of `640×640` grayscale Roboflow frames, giving strong IURS test mAP@50 (`0.878–0.916`) but only **`46.2%–50.0%` recall** on unseen RGB DataCluster street images.
- **Files Involved:** `scripts/exp_phase4_plate_yolo26.py`, `datasets/indian_number_plates/`, `datasets/hitl_curated/v1/`, `models/number_plate/`.
- **Expected Benefit:** Doubles real-world plate recall on daylight/nighttime color scenes, dashcams, and distant multi-vehicle traffic.
- **Dependencies:** Full `fraction=1.0` (`15–25` epochs) Colab GPU training + mosaic/HSV/color-jitter + curated RGB Indian plate images (`DataCluster` split separation or new public RGB plates + `hitl_curated/v1`).
- **Risk:** Medium (strictly avoid leakage with benchmark eval images).
- **Verify:** Untouched IURS test (`335` imgs) AND untouched RGB holdout set mAP@50/recall improvement beating `0.6175` `val_map50_95` promotion gate.

### P1.3 — Implement Database Persistence (SQLite + Schema Migration)
- **Why Needed:** Currently **0% persistent DB** exists; restarts wipe `recent_detections`, `plate_records`, `alerts`, `analytics_history`, cumulative track statistics, and user pipeline settings.
- **Files Involved:** `backend/server.py`, new `backend/db.py`, `frontend/src/components/SecondaryViews.jsx` (history/filter UI), `requirements.txt`.
- **Expected Benefit:** Persistent searchable plate/vehicle event history, survived settings across restarts, queryable CSV/time-window exports, and bounded RAM usage.
- **Dependencies:** Schema design (`sessions`, `detections`, `plates`, `alerts`, `settings`, `hitl_samples`).
- **Risk:** Medium (SQLite write concurrency with async threads requires WAL mode & clean DB connection pool).
- **Verify:** Restart `uvicorn`, confirm `settings` and recent events persist, and verify `/api/export/csv` queries persisted records.

### P1.4 — Fix Broken Frontend Analytics Chart 4 & Live UI Synchronization Bugs
- **Why Needed:**
  1. `SecondaryViews.jsx:105` reads `benchmarks?.coco_yolo26?.yolo26_coco_models`, but backend `/api/benchmarks` returns key `coco_yolo26_comparison` — silently hiding YOLO26 bars from Chart 4.
  2. `App.jsx:73–106` never re-creates `wsRef` when `Inference Backend URL` changes in Settings.
  3. `LiveView.jsx:75` fails to sync `videoTracker` when settings arrive/change externally; `LiveView.jsx:169,385` hardcodes `max_frames=120`.
  4. `App.jsx` parses `res.json()` before `res.ok`, swallows initial load errors without retry, and ignores `yolo26n_ov_gpu` option in Settings dropdown.
  5. `LiveView.jsx` never sends WS `stop` on `stopCameraStream()` or tab unmount, and hover-only `Flag` button breaks touch usability.
- **Files Involved:** `frontend/src/App.jsx`, `frontend/src/components/LiveView.jsx`, `frontend/src/components/SecondaryViews.jsx`, `frontend/dist/`.
- **Expected Benefit:** Accurate benchmark visualizations, configurable video lengths, reliable remote WS switching, and mobile/touch HITL flagging.
- **Dependencies:** Rebuild `frontend/dist` (`npm run build`) + update dist assertion tests.
- **Risk:** Low.
- **Verify:** `npm run lint` (`oxlint`), `npm run build`, and Playwright/browser verification confirming Chart 4 shows `yolo26n/s/m` bars alongside `yolo11n/s/m`.

---

## P2 — Medium Priority (Performance, Maintainability, Testing & Docs)

### P2.1 — Dynamic-Batch OpenVINO IR Exports & Multi-ROI GPU Batching
- **Why Needed:** Every existing OpenVINO IR `metadata.yaml` has static **`batch: 1`**, forcing `PlateDetector.detect_in_vehicle_rois_batched()` to fall back to `N` sequential `batch=1` calls per frame when multiple vehicles are visible.
- **Files Involved:** `models/`, export scripts, `src/plate_detector.py`, `src/accel_backend.py`.
- **Expected Benefit:** Reduced OpenVINO host-dispatch overhead on busy scenes with `4–16` vehicles.
- **Dependencies:** Test Intel UHD Graphics OpenVINO plugin stability with dynamic batch (`dynamic=True`) or fixed `batch=4/8` reshape vs `batch=1` latency.
- **Risk:** Medium (Intel iGPU OpenVINO dynamic shapes can trigger recompilation spikes — must benchmark strictly against static `batch=1`).
- **Verify:** Phase D-style parity + multi-vehicle frame latency benchmark (`mean_plate_ms` for 6-vehicle image).

### P2.2 — Bounded Tracker History & Complete HITL Lifecycle
- **Why Needed:**
  - `ObjectTracker.track_plate_cache` and `track_history` grow without bound during continuous RTSP/webcam feeds (`src/object_tracker.py`).
  - `datasets/hitl_curated/` has no concurrency lock on JSON writes, suffers 1-ms timestamp ID collisions, never deletes rejected/evicted JPEGs from `pending_images/`, doesn't show verified items or bbox editor in UI, and lacks the downstream candidate retrain script.
- **Files Involved:** `src/object_tracker.py`, `backend/server.py`, `frontend/src/components/SecondaryViews.jsx`, new `scripts/retrain_hitl.py`.
- **Expected Benefit:** Flat RAM on multi-hour camera streams, zero orphan JPEGs, safe multi-user HITL curation, and automated gated candidate retraining.
- **Dependencies:** `P1.3` optional (or file lock `threading.Lock` immediately).
- **Risk:** Low.
- **Verify:** Unit tests for stale track eviction, concurrent HITL flag/reject cleanup, and gated dry-run retrain vs `0.6175` baseline.

### P2.3 — Refresh Out-of-Date Documentation, `src/app.py`, & Colab Notebook
- **Why Needed:** `README.md`, `documentation/*`, `src/app.py`, and `AI_Vision_System_Colab.ipynb` reflect pre-Phase D CPU/YOLO11/phase10 states, contain 10+ documented factual discrepancies (`Architecture_Document.md` preset dims, Chart keys, `IND` stripping listed as future work despite being implemented, missing Phase D Intel GPU & RT-DETR sections), and leave dead Vite boilerplate files (`App.css`, `assets/hero.png`, `react.svg`, `vite.svg`) & obsolete scripts.
- **Files Involved:** `README.md`, `scripts/generate_plots.py`, `scripts/build_pdfs_*.py`, `scripts/build_colab_notebook.py`, `src/app.py`, `scripts/exp_phase10_benchmarks.py`, `documentation/`.
- **Expected Benefit:** Single source of truth across docs, notebooks, PDFs, and production code.
- **Dependencies:** Complete P0/P1 changes first or document exact Phase D state before Phase E.
- **Risk:** Low.
- **Verify:** Regenerate PDFs, run `test_colab_notebook_structure()`, check `git diff` clarity, verify zero dead key fallbacks in `exp_phase10_benchmarks.py`.

### P2.4 — Expand Automated Testing (Pytest + Browser Playwright E2E + Edge Cases)
- **Why Needed:** `pytest` is missing from `.venv`; `src/app.py`, real browser webcam/DOM rendering, `CORSMiddleware`, malformed WS base64, corrupt image uploads, and BH-series Indian plates lack automated tests. Also extend `INDIAN_PLATE_REGEX` (`22BH1234AA` Bharat plates).
- **Files Involved:** `requirements.txt`, `src/ocr_engine.py`, `tests/`.
- **Expected Benefit:** True browser regression protection and broader Indian plate standard compliance.
- **Dependencies:** None (Playwright optional dev dependency).
- **Risk:** Low.
- **Verify:** `pytest` green across unit, API, WS, security, BH-plate regex, and browser DOM checks.

---

## P3 — Future Enhancements

### P3.1 — Multi-Camera RTSP / ONVIF Stream Ingestion & Worker Pool
- **Why Needed:** Currently supports only a single active WebSocket webcam/video stream at a time cleanly in `VisionGuardRuntime`.
- **Files Involved:** `backend/server.py`, `src/video_processor.py`, `CamerasView` in `SecondaryViews.jsx`.
- **Expected Benefit:** True multi-feed CCTV monitoring on server/edge hardware.
- **Dependencies:** `P1.1` (fast OCR), `P1.3` (SQLite/Postgres).
- **Risk:** High CPU/RAM demand on 16 GB iGPU laptop (`1–2` simultaneous streams realistic locally; scaling requires CUDA/edge boxes).
- **Verify:** Multi-stream throughput & memory soak test.

### P3.2 — Role-Based Access Control, Audit Trails & Retention Policies
- **Why Needed:** Enterprise surveillance deployments require operator/reviewer roles, tamper-evident alert logs, and automated disk cleanup for uploaded media & MP4 recordings.
- **Files Involved:** `backend/server.py`, `P1.3` database layer, frontend auth wrapper.
- **Expected Benefit:** Production compliance and bounded disk utilization.
- **Dependencies:** `P0.3`, `P1.3`.
- **Risk:** Medium.
- **Verify:** Role permission tests & timed retention purge unit tests.

### P3.3 — Model Monitoring & Top-Down / Night Domain Expansion
- **Why Needed:** `real_traffic_video_eval.json` proved top-down overhead CCTV cameras confuse COCO side-view weights (`1` misclassified `'cell phone'` track across `180` frames), and night glare degrades OCR/detection.
- **Files Involved:** Datasets & fine-tuning pipelines.
- **Expected Benefit:** Generalizes across elevated pole-mounted traffic cameras and harsh nighttime conditions.
- **Dependencies:** Annotated elevated CCTV Indian dataset.
- **Risk:** Medium (must verify no degradation on street-level camera angles).
- **Verify:** Perspective-stratified mAP and MOTA benchmarks on elevated + street-level test suites.
