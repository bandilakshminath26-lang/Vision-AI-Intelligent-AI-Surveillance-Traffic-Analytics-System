# VisionGuard AI — Stage 7A Production Architecture Audit

**Audit Date:** `2026-12-24`  
**Phase 6 Integrity Check Before Audit:** `11/11` Master Deliverables + all model hashes verified intact (`PASS`).  
**Active Branch / Release Isolation:** Repository branch `master` (uncommitted validated Phase D–F2.4/Stage 6 runtime edits preserved safely); Phase 7 release artifacts isolated inside `AI-VISION-SYSTEM/release/`.

---

## 1. Inspected Components & Verified Architecture

| Layer | Inspected File(s) | Status & Assessment |
| :--- | :--- | :--- |
| **React SPA Frontend** | `frontend/src/{App.jsx, config.js}`, `frontend/src/components/{TopHeader.jsx, Sidebar.jsx, LiveView.jsx, SecondaryViews.jsx}`, `frontend/package.json` | Modern React 19 + Vite 8 + Tailwind 4 + Recharts 3 dashboard. Live canvas, 8 scoped stat cards (`Current Frame` vs `Unique Tracked`), Plate Inspector modal, HITL queue, Analytics, Reports, Recordings, Settings verified. |
| **FastAPI + WebSocket Backend** | `backend/server.py` (`1,786` lines) | Serves REST + `/ws/stream` + static compiled SPA (`frontend/dist`). Concurrent-safe `BytesIO` image decoding, per-camera state isolation (`cam_slots`), non-blocking drop-oldest camera frame queue, `RLock` + `Lock` concurrency, per-call OCR metrics. |
| **Detection & Plate Pipeline** | `src/{pipeline.py, object_detector.py, plate_detector.py, image_processor.py, video_processor.py}` | `AIVisionPipeline` orchestrates `ObjectDetector` (`yolo26n` 640 FP16 default), `ObjectTracker` (`ByteTrack`/`BoT-SORT`), `PlateDetector` (`exp5_yolo26n_416`), and `NumberPlateOCR` (`PP-OCRv4`). Deterministic `.close()` + weakref processor references prevent cycles. |
| **Acceleration & Fallback** | `src/accel_backend.py` | Normalizes `INTEL_GPU`, `AUTO`, `CPU`; validates OpenVINO IR existence and `EXECUTION_DEVICES` (`GPU.0`); forbids silent CPU fallback under `INTEL_GPU`. |
| **OCR & Cache** | `src/{ocr_engine.py, object_tracker.py}` | Static OpenVINO `det` (`192x352`, `352x352`, `416x416`) & `rec` (`48x320`, `48x480`) buckets (`100%` GPU coverage, `0` ORT sessions), negative-cache separation, `zero_sharpness` protection, `max_stationary_retries=3`. |

---

## 2. Defects, Leaks & Consistency Gaps Identified

1. **`BUG-7A-1` (`backend/server.py` — Corrupt Video Upload Orphaned Disk Artifact):**
   - `POST /api/upload/video` wrote the file to `datasets/uploaded_media/videos/` before checking `cv2.VideoCapture.read()`, leaving invalid files orphaned on disk when raising HTTP `400`.
   - **Action:** Delete the staged file (`dest.unlink(missing_ok=True)`) if `cv2.VideoCapture` fails to open/decode frame 0.
2. **`BUG-7A-2` (`backend/server.py` — FastAPI Clean Shutdown Hook & CORS Configurability):**
   - `app = FastAPI(...)` lacked a `lifespan` shutdown handler to invoke `runtime.close()` (`pipeline.close()` cleanly on server shutdown), and CORS middleware hardcoded `allow_origins=["*"]` with `allow_credentials=True` without environment configurability.
   - **Action:** Add `@asynccontextmanager async def lifespan` closing `runtime` on server shutdown, add `VisionGuardRuntime.close()`, and support `VISIONGUARD_CORS_ORIGINS` (defaulting cleanly to `["*"]` with explicit local compatibility).
3. **`BUG-7A-3` (`frontend/src/App.jsx` — Uncleaned Timers & Non-Guarded WebSocket Parse):**
   - `ws.onclose` scheduled `setTimeout(connectWs, 1500)` without clearing the timer on unmount; `handleSendCameraFrame` scheduled a `6000ms` lock-release timeout that could misfire during subsequent frames because completion never cleared the pending timer handle; `ws.onmessage` lacked a defensive `JSON.parse` `try/catch`.
   - **Action:** Store and cancel `wsReconnectTimerRef` and `camSafetyTimerRef` cleanly, and wrap `JSON.parse` defensively.
4. **`BUG-7A-4` / UI Polish (`frontend/src/components/LiveView.jsx` — Tracker Desync, Live Hardware Badge & Extension Parity):**
   - `LiveView.jsx` initialized `videoTracker` once without syncing changes saved in `SettingsView`.
   - Image `<input accept>` omitted `.heic/.heif/.tif/.tiff` despite backend `ALLOWED_UI_IMAGE_EXTS` supporting them.
   - Live dashboard did not display the active hardware/fallback pill (`INTEL_GPU / GPU.0` vs `CPU Fallback`) alongside FPS and stage timings (`Obj • Plate • OCR`).
   - **Action:** Sync `videoTracker` with `state?.settings?.tracker_type`, align image `accept` filters, and surface a concise non-intrusive active-hardware status pill in the LiveView action strip, then rebuild `frontend/dist/`.
5. **Security & Path Safety Check (`VERIFIED CLEAN`):**
   - `/api/samples/image/{filename}`, `/api/recordings/{filename}`, `/api/reports/{filename}`, and `_resolve_video_path()` strip directory traversal via `Path(...).name`; `HITL` never auto-mutates weights; `backend/server.py` already fixed invalid `object_model` silent fallback in `_resolve_object_weights()`.
