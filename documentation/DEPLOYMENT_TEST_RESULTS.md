# VisionGuard AI — Cloud Migration Verification & Regression Results (`DEPLOYMENT_TEST_RESULTS.md`)

**Verification Date:** 2026-12-25 (IST)  
**Host Hardware:** Windows 10 AMD64, Intel 16-core CPU, 15.7 GB RAM, Intel(R) UHD Graphics (OpenVINO `2026.5.0`, `['CPU', 'GPU']`), PyTorch `2.15.0+cpu` (`cuda_available=False`)  
**Phase 6 Sealed Integrity:** `71` checked deliverables & model hashes, `0` mismatches (`ok: true`)

---

## 1. Frontend Static Check & Production Build

- Command: `npm run lint` (`oxlint`) inside `AI-VISION-SYSTEM/frontend/`
  - Result: **0 errors**, 2 pre-existing `react(set-state-in-effect)` warnings (`LiveView.jsx:106`, `SecondaryViews.jsx:759`).
- Command: `npm run build` (`vite v8.4.1`) inside `AI-VISION-SYSTEM/frontend/`
  - Result: **Exited 0** in `2.85s` (`2812` modules transformed -> `dist/index.html` `0.48 kB`, `dist/assets/index-CCK34jjq.css` `32.43 kB`, `dist/assets/index-Dp3FtnCV.js` `788.82 kB`).

---

## 2. Cloud Architecture, Auth, Async Jobs, Storage, Rate-Limit & All Regression Suites (`13/13` Passed)

All 13 test suites in `AI-VISION-SYSTEM/tests/` were executed directly with `.venv\Scripts\python.exe` after production code edits (`TOTAL_FAILED=0`):

| # | Test Suite | Result | Duration / Run Notes | Verified Coverage |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `tests/test_cloud_deployment.py` | **PASS** | Ran sequentially with #2 (`55s` combined) | Docker/Compose/SQL/`.env.example` artifacts, `HardwareManager` & strict CUDA refusal on non-CUDA hosts, all model weights + 23-class `VehicleClassifierCNN`, cloud `401` across 11 endpoints + anonymous WS rejection, Alice/Bob registration/login/logout revocation, `/api/cnn/classify`, async video job + ByteTrack/ANPR on `GPU.0`, HMAC signed URL download & tampering `403`, cross-user `403` isolation, interrupted crash recovery & cancel, HTTP `429` rate limit |
| 2 | `tests/test_vercel_and_local_arch.py` | **PASS** | Ran sequentially with #1 (`55s` combined) | `pyproject.toml`, `vercel.json`, `.vercelignore`, CUDA mocked + CPU non-Intel `AUTO` fallback, missing weight fail-loud errors, restricted CORS/PNA & untrusted WS origin denial, restart recovery, and cloud Auth / Offline honesty strings in `frontend/dist` (verifies `127.0.0.1:8080` and `targetAddressSpace` absent) |
| 3 | `tests/test_stage6_fixes.py` | **PASS** | `198.20s` | Concurrent uploads, multi-camera reset isolation, OCR latency & telemetry stats, warmup isolation, strict GPU target checks, retry limits |
| 4 | `tests/test_visionguard_api.py` | **PASS** | `77.94s` | FastAPI SPA serving, `/api/state`, `/api/infer/image` (`.jpg`, `.png`, `.webp`), WS ByteTrack streaming & MP4 output, live cam frames, HITL API, CSV export |
| 5 | `tests/test_intel_gpu_backend.py` | **PASS** | `358.96s` | Default `INTEL_GPU` + `CPU` mode, unavailable GPU error clarity, `AUTO` fallback, frontend + API E2E |
| 6 | `tests/test_uvh26_integration.py` | **PASS** | `129.12s` | UVH-26 checkpoint & OpenVINO integrity, fail-loud corrupt check, dual detector (`UVH-26 + YOLO26n`), API/WS switching |
| 7 | `tests/test_ocr_phase_e.py` | **PASS** | `54.52s` | Indian plate normalization, anti-hallucination, GT accuracy, OpenVINO->CPU OCR fallback, track caching, vehicle-plate association |
| 8 | `tests/test_f2_1_gpu_execution_integrity.py` | **PASS** | `77.27s` | Bounded DET preprocessing, invalid crops, strict `INTEL_GPU` / `AUTO`, all OpenVINO OCR static buckets |
| 9 | `tests/test_f2_1_2_e5b_integration.py` | **PASS** | `77.72s` | E5B production defaults & dataset bucket aspect/strict rejection |
| 10 | `tests/test_f2_2_ocr_memory_hygiene.py` | **PASS** | `107.68s` | 6,625-char CTC parity, zero ORT sessions under OpenVINO paths, `ort_cpu` parity |
| 11 | `tests/test_f2_4_1_session_lifecycle.py` | **PASS** | `68.70s` | `weakref` processor references, idempotent `.close()` without `gc.collect()`, concurrent OCR isolation |
| 12 | `tests/test_f2_4_2_cache_correctness.py` | **PASS** | `29.26s` | Crop-signature blind spot, zero-sharpness retry protection, realtime ROI skip, retry state consistency |
| 13 | `tests/test_system.py` | **PASS** | `8.13s` | Levenshtein/CER, geometry association, track majority vote, Colab notebook, EXIF orientation, validators |

*(Run on battery power `BatteryStatus=1`; zero code changes occurred between #1/#2 and #3-#13 except documentation/benchmark outputs.)*

---

## 3. Cloud Environment Verification Boundaries (Honest Blockers)

The following items are **NOT yet verified live** because the local host lacks those external services/hardware:

1. **Docker Build & Container CUDA Run (`BLOCKED` locally):** `docker` CLI and `nvidia-smi` / NVIDIA CUDA driver are not installed on this Windows host. Container build (`AI-VISION-SYSTEM/Dockerfile`) and real CUDA inference must be validated on a Docker/CUDA host or RunPod Pod.
2. **Live Supabase PostgreSQL (`DATABASE_URL`) & Cloudflare R2 (`R2_*`) Connections (`BLOCKED` locally):** End-to-end cloud test #1 verified SQLite (`backend/db.py` schema parity) and private HMAC-signed storage (`backend/storage.py`), while `psycopg` PostgreSQL and `boto3` S3 R2 live network I/O await live credentials in `.env` / RunPod Secrets (`001_supabase_schema.sql`).
3. **Live Vercel HTTPS -> RunPod HTTPS/WSS (`BLOCKED` locally):** The compiled Vercel SPA bundle (`frontend/dist`) and CORS/WSS origin middleware were verified locally; live public HTTPS/WSS routing requires deploying Vercel (`VITE_API_BASE_URL`) alongside the running RunPod Pod.
