# VisionGuard AI — Phase E Remediation Report

Date: 2026-12-25  
Workspace: `AI-VISION-SYSTEM`  
Scope: **Security, Privacy, Offline Isolation, Installer Profiles, Public Model Manifest, and Full Regression Verification**  
Deployment / Git Action Status: **STOPPED before commit, push, release publish, or Vercel deployment (awaiting review)**

---

## 1. Executive Summary

All five Phase E remediation groups were implemented and verified without modifying protected production weights, Phase 6 ground truth (`71/71`), or Git/Vercel settings:

1. **Group 1 — Pairing & Secret Security (`PASS`)**: Replaced URL query-string pairing parameters with URL fragments (`#engine=...&pair=...`), stripped fragments via `window.history.replaceState`, removed `?token=` WebSocket query authentication in favor of first-message `{"action": "auth", "token": ...}` handshake (closing pre-auth application frames and `?token=` connections with close code `1008`), enforced single-use / TTL-bound / rate-limited pairing codes in `_consume_local_pair_code()`, moved browser session tokens from `localStorage` to `sessionStorage`, revoked active WebSockets on `/api/auth/logout`, and added `Referrer-Policy: no-referrer` + `X-Content-Type-Options: nosniff`.
2. **Group 2 — Privacy & Offline Isolation (`PASS`)**: `local_engine/launcher.py` (`build_engine_env()`) strips inherited cloud environment variables (`DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `R2_*`, `AWS_*`) and sets `YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`, and `ULTRALYTICS_OFFLINE=true`. `configure_ultralytics_offline()` in `src/accel_backend.py` enforces `AUTOINSTALL=False`, `ONLINE=False`, and `SETTINGS.update({"sync": False})` prior to `YOLO(...)` model loads in `src/object_detector.py`, `src/plate_detector.py`, and `backend/server.py`.
3. **Group 3 — Hardware-Aware Installers & Dependency Separation (`PASS on Windows / CheckOnly; NOT LIVE-TESTED on POSIX or physical NVIDIA CUDA`)**: Separated runtime requirements into `local_engine/requirements/{base.txt, cpu-openvino.txt, cuda.txt, amd.txt}` (preventing `+cpu` PyTorch from overwriting CUDA wheels and leaving `release/requirements-prod.txt` untouched), enforced Python `>= 3.10` checks, added strict model verification (`verify_cloud_models.py --strict`), and kept `local_engine/install.ps1` pure ASCII after catching a Windows-1252 parser error under PowerShell 5.1 during dry-run testing.
4. **Group 4 — Public Model Distribution Plan & Manifest (`PASS`)**: Created machine-readable [`local_engine/model_manifest.json`](../local_engine/model_manifest.json) and [`documentation/MODEL_DISTRIBUTION_MANIFEST.md`](MODEL_DISTRIBUTION_MANIFEST.md) with verified byte counts and SHA-256 hashes (9 core files / 107,476,883 B; 5 optional files / 96,284,280 B; 3 pip-bundled RapidOCR files / 16,189,007 B), license notes (`AGPL-3.0`, `Apache-2.0`, custom weights), exclusions, and the `origin` (HTTP `200`, `0` releases) vs `visionguard` (`HTTP 404`) remote discrepancy. No GitHub releases or fabricated URLs were created.
5. **Group 5 — Regression Verification & Phase 6 Integrity (`PASS with documented hardware/OS limits`)**: Frontend lint (`0` errors, 2 pre-existing hook warnings) and Vite production build succeeded, all 11 existing production test suites plus `test_local_engine_pairing.py` and `test_cloud_deployment.py` passed, and Phase 6 integrity verified `71/71` deliverables plus `7/7` production/candidate model hashes.

---

## 2. Group 1 — Pairing & Secret Security Changes

| File | Remediation Implemented |
| :--- | :--- |
| [`backend/server.py`](../backend/server.py) | Added `_pairing_lock`, `_consumed_pair_digests`, `_pair_first_seen`, and `_consume_local_pair_code()` supporting `VISIONGUARD_LOCAL_PAIR_TTL_SEC` / `VISIONGUARD_LOCAL_PAIR_EXPIRES_AT`, single-use SHA-256 consumption, constant-time compare, and `custom_limit=5` rate limiting (`429`). Added `Referrer-Policy: no-referrer` and `X-Content-Type-Options: nosniff` headers. Revoked active user WebSockets on `/api/auth/logout`. Rewrote `/ws/stream` to reject `?token=` query parameters (`1008`) and require either `Authorization: Bearer` header or a first-message `{"action": "auth", "token": ...}` frame before accepting application commands. |
| [`frontend/src/config.js`](../frontend/src/config.js) | Migrated token persistence from `localStorage` to `window.sessionStorage` (purging legacy `localStorage` keys), updated `consumeUrlPairingParams()` to parse `#engine=...&pair=...` hash fragments and strip fragments/query params immediately via `window.history.replaceState`, and removed `?token=` from `getWsUrl()`. |
| [`frontend/src/App.jsx`](../frontend/src/App.jsx) | Updated `ws.onopen` to transmit `{ action: 'auth', token }` first when authentication is required, waiting for `msg.type === 'auth_ok'` before setting `wsConnected=true` or flushing `pendingStreamCmdRef.current`. Handles `auth_error` and close code `1008` by clearing stored tokens and opening `LocalConnectAndAuthModal`. |
| [`frontend/index.html`](../frontend/index.html) | Added `<meta name="referrer" content="no-referrer" />`. |
| [`frontend/vercel.json`](../frontend/vercel.json) & [`vercel.json`](../vercel.json) | Added `"Referrer-Policy": "no-referrer"` response headers. |
| [`local_engine/launcher.py`](../local_engine/launcher.py) | Switched `build_pairing_url()` from `?` query params to `#engine=...&pair=...` URL fragments, added `write_pairing_token_file()` (`0o600` in AppData `pairing_token.json`, unlinked on exit), and avoided printing pairing secrets to stdout or passing secrets to backend CLI args. |

---

## 3. Group 2 — Privacy & Offline Operation

| File | Remediation Implemented |
| :--- | :--- |
| [`local_engine/launcher.py`](../local_engine/launcher.py) | `build_engine_env()` explicitly removes inherited `DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `R2_*`, and `AWS_*` keys (`INHERITED_CLOUD_ENV_KEYS`), sets `VISIONGUARD_DEPLOY_MODE=local_engine`, `VISIONGUARD_REQUIRE_AUTH=true`, `VISIONGUARD_HOST=127.0.0.1`, `YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`, `ULTRALYTICS_OFFLINE=true`, and `VISIONGUARD_LOCAL_PAIR_TTL_SEC`. `run_launcher()` enforces `verify_all(strict_core=True)` and aborts cleanly (exit `1`) if mandatory models are missing. |
| [`src/accel_backend.py`](../src/accel_backend.py) | Added `configure_ultralytics_offline()`, setting offline env flags (`YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`, `ULTRALYTICS_OFFLINE=true`), disabling `AUTOINSTALL`/`ONLINE`, and forcing Ultralytics `SETTINGS.update({"sync": False})`. |
| [`src/object_detector.py`](../src/object_detector.py) & [`src/plate_detector.py`](../src/plate_detector.py) | Call `configure_ultralytics_offline()` prior to loading checkpoints via `YOLO(...)`. |
| [`backend/server.py`](../backend/server.py) | Calls `configure_ultralytics_offline()` in `__main__`. |

Note on third-party runtime telemetry: During `test_local_engine_pairing.py` stack inspection, `openvino_telemetry.utils.sender` worker thread was observed in OpenVINO; Intel telemetry remains governed by OpenVINO's consent file state rather than custom outbound VisionGuard code.

---

## 4. Group 3 — Installer & Dependency Profile Remediation

Created separated profile files inside `local_engine/requirements/` while keeping `release/requirements-prod.txt` untouched:

- `base.txt` — Hardware-neutral core dependencies (`ultralytics`, `opencv-python`, `pillow`, `pillow-heif`, `numpy`, `scipy`, `lapx`, `psutil`, `rapidocr-onnxruntime`, `onnx`, `onnxslim`, `pyyaml`, `fastapi`, `uvicorn[standard]`, `websockets`, `pydantic`, `python-multipart`, `requests`).
- `cpu-openvino.txt` — Standard PyTorch + `openvino>=2024.0` + `onnxruntime>=1.17.0` (no CUDA packages).
- `cuda.txt` — `--extra-index-url https://download.pytorch.org/whl/cu124`, CUDA `torch`/`torchvision`, and `onnxruntime-gpu>=1.18.0` (never installs `+cpu` or `openvino`).
- `amd.txt` — Experimental DirectML profile on `win32` (`onnxruntime-directml>=1.17.0`).

Updated [`local_engine/install.ps1`](../local_engine/install.ps1) and [`local_engine/install.sh`](../local_engine/install.sh) to validate `Python >= 3.10`, select strictly one requirement profile (`-Profile` / `--profile` `auto|cpu-openvino|cuda|amd`), support dry-run validation (`-CheckOnly` / `--check-only`), and run `scripts/verify_cloud_models.py --strict` (`--download-uvh26` optional).

**Bug caught during validation:** An initial write of `install.ps1` contained UTF-8 em-dash characters (`—`) without BOM, causing PowerShell 5.1 Windows-1252 parser errors. Rewrote `install.ps1` in pure 7-bit ASCII (verified `4,104` bytes, `0` non-ASCII bytes) and re-verified all three profiles via `-CheckOnly`.

---

## 5. Group 4 — Public Model Distribution Plan & Manifest

See [`documentation/MODEL_DISTRIBUTION_MANIFEST.md`](MODEL_DISTRIBUTION_MANIFEST.md) and [`local_engine/model_manifest.json`](../local_engine/model_manifest.json):

- **Mandatory Core Models (9 files, `107,476,883` bytes)**: `yolo26n.pt` + OpenVINO IR (`.xml`/`.bin`), `UVH-26-MV-YOLOv11-S.pt` + OpenVINO IR, and `exp5_yolo26n_416_sgd` `best.pt` + OpenVINO IR.
- **Optional Enhanced Models (5 files, `96,284,280` bytes)**: `yolo26s.pt` + OpenVINO IR, `models/number_plate/best.pt`, and `imagenet_vehicle23_mobilenetv3.pt`.
- **Pip-Bundled OCR Models (3 files, `16,189,007` bytes)**: `ch_PP-OCRv4_det_infer.onnx`, `ch_PP-OCRv4_rec_infer.onnx`, and `ch_ppocr_mobile_v2.0_cls_infer.onnx` inside `rapidocr-onnxruntime` (`Apache-2.0`).
- **Repository Discrepancy**: `origin` (`Vision-AI-Intelligent-AI-Surveillance-Traffic-Analytics-System`) returns HTTP `200` (`0` GitHub Releases); `visionguard` (`visionguard-intelligent-surveillance`) returns HTTP `404` unauthenticated. Must be resolved before publishing public Local Engine release assets.

---

## 6. Verification Results & Execution Honest Record

Host environment during testing: Windows 11, `.venv` Python (`PyTorch 2.15.0+cpu`, `OpenVINO 2026.5.0` Intel UHD `GPU.0`, no physical NVIDIA CUDA GPU), **on battery (`BatteryStatus=1`, 56%–76% charge)**. `install.ps1` was the final edited code file (`install.ps1` pure-ASCII check + `test_local_engine_pairing.py` + `verify_cloud_models.py --strict` + `71/71` integrity check + `dist/` checks ran after that final edit; the frontend build and earlier 12 test suites passed immediately prior with zero subsequent edits to Python or frontend files).

### 6.1 Frontend Checks

| Check | Command | Result | Details |
| :--- | :--- | :--- | :--- |
| ESLint / oxlint | `npm run lint` | **PASS** | `0` errors, `2` pre-existing `set-state-in-effect` warnings (`SecondaryViews.jsx:759`, `LiveView.jsx:106`). |
| Production build | `npm run build` | **PASS** | Built `dist/index.html` (`0.53 kB`, `<meta name="referrer" content="no-referrer" />`), `dist/assets/index-P0yu1Fnm.css` (`32.52 kB`), `dist/assets/index-f2TS0ms-.js` (`795.77 kB` / `795,694` B verified with `sessionStorage` and no `?token=`) in `32.27s`. |

### 6.2 Python Security, Deployment, Architecture, OCR, and Regression Suites

| Suite / Script | Scope | Result | Measured Duration |
| :--- | :--- | :--- | ---: |
| `tests/test_local_engine_pairing.py` | Origin allowlist, `#` fragment pairing, cloud env scrub, offline Ultralytics, missing-model fail (`rc=1`), replay/TTL/rate-limit `429`, WS pre-auth rejection, WS `?token=` rejection, WS first-message auth + logout WS close, pure-ASCII `install.ps1 -CheckOnly` (`cuda`/`cpu-openvino`/`amd`) | **PASS** | Ran post-final edit (`ALL_LOCAL_ENGINE_REMEDIATION_TESTS_PASSED`; wall-clock `41m27s` on battery/sleep) |
| `tests/test_cloud_deployment.py` | Cloud/local parity, hardware manager, auth isolation, first-message WS auth, `?token=` rejection | **PASS** | `127.35s` |
| `tests/test_vercel_and_local_arch.py` | Vercel config, CORS/PNA/WS origin checks, `frontend/dist` LNA & UI strings | **PASS** | `99.51s` |
| `tests/test_visionguard_api.py` | FastAPI + image/video inference + WS streaming (`GPU.0` + ByteTrack + ANPR) | **PASS** | `198.29s` |
| `tests/test_stage6_fixes.py` | Concurrent uploads, camera reset isolation, strict GPU OCR execution & retry cap | **PASS** | `209.74s` |
| `tests/test_intel_gpu_backend.py` | Intel OpenVINO `GPU.0` backend and frontend alignment | **PASS** | `245.01s` |
| `tests/test_system.py` | Levenshtein/CER, geometry association, track cache, EXIF loader | **PASS** | `9.27s` |
| `tests/test_uvh26_integration.py` | UVH-26 weights, Dual Detector (`GPU.0`/CPU/AUTO), corrupt checkpoint fail-closed | **PASS** | `42.87s` |
| `tests/test_f2_1_2_e5b_integration.py` | E5b OCR buckets & GPU coverage (`100.0%` GPU, `0` fallbacks) | **PASS** | `40.82s` |
| `tests/test_f2_1_gpu_execution_integrity.py` | Strict Intel GPU / AUTO / CPU OCR execution & bounded pre-resize | **PASS** | `72.86s` |
| `tests/test_f2_2_ocr_memory_hygiene.py` | CTC 6,625-char parity & `0` ORT sessions under OpenVINO paths | **PASS** | `70.93s` |
| `tests/test_f2_4_1_session_lifecycle.py` | Weakref processors, deterministic `.close()`, thread-local D4 isolation | **PASS** | `150.42s` |
| `tests/test_f2_4_2_cache_correctness.py` | C1–C4 cache signature, zero-sharpness retry, state consistency | **PASS** | `79.30s` |
| `tests/test_ocr_phase_e.py` | Plate regex/normalization, anti-hallucination, fallback & streaming telemetry | **PASS** | `67.99s` |
| `scripts/verify_cloud_models.py --strict` | SHA-256 verification of core/optional models | **PASS** | Ran post-final edit (`[OK]` on all 9 checked paths) |

### 6.3 Phase 6 Integrity & Protected Artifact Preservation

- **Master + Stage 1 Deliverables (`evaluation/uvh26/phase6/FINAL_INTEGRITY_MANIFEST.json` & `manifests/stage1_integrity_manifest.json`)**: `11/11` master + `60/60` Stage 1 = **`71/71` MATCH**, `0` mismatches.
- **Production & Candidate Model Hashes**: **`7/7` MATCH**, `0` mismatches.
- **`results/metrics/phase_f24_stage_1/stage1_lifecycle_and_d4.json`**: Restored immediately after `test_f2_4_1_session_lifecycle.py` from pre-remediation byte backup (`SHA-256 = C750043C9777403EDB2B76EF589C0824A640344FFFD03869AA4A50692DC73702`, matching clean `git diff` state; Git HEAD `LF` blob is `7910F745DF47AD8E58B396628CC00434F37D7A1B179C445D98C7D2B36DFB85B7`).

---

## 7. Untested Environments & Pre-Release Conditions

1. **Linux / macOS execution (`local_engine/install.sh`)**: `bash` was not available on this Windows host, so `install.sh` syntax and live execution on Linux/macOS remain **untested** and require POSIX verification before release.
2. **Physical NVIDIA CUDA install & GPU inference**: This machine has Intel UHD Graphics (`GPU.0`) only (`nvidia-smi` absent), so `local_engine/requirements/cuda.txt` live pip installation and CUDA inference were verified via dry-run / requirement-file assertions only (`test_cloud_deployment.py` + `install.ps1 -CheckOnly -Profile cuda`), **not on physical CUDA hardware**.
3. **AC Power Notice**: Final test batches executed on laptop battery (`BatteryStatus=1`, 56%–76%), not AC power (`BatteryStatus=2`); benchmark numbers in `test_f2_4_1` / GPU timings reflect battery thermal behavior rather than Stage A AC baselines.
4. **Git & Release Blocker**: No commits, pushes, GitHub Releases, or Vercel changes were performed. Before publishing installer download links or running `--download` helpers in production, resolve the `visionguard` (`404`) vs `origin` (`200`) GitHub repository mismatch and decide AGPL-3.0 compliance strategy for `ultralytics`.
