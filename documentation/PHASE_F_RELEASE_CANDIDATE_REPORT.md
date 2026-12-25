# VisionGuard AI — Phase F Release Candidate Verification Report

Date: 2026-12-25  
Branch / HEAD: `main` @ `56da66a`  
Workspace: `AI-VISION-SYSTEM`  
Authorization Scope: **Read-Only Verification Only — No Git commit, push, GitHub Release, or Vercel deploy executed**

---

## 1. Overall Verdict

# **VERDICT: `BLOCKED` (Code, Security, Local Tests & Phase 6 Integrity: `PASS`; Public Self-Serve Distribution & Live Release: `BLOCKED`)**

- **Local Engine Code, Security & Integrity (`PASS`)**: Frontend lint (`0` errors), clean Vite production build, all **14** local/API/OCR/lifecycle regression suites (`rc=0`), **14/14** security checks (including JWT session expiration & DNS/HTTP telemetry tracing), **17/17** runtime model SHA-256 + load compatibility checks, Windows PowerShell `-CheckOnly` across all 4 profiles, and **71/71** Phase 6 deliverables + **7/7** model hashes passed without overwriting protected repository files.
- **Public Distribution & Live Deployment (`BLOCKED` until resolved)**:
  1. **Zero Published Releases & Broken Secondary Remote**: `origin` has `0` GitHub Releases (`[]`), secondary remote `visionguard` returns `HTTP 404` unauthenticated, and the Vercel UI (`App.jsx`) contains no downloadable release asset links for end users.
  2. **Modal UX Out of Sync with Secret Hygiene**: `local_engine/launcher.py` no longer prints pairing codes to stdout (writing `pairing_token.json` instead), but `frontend/src/App.jsx:169` still tells users `"Paste pairing code printed by local_engine launcher"`.
  3. **Licensing Clearance Obligations**: Runtime execution depends on `ultralytics 8.4.226` (**AGPL-3.0**), `imagenet_vehicle23_mobilenetv3.pt` carries ImageNet non-commercial restrictions, and custom ANPR dataset licenses (`datasets/indian_number_plates/`) lack an explicit redistribution license file.
  4. **Untested Target Platforms & Unverified Vercel Dashboard**: Linux/macOS (`install.sh` — `bash` absent on Windows host), physical NVIDIA CUDA hardware (`nvidia-smi` absent), and server-side Vercel Dashboard settings (`vercel` CLI not installed, `.vercel/project.json` absent) could not be verified live here.

---

## 2. Section 1 — Final Code, Build & Regression Verification

Environment during execution: Windows 11, `.venv` Python (`PyTorch 2.15.0+cpu`, `OpenVINO 2026.5.0` Intel UHD `GPU.0`), **on battery (`BatteryStatus=1`, 45%–53% charge)**.

### 2.1 Frontend Verification

| Check | Command | Exit Code | Duration | Measured Output & Warnings |
| :--- | :--- | ---: | ---: | :--- |
| Lint | `npm run lint` (`oxlint`) | `0` | `4.28s` | `0` errors; `2` pre-existing `react(set-state-in-effect)` warnings (`SecondaryViews.jsx:759`, `LiveView.jsx:106`). `585ms` check across 8 files / 104 rules. No new warnings. |
| Clean Production Build | Removed `frontend/dist`, ran `npm run build` | `0` | `16.21s` | `2812` modules transformed (`vite v8.4.1`, built in `8.59s`): `dist/index.html` (`0.53 kB` / `538` B), `dist/assets/index-P0yu1Fnm.css` (`32.52 kB` / `32,527` B), `dist/assets/index-f2TS0ms-.js` (`795.77 kB` / `795,778` B). Pre-existing chunk >500 kB notice only. |

### 2.2 All 14 Python Test Suites (Exact Exit Codes & Durations)

| # | Suite | Exit Code | Duration | Notes / Execution Method |
| :-: | :--- | ---: | ---: | :--- |
| 1 | `tests/test_local_engine_pairing.py` | `0` | `308.58s` | Standard CLI run (`ALL_LOCAL_ENGINE_REMEDIATION_TESTS_PASSED`). |
| 2 | `tests/test_cloud_deployment.py` | `0` | `26.69s` | Standard CLI run; verifies WS `?token=` rejection & first-message WS auth. |
| 3 | `tests/test_vercel_and_local_arch.py` | `0` | `18.90s` | Standard CLI run; verifies CORS, PNA, Origin allowlist, and `frontend/dist`. |
| 4 | `tests/test_visionguard_api.py` | `0` | `29.83s` | Standard CLI run; cleans up temporary test MP4 (`results/videos` count `31 -> 31`). |
| 5 | `tests/test_stage6_fixes.py` | `0` | `42.83s` | Standard CLI run (`YOLO_AUTOINSTALL=False` active). |
| 6 | `tests/test_intel_gpu_backend.py` | `0` | `954.32s` | Standard CLI run on battery `GPU.0` (`ALL INTEL GPU BACKEND & REGRESSION TESTS PASSED!`). |
| 7 | `tests/test_system.py` | `0` | `8.96s` | Standard CLI run (`6/6` unit tests passed). |
| 8 | `tests/test_uvh26_integration.py` | `0` | `43.38s` | Standard CLI run (`GPU.0`, `CPU`, `AUTO` dual-detector & fail-closed checks). |
| 9 | `tests/test_f2_1_2_e5b_integration.py` | `0` | `19.24s` | Standard CLI run (`100.0%` GPU OCR, `0` CPU fallbacks). |
| 10 | `tests/test_f2_1_gpu_execution_integrity.py` | `0` | `19.92s` | Standard CLI run. |
| 11 | `tests/test_f2_2_ocr_memory_hygiene.py` | `0` | `21.43s` | Standard CLI run (`0` ORT sessions under OpenVINO paths). |
| 12 | `tests/test_f2_4_1_session_lifecycle.py` | `0` | `60.61s` | Executed all **5 test functions** directly via `python -c` import (skipping `__main__` JSON write so `results/metrics/phase_f24_stage_1/stage1_lifecycle_and_d4.json` stayed byte-identical: `SHA-256 = C750043C9777403EDB2B76EF589C0824A640344FFFD03869AA4A50692DC73702`). |
| 13 | `tests/test_f2_4_2_cache_correctness.py` | `0` | `25.15s` | Standard CLI run (`C1–C4` cache correctness). |
| 14 | `tests/test_ocr_phase_e.py` | `0` | `26.50s` | Standard CLI run (`ALL PHASE E OCR TESTS PASSED!`). |

Total measured test execution time across all 14 suites: **`1,606.34s`** (`0` failures, `0` skipped functions inside executed suites).

---

## 3. Section 2 — Security Verification Matrix

| Security Control | Verification Result | Direct Measured Evidence |
| :--- | :---: | :--- |
| Single-use pairing codes | **PASS** | `test_local_engine_pairing.py` (`_consume_local_pair_code` + `/api/local/pair` returns `200` once). |
| Pair-code expiration | **PASS** | `test_local_engine_pairing.py` (`VISIONGUARD_LOCAL_PAIR_EXPIRES_AT = now - 5s` -> `401`). |
| Replay rejection | **PASS** | `test_local_engine_pairing.py` (second POST with identical pairing code -> `401`). |
| Rate limiting | **PASS** | `test_local_engine_pairing.py` (`5` consecutive `401` attempts followed by HTTP `429` on 6th attempt). |
| Zero secrets in stdout / process args | **PASS** | `test_local_engine_pairing.py` confirms `pair_code` absent from `write_pairing_token_file()` stdout, health payload, and error bodies (`401`/`403`); `launcher.py` spawns `uvicorn` with `127.0.0.1` only and opens `#engine=...` without `&pair=`. |
| Zero secrets in browser history / referrer | **PASS** | Rebuilt `dist/index.html` contains `<meta name="referrer" content="no-referrer" />`; `vercel.json` + FastAPI set `Referrer-Policy: no-referrer`; `config.js` parses `#engine=...&pair=...` hash fragments and runs `history.replaceState` immediately; auth tokens use `sessionStorage`. |
| WebSocket first-message authentication | **PASS** | `test_local_engine_pairing.py` & `test_cloud_deployment.py`: `/ws/stream` requires `{"action": "auth", "token": ...}` -> `auth_ok`, and rejects `?token=` query string (`1008`). |
| Unauthenticated WS rejection | **PASS** | Pre-auth `/ws/stream` frame (`reset_camera`) returns `{"type": "auth_error"}` and closes with `1008`. |
| Logout revocation | **PASS** | `POST /api/auth/logout` invalidates REST (`401`) and actively closes open WebSocket connections. |
| Session expiration (JWT + DB) | **PASS** | Dedicated Phase F check: valid-signature expired `exp` claim (`-30s`) AND unexpired JWT with expired SQLite `auth_sessions.expires_at` (`-10s`) both rejected (`401` on `GET /api/jobs` and `auth_error` on `/ws/stream`). |
| Localhost-only binding | **PASS** | `launcher.py` uses `pick_loopback_port` (`127.0.0.1`) + `--host 127.0.0.1`; `backend/server.py` forces `127.0.0.1` whenever `_deploy_mode() in ("local", "local_engine")`. |
| Strict trusted-origin validation | **PASS** | `is_trusted_origin()` permits VisionGuard Vercel deployments + localhost and rejects attacker origins (`403`). |
| Zero inherited cloud DB / storage creds | **PASS** | `build_engine_env()` strips all 22 `INHERITED_CLOUD_ENV_KEYS` (`DATABASE_URL`, `PG*`, `SUPABASE_*`, `R2_*`, `AWS_*`); `DatabaseManager`/`StorageManager` isolate data in `VISIONGUARD_DATA_DIR`. |
| Zero Ultralytics telemetry / autoinstall | **PASS** (with caveat) | Under `local_engine.launcher` env (`YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`, `ULTRALYTICS_OFFLINE=true`), verified `events.enabled == False`, `SETTINGS['sync'] == False`, `AUTOINSTALL == False`, `ONLINE == False`, and `0` DNS/HTTP hits during `YOLO()` load + `predict()`. **Caveat:** importing `backend.server` *directly without launcher env vars* imports `ultralytics` before `configure_ultralytics_offline()`, allowing initial import-time telemetry/check state unless env vars are pre-set. `openvino_telemetry` consent status on host is `NO_FILE`. |

### Remaining Non-Blocking Security / UX Concerns
1. **Browser-side origin protection is client-asserted**: Standard local desktop threat model applies; malware running locally on `127.0.0.1` can read `%LOCALAPPDATA%\VisionGuard\pairing_token.json` (`0o600` ACL on POSIX; Windows user ACL applies).
2. **`backend/server.py` standalone import order**: Move `configure_ultralytics_offline()` ahead of `from ultralytics import YOLO` / pipeline imports before shipping direct `python -m backend.server` entrypoints.
3. **UI prompt mismatch**: Update `LocalConnectAndAuthModal` placeholder in `frontend/src/App.jsx:169` so users read `pairing_token.json` rather than expecting stdout output.

---

## 4. Section 3 — Model Distribution, Verification & Legal Audit

Verified from [`local_engine/model_manifest.json`](../local_engine/model_manifest.json) and [`documentation/MODEL_DISTRIBUTION_MANIFEST.md`](MODEL_DISTRIBUTION_MANIFEST.md). All **17** listed model files passed exact byte-size checks, SHA-256 verification, and runtime loading (`YOLO()`, `ov.Core.read_model()`, `torch.load()`, `onnxruntime.InferenceSession()`) with zero network access.

| Group / Path | Size (B) | SHA-256 | Runtime Load Verified | License / Origin | Public Redistribution Verdict |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **Core (9 files — 107,476,883 B / ~102.50 MiB)** | | | | | |
| `models/object_detection/yolo26n.pt` | 5,544,453 | `9B09CC8B...AD4FEF` | `YOLO` (80 cls) | **AGPL-3.0** (Ultralytics) | **Conditional (AGPL-3.0 copyleft)** — triggers full AGPL-3.0 source/network obligations or requires Ultralytics Enterprise license |
| `.../yolo26n_640_openvino_model/yolo26n.xml` | 364,755 | `71CA8586...1B71CB` | `ov.Core` (`x.1`) | **AGPL-3.0** derivative | Same AGPL-3.0 condition |
| `.../yolo26n_640_openvino_model/yolo26n.bin` | 9,736,752 | `88E7BD3C...657F37` | `GPU.0` suites | **AGPL-3.0** derivative | Same AGPL-3.0 condition |
| `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` | 57,142,241 | `12DBEB8F...D0150` | `YOLO` (14 cls) | **Apache-2.0** (`iisc-aim/UVH-26`) | **Download from official Hugging Face source** ([link](https://huggingface.co/iisc-aim/UVH-26/resolve/main/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt)) or redistribute Apache-2.0; execution via `ultralytics` still invokes AGPL-3.0 |
| `.../UVH-26-MV-YOLOv11-S_640_openvino_model/*.xml` | 413,510 | `2F7D9C2E...63C8AFB` | `ov.Core` (`images`) | **Apache-2.0** derivative | Permissive (or export locally from `.pt` during install) |
| `.../UVH-26-MV-YOLOv11-S_640_openvino_model/*.bin` | 18,887,184 | `3C28707E...1AFCE` | `GPU.0` (`test_uvh26`) | **Apache-2.0** derivative | Permissive (or export locally from `.pt` during install) |
| `.../exp5_yolo26n_416_sgd/weights/best.pt` | 5,422,341 | `1363BB93...FD7321` | `YOLO` (1 cls) | Project weights via Ultralytics / IURS-DataCluster dataset | **Verify dataset license + AGPL-3.0** (`datasets/indian_number_plates/` has no LICENSE file) |
| `.../exp5_yolo26n_416_sgd/weights/best_416_openvino_model/best.xml` | 363,895 | `7342A8C5...DDEEF` | `ov.Core` (`x.1`) | Project OpenVINO IR export | Verify dataset license |
| `.../exp5_yolo26n_416_sgd/weights/best_416_openvino_model/best.bin` | 9,601,752 | `04458810...85C646` | `GPU.0` suites | Project OpenVINO IR export | Verify dataset license |
| **Optional Enhanced (5 files — 96,284,280 B / ~91.82 MiB)** | | | | | |
| `models/object_detection/yolo26s.pt` | 20,422,725 | `646F8BC3...384A1B` | `YOLO` (80 cls) | **AGPL-3.0** (Ultralytics) | Conditional (AGPL-3.0) or download from Ultralytics |
| `.../yolo26s_640_openvino_model/yolo26s.xml` | 365,501 | `C4639D28...9E94BDB` | `ov.Core` (`x.1`) | **AGPL-3.0** derivative | Same AGPL-3.0 condition |
| `.../yolo26s_640_openvino_model/yolo26s.bin` | 38,085,584 | `BDA4C7CF...6BB6A` | `GPU.0` (`test_intel_gpu`) | **AGPL-3.0** derivative | Same AGPL-3.0 condition |
| `models/number_plate/best.pt` | 20,275,333 | `5AF05BED...7456AE` | `YOLO` (1 cls) | Project / ANPR dataset | Verify ANPR dataset redistribution terms |
| `models/object_detection/imagenet_vehicle23_mobilenetv3.pt` | 17,135,137 | `EFAC65F9...FC31D` | `torch.load` (23 cls) | ImageNet-subset derived (no license metadata) | **HOLD / DO NOT DISTRIBUTE COMMERCIALLY** — non-commercial research/educational scope only unless cleared |
| **Pip-Bundled OCR (3 files — 16,189,007 B / ~15.44 MiB)** | | | | | |
| `ch_PP-OCRv4_{det,rec}_infer.onnx` + `ch_ppocr_mobile_v2.0_cls_infer.onnx` | 16,189,007 | Verified 3/3 | `ort.InferenceSession` | **Apache-2.0** (`rapidocr-onnxruntime 1.4.4`) | **No self-hosting needed** — auto-installed from PyPI official package |

- **Verification Script Note**: `scripts/verify_cloud_models.py --strict` checks **9 of the 14** standalone files (omitting `UVH-26` `.xml`/`.bin`, `yolo26s` `.xml`/`.bin`, and `exp5` `best.bin`), whereas direct manifest verification in Phase F checked all **17/17**.
- **Excluded Artifacts Confirmed**: Zero files from `datasets/`, `evaluation/`, `models/benchmarks/`, or `exp1`–`exp4`, `exp6` appear in `local_engine/model_manifest.json` or `frontend/dist/`.

---

## 5. Section 4 — Phase 6 Protection Verification

Verified against `evaluation/uvh26/phase6/FINAL_INTEGRITY_MANIFEST.json` & `manifests/stage1_integrity_manifest.json` **after all test runs**:

- **Master Deliverables**: **`11/11` MATCH**, `0` mismatches.
- **Stage 1 Frozen Deliverables**: **`60/60` MATCH**, `0` mismatches (total **`71/71` MATCH**).
- **Production & Candidate Model Hashes**: **`7/7` MATCH**, `0` mismatches.
- **Tracked Lifecycle Baseline (`results/metrics/phase_f24_stage_1/stage1_lifecycle_and_d4.json`)**: Protected unchanged throughout Phase F (`C750043C9777403EDB2B76EF589C0824A640344FFFD03869AA4A50692DC73702`, `5,646` bytes).

---

## 6. Section 5 — Installer & Hardware Verification

| Target / Artifact | Verification Performed | Outcome | Hardware / OS Limitations |
| :--- | :--- | :---: | :--- |
| Windows PowerShell (`local_engine/install.ps1`) | Executed `-CheckOnly` with `-Profile auto`, `cpu-openvino`, `cuda`, `amd`; pure-ASCII verified (`4,104` B) | **PASS (Dry-Run)** | Live `pip` installation and physical NVIDIA CUDA GPU **not tested** (`nvidia-smi` absent locally). |
| Linux / macOS Shell (`local_engine/install.sh`) | Static check: LF-only (`120` lines), balanced `if/fi` (`13/13`), `case/esac` (`2/2`), `while+for/done` (`2/2`), `--profile`/`--check-only`/`--strict` | **UNTESTED LIVE** | `bash` not installed on this Windows host; macOS and Linux runtime execution **unverified**. |
| `local_engine/requirements/{cpu-openvino,cuda,amd}.txt` | Verified strictly separated packages (`cuda.txt` specifies `cu124` + `onnxruntime-gpu` without `+cpu` or `openvino`; `cpu-openvino.txt` excludes `onnxruntime-gpu`) | **PASS** | `cuda.txt` & `amd.txt` live pip resolution **untested** on target GPUs. |

---

## 7. Section 6 — Public Release Checklist

| Checklist Item | Status | Observed Verification Result |
| :--- | :---: | :--- |
| Actual GitHub `origin` URL | **PASS** | `https://github.com/bandilakshminath26-lang/Vision-AI-Intelligent-AI-Surveillance-Traffic-Analytics-System.git` (`HTTP 200`, `public`, default branch `main`, currently `0` GitHub Releases). |
| Secondary remote `visionguard` | **BLOCKER** | `https://github.com/bandilakshminath26-lang/visionguard-intelligent-surveillance.git` returned `HTTP 404` unauthenticated. |
| Actual Vercel project & Git integration | **UNVERIFIED / BLOCKED** | `https://visionguard-intelligent-surveillanc.vercel.app` responds `HTTP 200` (old deployment prior to Phase E). `.vercel/project.json` and `vercel` CLI are absent locally, so Dashboard `Root Directory`, `Framework Preset`, and Git link could not be checked. Note `pyproject.toml` still declares `[tool.vercel] entrypoint = "backend.server:app"` alongside root `vercel.json` (`"framework": "vite"`, `"outputDirectory": "frontend/dist"`). |
| Public download architecture | **BLOCKED** | No GitHub Releases exist on `origin` and `App.jsx` has no download links for `local_engine`/models yet. |
| Model release size & hosting | **PASS (Planned)** | `107,476,883` B (~102.50 MiB) core + `96,284,280` B (~91.82 MiB) optional = `203,761,163` B (~194.32 MiB) standalone, fitting GitHub Releases 2 GiB/asset limit cleanly (or ~102.50 MiB core if `UVH-26` + optional weights are fetched separately). |
| Public frontend excludes models/datasets/secrets | **PASS** | Rebuilt `frontend/dist` (`843,396` B across 5 files) scanned clean: `0` matches for `supabase`, `R2_SECRET`, `AWS_SECRET`, `SERVICE_ROLE`, `phase6`, `FINAL_INTEGRITY_MANIFEST`, or `.pt` weights; `.vercelignore` excludes `models/`, `datasets/`, `evaluation/`, `results/`, `local_engine/`. |
| Local inference works without Supabase | **PASS** | `test_local_engine_pairing.py` ran live FastAPI `/api/infer/image` on Intel `GPU.0` with `DATABASE_URL=""`, stripped `SUPABASE_*`/`R2_*` env vars, and local SQLite DB. |
| Zero paid service required | **PASS** | Public Vercel hobby static hosting + GitHub Releases + visitor-local inference require zero paid cloud GPU pods or Supabase DB subscriptions. |

---

## 8. Exact Files Ready for Publication vs Exclusion (When Approved)

- **Public Git / Vercel Frontend Deployment**:
  - `.gitignore`, `.vercelignore`, `vercel.json`, `frontend/` (`index.html`, `vercel.json`, `src/config.js`, `src/App.jsx`, `src/components/*`), `backend/` (`server.py`, `auth.py`, `db.py`, `jobs.py`, `ratelimit.py`, `storage.py`), `src/` (`pipeline.py`, `object_detector.py`, `plate_detector.py`, `ocr_engine.py`, `accel_backend.py`, `hardware_manager.py`, etc.), `local_engine/`, `scripts/verify_cloud_models.py`, `tests/` (unit/API/pairing suites), `documentation/`.
  - Check whether `pyproject.toml`'s `[tool.vercel] entrypoint = "backend.server:app"` should be removed or isolated if Vercel ever mistakes root builds for a Python FastAPI app.
  - Note: Repository also currently contains uncommitted cloud deployment artifacts (`Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.env.example`, `requirements-production.txt`, `start_cloud_backend.sh`, `backend/migrations/`) from earlier phases — review before staging commits.
- **GitHub Release Binary Archive (NOT Git-committed)**:
  - Curated weights from `local_engine/model_manifest.json` (`9` core files; exclude `imagenet_vehicle23_mobilenetv3.pt` unless cleared), plus `UVH-26` downloaded or mirrored under Apache-2.0, subject to Ultralytics **AGPL-3.0** license compliance and Indian plate dataset redistribution clearance.
- **Strictly Excluded from Git / Vercel / Releases**:
  - `evaluation/` (`71` Phase 6 files + research stages), `datasets/`, `models/benchmarks/`, superseded training experiments (`exp1`–`exp4`, `exp6`), `results/`, `.venv*/`, `*.db`, `.env*`, `frontend/dist/` (generated at Vercel build time).

---

## 9. Recommended Release Sequence (Do Not Execute Until Approved)

1. **Resolve Pre-Release Blockers**:
   - Confirm licensing compliance (`AGPL-3.0` disclosure / Ultralytics Enterprise decision, exclude `imagenet_vehicle23_mobilenetv3.pt` from commercial bundle, verify ANPR dataset rights, expand `verify_cloud_models.py` to check all 14 standalone manifest files).
   - Move `configure_ultralytics_offline()` in `backend/server.py` before Ultralytics imports, update `App.jsx:169` modal guidance to reference `pairing_token.json`, and remove/verify `[tool.vercel]` conflict in `pyproject.toml`.
   - Test `local_engine/install.sh` on real Linux/macOS bash and verify `cuda.txt` on physical NVIDIA GPU hardware.
2. **Verify GitHub & Vercel Settings**:
   - Ensure Vercel Dashboard `visionguard-intelligent-surveillance` links to public `origin`, uses Vite (`Root Directory = frontend` or `.` matching `vercel.json`), and resolve or remove the `404` `visionguard` remote.
3. **Publish Versioned GitHub Release (`v1.0.0-local-engine`)**:
   - Upload curated Local Engine source zip, verified model archive (respecting license boundaries), and `SHA256SUMS.txt` on public `origin`, then wire exact release URLs into `App.jsx` & `local_engine/model_manifest.json` and rebuild.
4. **Commit, Tag, Push & Verify Live Vercel URL**:
   - Commit reviewed files only, push to `origin/main`, confirm Vercel production deployment serves `<meta name="referrer" content="no-referrer" />` + Vite SPA, and smoke-test end-to-end local pairing from the live HTTPS domain.
