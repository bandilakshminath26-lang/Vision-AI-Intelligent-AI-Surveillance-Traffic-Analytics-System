# VisionGuard AI — Phase 1 Public Deployment Preflight Audit (`PUBLIC_DEPLOYMENT_PREFLIGHT.md`)

**Audit Date:** 2026-12-25 16:25 IST  
**Repository:** `AI-VISION-SYSTEM` (`main` branch, base remote `HEAD`: `56da66a9a1fae3ce4df761920ad6ccd6231585e9`)  
**Git Remotes:**
- `origin`: `https://github.com/bandilakshminath26-lang/Vision-AI-Intelligent-AI-Surveillance-Traffic-Analytics-System.git`
- `visionguard`: `https://github.com/bandilakshminath26-lang/visionguard-intelligent-surveillance.git`

---

## 1. Phase 1 Audit Findings (Items 1–15)

| # | Audit Area | Observed State | Status / Action |
| :---: | :--- | :--- | :--- |
| 1–3 | Git repo, branch, remote HEAD | Branch `main`; both GitHub remotes at `56da66a`; local working tree holds uncommitted cloud migration modules & docs. Local `git config user.email` is `visionguard@local`. | Cleanly tracked; avoid pushing `.env`, `data/`, or test artifacts. Set real GitHub email before pushing so Vercel doesn't block commits. |
| 4 | `Dockerfile` | Uses `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, non-root user `visionguard`, port `8000`, `HEALTHCHECK` -> `/api/health`, runs `/app/start_cloud_backend.sh`. | Ready for Docker host / RunPod GPU Pod build. (`docker` CLI absent locally). |
| 5 | `docker-compose.yml` | Defines `postgres:16-alpine` (with `001_supabase_schema.sql`), `minio`, and `backend` (`VISIONGUARD_DEPLOY_MODE=cloud`, `VISIONGUARD_REQUIRE_AUTH=true`). | Valid YAML stack for local container testing on any Docker host. |
| 6 | `requirements-production.txt` | Specifies FastAPI, Uvicorn, Ultralytics, `onnxruntime-gpu`, `openvino`, `psycopg[binary]`, `boto3`, `pillow-heif`, `psutil`. | Ready for CUDA Linux container builds. |
| 7 | `backend/server.py` | FastAPI app with JWT auth, per-user isolation, WebSocket `/ws/stream`, `/api/health`, `/api/hardware`, `/api/jobs*`, `/api/cnn/classify`. Added `/api/system/status`, `/api/hardware/status`, `CORS_ALLOWED_ORIGINS` alias, and bounded streaming upload size enforcement (HTTP `413`). | Ready. |
| 8 | Auth & PostgreSQL (`backend/auth.py`, `backend/db.py`, `001_supabase_schema.sql`) | Salted `scrypt` password hashes, HS256 JWT + revocable `auth_sessions`, dual PostgreSQL (`psycopg`/`psycopg2`) & SQLite fallback. Added `JWT_SECRET_KEY` alias alongside `JWT_SECRET`. | Schema ready (`001_supabase_schema.sql`). Connected MCP shows existing free-tier Supabase project `txevolsovpbxrgbeqljt` (`INACTIVE`). |
| 9 | R2 Storage (`backend/storage.py`) | `boto3` S3v4 private bucket (`ACL="private"` + presigned GET) and private HMAC-signed local vault fallback (`/api/storage/signed/{token}`). Added `R2_ENDPOINT_URL` & `R2_BUCKET_NAME` aliases. | Live Cloudflare R2 credentials/plugin absent locally. |
| 10 | Async Video Processing (`backend/jobs.py`) | Background single-worker `VideoJobManager` with per-user ownership checks, progress persistence, WS push, cancel/retry, and startup `interrupted` recovery. | Verified end-to-end in `tests/test_cloud_deployment.py`. |
| 11 | Model Paths & Download Mechanisms | All 6 model sets present & SHA-256 verified locally (`yolo26n.pt`, `yolo26s.pt`, `UVH-26-MV-YOLOv11-S.pt`, `best.pt`, `exp5_yolo26n_416_sgd`, `imagenet_vehicle23_mobilenetv3.pt`). Weights are gitignored (`models/**/*.pt`). Added `scripts/verify_cloud_models.py` (with HF fetch from `iisc-aim/UVH-26`). | Persistent RunPod `/app/models` volume must be populated cleanly (HF for UVH-26 + upload custom weights). |
| 12 | Frontend API Config (`frontend/src/config.js`, `App.jsx`) | Zero `127.0.0.1:8080` or Chromium LNA coupling; uses `VITE_API_BASE_URL`, Bearer auth header, WSS `?token=`, upload XHR progress, and `frontend/package-lock.json` is present for Vite builds. | `npm run lint` (0 errors) & `npm run build` (`2.85s`) verified. Added `frontend/vercel.json`. |
| 13 | Vercel Project (`prj_hhElR7YR4VvA9qVkUv3NNdYWHrSs`) | Connected via `vercel-plugin_vercel`. Updated project config via MCP from `framework: "fastapi"` -> `framework: "vite"`, `rootDirectory: "frontend"`, `buildCommand: "npm run build"`, `outputDirectory: "dist"`, `installCommand: "npm install"`. Remaining: `envs: []` (`VITE_API_BASE_URL` awaits RunPod URL), `ssoProtection: "all_except_custom_domains"` (awaits user approval), latest Git deploy `dpl_3swAJN94Wmn1rwxLXU1ygYjXX69L` was `BLOCKED` (`troubleshoot-project-collaboration#account-configuration`). | Framework/build settings fixed; awaiting RunPod URL, Git email, and public access approval. |
| 14 | CORS & WebSocket | Strict trusted origin allowlist (strips `*`), Chromium PNA middleware, and WS `?token=` validation with `1008` closure on invalid/anonymous cloud connections. | Verified in `tests/test_vercel_and_local_arch.py` & `test_cloud_deployment.py`. |
| 15 | Environment Variables Compatibility | Aligned code with both template names (`JWT_SECRET`, `R2_ENDPOINT`, `R2_BUCKET`, `VISIONGUARD_CORS_ORIGINS`) and RunPod aliases (`JWT_SECRET_KEY`, `R2_ENDPOINT_URL`, `R2_BUCKET_NAME`, `CORS_ALLOWED_ORIGINS`). | Tested cleanly. |

---

## 2. Live Cloud Service & Hardware Availability Check (`2026-12-25 16:25 IST`)

| Resource / Service | Available Tool / Access | Status | Blocking Requirement |
| :--- | :--- | :--- | :--- |
| **Local Host Docker / CUDA** | `docker`, `nvidia-smi` absent (`torch 2.15.0+cpu`) | Blocked locally | Remote Docker/RunPod GPU host required for Linux CUDA build & GPU execution. |
| **Vercel** | `vercel-plugin_vercel` MCP connected (`bandilakshminath26@gmail.com`) | Authenticated | Need RunPod URL for `VITE_API_BASE_URL`, Git email fix / CLI deploy, and explicit approval to relax `ssoProtection` for public visitors. |
| **Supabase PostgreSQL** | `supabase_mcp` MCP connected (`tier_free`, project `txevolsovpbxrgbeqljt` `INACTIVE`) | Authenticated (paused DB) | Approval to restore `txevolsovpbxrgbeqljt` (or create dedicated free project) + apply `001_supabase_schema.sql`; DB password required for `DATABASE_URL`. |
| **Cloudflare R2** | No CLI (`wrangler` missing), no `R2_*` env vars, Cloudflare plugin not installed | Blocked (unauthenticated) | Install Cloudflare plugin or create private R2 bucket + S3 API keys in Cloudflare Dashboard. |
| **RunPod GPU Pod** | No `RUNPOD_API_KEY`, no `runpodctl`, no RunPod MCP server | Blocked (billing + auth) | Explicit user approval for paid GPU Pod (~16 GB VRAM RTX A4000 / L4 / T4) + RunPod API key or manual Pod launch using `Dockerfile`. |
