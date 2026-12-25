# VisionGuard AI — Production Cloud GPU Deployment Guide (`CLOUD_GPU_DEPLOYMENT_GUIDE.md`)

This guide covers all 10 production deployment steps to launch VisionGuard AI publicly with **Vercel (Frontend)**, **RunPod Persistent GPU Pod (Backend Container)**, **Supabase PostgreSQL (Database)**, and **Cloudflare R2 (Private Object Storage)**.

> [!IMPORTANT]
> Local machine verification (`2026-12-25`) was performed on Windows without NVIDIA CUDA (`torch 2.15.0+cpu`), Docker Engine, or connected Vercel/Supabase/Cloudflare/RunPod credentials. Execute Steps 1–10 below in your cloud accounts and Docker CI/build environment to provision the live deployment.

---

## Step 1 — Push Docker Image to Container Registry

Build and push `AI-VISION-SYSTEM/Dockerfile` (`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` base, non-root UID `10001`) from a Docker-enabled host or GitHub Actions runner:

```bash
cd AI-VISION-SYSTEM
docker build -t ghcr.io/<your-org>/visionguard-cloud-backend:v1.1.0 .
docker push ghcr.io/<your-org>/visionguard-cloud-backend:v1.1.0
```

*(Note: `.dockerignore` excludes `.git/`, `.venv/`, `frontend/`, `datasets/`, `data/`, `evaluation/`, and `results/`, keeping image build context lean while expecting weights on a persistent volume.)*

---

## Step 2 — Provision Persistent RunPod NVIDIA CUDA GPU Pod

1. Choose a **Persistent GPU Pod** (not stateless serverless endpoints that terminate mid-video-job):
   - Recommended minimum GPU: **NVIDIA RTX A4000 / L4 / T4 (16 GB+ VRAM)** or **RTX 4090 / A10G (24 GB VRAM)** for concurrent dual-detector + PP-OCRv4 CUDA inference.
2. Container Image: `ghcr.io/<your-org>/visionguard-cloud-backend:v1.1.0`
3. Expose HTTP Port: `8000` (RunPod maps HTTPS ingress at `https://<pod-id>-8000.proxy.runpod.net`).
4. Healthcheck path: `/api/health` (container starts `/app/start_cloud_backend.sh` running single-worker Uvicorn `backend.server:app` on `0.0.0.0:8000`).

---

## Step 3 — Attach Persistent Model Volume (`/app/models`)

Mount a RunPod Network Volume at `/app/models` containing:
- `object_detection/yolo26n.pt` (+ OpenVINO companion)
- `object_detection/yolo26s.pt` (+ OpenVINO companion)
- `object_detection/imagenet_vehicle23_mobilenetv3.pt` (23-class MobileNetV3-Large CNN)
- `uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` (+ ONNX/OpenVINO companion)
- `number_plate/best.pt` and `number_plate/experiments/exp5_yolo26n_416_sgd/weights/best.pt`

Ensure read/execute permissions for container user UID `10001` (`visionguard`) or mount read-only (`:ro`).

---

## Step 4 — Configure Supabase PostgreSQL & Run SQL Migration

1. Create a Supabase project and retrieve the **Session/Transaction Pooler** PostgreSQL connection string (`?sslmode=require`).
2. Apply `AI-VISION-SYSTEM/backend/migrations/001_supabase_schema.sql` in the Supabase SQL Editor (creates `users`, `auth_sessions`, `media_objects`, `video_jobs`, `detection_events`, `plate_records` and indexes).
   *(Startup also invokes idempotent `CREATE TABLE IF NOT EXISTS` statements inside `DatabaseManager._init_schema()`.)*

---

## Step 5 — Configure Cloudflare R2 Private Object Storage

1. Create a **private** Cloudflare R2 bucket (no `r2.dev` public access), e.g., `visionguard-private-media`.
2. Generate an R2 S3 API Token with Object Read & Write permissions scoped to that bucket.
3. Configure R2 CORS policy (only if direct browser access to presigned PUT/GET URLs is added later; current flow proxies upload through FastAPI and uses SigV4 presigned `GET` URLs expiring in `SIGNED_URL_TTL_SECONDS`).
4. Set bucket lifecycle rule (e.g., auto-expire `users/*/uploads/*` after 7–30 days if desired for cost control).

---

## Step 6 — Set Backend Environment Variables (RunPod Pod Secrets)

Populate `.env` from `AI-VISION-SYSTEM/.env.example` (never commit real secrets to Git):

```ini
VISIONGUARD_DEPLOY_MODE=cloud
VISIONGUARD_REQUIRE_AUTH=true
VISIONGUARD_HOST=0.0.0.0
VISIONGUARD_PORT=8000
JWT_SECRET=<generate 64-hex secret via: python -c "import secrets; print(secrets.token_hex(32))">
JWT_TTL_SECONDS=86400
VISIONGUARD_RATE_LIMIT_PER_MIN=120

VISIONGUARD_CORS_ORIGINS=https://<your-custom-domain>,https://<your-project>.vercel.app
VISIONGUARD_CORS_ORIGIN_REGEX=^https://(?:[a-zA-Z0-9-]+\.)+vercel\.app$

VISIONGUARD_ACCEL_BACKEND=AUTO
VISIONGUARD_DEFAULT_OBJECT_MODEL=auto
VISIONGUARD_MODEL_DIR=/app/models

DATABASE_URL=postgresql://postgres.<ref>:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require
SUPABASE_URL=https://<ref>.supabase.co

R2_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com
R2_BUCKET=visionguard-private-media
R2_ACCESS_KEY_ID=<r2-access-key>
R2_SECRET_ACCESS_KEY=<r2-secret-key>
R2_REGION=auto
SIGNED_URL_TTL_SECONDS=600
```

Verify container CUDA & DB readiness on first boot:
```bash
nvidia-smi
curl -fsS https://<pod-id>-8000.proxy.runpod.net/api/health
```

---

## Step 7 — Set Vercel Frontend Environment Variable (`VITE_API_BASE_URL`)

1. In the **Vercel Dashboard -> Project Settings -> Environment Variables** (Production & Preview):
   - Add `VITE_API_BASE_URL` = `https://<pod-id>-8000.proxy.runpod.net` (or `https://api.<your-domain>.com`, no trailing slash).
2. Confirm **NO** database URLs, R2 keys, or `JWT_SECRET` are added to Vercel (`VITE_*` variables are embedded in public browser JavaScript).
3. Deploy from Git or CLI (`vercel --prod`) using root `vercel.json` (`framework: vite`, `outputDirectory: frontend/dist`, `buildCommand: cd frontend && npm install && npm run build`).

---

## Step 8 — Configure Strict CORS Policy

- Verify `VISIONGUARD_CORS_ORIGINS` contains ONLY your exact production domain(s) (never `*`).
- Verify `is_trusted_origin()` rejects untrusted domains on both HTTP preflight (`OPTIONS`) and WebSocket handshakes (`/ws/stream`).

---

## Step 9 — Enable HTTPS Custom Domains

- Attach your primary custom UI domain (e.g., `app.visionguard.example.com`) to Vercel (automatic TLS).
- Place Cloudflare proxy / TLS reverse proxy (e.g., `api.visionguard.example.com` -> RunPod Pod port `8000`) if you want a permanent custom API hostname independent of RunPod pod ID changes.

---

## Step 10 — Verify WSS WebSocket Streaming & Smoke-Test Public Flow

1. Open `https://<your-vercel-app>.vercel.app`.
2. Register a test user account (`Create Account`).
3. Verify **Settings -> Actual Active Hardware Status** shows `Backend Mode: CLOUD`, your NVIDIA GPU name, CUDA availability, and live VRAM telemetry.
4. Upload an image and inspect bounding boxes + plates; test **Upload Video** async job and observe real-time WebSocket `wss://.../ws/stream?token=...` progress updates (`0% -> 100%`).
5. Download the finished private video via the signed Cloudflare R2 URL and confirm unauthenticated requests return `HTTP 401`.
