# VisionGuard AI — Public Cloud GPU Architecture (`PUBLIC_CLOUD_ARCHITECTURE.md`)

**Revision:** Cloud Migration Release (`v1.1.0-cloud`)  
**Deployment Topology:** Commercial Public Multi-User SaaS Architecture (Vercel SPA + Persistent RunPod NVIDIA CUDA FastAPI/Docker Backend + Supabase PostgreSQL + Cloudflare R2)

---

## 1. System Architecture Diagram

```text
  [Public End Users (Browser / Mobile / Desktop)]
         |  HTTPS (Public UI only; zero Python / drivers / weights on client)
         v
  [Vercel Global Edge CDN — frontend/dist/ (React 19 + Vite + Tailwind)]
         |  VITE_API_BASE_URL (HTTPS REST + Bearer JWT  |  WSS /ws/stream?token=...)
         v
  [RunPod Persistent GPU Pod — Docker Container (backend/server.py :8000)]
    ├── Hardware & Accel Layer
    │     ├── src/hardware_manager.py   -> CUDA / OpenVINO GPU / AMD ROCm / DirectML / CPU telemetry + VRAM
    │     └── src/accel_backend.py      -> AUTO (NVIDIA CUDA -> Intel OpenVINO GPU -> CPU) & strict backend errors
    ├── Security, Auth & Rate Control
    │     ├── backend/auth.py           -> scrypt password hash, HS256 JWT + DB session revocation, RBAC
    │     └── backend/ratelimit.py      -> Thread-safe SlidingWindowRateLimiter (HTTP 429 + Retry-After)
    ├── Persistent AI Pipeline (models/ volume)
    │     ├── AIVisionPipeline (src/pipeline.py)
    │     ├── ObjectDetector / DualObjectDetector (YOLO26n, YOLO26s, UVH-26 YOLOv11-S, dual fusion)
    │     ├── VehicleClassifierCNN (imagenet_vehicle23_mobilenetv3.pt, 23 classes)
    │     ├── PlateDetector (best.pt / exp5_yolo26n_416_sgd)
    │     ├── NumberPlateOCR (RapidOCR PP-OCRv4: CUDAExecutionProvider | OpenVINO GPU.0 | CPU)
    │     └── ObjectTracker (ByteTrack / BoT-SORT + TrackPlateState signature/retry cache)
    └── Async Job Worker (backend/jobs.py — VideoJobManager)
          ├── Queued -> Running -> Completed | Failed | Canceled | Interrupted (crash-recovery)
          └── Pushes live per-user `job_update` events over WebSocket
         |                                                |
         v  psycopg3 (TLS PostgreSQL)                     v  boto3 S3 SigV4 (private ACL)
  [Supabase PostgreSQL (001_supabase_schema.sql)]   [Cloudflare R2 Private Bucket]
   users, auth_sessions, media_objects,              users/{user_id}/uploads/...
   video_jobs, detection_events, plate_records       users/{user_id}/recordings/...
```

---

## 2. Deployment Mode Semantics (`VISIONGUARD_DEPLOY_MODE` & `VISIONGUARD_REQUIRE_AUTH`)

| Variable | `cloud` Production (`Dockerfile`, `.env.example`) | `local` Compatibility Default |
| :--- | :--- | :--- |
| `VISIONGUARD_DEPLOY_MODE` | `cloud` (`/api/health` service: `visionguard-cloud-backend`) | `local` (`/api/health` service: `visionguard-local-backend`) |
| `VISIONGUARD_REQUIRE_AUTH` | `true` (enforces JWT Bearer on protected routes & `?token=` on `/ws/stream`) | `false` unless explicitly set `"true"` |
| `VISIONGUARD_HOST` | `0.0.0.0` (container ingress behind RunPod HTTPS proxy) | `127.0.0.1` |
| `VISIONGUARD_ACCEL_BACKEND` | `AUTO` (resolves `CUDA` -> `INTEL_GPU` -> explicit CPU fallback) | `INTEL_GPU` on OpenVINO hosts |
| `DATABASE_URL` | `postgresql://...supabase.com:6543/postgres?sslmode=require` | Unset -> local SQLite `data/visionguard.db` |
| `R2_*` credentials | `cloudflare_r2` via `boto3` SigV4 presigned URLs | Unset -> private HMAC-signed local vault (`/api/storage/signed/{token}`) |

---

## 3. Data & Control Flows

1. **Authentication Flow:** Browser loads static React bundle from Vercel -> `GET /api/health` checks backend status and `auth_required` -> Unauthenticated user is presented with `AuthGateModal` (`POST /api/auth/register` or `POST /api/auth/login`) -> Backend issues HS256 JWT backed by `auth_sessions` row in Supabase PostgreSQL (`POST /api/auth/logout` revokes `jti`).
2. **Image & Custom CNN Flow:** Authenticated client uploads image to `POST /api/infer/image` or `POST /api/cnn/classify` -> Decoded purely in RAM (`io.BytesIO` + EXIF normalization) -> GPU/CPU inference executes -> Detections and plate records persist to PostgreSQL under `user.user_id`.
3. **Async Cloud Video Job Flow:** Authenticated client uploads video to `POST /api/upload/video` (`async_job=true`) with XHR upload progress -> Backend validates video readability, stores original bytes privately under `users/{user_id}/uploads/...` in Cloudflare R2, creates `media_objects` & `video_jobs` rows, and submits work to `VideoJobManager` -> Worker streams progress updates to `GET /api/jobs/{job_id}` & user's WebSocket -> Completed annotated MP4 uploads privately to `users/{user_id}/recordings/...` and returns short-lived presigned download URL (`SIGNED_URL_TTL_SECONDS`, default `600s`).
4. **Honest Backend Offline Behavior:** Frontend initializes with `backendStatus = 'checking'` / `'offline'` cleanly; **never** reports OpenVINO iGPU, CUDA GPU, or active model loaded when disconnected, and displays actual `hardware` telemetry returned by `/api/health` and `/api/hardware`.
