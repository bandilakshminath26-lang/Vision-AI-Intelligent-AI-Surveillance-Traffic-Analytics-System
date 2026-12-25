# VisionGuard AI — Production Cloud Security Report (`PRODUCTION_SECURITY_REPORT.md`)

**Audit Date:** 2026-12-25  
**Scope:** Multi-User Cloud SaaS Controls (`backend/auth.py`, `backend/db.py`, `backend/storage.py`, `backend/ratelimit.py`, `backend/jobs.py`, `backend/server.py`, `frontend/src/config.js`)

---

## 1. Security Controls Implemented & Verified

| Domain | Control Implemented | Source Location | Verification Status |
| :--- | :--- | :--- | :--- |
| **Fail-Closed Auth Gate (`cloud` mode)** | `VISIONGUARD_DEPLOY_MODE=cloud` defaults `VISIONGUARD_REQUIRE_AUTH=true`. Protected endpoints (`/api/state`, `/api/settings`, `/api/infer/image`, `/api/cnn/classify`, `/api/upload/video`, `/api/jobs*`, `/api/recordings*`, `/api/plates/history`, `/api/detections/history`, `/api/export/csv`, `/api/hitl/*`) enforce `_require_user(request)` and return **HTTP 401** for missing/invalid tokens. | `backend/server.py:_is_auth_required`, `_require_user`, routes | **Verified** via `tests/test_cloud_deployment.py` (`401` across all 11 protected probes) |
| **Password Hashing** | `hash_password()` enforces minimum 8-character length and computes salted `scrypt` (`n=16384, r=8, p=1, dklen=32`) with per-password `secrets.token_bytes(16)`; verified with constant-time `hmac.compare_digest()`. | `backend/auth.py:34-51` | **Verified** in register/login/bad-password tests |
| **Stateless + Revocable Sessions** | HS256 JWT tokens include unique `jti` backed by `auth_sessions(session_id, user_id, expires_at, revoked)`. `POST /api/auth/logout` revokes `jti` immediately; `JWT_SECRET` read from env (ephemeral random fallback only in local/test dev). | `backend/auth.py:78-145`, `backend/server.py:1401` | **Verified** (`POST /api/auth/logout` invalidates subsequent `/api/auth/me` -> `401`) |
| **Cross-User Tenant Isolation (RBAC)** | Registered users receive role `'operator'`. Non-admin access to another user's `media_id`, `job_id`, `/cancel`, `/retry`, or `ws_stream(video_id="media/...")` raises **HTTP 403**. Queries for `list_user_jobs`, `list_user_plates`, `list_user_detections`, and `list_user_media` filter strictly by `WHERE user_id = ?`. | `backend/jobs.py`, `backend/db.py`, `backend/server.py:1650-1745` | **Verified** (User B gets `403` on User A's jobs, media, cancel/retry, and sees empty history) |
| **Private Media & Signed URLs** | Uploads store under `users/{user_id}/uploads/...` and outputs under `users/{user_id}/recordings/...` with `ACL="private"` on Cloudflare R2 (SigV4 presigned GET) or private HMAC-SHA256 tokens (`/api/storage/signed/{token}`). Direct `/api/recordings/{filename}` returns **403** when auth is enabled. | `backend/storage.py:61-135`, `backend/server.py:1719, 2007` | **Verified** (Valid token `200`, tampered token `403`, direct `/api/recordings/...` `403`) |
| **WebSocket Security** | `/ws/stream` verifies Origin (`is_trusted_origin`), requires valid `?token=` JWT when `_is_auth_required()` is true (closes with WS `1008` otherwise), and scopes video streaming + live `job_update` broadcasts per `user_id`. | `backend/server.py:2054-2085` | **Verified** (Untrusted origin & anonymous WS rejected; authenticated WS accepted) |
| **Rate Limiting** | `SlidingWindowRateLimiter` tracks sliding 60-second windows per `(scope, user_id_or_ip)`. Exceeding limit raises **HTTP 429** with `Retry-After` header. | `backend/ratelimit.py`, `backend/server.py:1240-1247` | **Verified** (`HTTP 429` + `Retry-After` observed on `/api/hardware`) |
| **Strict CORS Policy** | Wildcard `*` explicitly discarded when parsing `VISIONGUARD_CORS_ORIGINS`. Allowed origins restricted cleanly to explicit origins + Vercel regex. | `backend/server.py:1291-1325` | **Verified** (`https://evil-attacker.example.com` denied `Access-Control-Allow-Origin`) |
| **In-Memory Image Upload Handling** | Concurrent image uploads decode directly in memory (`io.BytesIO`) without fixed shared filenames on disk. Path traversal prevented via `Path(...).name` + `_safe_local_path()` containment checks. | `backend/server.py:92`, `backend/storage.py:53-59` | **Verified** (`test_stage6_fixes.py` + `storage.py`) |
| **Zero Secret Exposure** | Frontend uses only `VITE_API_BASE_URL` and session `localStorage` bearer token; DB credentials, R2 keys, and `JWT_SECRET` exist solely on backend `.env`. `.gitignore`, `.vercelignore`, and `.dockerignore` exclude `.env`, `.db`, `data/`, and private storage. | `.gitignore`, `.vercelignore`, `.dockerignore`, `frontend/src/config.js` | **Verified** |

---

## 2. Production Hardening Recommendations Prior to Go-Live

1. **Mandatory Persistent Secrets:** Always set a high-entropy `JWT_SECRET` (`>= 32` random bytes) in RunPod secrets; never rely on the process-ephemeral fallback in multi-restart cloud deployments (ephemeral secrets invalidate existing tokens across restarts).
2. **PostgreSQL Connection SSL & Least Privilege:** Append `?sslmode=require` on `DATABASE_URL` when connecting to Supabase PostgreSQL over the public internet.
3. **Upload Size Limit:** Configure reverse-proxy / ingress max request body size (e.g., 250–500 MB) and enforce periodic Cloudflare R2 lifecycle expiration on `users/*/uploads/*` and `users/*/recordings/*`.
4. **TLS Termination:** Terminate HTTPS/WSS at Vercel + Cloudflare / RunPod proxy so Bearer JWT tokens and passwords are encrypted in transit at all times.
5. **Admin Provisioning:** Registration assigns role `'operator'` intentionally; elevate administrative operators directly in Supabase PostgreSQL (`UPDATE users SET role = 'admin' WHERE email = ...`) rather than exposing public role assignment.
