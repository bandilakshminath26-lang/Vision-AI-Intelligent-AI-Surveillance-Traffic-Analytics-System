-- VisionGuard AI — Supabase / PostgreSQL Production Schema (001)
-- Compatible with Supabase PostgreSQL 15+ and standard PostgreSQL 15+.

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL DEFAULT 'Vision Operator',
    role TEXT NOT NULL DEFAULT 'operator' CHECK (role IN ('admin', 'operator', 'viewer')),
    password_hash TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    expires_at BIGINT NOT NULL,
    revoked BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id, revoked);

CREATE TABLE IF NOT EXISTS media_objects (
    media_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('upload_image', 'upload_video', 'annotated_video', 'report')),
    storage_backend TEXT NOT NULL,
    object_key TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    size_bytes BIGINT NOT NULL DEFAULT 0,
    total_frames INTEGER DEFAULT 0,
    source_fps DOUBLE PRECISION DEFAULT 0.0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_objects_user_created ON media_objects(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS video_jobs (
    job_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    input_media_id TEXT REFERENCES media_objects(media_id) ON DELETE SET NULL,
    output_media_id TEXT REFERENCES media_objects(media_id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'canceled', 'interrupted')),
    object_model TEXT NOT NULL DEFAULT 'auto',
    processing_mode TEXT NOT NULL DEFAULT 'balanced',
    tracker_type TEXT NOT NULL DEFAULT 'bytetrack',
    stride INTEGER NOT NULL DEFAULT 1,
    max_frames INTEGER NOT NULL DEFAULT 120,
    total_frames INTEGER NOT NULL DEFAULT 0,
    processed_frames INTEGER NOT NULL DEFAULT 0,
    progress_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    device_used TEXT,
    error_message TEXT,
    summary_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_video_jobs_user_created ON video_jobs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_video_jobs_status ON video_jobs(status);

CREATE TABLE IF NOT EXISTS detection_events (
    event_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    job_id TEXT REFERENCES video_jobs(job_id) ON DELETE SET NULL,
    source_name TEXT NOT NULL,
    frame_idx INTEGER NOT NULL DEFAULT 0,
    class_name TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    track_id INTEGER,
    bbox_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detection_events_user ON detection_events(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS plate_records (
    record_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    job_id TEXT REFERENCES video_jobs(job_id) ON DELETE SET NULL,
    source_name TEXT NOT NULL,
    plate_text TEXT NOT NULL,
    recognition_status TEXT NOT NULL,
    ocr_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    det_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    vehicle_class TEXT,
    vehicle_track_id INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_plate_records_user ON plate_records(user_id, created_at DESC);

-- Optional Supabase Row Level Security policies when accessing tables directly via Supabase Auth JWT:
-- ALTER TABLE media_objects ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE video_jobs ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE detection_events ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE plate_records ENABLE ROW LEVEL SECURITY;
