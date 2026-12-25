"""Database persistence layer supporting Supabase PostgreSQL and local SQLite fallback."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = ROOT / "data" / "visionguard.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_sqlite_path() -> Path:
    explicit = os.getenv("VISIONGUARD_SQLITE_PATH", "").strip()
    if explicit:
        return Path(explicit)
    data_dir = os.getenv("VISIONGUARD_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir) / "visionguard.db"
    return DEFAULT_SQLITE_PATH


class DatabaseManager:
    """Thread-safe dual-backend repository (PostgreSQL/Supabase via psycopg OR SQLite)."""

    def __init__(self, database_url: Optional[str] = None, sqlite_path: Optional[Path] = None) -> None:
        env_url = (database_url if database_url is not None else os.getenv("DATABASE_URL", "")).strip()
        self.database_url = env_url
        self._is_postgres = env_url.startswith(("postgresql://", "postgres://"))
        self.backend_name = "postgresql" if self._is_postgres else "sqlite"
        self.sqlite_path = Path(sqlite_path) if sqlite_path is not None else _resolve_sqlite_path()
        self._lock = threading.Lock()
        self._pg_mod = None
        if self._is_postgres:
            try:
                import psycopg  # type: ignore

                self._pg_mod = ("psycopg", psycopg)
            except ImportError:
                try:
                    import psycopg2  # type: ignore

                    self._pg_mod = ("psycopg2", psycopg2)
                except ImportError as exc:
                    raise RuntimeError(
                        "DATABASE_URL targets PostgreSQL/Supabase, but neither psycopg nor psycopg2 is installed. "
                        "Install dependencies from requirements-production.txt."
                    ) from exc
        else:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        if self._is_postgres:
            driver_name, mod = self._pg_mod
            if driver_name == "psycopg":
                from psycopg.rows import dict_row  # type: ignore

                return mod.connect(self.database_url, row_factory=dict_row)
            return mod.connect(self.database_url)
        conn = sqlite3.connect(str(self.sqlite_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _adapt_sql(sql: str, is_pg: bool) -> str:
        return sql.replace("?", "%s") if is_pg else sql

    def _execute(self, sql: str, params: tuple = (), fetch: str = "none"):
        q = self._adapt_sql(sql, self._is_postgres)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(q, params)
                out = None
                if fetch == "one":
                    row = cur.fetchone()
                    out = dict(row) if row is not None and isinstance(row, (dict, sqlite3.Row)) else (
                        dict(zip([d[0] for d in cur.description], row)) if row is not None else None
                    )
                elif fetch == "all":
                    rows = cur.fetchall()
                    if not rows:
                        out = []
                    elif isinstance(rows[0], (dict, sqlite3.Row)):
                        out = [dict(r) for r in rows]
                    else:
                        cols = [d[0] for d in cur.description]
                        out = [dict(zip(cols, r)) for r in rows]
                conn.commit()
                return out
            finally:
                conn.close()

    def _init_schema(self) -> None:
        stmts = [
            """CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL DEFAULT 'Vision Operator',
                role TEXT NOT NULL DEFAULT 'operator',
                password_hash TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS auth_sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS media_objects (
                media_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                storage_backend TEXT NOT NULL,
                object_key TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                total_frames INTEGER DEFAULT 0,
                source_fps REAL DEFAULT 0.0,
                created_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS video_jobs (
                job_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                input_media_id TEXT,
                output_media_id TEXT,
                status TEXT NOT NULL,
                object_model TEXT NOT NULL DEFAULT 'auto',
                processing_mode TEXT NOT NULL DEFAULT 'balanced',
                tracker_type TEXT NOT NULL DEFAULT 'bytetrack',
                stride INTEGER NOT NULL DEFAULT 1,
                max_frames INTEGER NOT NULL DEFAULT 120,
                total_frames INTEGER NOT NULL DEFAULT 0,
                processed_frames INTEGER NOT NULL DEFAULT 0,
                progress_pct REAL NOT NULL DEFAULT 0.0,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                device_used TEXT,
                error_message TEXT,
                summary_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS detection_events (
                event_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                job_id TEXT,
                source_name TEXT NOT NULL,
                frame_idx INTEGER NOT NULL DEFAULT 0,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                track_id INTEGER,
                bbox_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS plate_records (
                record_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                job_id TEXT,
                source_name TEXT NOT NULL,
                plate_text TEXT NOT NULL,
                recognition_status TEXT NOT NULL,
                ocr_confidence REAL NOT NULL DEFAULT 0.0,
                det_confidence REAL NOT NULL DEFAULT 0.0,
                vehicle_class TEXT,
                vehicle_track_id INTEGER,
                created_at TEXT NOT NULL
            )""",
        ]
        for s in stmts:
            self._execute(s)

    def is_ready(self) -> bool:
        try:
            self._execute("SELECT 1", fetch="one")
            return True
        except Exception:
            return False

    # --- Users & Sessions ---
    def ensure_user(self, user_id: str, email: str, full_name: str, role: str, password_hash: str) -> Dict[str, Any]:
        existing = self.get_user_by_id(user_id) or self.get_user_by_email(email)
        if existing:
            return existing
        now = _utc_now()
        self._execute(
            "INSERT INTO users (user_id, email, full_name, role, password_hash, is_active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
            (user_id, email.lower().strip(), full_name.strip(), role, password_hash, now),
        )
        return self.get_user_by_id(user_id)  # type: ignore[return-value]

    def create_user(self, email: str, full_name: str, role: str, password_hash: str) -> Dict[str, Any]:
        uid = f"usr_{uuid.uuid4().hex[:16]}"
        now = _utc_now()
        self._execute(
            "INSERT INTO users (user_id, email, full_name, role, password_hash, is_active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
            (uid, email.lower().strip(), full_name.strip(), role, password_hash, now),
        )
        return self.get_user_by_id(uid)  # type: ignore[return-value]

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        return self._execute("SELECT * FROM users WHERE email = ?", (email.lower().strip(),), fetch="one")

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        return self._execute("SELECT * FROM users WHERE user_id = ?", (user_id,), fetch="one")

    def create_session(self, session_id: str, user_id: str, expires_at: int) -> None:
        self._execute(
            "INSERT INTO auth_sessions (session_id, user_id, expires_at, revoked, created_at) VALUES (?, ?, ?, 0, ?)",
            (session_id, user_id, int(expires_at), _utc_now()),
        )

    def is_session_valid(self, session_id: str, now_ts: int) -> bool:
        row = self._execute(
            "SELECT session_id, expires_at, revoked FROM auth_sessions WHERE session_id = ?",
            (session_id,),
            fetch="one",
        )
        if not row:
            return False
        if bool(row.get("revoked")):
            return False
        return int(row.get("expires_at", 0)) >= int(now_ts)

    def revoke_session(self, session_id: str) -> None:
        self._execute("UPDATE auth_sessions SET revoked = 1 WHERE session_id = ?", (session_id,))

    # --- Media Objects ---
    def create_media_object(
        self,
        media_id: str,
        user_id: str,
        kind: str,
        storage_backend: str,
        object_key: str,
        original_filename: str,
        content_type: str,
        size_bytes: int,
        total_frames: int = 0,
        source_fps: float = 0.0,
    ) -> Dict[str, Any]:
        now = _utc_now()
        self._execute(
            """INSERT INTO media_objects
               (media_id, user_id, kind, storage_backend, object_key, original_filename, content_type, size_bytes, total_frames, source_fps, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                media_id,
                user_id,
                kind,
                storage_backend,
                object_key,
                original_filename,
                content_type,
                int(size_bytes),
                int(total_frames),
                float(source_fps),
                now,
            ),
        )
        return self.get_media_object(media_id)  # type: ignore[return-value]

    def get_media_object(self, media_id: str) -> Optional[Dict[str, Any]]:
        return self._execute("SELECT * FROM media_objects WHERE media_id = ?", (media_id,), fetch="one")

    def list_user_media(self, user_id: str, kind: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        if kind:
            return self._execute(
                "SELECT * FROM media_objects WHERE user_id = ? AND kind = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, kind, int(limit)),
                fetch="all",
            )
        return self._execute(
            "SELECT * FROM media_objects WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, int(limit)),
            fetch="all",
        )

    # --- Video Processing Jobs ---
    def create_video_job(
        self,
        job_id: str,
        user_id: str,
        input_media_id: Optional[str],
        object_model: str,
        processing_mode: str,
        tracker_type: str,
        stride: int,
        max_frames: int,
        total_frames: int,
    ) -> Dict[str, Any]:
        now = _utc_now()
        self._execute(
            """INSERT INTO video_jobs
               (job_id, user_id, input_media_id, status, object_model, processing_mode, tracker_type, stride, max_frames, total_frames, processed_frames, progress_pct, cancel_requested, created_at, updated_at)
               VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, 0, 0.0, 0, ?, ?)""",
            (
                job_id,
                user_id,
                input_media_id,
                object_model,
                processing_mode,
                tracker_type,
                int(stride),
                int(max_frames),
                int(total_frames),
                now,
                now,
            ),
        )
        return self.get_video_job(job_id)  # type: ignore[return-value]

    def update_video_job(self, job_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        if not fields:
            return self.get_video_job(job_id)
        allowed = {
            "output_media_id",
            "status",
            "total_frames",
            "processed_frames",
            "progress_pct",
            "cancel_requested",
            "device_used",
            "error_message",
            "summary_json",
        }
        cols = [k for k in fields if k in allowed]
        if not cols:
            return self.get_video_job(job_id)
        vals = [json.dumps(fields[k]) if (k == "summary_json" and not isinstance(fields[k], str)) else fields[k] for k in cols]
        cols.append("updated_at")
        vals.append(_utc_now())
        assigns = ", ".join(f"{c} = ?" for c in cols)
        vals.append(job_id)
        self._execute(f"UPDATE video_jobs SET {assigns} WHERE job_id = ?", tuple(vals))
        return self.get_video_job(job_id)

    def get_video_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._execute("SELECT * FROM video_jobs WHERE job_id = ?", (job_id,), fetch="one")

    def list_user_jobs(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        return self._execute(
            "SELECT * FROM video_jobs WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, int(limit)),
            fetch="all",
        )

    def mark_interrupted_jobs_on_startup(self) -> int:
        rows = self._execute(
            "SELECT job_id FROM video_jobs WHERE status IN ('running', 'queued')",
            fetch="all",
        )
        if not rows:
            return 0
        self._execute(
            "UPDATE video_jobs SET status = 'interrupted', error_message = 'Worker restarted before job completed', updated_at = ? WHERE status IN ('running', 'queued')",
            (_utc_now(),),
        )
        return len(rows)

    # --- Per-User Detection & Plate History ---
    def insert_detection_events(self, user_id: str, source_name: str, frame_idx: int, objects: List[dict], job_id: Optional[str] = None) -> None:
        now = _utc_now()
        for obj in objects[:60]:
            self._execute(
                """INSERT INTO detection_events (event_id, user_id, job_id, source_name, frame_idx, class_name, confidence, track_id, bbox_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"det_{uuid.uuid4().hex[:14]}",
                    user_id,
                    job_id,
                    source_name,
                    int(frame_idx),
                    str(obj.get("class_name", "object")),
                    float(obj.get("confidence", 0.0)),
                    obj.get("track_id"),
                    json.dumps(obj.get("bbox_xyxy", [])),
                    now,
                ),
            )

    def insert_plate_records(self, user_id: str, source_name: str, plates: List[dict], job_id: Optional[str] = None) -> None:
        now = _utc_now()
        for p in plates[:40]:
            text = str(p.get("plate_text") or p.get("raw_text") or "").strip()
            if not text:
                continue
            self._execute(
                """INSERT INTO plate_records (record_id, user_id, job_id, source_name, plate_text, recognition_status, ocr_confidence, det_confidence, vehicle_class, vehicle_track_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"plt_{uuid.uuid4().hex[:14]}",
                    user_id,
                    job_id,
                    source_name,
                    text,
                    str(p.get("recognition_status", "Unreadable")),
                    float(p.get("ocr_confidence", 0.0)),
                    float(p.get("det_confidence", 0.0)),
                    p.get("vehicle_class"),
                    p.get("vehicle_track_id"),
                    now,
                ),
            )

    def list_user_plates(self, user_id: str, query: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        if query.strip():
            like = f"%{query.strip().upper()}%"
            return self._execute(
                "SELECT * FROM plate_records WHERE user_id = ? AND UPPER(plate_text) LIKE ? ORDER BY created_at DESC LIMIT ?",
                (user_id, like, int(limit)),
                fetch="all",
            )
        return self._execute(
            "SELECT * FROM plate_records WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, int(limit)),
            fetch="all",
        )

    def list_user_detections(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        return self._execute(
            "SELECT * FROM detection_events WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, int(limit)),
            fetch="all",
        )
