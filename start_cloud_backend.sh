#!/usr/bin/env bash
set -euo pipefail

echo "[VisionGuard Cloud] Starting runtime verification..."
python -c "
from src.hardware_manager import HardwareManager
info = HardwareManager.detect_hardware(refresh=True)
print('[Hardware]', info['summary'])
"

python -c "
from backend.db import DatabaseManager
db = DatabaseManager()
print('[Database]', db.backend_name, 'ready=', db.is_ready())
"

HOST="${VISIONGUARD_HOST:-0.0.0.0}"
PORT="${VISIONGUARD_PORT:-8000}"
echo "[VisionGuard Cloud] Launching FastAPI server on ${HOST}:${PORT} ..."
exec uvicorn backend.server:app --host "${HOST}" --port "${PORT}" --workers 1
