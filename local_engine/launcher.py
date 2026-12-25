"""VisionGuard AI Visitor Local Engine Launcher.

Starts the FastAPI inference engine strictly on 127.0.0.1:<port> with:
- Single-use, short-lived cryptographic pairing code stored in an owner-only file (never printed or passed in URLs/args)
- Automatic hardware detection (NVIDIA CUDA -> Intel OpenVINO GPU -> CPU)
- Explicit scrubbing of inherited cloud DB/R2 env vars & Ultralytics offline/telemetry opt-out
- OS-isolated application data directory for temporary videos, recordings, and SQLite DB
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_VERCEL_FRONTEND_URL = "https://visionguard-intelligent-surveillanc.vercel.app"

INHERITED_CLOUD_ENV_KEYS = (
    "DATABASE_URL",
    "POSTGRES_URL",
    "POSTGRESQL_URL",
    "PGHOST",
    "PGPORT",
    "PGUSER",
    "PGPASSWORD",
    "PGDATABASE",
    "SUPABASE_URL",
    "SUPABASE_ANON_KEY",
    "SUPABASE_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "R2_ENDPOINT",
    "R2_ENDPOINT_URL",
    "R2_BUCKET",
    "R2_BUCKET_NAME",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)


def default_data_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "VisionGuard"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "VisionGuard"
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "visionguard"


def pick_loopback_port(preferred_port: int = 8080, allow_ephemeral: bool = True) -> int:
    """Bind strictly to 127.0.0.1 to find an available local TCP port."""
    for cand in ([int(preferred_port)] if preferred_port > 0 else []) + ([0] if allow_ephemeral else []):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", cand))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError(f"Unable to reserve a loopback port on 127.0.0.1 (preferred={preferred_port}).")


def build_engine_env(
    port: int,
    pair_code: Optional[str] = None,
    data_dir: Optional[Path] = None,
    accel_backend: str = "AUTO",
    pair_ttl_sec: int = 300,
) -> Dict[str, str]:
    """Build isolated, strictly loopback-locked environment variables with zero inherited cloud creds."""
    resolved_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    secret_pair = (pair_code or "").strip() or secrets.token_urlsafe(18)

    env = dict(os.environ)
    for k in INHERITED_CLOUD_ENV_KEYS:
        env.pop(k, None)

    env["VISIONGUARD_DEPLOY_MODE"] = "local_engine"
    env["VISIONGUARD_REQUIRE_AUTH"] = "true"
    env["VISIONGUARD_HOST"] = "127.0.0.1"
    env["VISIONGUARD_PORT"] = str(int(port))
    env["VISIONGUARD_ACCEL_BACKEND"] = (accel_backend or "AUTO").strip().upper()
    env["VISIONGUARD_LOCAL_PAIR_CODE"] = secret_pair
    env["VISIONGUARD_LOCAL_PAIR_TTL_SEC"] = str(max(30, int(pair_ttl_sec)))
    env["VISIONGUARD_DATA_DIR"] = str(resolved_dir)
    env["YOLO_AUTOINSTALL"] = "false"
    env["YOLO_OFFLINE"] = "true"
    env["ULTRALYTICS_OFFLINE"] = "true"
    if not (env.get("JWT_SECRET") or env.get("JWT_SECRET_KEY") or env.get("VISIONGUARD_JWT_SECRET")):
        env["JWT_SECRET"] = secrets.token_hex(32)
    return env


def build_pairing_url(frontend_url: str, port: int, pair_code: Optional[str] = None) -> str:
    """Build frontend URL using fragment identifier (#engine=...), never query parameters."""
    clean_base = (frontend_url or DEFAULT_VERCEL_FRONTEND_URL).strip().rstrip("/")
    params: Dict[str, str] = {"engine": f"http://127.0.0.1:{int(port)}"}
    if pair_code:
        params["pair"] = pair_code
    return f"{clean_base}/#{urllib.parse.urlencode(params)}"


def write_pairing_token_file(data_dir: Path, port: int, pair_code: str, ttl_sec: int) -> Path:
    """Persist ephemeral pairing code strictly in an owner-only local file instead of stdout or process args."""
    data_dir.mkdir(parents=True, exist_ok=True)
    token_file = data_dir / "pairing_token.json"
    payload = {
        "engine_url": f"http://127.0.0.1:{int(port)}",
        "pair_code": pair_code,
        "expires_at_epoch": int(time.time()) + max(30, int(ttl_sec)),
        "single_use": True,
    }
    token_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(token_file, 0o600)
    except Exception:
        pass
    return token_file


def run_launcher(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Launch VisionGuard AI Local GPU/CPU Engine")
    parser.add_argument("--port", type=int, default=8080, help="Preferred loopback port (default: 8080)")
    parser.add_argument("--no-ephemeral-fallback", action="store_true", help="Fail instead of picking a random port if busy")
    parser.add_argument("--accel", default="AUTO", choices=["AUTO", "CUDA", "INTEL_GPU", "CPU"], help="Hardware acceleration")
    parser.add_argument("--frontend-url", default=DEFAULT_VERCEL_FRONTEND_URL, help="Public Vercel UI URL")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--data-dir", default="", help="Override local app-data folder")
    parser.add_argument("--pair-ttl", type=int, default=300, help="Pairing code TTL seconds (default: 300)")
    args = parser.parse_args(argv)

    from scripts.verify_cloud_models import verify_all
    from src.accel_backend import configure_ultralytics_offline
    from src.hardware_manager import HardwareManager

    configure_ultralytics_offline(force_offline=True)
    rc_models = verify_all(download_uvh26=False, strict_core=True)
    if rc_models != 0:
        print(
            "[ERROR] Mandatory production models are missing or failed SHA-256 verification. "
            "Run scripts/verify_cloud_models.py or install model files under models/ before launching.",
            file=sys.stderr,
        )
        return 1

    hw = HardwareManager.detect_hardware(refresh=True)
    port = pick_loopback_port(args.port, allow_ephemeral=not args.no_ephemeral_fallback)
    data_dir = Path(args.data_dir) if args.data_dir else default_data_dir()
    env = build_engine_env(port=port, data_dir=data_dir, accel_backend=args.accel, pair_ttl_sec=args.pair_ttl)
    pair_code = env["VISIONGUARD_LOCAL_PAIR_CODE"]
    token_file = write_pairing_token_file(data_dir, port=port, pair_code=pair_code, ttl_sec=args.pair_ttl)

    # Open browser WITHOUT secrets in process arguments or command history (#engine=... only)
    browser_url = build_pairing_url(args.frontend_url, port, pair_code=None)

    print("============================================================")
    print(" VisionGuard AI — Local GPU Inference Engine")
    print("============================================================")
    print(f" Hardware Summary : {hw.get('summary')}")
    print(f" Loopback API     : http://127.0.0.1:{port}")
    print(f" Data Directory   : {data_dir}")
    print(f" Accel Request    : {args.accel} (Recommended: {hw.get('recommended_backend')})")
    print(f" Pairing File     : {token_file} (single-use, expires in {args.pair_ttl}s)")
    print(f" Frontend URL     : {browser_url}")
    print("============================================================")

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.server:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
    ]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    if not args.no_browser:
        try:
            webbrowser.open(browser_url)
        except Exception:
            pass

    def _handle_sig(_signum, _frame):
        if proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        return int(proc.wait())
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        return 0
    finally:
        token_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(run_launcher())
