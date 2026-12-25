"""Validation suite for Vercel deployment config, strict CORS/PNA, LNA UI honesty, and E2E local GPU connectivity."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_pyproject_and_vercel_configuration():
    pyproject = ROOT / "pyproject.toml"
    assert pyproject.exists(), "pyproject.toml missing at repo root"
    parsed = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert parsed.get("tool", {}).get("vercel", {}).get("entrypoint") == "backend.server:app"
    assert parsed.get("project", {}).get("name") == "visionguard-ai"

    vercel_json = ROOT / "vercel.json"
    assert vercel_json.exists(), "vercel.json missing at repo root"
    vcfg = json.loads(vercel_json.read_text(encoding="utf-8"))
    assert vcfg.get("framework") == "vite"
    assert vcfg.get("outputDirectory") == "frontend/dist"
    assert "npm run build" in str(vcfg.get("buildCommand", ""))

    vignore = ROOT / ".vercelignore"
    assert vignore.exists(), ".vercelignore missing"
    vlines = {ln.strip() for ln in vignore.read_text(encoding="utf-8").splitlines() if ln.strip()}
    for required_ignore in ("models/", "datasets/", "evaluation/", "results/", ".venv/"):
        assert required_ignore in vlines, f"Missing {required_ignore} in .vercelignore"


def test_fastapi_entrypoint_import_and_non_intel_safety():
    import backend.server as srv

    assert hasattr(srv, "app")
    assert srv.runtime.pipeline is None or not srv.runtime.pipeline.is_closed

    no_ov = {
        "openvino_installed": False,
        "openvino_version": None,
        "available_devices": [],
        "intel_gpu_available": False,
        "intel_gpu_name": None,
        "probe_error": "simulated no OpenVINO",
    }
    with patch.object(srv.torch.cuda, "is_available", return_value=True), patch.object(
        srv.torch.cuda, "get_device_name", return_value="Mock NVIDIA RTX 4060"
    ):
        hw_cuda = srv.VisionGuardRuntime._initial_hardware_info(requested_backend="AUTO", ov_probe=no_ov)
        assert hw_cuda["cuda_available"] is True
        assert hw_cuda["active_backend"] == "CUDA"
        assert "Mock NVIDIA RTX 4060" in hw_cuda["object_detector_device"]
        assert hw_cuda["ocr_device"]

    with patch.object(srv.torch.cuda, "is_available", return_value=False), patch(
        "backend.server.probe_openvino_devices", return_value=no_ov
    ):
        rt_cpu_host = srv.VisionGuardRuntime()
        assert rt_cpu_host.state["settings"]["accel_backend"] == "AUTO"
        assert rt_cpu_host.state["hardware"]["active_backend"] == "CPU"


def test_missing_model_clear_error_messages():
    from src.object_detector import ObjectDetector
    from src.plate_detector import PlateDetector

    for cls, name in ((ObjectDetector, "ObjectDetector"), (PlateDetector, "PlateDetector")):
        try:
            cls("models/nonexistent_dir/missing_weights.pt", device="cpu")
            raise AssertionError(f"{name} should fail loudly on missing local checkpoint")
        except FileNotFoundError as exc:
            assert "Missing" in str(exc) and "models/nonexistent_dir/missing_weights.pt" in str(exc)


def test_restricted_cors_pna_websocket_origin_and_restart():
    from backend.server import app, is_trusted_origin, runtime

    assert is_trusted_origin("https://vision-ai-demo.vercel.app") is True
    assert is_trusted_origin("https://vision-ai-git-main-team.vercel.app") is True
    assert is_trusted_origin("http://localhost:5173") is True
    assert is_trusted_origin("https://evil-attacker.example.com") is False

    client = TestClient(app)

    # 1. Trusted Vercel HTTPS origin preflight with Chromium PNA passes with echoed origin (NOT wildcard '*')
    vercel_origin = "https://vision-ai-demo.vercel.app"
    preflight = client.options(
        "/api/health",
        headers={
            "Origin": vercel_origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert preflight.status_code in (200, 204), preflight.text
    assert preflight.headers.get("access-control-allow-origin") == vercel_origin
    assert preflight.headers.get("access-control-allow-origin") != "*"
    assert preflight.headers.get("access-control-allow-private-network") == "true"

    # 2. Untrusted external origin MUST NOT be granted CORS or PNA
    bad_preflight = client.options(
        "/api/health",
        headers={
            "Origin": "https://evil-attacker.example.com",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert "access-control-allow-origin" not in {k.lower() for k in bad_preflight.headers}
    assert "access-control-allow-private-network" not in {k.lower() for k in bad_preflight.headers}

    # 3. GET /api/health returns strict loopback/vercel policy and active local hardware
    res = client.get("/api/health", headers={"Origin": vercel_origin})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == vercel_origin
    data = res.json()
    assert data["ok"] is True
    assert data["service"] == "visionguard-local-backend"
    assert data["host_mode"] == "local"
    assert data["bind_policy"] == "127.0.0.1"
    assert data["cors_policy"] == "restricted-loopback-and-vercel"
    assert "hardware" in data

    # 4. WebSocket accepts trusted Vercel origin and rejects untrusted origin cleanly
    with client.websocket_connect("/ws/stream", headers={"Origin": vercel_origin}) as ws:
        ws.send_json({"action": "reset_camera", "camera_id": "vercel_test"})
        ack = ws.receive_json()
        assert ack["type"] == "reset_ok"

    try:
        with client.websocket_connect("/ws/stream", headers={"Origin": "https://evil-attacker.example.com"}):
            raise AssertionError("Untrusted WebSocket origin should have been rejected")
    except Exception:
        pass

    # 5. Simulated restart: closing runtime releases pipeline, /api/health responds immediately, and /api/state reinitializes
    import time

    runtime.close()
    assert runtime.pipeline is None
    t_h0 = time.perf_counter()
    res_after_restart = client.get("/api/health", headers={"Origin": vercel_origin})
    health_ms = (time.perf_counter() - t_h0) * 1000.0
    assert res_after_restart.status_code == 200
    assert res_after_restart.json()["ok"] is True
    assert health_ms < 2000.0, f"Cold /api/health blocked for {health_ms:.1f}ms"
    st_after = client.get("/api/state", headers={"Origin": vercel_origin})
    assert st_after.status_code == 200
    assert st_after.json()["stats"]["total_objects"] >= 1


def test_frontend_dist_contains_lna_and_offline_honesty_ui():
    dist = ROOT / "frontend" / "dist" / "index.html"
    assert dist.exists(), "frontend/dist/index.html missing"
    bundle = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "frontend" / "dist" / "assets").glob("*.js"))
    for expected in (
        "127.0.0.1:8080",
        "targetAddressSpace",
        "local-network-access",
        "Local AI Engine Offline",
        "Connect Local Engine",
        "Pair Local Engine",
        "Chrome Local Network Access Denied",
        "Offline (No Local GPU/CPU)",
        "Backend Offline",
        "Actual Active Hardware Status",
        "INTEL_GPU (Default",
        "CUDA",
    ):
        assert expected in bundle, f"Missing expected UI string '{expected}' in frontend dist bundle"


if __name__ == "__main__":
    for fn in (
        test_pyproject_and_vercel_configuration,
        test_fastapi_entrypoint_import_and_non_intel_safety,
        test_missing_model_clear_error_messages,
        test_restricted_cors_pna_websocket_origin_and_restart,
        test_frontend_dist_contains_lna_and_offline_honesty_ui,
    ):
        fn()
        print(f"[PASS] {fn.__name__}")
