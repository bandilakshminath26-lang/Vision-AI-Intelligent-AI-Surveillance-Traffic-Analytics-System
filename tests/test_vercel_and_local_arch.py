"""Validation suite for Vercel deployment config, FastAPI entrypoint, CORS/PNA, and local GPU readiness."""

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

    # Simulated CUDA host (no UnboundLocalError on ocr_dev) + simulated CPU-only host startup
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


def test_cors_private_network_access_and_health():
    from backend.server import app

    client = TestClient(app)
    preflight = client.options(
        "/api/health",
        headers={
            "Origin": "https://vision-ai-demo.vercel.app",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert preflight.status_code in (200, 204), preflight.text
    assert preflight.headers.get("access-control-allow-origin") == "*"
    assert preflight.headers.get("access-control-allow-private-network") == "true"

    res = client.get(
        "/api/health",
        headers={"Origin": "https://vision-ai-demo.vercel.app"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["service"] == "visionguard-local-backend"
    assert data["host_mode"] == "local"
    assert "hardware" in data


def test_frontend_dist_contains_local_backend_connector_ui():
    dist = ROOT / "frontend" / "dist" / "index.html"
    assert dist.exists(), "frontend/dist/index.html missing"
    bundle = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "frontend" / "dist" / "assets").glob("*.js"))
    assert "127.0.0.1:8080" in bundle
    assert "Actual Active Hardware Status" in bundle
    assert "INTEL_GPU (Default" in bundle


if __name__ == "__main__":
    for fn in (
        test_pyproject_and_vercel_configuration,
        test_fastapi_entrypoint_import_and_non_intel_safety,
        test_missing_model_clear_error_messages,
        test_cors_private_network_access_and_health,
        test_frontend_dist_contains_local_backend_connector_ui,
    ):
        fn()
        print(f"[PASS] {fn.__name__}")
