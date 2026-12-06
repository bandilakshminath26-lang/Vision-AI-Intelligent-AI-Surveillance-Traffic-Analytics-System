"""Runtime OpenVINO / Intel iGPU availability probe, validation, and observable CPU fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


VALID_ACCEL_BACKENDS = {"CPU", "INTEL_GPU", "AUTO"}


def normalize_accel_backend(value: Optional[str]) -> str:
    """Normalize accelerator backend selection; defaults to 'INTEL_GPU'."""
    if value is None or not str(value).strip():
        return "INTEL_GPU"
    norm = str(value).strip().upper()
    if norm not in VALID_ACCEL_BACKENDS:
        raise ValueError(f"Unsupported accel_backend '{value}'. Valid options: {sorted(VALID_ACCEL_BACKENDS)}")
    return norm


def probe_openvino_devices() -> Dict[str, Any]:
    """Inspect OpenVINO runtime and Intel GPU availability without mutating application state."""
    info: Dict[str, Any] = {
        "openvino_installed": False,
        "openvino_version": None,
        "available_devices": [],
        "intel_gpu_available": False,
        "intel_gpu_name": None,
        "intel_gpu_arch": None,
        "intel_gpu_eu_count": None,
        "probe_error": None,
    }
    try:
        import openvino as ov

        info["openvino_installed"] = True
        info["openvino_version"] = str(ov.__version__)
        core = ov.Core()
        devs = list(core.available_devices)
        info["available_devices"] = devs
        gpu_devs = [d for d in devs if d == "GPU" or d.startswith("GPU.")]
        if gpu_devs:
            gdev = gpu_devs[0]
            info["intel_gpu_available"] = True
            try:
                info["intel_gpu_name"] = str(core.get_property(gdev, "FULL_DEVICE_NAME"))
            except Exception:
                info["intel_gpu_name"] = "Intel GPU"
            try:
                info["intel_gpu_arch"] = str(core.get_property(gdev, "DEVICE_ARCHITECTURE"))
            except Exception:
                pass
            try:
                info["intel_gpu_eu_count"] = int(core.get_property(gdev, "GPU_EXECUTION_UNITS_COUNT"))
            except Exception:
                pass
    except Exception as exc:
        info["probe_error"] = str(exc)
    return info


def find_openvino_ir_companion(model_path: Union[str, Path], imgsz: int) -> Optional[Path]:
    """Return an existing pre-exported OpenVINO IR directory for a weights file, without exporting duplicates."""
    p = Path(model_path)
    if p.is_dir() and "openvino_model" in p.name.lower() and any(p.glob("*.xml")):
        return p
    if p.suffix.lower() != ".pt":
        return None
    cand_sized = p.parent / f"{p.stem}_{int(imgsz)}_openvino_model"
    if cand_sized.is_dir() and any(cand_sized.glob("*.xml")):
        return cand_sized
    cand_plain = p.parent / f"{p.stem}_openvino_model"
    if cand_plain.is_dir() and any(cand_plain.glob("*.xml")):
        return cand_plain
    return None


def resolve_component_accel(
    requested_backend: str,
    model_path: Union[str, Path],
    imgsz: int,
    component_name: str,
    probe_info: Optional[Dict[str, Any]] = None,
    strict_require_ir: bool = True,
) -> Dict[str, Any]:
    """Validate and resolve device + OpenVINO IR path for one detector component.

    Never silently selects CPU while claiming GPU. In 'INTEL_GPU' mode, raises RuntimeError when
    the Intel GPU device or a compatible OpenVINO IR artifact (when strict_require_ir=True) is missing.
    """
    req = normalize_accel_backend(requested_backend)
    probe = probe_info if probe_info is not None else probe_openvino_devices()
    orig_path = str(model_path)

    if req == "CPU":
        return {
            "requested_backend": "CPU",
            "active_backend": "CPU",
            "target_device": "auto",
            "resolved_model_path": orig_path,
            "fallback_used": False,
            "fallback_reason": None,
        }

    ir_dir = find_openvino_ir_companion(model_path, imgsz=imgsz)
    gpu_ok = bool(probe.get("intel_gpu_available"))

    if not gpu_ok:
        msg = f"Intel GPU requested for {component_name}, but OpenVINO GPU device is unavailable (devices={probe.get('available_devices')}, err={probe.get('probe_error')})."
        if req == "INTEL_GPU":
            raise RuntimeError(msg)
        return {
            "requested_backend": req,
            "active_backend": "CPU",
            "target_device": "cpu",
            "resolved_model_path": orig_path,
            "fallback_used": True,
            "fallback_reason": msg,
        }

    if ir_dir is None:
        msg = (
            f"No pre-exported OpenVINO IR directory found for {component_name} "
            f"('{Path(orig_path).name}' @ {imgsz}px)."
        )
        if req == "INTEL_GPU" and strict_require_ir:
            raise RuntimeError(msg + " Keep production defaults or choose a preset with OpenVINO IR (yolo26n 416/640).")
        return {
            "requested_backend": req,
            "active_backend": "CPU",
            "target_device": "cpu",
            "resolved_model_path": orig_path,
            "fallback_used": True,
            "fallback_reason": msg + " Running component on CPU.",
        }

    return {
        "requested_backend": req,
        "active_backend": "INTEL_GPU",
        "target_device": "xpu",
        "resolved_model_path": str(ir_dir),
        "fallback_used": False,
        "fallback_reason": None,
    }


def inspect_detector_execution_device(detector) -> Tuple[str, List[str], bool]:
    """Inspect the actual compiled execution device after warmup.

    Returns (human_device_label, raw_exec_devices, is_running_on_gpu).
    """
    pred = getattr(getattr(detector, "model", None), "predictor", None)
    backend = getattr(pred, "model", None) if pred is not None else None
    ov_compiled = getattr(backend, "ov_compiled_model", None) if backend is not None else None
    if ov_compiled is not None:
        try:
            devs = [str(d) for d in np.atleast_1d(ov_compiled.get_property("EXECUTION_DEVICES"))]
        except Exception:
            devs = ["UNKNOWN"]
        on_gpu = any(d.upper().startswith("GPU") for d in devs)
        prec = ""
        try:
            p_hint = str(ov_compiled.get_property("INFERENCE_PRECISION_HINT"))
            if "float16" in p_hint:
                prec = " FP16"
            elif "float32" in p_hint:
                prec = " FP32"
        except Exception:
            pass
        label = f"OpenVINO {','.join(devs)}{prec}"
        return label, devs, on_gpu

    dev_str = str(getattr(detector, "device", "cpu")).upper()
    return f"PyTorch {dev_str}", [dev_str], False
