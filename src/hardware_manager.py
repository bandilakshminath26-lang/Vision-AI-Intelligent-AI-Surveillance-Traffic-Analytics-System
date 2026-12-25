"""Universal GPU, Accelerator, and Host Hardware Manager for Cloud & Local Deployments."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import psutil
import torch


class HardwareManager:
    """Detects CPU, RAM, NVIDIA CUDA, Intel OpenVINO, AMD ROCm/DirectML, and ONNX Runtime backends."""

    _lock = threading.Lock()
    _cached_info: Optional[Dict[str, Any]] = None
    _cached_at: float = 0.0

    @classmethod
    def _probe_nvidia_smi(cls) -> Optional[Dict[str, Any]]:
        if not shutil.which("nvidia-smi"):
            return None
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode != 0 or not res.stdout.strip():
                return None
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) < 5:
                return None
            return {
                "name": parts[0],
                "driver_version": parts[1],
                "vram_total_mb": float(parts[2]),
                "vram_used_mb": float(parts[3]),
                "gpu_util_pct": float(parts[4]),
            }
        except Exception:
            return None

    @classmethod
    def _probe_onnxruntime(cls) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "installed": False,
            "version": None,
            "providers": [],
            "cuda_provider": False,
            "dml_provider": False,
            "rocm_provider": False,
        }
        try:
            import onnxruntime as ort

            provs = list(ort.get_available_providers())
            info["installed"] = True
            info["version"] = str(getattr(ort, "__version__", "unknown"))
            info["providers"] = provs
            info["cuda_provider"] = "CUDAExecutionProvider" in provs or "TensorrtExecutionProvider" in provs
            info["dml_provider"] = "DmlExecutionProvider" in provs
            info["rocm_provider"] = "ROCMExecutionProvider" in provs
        except Exception:
            pass
        return info

    @classmethod
    def get_gpu_memory_stats(cls) -> Dict[str, Any]:
        """Return live GPU memory telemetry when CUDA or nvidia-smi is available."""
        stats: Dict[str, Any] = {
            "cuda_available": bool(torch.cuda.is_available()),
            "vram_total_mb": None,
            "vram_allocated_mb": None,
            "vram_reserved_mb": None,
            "vram_used_mb": None,
            "gpu_util_pct": None,
        }
        if torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(0)
                stats["vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
                stats["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
                stats["vram_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1)
            except Exception:
                pass
        smi = cls._probe_nvidia_smi()
        if smi:
            stats["vram_total_mb"] = stats["vram_total_mb"] or smi["vram_total_mb"]
            stats["vram_used_mb"] = smi["vram_used_mb"]
            stats["gpu_util_pct"] = smi["gpu_util_pct"]
        return stats

    @classmethod
    def detect_hardware(cls, refresh: bool = False) -> Dict[str, Any]:
        """Collect structured host OS, RAM, CPU, GPU, driver, and runtime capability telemetry."""
        with cls._lock:
            now = time.perf_counter()
            if not refresh and cls._cached_info is not None and (now - cls._cached_at) < 30.0:
                return dict(cls._cached_info)

            from .accel_backend import probe_openvino_devices

            ov_info = probe_openvino_devices()
            ort_info = cls._probe_onnxruntime()
            smi = cls._probe_nvidia_smi()

            cuda_ok = bool(torch.cuda.is_available())
            hip_version = getattr(torch.version, "hip", None)
            rocm_ok = bool(hip_version and cuda_ok)
            nvidia_cuda_ok = bool(cuda_ok and not rocm_ok)
            cuda_device_name: Optional[str] = None
            cuda_vram_gb: Optional[float] = None
            if cuda_ok:
                try:
                    cuda_device_name = str(torch.cuda.get_device_name(0))
                    cuda_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
                except Exception:
                    cuda_device_name = smi["name"] if smi else "CUDA GPU"

            gpus: List[Dict[str, Any]] = []
            if nvidia_cuda_ok:
                gpus.append({
                    "vendor": "NVIDIA",
                    "name": cuda_device_name or "NVIDIA CUDA GPU",
                    "backend": "CUDA",
                    "vram_gb": cuda_vram_gb,
                    "driver_version": smi["driver_version"] if smi else None,
                    "cuda_version": getattr(torch.version, "cuda", None),
                })
            if rocm_ok:
                gpus.append({
                    "vendor": "AMD",
                    "name": cuda_device_name or "AMD ROCm GPU",
                    "backend": "AMD_ROCM",
                    "vram_gb": cuda_vram_gb,
                    "rocm_version": str(hip_version),
                })
            elif ort_info["dml_provider"]:
                gpus.append({
                    "vendor": "DirectML",
                    "name": "DirectML GPU Adapter",
                    "backend": "AMD_DIRECTML",
                    "vram_gb": None,
                })
            if ov_info.get("intel_gpu_available"):
                gpus.append({
                    "vendor": "Intel",
                    "name": ov_info.get("intel_gpu_name") or "Intel GPU",
                    "backend": "INTEL_GPU",
                    "openvino_arch": ov_info.get("intel_gpu_arch"),
                    "eu_count": ov_info.get("intel_gpu_eu_count"),
                })

            if nvidia_cuda_ok:
                recommended = "CUDA"
                summary = f"NVIDIA CUDA ({cuda_device_name})"
            elif ov_info.get("intel_gpu_available"):
                recommended = "INTEL_GPU"
                summary = f"Intel OpenVINO ({ov_info.get('intel_gpu_name')})"
            elif rocm_ok:
                recommended = "AMD_ROCM"
                summary = f"AMD ROCm ({cuda_device_name})"
            else:
                recommended = "CPU"
                summary = f"CPU ({platform.processor() or platform.machine()}, {os.cpu_count() or 1} cores)"

            vm = psutil.virtual_memory()
            info: Dict[str, Any] = {
                "os": platform.system(),
                "os_release": platform.release(),
                "arch": platform.machine(),
                "python_version": platform.python_version(),
                "cpu_model": platform.processor() or platform.machine(),
                "cpu_cores_logical": int(os.cpu_count() or 1),
                "ram_total_gb": round(vm.total / (1024 ** 3), 2),
                "ram_available_gb": round(vm.available / (1024 ** 3), 2),
                "torch_version": str(torch.__version__),
                "cuda_available": nvidia_cuda_ok,
                "cuda_version": getattr(torch.version, "cuda", None),
                "cuda_device_name": cuda_device_name,
                "cuda_vram_gb": cuda_vram_gb,
                "rocm_available": rocm_ok,
                "rocm_version": str(hip_version) if hip_version else None,
                "intel_gpu_available": bool(ov_info.get("intel_gpu_available")),
                "intel_gpu_name": ov_info.get("intel_gpu_name"),
                "openvino_installed": bool(ov_info.get("openvino_installed")),
                "openvino_version": ov_info.get("openvino_version"),
                "openvino_devices": list(ov_info.get("available_devices") or []),
                "onnxruntime": ort_info,
                "gpus": gpus,
                "recommended_backend": recommended,
                "summary": summary,
            }
            cls._cached_info = info
            cls._cached_at = now
            return dict(info)
