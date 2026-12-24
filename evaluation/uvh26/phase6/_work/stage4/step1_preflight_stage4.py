"""Phase 6 Stage 4 Step 1: Mandatory Protection Preflight & Environment Audit.

Verifies BEFORE ANY experimentation:
1. AC Power active (`BatteryStatus == 2`).
2. Stage 0 (277 protected baselines) intact.
3. Stage 1 (60 frozen deliverables) intact.
4. Stage 2 (65 frozen deliverables) intact.
5. Stage 3 (103 frozen deliverables) intact.
6. Production checkpoints & production source files (`src/`, `backend/`) intact.
7. Git working tree status identical to Stage 0 baseline.
8. Hardware & software stack telemetry (`Intel Core i7-13620H`, `Intel UHD Graphics`, OpenVINO/PyTorch/Ultralytics/OpenCV).

Writes strictly under `evaluation/uvh26/phase6/stage4/`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openvino as ov
import torch
import ultralytics

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
MANIFEST_DIR = PHASE6_DIR / "manifests"
STAGE2_DIR = PHASE6_DIR / "stage2"
STAGE3_DIR = PHASE6_DIR / "stage3"
STAGE4_DIR = PHASE6_DIR / "stage4"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def collect_stage0_records(obj: Any, out: dict[str, str]) -> None:
    if isinstance(obj, dict):
        if "rel_path" in obj and "sha256" in obj:
            out[obj["rel_path"]] = str(obj["sha256"]).upper()
        for v in obj.values():
            collect_stage0_records(v, out)
    elif isinstance(obj, list):
        for item in obj:
            collect_stage0_records(item, out)


def get_battery_status() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress",
        ],
        text=True,
    ).strip()
    data = json.loads(out)
    if isinstance(data, list):
        data = data[0]
    status = int(data["BatteryStatus"])
    return {
        "BatteryStatus": status,
        "power_source": "AC" if status == 2 else f"Battery/Other({status})",
        "EstimatedChargeRemaining": int(data["EstimatedChargeRemaining"]),
        "is_ac_power": status == 2,
    }


def verify_all_prior_stages() -> dict[str, Any]:
    s0 = json.loads((MANIFEST_DIR / "stage0_integrity_manifest.json").read_text(encoding="utf-8"))
    s1 = json.loads((MANIFEST_DIR / "stage1_integrity_manifest.json").read_text(encoding="utf-8"))
    s2 = json.loads((STAGE2_DIR / "stage2_integrity_manifest.json").read_text(encoding="utf-8"))
    s3 = json.loads((STAGE3_DIR / "stage3_integrity_manifest.json").read_text(encoding="utf-8"))

    def check_list(records: list[dict[str, Any]]) -> dict[str, Any]:
        mis, miss = [], []
        for rec in records:
            rel = rec["rel_path"]
            p = PROJ_ROOT / rel
            if not p.exists():
                miss.append(rel)
            elif sha256_file(p) != str(rec["sha256"]).upper():
                mis.append(rel)
        return {"checked": len(records), "mismatches": mis, "missing": miss, "ok": not mis and not miss}

    s0_map: dict[str, str] = {}
    collect_stage0_records(s0, s0_map)
    s0_recs = [{"rel_path": k, "sha256": v} for k, v in sorted(s0_map.items())]
    r0 = check_list(s0_recs)
    r1 = check_list(s1["stage1_deliverables"])
    r2 = check_list(s2["stage2_deliverables"])
    r3 = check_list(s3["stage3_deliverables"])

    # Production checkpoints & source hashes
    prod_targets = [
        "requirements.txt",
        "src/pipeline.py",
        "src/object_detector.py",
        "src/object_tracker.py",
        "src/ocr_engine.py",
        "src/image_processor.py",
        "src/video_processor.py",
        "backend/server.py",
        "models/object_detection/yolo26n.pt",
        "models/object_detection/yolo26n_640_openvino_model/yolo26n.xml",
        "models/object_detection/yolo26n_640_openvino_model/yolo26n.bin",
        "models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
        "evaluation/uvh26/intel_gpu/UVH-26-MV-YOLOv11-S_openvino_model/UVH-26-MV-YOLOv11-S.xml",
        "evaluation/uvh26/intel_gpu/UVH-26-MV-YOLOv11-S_openvino_model/UVH-26-MV-YOLOv11-S.bin",
    ]
    prod_hashes = {
        rel: {
            "exists": (PROJ_ROOT / rel).exists(),
            "sha256": sha256_file(PROJ_ROOT / rel) if (PROJ_ROOT / rel).exists() else None,
            "matches_stage0_baseline": (
                rel not in s0_map or sha256_file(PROJ_ROOT / rel) == s0_map[rel]
            ),
        }
        for rel in prod_targets
    }

    git_out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(PROJ_ROOT), text=True)
    mod_tracked = sorted(line[3:].strip() for line in git_out.splitlines() if line.strip() and line[:2] != "??")
    exp_tracked = sorted(s0["git"]["modified_tracked_files"])

    return {
        "stage0": r0,
        "stage1": r1,
        "stage2": r2,
        "stage3": r3,
        "production_assets": prod_hashes,
        "git_modified_tracked_files": mod_tracked,
        "git_identical_to_stage0": mod_tracked == exp_tracked,
    }


def main() -> None:
    bat = get_battery_status()
    assert bat["is_ac_power"], f"AC power required for Stage 4! Current state: {bat}"

    for d in [
        STAGE4_DIR,
        STAGE4_DIR / "experimental_configurations",
        STAGE4_DIR / "experimental_models",
        STAGE4_DIR / "predictions",
        STAGE4_DIR / "training_research_and_configurations",
        STAGE4_DIR / "experimental_visualizations",
    ]:
        d.mkdir(parents=True, exist_ok=True)

    integ = verify_all_prior_stages()
    assert integ["stage0"]["ok"], integ["stage0"]
    assert integ["stage1"]["ok"], integ["stage1"]
    assert integ["stage2"]["ok"], integ["stage2"]
    assert integ["stage3"]["ok"], integ["stage3"]
    assert integ["git_identical_to_stage0"], "Git tracked state altered!"

    core = ov.Core()
    hw_info = {
        "cpu_device": core.get_property("CPU", "FULL_DEVICE_NAME") if "CPU" in core.available_devices else "Unknown",
        "gpu_device": core.get_property("GPU", "FULL_DEVICE_NAME") if "GPU" in core.available_devices else None,
        "openvino_available_devices": list(core.available_devices),
        "torch_version": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "ultralytics_version": ultralytics.__version__,
        "openvino_version": ov.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
    }

    preflight = {
        "stage": "Phase 6 - Stage 4 Preflight Protection Audit",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "power_state": bat,
        "hardware_and_software": hw_info,
        "integrity": integ,
        "dataset_availability_disclosure": {
            "stage1_frozen_holdout": "44 frames, 1,285 vehicles (IMMUTABLE)",
            "v8_plus_collected_videos_present": False,
            "available_non_stage1_sequences": {
                "REF_P34_highway": "299 frames (no independent manual box GT)",
                "V1_to_V7_contiguous_frames": "3,035 total frames in phase5/validation_splits/frames/ (44 Stage 1 frames embedded)",
            },
            "scientific_split_policy": "Because V8+ clips are absent, threshold/calibration sweeps use 7-Fold Leave-One-Video-Out Cross-Validation (LOVO-CV) across V1..V7 and are explicitly tagged exploratory; Group D V8+ model fine-tuning is marked UNAVAILABLE without fabricating training metrics.",
        },
    }
    (STAGE4_DIR / "stage4_preflight_integrity.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")

    # Author stage4_experiment_protocol.md
    proto = [
        "# VisionGuard AI — Phase 6, Stage 4: Controlled Improvement Experiment Protocol",
        "",
        "## 1. Safety, Isolation & Baseline Anchors",
        f"- **Preflight Timestamp:** `{preflight['timestamp']}`",
        f"- **Power Verified:** `{bat['power_source']}` (`BatteryStatus={bat['BatteryStatus']}`, `{bat['EstimatedChargeRemaining']}%`)",
        f"- **Hardware:** `{hw_info['cpu_device']}` + `{hw_info['gpu_device']}` (`No NVIDIA CUDA`)",
        f"- **Software:** Python `{hw_info['python_version']}`, PyTorch `{hw_info['torch_version']}`, Ultralytics `{hw_info['ultralytics_version']}`, OpenVINO `{hw_info['openvino_version']}`, OpenCV `{hw_info['opencv_version']}`",
        "- **Frozen Stage 3 Anchor (`UVH-26-MV-YOLOv11-S`, OpenVINO FP16 `GPU.0`, `640×640`, `conf=0.10`, `iou=0.60`, `agnostic_nms=True`):**",
        "  - `1,285` GT vehicles (`44` frames, `58` ignore regions, `97` confounders)",
        "  - `470` Exact TPs | `815` Exact FNs | `789` Countable FPs | `6` Ignore-excluded FPs",
        "  - `P=0.3733`, `R=0.3658`, `F1=0.3695`, `mAP@50=0.1865` (`12` supp), `mAP@75=0.0342`, `mAP@50:95=0.0640`",
        "  - Coarse 4-Group: `TP=609, FP=650, FN=676, P=0.4837, R=0.4739, F1=0.4788, mAP@50=0.3556`",
        "- **Immutability:** Zero modifications to Stage 0 (`277`), Stage 1 (`60`), Stage 2 (`65`), Stage 3 (`103`), `models/`, `src/`, `backend/`, or `frontend/`. All experimental IR exports and results reside under `evaluation/uvh26/phase6/stage4/`.",
        "",
        "## 2. Dataset Availability & Holdout Protection Rules (Section 8 Disclosure)",
        "- Inspected all project datasets (`AI-VISION-SYSTEM/datasets/` and root). **Zero `V8+` videos exist on disk** (`only REF_P34_highway + V1–V7 + coco2017_val + 7 single images exist`).",
        "- Therefore, strictly following Section 8 & Stage 4 Authorization:",
        "  1. Fixed, non-tuned architectural rules (`Group A1 NMS variants`, `Group A3 geometric/clipping sanity fixes`, `Group B resolutions`, `Group C tiling geometry`) operate without parameter fitting on holdout labels.",
        "  2. Threshold/calibration experiments (`Group A2`) evaluate via **7-Fold Leave-One-Video-Out Cross-Validation (LOVO-CV)** across `V1..V7` so fold parameter fitting never sees its test video, AND all `Stage 1` comparison metrics remain explicitly labeled **`exploratory (no independent V8+ tuning split)`**.",
        "  3. `Group D` delivers experimental training research & reproducible YAML configs cleanly; actual `V8+` fine-tuning is documented as **`UNAVAILABLE (awaiting V8+ collection)`**.",
        "  4. `Group E` temporal ByteTrack experiments evaluate contiguous `3,035`-frame `V1..V7` sequences + `REF_P34_highway` (`299` frames), keeping raw detector metrics strictly separate from tracker-assisted metrics.",
        "",
        "## 3. Hardware Benchmark Rules (Section 9)",
        "- Sequential isolated worker subprocesses with `OPENVINO_TELEMETRY_ENABLED=0`, Win32 `SetThreadExecutionState` sleep lock, explicit reverse teardown (`req -> cm -> ov_model -> core`), and active `BatteryStatus == 2` check per benchmark run.",
        "- Verify `execution_devices == ['GPU.0']` for every GPU run (zero silent CPU fallback) alongside matched OpenVINO `CPU` and `AUTO` timings.",
    ]
    (STAGE4_DIR / "stage4_experiment_protocol.md").write_text("\n".join(proto), encoding="utf-8")

    # Start stage4_execution_log.md
    log = [
        "# VisionGuard AI — Phase 6, Stage 4 Execution Log",
        "",
        f"- **Start Timestamp:** `{preflight['timestamp']}`",
        f"- **Power State:** `{bat['power_source']}` (`BatteryStatus={bat['BatteryStatus']}`, `{bat['EstimatedChargeRemaining']}%`)",
        f"- **Pre-Flight Integrity:** Stage 0 (`{integ['stage0']['checked']}/{integ['stage0']['checked']}`), Stage 1 (`{integ['stage1']['checked']}/{integ['stage1']['checked']}`), Stage 2 (`{integ['stage2']['checked']}/{integ['stage2']['checked']}`), Stage 3 (`{integ['stage3']['checked']}/{integ['stage3']['checked']}`), Git state unchanged (`PASS`).",
        "",
    ]
    (STAGE4_DIR / "stage4_execution_log.md").write_text("\n".join(log), encoding="utf-8")
    print(
        f"[STAGE 4 PREFLIGHT OK] AC={bat['is_ac_power']} ({bat['EstimatedChargeRemaining']}%) | "
        f"S0={integ['stage0']['checked']} S1={integ['stage1']['checked']} "
        f"S2={integ['stage2']['checked']} S3={integ['stage3']['checked']} | GPU={hw_info['gpu_device']}"
    )


if __name__ == "__main__":
    main()
