"""Stage 0 Read-Only Baseline Inspection & Integrity Manifest Generator for Phase 6.

Inspects production source code, model checkpoints, OpenVINO IR exports, configs,
datasets, Phase 1-5 and Audit artifacts, Git state, hardware/OpenVINO status, and
Python environments without modifying any existing file or artifact.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import openvino as ov
import psutil
import torch
import ultralytics


ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
PHASE6_DIR = ROOT / "evaluation" / "uvh26" / "phase6"
MANIFESTS_DIR = PHASE6_DIR / "manifests"
REPORTS_DIR = PHASE6_DIR / "reports"

SUBDIRS = [
    "baseline",
    "annotations",
    "detection",
    "tracking",
    "gpu_benchmarks",
    "environmental_validation",
    "reports",
    "manifests",
]


def sha256_file(path: Path) -> str:
    """Compute uppercase hex SHA-256 digest of a regular file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def file_record(path: Path) -> Dict[str, Any]:
    """Return existence, byte size, mtime, and SHA-256 metadata for a path."""
    if not path.exists() or not path.is_file():
        return {"exists": False, "path": str(path)}
    st = path.stat()
    return {
        "exists": True,
        "rel_path": os.path.relpath(str(path), str(ROOT)).replace("\\", "/"),
        "size_bytes": int(st.st_size),
        "last_modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
        "sha256": sha256_file(path),
    }


def probe_env_packages(python_exe: Path) -> Dict[str, Any]:
    """Inspect installed packages in an external Python executable via subprocess."""
    if not python_exe.exists():
        return {"exists": False, "executable": str(python_exe)}
    code = (
        "import importlib.metadata, json, sys; "
        "pkgs=['torch','torchvision','ultralytics','openvino','opencv-python','numpy',"
        "'scipy','lapx','lap','motmetrics','scikit-learn','pandas','pyyaml','psutil',"
        "'pycocotools','supervision','trackeval','onnxruntime','rapidocr-onnxruntime']; "
        "out={}; "
        "\nfor p in pkgs:\n"
        "  try: out[p]=importlib.metadata.version(p)\n"
        "  except Exception: out[p]=None\n"
        "print(json.dumps({'executable': sys.executable, 'python': sys.version.split()[0], 'packages': out}))"
    )
    out = subprocess.check_output([str(python_exe), "-c", code], text=True, timeout=30)
    return {"exists": True, **json.loads(out)}


def get_git_info() -> Dict[str, Any]:
    """Record current Git HEAD, branch status, recent commits, and dirty summary."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    status_lines = subprocess.check_output(["git", "status", "-s", "-b"], cwd=str(ROOT), text=True).splitlines()
    log_lines = subprocess.check_output(["git", "log", "-n", "5", "--oneline"], cwd=str(ROOT), text=True).splitlines()
    modified = [ln[3:] for ln in status_lines if ln.startswith(" M ") or ln.startswith("M  ")]
    untracked = [ln[3:] for ln in status_lines if ln.startswith("?? ")]
    return {
        "git_available": True,
        "head_commit": head,
        "branch_line": status_lines[0] if status_lines else "",
        "modified_tracked_files": modified,
        "untracked_entries_count": len(untracked),
        "untracked_entries": untracked,
        "recent_commits": log_lines,
    }


def probe_hardware_and_ov() -> Dict[str, Any]:
    """Query AC power, WMI hardware, RAM, disk, and OpenVINO runtime devices."""
    ps_cmd = (
        "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,CurrentClockSpeed,MaxClockSpeed | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json"
    )
    raw = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True, timeout=30)
    parts = [p.strip() for p in raw.split("---")]
    bat = json.loads(parts[0]) if parts[0] else {}
    cpu = json.loads(parts[1]) if len(parts) > 1 and parts[1] else {}
    gpu = json.loads(parts[2]) if len(parts) > 2 and parts[2] else {}

    core = ov.Core()
    devs = list(core.available_devices)
    gpu_props = {}
    for d in devs:
        if d == "GPU" or d.startswith("GPU."):
            props = {}
            for k in ["FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "GPU_EXECUTION_UNITS_COUNT"]:
                try:
                    val = core.get_property(d, k)
                    props[k] = int(val) if k == "GPU_EXECUTION_UNITS_COUNT" else str(val)
                except Exception as exc:
                    props[k] = f"ERR:{exc}"
            gpu_props[d] = props

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(str(ROOT))
    res = {
        "os": platform.platform(),
        "wmi_battery": bat,
        "wmi_cpu": cpu,
        "wmi_gpu": gpu,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "openvino_version": ov.__version__,
        "openvino_devices": devs,
        "openvino_gpu_properties": gpu_props,
    }
    del core
    import gc
    gc.collect()
    return res


def collect_videos_and_images() -> Dict[str, Any]:
    """Hash all source videos & uploaded images and measure frame brightness safely."""
    videos_out = []
    vpaths = sorted(
        list((ROOT / "datasets" / "uploaded_media" / "videos").glob("*"))
        + list((ROOT / "datasets" / "sample_videos").glob("*"))
    )
    phase5_manifest_p = (
        ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "phase5_dataset_manifest.json"
    )
    sha_to_bmp_dir: Dict[str, Path] = {}
    if phase5_manifest_p.exists():
        pm = json.loads(phase5_manifest_p.read_text(encoding="utf-8"))
        for v in pm.get("videos", []):
            if v.get("frames_dir") and Path(v["frames_dir"]).exists():
                sha_to_bmp_dir[v["sha256"].upper()] = Path(v["frames_dir"])
    ref_bmp_dir = ROOT / "evaluation" / "uvh26" / "_phase3_work" / "frames_bmp"

    for vp in vpaths:
        if not vp.is_file():
            continue
        rec = file_record(vp)
        print(f"  Hashed video {vp.name} ({rec['size_bytes']} B)", flush=True)
        cap = cv2.VideoCapture(str(vp))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = round(float(cap.get(cv2.CAP_PROP_FPS)), 3)
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok0, fr0 = cap.read()
        cap.release()

        lumas = []
        bmp_dir = sha_to_bmp_dir.get(rec["sha256"].upper())
        if bmp_dir is not None:
            bmps = sorted(bmp_dir.glob("frame_*.bmp"))
            if bmps:
                for p in [bmps[0], bmps[len(bmps) // 2], bmps[-1]]:
                    bim = cv2.imread(str(p))
                    if bim is not None:
                        lumas.append(round(float(cv2.cvtColor(bim, cv2.COLOR_BGR2GRAY).mean()), 1))
        elif "13269027" in vp.name and ref_bmp_dir.exists():
            bmps = sorted(ref_bmp_dir.glob("frame_*.bmp"))
            if bmps:
                for p in [bmps[0], bmps[len(bmps) // 2], bmps[-1]]:
                    bim = cv2.imread(str(p))
                    if bim is not None:
                        lumas.append(round(float(cv2.cvtColor(bim, cv2.COLOR_BGR2GRAY).mean()), 1))
        elif ok0 and fr0 is not None:
            lumas.append(round(float(cv2.cvtColor(fr0, cv2.COLOR_BGR2GRAY).mean()), 1))

        rec.update({
            "width": w,
            "height": h,
            "fps": fps,
            "header_frame_count": fc,
            "duration_s": round(fc / fps, 2) if fps > 0 else 0.0,
            "sample_gray_mean_luma": lumas,
        })
        videos_out.append(rec)

    images_out = []
    for ip in sorted((ROOT / "datasets" / "uploaded_media" / "images").glob("*")):
        if not ip.is_file():
            continue
        rec = file_record(ip)
        im = cv2.imread(str(ip))
        if im is not None:
            rec.update({
                "width": int(im.shape[1]),
                "height": int(im.shape[0]),
                "gray_mean_luma": round(float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean()), 1),
            })
        images_out.append(rec)

    return {"source_videos": videos_out, "uploaded_images": images_out}


def collect_file_group(paths: List[Path]) -> List[Dict[str, Any]]:
    return [file_record(p) for p in sorted(paths) if p.exists() and p.is_file()]


def collect_phase_artifacts() -> Dict[str, Any]:
    """Hash all non-frame baseline artifacts across UVH-26 Phases 1-5 and Audit."""
    uvh_root = ROOT / "evaluation" / "uvh26"

    def non_cache_files(folder: Path) -> List[Path]:
        if not folder.exists():
            return []
        res = []
        for dp, dns, fns in os.walk(folder):
            dns[:] = sorted([d for d in dns if d not in ("frames", "extracted_frames", "frames_bmp", "cache", "__pycache__")])
            for fn in sorted(fns):
                res.append(Path(dp) / fn)
        return res

    return {
        "phase1_baseline": collect_file_group([
            uvh_root / "uvh26_detections.json",
            uvh_root / "uvh26_test_report.txt",
            uvh_root / "uvh26_test_result.jpg",
        ]),
        "intel_gpu_export": collect_file_group(non_cache_files(uvh_root / "intel_gpu")),
        "phase2": collect_file_group(non_cache_files(uvh_root / "phase2")),
        "phase3": collect_file_group(non_cache_files(uvh_root / "phase3")),
        "phase4": collect_file_group(non_cache_files(uvh_root / "phase4")),
        "phase5_run_20261210_210034": collect_file_group(non_cache_files(uvh_root / "phase5" / "run_20261210_210034")),
        "phase5_audit_20261211_173221": collect_file_group(non_cache_files(uvh_root / "phase5_audit" / "audit_20261211_173221")),
    }


def main() -> None:
    print("Stage 0: Creating isolated Phase 6 subdirectories...", flush=True)
    for sd in SUBDIRS:
        (PHASE6_DIR / sd).mkdir(parents=True, exist_ok=True)

    print("Stage 0: Collecting Git, Hardware & Python env info...", flush=True)
    git_info = get_git_info()
    hw_info = probe_hardware_and_ov()
    env_isolated = probe_env_packages(ROOT / ".venv-uvh-test" / "Scripts" / "python.exe")
    env_prod = probe_env_packages(ROOT.parent / ".venv" / "Scripts" / "python.exe")

    print("Stage 0: Hashing production source, models & configs...", flush=True)
    prod_files = (
        [ROOT / "requirements.txt", ROOT / ".gitignore", ROOT / "README.md"]
        + sorted((ROOT / "src").glob("*.py"))
        + sorted((ROOT / "backend").glob("*.py"))
        + [
            ROOT / "frontend" / "src" / "App.jsx",
            ROOT / "frontend" / "src" / "components" / "LiveView.jsx",
            ROOT / "frontend" / "src" / "components" / "SecondaryViews.jsx",
        ]
    )

    model_files = []
    for sub in ["object_detection", "uvh26", "number_plate", "benchmarks"]:
        base = ROOT / "models" / sub
        if not base.exists():
            continue
        for dp, dns, fns in os.walk(base):
            for fn in sorted(fns):
                if fn.endswith((".pt", ".onnx", ".xml", ".bin", ".yaml", ".json")):
                    model_files.append(Path(dp) / fn)

    cfg_files = [
        ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "config" / "phase5_configuration.json",
        ROOT / ".venv-uvh-test" / "Lib" / "site-packages" / "ultralytics" / "cfg" / "trackers" / "bytetrack.yaml",
        ROOT / ".venv-uvh-test" / "Lib" / "site-packages" / "ultralytics" / "cfg" / "trackers" / "botsort.yaml",
        ROOT.parent / ".venv" / "Lib" / "site-packages" / "ultralytics" / "cfg" / "trackers" / "bytetrack.yaml",
        ROOT / "datasets" / "coco" / "coco2017_val_stratified" / "data.yaml",
        ROOT / "datasets" / "indian_number_plates" / "iurs_clean" / "data.yaml",
        ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "data.yaml",
        ROOT / "datasets" / "hitl_curated" / "pending_queue.json",
    ]

    print("Stage 0: Scanning source videos, images & brightness...", flush=True)
    media_info = collect_videos_and_images()

    print("Stage 0: Hashing Phase 1-5 & Phase 5 Audit artifacts...", flush=True)
    phase_artifacts = collect_phase_artifacts()

    trusted_expected = {
        "requirements.txt": "ACD6507B399ADF63DBFDAF41D4746E35DC4DC407284D9362658C469265633602",
        "src/pipeline.py": "92A2890B65AB5BC8E898669658AC040021D0C27E9434839ACBDFB40214FEAED9",
        "src/object_detector.py": "FE071E8427D5B4D0073E74EF094A1AC6BD15D888C65269BCDDEA8FCBF2B57D93",
        "src/object_tracker.py": "645510B568B82034C23A8416E5554ADEF25C789BD16A76ED9850D0D421F3B652",
        "backend/server.py": "06335B56E2140220ABA5D0C676C1D3B228C21901BD516C11AD9DE5E28994B9E2",
        "models/object_detection/yolo26n.pt": "9B09CC8BF347F0FC8A5F7657480587F25DB09B34BF33B0652110FB03A8AD4FEF",
        "models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt": "12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150",
    }
    prod_recs = collect_file_group(prod_files)
    model_recs = collect_file_group(model_files)
    all_by_rel = {r["rel_path"]: r for r in prod_recs + model_recs}
    trusted_check = {}
    all_trusted_ok = True
    for rel, exp in trusted_expected.items():
        actual = all_by_rel.get(rel, {}).get("sha256")
        ok = (actual == exp)
        if not ok:
            all_trusted_ok = False
        trusted_check[rel] = {"expected": exp, "actual": actual, "match": ok}

    manifest = {
        "stage": "Phase 6 — Stage 0 (Repository & Baseline Inspection)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase6_workspace": str(PHASE6_DIR.relative_to(ROOT)).replace("\\", "/"),
        "trusted_anchor_verification": {
            "all_match": all_trusted_ok,
            "checks": trusted_check,
        },
        "git": git_info,
        "hardware_and_openvino": hw_info,
        "python_environments": {
            "isolated_uvh26_venv": env_isolated,
            "production_venv": env_prod,
        },
        "production_and_repo_files": prod_recs,
        "models_and_checkpoints": model_recs,
        "configuration_files": collect_file_group(cfg_files),
        "evaluation_scripts": collect_file_group(sorted((ROOT / "scripts").glob("*.py"))),
        "test_files": collect_file_group(sorted((ROOT / "tests").glob("*.py"))),
        "datasets_media": media_info,
        "historical_phase_artifacts": phase_artifacts,
    }

    json_out = MANIFESTS_DIR / "stage0_integrity_manifest.json"
    json_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Write concise human-readable text manifest
    lines = [
        "=" * 80,
        "VISIONGUARD AI — PHASE 6 STAGE 0 INTEGRITY MANIFEST",
        "=" * 80,
        f"Generated At      : {manifest['generated_at']}",
        f"Git HEAD          : {git_info['head_commit']} ({git_info['branch_line']})",
        f"Trusted Anchors   : {'ALL 7 MATCH' if all_trusted_ok else 'MISMATCH FOUND'}",
        f"Phase 6 Workspace : {manifest['phase6_workspace']}",
        "",
        "[1] TRUSTED ANCHOR HASHES",
    ]
    for rel, info in trusted_check.items():
        lines.append(f"  {'OK' if info['match'] else 'FAIL'}  {rel:58s} {info['actual']}")

    lines += ["", "[2] KEY MODELS & OPENVINO IR"]
    for r in model_recs:
        if any(k in r["rel_path"] for k in ("object_detection", "uvh26", "number_plate/best")):
            lines.append(f"  {r['size_bytes']:10d}  {r['sha256']}  {r['rel_path']}")

    lines += ["", "[3] SOURCE VIDEOS (UNIQUE CHECK BY SHA-256)"]
    seen_sha = {}
    for v in media_info["source_videos"]:
        dup_of = seen_sha.get(v["sha256"])
        if dup_of is None:
            seen_sha[v["sha256"]] = v["rel_path"]
        dup_tag = f" [DUP of {dup_of}]" if dup_of else " [UNIQUE]"
        lines.append(
            f"  {v['width']:4d}x{v['height']:<4d} @{v['fps']:<5.2f} fc={v['header_frame_count']:<3d} "
            f"luma={str(v['sample_gray_mean_luma']):18s} {v['sha256'][:16]} {v['rel_path']}{dup_tag}"
        )

    lines += ["", "[4] PHASE 6 MANIFEST OUTPUT"]
    lines.append(f"  {sha256_file(json_out)}  {json_out.relative_to(ROOT)}")

    txt_out = MANIFESTS_DIR / "stage0_integrity_manifest.txt"
    txt_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"DONE Stage 0 Manifest: all_trusted_ok={all_trusted_ok}, unique_videos={len(seen_sha)}/{len(media_info['source_videos'])}", flush=True)


if __name__ == "__main__":
    main()
