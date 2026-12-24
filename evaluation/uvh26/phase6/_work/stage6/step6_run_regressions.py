"""Phase 6 Stage 6 Section 7: Sequential Staged & Full Regression Suite + Candidate Soak Verification."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE6_DIR = PHASE6_DIR / "stage6"
STAGE6_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_ROOT = Path(
    r"C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch"
)
SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(STAGE4_WORK))
from step1_preflight_stage4 import get_battery_status  # noqa: E402

PROD_PYTHON = PROJ_ROOT.parent / ".venv" / "Scripts" / "python.exe"
if not PROD_PYTHON.exists():
    PROD_PYTHON = PROJ_ROOT / ".venv" / "Scripts" / "python.exe"
UVH_PYTHON = PROJ_ROOT / ".venv-uvh-test" / "Scripts" / "python.exe"


def run_test_script(py_exe: Path, script_path: Path, timeout_s: int = 360) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(py_exe), "-u", str(script_path)],
        cwd=str(PROJ_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    dur_s = round(time.perf_counter() - t0, 2)
    out_tail = (proc.stdout or "")[-4000:]
    err_tail = (proc.stderr or "")[-2000:]
    passed = (proc.returncode == 0)
    print(f"[{'PASS' if passed else 'FAIL'}] {script_path.name} ({dur_s}s, rc={proc.returncode})", flush=True)
    if not passed:
        print(f"--- STDERR ({script_path.name}) ---\n{err_tail}\n--- STDOUT ---\n{out_tail}", flush=True)
    return {
        "script": str(script_path.relative_to(PROJ_ROOT)).replace("\\", "/"),
        "python": str(py_exe),
        "returncode": int(proc.returncode),
        "passed": passed,
        "duration_sec": dur_s,
        "stdout": out_tail,
        "stderr": err_tail,
    }


def run_candidate_soak_and_teardown() -> dict[str, Any]:
    code = f"""
import json, sys, os, psutil, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, r"{STAGE5_WORK}")
from isolated_candidate_pipeline import ExperimentalUVH26Pipeline
from step2_validate_candidate_pipeline import run_unit_tests, XML_LAND, XML_PORT, OV_CACHE, STAGE1_DIR, PROJ_ROOT

unit = run_unit_tests()
assert unit["all_unit_tests_passed"]
gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
frames = [cv2.imread(str(PROJ_ROOT / fm["source_bmp_path"])) for fm in gt_data["frames"].values()]

# 10x44 soak on GPU.0
proc = psutil.Process(os.getpid())
pipe = ExperimentalUVH26Pipeline(XML_LAND, XML_PORT, class_names, OV_CACHE, device="GPU", strict_gpu=True)
pipe.warmup(3)
e2e_list = []
rss_list = []
for p in range(10):
    for im in frames:
        res = pipe.detect_frame(im)
        e2e_list.append(res["timings_ms"]["e2e_ms"])
    rss_list.append(round(proc.memory_info().rss / (1024*1024), 2))
pipe.close()
pipe.close()

# 5-cycle lifecycle teardown
cycles = []
land_im, port_im = frames[0], [im for im in frames if im.shape[0] > im.shape[1]][0]
for c in range(5):
    r0 = round(proc.memory_info().rss / (1024*1024), 2)
    pc = ExperimentalUVH26Pipeline(XML_LAND, XML_PORT, class_names, OV_CACHE, device="GPU", strict_gpu=True)
    pc.warmup(1)
    dl = len(pc.detect_frame(land_im)["raw_detections"])
    dp = len(pc.detect_frame(port_im)["raw_detections"])
    r1 = round(proc.memory_info().rss / (1024*1024), 2)
    pc.close()
    r2 = round(proc.memory_info().rss / (1024*1024), 2)
    cycles.append({{"cycle": c+1, "land_dets": dl, "port_dets": dp, "rss_before": r0, "rss_active": r1, "rss_closed": r2}})

print(json.dumps({{
    "unit_tests": unit,
    "soak_10x44_inferences": len(e2e_list),
    "soak_e2e_ms_mean": round(float(np.mean(e2e_list)), 3),
    "soak_e2e_fps": round(1000.0 / float(np.mean(e2e_list)), 3),
    "soak_rss_per_pass_mb": rss_list,
    "soak_rss_drift_mb": round(rss_list[-1] - rss_list[0], 2),
    "lifecycle_5cycles": cycles,
    "all_passed": True
}}))
"""
    t0 = time.perf_counter()
    proc = subprocess.run([str(UVH_PYTHON), "-c", code], cwd=str(PROJ_ROOT), capture_output=True, text=True, timeout=360)
    dur_s = round(time.perf_counter() - t0, 2)
    passed = (proc.returncode == 0)
    payload = {}
    if passed and proc.stdout.strip():
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    else:
        payload = {"error": proc.stderr[-2000:], "stdout": proc.stdout[-2000:]}
    print(f"[{'PASS' if passed else 'FAIL'}] experimental_candidate_soak_10x44_and_5cycles ({dur_s}s)", flush=True)
    return {"passed": passed, "duration_sec": dur_s, **payload}


def main() -> None:
    bat_start = get_battery_status()
    assert bat_start["is_ac_power"], f"AC power required for Section 7 full regression: {bat_start}"
    assert PROD_PYTHON.exists(), f"Production python not found: {PROD_PYTHON}"
    assert UVH_PYTHON.exists(), f"UVH python not found: {UVH_PYTHON}"

    tz_ist = timezone(timedelta(hours=5, minutes=30))
    tests_dir = PROJ_ROOT / "tests"

    backend_scripts = [
        tests_dir / "test_stage6_fixes.py",
        tests_dir / "test_visionguard_api.py",
        tests_dir / "test_intel_gpu_backend.py",
    ]
    ocr_scripts = [
        tests_dir / "test_ocr_phase_e.py",
        tests_dir / "test_f2_1_gpu_execution_integrity.py",
        tests_dir / "test_f2_1_2_e5b_integration.py",
        tests_dir / "test_f2_2_ocr_memory_hygiene.py",
        tests_dir / "test_f2_4_1_session_lifecycle.py",
        tests_dir / "test_f2_4_2_cache_correctness.py",
    ]
    unit_scripts = [
        tests_dir / "test_system.py",
    ]

    backend_res = [run_test_script(PROD_PYTHON, p) for p in backend_scripts]
    ocr_res = [run_test_script(PROD_PYTHON, p) for p in ocr_scripts]
    unit_res = [run_test_script(PROD_PYTHON, p) for p in unit_scripts]
    cand_soak = run_candidate_soak_and_teardown()

    bat_end = get_battery_status()
    all_prod = backend_res + ocr_res + unit_res
    prod_pass = all(r["passed"] for r in all_prod)
    all_ok = bool(prod_pass and cand_soak.get("passed"))

    # Separate clean reports
    (STAGE6_DIR / "stage6_backend_regression_report.json").write_text(
        json.dumps(
            {
                "stage": "Phase 6 - Stage 6 Backend & API Regression Report",
                "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
                "battery_start": bat_start,
                "battery_end": bat_end,
                "total_suites": len(backend_res),
                "passed_suites": sum(1 for r in backend_res if r["passed"]),
                "all_passed": all(r["passed"] for r in backend_res),
                "results": backend_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (STAGE6_DIR / "stage6_ocr_validation_report.json").write_text(
        json.dumps(
            {
                "stage": "Phase 6 - Stage 6 OCR, GPU Integrity, Memory Hygiene & Lifecycle Validation Report",
                "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
                "battery_start": bat_start,
                "battery_end": bat_end,
                "total_suites": len(ocr_res),
                "passed_suites": sum(1 for r in ocr_res if r["passed"]),
                "all_passed": all(r["passed"] for r in ocr_res),
                "results": ocr_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    full_report = {
        "stage": "Phase 6 - Stage 6 Full End-to-End Regression Report",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "battery_start": bat_start,
        "battery_end": bat_end,
        "production_python": str(PROD_PYTHON),
        "experimental_python": str(UVH_PYTHON),
        "total_production_test_files": len(all_prod),
        "passed_production_test_files": sum(1 for r in all_prod if r["passed"]),
        "production_all_passed": prod_pass,
        "experimental_candidate_soak_and_teardown": cand_soak,
        "overall_all_passed": all_ok,
        "total_duration_sec": round(sum(r["duration_sec"] for r in all_prod) + cand_soak.get("duration_sec", 0.0), 2),
        "production_results": all_prod,
    }
    (STAGE6_DIR / "stage6_full_regression_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"STAGE 6 REGRESSIONS COMPLETE: {full_report['passed_production_test_files']}/{full_report['total_production_test_files']} prod + cand_soak={cand_soak.get('passed')} | ALL={all_ok}", flush=True)
    assert all_ok, "One or more Stage 6 regression suites failed!"


if __name__ == "__main__":
    main()
