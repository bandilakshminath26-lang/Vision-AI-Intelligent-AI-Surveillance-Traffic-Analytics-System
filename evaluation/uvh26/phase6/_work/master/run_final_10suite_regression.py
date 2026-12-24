"""Master Final Verification: Execute all 10 production test suites after final backend/server.py edit."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[5]
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
PROD_PY = PROJ_ROOT.parent / ".venv" / "Scripts" / "python.exe"

sys.path.insert(0, str(STAGE4_WORK))
from step1_preflight_stage4 import get_battery_status, sha256_file  # noqa: E402

TEST_SUITES = [
    "tests/test_stage6_fixes.py",
    "tests/test_visionguard_api.py",
    "tests/test_intel_gpu_backend.py",
    "tests/test_ocr_phase_e.py",
    "tests/test_f2_1_gpu_execution_integrity.py",
    "tests/test_f2_1_2_e5b_integration.py",
    "tests/test_f2_2_ocr_memory_hygiene.py",
    "tests/test_f2_4_1_session_lifecycle.py",
    "tests/test_f2_4_2_cache_correctness.py",
    "tests/test_system.py",
]


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    bat = get_battery_status()
    t_all = time.perf_counter()
    results = []
    passed = 0
    for rel in TEST_SUITES:
        print(f"Running {rel} ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(PROD_PY), rel],
            cwd=str(PROJ_ROOT),
            capture_output=True,
            text=True,
            timeout=600,
        )
        dur = round(time.perf_counter() - t0, 2)
        ok = (proc.returncode == 0)
        if ok:
            passed += 1
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        warnings_found = [ln for ln in combined.splitlines() if "Warning" in ln or "WARNING" in ln]
        tail = [ln for ln in combined.strip().splitlines() if ln.strip()][-6:]
        results.append({
            "test_file": rel,
            "passed": ok,
            "returncode": proc.returncode,
            "duration_sec": dur,
            "warnings_count": len(warnings_found),
            "warnings_sample": warnings_found[:4],
            "output_tail": tail,
        })
        print(f"  -> {'PASS' if ok else 'FAIL'} ({dur}s, rc={proc.returncode}, warns={len(warnings_found)})", flush=True)

    out = {
        "stage": "Master Final Verification - Post-Fix 10-Suite Production Regression",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "duration_sec": round(time.perf_counter() - t_all, 2),
        "battery_state": bat,
        "server_py_sha256_after_fix": sha256_file(PROJ_ROOT / "backend" / "server.py"),
        "passed": passed,
        "total": len(TEST_SUITES),
        "all_passed": (passed == len(TEST_SUITES)),
        "results": results,
    }
    (PHASE6_DIR / "master_final_regression.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"MASTER FINAL 10-SUITE REGRESSION: {passed}/{len(TEST_SUITES)} PASSED in {out['duration_sec']}s", flush=True)
    assert passed == len(TEST_SUITES), "Post-fix production regression failure!"


if __name__ == "__main__":
    main()
