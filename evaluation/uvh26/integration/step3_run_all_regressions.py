"""Step 3: Execute all 10 existing production test suites + tests/test_uvh26_integration.py sequentially."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psutil

PROJ_ROOT = Path(__file__).resolve().parents[3]
VENV_PY = Path(sys.executable)
OUT_JSON = PROJ_ROOT / "evaluation" / "uvh26" / "integration" / "uvh26_regression_results.json"

SUITES = [
    "tests/test_uvh26_integration.py",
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


def _bat_info() -> dict[str, Any]:
    b = psutil.sensors_battery()
    plugged = bool(b.power_plugged) if b is not None else None
    return {
        "power_plugged": plugged,
        "battery_status": 2 if plugged else 1,
        "percent": int(b.percent) if (b and b.percent is not None) else None,
    }


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    bat_start = _bat_info()
    t_all0 = time.perf_counter()
    results = []
    passed = 0

    for rel in SUITES:
        print(f"Running {rel} ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(VENV_PY), str(PROJ_ROOT / rel)],
            cwd=str(PROJ_ROOT),
            capture_output=True,
            text=True,
        )
        dur = round(time.perf_counter() - t0, 2)
        ok = proc.returncode == 0
        if ok:
            passed += 1
        combined = "\n".join(x for x in [proc.stdout.strip(), proc.stderr.strip()] if x)
        warn_cnt = sum(1 for ln in combined.splitlines() if "warning" in ln.lower() and not ln.strip().startswith("[PASS]"))
        tail = [ln for ln in combined.splitlines() if ln.strip()][-8:]
        results.append({
            "test_file": rel,
            "passed": ok,
            "returncode": proc.returncode,
            "duration_sec": dur,
            "warnings_count": warn_cnt,
            "output_tail": tail,
        })
        print(f"  -> {'PASS' if ok else 'FAIL'} ({dur}s, warns={warn_cnt})", flush=True)

    summary = {
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "python_executable": str(VENV_PY),
        "power_start": bat_start,
        "power_end": _bat_info(),
        "duration_sec": round(time.perf_counter() - t_all0, 2),
        "passed": passed,
        "total": len(SUITES),
        "all_passed": (passed == len(SUITES)),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"ALL REGRESSION SUITES COMPLETE: {passed}/{len(SUITES)} PASSED in {summary['duration_sec']}s", flush=True)
    assert summary["all_passed"], "One or more regression suites failed"


if __name__ == "__main__":
    main()
