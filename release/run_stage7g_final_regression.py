"""VisionGuard AI Stage 7G: Final Post-Edit 10-Suite Production Regression & Phase 6 Integrity Verification."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = Path(__file__).resolve().parent
STAGE4_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage4"
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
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


def verify_phase6_immutable_evidence() -> dict:
    """Confirm ZERO modifications to sealed Phase 1-6 research artifacts and manifests."""
    man = json.loads((PHASE6_DIR / "FINAL_INTEGRITY_MANIFEST.json").read_text(encoding="utf-8"))
    bad = []
    for name, info in man["master_deliverables"].items():
        p = PHASE6_DIR / name
        if not p.exists() or sha256_file(p) != info["sha256"]:
            bad.append(f"master/{name}")
    # Also verify stage1..stage7 manifests directly
    s1 = json.loads((PHASE6_DIR / "manifests" / "stage1_integrity_manifest.json").read_text(encoding="utf-8"))
    for item in s1["stage1_deliverables"]:
        p = PROJ_ROOT / item["rel_path"]
        if not p.exists() or sha256_file(p) != item["sha256"].upper():
            bad.append(item["rel_path"])
    for rel_m in [
        "stage2/stage2_integrity_manifest.json",
        "stage3/stage3_integrity_manifest.json",
        "stage4/stage4_integrity_manifest.json",
        "stage5/stage5_integrity_manifest.json",
        "stage6/stage6_integrity_manifest.json",
        "stage7/stage7_integrity_manifest.json",
    ]:
        mp = PHASE6_DIR / rel_m
        if not mp.exists():
            bad.append(rel_m)
    for m_rel, expected_sha in man["production_and_candidate_model_hashes"].items():
        if sha256_file(PROJ_ROOT / m_rel) != expected_sha:
            bad.append(m_rel)
    return {"checked_master_and_stage1": len(man["master_deliverables"]) + len(s1["stage1_deliverables"]), "mismatches": bad, "ok": len(bad) == 0}


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    bat_start = get_battery_status()
    t_all = time.perf_counter()

    p6_ok = verify_phase6_immutable_evidence()
    assert p6_ok["ok"], f"Sealed Phase 6 evidence mismatch: {p6_ok}"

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
        comb = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        warns = [ln for ln in comb.splitlines() if "Warning" in ln or "WARNING" in ln]
        tail = [ln for ln in comb.strip().splitlines() if ln.strip()][-6:]
        results.append({
            "test_file": rel,
            "passed": ok,
            "returncode": proc.returncode,
            "duration_sec": dur,
            "warnings_count": len(warns),
            "output_tail": tail,
        })
        print(f"  -> {'PASS' if ok else 'FAIL'} ({dur}s, rc={proc.returncode}, warns={len(warns)})", flush=True)

    bat_end = get_battery_status()
    out = {
        "stage": "Phase 7 Stage 7G - Final Production Acceptance Regression",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "duration_sec": round(time.perf_counter() - t_all, 2),
        "battery_start": bat_start,
        "battery_end": bat_end,
        "phase6_immutable_integrity": p6_ok,
        "passed": passed,
        "total": len(TEST_SUITES),
        "all_passed": (passed == len(TEST_SUITES) and p6_ok["ok"]),
        "results": results,
    }
    (RELEASE_DIR / "stage7g_regression_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"STAGE 7G REGRESSION: {passed}/{len(TEST_SUITES)} PASSED in {out['duration_sec']}s | Phase6Intact={p6_ok['ok']}", flush=True)
    assert out["all_passed"], "Stage 7G acceptance gate failed!"


if __name__ == "__main__":
    main()
