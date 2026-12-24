"""Phase 7 Stage 7G: Build & verify VISIONGUARD_AI_RELEASE_MANIFEST.json cleanly."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = Path(__file__).resolve().parent
STAGE4_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage4"
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"

sys.path.insert(0, str(STAGE4_WORK))
from step1_preflight_stage4 import sha256_file  # noqa: E402

REQUIRED_RELEASE_FILES = [
    "STAGE7A_ARCHITECTURE_AUDIT.md",
    ".env.example",
    "requirements-prod.txt",
    "requirements-verified.txt",
    "run_stage7e_demos.py",
    "stage7e_demonstration_results.json",
    "run_stage7g_final_regression.py",
    "stage7g_regression_results.json",
    "VISIONGUARD_AI_ARCHITECTURE.md",
    "VISIONGUARD_AI_INSTALLATION_GUIDE.md",
    "VISIONGUARD_AI_USER_GUIDE.md",
    "VISIONGUARD_AI_DEMONSTRATION_GUIDE.md",
    "VISIONGUARD_AI_BENCHMARK_REPORT.md",
    "VISIONGUARD_AI_LIMITATIONS.md",
    "VISIONGUARD_AI_RELEASE_REPORT.md",
    "VISIONGUARD_AI_FINAL_RELEASE_REPORT.md",
]


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))

    # 1. Verify Phase 6 Final Integrity Manifest remains 100% immutable
    p6_man = json.loads((PHASE6_DIR / "FINAL_INTEGRITY_MANIFEST.json").read_text(encoding="utf-8"))
    p6_bad = []
    for name, info in p6_man["master_deliverables"].items():
        p = PHASE6_DIR / name
        if not p.exists() or sha256_file(p) != info["sha256"]:
            p6_bad.append(name)
    for m_rel, h_exp in p6_man["production_and_candidate_model_hashes"].items():
        if sha256_file(PROJ_ROOT / m_rel) != h_exp:
            p6_bad.append(m_rel)

    # 2. Record current production code & compiled frontend bundle SHA-256s
    prod_files: dict[str, Any] = {}
    for rel in [
        "backend/server.py",
        "src/pipeline.py",
        "src/object_detector.py",
        "src/plate_detector.py",
        "src/ocr_engine.py",
        "src/object_tracker.py",
        "src/accel_backend.py",
        "src/image_processor.py",
        "src/video_processor.py",
        "frontend/src/App.jsx",
        "frontend/src/components/LiveView.jsx",
        "frontend/dist/index.html",
        "requirements.txt",
    ]:
        p = PROJ_ROOT / rel
        prod_files[rel] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}

    for js_or_css in sorted((PROJ_ROOT / "frontend" / "dist" / "assets").glob("*")):
        if js_or_css.is_file():
            rel = str(js_or_css.relative_to(PROJ_ROOT)).replace("\\", "/")
            prod_files[rel] = {"sha256": sha256_file(js_or_css), "size_bytes": js_or_css.stat().st_size}

    # 3. Hash all Stage 7 / release/ deliverables
    rel_hashes: dict[str, Any] = {}
    missing_rel = []
    for name in REQUIRED_RELEASE_FILES:
        p = RELEASE_DIR / name
        if not p.exists():
            missing_rel.append(name)
        else:
            rel_hashes[name] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}

    s7g = json.loads((RELEASE_DIR / "stage7g_regression_results.json").read_text(encoding="utf-8"))
    all_ok = bool(
        not p6_bad
        and not missing_rel
        and s7g["all_passed"]
        and s7g["passed"] == 10
    )

    manifest = {
        "release": "VisionGuard AI v1.0.0 — Phase 7 Final Production Release & Research Handoff",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "all_release_checks_passed": all_ok,
        "phase6_sealed_evidence_intact": (len(p6_bad) == 0),
        "phase6_mismatches": p6_bad,
        "stage7g_regression_summary": {
            "passed": s7g["passed"],
            "total": s7g["total"],
            "duration_sec": s7g["duration_sec"],
            "battery_start": s7g["battery_start"],
            "battery_end": s7g["battery_end"],
        },
        "production_code_and_bundle_hashes": prod_files,
        "production_and_candidate_model_hashes": p6_man["production_and_candidate_model_hashes"],
        "missing_release_files": missing_rel,
        "release_files": rel_hashes,
    }
    out_p = RELEASE_DIR / "VISIONGUARD_AI_RELEASE_MANIFEST.json"
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"PHASE 7 RELEASE MANIFEST SEALED: PASS={all_ok} | ReleaseFiles={len(rel_hashes)}/{len(REQUIRED_RELEASE_FILES)} "
        f"| ProdAssets={len(prod_files)} | Phase6Intact={len(p6_bad)==0} | Tests={s7g['passed']}/{s7g['total']}",
        flush=True,
    )
    assert all_ok, f"Release manifest verification failed: p6_bad={p6_bad}, missing={missing_rel}"


if __name__ == "__main__":
    main()
