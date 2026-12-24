"""Phase 6 Stage 5 Step 4: Post-Flight Protected Integrity Verification & Deliverable Manifest.

Verifies Stage 0 (277), Stage 1 (60), Stage 2 (65), Stage 3 (103), Stage 4 (59),
production files, model weights, and Git working tree remain unchanged, and records
SHA-256 checksums for every deliverable in `evaluation/uvh26/phase6/stage5/`.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE5_WORK = Path(__file__).resolve().parent
STAGE5_DIR = PHASE6_DIR / "stage5"

sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE5_WORK))
from step1_preflight_stage4 import sha256_file, verify_all_prior_stages  # noqa: E402
from step1_preflight_stage5 import verify_stage4_manifest  # noqa: E402


def main() -> None:
    prior = verify_all_prior_stages()
    s4 = verify_stage4_manifest()
    all_prod_ok = all(v["exists"] and v["matches_stage0_baseline"] for v in prior["production_assets"].values())
    all_ok = bool(
        prior["stage0"]["ok"]
        and prior["stage1"]["ok"]
        and prior["stage2"]["ok"]
        and prior["stage3"]["ok"]
        and s4["ok"]
        and all_prod_ok
        and prior["git_identical_to_stage0"]
    )

    deliverables = {}
    for p in sorted(STAGE5_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(STAGE5_DIR).as_posix()
        if rel == "stage5_integrity_manifest.json":
            continue
        deliverables[rel] = {
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    tz_ist = timezone(timedelta(hours=5, minutes=30))
    manifest = {
        "stage": "Phase 6 - Stage 5 Final Post-Flight Integrity Manifest",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "all_protected_checks_passed": all_ok,
        "protected_stages": {
            "stage0": prior["stage0"],
            "stage1": prior["stage1"],
            "stage2": prior["stage2"],
            "stage3": prior["stage3"],
            "stage4": s4,
        },
        "production_assets_unchanged": all_prod_ok,
        "production_assets": prior["production_assets"],
        "git_identical_to_stage0": prior["git_identical_to_stage0"],
        "git_modified_tracked_files": prior["git_modified_tracked_files"],
        "stage5_deliverables_count": len(deliverables),
        "stage5_deliverables": deliverables,
    }
    (STAGE5_DIR / "stage5_integrity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"STAGE 5 POST-FLIGHT PASS={all_ok} | Deliverables={len(deliverables)}")
    print(f"S0={prior['stage0']['checked']} S1={prior['stage1']['checked']} S2={prior['stage2']['checked']} S3={prior['stage3']['checked']} S4={s4['checked']}")
    assert all_ok, "Protected baseline integrity check failed!"


if __name__ == "__main__":
    main()
