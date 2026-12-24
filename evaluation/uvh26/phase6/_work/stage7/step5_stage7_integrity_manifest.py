"""Phase 6 Stage 7 Step 5: Final Cryptographic Integrity Audit & Seal Manifest."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[5]
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE6_WORK = PHASE6_DIR / "_work" / "stage6"
STAGE7_WORK = PHASE6_DIR / "_work" / "stage7"
STAGE7_DIR = PHASE6_DIR / "stage7"

sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE5_WORK))
sys.path.insert(0, str(STAGE6_WORK))
sys.path.insert(0, str(STAGE7_WORK))
from step1_preflight_stage4 import sha256_file, verify_all_prior_stages  # noqa: E402
from step1_preflight_stage5 import verify_stage4_manifest  # noqa: E402
from step1_preflight_stage6 import verify_stage5_manifest  # noqa: E402
from step1_stage7_preflight import verify_stage6_manifest  # noqa: E402

EXPECTED_DELIVERABLES = [
    "stage7_preflight.json",
    "stage7_initial_audit.md",
    "stage7_environment_readiness.json",
    "stage7_dataset_protection_report.json",
    "stage7_experiment_protocol.md",
    "stage7_training_report.md",
    "stage7_detection_comparison.json",
    "stage7_per_class_analysis.md",
    "stage7_regression_report.json",
    "stage7_execution_log.md",
    "stage7_final_summary.md",
]


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    prior = verify_all_prior_stages()
    s4 = verify_stage4_manifest()
    s5 = verify_stage5_manifest()
    s6 = verify_stage6_manifest()

    authorized_s6 = {"backend/server.py", "src/object_tracker.py", "src/ocr_engine.py", "src/pipeline.py"}
    unexpected_s0 = sorted(set(prior["stage0"]["mismatches"]) - authorized_s6)
    unexpected_prod = sorted(
        k for k, v in prior["production_assets"].items()
        if (k not in authorized_s6) and not (v["exists"] and v["matches_stage0_baseline"])
    )

    preflight = json.loads((STAGE7_DIR / "stage7_preflight.json").read_text(encoding="utf-8"))
    prod_unchanged_during_s7 = {}
    for rel, info in preflight["pre_stage7_snapshots"].items():
        p = PROJ_ROOT / rel
        cur_sha = sha256_file(p)
        prod_unchanged_during_s7[rel] = {
            "sha256": cur_sha,
            "matches_pre_stage7": (cur_sha == info["sha256"]),
        }

    del_hashes: dict[str, dict[str, Any]] = {}
    missing_dels = []
    for name in EXPECTED_DELIVERABLES:
        p = STAGE7_DIR / name
        if not p.exists():
            missing_dels.append(name)
        else:
            del_hashes[name] = {
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
            }

    work_scripts: dict[str, dict[str, Any]] = {}
    for p in sorted(STAGE7_WORK.glob("*.py")):
        work_scripts[p.name] = {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }

    prior_stages_ok = bool(
        not unexpected_s0
        and not prior["stage0"]["missing"]
        and not unexpected_prod
        and prior["stage1"]["ok"]
        and prior["stage2"]["ok"]
        and prior["stage3"]["ok"]
        and s4["ok"]
        and s5["ok"]
        and s6["ok"]
    )
    prod_intact = all(v["matches_pre_stage7"] for v in prod_unchanged_during_s7.values())
    all_ok = bool(prior_stages_ok and prod_intact and not missing_dels)

    manifest = {
        "stage": "Phase 6 - Stage 7 Final Integrity Manifest",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "all_integrity_checks_passed": all_ok,
        "prior_stages_integrity": {
            "prior_stages_ok": prior_stages_ok,
            "stage0_non_target_mismatches": unexpected_s0,
            "stage1": prior["stage1"],
            "stage2": prior["stage2"],
            "stage3": prior["stage3"],
            "stage4": s4,
            "stage5": s5,
            "stage6": s6,
            "models_and_nontarget_assets_ok": len(unexpected_prod) == 0,
        },
        "production_and_candidate_files_unchanged": prod_unchanged_during_s7,
        "missing_deliverables": missing_dels,
        "stage7_deliverables": del_hashes,
        "stage7_work_scripts": work_scripts,
    }
    (STAGE7_DIR / "stage7_integrity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"STAGE 7 MANIFEST SEALED: PASS={all_ok} | Deliverables={len(del_hashes)}/{len(EXPECTED_DELIVERABLES)} "
        f"| WorkScripts={len(work_scripts)} | PriorStagesOK={prior_stages_ok} | ProdUnchanged={prod_intact}",
        flush=True,
    )
    assert all_ok, f"Stage 7 manifest verification failed: missing={missing_dels}"


if __name__ == "__main__":
    main()
