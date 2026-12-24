"""Phase 6 Stage 4 Step 7: Post-Flight Protected Integrity Verification & Deliverable Manifest.

Re-verifies every protected Stage 0 (277), Stage 1 (60), Stage 2 (65), and Stage 3 (103)
file SHA-256, production source files, model checkpoints, Git status, and records SHA-256
hashes of all finalized Stage 4 deliverables inside stage4_integrity_manifest.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_DIR = PHASE6_DIR / "stage4"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_preflight_stage4 import sha256_file, verify_all_prior_stages  # noqa: E402


def main() -> None:
    integrity = verify_all_prior_stages()
    s0_v = integrity["stage0"]
    s1_v = integrity["stage1"]
    s2_v = integrity["stage2"]
    s3_v = integrity["stage3"]
    all_prod_ok = all(v["exists"] and v["matches_stage0_baseline"] for v in integrity["production_assets"].values())
    git_ok = bool(integrity["git_identical_to_stage0"])
    all_ok = bool(s0_v["ok"] and s1_v["ok"] and s2_v["ok"] and s3_v["ok"] and all_prod_ok and git_ok)

    deliverables = {}
    for p in sorted(STAGE4_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(STAGE4_DIR).as_posix()
        if rel == "stage4_integrity_manifest.json" or rel.startswith("experimental_models/ov_cache/"):
            continue
        deliverables[rel] = {
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    tz_ist = timezone(timedelta(hours=5, minutes=30))
    manifest = {
        "stage": "Phase 6 - Stage 4 Final Post-Flight Integrity Manifest",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "all_protected_checks_passed": all_ok,
        "protected_stages": {
            "stage0": s0_v,
            "stage1": s1_v,
            "stage2": s2_v,
            "stage3": s3_v,
        },
        "production_assets_unchanged": all_prod_ok,
        "production_assets": integrity["production_assets"],
        "git_identical_to_stage0": git_ok,
        "git_modified_tracked_files": integrity["git_modified_tracked_files"],
        "stage4_deliverables_count": len(deliverables),
        "stage4_deliverables": deliverables,
    }
    (STAGE4_DIR / "stage4_integrity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"POST-FLIGHT INTEGRITY PASS={all_ok} | Deliverables={len(deliverables)}")
    print(f"Stage0={s0_v['checked']} ok={s0_v['ok']} | Stage1={s1_v['checked']} ok={s1_v['ok']} | Stage2={s2_v['checked']} ok={s2_v['ok']} | Stage3={s3_v['checked']} ok={s3_v['ok']}")
    print(f"ProdAssetsOK={all_prod_ok} | GitTrackedUnchanged={git_ok}")
    assert all_ok, "Protected baseline integrity violation detected!"


if __name__ == "__main__":
    main()
