"""Phase 6 Stage 5 Step 1: Preflight Integrity Verification & Dataset Inventory Audit.

Checks:
1. AC Power (`BatteryStatus == 2`).
2. Stage 0 (277), Stage 1 (60), Stage 2 (65), Stage 3 (103), Stage 4 (59) manifests.
3. Production source files and model checkpoints unchanged.
4. Git working tree unchanged vs Stage 0/4.
5. Complete inventory of all media/dataset directories in `datasets/` and `phase5/` to
   prove/verify whether any unseen `V8+` videos exist on disk.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_DIR = PHASE6_DIR / "stage4"
STAGE5_DIR = PHASE6_DIR / "stage5"
STAGE5_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PHASE6_DIR / "_work" / "stage4"))
from step1_preflight_stage4 import get_battery_status, sha256_file, verify_all_prior_stages  # noqa: E402


def verify_stage4_manifest() -> dict[str, Any]:
    s4 = json.loads((STAGE4_DIR / "stage4_integrity_manifest.json").read_text(encoding="utf-8"))
    dels = s4["stage4_deliverables"]
    mis, miss = [], []
    for rel, info in dels.items():
        p = STAGE4_DIR / rel
        if not p.exists():
            miss.append(rel)
        elif sha256_file(p) != str(info["sha256"]).upper():
            mis.append(rel)
    return {"checked": len(dels), "mismatches": mis, "missing": miss, "ok": not mis and not miss}


def inventory_datasets() -> dict[str, Any]:
    ds_root = PROJ_ROOT / "datasets"
    out: dict[str, Any] = {}
    for sub in sorted(ds_root.iterdir()):
        if not sub.is_dir():
            continue
        files = [f for f in sub.rglob("*") if f.is_file()]
        exts = {}
        for f in files:
            e = f.suffix.lower() or "(noext)"
            exts[e] = exts.get(e, 0) + 1
        samples = [f.relative_to(ds_root).as_posix() for f in sorted(files)[:12]]
        out[sub.name] = {
            "total_files": len(files),
            "extensions": exts,
            "sample_paths": samples,
        }
    p5_vids = PROJ_ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "validation_splits" / "frames"
    p5_dirs = sorted(d.name for d in p5_vids.iterdir() if d.is_dir()) if p5_vids.exists() else []
    # Check whether any video name V8..V99 exists anywhere in datasets or evaluation
    all_vids = [f.relative_to(PROJ_ROOT).as_posix() for f in (PROJ_ROOT / "datasets").rglob("*") if f.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")]
    v8_plus = [v for v in all_vids if any(f"v{i}" in Path(v).name.lower() for i in range(8, 100))]
    return {
        "datasets_subdirs": out,
        "video_files_in_datasets": sorted(all_vids),
        "phase5_validation_video_dirs": p5_dirs,
        "v8_plus_videos_detected": v8_plus,
        "v8_plus_data_present": len(v8_plus) > 0,
    }


def main() -> None:
    bat = get_battery_status()
    prior = verify_all_prior_stages()
    s4 = verify_stage4_manifest()
    inv = inventory_datasets()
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
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    res = {
        "stage": "Phase 6 - Stage 5 Preflight Audit & Dataset Inventory",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "power_state": bat,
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
        "dataset_inventory": inv,
    }
    (STAGE5_DIR / "stage5_preflight_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"PREFLIGHT PASS={all_ok} | AC={bat['is_ac_power']} ({bat['EstimatedChargeRemaining']}%)")
    print(f"S0={prior['stage0']['checked']} S1={prior['stage1']['checked']} S2={prior['stage2']['checked']} S3={prior['stage3']['checked']} S4={s4['checked']}")
    print(f"ProdOK={all_prod_ok} | GitOK={prior['git_identical_to_stage0']} | V8+ Present={inv['v8_plus_data_present']}")
    print("Videos in datasets/:", inv["video_files_in_datasets"])
    for k, v in inv["datasets_subdirs"].items():
        print(f"  datasets/{k}: {v['total_files']} files {v['extensions']}")
    assert all_ok, "Protected baseline mismatch!"


if __name__ == "__main__":
    main()
