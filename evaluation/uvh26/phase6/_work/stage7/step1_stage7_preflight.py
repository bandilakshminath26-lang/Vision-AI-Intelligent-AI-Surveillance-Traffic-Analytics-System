"""Phase 6 Stage 7 Step 1: Safety Preflight, Dataset Inventory & Integrity Protection Check."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE6_WORK = PHASE6_DIR / "_work" / "stage6"
STAGE6_DIR = PHASE6_DIR / "stage6"
STAGE7_DIR = PHASE6_DIR / "stage7"
STAGE7_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_ROOT = Path(
    r"C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch"
)

sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE5_WORK))
sys.path.insert(0, str(STAGE6_WORK))
from step1_preflight_stage4 import get_battery_status, sha256_file, verify_all_prior_stages  # noqa: E402
from step1_preflight_stage5 import verify_stage4_manifest  # noqa: E402
from step1_preflight_stage6 import verify_stage5_manifest  # noqa: E402


def verify_stage6_manifest() -> dict[str, Any]:
    m = json.loads((STAGE6_DIR / "stage6_integrity_manifest.json").read_text(encoding="utf-8"))
    dels = m["stage6_deliverables"]
    mis, miss = [], []
    for name, info in dels.items():
        p = STAGE6_DIR / name
        if not p.exists():
            miss.append(name)
        elif sha256_file(p) != str(info["sha256"]).upper():
            mis.append(name)
    return {"checked": len(dels), "mismatches": mis, "missing": miss, "ok": not mis and not miss}


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    ts_now = datetime.now(tz_ist).isoformat(timespec="seconds")
    bat = get_battery_status()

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
    all_protected_ok = bool(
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

    # Snapshot critical production + candidate files pre-Stage 7
    bkp_dir = SCRATCH_ROOT / f"phase6_stage7_backup_{datetime.now(tz_ist).strftime('%Y%m%d_%H%M%S')}"
    bkp_dir.mkdir(parents=True, exist_ok=True)
    snap_targets = [
        "backend/server.py",
        "src/pipeline.py",
        "src/object_detector.py",
        "src/object_tracker.py",
        "src/ocr_engine.py",
        "src/accel_backend.py",
        "evaluation/uvh26/phase6/_work/stage5/isolated_candidate_pipeline.py",
    ]
    pre_snap = {}
    for rel in snap_targets:
        p = PROJ_ROOT / rel
        if p.exists():
            dst = bkp_dir / (rel.replace("/", "__") + ".pre_stage7")
            shutil.copy2(p, dst)
            pre_snap[rel] = {
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
                "backup_path": str(dst),
            }

    # Exact video & dataset quarantine verification
    s5_pre = json.loads((PHASE6_DIR / "stage5" / "stage5_preflight_audit.json").read_text(encoding="utf-8"))
    vid_files = sorted(
        str(p.relative_to(PROJ_ROOT)).replace("\\", "/")
        for p in (PROJ_ROOT / "datasets").rglob("*.mp4")
    )
    vid_hashes = {vf: sha256_file(PROJ_ROOT / vf) for vf in vid_files}
    uniq_vid_sha = {}
    for vf, h in vid_hashes.items():
        uniq_vid_sha.setdefault(h, []).append(vf)

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJ_ROOT), text=True).strip()
    git_short = subprocess.check_output(["git", "status", "--short"], cwd=str(PROJ_ROOT), text=True)

    out = {
        "stage": "Phase 6 - Stage 7 Preflight Audit & Protection Manifest",
        "timestamp": ts_now,
        "power_state": bat,
        "git_head": git_head,
        "git_status_short": [ln for ln in git_short.splitlines() if ln.strip()],
        "all_protected_checks_passed": all_protected_ok,
        "stage_checks": {
            "stage0_non_target_mismatches": unexpected_s0,
            "stage1": prior["stage1"],
            "stage2": prior["stage2"],
            "stage3": prior["stage3"],
            "stage4": s4,
            "stage5": s5,
            "stage6": s6,
            "models_and_nontarget_assets_ok": len(unexpected_prod) == 0,
        },
        "backup_dir": str(bkp_dir),
        "pre_stage7_snapshots": pre_snap,
        "video_inventory_count": len(vid_files),
        "unique_video_sha256_count": len(uniq_vid_sha),
        "video_sha256_groups": uniq_vid_sha,
        "v8_plus_detected": s5_pre["dataset_inventory"]["v8_plus_videos_detected"],
    }
    (STAGE7_DIR / "stage7_preflight.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"STAGE 7 PREFLIGHT PASS={all_protected_ok} | AC={bat['is_ac_power']} ({bat['EstimatedChargeRemaining']}%) | Videos={len(vid_files)} ({len(uniq_vid_sha)} unique SHA256)")
    print(f"Stages: S1={prior['stage1']['checked']} S2={prior['stage2']['checked']} S3={prior['stage3']['checked']} S4={s4['checked']} S5={s5['checked']} S6={s6['checked']}")
    assert all_protected_ok, "Stage 7 preflight check failed!"


if __name__ == "__main__":
    main()
