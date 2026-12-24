"""Generate Phase 6 Stage 1 Integrity Manifest & verify zero mutation to protected baselines."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
PHASE6_DIR = ROOT / "evaluation" / "uvh26" / "phase6"
STAGE0_MANIFEST = PHASE6_DIR / "manifests" / "stage0_integrity_manifest.json"
STAGE1_MANIFEST = PHASE6_DIR / "manifests" / "stage1_integrity_manifest.json"
ANNOTATIONS_DIR = PHASE6_DIR / "annotations"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def collect_stage0_records(obj: Any, out: Dict[str, str]) -> None:
    """Collect every (rel_path, sha256) pair recorded in stage0_integrity_manifest.json."""
    if isinstance(obj, dict):
        if "rel_path" in obj and "sha256" in obj and isinstance(obj["rel_path"], str) and isinstance(obj["sha256"], str):
            out[obj["rel_path"]] = obj["sha256"].upper()
        for k, v in obj.items():
            if k == "checks" and isinstance(v, dict):
                for rp, info in v.items():
                    if isinstance(info, dict) and "expected" in info:
                        out[rp] = info["expected"].upper()
            else:
                collect_stage0_records(v, out)
    elif isinstance(obj, list):
        for item in obj:
            collect_stage0_records(item, out)


def main() -> None:
    s0 = json.loads(STAGE0_MANIFEST.read_text(encoding="utf-8"))
    baseline_records: Dict[str, str] = {}
    collect_stage0_records(s0, baseline_records)

    mismatches: List[Dict[str, Any]] = []
    missing_files: List[str] = []
    verified_count = 0
    for rel_path, expected_sha in sorted(baseline_records.items()):
        p = ROOT / rel_path
        if not p.exists():
            missing_files.append(rel_path)
            continue
        actual_sha = sha256_file(p)
        if actual_sha != expected_sha:
            mismatches.append({"rel_path": rel_path, "expected": expected_sha, "actual": actual_sha})
        else:
            verified_count += 1

    # Record hashes for every Stage 1 deliverable + overlays + Stage 1 scripts
    deliverable_files = sorted(
        [
            p
            for p in ANNOTATIONS_DIR.rglob("*")
            if p.is_file()
        ]
    )
    deliverable_hashes = [
        {
            "rel_path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in deliverable_files
    ]

    git_status = subprocess.run(
        ["git", "status", "--short"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    tracked_modified = [
        line[3:].strip()
        for line in git_status.stdout.splitlines()
        if line and not line.startswith("??")
    ]
    s0_tracked = s0.get("git", {}).get("modified_tracked_files", [])

    manifest = {
        "stage": "Phase 6 - Stage 1 (Independent Ground-Truth Dataset Preparation)",
        "generated_at": "2026-12-11T20:42:00+05:30",
        "baseline_manifest_verified": str(STAGE0_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "protected_baseline_verification": {
            "total_baseline_files_checked": len(baseline_records),
            "verified_unchanged_count": verified_count,
            "mismatch_count": len(mismatches),
            "missing_count": len(missing_files),
            "mismatches": mismatches,
            "missing_files": missing_files,
            "all_protected_baselines_intact": (len(mismatches) == 0 and len(missing_files) == 0),
        },
        "git_working_tree_check": {
            "modified_tracked_files": tracked_modified,
            "identical_to_stage0_tracked_modifications": (sorted(tracked_modified) == sorted(s0_tracked)),
        },
        "stage1_deliverables_count": len(deliverable_hashes),
        "stage1_deliverables": deliverable_hashes,
    }

    STAGE1_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    STAGE1_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Stage 1 Integrity Check: checked={len(baseline_records)} protected files, "
        f"unchanged={verified_count}, mismatches={len(mismatches)}, missing={len(missing_files)}, "
        f"git_tracked_unchanged_vs_stage0={manifest['git_working_tree_check']['identical_to_stage0_tracked_modifications']}, "
        f"deliverables_hashed={len(deliverable_hashes)}"
    )
    assert len(mismatches) == 0 and len(missing_files) == 0, f"Integrity violation: mismatches={mismatches}, missing={missing_files}"
    assert manifest["git_working_tree_check"]["identical_to_stage0_tracked_modifications"], "Unexpected git tracked modification!"


if __name__ == "__main__":
    main()
