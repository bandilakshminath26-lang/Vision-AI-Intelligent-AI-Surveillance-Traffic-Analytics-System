"""Phase 6 Stage 2 Step 6: Verify full baseline integrity and hash all Stage 2 deliverables.

Verifies:
1. All 277 unique protected baseline files in `stage0_integrity_manifest.json` live by SHA-256.
2. All 60 Stage 1 deliverables in `stage1_integrity_manifest.json` live by SHA-256.
3. All trusted anchors live by SHA-256.
4. Git working tree tracked modifications match Stage 0 baseline cleanly.
5. Hashes all Stage 2 deliverables under `evaluation/uvh26/phase6/stage2/` and writes
   `stage2/stage2_integrity_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir(), f"Unexpected PROJ_ROOT: {PROJ_ROOT}"

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
MANIFEST_DIR = PHASE6_DIR / "manifests"
STAGE2_DIR = PHASE6_DIR / "stage2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def collect_stage0_records(obj: Any, out: dict[str, str]) -> None:
    if isinstance(obj, dict):
        if "rel_path" in obj and "sha256" in obj:
            out[obj["rel_path"]] = str(obj["sha256"]).upper()
        for v in obj.values():
            collect_stage0_records(v, out)
    elif isinstance(obj, list):
        for item in obj:
            collect_stage0_records(item, out)


def main() -> None:
    s0 = json.loads((MANIFEST_DIR / "stage0_integrity_manifest.json").read_text(encoding="utf-8"))
    s1 = json.loads((MANIFEST_DIR / "stage1_integrity_manifest.json").read_text(encoding="utf-8"))

    # 1. Verify all 277 protected baseline files from Stage 0
    protected_map: dict[str, str] = {}
    collect_stage0_records(s0, protected_map)
    prot_mismatches = []
    prot_missing = []
    for rel, exp in sorted(protected_map.items()):
        p = PROJ_ROOT / rel
        if not p.exists():
            prot_missing.append(rel)
            continue
        act = sha256_file(p)
        if act != exp:
            prot_mismatches.append({"rel_path": rel, "expected": exp, "actual": act})

    # 2. Verify all 60 Stage 1 deliverables
    s1_mismatches = []
    s1_missing = []
    for rec in s1["stage1_deliverables"]:
        rel = rec["rel_path"]
        p = PROJ_ROOT / rel
        if not p.exists():
            s1_missing.append(rel)
            continue
        act = sha256_file(p)
        if act != str(rec["sha256"]).upper():
            s1_mismatches.append({"rel_path": rel, "expected": rec["sha256"], "actual": act})

    # 3. Verify trusted anchors
    anchor_checks = {}
    anchor_ok = True
    for rel, info in s0["trusted_anchor_verification"]["checks"].items():
        p = PROJ_ROOT / rel
        act = sha256_file(p) if p.exists() else None
        exp = str(info["expected"]).upper()
        ok = act == exp
        anchor_ok = anchor_ok and ok
        anchor_checks[rel] = {"expected": exp, "actual": act, "match": ok}

    # 4. Verify git tracked modifications
    git_out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(PROJ_ROOT), text=True)
    mod_tracked = []
    for line in git_out.splitlines():
        if not line.strip():
            continue
        code = line[:2]
        path_str = line[3:].strip()
        if code != "??":
            mod_tracked.append(path_str)
    exp_tracked = sorted(s0["git"]["modified_tracked_files"])
    act_tracked = sorted(mod_tracked)
    git_match = act_tracked == exp_tracked

    # 5. Hash all Stage 2 deliverables (excluding ov_cache & self)
    stage2_files = []
    for p in sorted(STAGE2_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(PROJ_ROOT).as_posix()
        if "/ov_cache/" in rel or p.name == "stage2_integrity_manifest.json":
            continue
        stage2_files.append({
            "rel_path": rel,
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    manifest = {
        "stage": "Phase 6 - Stage 2 (Independent Detector Evaluation & Error Diagnosis)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protected_baseline_verification": {
            "total_baseline_files_checked": len(protected_map),
            "verified_unchanged_count": len(protected_map) - len(prot_mismatches) - len(prot_missing),
            "mismatch_count": len(prot_mismatches),
            "missing_count": len(prot_missing),
            "mismatches": prot_mismatches,
            "missing_files": prot_missing,
            "all_protected_baselines_intact": len(prot_mismatches) == 0 and len(prot_missing) == 0,
        },
        "stage1_deliverables_verification": {
            "total_stage1_files_checked": len(s1["stage1_deliverables"]),
            "verified_unchanged_count": len(s1["stage1_deliverables"]) - len(s1_mismatches) - len(s1_missing),
            "mismatch_count": len(s1_mismatches),
            "missing_count": len(s1_missing),
            "mismatches": s1_mismatches,
            "missing_files": s1_missing,
            "all_stage1_intact": len(s1_mismatches) == 0 and len(s1_missing) == 0,
        },
        "trusted_anchors_ok": anchor_ok,
        "trusted_anchors": anchor_checks,
        "git_working_tree_check": {
            "modified_tracked_files": act_tracked,
            "identical_to_stage0_tracked_modifications": git_match,
        },
        "stage2_deliverables_count": len(stage2_files),
        "stage2_deliverables": stage2_files,
    }
    out_path = STAGE2_DIR / "stage2_integrity_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    assert manifest["protected_baseline_verification"]["all_protected_baselines_intact"], f"Protected baseline changed: {prot_mismatches[:3]}"
    assert manifest["stage1_deliverables_verification"]["all_stage1_intact"], f"Stage 1 modified: {s1_mismatches[:3]}"
    assert anchor_ok, "Trusted anchor mismatch!"
    assert git_match, f"Git tracked modifications changed: expected {exp_tracked}, got {act_tracked}"
    print(
        f"[INTEGRITY OK] 277/{len(protected_map)} baselines intact | {len(s1['stage1_deliverables'])} Stage 1 intact | "
        f"{len(stage2_files)} Stage 2 deliverables hashed -> {out_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
