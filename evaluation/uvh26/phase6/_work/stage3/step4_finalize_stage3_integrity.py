"""Phase 6 Stage 3 Step 4: Post-Execution Integrity Check & Deliverable SHA-256 Manifest.

Verifies Stage 0 (277 protected baselines), Stage 1 (60 frozen deliverables),
Stage 2 (65 frozen deliverables), trusted anchors, Git tracked status,
evidence image path integrity, and hashes every Stage 3 artifact.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

STAGE3_WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE3_WORK))
from step1_preflight_and_data_audit import sha256_file, verify_all_manifests  # noqa: E402

STAGE3_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage3"


def main() -> None:
    integ = verify_all_manifests()
    assert integ["stage0"]["ok"], integ["stage0"]
    assert integ["stage1"]["ok"], integ["stage1"]
    assert integ["stage2"]["ok"], integ["stage2"]
    assert integ["anchors_ok"], integ["anchors"]
    assert integ["git_ok"], "Git tracked working tree differs from Stage 0!"

    # Verify all evidence_image_path entries in Stage 3 FN/FP JSONs + Atlas exist cleanly
    fn_j = json.loads((STAGE3_DIR / "stage3_false_negative_analysis.json").read_text(encoding="utf-8"))
    fp_j = json.loads((STAGE3_DIR / "stage3_false_positive_analysis.json").read_text(encoding="utf-8"))
    atlas_j = json.loads((STAGE3_DIR / "stage3_visual_error_atlas" / "atlas_index.json").read_text(encoding="utf-8"))

    assert len(fn_j["all_false_negatives"]) == 815
    assert len(fp_j["all_countable_false_positives"]) == 789
    assert len(fp_j["ignore_excluded_predictions"]) == 6
    for r in fn_j["all_false_negatives"] + fp_j["all_countable_false_positives"] + fp_j["ignore_excluded_predictions"]:
        p = PROJ_ROOT / r["evidence_image_path"]
        assert p.exists() and p.stat().st_size > 0, f"Missing evidence path: {r['evidence_image_path']}"

    for cat in ["fn_examples", "fp_examples", "class_confusion_examples", "localization_examples"]:
        for rec in atlas_j["collections"][cat]:
            p = PROJ_ROOT / rec["path"]
            assert p.exists() and p.stat().st_size > 0, f"Missing atlas path: {rec['path']}"

    # Update execution log cleanly before hashing it
    log_p = STAGE3_DIR / "stage3_execution_log.md"
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    existing_log = log_p.read_text(encoding="utf-8")
    if "## Post-Flight Integrity Verification" not in existing_log:
        append_lines = [
            "## Stage 3 Analytical & Atlas Execution Summary",
            f"- `step2_deep_failure_attribution.py`: Attributed all `815` baseline exact-class FNs, `789` countable FPs (`+6` ignored), `657` class-agnostic localized pairs (`469` diagonal + `188` off-diagonal; `470` exact-class TPs), and stratified difficulty correlations (`n=1,285`).",
            "- `step3_render_error_atlas.py`: Rendered `44` full-frame diagnostic images (`all_frames/*.png`) and `48` unique spotlight error panels (`12` FN, `12` FP incl. negative `V7_F0140`, `12` Class Confusion, `12` Difficult Localization spanning `V1–V7`).",
            "- Authored research & planning deliverables: `stage3_dataset_gap_analysis.md`, `stage3_model_improvement_research.md`, `stage3_recommendations.md`, and `stage3_error_analysis_report.md`.",
            "",
            "## Post-Flight Integrity Verification",
            f"- **Verified Timestamp:** `{ts}`",
            f"- Stage 0 protected baselines intact: `{integ['stage0']['checked']}/{integ['stage0']['checked']}`",
            f"- Stage 1 deliverables intact (`manifests/stage1_integrity_manifest.json`): `{integ['stage1']['checked']}/{integ['stage1']['checked']}`",
            f"- Stage 2 deliverables intact (`stage2/stage2_integrity_manifest.json`): `{integ['stage2']['checked']}/{integ['stage2']['checked']}`",
            "- Trusted model/code anchors & Git tracked state unchanged: `PASS`",
            "- All `815` FN & `795` non-TP FP `evidence_image_path` references and `48` spotlight PNGs verified non-empty on disk: `PASS`",
            "- **Final Gate:** Stopped prior to Stage 4 as authorized. Zero production edits or retraining performed.",
            "",
        ]
        log_p.write_text(existing_log + "\n".join(append_lines), encoding="utf-8")

    # Remove auxiliary scratch audit JSON only if we don't want non-listed files, OR keep & hash all cleanly!
    # Actually keeping stage3_preflight_audit.json & hashing all files under stage3/ ensures full reproducibility.
    stage3_files = []
    for p in sorted(STAGE3_DIR.rglob("*")):
        if not p.is_file() or p.name == "stage3_integrity_manifest.json":
            continue
        stage3_files.append({
            "rel_path": p.relative_to(PROJ_ROOT).as_posix(),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    manifest = {
        "stage": "Phase 6 - Stage 3 (Deep Detection Error Analysis, Failure Investigation & Model Improvement Research)",
        "generated_at": ts,
        "before_and_after_immutability": {
            "stage0_protected_files_checked": integ["stage0"]["checked"],
            "stage0_all_intact": integ["stage0"]["ok"],
            "stage1_deliverables_checked": integ["stage1"]["checked"],
            "stage1_all_intact": integ["stage1"]["ok"],
            "stage2_deliverables_checked": integ["stage2"]["checked"],
            "stage2_all_intact": integ["stage2"]["ok"],
            "trusted_anchors_ok": integ["anchors_ok"],
            "trusted_anchors": integ["anchors"],
            "git_tracked_modifications_unchanged": integ["git_ok"],
        },
        "evidence_links_verified": {
            "false_negative_records": len(fn_j["all_false_negatives"]),
            "countable_false_positive_records": len(fp_j["all_countable_false_positives"]),
            "ignored_fp_records": len(fp_j["ignore_excluded_predictions"]),
            "atlas_all_frames_count": atlas_j["rendered_all_frames"],
            "atlas_spotlight_counts": atlas_j["spotlight_counts"],
            "all_paths_exist_on_disk": True,
        },
        "stage3_deliverables_count": len(stage3_files),
        "stage3_deliverables": stage3_files,
    }
    (STAGE3_DIR / "stage3_integrity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[STAGE 3 INTEGRITY OK] S0={integ['stage0']['checked']} | S1={integ['stage1']['checked']} | S2={integ['stage2']['checked']} | S3 hashed={len(stage3_files)}")


if __name__ == "__main__":
    main()
