"""Master Step 5: Generate FINAL_FILE_INVENTORY.md and seal FINAL_INTEGRITY_MANIFEST.json."""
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

MASTER_DELIVERABLES = [
    "PHASE6_CURRENT_STATE_AUDIT.md",
    "master_validation_results.json",
    "master_final_regression.json",
    "final_model_selection_report.md",
    "final_model_metrics.json",
    "KNOWN_LIMITATIONS.md",
    "FINAL_TEST_RESULTS.md",
    "FINAL_REPRODUCIBILITY_REPORT.md",
    "VISIONGUARD_AI_FINAL_RESEARCH_REPORT.md",
    "PHASE6_FINAL_COMPLETION_REPORT.md",
]


def verify_stage7_manifest() -> dict[str, Any]:
    m = json.loads((STAGE7_DIR / "stage7_integrity_manifest.json").read_text(encoding="utf-8"))
    dels = m["stage7_deliverables"]
    mis, miss = [], []
    for name, info in dels.items():
        p = STAGE7_DIR / name
        if not p.exists():
            miss.append(name)
        elif sha256_file(p) != str(info["sha256"]).upper():
            mis.append(name)
    return {"checked": len(dels), "mismatches": mis, "missing": miss, "ok": not mis and not miss}


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    ts_now = datetime.now(tz_ist).isoformat(timespec="seconds")

    prior = verify_all_prior_stages()
    s4 = verify_stage4_manifest()
    s5 = verify_stage5_manifest()
    s6 = verify_stage6_manifest()
    s7 = verify_stage7_manifest()

    authorized_prod_edits = {"backend/server.py", "src/object_tracker.py", "src/ocr_engine.py", "src/pipeline.py"}
    unexpected_s0 = sorted(set(prior["stage0"]["mismatches"]) - authorized_prod_edits)
    unexpected_prod = sorted(
        k for k, v in prior["production_assets"].items()
        if (k not in authorized_prod_edits) and not (v["exists"] and v["matches_stage0_baseline"])
    )

    # Verify non-backend src + candidate files untouched vs Stage 7 snapshots, and document authorized backend/server.py fix
    s7_pre = json.loads((STAGE7_DIR / "stage7_preflight.json").read_text(encoding="utf-8"))
    src_and_prod_audit: dict[str, Any] = {}
    for rel, info in s7_pre["pre_stage7_snapshots"].items():
        cur_sha = sha256_file(PROJ_ROOT / rel)
        if rel == "backend/server.py":
            bkp_p = Path(
                r"C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch\pre_master_fix_backup\server.py.pre_master"
            )
            src_and_prod_audit[rel] = {
                "sha256_current": cur_sha,
                "sha256_pre_master": info["sha256"],
                "authorized_master_bugfix": True,
                "fix_summary": "Rejected unsupported object_model strings in _resolve_object_weights() & update_settings() instead of silently falling back to yolo26n.pt",
                "backup_verified": (bkp_p.exists() and sha256_file(bkp_p) == info["sha256"]),
            }
        else:
            src_and_prod_audit[rel] = {
                "sha256": cur_sha,
                "matches_pre_stage7": (cur_sha == info["sha256"]),
            }

    model_hashes = {
        rel: sha256_file(PROJ_ROOT / rel)
        for rel in [
            "models/object_detection/yolo26n.pt",
            "models/object_detection/yolo26n_640_openvino_model/yolo26n.xml",
            "models/object_detection/yolo26n_640_openvino_model/yolo26n.bin",
            "models/object_detection/yolo26s.pt",
            "models/object_detection/yolo26s_640_openvino_model/yolo26s.xml",
            "models/number_plate/best.pt",
            "models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
        ]
    }

    # Gather Phase 6 artifact inventory across stages & master deliverables
    p6_files = sorted(
        f for f in PHASE6_DIR.rglob("*")
        if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".blob"
    )
    by_section: dict[str, list[tuple[str, int, str]]] = {}
    for p in p6_files:
        rel = str(p.relative_to(PHASE6_DIR)).replace("\\", "/")
        sec = rel.split("/")[0] if "/" in rel else "master_root"
        by_section.setdefault(sec, []).append((rel, p.stat().st_size, sha256_file(p)))

    master_hashes: dict[str, Any] = {}
    missing_master = []
    for name in MASTER_DELIVERABLES:
        p = PHASE6_DIR / name
        if not p.exists():
            missing_master.append(name)
        else:
            master_hashes[name] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}

    # Write FINAL_FILE_INVENTORY.md FIRST so FINAL_INTEGRITY_MANIFEST can include its final SHA-256 too!
    inv_lines = [
        "# VisionGuard AI — Phase 6 Final File Inventory (`FINAL_FILE_INVENTORY.md`)",
        "",
        f"**Generated At:** `{ts_now}`",
        f"**Scope:** `evaluation/uvh26/phase6/` (excluding transient `.blob` OpenVINO caches and `__pycache__`)",
        f"**Total Non-Cache Files Indexed:** `{len(p6_files) + 2}` (including `FINAL_FILE_INVENTORY.md` & `FINAL_INTEGRITY_MANIFEST.json`)",
        "",
        "## Section File Counts",
        "",
        "| Section / Directory | File Count | Total Bytes |",
        "| :--- | :---: | :---: |",
    ]
    for sec in sorted(by_section.keys()):
        items = by_section[sec]
        inv_lines.append(f"| `{sec}` | {len(items)} | {sum(x[1] for x in items):,} |")

    inv_lines.extend(["", "## Master Deliverables & Verification JSONs (`phase6/` root)", "", "| Relative Path | Size (bytes) | SHA-256 |", "| :--- | :---: | :--- |"])
    for rel, sz, h in sorted(by_section.get("master_root", [])):
        inv_lines.append(f"| `{rel}` | {sz:,} | `{h}` |")

    inv_lines.extend(["", "## Core Stage & Work Artifact Manifest Summary (Complete Non-Image/Report Files)", "", "| Section | Path | Size (bytes) | SHA-256 |", "| :--- | :--- | :---: | :--- |"])
    for sec in sorted(by_section.keys()):
        if sec == "master_root":
            continue
        for rel, sz, h in by_section[sec]:
            if Path(rel).suffix in (".png", ".jpg", ".bmp"):
                continue
            inv_lines.append(f"| `{sec}` | `{rel}` | {sz:,} | `{h}` |")
        img_cnt = sum(1 for rel, _, _ in by_section[sec] if Path(rel).suffix in (".png", ".jpg", ".bmp"))
        if img_cnt > 0:
            inv_lines.append(f"| `{sec}` | `({img_cnt} visual image files .png/.bmp)` | — | Indexed cleanly in `{sec}` manifest |")

    inv_path = PHASE6_DIR / "FINAL_FILE_INVENTORY.md"
    inv_path.write_text("\n".join(inv_lines) + "\n", encoding="utf-8")
    master_hashes["FINAL_FILE_INVENTORY.md"] = {
        "sha256": sha256_file(inv_path),
        "size_bytes": inv_path.stat().st_size,
    }

    prior_ok = bool(
        not unexpected_s0
        and not prior["stage0"]["missing"]
        and not unexpected_prod
        and prior["stage1"]["ok"]
        and prior["stage2"]["ok"]
        and prior["stage3"]["ok"]
        and s4["ok"]
        and s5["ok"]
        and s6["ok"]
        and s7["ok"]
    )
    prod_safe = all(
        (v.get("matches_pre_stage7", False) or (v.get("authorized_master_bugfix", False) and v.get("backup_verified", False)))
        for v in src_and_prod_audit.values()
    )
    all_ok = bool(prior_ok and prod_safe and not missing_master)

    manifest = {
        "stage": "Phase 6 Final Master Integrity Manifest",
        "timestamp": ts_now,
        "all_integrity_checks_passed": all_ok,
        "immutable_stages_verified": {
            "prior_ok": prior_ok,
            "stage0_non_target_mismatches": unexpected_s0,
            "stage1": prior["stage1"],
            "stage2": prior["stage2"],
            "stage3": prior["stage3"],
            "stage4": s4,
            "stage5": s5,
            "stage6": s6,
            "stage7": s7,
            "models_and_nontarget_assets_ok": len(unexpected_prod) == 0,
        },
        "production_code_and_snapshots_audit": src_and_prod_audit,
        "production_and_candidate_model_hashes": model_hashes,
        "missing_master_deliverables": missing_master,
        "master_deliverables": master_hashes,
        "phase6_section_counts": {sec: len(items) for sec, items in sorted(by_section.items())},
    }
    man_path = PHASE6_DIR / "FINAL_INTEGRITY_MANIFEST.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"FINAL INTEGRITY SEALED: PASS={all_ok} | MasterDeliverables={len(master_hashes)}/11 "
        f"| ImmutableStagesOK={prior_ok} | ProdAuditOK={prod_safe} | TotalP6NonBlobFiles={len(p6_files)+2}",
        flush=True,
    )
    assert all_ok, f"Final integrity failed: missing={missing_master}"


if __name__ == "__main__":
    main()
