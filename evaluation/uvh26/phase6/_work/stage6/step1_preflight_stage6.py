"""Phase 6 Stage 6 Step 1: Safety Preflight, Checksums Audit & Clean File Backups.

Verifies before modifying any code:
1. Stage 0 (277), Stage 1 (60), Stage 2 (65), Stage 3 (103), Stage 4 (59), Stage 5 (8) intact.
2. Production model weights & IRs intact.
3. Git status & HEAD recorded cleanly.
4. Timestamped backups preserved in scratch/phase6_stage6_backup_<ts>/.
5. Creates evaluation/uvh26/phase6/stage6/ directory and writes stage6_preflight.json + stage6_bug_audit.json.
"""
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
STAGE5_DIR = PHASE6_DIR / "stage5"
STAGE6_DIR = PHASE6_DIR / "stage6"
STAGE6_DIR.mkdir(parents=True, exist_ok=True)

SCRATCH_ROOT = Path(
    r"C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch"
)

sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE5_WORK))
from step1_preflight_stage4 import get_battery_status, sha256_file, verify_all_prior_stages  # noqa: E402
from step1_preflight_stage5 import verify_stage4_manifest  # noqa: E402


def verify_stage5_manifest() -> dict[str, Any]:
    s5 = json.loads((STAGE5_DIR / "stage5_integrity_manifest.json").read_text(encoding="utf-8"))
    dels = s5["stage5_deliverables"]
    mis, miss = [], []
    for rel, info in dels.items():
        p = STAGE5_DIR / rel
        if not p.exists():
            miss.append(rel)
        elif sha256_file(p) != str(info["sha256"]).upper():
            mis.append(rel)
    return {"checked": len(dels), "mismatches": mis, "missing": miss, "ok": not mis and not miss}


def snapshot_editable_and_protected(backup_dir: Path) -> dict[str, dict[str, Any]]:
    targets = [
        "backend/server.py",
        "src/pipeline.py",
        "src/ocr_engine.py",
        "src/object_tracker.py",
        "src/object_detector.py",
        "src/image_processor.py",
        "src/video_processor.py",
        "src/plate_detector.py",
        "src/accel_backend.py",
        "tests/test_intel_gpu_backend.py",
        "tests/test_ocr_phase_e.py",
        "tests/test_visionguard_api.py",
        "tests/test_f2_4_1_session_lifecycle.py",
        "tests/test_f2_4_2_cache_correctness.py",
        "tests/test_system.py",
        "evaluation/uvh26/phase6/_work/stage5/isolated_candidate_pipeline.py",
    ]
    backup_dir.mkdir(parents=True, exist_ok=True)
    snap: dict[str, dict[str, Any]] = {}
    for rel in targets:
        p = PROJ_ROOT / rel
        if p.exists():
            dst = backup_dir / (rel.replace("/", "__") + ".pre_stage6")
            shutil.copy2(p, dst)
            snap[rel] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "backup_path": str(dst),
            }
    return snap


def main() -> None:
    bat = get_battery_status()
    prior = verify_all_prior_stages()
    s4 = verify_stage4_manifest()
    s5 = verify_stage5_manifest()
    all_prod_ok = all(v["exists"] and v["matches_stage0_baseline"] for v in prior["production_assets"].values())
    all_ok = bool(
        prior["stage0"]["ok"]
        and prior["stage1"]["ok"]
        and prior["stage2"]["ok"]
        and prior["stage3"]["ok"]
        and s4["ok"]
        and s5["ok"]
        and all_prod_ok
        and prior["git_identical_to_stage0"]
    )

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJ_ROOT), text=True).strip()
    git_short = subprocess.check_output(["git", "status", "--short"], cwd=str(PROJ_ROOT), text=True)

    tz_ist = timezone(timedelta(hours=5, minutes=30))
    now_str = datetime.now(tz_ist).strftime("%Y%m%d_%H%M%S")
    backup_dir = SCRATCH_ROOT / f"phase6_stage6_backup_{now_str}"
    source_snap = snapshot_editable_and_protected(backup_dir)

    preflight = {
        "stage": "Phase 6 - Stage 6 Preflight Protection & Backup Manifest",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "power_state": bat,
        "git_head": git_head,
        "git_status_lines": [ln for ln in git_short.splitlines() if ln.strip()],
        "all_protected_checks_passed": all_ok,
        "protected_stages": {
            "stage0": prior["stage0"],
            "stage1": prior["stage1"],
            "stage2": prior["stage2"],
            "stage3": prior["stage3"],
            "stage4": s4,
            "stage5": s5,
        },
        "production_assets_unchanged": all_prod_ok,
        "production_assets": prior["production_assets"],
        "backup_dir": str(backup_dir),
        "source_snapshots_pre_stage6": source_snap,
    }
    (STAGE6_DIR / "stage6_preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")

    # Initial structured bug audit baseline covering every Section 2-6 task
    bug_audit = {
        "stage": "Phase 6 - Stage 6 Pre-Fix Bug & Defect Audit",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "backend_and_ocr_bugs": [
            {
                "id": "BUG-2.1",
                "task": "Task 2.1 Concurrent image upload race",
                "location": "backend/server.py:910-914",
                "symptom": "Concurrent /api/infer/image uploads with same filename overwrite shared path before load_image_bgr(), breaking test_intel_gpu_backend.py",
                "status": "CONFIRMED_OPEN",
            },
            {
                "id": "BUG-2.2",
                "task": "Task 2.2 Camera reset & reconnect leaks + negative elapsed",
                "location": "backend/server.py:268-272, 559-567, 1428-1435, 1497-1505 & src/object_tracker.py",
                "symptom": "reset_camera leaves _plate_by_track/_seen_classes_by_track/plate_records/alerts stale; reconnect at frame_idx>0 bypasses reset; backward frame_idx causes negative elapsed; multi-camera isolation missing",
                "status": "CONFIRMED_OPEN",
            },
            {
                "id": "BUG-2.3",
                "task": "Task 2.3 Frame-averaged OCR latency under-reporting",
                "location": "backend/server.py:808-812 & src/pipeline.py",
                "symptom": "Divides FrameResult.ocr_ms / ocr_calls_made once per frame instead of logging individual non-skipped recognize() latencies (under-reported p95 by ~21.6ms)",
                "status": "CONFIRMED_OPEN",
            },
            {
                "id": "BUG-2.4",
                "task": "Task 2.4 OCR success-rate conflates cached reads",
                "location": "backend/server.py:249-266, 635-652",
                "symptom": "ocr_success_rate divides confirmed_reads / total_plate_detections mixing repeated cached frame re-emissions with actual recognition attempts",
                "status": "CONFIRMED_OPEN",
            },
            {
                "id": "BUG-2.5",
                "task": "Task 2.5 Missing OCR execution stats in /api/health",
                "location": "backend/server.py:310-333, 855-864",
                "symptom": "_sync_hardware_state discards ocr_execution_stats (det_gpu_calls, rec_gpu_calls, cpu fallbacks, errors) provided by pipeline.get_system_info()",
                "status": "CONFIRMED_OPEN",
            },
            {
                "id": "BUG-3.1",
                "task": "Task 3.1 Warmup bucket accounting & CRNN batch vs slice mixup",
                "location": "src/ocr_engine.py:495-610, 1145-1165, 1440-1495",
                "symptom": "warmup() increments bucket_call_counts without engine counters; CRNN bucket_call_counts counts slices inside batch loop while gpu_bucket_calls counts batches",
                "status": "CONFIRMED_OPEN",
            },
            {
                "id": "BUG-3.2",
                "task": "Task 3.2 strict_gpu checks requested string vs GPU target",
                "location": "src/ocr_engine.py:965, 1058, 1600",
                "symptom": "Uses rt=='ov_gpu' / requested_ocr_runtime=='ov_gpu' instead of enforcing target=='GPU' or ocr_running_on_gpu under strict_gpu=True",
                "status": "CONFIRMED_OPEN",
            },
            {
                "id": "BUG-3.3",
                "task": "Task 3.3 Unbounded stationary-track OCR retries",
                "location": "src/object_tracker.py:129-265",
                "symptom": "Stationary unreadable/uncertain unchanged tracks keep retrying every ocr_interval//2 or 2*ocr_interval without a retry cap (resets on visual change)",
                "status": "CONFIRMED_OPEN",
            },
        ],
        "experimental_performance_bugs": [
            {
                "id": "PERF-4.1_4.2",
                "task": "Tasks 4.1 & 4.2 Vectorize D4Fix & optimize ByteTrack E3",
                "location": "evaluation/uvh26/phase6/_work/stage5/isolated_candidate_pipeline.py",
                "symptom": "Pure-Python O(N^2) loops & repeated torch<->numpy conversions slowed dense REF_P34 (126.5 dets/f) to 7.278 detector FPS / 5.609 combined FPS",
                "status": "CONFIRMED_OPEN",
            },
        ],
        "accuracy_and_training_readiness_blockers": [
            {
                "id": "DET-5",
                "task": "Section 5 Production YOLO26n & Pretrained UVH-26 Accuracy Defects",
                "symptom": "YOLO26n misses 3W/bicycles/distant (F1=0.2440); UVH-26 lacks person class, struggles with Mini-bus/Van/mAP75/heavy-occ/V6/V7 without V8+ training",
                "status": "INVESTIGATION_REQUIRED_NO_WEIGHT_SWAP",
            },
            {
                "id": "TRAIN-6",
                "task": "Section 6 Retraining & Environment Blockers",
                "symptom": "No V8+ dataset, local torch.cuda.is_available()=False, no YOLOv11-L teacher, no native NWD/Seesaw/Distill in Ultralytics 8.4.231, no standalone PyYAML in .venv-uvh-test",
                "status": "BLOCKED_NO_FULL_RETRAINING",
            },
        ],
    }
    (STAGE6_DIR / "stage6_bug_audit.json").write_text(json.dumps(bug_audit, indent=2), encoding="utf-8")

    print(f"STAGE 6 PREFLIGHT PASS={all_ok} | AC={bat['is_ac_power']} ({bat['EstimatedChargeRemaining']}%)")
    print(f"Protected: S0={prior['stage0']['checked']} S1={prior['stage1']['checked']} S2={prior['stage2']['checked']} S3={prior['stage3']['checked']} S4={s4['checked']} S5={s5['checked']}")
    print(f"ProdAssetsOK={all_prod_ok} | Backups={backup_dir} ({len(source_snap)} files)")
    assert all_ok, "Stage 6 preflight integrity check failed!"


if __name__ == "__main__":
    main()
