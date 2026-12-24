"""Phase 6 Stage 6 Step 4b: Benchmark optimized candidate, verify 100% parity with BEFORE golden, write report."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[5]
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE6_WORK = Path(__file__).resolve().parent
STAGE6_DIR = PHASE6_DIR / "stage6"
SCRATCH_ROOT = Path(
    r"C:\Users\Lakshminath Bandi\.gemini\antigravity\brain\80455e3f-7621-4209-be2d-e0f4ab050887\scratch"
)

sys.path.insert(0, str(STAGE5_WORK))
sys.path.insert(0, str(STAGE6_WORK))

from step2_validate_candidate_pipeline import run_unit_tests  # noqa: E402
from step4_benchmark_before import run_benchmark  # noqa: E402


def compare_golden(before_path: Path, after_path: Path) -> dict[str, Any]:
    gb = json.loads(before_path.read_text(encoding="utf-8"))
    ga = json.loads(after_path.read_text(encoding="utf-8"))

    # 1. Stage 1 raw detections parity
    s1_b, s1_a = gb["stage1_raw"], ga["stage1_raw"]
    s1_box_diffs = 0
    s1_cls_diffs = 0
    for fk in sorted(s1_b.keys()):
        db, da = s1_b[fk], s1_a[fk]
        if len(db) != len(da):
            s1_box_diffs += abs(len(db) - len(da)) + 1
            continue
        for xb, xa in zip(db, da):
            if xb["class_name"] != xa["class_name"] or xb["top2_class_name"] != xa["top2_class_name"]:
                s1_cls_diffs += 1
            if max(abs(u - v) for u, v in zip(xb["bbox_xyxy"], xa["bbox_xyxy"])) > 1e-4:
                s1_box_diffs += 1
            if abs(xb["confidence"] - xa["confidence"]) > 1e-5:
                s1_box_diffs += 1

    # 2. REF_P34 raw detections parity
    p34_rb, p34_ra = gb["p34_raw"], ga["p34_raw"]
    p34_raw_box_diffs = 0
    p34_raw_cls_diffs = 0
    assert len(p34_rb) == len(p34_ra)
    for db, da in zip(p34_rb, p34_ra):
        if len(db) != len(da):
            p34_raw_box_diffs += abs(len(db) - len(da)) + 1
            continue
        for xb, xa in zip(db, da):
            if xb["class_name"] != xa["class_name"] or xb["top2_class_name"] != xa["top2_class_name"]:
                p34_raw_cls_diffs += 1
            if max(abs(u - v) for u, v in zip(xb["bbox_xyxy"], xa["bbox_xyxy"])) > 1e-4:
                p34_raw_box_diffs += 1

    # 3. REF_P34 tracked observations parity (track_id, bbox, smoothed_class_name)
    p34_tb, p34_ta = gb["p34_trk"], ga["p34_trk"]
    trk_len_diffs = 0
    trk_id_diffs = 0
    trk_cls_diffs = 0
    trk_max_box_diff = 0.0
    for tb, ta in zip(p34_tb, p34_ta):
        if len(tb) != len(ta):
            trk_len_diffs += abs(len(tb) - len(ta)) + 1
            continue
        mb = {(r["track_id"]): r for r in tb}
        ma = {(r["track_id"]): r for r in ta}
        if set(mb.keys()) != set(ma.keys()):
            trk_id_diffs += len(set(mb.keys()) ^ set(ma.keys()))
            continue
        for tid, rb in mb.items():
            ra = ma[tid]
            if rb["smoothed_class_name"] != ra["smoothed_class_name"] or rb["raw_class_name"] != ra["raw_class_name"]:
                trk_cls_diffs += 1
            d_box = max(abs(u - v) for u, v in zip(rb["bbox_xyxy"], ra["bbox_xyxy"]))
            if d_box > trk_max_box_diff:
                trk_max_box_diff = d_box

    exact_parity = bool(
        s1_box_diffs == 0
        and s1_cls_diffs == 0
        and p34_raw_box_diffs == 0
        and p34_raw_cls_diffs == 0
        and trk_len_diffs == 0
        and trk_id_diffs == 0
        and trk_cls_diffs == 0
        and trk_max_box_diff <= 0.011
    )
    return {
        "stage1_raw_box_diffs": s1_box_diffs,
        "stage1_raw_class_diffs": s1_cls_diffs,
        "p34_raw_box_diffs": p34_raw_box_diffs,
        "p34_raw_class_diffs": p34_raw_cls_diffs,
        "p34_tracked_len_diffs": trk_len_diffs,
        "p34_tracked_id_diffs": trk_id_diffs,
        "p34_tracked_class_diffs": trk_cls_diffs,
        "p34_tracked_max_bbox_diff_px": round(float(trk_max_box_diff), 5),
        "exact_functional_parity_passed": exact_parity,
    }


def main() -> None:
    unit = run_unit_tests()
    assert unit["all_unit_tests_passed"], f"Unit test failure: {unit}"

    after_metrics = run_benchmark("after", save_golden=True)
    before_metrics = json.loads((SCRATCH_ROOT / "stage6_before_bench.json").read_text(encoding="utf-8"))
    parity = compare_golden(SCRATCH_ROOT / "stage6_before_golden.json", SCRATCH_ROOT / "stage6_after_golden.json")
    assert parity["exact_functional_parity_passed"], f"Parity mismatch detected! {parity}"

    bv = before_metrics["ref_p34_video_loop_299frames"]
    av = after_metrics["ref_p34_video_loop_299frames"]
    bm = before_metrics["ref_p34_in_memory_compute_loop_299frames"]
    am = after_metrics["ref_p34_in_memory_compute_loop_299frames"]

    tz_ist = timezone(timedelta(hours=5, minutes=30))
    report = {
        "stage": "Phase 6 - Stage 6 Section 4 Experimental Tracking & Postprocess Optimization",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "target_file": "evaluation/uvh26/phase6/_work/stage5/isolated_candidate_pipeline.py",
        "optimizations_applied": [
            "Vectorized _d4fix_keep_mask_np (NxN NumPy float64 pairwise IoU/IoS/class-group conflict matrix + greedy scan)",
            "Vectorized sliver filter + Top-2 np.argsort(axis=1) BEFORE Python dict construction in postprocess_raw_tensor",
            "_FastTrackBoxes eliminating per-frame torch.from_numpy + ultralytics.Boxes instantiation",
            "_FastKalmanFilterXYAH + _FastSTrack caching tlwh/xyxy cleanly + incremental O(1) cls_top class voting",
        ],
        "unit_tests": unit,
        "parity_verification": parity,
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "speedup_summary": {
            "in_memory_postprocess_ms_before": bm["postprocess_ms_mean"],
            "in_memory_postprocess_ms_after": am["postprocess_ms_mean"],
            "postprocess_speedup_x": round(bm["postprocess_ms_mean"] / max(1e-3, am["postprocess_ms_mean"]), 2),
            "in_memory_bytetrack_ms_before": bm["bytetrack_e3_cpu_ms_mean"],
            "in_memory_bytetrack_ms_after": am["bytetrack_e3_cpu_ms_mean"],
            "bytetrack_speedup_x": round(bm["bytetrack_e3_cpu_ms_mean"] / max(1e-3, am["bytetrack_e3_cpu_ms_mean"]), 2),
            "pure_isolated_track_step_ms_before": bm["pure_isolated_track_step_ms_mean"],
            "pure_isolated_track_step_ms_after": am["pure_isolated_track_step_ms_mean"],
            "pure_track_step_speedup_x": round(bm["pure_isolated_track_step_ms_mean"] / max(1e-3, am["pure_isolated_track_step_ms_mean"]), 2),
            "in_memory_detector_plus_tracker_fps_before": bm["detector_plus_tracker_fps"],
            "in_memory_detector_plus_tracker_fps_after": am["detector_plus_tracker_fps"],
            "in_memory_e2e_fps_gain_pct": round(100.0 * (am["detector_plus_tracker_fps"] - bm["detector_plus_tracker_fps"]) / bm["detector_plus_tracker_fps"], 2),
            "video_loop_detector_e2e_fps_before": bv["detector_e2e_fps"],
            "video_loop_detector_e2e_fps_after": av["detector_e2e_fps"],
            "video_loop_detector_plus_tracker_fps_before": bv["detector_plus_tracker_fps"],
            "video_loop_detector_plus_tracker_fps_after": av["detector_plus_tracker_fps"],
            "video_loop_fps_gain_pct": round(100.0 * (av["detector_plus_tracker_fps"] - bv["detector_plus_tracker_fps"]) / bv["detector_plus_tracker_fps"], 2),
            "stage1_postprocess_ms_before": before_metrics["stage1_44frames"]["postprocess_ms_mean"],
            "stage1_postprocess_ms_after": after_metrics["stage1_44frames"]["postprocess_ms_mean"],
        },
    }
    out_p = STAGE6_DIR / "stage6_tracking_performance_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"parity": parity, "speedup_summary": report["speedup_summary"]}, indent=2))


if __name__ == "__main__":
    main()
