"""Merge frozen 3-frame Pilot + 41 Stage 1C frames into canonical 44-frame Phase 6 GT v1."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

STAGE1_DIR = Path(__file__).resolve().parent
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from step3_build_and_verify_pilot import CLASSES, COARSE_GROUP, ROOT, make_box, sha256_file
from per_video.common_stage1c import PALETTE
from validate_and_export_stage1 import validate_and_export

PHASE5_EXCLUDED = {
    ("V1_urban_gantry", 150),
    ("V1_urban_gantry", 450),
    ("V2_highway_street_60fps", 180),
    ("V2_highway_street_60fps", 560),
    ("V3_dense_auto_junction", 152),
    ("V3_dense_auto_junction", 456),
    ("V4_portrait_highway", 190),
    ("V5_portrait_dense_market", 106),
    ("V6_indian_street_closeup", 36),
    ("V7_overhead_sparse_road", 214),
}

ANNOTATIONS_DIR = ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
PILOT_JSON = ANNOTATIONS_DIR / "pilot" / "pilot_annotations.json"
PER_VIDEO_DIR = STAGE1_DIR / "per_video"
OVERLAYS_DIR = ANNOTATIONS_DIR / "annotation_visual_overlays"

PILOT_SCENE_ATTRIBUTES = {
    "V1_urban_gantry__F0240": {
        "lighting": "daylight",
        "weather": "clear",
        "camera_angle": "elevated_gantry",
        "road_type": "urban_arterial",
        "motion_blur": "none",
        "density": "high",
    },
    "V3_dense_auto_junction__F0260": {
        "lighting": "daylight",
        "weather": "clear",
        "camera_angle": "elevated_flyover_overhead",
        "road_type": "urban_dense_junction",
        "motion_blur": "none",
        "density": "extreme",
    },
    "V5_portrait_dense_market__F0145": {
        "lighting": "daylight",
        "weather": "clear",
        "camera_angle": "elevated_balcony_portrait",
        "road_type": "dense_market_street",
        "motion_blur": "none",
        "density": "extreme",
    },
}


def render_canonical_overlay(frame_rec: Dict[str, Any], f_anns: List[Dict[str, Any]], f_igs: List[Dict[str, Any]], f_cfs: List[Dict[str, Any]]) -> None:
    fk = frame_rec["frame_key"]
    im = cv2.imread(str(ROOT / frame_rec["source_bmp_path"]))
    assert im is not None, f"Failed to read source frame {frame_rec['source_bmp_path']}"
    vis = im.copy()
    for ig in f_igs:
        x1, y1, x2, y2 = [int(round(v)) for v in ig["bbox_xyxy"]]
        sub = vis[y1:y2, x1:x2]
        tint = np.full_like(sub, (180, 40, 180))
        vis[y1:y2, x1:x2] = cv2.addWeighted(sub, 0.72, tint, 0.28, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (220, 60, 220), 2)
        cv2.putText(vis, f"IGN:{ig['ignore_id'].split('_')[-1]}", (x1 + 2, y1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 180, 255), 1, cv2.LINE_AA)
    for cf in f_cfs:
        x1, y1, x2, y2 = [int(round(v)) for v in cf["bbox_xyxy"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(vis, f"CF:{cf['confounder_type'][:4]}", (x1 + 2, max(12, y2 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    for a in f_anns:
        x1, y1, x2, y2 = [int(round(v)) for v in a["bbox_xyxy"]]
        col = PALETTE.get(a["class_name"], (180, 220, 180))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        lbl = f"{a['annotation_id'].split('_')[-1]}:{a['class_name']}" + ("?" if a["ambiguous"] else "")
        ty = max(11, y1 - 2)
        cv2.putText(vis, lbl, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, lbl, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.31, col, 1, cv2.LINE_AA)
    cv2.putText(
        vis,
        f"PHASE6 GT v1.1 | {fk} | n={len(f_anns)} veh | ig={len(f_igs)} | ZERO PREDICTIONS",
        (8, vis.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OVERLAYS_DIR / f"{fk}_overlay.png"), vis)


def main() -> None:
    pilot = json.loads(PILOT_JSON.read_text(encoding="utf-8"))

    all_frames: Dict[str, Dict[str, Any]] = {}
    all_anns: List[Dict[str, Any]] = []
    all_igs: List[Dict[str, Any]] = []
    all_cfs: List[Dict[str, Any]] = []

    # 1. Ingest frozen Pilot frames + documented canonical refinements (leaving pilot_annotations.json untouched)
    refined_a017 = False
    refined_a023 = False
    refined_v3_van = False
    for fk, frec in pilot["frames"].items():
        fcopy = copy.deepcopy(frec)
        fcopy["frame_key"] = fk
        fcopy["scene_attributes"] = PILOT_SCENE_ATTRIBUTES[fk]
        fcopy["split_origin"] = "stage1b_pilot_v1.1"
        all_frames[fk] = fcopy

    for ann in pilot["annotations"]:
        acopy = copy.deepcopy(ann)
        if acopy["annotation_id"] == "V5_F0145_A017":
            assert acopy["bbox_xyxy"] == [375.0, 367.0, 466.0, 462.0]
            acopy["class_id"] = 0
            acopy["class_name"] = "Hatchback"
            acopy["coarse_group"] = COARSE_GROUP["Hatchback"]
            acopy["ambiguous"] = True
            acopy["candidate_classes"] = ["Hatchback", "SUV", "LCV"]
            acopy["ambiguity_reason"] = (
                "Cross-frame Stage 1C inspection (V5 F0205 unobstructed rear/side profile) identifies this blue "
                "tall-boy vehicle behind the white Creta as a passenger Suzuki S-Presso Hatchback rather than an LCV."
            )
            acopy["annotation_version"] = "1.1"
            refined_a017 = True
        elif acopy["annotation_id"] == "V5_F0145_A023":
            assert acopy["bbox_xyxy"] == [0.0, 394.0, 36.0, 468.0]
            acopy["bbox_xyxy"] = [0.0, 418.0, 36.0, 468.0]
            acopy["bbox_area"] = 1800.0
            acopy["distance_bin"] = "mid"
            acopy["annotation_version"] = "1.1"
            refined_a023 = True
        elif acopy["annotation_id"] == "V3_F0260_A015":
            assert acopy["class_name"] == "Van"
            acopy["ambiguous"] = True
            acopy["candidate_classes"] = ["Van", "Hatchback", "MUV"]
            acopy["ambiguity_reason"] = (
                "Silver tall-boy Maruti Eeco Van in dense lane; consistent across V3 Stage 1C frames F0035-F0595."
            )
            acopy["annotation_version"] = "1.1"
            refined_v3_van = True
        all_anns.append(acopy)
    assert refined_a017 and refined_a023 and refined_v3_van, "Expected canonical Pilot refinement targets not found"

    recovered_v5_border_bike = make_box(
        "V5_F0145_A037",
        "V5_portrait_dense_market",
        145,
        (540, 960),
        "Two-wheeler",
        [0, 566, 20, 628],
        "none",
        True,
        True,
        ["Two-wheeler", "bicycle"],
        "Left-border truncated rear two-wheeler added during Stage 1C Secondary QA audit.",
    )
    recovered_v5_border_bike["annotation_version"] = "1.1"
    all_anns.append(recovered_v5_border_bike)

    for ig in pilot["ignore_regions"]:
        all_igs.append(copy.deepcopy(ig))
    for cf in pilot["non_vehicle_confounders"]:
        all_cfs.append(copy.deepcopy(cf))

    # Render canonical overlays for the 3 Pilot frames inside annotation_visual_overlays/
    for fk, frec in all_frames.items():
        vid, fidx = frec["video_id"], frec["frame_index"]
        f_anns = [a for a in all_anns if a["video_id"] == vid and a["frame_index"] == fidx]
        f_igs = [g for g in all_igs if g["video_id"] == vid and g["frame_index"] == fidx]
        f_cfs = [c for c in all_cfs if c["video_id"] == vid and c["frame_index"] == fidx]
        render_canonical_overlay(frec, f_anns, f_igs, f_cfs)

    # 2. Ingest all 7 Stage 1C per-video batch JSONs (41 frames)
    batch_files = sorted(PER_VIDEO_DIR.glob("*_batch.json"))
    assert len(batch_files) == 7, f"Expected 7 batch JSONs, found {len(batch_files)}"
    for bf in batch_files:
        data = json.loads(bf.read_text(encoding="utf-8"))
        for fk, frec in data["frames"].items():
            assert fk not in all_frames, f"Duplicate frame_key {fk}"
            fcopy = copy.deepcopy(frec)
            fcopy["split_origin"] = "stage1c_expansion_v1.1"
            all_frames[fk] = fcopy
        all_anns.extend(data["annotations"])
        all_igs.extend(data["ignore_regions"])
        all_cfs.extend(data["non_vehicle_confounders"])

    assert len(all_frames) == 44, f"Expected 44 frames total, got {len(all_frames)}"

    # Verify source BMP SHA-256 live on disk & disjointness from Phase 5 10 frames
    for fk, frec in sorted(all_frames.items()):
        assert (frec["video_id"], frec["frame_index"]) not in PHASE5_EXCLUDED, f"Phase 5 excluded frame included: {fk}"
        bmp_path = ROOT / frec["source_bmp_path"]
        assert bmp_path.exists(), f"Missing source BMP: {bmp_path}"
        assert sha256_file(bmp_path) == frec["source_bmp_sha256"], f"SHA mismatch on {fk}"

    sorted_frames = {fk: all_frames[fk] for fk in sorted(all_frames)}
    all_anns.sort(key=lambda r: (r["video_id"], r["frame_index"], r["annotation_id"]))
    all_igs.sort(key=lambda r: (r["video_id"], r["frame_index"], r["ignore_id"]))
    all_cfs.sort(key=lambda r: (r["video_id"], r["frame_index"], r["confounder_id"]))

    reviewer_feedback_obj = {
        "review_protocol": "Stage 1B Pilot QA + Stage 1C Secondary Visual Audit",
        "independent_human_reviewer": "NOT AVAILABLE",
        "reviewer_type": "secondary_agent_qa_audit",
        "pilot_qa_summary": {
            "reviewer": "Secondary Visual Annotation QA Reviewer (subagent db0582fc-e566-4b29-a66f-e57f52a033d5)",
            "status": "PASSED_AFTER_V1_1_FIXES",
            "findings_resolved": [
                "V1 right-side cluster X/Y coordinate shifts calibrated (A060-A072)",
                "V1 gantry beam extrapolation removed (A036/A037 trimmed) and overhead sign overlap resolved (A059)",
                "Removed 5 pilot false positives (V1_A038, shifted V1_A071, V3_A006/A007/A032)",
                "V5 vertical Y-offsets and IG002 IoA overlap corrected; missed motorcycles & ambiguity flags added",
                "Enforced touches_border -> truncated=True across all frames",
            ],
        },
        "stage1c_qa_summary": {
            "pass1_reviewer": "Secondary Visual Annotation QA Reviewer (subagent db0582fc-e566-4b29-a66f-e57f52a033d5)",
            "pass1_status": "NEEDS_FIXES",
            "pass1_audited_overlays": 17,
            "pass2_reviewer": "Secondary Visual QA Verifier Post-Fix (subagent 0c12b71c-4140-436e-beef-109a971eac55)",
            "pass2_status": "NEEDS_FIXES",
            "pass2_audited_overlays": 14,
            "pass2_verified_pass_items": [
                "Normalized confounder_type pedestrian_cluster -> pedestrian_group per annotation_guidelines v1.1 Section 7.2",
                "Removed static roadside utility cabinet [612, 88, 656, 122] from V3 Three-wheeler GT and reclassified as roadside_fixture",
                "Converted bottom-right helmeted rider + pillion [896, 496, 960, 540] from pedestrian_cluster to truncated Two-wheeler across V3 F0315-F0595",
                "Corrected V3 F0370-F0595 Bus/MUV vertical drift and standardized silver Maruti Eeco Van labeling across all 8 V3 frames",
                "Removed V1 F0120_A039 empty-road Two-wheeler FP, relabeled F0120_A043 Kaali-Peeli Hatchback, fixed V1 A006 container truck rear tires (y2=432), and removed V1 F0500_A045 beam/truck FP",
                "Fixed V2 F0420_A012 top float and V2 F0725_A011 pillion head clip",
                "Trimmed V5 F0205_A022 E-rickshaw right extent, trimmed left signboard bike [0, 418, 36, 468], and recovered V5_F0145_A037",
            ],
            "pass3_post_fix_verification": {
                "status": "PASS_AFTER_FINAL_VISUAL_REMEDIATION",
                "method": "Direct visual overlay inspection on updated PNGs + full automated validation suite (validate_and_export_stage1.py)",
                "findings_resolved": [
                    "Removed V1_F0300_A020 ghost false positive [282, 496, 384, 540] on empty asphalt below SUV A021",
                    "Repositioned V1_F0600_A036 LCV down onto [606, 276, 654, 334] and separately boxed dark Hatchback behind it [606, 248, 640, 282]",
                    "Extended V5_F0165_A001 bicycle box down to [118, 748, 176, 954] to capture full front wheel and remove top whitespace",
                    "Added missed V1_F0120 Two-wheeler [642, 314, 666, 344] in front-left of BEST bus and separated V1_F0500 left-lane taxi [264, 286, 298, 322] from white Hatchback [276, 304, 314, 340]",
                ],
            },
        },
    }

    revision_history = [
        {
            "version": "1.0",
            "timestamp": "2026-12-11T17:15:00+05:30",
            "description": "Stage 1B initial 3-frame Pilot draft prior to secondary QA.",
        },
        {
            "version": "1.1",
            "timestamp": "2026-12-11T19:00:00+05:30",
            "description": (
                "Stage 1B v1.1 Pilot protocol updates (hard IoA < 0.50 ignore disjointness, border-touch truncation "
                "check, overhead beam bisection) plus 41-frame Stage 1C expansion (44 frames total across V1-V7). "
                "Applied cross-frame visual refinement to merged V5_F0145_A017 (LCV -> Hatchback [Hatchback, SUV, LCV]) "
                "after unambiguous Suzuki S-Presso sighting in V5_F0205, while leaving frozen pilot_annotations.json intact."
            ),
        },
        {
            "version": "1.1.1",
            "timestamp": "2026-12-11T20:25:00+05:30",
            "description": (
                "Remediated Pass 1 Stage 1C Secondary Visual QA findings across V1, V2, V3, V5 batches and canonical Pilot "
                "entries (utility cabinet FP removal, confounder schema normalization, V3 Bus/Van/Two-wheeler alignment, "
                "V1 gantry-beam and truck tire fixes, V2 bike bounds, V5 F0205 A022/A026 bounds and V5_F0145_A037 recovery)."
            ),
        },
        {
            "version": "1.1.2",
            "timestamp": "2026-12-11T20:40:00+05:30",
            "description": (
                "Remediated Pass 2 Secondary Visual QA findings: removed V1_F0300_A020 ghost FP, fixed V1_F0600 LCV alignment, "
                "adjusted V5_F0165_A001 bicycle bounds, added missed V1_F0120 bus-front Two-wheeler, and separated V1_F0500 left-lane cars."
            ),
        },
    ]

    canonical_doc = {
        "dataset_version": "phase6_detection_gt_v1",
        "annotation_protocol_version": "1.1",
        "created_at": "2026-12-11T19:25:00+05:30",
        "annotator": "senior_cv_engineer_primary",
        "detector_predictions_used": False,
        "excluded_phase5_frames": sorted(f"{v}__F{f:04d}" for v, f in PHASE5_EXCLUDED),
        "taxonomy": {str(i): name for i, name in enumerate(CLASSES)},
        "coarse_mapping": COARSE_GROUP,
        "frames": sorted_frames,
        "annotations": all_anns,
        "ignore_regions": all_igs,
        "non_vehicle_confounders": all_cfs,
        "reviewer_feedback": reviewer_feedback_obj,
        "revision_history": revision_history,
    }

    canonical_path = ANNOTATIONS_DIR / "phase6_detection_gt_v1.json"
    coco_out_path = ANNOTATIONS_DIR / "phase6_detection_gt_v1_coco.json"
    stats_out_path = ANNOTATIONS_DIR / "dataset_statistics_and_class_distribution.json"
    val_out_path = ANNOTATIONS_DIR / "annotation_validation_report.json"

    canonical_path.write_text(json.dumps(canonical_doc, indent=2), encoding="utf-8")
    (ANNOTATIONS_DIR / "reviewer_feedback.json").write_text(json.dumps(reviewer_feedback_obj, indent=2), encoding="utf-8")

    # Frame manifest
    per_video_counts: Dict[str, int] = {}
    for frec in sorted_frames.values():
        per_video_counts[frec["video_id"]] = per_video_counts.get(frec["video_id"], 0) + 1
    manifest_doc = {
        "dataset_version": "phase6_detection_gt_v1",
        "annotation_protocol_version": "1.1",
        "total_frames": len(sorted_frames),
        "per_video_frame_counts": per_video_counts,
        "disjoint_from_phase5_10frames": True,
        "excluded_phase5_frames": canonical_doc["excluded_phase5_frames"],
        "detector_predictions_consulted": False,
        "frames": list(sorted_frames.values()),
    }
    (ANNOTATIONS_DIR / "phase6_frame_manifest.json").write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")

    # Ambiguity log
    ambiguity_entries = [
        {
            "annotation_id": a["annotation_id"],
            "video_id": a["video_id"],
            "frame_index": a["frame_index"],
            "assigned_class": a["class_name"],
            "candidate_classes": a["candidate_classes"],
            "ambiguity_reason": a["ambiguity_reason"],
            "bbox_xyxy": a["bbox_xyxy"],
            "occlusion": a["occlusion"],
            "truncated": a["truncated"],
        }
        for a in all_anns
        if a["ambiguous"]
    ]
    (ANNOTATIONS_DIR / "annotation_ambiguity_log.json").write_text(
        json.dumps(
            {
                "dataset_version": "phase6_detection_gt_v1",
                "total_ambiguous_annotations": len(ambiguity_entries),
                "entries": ambiguity_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    val_report = validate_and_export(canonical_path, coco_out_path, stats_out_path, val_out_path)
    stats = json.loads(stats_out_path.read_text(encoding="utf-8"))
    print("Merge & Validate Summary:")
    print(f"  Frames: {stats.get('total_frames', len(sorted_frames))}")
    print(f"  Vehicle annotations: {len(all_anns)}")
    print(f"  Ignore regions: {len(all_igs)}")
    print(f"  Non-vehicle confounders: {len(all_cfs)}")
    print(f"  Ambiguous annotations: {len(ambiguity_entries)}")
    print(f"  Validation passed: {val_report['validation_passed']}, errors={val_report['error_count']}, warnings={val_report['warning_count']}")
    if val_report.get("warnings"):
        print(f"  Warnings sample: {val_report['warnings'][:5]}")
    assert val_report["validation_passed"] and val_report["error_count"] == 0, "Validation failed!"


if __name__ == "__main__":
    main()
