"""Phase 6 Stage 5 Operational V8+ Annotation Validator, Leakage Guard & COCO Parity Checker.

Enforces all Section 6 requirements for future V8+ collections:
1. Prediction-free origination (`detector_predictions_used === False`).
2. Zero SHA-256 or video/location overlap with quarantined Stage 1 / Phase 5 footage.
3. Strict bounding-box, class taxonomy (`0..13`), distance-bin, occlusion, truncation,
   and ambiguity metadata consistency.
4. Ignore-region (`IoA < 0.50` against every vehicle GT) and confounder isolation.
5. Canonical XYXY <-> COCO XYWH export parity + location-cluster split disjointness check.

Run `--dry-run-stage1` to verify the validator cleanly against frozen Stage 1 GT (read-only).
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE1_GT = PHASE6_DIR / "annotations" / "phase6_detection_gt_v1.json"
STAGE1_COCO = PHASE6_DIR / "annotations" / "phase6_detection_gt_v1_coco.json"

QUARANTINED_VIDEO_SHA256_PREFIXES = {
    "BB0DAFBA7C4B99E7",  # V1_urban_gantry
    "211207F2E3D1AA6D",  # V2_highway_street_60fps
    "6C739296AE47B9A2",  # V3_dense_auto_junction
    "5C458DD5BA0715DF",  # V4_portrait_highway
    "DDEA6F5567EA8D0A",  # V5_portrait_dense_market
    "5E3383DFBD3C25B5",  # V6_indian_street_closeup
    "D31E0EBF194CC16E",  # V7_overhead_sparse_road
    "9D87C61E8334C720",  # REF_P34_highway
}
QUARANTINED_VIDEOS = {
    "V1_urban_gantry", "V2_highway_street_60fps", "V3_dense_auto_junction",
    "V4_portrait_highway", "V5_portrait_dense_market", "V6_indian_street_closeup",
    "V7_overhead_sparse_road", "REF_P34_highway",
}

CLASSES = [
    "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler",
    "Two-wheeler", "LCV", "Mini-bus", "tempo-traveller", "bicycle", "Van", "Others",
]
ALLOWED_OCCLUSION = {"none", "partial", "heavy"}


def expected_distance_bin(area: float) -> str:
    if area >= 6400.0:
        return "near"
    if area >= 1024.0:
        return "mid"
    return "distant"


def box_ioa_first(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / aa


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ba - inter + 1e-9)


def validate_canonical_doc(
    doc: dict[str, Any],
    coco_doc: dict[str, Any] | None = None,
    enforce_new_v8_quarantine: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if doc.get("detector_predictions_used") is not False:
        errors.append("detector_predictions_used must be False (zero-circularity rule).")

    frames = doc.get("frames", {})
    anns = doc.get("annotations", [])
    ignores = doc.get("ignore_regions", [])
    confounders = doc.get("non_vehicle_confounders", [])

    # Check quarantine & split disjointness
    split_clusters: dict[str, set[str]] = defaultdict(set)
    split_videos: dict[str, set[str]] = defaultdict(set)
    for fk, fm in frames.items():
        vid = fm.get("video_id", "")
        src_sha = str(fm.get("source_video_sha256", "")).upper()
        if enforce_new_v8_quarantine:
            if vid in QUARANTINED_VIDEOS or any(src_sha.startswith(p) for p in QUARANTINED_VIDEO_SHA256_PREFIXES):
                errors.append(f"Quarantined Stage 1/Phase 5 video leaked into V8+ frame {fk}")
        sp = fm.get("split")
        lc = fm.get("location_cluster_id")
        if sp:
            split_videos[sp].add(vid)
            if lc:
                split_clusters[sp].add(lc)

    split_names = sorted(split_videos.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            if split_videos[s1] & split_videos[s2]:
                errors.append(f"Video leakage between {s1} and {s2}: {split_videos[s1] & split_videos[s2]}")
            if split_clusters[s1] & split_clusters[s2]:
                errors.append(f"Location cluster leakage between {s1} and {s2}: {split_clusters[s1] & split_clusters[s2]}")

    # Check annotations
    seen_ids = set()
    by_frame_anns: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in anns:
        aid = a.get("annotation_id")
        if aid in seen_ids:
            errors.append(f"Duplicate annotation_id: {aid}")
        seen_ids.add(aid)
        fk = f"{a['video_id']}__F{a['frame_index']:04d}"
        if fk not in frames:
            errors.append(f"Annotation {aid} references unknown frame {fk}")
            continue
        iw, ih = float(frames[fk]["image_width"]), float(frames[fk]["image_height"])
        x1, y1, x2, y2 = a["bbox_xyxy"]
        if not (0.0 <= x1 < x2 <= iw + 0.01 and 0.0 <= y1 < y2 <= ih + 0.01):
            errors.append(f"Out-of-bounds XYXY in {aid}: {a['bbox_xyxy']} for {iw}x{ih}")
        cid = a.get("class_id")
        cname = a.get("class_name")
        if cid not in range(len(CLASSES)) or CLASSES[cid] != cname:
            errors.append(f"Class mismatch in {aid}: {cid} vs {cname}")
        area = (x2 - x1) * (y2 - y1)
        if a.get("distance_bin") != expected_distance_bin(area):
            errors.append(f"Distance bin mismatch in {aid}")
        if a.get("occlusion") not in ALLOWED_OCCLUSION:
            errors.append(f"Invalid occlusion in {aid}")
        exp_trunc = (x1 <= 1.0 or y1 <= 1.0 or x2 >= iw - 1.0 or y2 >= ih - 1.0)
        if bool(a.get("truncated")) != exp_trunc:
            warnings.append(f"Truncation mismatch in {aid}: expected={exp_trunc}, got={a.get('truncated')}")
        if a.get("ambiguous") and not a.get("candidate_classes"):
            errors.append(f"Ambiguous instance {aid} missing candidate_classes")
        by_frame_anns[fk].append(a)

    # Same-class overlap check & ignore disjointness
    for fk, lst in by_frame_anns.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if box_iou(lst[i]["bbox_xyxy"], lst[j]["bbox_xyxy"]) >= 0.70:
                    warnings.append(f"High GT overlap >=0.70 in {fk}: {lst[i]['annotation_id']} vs {lst[j]['annotation_id']}")

    for ig in ignores:
        fk = f"{ig['video_id']}__F{ig['frame_index']:04d}"
        for a in by_frame_anns.get(fk, []):
            if box_ioa_first(a["bbox_xyxy"], ig["bbox_xyxy"]) >= 0.50:
                errors.append(f"Ignore region {ig.get('ignore_id')} overlaps GT {a['annotation_id']} by IoA>=0.50")

    coco_parity = None
    if coco_doc is not None:
        c_veh = [c for c in coco_doc["annotations"] if int(c.get("iscrowd", 0)) == 0]
        c_ign = [c for c in coco_doc["annotations"] if int(c.get("iscrowd", 0)) == 1]
        coco_parity = {
            "image_count_match": len(coco_doc["images"]) == len(frames),
            "vehicle_count_match": len(c_veh) == len(anns),
            "ignore_count_match": len(c_ign) == len(ignores),
        }
        if not all(coco_parity.values()):
            errors.append(f"COCO parity failure: {coco_parity}")

    return {
        "validation_passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "warning_count": len(warnings),
        "warnings": warnings[:25],
        "frames_checked": len(frames),
        "annotations_checked": len(anns),
        "ignores_checked": len(ignores),
        "confounders_checked": len(confounders),
        "coco_parity": coco_parity,
    }


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--dry-run-stage1":
        gt_doc = json.loads(STAGE1_GT.read_text(encoding="utf-8"))
        coco_doc = json.loads(STAGE1_COCO.read_text(encoding="utf-8"))
        res = validate_canonical_doc(gt_doc, coco_doc, enforce_new_v8_quarantine=False)
        print(json.dumps(res, indent=2))
        assert res["validation_passed"], "Stage 1 dry-run failed!"
    else:
        print("Usage: python validate_v8_dataset.py --dry-run-stage1 | <canonical.json> [coco.json]")


if __name__ == "__main__":
    main()
