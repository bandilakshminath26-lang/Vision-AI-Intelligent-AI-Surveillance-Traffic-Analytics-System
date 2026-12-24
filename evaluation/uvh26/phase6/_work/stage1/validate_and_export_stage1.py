"""Stage 1 Validator, Statistics Reporter & Canonical-to-COCO Exporter.

Validates every structural, geometric, taxonomic, and provenance rule required
by Phase 6 Section 9 & Section 10, converts canonical XYXY annotations to
COCO XYWH JSON, verifies roundtrip consistency, and computes dataset statistics.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
PHASE5_GT = ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "annotations" / "manual_gt_annotations.json"

CLASSES = [
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "tempo-traveller",
    "bicycle",
    "Van",
    "Others",
]
NAME_TO_ID = {n: i for i, n in enumerate(CLASSES)}

COARSE_GROUP = {
    "Hatchback": "passenger_vehicle",
    "Sedan": "passenger_vehicle",
    "SUV": "passenger_vehicle",
    "MUV": "passenger_vehicle",
    "Van": "passenger_vehicle",
    "Bus": "heavy_commercial",
    "Truck": "heavy_commercial",
    "LCV": "heavy_commercial",
    "Mini-bus": "heavy_commercial",
    "tempo-traveller": "heavy_commercial",
    "Three-wheeler": "three_wheeler",
    "Two-wheeler": "two_wheeler",
    "bicycle": "two_wheeler",
    "Others": "others",
}

REQUIRED_ANN_FIELDS = [
    "annotation_id",
    "video_id",
    "frame_index",
    "image_width",
    "image_height",
    "bbox_xyxy",
    "class_id",
    "class_name",
    "coarse_group",
    "distance_bin",
    "occlusion",
    "truncated",
    "ambiguous",
    "candidate_classes",
    "ambiguity_reason",
    "annotation_source",
    "annotator",
    "annotated_at",
    "annotation_version",
]


def expected_distance_bin(area: float) -> str:
    if area >= 6400.0:
        return "near"
    if area >= 1024.0:
        return "mid"
    return "distant"


def iou_xyxy(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ba - inter + 1e-9)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest().upper()


def validate_and_export(canonical_path: Path, coco_out_path: Path, stats_out_path: Path, val_out_path: Path) -> Dict[str, Any]:
    doc = json.loads(canonical_path.read_text(encoding="utf-8"))
    p5_doc = json.loads(PHASE5_GT.read_text(encoding="utf-8"))
    p5_keys = set(p5_doc.get("frames", {}).keys())

    frames = doc.get("frames", {})
    anns = doc.get("annotations", [])
    ignores = doc.get("ignore_regions", [])
    confounders = doc.get("non_vehicle_confounders", [])

    errors: List[str] = []
    warnings: List[str] = []

    if doc.get("detector_predictions_used") is not False:
        errors.append("detector_predictions_used must be False.")

    # Validate frame disjointness vs Phase 5 (normalize F0150 vs F150)
    p5_norm = {(k.split("__F")[0], int(k.split("__F")[1])) for k in p5_keys}
    for fk, fm in frames.items():
        pair = (fm["video_id"], int(fm["frame_index"]))
        if pair in p5_norm:
            errors.append(f"Frame {fk} overlaps Phase 5 excluded 10-frame GT set!")
        bmp_p = ROOT / fm["source_bmp_path"]
        if not bmp_p.exists():
            errors.append(f"Missing source BMP: {fm['source_bmp_path']}")

    seen_ids = set()
    by_frame: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for a in anns:
        for fld in REQUIRED_ANN_FIELDS:
            if fld not in a:
                errors.append(f"Missing field {fld} on {a.get('annotation_id')}")
        aid = a["annotation_id"]
        if aid in seen_ids:
            errors.append(f"Duplicate annotation_id: {aid}")
        seen_ids.add(aid)

        fk = f"{a['video_id']}__F{int(a['frame_index']):04d}"
        if fk not in frames:
            errors.append(f"{aid}: frame {fk} missing in frames metadata")
            continue

        fm = frames[fk]
        if a["image_width"] != fm["image_width"] or a["image_height"] != fm["image_height"]:
            errors.append(f"{aid}: image dimensions mismatch frame metadata")

        x1, y1, x2, y2 = a["bbox_xyxy"]
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            errors.append(f"{aid}: non-positive width/height ({bw}, {bh})")
        if x1 < 0 or y1 < 0 or x2 > fm["image_width"] or y2 > fm["image_height"]:
            errors.append(f"{aid}: bbox out of frame bounds {a['bbox_xyxy']}")
        if bw < 5.0 or bh < 5.0:
            warnings.append(f"{aid}: tiny box {bw:.1f}x{bh:.1f} px")
        if bw * bh > 0.70 * fm["image_width"] * fm["image_height"]:
            warnings.append(f"{aid}: huge box >70% of frame area")

        area = bw * bh
        exp_bin = expected_distance_bin(area)
        if a["distance_bin"] != exp_bin:
            errors.append(f"{aid}: distance_bin={a['distance_bin']} expected {exp_bin} (area={area:.1f})")

        cid = a["class_id"]
        cname = a["class_name"]
        if cid not in range(14) or CLASSES[cid] != cname:
            errors.append(f"{aid}: invalid class mapping {cid}:{cname}")
        if a["coarse_group"] != COARSE_GROUP.get(cname):
            errors.append(f"{aid}: invalid coarse_group {a['coarse_group']} for {cname}")
        if a["occlusion"] not in ("none", "partial", "heavy"):
            errors.append(f"{aid}: invalid occlusion {a['occlusion']}")
        if not isinstance(a["truncated"], bool) or not isinstance(a["ambiguous"], bool):
            errors.append(f"{aid}: truncated/ambiguous must be bool")
        if a["ambiguous"] and (not a["candidate_classes"] or not a["ambiguity_reason"]):
            errors.append(f"{aid}: ambiguous=True without candidate_classes or ambiguity_reason")
        if a["annotation_source"] != "independent_manual_from_scratch":
            errors.append(f"{aid}: invalid annotation_source {a['annotation_source']}")

        w_img, h_img = float(fm["image_width"]), float(fm["image_height"])
        touches_border = (x1 <= 1.0) or (y1 <= 1.0) or (x2 >= w_img - 1.0) or (y2 >= h_img - 1.0)
        if touches_border and not a["truncated"]:
            errors.append(f"{aid}: bbox {a['bbox_xyxy']} touches frame border ({w_img:.0f}x{h_img:.0f}) yet truncated=False")

        by_frame[fk].append(a)

    ignores_by_frame: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ig in ignores:
        fk_ig = f"{ig['video_id']}__F{int(ig['frame_index']):04d}"
        ignores_by_frame[fk_ig].append(ig)

    ignore_gt_conflicts = []
    for fk, flist in by_frame.items():
        for ig in ignores_by_frame.get(fk, []):
            ix1, iy1, ix2, iy2 = ig["bbox_xyxy"]
            for a in flist:
                ax1, ay1, ax2, ay2 = a["bbox_xyxy"]
                inter = max(0.0, min(ax2, ix2) - max(ax1, ix1)) * max(0.0, min(ay2, iy2) - max(ay1, iy1))
                aa = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
                ioa = inter / aa
                if ioa >= 0.50:
                    errors.append(f"{a['annotation_id']} overlaps {ig['ignore_id']} with IoA={ioa:.3f} >= 0.50 on {fk}")
                    ignore_gt_conflicts.append({"frame_key": fk, "annotation_id": a["annotation_id"], "ignore_id": ig["ignore_id"], "ioa": round(ioa, 4)})
                elif ioa >= 0.25:
                    warnings.append(f"{a['annotation_id']} partially touches {ig['ignore_id']} (IoA={ioa:.3f}) on {fk}")

    high_overlaps = []
    for fk, flist in by_frame.items():
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                iv = iou_xyxy(flist[i]["bbox_xyxy"], flist[j]["bbox_xyxy"])
                if iv >= 0.55:
                    high_overlaps.append({
                        "frame_key": fk,
                        "ann_a": flist[i]["annotation_id"],
                        "cls_a": flist[i]["class_name"],
                        "ann_b": flist[j]["annotation_id"],
                        "cls_b": flist[j]["class_name"],
                        "iou": round(iv, 4),
                    })
                    warnings.append(f"High overlap IoU={iv:.3f} on {fk}: {flist[i]['annotation_id']} vs {flist[j]['annotation_id']}")

    # Export strict COCO JSON
    coco_images = []
    frame_key_to_img_id = {}
    for img_id, fk in enumerate(sorted(frames.keys()), 1):
        fm = frames[fk]
        frame_key_to_img_id[fk] = img_id
        coco_images.append({
            "id": img_id,
            "file_name": fm["source_bmp_path"],
            "video_id": fm["video_id"],
            "frame_index": fm["frame_index"],
            "frame_key": fk,
            "width": fm["image_width"],
            "height": fm["image_height"],
        })

    coco_categories = [
        {"id": i, "name": cname, "supercategory": COARSE_GROUP[cname]}
        for i, cname in enumerate(CLASSES)
    ]

    coco_anns = []
    next_cid = 1
    for a in anns:
        fk = f"{a['video_id']}__F{int(a['frame_index']):04d}"
        x1, y1, x2, y2 = a["bbox_xyxy"]
        w, h = round(x2 - x1, 2), round(y2 - y1, 2)
        coco_anns.append({
            "id": next_cid,
            "annotation_id_canonical": a["annotation_id"],
            "image_id": frame_key_to_img_id[fk],
            "category_id": a["class_id"],
            "bbox": [round(x1, 2), round(y1, 2), w, h],
            "area": round(w * h, 2),
            "iscrowd": 0,
            "ignore": 0,
            "attributes": {
                "distance_bin": a["distance_bin"],
                "occlusion": a["occlusion"],
                "truncated": a["truncated"],
                "ambiguous": a["ambiguous"],
                "coarse_group": a["coarse_group"],
            },
        })
        next_cid += 1

    # Export ignore regions with iscrowd=1, ignore=1 under Others(13) for COCO eval tools
    for ig in ignores:
        fk = f"{ig['video_id']}__F{int(ig['frame_index']):04d}"
        x1, y1, x2, y2 = ig["bbox_xyxy"]
        w, h = round(x2 - x1, 2), round(y2 - y1, 2)
        coco_anns.append({
            "id": next_cid,
            "annotation_id_canonical": ig["ignore_id"],
            "image_id": frame_key_to_img_id[fk],
            "category_id": 13,
            "bbox": [round(x1, 2), round(y1, 2), w, h],
            "area": round(w * h, 2),
            "iscrowd": 1,
            "ignore": 1,
            "attributes": {"ignore_type": ig["ignore_type"]},
        })
        next_cid += 1

    coco_doc = {
        "info": {
            "description": f"VisionGuard AI Phase 6 Independent Vehicle GT ({doc.get('dataset_version')})",
            "version": doc.get("annotation_protocol_version", "1.0"),
            "date_created": doc.get("created_at"),
            "detector_predictions_used": False,
        },
        "images": coco_images,
        "categories": coco_categories,
        "annotations": coco_anns,
    }
    coco_out_path.write_text(json.dumps(coco_doc, indent=2), encoding="utf-8")

    # Verify strict canonical <-> COCO parity
    coco_veh_anns = [x for x in coco_anns if x["iscrowd"] == 0]
    coco_ig_anns = [x for x in coco_anns if x["iscrowd"] == 1]
    parity_checks = {
        "image_count_match": len(coco_images) == len(frames),
        "vehicle_count_match": len(coco_veh_anns) == len(anns),
        "ignore_count_match": len(coco_ig_anns) == len(ignores),
        "per_class_count_match": (
            dict(Counter(a["class_id"] for a in anns))
            == dict(Counter(c["category_id"] for c in coco_veh_anns))
        ),
        "all_bbox_xywh_match": all(
            abs(c["bbox"][0] - a["bbox_xyxy"][0]) < 0.05
            and abs(c["bbox"][1] - a["bbox_xyxy"][1]) < 0.05
            and abs(c["bbox"][2] - (a["bbox_xyxy"][2] - a["bbox_xyxy"][0])) < 0.05
            and abs(c["bbox"][3] - (a["bbox_xyxy"][3] - a["bbox_xyxy"][1])) < 0.05
            for a, c in zip(anns, coco_veh_anns)
        ),
    }

    # Dataset statistics
    cls_counts = {c: 0 for c in CLASSES}
    for a in anns:
        cls_counts[a["class_name"]] += 1

    underrep = {c: cls_counts[c] for c in CLASSES if cls_counts[c] < 15}
    stats = {
        "total_annotated_frames": len(frames),
        "total_vehicle_instances": len(anns),
        "total_ignore_regions": len(ignores),
        "total_non_vehicle_confounders": len(confounders),
        "per_class_counts": cls_counts,
        "statistically_underrepresented_classes_lt_15": underrep,
        "absent_classes_0_instances": [c for c, cnt in cls_counts.items() if cnt == 0],
        "coarse_group_counts": dict(Counter(a["coarse_group"] for a in anns)),
        "per_video_frame_counts": dict(Counter(fm["video_id"] for fm in frames.values())),
        "per_video_vehicle_counts": dict(Counter(a["video_id"] for a in anns)),
        "distance_bin_counts": dict(Counter(a["distance_bin"] for a in anns)),
        "occlusion_counts": dict(Counter(a["occlusion"] for a in anns)),
        "truncated_count": sum(1 for a in anns if a["truncated"]),
        "ambiguous_count": sum(1 for a in anns if a["ambiguous"]),
        "ignore_type_counts": dict(Counter(ig["ignore_type"] for ig in ignores)),
        "confounder_type_counts": dict(Counter(cf["confounder_type"] for cf in confounders)),
    }
    stats_out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    val_rep = {
        "validation_passed": len(errors) == 0 and all(parity_checks.values()),
        "error_count": len(errors),
        "errors": errors,
        "warning_count": len(warnings),
        "warnings": warnings,
        "high_overlap_pairs_ge_055": high_overlaps,
        "ignore_gt_conflicts_ge_050": ignore_gt_conflicts,
        "canonical_vs_coco_parity": parity_checks,
        "phase5_disjoint_verified": not any("overlaps Phase 5" in e for e in errors),
    }
    val_out_path.write_text(json.dumps(val_rep, indent=2), encoding="utf-8")
    return val_rep
