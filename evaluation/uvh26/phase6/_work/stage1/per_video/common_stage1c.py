"""Shared Stage 1C per-video batch builder, validator, and overlay renderer."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

STAGE1_DIR = Path(__file__).resolve().parent.parent
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from step3_build_and_verify_pilot import (
    ANNOTATOR_ID,
    CLASSES,
    COARSE_GROUP,
    ROOT,
    iou_xyxy,
    make_box,
    make_confounder,
    make_ignore,
    sha256_file,
)

OVERLAYS_OUT = ROOT / "evaluation" / "uvh26" / "phase6" / "annotations" / "annotation_visual_overlays"
PER_VIDEO_DIR = STAGE1_DIR / "per_video"
MANIFEST_41_PATH = STAGE1_DIR / "full41_grids" / "selected_41_manifest.json"
ANNOTATION_TIME = "2026-12-11T19:00:00+05:30"
ANNOTATION_VERSION = "1.1"

PALETTE = {
    "Hatchback": (50, 220, 50),
    "Sedan": (50, 255, 190),
    "SUV": (220, 230, 50),
    "MUV": (245, 160, 50),
    "Bus": (0, 120, 255),
    "Truck": (40, 40, 255),
    "Three-wheeler": (0, 225, 255),
    "Two-wheeler": (255, 180, 0),
    "LCV": (210, 100, 255),
    "Mini-bus": (0, 180, 255),
    "tempo-traveller": (160, 120, 255),
    "bicycle": (255, 255, 120),
    "Van": (255, 100, 180),
    "Others": (200, 200, 200),
}


def build_and_render_video_batch(
    video_id: str,
    frame_entries: Dict[int, Dict[str, Any]],
) -> None:
    """Validate and save one video batch + render ungridded overlays for visual QA."""
    PER_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAYS_OUT.mkdir(parents=True, exist_ok=True)

    man41 = json.loads(MANIFEST_41_PATH.read_text(encoding="utf-8"))
    by_vf = {(r["video_id"], r["frame_index"]): r for r in man41}

    frames_meta: Dict[str, Any] = {}
    anns: List[Dict[str, Any]] = []
    ignores: List[Dict[str, Any]] = []
    confounders: List[Dict[str, Any]] = []

    for fidx, payload in sorted(frame_entries.items()):
        rec = by_vf[(video_id, fidx)]
        w, h = rec["image_width"], rec["image_height"]
        fk = rec["frame_key"]
        frames_meta[fk] = {
            "frame_key": fk,
            "video_id": video_id,
            "frame_index": fidx,
            "image_width": w,
            "image_height": h,
            "selection_reason": rec["selection_reason"],
            "scene_attributes": payload.get("scene_attributes", {}),
            "source_bmp_path": rec["source_bmp_path"],
            "source_bmp_sha256": rec["source_bmp_sha256"],
        }

        short_v = video_id.split("_")[0]
        f_anns = []
        for idx, item in enumerate(payload.get("boxes", []), 1):
            a = make_box(f"{short_v}_F{fidx:04d}_A{idx:03d}", video_id, fidx, (w, h), *item)
            a["annotated_at"] = ANNOTATION_TIME
            a["annotation_version"] = ANNOTATION_VERSION
            # Auto-validate border touch -> truncated=True
            bx1, by1, bx2, by2 = a["bbox_xyxy"]
            assert bx2 > bx1 and by2 > by1, f"{a['annotation_id']} invalid xyxy {a['bbox_xyxy']}"
            assert 0 <= bx1 and 0 <= by1 and bx2 <= w and by2 <= h, f"{a['annotation_id']} out of bounds for {w}x{h}"
            if (bx1 <= 1.0 or by1 <= 1.0 or bx2 >= w - 1.0 or by2 >= h - 1.0) and not a["truncated"]:
                raise AssertionError(f"{a['annotation_id']} touches border {a['bbox_xyxy']} in {w}x{h} without truncated=True")
            f_anns.append(a)
            anns.append(a)

        f_igs = []
        for idx, (xyxy, ig_type, notes) in enumerate(payload.get("ignores", []), 1):
            ig = make_ignore(f"{short_v}_F{fidx:04d}_IG{idx:03d}", video_id, fidx, xyxy, ig_type, notes)
            ig["annotated_at"] = ANNOTATION_TIME
            f_igs.append(ig)
            ignores.append(ig)

        f_cfs = []
        for idx, (xyxy, cf_type, notes) in enumerate(payload.get("confounders", []), 1):
            cf = make_confounder(f"{short_v}_F{fidx:04d}_CF{idx:03d}", video_id, fidx, xyxy, cf_type, notes)
            cf["annotated_at"] = ANNOTATION_TIME
            f_cfs.append(cf)
            confounders.append(cf)

        # Check ignore vs GT disjointness & high self-overlap
        for ig in f_igs:
            ix1, iy1, ix2, iy2 = ig["bbox_xyxy"]
            for a in f_anns:
                ax1, ay1, ax2, ay2 = a["bbox_xyxy"]
                inter = max(0.0, min(ax2, ix2) - max(ax1, ix1)) * max(0.0, min(ay2, iy2) - max(ay1, iy1))
                ioa = inter / max(1e-6, (ax2 - ax1) * (ay2 - ay1))
                assert ioa < 0.50, f"GT/Ignore overlap >= 0.50 on {fk}: {a['annotation_id']} vs {ig['ignore_id']} ({ioa:.3f})"

        for i in range(len(f_anns)):
            for j in range(i + 1, len(f_anns)):
                iv = iou_xyxy(f_anns[i]["bbox_xyxy"], f_anns[j]["bbox_xyxy"])
                if iv >= 0.55:
                    print(f"WARNING high IoU {iv:.3f} on {fk}: {f_anns[i]['annotation_id']} vs {f_anns[j]['annotation_id']}")

        # Render visual overlay on raw ungridded BMP
        im = cv2.imread(str(ROOT / rec["source_bmp_path"]))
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
        cv2.imwrite(str(OVERLAYS_OUT / f"{fk}_overlay.png"), vis)

    out_json = PER_VIDEO_DIR / f"{video_id}_batch.json"
    out_json.write_text(
        json.dumps({"frames": frames_meta, "annotations": anns, "ignore_regions": ignores, "non_vehicle_confounders": confounders}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {video_id}: {len(frames_meta)} frames, {len(anns)} veh, {len(ignores)} ignores, {len(confounders)} confounders")
