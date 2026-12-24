"""Stage 1C Step 4 Helper: Generate prediction-free raw candidate contact sheets across V1-V7.

Strictly avoids all Phase 5 excluded frames (10) and Phase 6 Pilot frames (3).
ZERO detector predictions or Phase 5 GT boxes are read or imported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
P5_MANIFEST = ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "phase5_dataset_manifest.json"
OUT_DIR = ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage1" / "candidate_sheets"

EXCLUDED_BY_VIDEO: Dict[str, set[int]] = {
    "V1_urban_gantry": {150, 450, 240},
    "V2_highway_street_60fps": {180, 560},
    "V3_dense_auto_junction": {152, 456, 260},
    "V4_portrait_highway": {190},
    "V5_portrait_dense_market": {106, 145},
    "V6_indian_street_closeup": {36},
    "V7_overhead_sparse_road": {214},
}

CANDIDATES: Dict[str, List[int]] = {
    "V1_urban_gantry": [30, 90, 120, 195, 300, 360, 405, 500, 550, 600],
    "V2_highway_street_60fps": [30, 95, 145, 225, 290, 355, 420, 485, 525, 610, 670, 725],
    "V3_dense_auto_junction": [35, 95, 195, 315, 370, 415, 495, 535, 570, 595],
    "V4_portrait_highway": [20, 65, 110, 150, 225, 265, 305, 340, 370],
    "V5_portrait_dense_market": [15, 40, 65, 88, 125, 165, 185, 205],
    "V6_indian_street_closeup": [5, 18, 28, 48, 60, 70],
    "V7_overhead_sparse_road": [30, 95, 155, 265, 315, 360],
}


def build_sheets() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads(P5_MANIFEST.read_text(encoding="utf-8"))
    by_id = {v["video_id"]: v for v in man["videos"]}

    for vid_id, idxs in CANDIDATES.items():
        excl = EXCLUDED_BY_VIDEO[vid_id]
        overlap = set(idxs) & excl
        assert not overlap, f"Overlap with excluded frames in {vid_id}: {overlap}"
        fdir = Path(by_id[vid_id]["frames_dir"])
        tiles = []
        for idx in idxs:
            im = cv2.imread(str(fdir / f"frame_{idx:04d}.bmp"))
            assert im is not None, f"Missing {vid_id} frame_{idx:04d}.bmp"
            h, w = im.shape[:2]
            tw = 360.0 if w > h else 240.0
            sc = tw / w
            rs = cv2.resize(im, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            cv2.putText(rs, f"{vid_id} F{idx}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
            cv2.putText(rs, f"{vid_id} F{idx}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
            tiles.append(rs)

        cols = 4 if len(tiles) >= 8 else 3
        rows = []
        th, tw_px = tiles[0].shape[:2]
        for r in range(0, len(tiles), cols):
            chunk = tiles[r : r + cols]
            while len(chunk) < cols:
                chunk.append(np.zeros((th, tw_px, 3), dtype=np.uint8))
            rows.append(np.hstack(chunk))
        sheet = np.vstack(rows)
        out_p = OUT_DIR / f"candidates_{vid_id}.png"
        cv2.imwrite(str(out_p), sheet)
        print(f"Wrote {out_p.name} ({sheet.shape[1]}x{sheet.shape[0]}) candidates={idxs}")


if __name__ == "__main__":
    build_sheets()
