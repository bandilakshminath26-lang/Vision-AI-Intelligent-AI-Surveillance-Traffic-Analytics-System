"""Stage 1B Helper: Inspect candidate raw frames for Pilot selection (V1, V3, V5)
and build prediction-free pixel-coordinate grid images + zoomed quadrant crops.

ZERO detector outputs or predictions are read or imported.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
P5_MANIFEST = ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "phase5_dataset_manifest.json"
PHASE6_WORK = ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage1"


def draw_pixel_ruler_grid(
    img: np.ndarray,
    major_step: int = 100,
    minor_step: int = 25,
    origin_xy: Tuple[int, int] = (0, 0),
    scale: float = 1.0,
) -> np.ndarray:
    """Overlay crisp prediction-free coordinate ruler lines and pixel numbers."""
    h0, w0 = img.shape[:2]
    ox, oy = origin_xy
    if abs(scale - 1.0) > 1e-6:
        canvas = cv2.resize(
            img,
            (int(round(w0 * scale)), int(round(h0 * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        canvas = img.copy()

    ch, cw = canvas.shape[:2]
    overlay = canvas.copy()

    # Draw minor grid lines
    x_start = (ox // minor_step) * minor_step
    for gx in range(x_start, ox + w0 + 1, minor_step):
        px = int(round((gx - ox) * scale))
        if 0 <= px < cw:
            if gx % major_step == 0:
                cv2.line(overlay, (px, 0), (px, ch - 1), (0, 255, 255), 1)
            elif gx % 50 == 0:
                cv2.line(overlay, (px, 0), (px, ch - 1), (255, 255, 0), 1)
            else:
                cv2.line(overlay, (px, 0), (px, ch - 1), (160, 160, 60), 1)

    y_start = (oy // minor_step) * minor_step
    for gy in range(y_start, oy + h0 + 1, minor_step):
        py = int(round((gy - oy) * scale))
        if 0 <= py < ch:
            if gy % major_step == 0:
                cv2.line(overlay, (0, py), (cw - 1, py), (0, 255, 255), 1)
            elif gy % 50 == 0:
                cv2.line(overlay, (0, py), (cw - 1, py), (255, 255, 0), 1)
            else:
                cv2.line(overlay, (0, py), (cw - 1, py), (160, 160, 60), 1)

    canvas = cv2.addWeighted(overlay, 0.38, canvas, 0.62, 0.0)

    # Numeric labels on top, bottom, and left/right margins in original frame pixel space
    label_step = 50 if scale >= 1.2 else 50
    for gx in range((ox // label_step) * label_step, ox + w0 + 1, label_step):
        px = int(round((gx - ox) * scale))
        if 4 <= px <= cw - 24:
            col = (0, 255, 255) if gx % major_step == 0 else (255, 255, 0)
            cv2.putText(canvas, str(gx), (px + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(gx), (px + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)
            cv2.putText(canvas, str(gx), (px + 2, ch - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(gx), (px + 2, ch - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    for gy in range((oy // label_step) * label_step, oy + h0 + 1, label_step):
        py = int(round((gy - oy) * scale))
        if 14 <= py <= ch - 12:
            col = (0, 255, 255) if gy % major_step == 0 else (255, 255, 0)
            cv2.putText(canvas, str(gy), (3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(gy), (3, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    return canvas


def build_candidate_sheets() -> None:
    """Create raw prediction-free candidate preview sheets for V1, V3, V5."""
    PHASE6_WORK.mkdir(parents=True, exist_ok=True)
    man = json.loads(P5_MANIFEST.read_text(encoding="utf-8"))
    by_id = {v["video_id"]: v for v in man["videos"]}

    # Evenly spaced candidates avoiding Phase 5 frames (V1: 150,450; V3: 152,456; V5: 106)
    candidates = {
        "V1_urban_gantry": [60, 240, 360, 560],
        "V3_dense_auto_junction": [40, 260, 340, 540],
        "V5_portrait_dense_market": [25, 65, 145, 195],
    }

    for vid_id, idxs in candidates.items():
        fdir = Path(by_id[vid_id]["frames_dir"])
        tiles = []
        for idx in idxs:
            im = cv2.imread(str(fdir / f"frame_{idx:04d}.bmp"))
            assert im is not None, f"Missing {vid_id} F{idx}"
            h, w = im.shape[:2]
            sc = 480.0 / w if w > h else 360.0 / w
            rs = cv2.resize(im, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            cv2.putText(rs, f"{vid_id} F{idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
            cv2.putText(rs, f"{vid_id} F{idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            tiles.append(rs)
        if w > h:
            grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        else:
            grid = np.hstack(tiles)
        out_p = PHASE6_WORK / f"pilot_candidates_{vid_id}.png"
        cv2.imwrite(str(out_p), grid)
        print(f"Wrote {out_p.name} ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    build_candidate_sheets()
