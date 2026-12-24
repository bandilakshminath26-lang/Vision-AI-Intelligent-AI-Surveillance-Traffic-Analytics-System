"""Stage 1B: Render high-precision prediction-free pixel-coordinate grid images
and zoomed region crops (all labeled in original standardized frame coordinates)
for the 3 Pilot frames: V1 F240, V3 F260, V5 F145.
"""

from __future__ import annotations

import json
from pathlib import Path
import cv2

from step1_pilot_select_and_grid import draw_pixel_ruler_grid

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
P5_MANIFEST = ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "phase5_dataset_manifest.json"
OUT_DIR = ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage1" / "pilot_grids"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads(P5_MANIFEST.read_text(encoding="utf-8"))
    by_id = {v["video_id"]: v for v in man["videos"]}

    specs = [
        ("V1_urban_gantry", 240, [
            ("horizon", (220, 140, 760, 320), 2.0),
            ("left_mid", (0, 200, 480, 540), 1.6),
            ("right_fg", (420, 230, 960, 540), 1.6),
        ]),
        ("V3_dense_auto_junction", 260, [
            ("top_queue", (160, 0, 740, 220), 2.0),
            ("mid_pack", (70, 140, 960, 380), 1.5),
            ("lower_fg", (40, 260, 960, 540), 1.5),
        ]),
        ("V5_portrait_dense_market", 145, [
            ("top_street", (0, 180, 540, 500), 1.8),
            ("mid_market", (0, 440, 540, 720), 1.8),
            ("bot_crowd", (0, 660, 540, 960), 1.8),
        ]),
    ]

    for vid_id, fidx, crops in specs:
        fdir = Path(by_id[vid_id]["frames_dir"])
        im = cv2.imread(str(fdir / f"frame_{fidx:04d}.bmp"))
        assert im is not None
        full = draw_pixel_ruler_grid(im, major_step=100, minor_step=25, origin_xy=(0, 0), scale=1.0)
        cv2.imwrite(str(OUT_DIR / f"{vid_id}_F{fidx:04d}_full_grid.png"), full)
        for cname, (x1, y1, x2, y2), sc in crops:
            sub = im[y1:y2, x1:x2]
            grid = draw_pixel_ruler_grid(sub, major_step=100, minor_step=25, origin_xy=(x1, y1), scale=sc)
            cv2.imwrite(str(OUT_DIR / f"{vid_id}_F{fidx:04d}_{cname}_grid.png"), grid)
        print(f"Rendered grids for {vid_id} F{fidx}")


if __name__ == "__main__":
    main()
