"""Stage 1C Step 5 Helper: Render 50px-labeled prediction-free pixel-ruler grids
and zoomed region crops for the 41 selected disjoint evaluation frames.

ZERO detector predictions or Phase 5 GT boxes are read or imported.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

from step1_pilot_select_and_grid import draw_pixel_ruler_grid


ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
P5_MANIFEST = ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "phase5_dataset_manifest.json"
OUT_DIR = ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage1" / "full41_grids"

SELECTED_41: Dict[str, List[Tuple[int, str]]] = {
    "V1_urban_gantry": [
        (30, "Early clip: two light commercial trucks, silver/white hatchbacks and two-wheelers approaching gantry."),
        (120, "Early-mid clip: BEST bus and container truck in opposing lanes, heavy multi-lane hatchback/taxi mix."),
        (195, "Pre-pilot frame: BEST bus behind gantry on right lanes, yellow taxi foreground, container truck."),
        (300, "Mid clip: white ambulance/van, dense oncoming two-wheelers on left lane, distant heavy vehicles."),
        (360, "Mid clip: orange-striped cargo truck foreground right, dense mid-frame taxis and two-wheelers."),
        (500, "Late-mid clip: foreground yellow-top taxi pair, blue LCV truck, crossing motorcycles."),
        (600, "End clip: white box truck exiting left, dark SUV/MUV foreground right, distant traffic queue."),
    ],
    "V2_highway_street_60fps": [
        (30, "Early dashcam frame: blue open-bed LCV pickup ahead, oncoming scooters, occluded distant sedan."),
        (95, "Early-mid frame: white MUV (Ertiga) full rear view foreground, dense oncoming scooters on right."),
        (145, "Mid frame: occluded two-wheeler with pillion in foreground left, white MUV receding."),
        (290, "Mid frame: large white SUV (Bolero) truncated at left edge, distant highway flow."),
        (355, "Mid frame: white WagonR Hatchback closeup with commercial yellow plate, rear SUV/MUV."),
        (420, "Mid frame: overtaking two-wheeler foreground, WagonR mid, yellow LCV and sedan ahead."),
        (610, "Late frame: motorcycle rider foreground left, white Hatchback ahead, oncoming scooter closeup."),
        (725, "End frame: heavy cargo Truck closeup truncated at left edge, mid-road scooter and distant cars."),
    ],
    "V3_dense_auto_junction": [
        (35, "Early junction frame: dark SUV bottom-left, beige box LCV bottom-center, dense auto-rickshaw queue."),
        (195, "Early-mid frame: BEST red bus at top queue, black-yellow Three-wheeler crossing upper left bridge."),
        (315, "Mid frame: crossing pedestrian confounder in red on right, white Ertiga mid-left, Eeco Van right."),
        (370, "Mid frame: blue Hatchback mid-pack surrounded by dense auto-rickshaws and BEST bus top."),
        (415, "Mid-late frame: staggered auto-rickshaw platoons, scooters threading lanes, Eeco van foreground right."),
        (535, "Late frame: high queue progression, clear separation of mid-pack auto-rickshaws and MUV."),
        (595, "End frame: motorcycles riding upper-left flyover lane, red/green BEST buses and departing autos."),
    ],
    "V4_portrait_highway": [
        (20, "Early portrait frame: red open-bed Truck foreground right, distant yellow trucks and multi-lane highway flow."),
        (110, "Early-mid frame: green-white DTC Bus foreground, silver Hatchback truncated bottom-left, dense far horizon."),
        (150, "Mid frame: Bus and enclosed container Truck abreast, adjacent silver car, distant opposite-lane buses."),
        (265, "Mid-late frame: blue Eicher canvas Truck foreground, green cargo LCV, blue DTC bus opposite lane."),
        (305, "Late frame: white Swift Hatchback foreground, cyclist on left shoulder, brown/gray MUV and Sedan right."),
        (370, "End frame: dark SUV foreground center, yellow Three-wheeler right, multiple two-wheelers and cyclist."),
    ],
    "V5_portrait_dense_market": [
        (15, "Early market frame: white Swift Hatchback lower-left, blue E-rickshaws, dense scooterists and shoppers."),
        (65, "Early-mid frame: Swift advancing near bottom edge, cyclists, blue E-rickshaw center, pedestrians."),
        (125, "Mid frame: white Creta SUV mid-lane, blue E-rickshaws, foreground cyclists and walking confounders."),
        (165, "Mid-late frame: Creta SUV, blue E-rickshaw, close cyclist bottom, blue LCV pickup upper lane, scooterists."),
        (205, "End frame: new oncoming scooterist upper-mid, receding crowd/handcart confounders, blue LCV and Creta."),
    ],
    "V6_indian_street_closeup": [
        (5, "Early closeup frame: two auto-rickshaws left/center, white parked Hatchback upper-left, white Ertiga MUV right."),
        (18, "Early-mid closeup frame: foreground auto-rickshaw shifting left, silver Hatchback nose entering lower-right."),
        (48, "Mid-late closeup frame: foreground silver car front quarter bottom-right, full Ertiga MUV, rear silver car."),
        (70, "End closeup frame: auto-rickshaw exiting left, white Ertiga MUV center, silver Hatchback foreground right."),
    ],
    "V7_overhead_sparse_road": [
        (80, "Overhead active single vehicle: full white Prius-style liftback hatchback traversing frame cleanly."),
        (140, "Overhead sparse/empty road interval: tests zero false-positive resistance on empty asphalt between cars."),
        (200, "Overhead two-vehicle passing interval: full silver hatchback left and entering red sedan truncated bottom."),
        (335, "Overhead late single vehicle: white luxury liftback/sedan with sunroof passing lower center."),
    ],
}

CROP_REGIONS: Dict[str, List[Tuple[str, Tuple[int, int, int, int], float]]] = {
    "V1_urban_gantry": [
        ("left_mid", (0, 140, 520, 440), 1.8),
        ("horizon", (290, 120, 720, 320), 2.0),
        ("right_fg", (360, 210, 960, 540), 1.6),
    ],
    "V2_highway_street_60fps": [
        ("horizon_mid", (300, 175, 960, 360), 2.0),
        ("left_fg", (0, 150, 550, 540), 1.5),
    ],
    "V3_dense_auto_junction": [
        ("top_queue", (150, 0, 960, 210), 1.9),
        ("mid_pack", (120, 150, 760, 380), 1.7),
        ("lower_fg", (0, 280, 960, 540), 1.5),
    ],
    "V4_portrait_highway": [
        ("top_horizon", (0, 250, 540, 520), 2.0),
        ("mid_road", (0, 420, 540, 720), 1.7),
        ("bot_fg", (0, 620, 540, 960), 1.5),
    ],
    "V5_portrait_dense_market": [
        ("top_street", (0, 0, 540, 360), 1.8),
        ("mid_market", (0, 280, 540, 660), 1.6),
        ("bot_crowd", (0, 580, 540, 960), 1.5),
    ],
    "V6_indian_street_closeup": [
        ("bg_upper", (0, 0, 960, 260), 1.6),
    ],
    "V7_overhead_sparse_road": [],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads(P5_MANIFEST.read_text(encoding="utf-8"))
    by_id = {v["video_id"]: v for v in man["videos"]}

    manifest_records = []
    for vid_id, items in SELECTED_41.items():
        fdir = Path(by_id[vid_id]["frames_dir"])
        vdir = OUT_DIR / vid_id
        vdir.mkdir(parents=True, exist_ok=True)
        for idx, reason in items:
            bmp = fdir / f"frame_{idx:04d}.bmp"
            im = cv2.imread(str(bmp))
            assert im is not None, f"Missing {bmp}"
            h, w = im.shape[:2]
            full_sc = 1.35 if w > h else (1.25 if h > 800 else 1.5)
            full_grid = draw_pixel_ruler_grid(im, major_step=100, minor_step=25, origin_xy=(0, 0), scale=full_sc)
            cv2.imwrite(str(vdir / f"F{idx:04d}_full_grid.png"), full_grid)

            crop_files = []
            for cname, (x1, y1, x2, y2), sc in CROP_REGIONS[vid_id]:
                crop = im[y1:y2, x1:x2]
                g = draw_pixel_ruler_grid(crop, major_step=100, minor_step=25, origin_xy=(x1, y1), scale=sc)
                fn = f"F{idx:04d}_{cname}_grid.png"
                cv2.imwrite(str(vdir / fn), g)
                crop_files.append(fn)

            manifest_records.append(
                {
                    "frame_key": f"{vid_id}__F{idx:04d}",
                    "video_id": vid_id,
                    "frame_index": idx,
                    "image_width": w,
                    "image_height": h,
                    "source_bmp_path": str(bmp.relative_to(ROOT)).replace("\\", "/"),
                    "source_bmp_sha256": sha256_file(bmp),
                    "selection_reason": reason,
                    "crop_files": crop_files,
                }
            )
    (OUT_DIR / "selected_41_manifest.json").write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")
    print(f"Rendered 50px-labeled grids for {len(manifest_records)} frames under {OUT_DIR}")


if __name__ == "__main__":
    main()
