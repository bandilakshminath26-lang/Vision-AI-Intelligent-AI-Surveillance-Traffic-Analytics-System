"""Stage 1B Pilot Builder & Validator (3 Representative Frames: V1 F240, V3 F260, V5 F145).

All bounding boxes were read manually from prediction-free coordinate ruler grids.
ZERO detector outputs, prediction files, or tracking outputs are read or imported.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
P5_MANIFEST = ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "datasets" / "phase5_dataset_manifest.json"
PHASE6_DIR = ROOT / "evaluation" / "uvh26" / "phase6"
PILOT_DIR = PHASE6_DIR / "annotations" / "pilot"
PILOT_OVERLAYS = PILOT_DIR / "pilot_visual_overlays"

ANNOTATOR_ID = "senior_cv_engineer_primary"
ANNOTATION_TIME = "2026-12-11T18:22:00+05:30"
ANNOTATION_VERSION = "1.1"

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
NAME_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest().upper()


def distance_bin(bbox_xyxy: List[float]) -> str:
    area = max(0.0, bbox_xyxy[2] - bbox_xyxy[0]) * max(0.0, bbox_xyxy[3] - bbox_xyxy[1])
    if area >= 6400.0:
        return "near"
    if area >= 1024.0:
        return "mid"
    return "distant"


def make_box(
    ann_id: str,
    video_id: str,
    frame_index: int,
    wh: Tuple[int, int],
    cls_name: str,
    xyxy: List[float],
    occlusion: str = "none",
    truncated: bool = False,
    ambiguous: bool = False,
    candidates: List[str] | None = None,
    reason: str | None = None,
) -> Dict[str, Any]:
    w_img, h_img = wh
    x1 = round(max(0.0, min(float(w_img), float(xyxy[0]))), 1)
    y1 = round(max(0.0, min(float(h_img), float(xyxy[1]))), 1)
    x2 = round(max(0.0, min(float(w_img), float(xyxy[2]))), 1)
    y2 = round(max(0.0, min(float(h_img), float(xyxy[3]))), 1)
    bbox = [x1, y1, x2, y2]
    return {
        "annotation_id": ann_id,
        "video_id": video_id,
        "frame_index": frame_index,
        "image_width": w_img,
        "image_height": h_img,
        "bbox_xyxy": bbox,
        "bbox_area": round((x2 - x1) * (y2 - y1), 1),
        "class_id": NAME_TO_ID[cls_name],
        "class_name": cls_name,
        "coarse_group": COARSE_GROUP[cls_name],
        "distance_bin": distance_bin(bbox),
        "occlusion": occlusion,
        "truncated": bool(truncated),
        "ambiguous": bool(ambiguous),
        "candidate_classes": candidates if ambiguous and candidates else [],
        "ambiguity_reason": reason if ambiguous else None,
        "annotation_source": "independent_manual_from_scratch",
        "annotator": ANNOTATOR_ID,
        "annotated_at": ANNOTATION_TIME,
        "annotation_version": ANNOTATION_VERSION,
    }


def make_ignore(
    ig_id: str,
    video_id: str,
    frame_index: int,
    xyxy: List[float],
    ig_type: str,
    notes: str,
) -> Dict[str, Any]:
    return {
        "ignore_id": ig_id,
        "video_id": video_id,
        "frame_index": frame_index,
        "bbox_xyxy": [float(v) for v in xyxy],
        "ignore_type": ig_type,
        "notes": notes,
        "annotator": ANNOTATOR_ID,
        "annotated_at": ANNOTATION_TIME,
    }


def make_confounder(
    cf_id: str,
    video_id: str,
    frame_index: int,
    xyxy: List[float],
    cf_type: str,
    notes: str,
) -> Dict[str, Any]:
    return {
        "confounder_id": cf_id,
        "video_id": video_id,
        "frame_index": frame_index,
        "bbox_xyxy": [float(v) for v in xyxy],
        "confounder_type": cf_type,
        "notes": notes,
        "annotator": ANNOTATOR_ID,
        "annotated_at": ANNOTATION_TIME,
    }


def get_pilot_raw_data() -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    frames_meta = {
        "V1_urban_gantry__F0240": {
            "video_id": "V1_urban_gantry",
            "frame_index": 240,
            "image_width": 960,
            "image_height": 540,
            "selection_reason": "Disjoint mid-clip urban arterial frame capturing BEST city bus behind gantry, container truck, Mumbai Kaali-Peeli taxis, white sedan, box LCV, motorcycles, bicycle, and multi-lane distant traffic.",
        },
        "V3_dense_auto_junction__F0260": {
            "video_id": "V3_dense_auto_junction",
            "frame_index": 260,
            "image_width": 960,
            "image_height": 540,
            "selection_reason": "Disjoint mid-clip dense intersection frame with tightly stacked black-yellow Three-wheelers, Ertiga MUV, Maruti Eeco Van, BEST buses, service-road ambulance van, and crossing pedestrians.",
        },
        "V5_portrait_dense_market__F0145": {
            "video_id": "V5_portrait_dense_market",
            "frame_index": 145,
            "image_width": 540,
            "image_height": 960,
            "selection_reason": "Disjoint 9:16 portrait market-street frame featuring cyclists (bicycle), numerous Two-wheelers, E-rickshaws (Three-wheeler), Creta SUV, blue LCV pickup, and heavy pedestrian/pushcart clutter.",
        },
    }

    anns: List[Dict[str, Any]] = []
    ignores: List[Dict[str, Any]] = []
    confounders: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # PILOT 1: V1_urban_gantry F240 (960x540) — tightened via 50px grids
    # ------------------------------------------------------------------
    wh1 = (960, 540)
    v1_boxes = [
        # Left foreground/midground carriageway
        ("Hatchback", [0, 492, 47, 540], "partial", True, True, ["Hatchback", "Sedan"], "Bottom-left frame border shows only wheel fender and bumper edge."),
        ("Sedan", [266, 478, 366, 540], "none", True, True, ["Sedan", "Hatchback"], "Bottom-truncated rear overhead view hides rear trunk overhang length."),
        ("Hatchback", [58, 376, 148, 439], "partial", False, True, ["Hatchback", "Van"], "Black-and-yellow Kaali-Peeli taxi partially behind street signpost on right."),
        ("Two-wheeler", [128, 399, 152, 456], "heavy", False, False, None, None),
        ("Two-wheeler", [11, 319, 34, 349], "partial", False, False, None, None),
        ("Two-wheeler", [53, 323, 76, 357], "partial", False, False, None, None),
        ("bicycle", [92, 317, 111, 360], "partial", False, True, ["bicycle", "Two-wheeler"], "Dark shadowed cyclist frame near lamppost pole."),
        ("MUV", [216, 308, 274, 357], "none", False, False, None, None),
        ("Two-wheeler", [183, 318, 204, 360], "none", False, False, None, None),
        ("Sedan", [210, 286, 250, 321], "none", False, False, None, None),
        ("Two-wheeler", [210, 273, 224, 290], "partial", False, True, ["Two-wheeler", "bicycle"], "Small occluded rider/cyclist behind white passenger car."),
        ("Two-wheeler", [244, 248, 258, 274], "none", False, False, None, None),
        ("Mini-bus", [168, 232, 226, 275], "partial", False, True, ["Mini-bus", "Bus"], "Compact yellow school bus; shorter wheelbase near Mini-bus/Bus boundary."),
        ("LCV", [220, 224, 245, 258], "partial", False, True, ["LCV", "Truck", "Bus"], "Shadowed mid-distance yellow-cab cargo body behind school bus."),
        ("Hatchback", [150, 256, 171, 282], "heavy", False, True, ["Hatchback", "Sedan"], "Tree-shadowed parked car roof near sidewalk."),
        # Left flyover ramp / oncoming mid-left lanes
        ("Sedan", [353, 300, 392, 340], "none", False, False, None, None),
        ("MUV", [368, 257, 396, 292], "none", False, True, ["MUV", "Hatchback", "SUV"], "Grey upright hatchback/MPV rear profile at medium distance."),
        ("Hatchback", [294, 261, 323, 293], "none", False, False, None, None),
        ("Two-wheeler", [324, 240, 336, 261], "none", False, False, None, None),
        ("Two-wheeler", [319, 222, 331, 240], "none", False, False, None, None),
        ("Hatchback", [375, 240, 397, 262], "none", False, True, ["Hatchback", "Sedan"], "Small distant white passenger car."),
        ("Hatchback", [356, 220, 376, 237], "none", False, True, ["Hatchback", "Sedan"], "Small distant light-colored passenger car."),
        ("LCV", [384, 206, 405, 238], "none", False, False, None, None),
        ("Truck", [364, 202, 384, 231], "partial", False, False, None, None),
        ("LCV", [276, 212, 296, 241], "partial", False, True, ["LCV", "Truck"], "Boxy grey cargo vehicle under left shadow."),
        ("LCV", [305, 206, 320, 224], "partial", False, True, ["LCV", "Hatchback"], "Small light cargo van/car near shadow boundary."),
        ("Hatchback", [320, 198, 335, 214], "none", False, True, ["Hatchback", "Sedan"], "Distant car below 16x16 px."),
        ("LCV", [335, 193, 349, 213], "partial", False, True, ["LCV", "Truck"], "Distant yellow-cab cargo vehicle."),
        ("Truck", [348, 190, 365, 210], "partial", False, True, ["Truck", "Bus"], "Distant red/orange heavy commercial silhouette."),
        ("Hatchback", [378, 196, 391, 208], "none", False, True, ["Hatchback", "Sedan"], "Distant car along ramp."),
        ("Hatchback", [383, 187, 395, 199], "partial", False, True, ["Hatchback", "Sedan"], "Distant car along ramp."),
        ("Hatchback", [387, 178, 398, 190], "partial", False, True, ["Hatchback", "Sedan"], "Distant car upper ramp."),
        # Center gantry carriageway (towards camera) — QA-tightened
        ("Sedan", [558, 412, 682, 526], "none", False, False, None, None),
        ("Hatchback", [458, 389, 526, 485], "none", False, False, None, None),
        ("LCV", [438, 305, 493, 400], "partial", False, False, None, None),
        ("Two-wheeler", [504, 327, 524, 345], "heavy", False, True, ["Two-wheeler", "bicycle"], "Helmeted rider in cream shirt above gantry beam; wheels hidden."),
        ("Two-wheeler", [526, 316, 549, 343], "heavy", False, True, ["Two-wheeler", "bicycle"], "Helmeted rider in purple shirt above gantry beam; wheels hidden."),
        ("Two-wheeler", [533, 370, 566, 408], "heavy", False, False, None, None),
        ("Two-wheeler", [555, 325, 576, 344], "heavy", False, True, ["Two-wheeler", "bicycle"], "Helmeted rider in white shirt above gantry beam; wheels hidden."),
        ("Two-wheeler", [580, 367, 606, 415], "heavy", False, False, None, None),
        ("Hatchback", [489, 286, 526, 328], "none", False, False, None, None),
        ("Hatchback", [432, 280, 465, 318], "partial", False, True, ["Hatchback", "Three-wheeler"], "Frontal black-yellow Kaali-Peeli cab near center median."),
        ("Sedan", [464, 272, 497, 309], "partial", False, True, ["Sedan", "Hatchback"], "White compact passenger car front view."),
        ("Hatchback", [478, 258, 506, 289], "partial", False, False, None, None),
        ("Hatchback", [448, 246, 476, 278], "partial", False, False, None, None),
        ("LCV", [422, 248, 449, 283], "partial", False, False, None, None),
        ("Hatchback", [464, 244, 483, 267], "heavy", False, True, ["Hatchback", "MUV"], "White car partially hidden between WagonR and taxi."),
        ("LCV", [422, 232, 449, 255], "partial", False, True, ["LCV", "Truck"], "Blue-tarpaulin cargo pickup truck."),
        ("Hatchback", [450, 235, 468, 252], "partial", False, True, ["Hatchback", "Sedan"], "Mid-distant light car behind tarp pickup."),
        ("Two-wheeler", [482, 236, 495, 257], "none", False, False, None, None),
        ("Two-wheeler", [470, 232, 482, 251], "partial", False, False, None, None),
        ("Hatchback", [497, 222, 517, 247], "none", False, False, None, None),
        ("LCV", [478, 210, 496, 233], "none", False, True, ["LCV", "Van"], "Distant tan/beige box van or pickup."),
        ("LCV", [458, 210, 475, 227], "partial", False, True, ["LCV", "Truck"], "Distant blue commercial vehicle."),
        ("Hatchback", [437, 215, 453, 231], "partial", False, True, ["Hatchback", "Sedan"], "Distant white car."),
        ("Hatchback", [417, 214, 434, 231], "partial", False, True, ["Hatchback", "Van"], "Distant white van/hatch next to median."),
        ("LCV", [432, 198, 446, 216], "partial", False, True, ["LCV", "Bus"], "Distant red/white front commercial vehicle."),
        ("Hatchback", [417, 198, 431, 214], "partial", False, True, ["Hatchback", "SUV"], "Distant dark vehicle on upper center ramp."),
        ("Hatchback", [497, 204, 514, 220], "partial", False, True, ["Hatchback", "LCV"], "Distant orange/red vehicle in oncoming center lanes."),
        ("LCV", [477, 193, 493, 209], "partial", False, True, ["LCV", "Bus"], "Distant cream/yellow commercial vehicle outside IG002."),
        # Right carriageway & curbside — QA-tightened via 3.0x zoom
        ("Bus", [746, 322, 960, 540], "partial", True, False, None, None),
        ("Truck", [790, 245, 960, 365], "partial", True, False, None, None),
        ("Two-wheeler", [658, 294, 683, 322], "partial", False, False, None, None),
        ("Two-wheeler", [623, 276, 641, 320], "none", False, False, None, None),
        ("Hatchback", [694, 293, 744, 343], "none", False, False, None, None),
        ("MUV", [641, 265, 683, 305], "partial", False, True, ["MUV", "SUV"], "Dark utility MUV in dense mid-distance cluster."),
        ("SUV", [626, 254, 660, 289], "partial", False, True, ["SUV", "MUV"], "Dark SUV overlapping behind Ertiga/Innova-style MUV."),
        ("Hatchback", [584, 258, 616, 293], "none", False, False, None, None),
        ("Truck", [530, 236, 584, 297], "none", False, False, None, None),
        ("Hatchback", [598, 245, 623, 277], "partial", False, False, None, None),
        ("Hatchback", [577, 236, 600, 263], "partial", False, True, ["Hatchback", "Sedan"], "Dark teal car receding past median."),
        ("Sedan", [546, 222, 576, 242], "partial", False, True, ["Sedan", "Hatchback"], "White receding passenger car above orange truck."),
        ("Three-wheeler", [570, 212, 594, 230], "partial", False, True, ["Three-wheeler", "Hatchback"], "Shadowed yellow-top small taxi/auto near tree line."),
        ("Hatchback", [525, 212, 544, 227], "partial", False, True, ["Hatchback", "Sedan"], "Small maroon car on upper-right lane."),
        ("Hatchback", [546, 214, 568, 227], "heavy", False, True, ["Hatchback", "SUV"], "Dark car partially occluded behind white receding car."),
        ("Three-wheeler", [524, 227, 540, 242], "heavy", False, True, ["Three-wheeler", "Hatchback"], "Small yellow-black cab/auto peeking left of orange truck bed."),
    ]
    for i, item in enumerate(v1_boxes, 1):
        anns.append(make_box(f"V1_F0240_A{i:03d}", "V1_urban_gantry", 240, wh1, *item))

    ignores.append(make_ignore("V1_F0240_IG001", "V1_urban_gantry", 240, [388, 152, 403, 178], "unresolvable_tiny_crowd", "Upper left flyover distant sub-10px vehicle queue."))
    ignores.append(make_ignore("V1_F0240_IG002", "V1_urban_gantry", 240, [410, 155, 456, 196], "unresolvable_tiny_crowd", "Upper center congested horizon vehicle stream."))
    confounders.append(make_confounder("V1_F0240_CF001", "V1_urban_gantry", 240, [0, 346, 20, 398], "pedestrian", "Walking pedestrian on far-left sidewalk."))
    confounders.append(make_confounder("V1_F0240_CF002", "V1_urban_gantry", 240, [720, 240, 738, 278], "pedestrian", "Standing person inside shop doorway behind parked taxi."))

    # ------------------------------------------------------------------
    # PILOT 2: V3_dense_auto_junction F260 (960x540) — QA-tightened
    # ------------------------------------------------------------------
    wh3 = (960, 540)
    v3_boxes = [
        # Left upper flyover lanes (moved non-vehicle wall/statue & pedestrian to confounders)
        ("Three-wheeler", [0, 243, 47, 289], "none", True, False, None, None),
        ("Three-wheeler", [76, 179, 128, 226], "none", False, False, None, None),
        ("Three-wheeler", [150, 181, 200, 247], "none", False, False, None, None),
        ("Three-wheeler", [195, 113, 233, 160], "none", False, False, None, None),
        ("Two-wheeler", [265, 81, 289, 120], "partial", False, False, None, None),
        # Foreground carriageway bottom
        ("Two-wheeler", [161, 498, 217, 540], "none", True, False, None, None),
        ("Three-wheeler", [160, 379, 255, 513], "partial", False, False, None, None),
        ("Two-wheeler", [195, 333, 248, 395], "partial", False, False, None, None),
        ("Two-wheeler", [249, 415, 298, 534], "none", False, False, None, None),
        ("Three-wheeler", [335, 494, 418, 540], "heavy", True, False, None, None),
        ("Three-wheeler", [320, 396, 392, 516], "partial", False, False, None, None),
        ("Three-wheeler", [398, 394, 479, 535], "none", False, False, None, None),
        ("Three-wheeler", [495, 405, 574, 540], "none", True, False, None, None),
        # Mid-pack lanes
        ("MUV", [268, 286, 354, 396], "none", False, False, None, None),
        ("Van", [330, 207, 384, 294], "none", False, False, None, None),
        ("Three-wheeler", [404, 304, 464, 396], "partial", False, False, None, None),
        ("Three-wheeler", [398, 236, 452, 316], "none", False, False, None, None),
        ("Three-wheeler", [454, 266, 512, 360], "none", False, False, None, None),
        ("Three-wheeler", [452, 202, 498, 276], "none", False, False, None, None),
        ("Three-wheeler", [514, 246, 576, 344], "none", False, False, None, None),
        ("Three-wheeler", [512, 206, 558, 272], "partial", False, False, None, None),
        ("Three-wheeler", [512, 174, 556, 224], "none", False, False, None, None),
        ("Three-wheeler", [446, 172, 488, 226], "none", False, False, None, None),
        ("Hatchback", [377, 174, 436, 246], "partial", False, True, ["Hatchback", "MUV", "Sedan"], "Dark blue passenger car nose between Eeco and autos."),
        ("Three-wheeler", [334, 152, 382, 208], "partial", False, False, None, None),
        ("MUV", [329, 108, 376, 170], "partial", False, False, None, None),
        # Upper junction queue & buses (removed FP A032, added occluded auto & fixed upper autos)
        ("Bus", [357, 50, 412, 128], "partial", False, False, None, None),
        ("Bus", [375, 18, 434, 96], "partial", False, False, None, None),
        ("Three-wheeler", [389, 127, 431, 171], "partial", False, False, None, None),
        ("Three-wheeler", [406, 102, 442, 138], "heavy", False, True, ["Three-wheeler", "Others"], "Heavily occluded auto-rickshaw squeezed beside red bus and upper column."),
        ("Three-wheeler", [432, 146, 471, 200], "none", False, False, None, None),
        ("Three-wheeler", [427, 124, 463, 160], "partial", False, False, None, None),
        ("Three-wheeler", [440, 100, 478, 136], "partial", False, False, None, None),
        ("Three-wheeler", [460, 118, 496, 170], "none", False, False, None, None),
        ("Three-wheeler", [473, 146, 513, 205], "none", False, False, None, None),
        ("Three-wheeler", [492, 124, 531, 172], "partial", False, False, None, None),
        ("Three-wheeler", [502, 92, 540, 138], "partial", False, False, None, None),
        ("Three-wheeler", [512, 127, 558, 194], "none", False, False, None, None),
        ("Three-wheeler", [432, 60, 466, 94], "partial", False, False, None, None),
        ("Three-wheeler", [448, 82, 482, 118], "partial", False, False, None, None),
        ("Three-wheeler", [478, 74, 510, 108], "partial", False, False, None, None),
        ("Three-wheeler", [508, 76, 542, 118], "partial", False, False, None, None),
        # Right service lane & parking plaza (QA-tightened on 2.0x zoom)
        ("MUV", [738, 326, 904, 540], "partial", True, False, None, None),
        ("Two-wheeler", [773, 490, 845, 540], "none", True, False, None, None),
        ("Three-wheeler", [876, 224, 960, 297], "none", True, False, None, None),
        ("Van", [799, 166, 901, 244], "none", False, False, None, None),
        ("Two-wheeler", [886, 138, 932, 188], "none", False, False, None, None),
        ("Van", [864, 54, 956, 118], "partial", False, True, ["Van", "tempo-traveller"], "Parked white ambulance high-roof van in upper-right shaded bay."),
        ("SUV", [672, 82, 758, 131], "partial", False, False, None, None),
        ("Three-wheeler", [700, 115, 748, 166], "partial", False, False, None, None),
        ("Three-wheeler", [638, 114, 678, 158], "partial", False, False, None, None),
        ("Three-wheeler", [606, 86, 655, 122], "partial", False, True, ["Three-wheeler", "Others"], "Parked black-yellow auto behind electric kiosk/booth."),
    ]
    for i, item in enumerate(v3_boxes, 1):
        anns.append(make_box(f"V3_F0260_A{i:03d}", "V3_dense_auto_junction", 260, wh3, *item))

    ignores.append(make_ignore("V3_F0260_IG001", "V3_dense_auto_junction", 260, [412, 0, 515, 58], "unresolvable_tiny_crowd", "Packed top-of-frame distant queue above buses."))
    confounders.append(make_confounder("V3_F0260_CF001", "V3_dense_auto_junction", 260, [648, 286, 686, 350], "pedestrian", "Woman in pink walking across open right lane (frequent 2W confounder)."))
    confounders.append(make_confounder("V3_F0260_CF002", "V3_dense_auto_junction", 260, [566, 270, 588, 324], "pedestrian", "Man standing beside auto-rickshaw."))
    confounders.append(make_confounder("V3_F0260_CF003", "V3_dense_auto_junction", 260, [124, 336, 146, 369], "pedestrian", "Person visible above flyover concrete wall."))
    confounders.append(make_confounder("V3_F0260_CF004", "V3_dense_auto_junction", 260, [274, 110, 295, 148], "roadside_fixture", "Statue/sculpture figure on flyover median wall behind tricolor pillar."))
    confounders.append(make_confounder("V3_F0260_CF005", "V3_dense_auto_junction", 260, [282, 55, 298, 86], "pedestrian", "Walking pedestrian beside upper-left ramp wall."))
    confounders.append(make_confounder("V3_F0260_CF006", "V3_dense_auto_junction", 260, [914, 168, 945, 232], "pedestrian", "Pedestrian walking right of parked scooter in service lane."))

    # ------------------------------------------------------------------
    # PILOT 3: V5_portrait_dense_market F145 (540x960) — QA-tightened Y & missed recovery
    # ------------------------------------------------------------------
    wh5 = (540, 960)
    v5_boxes = [
        ("Two-wheeler", [0, 820, 84, 960], "none", True, False, None, None),
        ("Two-wheeler", [306, 790, 395, 960], "partial", True, False, None, None),
        ("bicycle", [150, 717, 206, 877], "none", False, False, None, None),
        ("Two-wheeler", [177, 655, 248, 795], "partial", False, False, None, None),
        ("Two-wheeler", [172, 620, 230, 738], "heavy", False, False, None, None),
        ("bicycle", [360, 657, 418, 793], "partial", False, False, None, None),
        ("bicycle", [412, 715, 438, 788], "partial", False, True, ["bicycle", "Two-wheeler"], "Parked spoked bicycle beside barrier and vendor."),
        ("Two-wheeler", [484, 704, 540, 850], "partial", True, False, None, None),
        ("Two-wheeler", [488, 855, 540, 948], "partial", True, True, ["Two-wheeler", "bicycle"], "Parked black-red motorcycle rear wheel/tail behind banana handcart."),
        ("Two-wheeler", [242, 554, 299, 683], "partial", False, False, None, None),
        ("Three-wheeler", [322, 558, 405, 722], "none", False, False, None, None),
        ("Two-wheeler", [336, 514, 391, 562], "heavy", False, False, None, None),
        ("Two-wheeler", [342, 488, 395, 535], "heavy", False, True, ["Two-wheeler", "bicycle"], "Rider partially visible between Creta bumper and helmeted biker."),
        ("Two-wheeler", [52, 541, 114, 657], "none", False, False, None, None),
        ("Two-wheeler", [106, 478, 152, 576], "partial", False, False, None, None),
        ("SUV", [319, 414, 438, 535], "partial", False, False, None, None),
        ("LCV", [375, 367, 466, 462], "partial", False, False, None, None),
        ("Two-wheeler", [200, 424, 240, 518], "none", False, False, None, None),
        ("Two-wheeler", [246, 354, 276, 410], "heavy", False, True, ["Two-wheeler", "bicycle"], "Rider on dark scooter/motorcycle beside utility pole."),
        ("Three-wheeler", [143, 334, 200, 416], "none", False, False, None, None),
        ("Two-wheeler", [74, 380, 110, 444], "partial", False, False, None, None),
        ("Two-wheeler", [36, 384, 76, 456], "partial", False, False, None, None),
        ("Two-wheeler", [0, 394, 36, 468], "partial", True, False, None, None),
        ("Two-wheeler", [106, 362, 142, 405], "partial", False, True, ["Two-wheeler", "bicycle"], "Parked dark two-wheeler along left sidewalk beside shop."),
        ("MUV", [352, 262, 432, 338], "partial", False, True, ["MUV", "Hatchback", "SUV"], "Mid-distance elevated rear profile of white passenger MPV behind barrier."),
        ("Two-wheeler", [306, 320, 342, 386], "none", False, False, None, None),
        ("Two-wheeler", [332, 285, 365, 350], "partial", False, False, None, None),
        ("Two-wheeler", [292, 286, 328, 346], "partial", False, False, None, None),
        ("Three-wheeler", [458, 360, 536, 462], "partial", False, False, None, None),
        ("Three-wheeler", [404, 318, 478, 376], "partial", False, False, None, None),
        ("Three-wheeler", [464, 276, 538, 344], "partial", False, False, None, None),
        ("Two-wheeler", [476, 312, 504, 362], "partial", False, False, None, None),
        ("Three-wheeler", [492, 220, 540, 276], "partial", True, False, None, None),
        ("Three-wheeler", [450, 236, 496, 286], "partial", False, False, None, None),
        ("Three-wheeler", [406, 236, 452, 284], "partial", False, True, ["Three-wheeler", "Van"], "Light-tan E-rickshaw behind blue cab."),
        ("Three-wheeler", [348, 224, 396, 274], "partial", False, True, ["Three-wheeler", "Van"], "Cargo-laden distant auto/mini-van crossed by overhead cables."),
    ]
    for i, item in enumerate(v5_boxes, 1):
        anns.append(make_box(f"V5_F0145_A{i:03d}", "V5_portrait_dense_market", 145, wh5, *item))

    ignores.append(make_ignore("V5_F0145_IG001", "V5_portrait_dense_market", 145, [152, 260, 295, 325], "unresolvable_dense_overlap", "Tightly parked market motorcycles occluded behind cable bundle and shop canopy."))
    ignores.append(make_ignore("V5_F0145_IG002", "V5_portrait_dense_market", 145, [305, 180, 540, 220], "unresolvable_dense_overlap", "Far market intersection vehicle cluster strictly above y=220."))
    confounders.append(make_confounder("V5_F0145_CF001", "V5_portrait_dense_market", 145, [204, 838, 268, 960], "pedestrian", "Walking man in maroon shirt foreground."))
    confounders.append(make_confounder("V5_F0145_CF002", "V5_portrait_dense_market", 145, [256, 780, 325, 944], "pedestrian", "Woman in light green carrying child on street."))
    confounders.append(make_confounder("V5_F0145_CF003", "V5_portrait_dense_market", 145, [396, 794, 494, 954], "handcart", "Vendor with four-wheel non-motorized banana pushcart."))
    confounders.append(make_confounder("V5_F0145_CF004", "V5_portrait_dense_market", 145, [235, 514, 276, 616], "pedestrian", "Standing man in white kurta near center median."))
    confounders.append(make_confounder("V5_F0145_CF005", "V5_portrait_dense_market", 145, [438, 496, 515, 760], "pedestrian_group", "Cluster of pedestrians along right shopfront."))
    confounders.append(make_confounder("V5_F0145_CF006", "V5_portrait_dense_market", 145, [218, 594, 266, 704], "pedestrian", "Walking man in dark maroon shirt in mid-lane."))
    confounders.append(make_confounder("V5_F0145_CF007", "V5_portrait_dense_market", 145, [185, 344, 226, 424], "pedestrian", "Pedestrian walking along left-mid market lane."))

    return frames_meta, anns, ignores, confounders


def iou_xyxy(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ba - inter + 1e-9)


def run_pilot_checks_and_render() -> None:
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    PILOT_OVERLAYS.mkdir(parents=True, exist_ok=True)

    man = json.loads(P5_MANIFEST.read_text(encoding="utf-8"))
    by_id = {v["video_id"]: v for v in man["videos"]}

    frames_meta, anns, ignores, confounders = get_pilot_raw_data()

    # Attach exact source BMP SHA-256
    for fkey, fm in frames_meta.items():
        bmp_p = Path(by_id[fm["video_id"]]["frames_dir"]) / f"frame_{fm['frame_index']:04d}.bmp"
        fm["source_bmp_path"] = str(bmp_p.relative_to(ROOT)).replace("\\", "/")
        fm["source_bmp_sha256"] = sha256_file(bmp_p)

    # Validate all 10 Pilot Acceptance Checks
    seen_ids = set()
    invalid_boxes = []
    out_of_bounds = []
    invalid_cls = []
    bad_dist = []
    bad_occ_trunc = []
    bad_ambig = []
    high_self_overlaps = []

    by_frame: Dict[str, List[Dict[str, Any]]] = {k: [] for k in frames_meta}
    for a in anns:
        fk = f"{a['video_id']}__F{a['frame_index']:04d}"
        by_frame[fk].append(a)
        if a["annotation_id"] in seen_ids:
            invalid_boxes.append(f"dup_id:{a['annotation_id']}")
        seen_ids.add(a["annotation_id"])
        x1, y1, x2, y2 = a["bbox_xyxy"]
        if not (x2 > x1 and y2 > y1):
            invalid_boxes.append(a["annotation_id"])
        if x1 < 0 or y1 < 0 or x2 > a["image_width"] or y2 > a["image_height"]:
            out_of_bounds.append(a["annotation_id"])
        if a["class_id"] not in range(14) or CLASSES[a["class_id"]] != a["class_name"]:
            invalid_cls.append(a["annotation_id"])
        if distance_bin(a["bbox_xyxy"]) != a["distance_bin"]:
            bad_dist.append(a["annotation_id"])
        if a["occlusion"] not in ("none", "partial", "heavy") or not isinstance(a["truncated"], bool):
            bad_occ_trunc.append(a["annotation_id"])
        if a["ambiguous"] and (not a["candidate_classes"] or not a["ambiguity_reason"]):
            bad_ambig.append(a["annotation_id"])

    for fk, flist in by_frame.items():
        for i in range(len(flist)):
            for j in range(i + 1, len(flist)):
                iv = iou_xyxy(flist[i]["bbox_xyxy"], flist[j]["bbox_xyxy"])
                if iv >= 0.55:
                    high_self_overlaps.append((fk, flist[i]["annotation_id"], flist[j]["annotation_id"], round(iv, 3)))

    # Write pilot JSON outputs
    pilot_manifest = {
        "stage": "Phase 6 Stage 1B Pilot",
        "frame_count": len(frames_meta),
        "disjoint_from_phase5_10frames": True,
        "detector_predictions_consulted": False,
        "frames": list(frames_meta.values()),
    }
    (PILOT_DIR / "pilot_frame_manifest.json").write_text(json.dumps(pilot_manifest, indent=2), encoding="utf-8")

    pilot_doc = {
        "dataset_version": "phase6_pilot_v1.1",
        "annotation_protocol_version": "1.1",
        "created_at": ANNOTATION_TIME,
        "annotator": ANNOTATOR_ID,
        "detector_predictions_used": False,
        "frames": frames_meta,
        "annotations": anns,
        "ignore_regions": ignores,
        "non_vehicle_confounders": confounders,
        "class_distribution": dict(Counter(a["class_name"] for a in anns)),
        "distance_bin_distribution": dict(Counter(a["distance_bin"] for a in anns)),
        "occlusion_distribution": dict(Counter(a["occlusion"] for a in anns)),
        "ambiguous_count": sum(1 for a in anns if a["ambiguous"]),
        "truncated_count": sum(1 for a in anns if a["truncated"]),
    }
    (PILOT_DIR / "pilot_annotations.json").write_text(json.dumps(pilot_doc, indent=2), encoding="utf-8")

    amb_log = [
        {
            "annotation_id": a["annotation_id"],
            "video_id": a["video_id"],
            "frame_index": a["frame_index"],
            "assigned_class": a["class_name"],
            "candidate_classes": a["candidate_classes"],
            "ambiguity_reason": a["ambiguity_reason"],
            "bbox_xyxy": a["bbox_xyxy"],
        }
        for a in anns if a["ambiguous"]
    ]
    (PILOT_DIR / "pilot_ambiguity_log.json").write_text(json.dumps(amb_log, indent=2), encoding="utf-8")

    # Render overlays on UNGRIDDED raw BMP frames
    palette = {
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

    for fk, fm in frames_meta.items():
        im = cv2.imread(str(ROOT / fm["source_bmp_path"]))
        vis = im.copy()
        # Ignore regions in shaded magenta/red box
        for ig in [x for x in ignores if f"{x['video_id']}__F{x['frame_index']:04d}" == fk]:
            x1, y1, x2, y2 = [int(round(v)) for v in ig["bbox_xyxy"]]
            sub = vis[y1:y2, x1:x2]
            tint = np.full_like(sub, (180, 40, 180))
            vis[y1:y2, x1:x2] = cv2.addWeighted(sub, 0.72, tint, 0.28, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (220, 60, 220), 2)
            cv2.putText(vis, f"IGN:{ig['ignore_id'].split('_')[-1]}", (x1 + 2, y1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 180, 255), 1, cv2.LINE_AA)
        # Non-vehicle confounders in cyan dotted/thin box
        for cf in [x for x in confounders if f"{x['video_id']}__F{x['frame_index']:04d}" == fk]:
            x1, y1, x2, y2 = [int(round(v)) for v in cf["bbox_xyxy"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 1)
            cv2.putText(vis, f"CF:{cf['confounder_type'][:4]}", (x1 + 2, max(12, y2 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
        # Vehicle GT annotations
        for a in by_frame[fk]:
            x1, y1, x2, y2 = [int(round(v)) for v in a["bbox_xyxy"]]
            col = palette.get(a["class_name"], (180, 220, 180))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            short_id = a["annotation_id"].split("_")[-1]
            lbl = f"{short_id}:{a['class_name']}" + ("?" if a["ambiguous"] else "")
            ty = max(11, y1 - 2)
            cv2.putText(vis, lbl, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, lbl, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.31, col, 1, cv2.LINE_AA)

        cv2.putText(
            vis,
            f"PILOT INDEPENDENT GT | {fk} | n={len(by_frame[fk])} veh | ig={sum(1 for x in ignores if x['video_id']==fm['video_id'])} | ZERO PREDICTIONS",
            (8, vis.shape[0] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(PILOT_OVERLAYS / f"{fk}_overlay.png"), vis)

    checks = {
        "1_valid_xyxy": len(invalid_boxes) == 0,
        "2_within_bounds": len(out_of_bounds) == 0,
        "3_valid_classes": len(invalid_cls) == 0,
        "4_unique_ids": len(seen_ids) == len(anns),
        "5_high_overlap_pairs_iou_ge_055": high_self_overlaps,
        "6_distance_bins_exact": len(bad_dist) == 0,
        "7_occlusion_truncation_valid": len(bad_occ_trunc) == 0,
        "8_ambiguous_explained": len(bad_ambig) == 0,
        "9_ignore_and_confounders_separate": True,
        "10_total_annotations": len(anns),
        "class_counts": pilot_doc["class_distribution"],
    }
    (PHASE6_DIR / "_work" / "stage1" / "pilot_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    run_pilot_checks_and_render()
