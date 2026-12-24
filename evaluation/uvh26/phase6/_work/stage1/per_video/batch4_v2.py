"""Stage 1C Batch 4: V2_highway_street_60fps (8 frames: 30, 95, 145, 290, 355, 420, 610, 725)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_stage1c import build_and_render_video_batch


def run() -> None:
    sa = {"time_of_day": "daytime_overcast", "density": "moderate_arterial_road", "viewpoint": "dashcam_ego"}

    v2_data = {
        30: {
            "scene_attributes": sa,
            "boxes": [
                ("Hatchback", [0, 364, 114, 540], "none", True, True, ["Hatchback", "Sedan"], "Bottom-left white car fender truncated at frame border."),
                ("LCV", [232, 200, 480, 466], "none", False, True, ["LCV", "Three-wheeler"], "Blue Piaggio mini cargo pickup carrying gas cylinders."),
                ("Two-wheeler", [495, 280, 542, 378], "none", False, False, None, None),
                ("Two-wheeler", [584, 280, 640, 386], "none", False, False, None, None),
                ("Hatchback", [558, 290, 672, 372], "partial", False, False, None, None),
                ("Truck", [586, 214, 704, 366], "partial", False, False, None, None),
                ("Two-wheeler", [712, 250, 788, 426], "none", False, False, None, None),
                ("Two-wheeler", [818, 256, 922, 438], "none", False, False, None, None),
                ("Two-wheeler", [796, 260, 846, 378], "partial", False, False, None, None),
                ("LCV", [744, 264, 822, 362], "partial", False, False, None, None),
                ("Hatchback", [774, 298, 804, 344], "heavy", False, True, ["Hatchback", "Sedan"], "White oncoming passenger car peeking behind yellow pickup."),
            ],
            "ignores": [],
            "confounders": [],
        },
        95: {
            "scene_attributes": sa,
            "boxes": [
                ("MUV", [224, 212, 574, 496], "none", False, False, None, None),
                ("LCV", [512, 240, 608, 400], "heavy", False, False, None, None),
                ("Two-wheeler", [656, 292, 698, 378], "none", False, False, None, None),
                ("Hatchback", [625, 292, 704, 370], "partial", False, False, None, None),
                ("Truck", [636, 218, 742, 350], "partial", False, False, None, None),
                ("Two-wheeler", [708, 250, 792, 428], "none", False, False, None, None),
                ("Two-wheeler", [792, 260, 844, 382], "partial", False, False, None, None),
                ("Two-wheeler", [816, 252, 922, 440], "none", False, False, None, None),
                ("LCV", [750, 266, 830, 362], "partial", False, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        145: {
            "scene_attributes": sa,
            "boxes": [
                ("Two-wheeler", [26, 224, 304, 540], "none", True, False, None, None),
                ("Two-wheeler", [250, 264, 364, 456], "partial", False, False, None, None),
                ("MUV", [460, 232, 646, 424], "none", False, False, None, None),
                ("LCV", [606, 260, 650, 374], "heavy", False, False, None, None),
                ("Two-wheeler", [678, 292, 714, 370], "none", False, False, None, None),
                ("Hatchback", [650, 292, 716, 362], "partial", False, False, None, None),
                ("Truck", [662, 224, 748, 342], "partial", False, False, None, None),
                ("Two-wheeler", [708, 248, 792, 434], "none", False, False, None, None),
                ("Two-wheeler", [788, 254, 846, 388], "partial", False, False, None, None),
                ("Two-wheeler", [814, 248, 922, 440], "none", False, False, None, None),
                ("LCV", [744, 264, 832, 356], "partial", False, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        290: {
            "scene_attributes": sa,
            "boxes": [
                ("MUV", [0, 50, 348, 540], "none", True, True, ["MUV", "SUV"], "Force Trax Cruiser 10-seater utility vehicle truncated left."),
                ("Two-wheeler", [488, 276, 546, 366], "none", False, False, None, None),
                ("Two-wheeler", [522, 290, 560, 356], "partial", False, False, None, None),
                ("Two-wheeler", [576, 286, 622, 364], "none", False, False, None, None),
                ("MUV", [586, 266, 658, 342], "partial", False, False, None, None),
                ("Hatchback", [642, 294, 694, 342], "partial", False, False, None, None),
                ("Two-wheeler", [652, 294, 678, 348], "none", False, False, None, None),
                ("Truck", [644, 232, 712, 326], "heavy", False, False, None, None),
                ("Two-wheeler", [686, 238, 782, 452], "none", False, False, None, None),
                ("Two-wheeler", [762, 258, 810, 370], "partial", False, False, None, None),
                ("Two-wheeler", [796, 234, 886, 428], "none", False, False, None, None),
                ("LCV", [722, 264, 784, 336], "heavy", False, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        355: {
            "scene_attributes": sa,
            "boxes": [
                ("Hatchback", [0, 140, 466, 540], "none", True, False, None, None),
                ("MUV", [364, 194, 535, 424], "partial", False, True, ["MUV", "SUV"], "Force Trax Cruiser utility vehicle partially occluded behind WagonR."),
                ("Two-wheeler", [538, 278, 580, 352], "none", False, False, None, None),
                ("Two-wheeler", [564, 288, 594, 346], "partial", False, False, None, None),
                ("Two-wheeler", [600, 282, 642, 352], "none", False, False, None, None),
                ("MUV", [604, 268, 668, 338], "partial", False, False, None, None),
                ("Two-wheeler", [662, 290, 686, 338], "none", False, False, None, None),
                ("Hatchback", [652, 292, 698, 334], "heavy", False, False, None, None),
                ("Truck", [648, 238, 706, 318], "heavy", False, False, None, None),
                ("LCV", [676, 246, 744, 338], "partial", False, False, None, None),
                ("Two-wheeler", [718, 224, 830, 474], "none", False, False, None, None),
                ("Two-wheeler", [798, 236, 860, 424], "heavy", False, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        420: {
            "scene_attributes": sa,
            "boxes": [
                ("Two-wheeler", [204, 232, 346, 472], "none", False, False, None, None),
                ("Two-wheeler", [350, 260, 412, 404], "partial", False, False, None, None),
                ("Hatchback", [396, 244, 606, 428], "none", False, False, None, None),
                ("Two-wheeler", [596, 288, 634, 342], "partial", False, False, None, None),
                ("Two-wheeler", [630, 286, 660, 344], "none", False, False, None, None),
                ("MUV", [624, 270, 680, 332], "partial", False, False, None, None),
                ("Two-wheeler", [668, 290, 690, 332], "none", False, False, None, None),
                ("Hatchback", [656, 290, 694, 326], "heavy", False, False, None, None),
                ("Truck", [652, 240, 700, 312], "heavy", False, False, None, None),
                ("LCV", [690, 248, 766, 342], "none", False, False, None, None),
                ("Two-wheeler", [744, 200, 902, 518], "none", False, False, None, None),
                ("Two-wheeler", [756, 274, 804, 356], "heavy", False, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        610: {
            "scene_attributes": sa,
            "boxes": [
                ("Two-wheeler", [102, 224, 256, 514], "none", False, False, None, None),
                ("Two-wheeler", [268, 314, 315, 365], "heavy", False, True, ["Two-wheeler", "bicycle"], "Parked black motorcycle along left curb fence."),
                ("Two-wheeler", [305, 318, 362, 364], "partial", False, False, None, None),
                ("Hatchback", [424, 260, 608, 412], "none", False, False, None, None),
                ("Two-wheeler", [588, 286, 622, 346], "partial", False, False, None, None),
                ("Hatchback", [620, 268, 692, 346], "partial", False, False, None, None),
                ("Hatchback", [686, 286, 718, 324], "partial", False, False, None, None),
                ("LCV", [714, 248, 790, 340], "none", False, False, None, None),
                ("Two-wheeler", [770, 282, 792, 326], "partial", False, False, None, None),
                ("Two-wheeler", [780, 256, 834, 364], "none", False, False, None, None),
                ("Two-wheeler", [858, 210, 960, 466], "none", True, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        725: {
            "scene_attributes": sa,
            "boxes": [
                ("Truck", [0, 0, 420, 540], "none", True, False, None, None),
                ("Two-wheeler", [410, 294, 444, 344], "heavy", False, True, ["Two-wheeler", "bicycle"], "Parked black motorcycle along left curb wall."),
                ("Two-wheeler", [438, 298, 476, 342], "partial", False, False, None, None),
                ("Two-wheeler", [508, 264, 574, 368], "none", False, False, None, None),
                ("Hatchback", [596, 274, 686, 354], "none", False, False, None, None),
                ("Hatchback", [662, 268, 736, 328], "partial", False, False, None, None),
                ("Hatchback", [718, 282, 744, 314], "heavy", False, True, ["Hatchback", "Sedan"], "Small white car peeking beside yellow pickup."),
                ("LCV", [738, 240, 814, 340], "none", False, False, None, None),
                ("Two-wheeler", [780, 274, 804, 318], "partial", False, False, None, None),
                ("Two-wheeler", [802, 248, 862, 366], "none", False, False, None, None),
                ("Two-wheeler", [894, 196, 960, 462], "none", True, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
    }
    build_and_render_video_batch("V2_highway_street_60fps", v2_data)


if __name__ == "__main__":
    run()
