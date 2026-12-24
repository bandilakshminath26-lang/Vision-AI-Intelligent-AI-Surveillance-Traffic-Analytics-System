"""Stage 1C Batch 1: V7_overhead_sparse_road (4 frames) & V6_indian_street_closeup (4 frames)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_stage1c import build_and_render_video_batch


def run() -> None:
    v7_data = {
        80: {
            "scene_attributes": {"time_of_day": "daytime", "density": "sparse", "viewpoint": "overhead_nadir"},
            "boxes": [
                ("Hatchback", [267, 72, 416, 332], "none", False, True, ["Hatchback", "Sedan"], "Overhead view of white Toyota Prius fastback/liftback."),
            ],
            "ignores": [
                ([520, 0, 582, 10], "uncertain_vehicle_like_object", "Parked dark wheel/bumper sliver (<10 px height) at top border."),
            ],
            "confounders": [],
        },
        140: {
            "scene_attributes": {"time_of_day": "daytime", "density": "empty_road", "viewpoint": "overhead_nadir"},
            "boxes": [],
            "ignores": [
                ([520, 0, 582, 10], "uncertain_vehicle_like_object", "Parked dark wheel/bumper sliver (<10 px height) at top border."),
            ],
            "confounders": [],
        },
        200: {
            "scene_attributes": {"time_of_day": "daytime", "density": "sparse", "viewpoint": "overhead_nadir"},
            "boxes": [
                ("Hatchback", [110, 0, 260, 256], "none", True, True, ["Hatchback", "Sedan"], "Top-truncated overhead view of silver Prius fastback/liftback."),
                ("Sedan", [316, 220, 494, 432], "none", True, True, ["Sedan", "Hatchback"], "Bottom-truncated overhead view of red passenger sedan."),
            ],
            "ignores": [
                ([520, 0, 582, 10], "uncertain_vehicle_like_object", "Parked dark wheel/bumper sliver (<10 px height) at top border."),
            ],
            "confounders": [],
        },
        335: {
            "scene_attributes": {"time_of_day": "daytime", "density": "sparse", "viewpoint": "overhead_nadir"},
            "boxes": [
                ("Sedan", [118, 102, 304, 432], "none", True, True, ["Sedan", "Hatchback"], "Bottom-truncated overhead view of white luxury fastback sedan."),
            ],
            "ignores": [
                ([520, 0, 582, 10], "uncertain_vehicle_like_object", "Parked dark wheel/bumper sliver (<10 px height) at top border."),
            ],
            "confounders": [],
        },
    }

    v6_data = {
        5: {
            "scene_attributes": {"time_of_day": "daytime", "density": "closeup_moderate", "viewpoint": "street_level_rear"},
            "boxes": [
                ("Three-wheeler", [0, 0, 192, 300], "none", True, False, None, None),
                ("Hatchback", [178, 34, 336, 198], "partial", False, False, None, None),
                ("Three-wheeler", [300, 0, 688, 342], "none", True, False, None, None),
                ("MUV", [650, 22, 960, 348], "partial", True, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        18: {
            "scene_attributes": {"time_of_day": "daytime", "density": "closeup_moderate", "viewpoint": "street_level_rear"},
            "boxes": [
                ("Three-wheeler", [0, 0, 112, 245], "none", True, False, None, None),
                ("Hatchback", [98, 0, 246, 148], "partial", True, False, None, None),
                ("Three-wheeler", [224, 0, 606, 290], "none", True, False, None, None),
                ("MUV", [578, 0, 960, 298], "partial", True, False, None, None),
                ("Hatchback", [896, 292, 960, 576], "partial", True, True, ["Hatchback", "Sedan"], "Right-truncated silver passenger car front bumper entering bottom-right."),
            ],
            "ignores": [],
            "confounders": [],
        },
        48: {
            "scene_attributes": {"time_of_day": "daytime", "density": "closeup_moderate", "viewpoint": "street_level_rear"},
            "boxes": [
                ("Hatchback", [0, 0, 52, 118], "heavy", True, True, ["Hatchback", "Sedan"], "Top-left truncated white Swift front grille/headlamp."),
                ("Three-wheeler", [34, 0, 420, 272], "none", True, False, None, None),
                ("MUV", [380, 0, 854, 278], "partial", True, False, None, None),
                ("Hatchback", [808, 0, 960, 208], "partial", True, False, None, None),
                ("Hatchback", [714, 114, 960, 576], "none", True, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
        70: {
            "scene_attributes": {"time_of_day": "daytime", "density": "closeup_moderate", "viewpoint": "street_level_rear"},
            "boxes": [
                ("Three-wheeler", [0, 0, 282, 344], "none", True, False, None, None),
                ("MUV", [240, 28, 718, 352], "partial", False, False, None, None),
                ("Hatchback", [664, 50, 956, 280], "partial", False, False, None, None),
                ("SUV", [762, 22, 960, 95], "heavy", True, True, ["SUV", "MUV"], "Roofline, roof rails and rear window of white SUV/MUV parked behind Ritz."),
                ("Hatchback", [574, 88, 960, 576], "none", True, False, None, None),
            ],
            "ignores": [],
            "confounders": [],
        },
    }

    build_and_render_video_batch("V7_overhead_sparse_road", v7_data)
    build_and_render_video_batch("V6_indian_street_closeup", v6_data)


if __name__ == "__main__":
    run()
