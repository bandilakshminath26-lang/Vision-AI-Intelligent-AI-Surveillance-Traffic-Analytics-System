"""Stage 1C Batch 3: V5_portrait_dense_market (5 frames: 15, 65, 125, 165, 205)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_stage1c import build_and_render_video_batch


def run() -> None:
    sa = {"time_of_day": "daytime", "density": "very_dense_market", "viewpoint": "elevated_oblique_market"}

    # Reusable background fixtures adjusted per frame visually from 50px grids
    def base_ig() -> list:
        return [
            ([152, 250, 300, 325], "unresolvable_dense_overlap", "Parked shopfront motorcycle row occluded behind cables and pedestrians."),
            ([305, 178, 540, 224], "unresolvable_dense_overlap", "Packed upper market intersection traffic behind overhead cables."),
        ]

    v5_data = {
        15: {
            "scene_attributes": sa,
            "boxes": [
                # Foreground & lower half
                ("Hatchback", [98, 702, 266, 862], "none", False, False, None, None),
                ("Two-wheeler", [0, 895, 22, 955], "heavy", True, True, ["Two-wheeler", "Three-wheeler"], "Left-truncated blue front bumper/fender entering lower-left."),
                ("Two-wheeler", [220, 622, 276, 754], "partial", False, False, None, None),
                ("Two-wheeler", [244, 658, 302, 796], "partial", False, False, None, None),
                ("Two-wheeler", [242, 578, 294, 686], "none", False, False, None, None),
                ("Two-wheeler", [340, 774, 414, 960], "partial", True, False, None, None),
                ("Three-wheeler", [366, 558, 444, 722], "none", False, False, None, None),
                ("bicycle", [380, 666, 434, 792], "partial", False, False, None, None),
                ("bicycle", [412, 715, 440, 788], "partial", False, True, ["bicycle", "Two-wheeler"], "Parked bicycle leaning beside barrier."),
                ("Two-wheeler", [494, 838, 540, 932], "partial", True, True, ["Two-wheeler", "bicycle"], "Parked black-red motorcycle tail wheel behind banana cart."),
                ("Two-wheeler", [486, 690, 540, 830], "partial", True, False, None, None),
                ("Two-wheeler", [386, 514, 434, 578], "partial", False, False, None, None),
                ("SUV", [380, 396, 494, 502], "partial", False, False, None, None),
                ("Hatchback", [440, 344, 520, 442], "partial", False, True, ["Hatchback", "SUV"], "Suzuki S-Presso blue compact hatchback behind white Creta."),
                # Left carriageway
                ("Two-wheeler", [118, 474, 168, 568], "none", False, False, None, None),
                ("Two-wheeler", [20, 542, 76, 646], "none", False, False, None, None),
                ("Two-wheeler", [212, 390, 252, 480], "none", False, False, None, None),
                ("Two-wheeler", [282, 384, 318, 456], "none", False, False, None, None),
                ("Two-wheeler", [302, 310, 338, 378], "none", False, False, None, None),
                ("MUV", [284, 260, 384, 356], "partial", False, True, ["MUV", "Hatchback", "SUV"], "White Ertiga MUV receding up market lane."),
                # Left shop curb parked bikes & 3W
                ("Three-wheeler", [156, 334, 214, 418], "none", False, False, None, None),
                ("Two-wheeler", [0, 418, 36, 468], "partial", True, False, None, None),
                ("Two-wheeler", [38, 384, 78, 456], "partial", False, False, None, None),
                ("Two-wheeler", [76, 380, 112, 444], "partial", False, False, None, None),
                ("Two-wheeler", [108, 362, 144, 405], "partial", False, True, ["Two-wheeler", "bicycle"], "Parked dark scooter beside shop."),
                # Right curb E-rickshaw & bikes
                ("Three-wheeler", [468, 360, 540, 466], "partial", True, False, None, None),
                ("Three-wheeler", [430, 318, 502, 376], "partial", False, False, None, None),
                ("Three-wheeler", [486, 262, 540, 336], "partial", True, False, None, None),
                ("Two-wheeler", [448, 304, 478, 366], "partial", False, False, None, None),
                ("Three-wheeler", [348, 224, 402, 276], "partial", False, True, ["Three-wheeler", "Van"], "Distant auto/mini-van crossed by overhead cables."),
                ("Three-wheeler", [428, 232, 476, 282], "partial", False, False, None, None),
                ("Three-wheeler", [490, 222, 540, 274], "partial", True, False, None, None),
            ],
            "ignores": base_ig(),
            "confounders": [
                ([396, 794, 494, 954], "handcart", "Banana vendor pushcart."),
                ([354, 816, 410, 960], "pedestrian", "Woman in green carrying child next to parked motorcycle."),
                ([252, 916, 302, 960], "pedestrian", "Pedestrian head/shoulders exiting bottom center."),
                ([438, 496, 515, 760], "pedestrian_group", "Cluster of pedestrians along right shopfront."),
                ([244, 344, 276, 412], "pedestrian", "Standing man in light-grey kurta left lane."),
                ([292, 262, 316, 314], "pedestrian", "Pedestrian in orange shirt walking away."),
            ],
        },
        65: {
            "scene_attributes": sa,
            "boxes": [
                ("Hatchback", [0, 772, 190, 960], "none", True, False, None, None),
                ("Two-wheeler", [340, 780, 418, 960], "partial", True, False, None, None),
                ("Two-wheeler", [208, 694, 272, 858], "none", False, False, None, None),
                ("Two-wheeler", [166, 616, 226, 762], "none", False, False, None, None),
                ("bicycle", [260, 560, 312, 692], "partial", False, False, None, None),
                ("Two-wheeler", [244, 526, 294, 646], "partial", False, False, None, None),
                ("Three-wheeler", [348, 558, 424, 720], "none", False, False, None, None),
                ("Two-wheeler", [304, 520, 358, 622], "partial", False, False, None, None),
                ("bicycle", [382, 664, 438, 792], "partial", False, False, None, None),
                ("bicycle", [412, 715, 440, 788], "partial", False, True, ["bicycle", "Two-wheeler"], "Parked bicycle beside barrier."),
                ("Two-wheeler", [486, 690, 540, 830], "partial", True, False, None, None),
                ("Two-wheeler", [494, 838, 540, 932], "partial", True, True, ["Two-wheeler", "bicycle"], "Parked black-red motorcycle tail behind banana cart."),
                ("Two-wheeler", [340, 496, 396, 564], "heavy", False, False, None, None),
                ("SUV", [346, 404, 466, 524], "partial", False, False, None, None),
                ("Hatchback", [414, 358, 500, 456], "partial", False, True, ["Hatchback", "SUV"], "Suzuki S-Presso blue compact hatchback behind white Creta."),
                # Left carriageway
                ("Two-wheeler", [106, 480, 152, 578], "none", False, False, None, None),
                ("Two-wheeler", [120, 444, 168, 526], "heavy", False, False, None, None),
                ("Two-wheeler", [242, 390, 282, 476], "none", False, False, None, None),
                ("Two-wheeler", [268, 342, 302, 416], "partial", False, False, None, None),
                ("Two-wheeler", [338, 282, 378, 356], "none", False, False, None, None),
                ("MUV", [324, 260, 412, 344], "partial", False, True, ["MUV", "Hatchback", "SUV"], "White Ertiga MUV moving up market street."),
                # Left parked bikes & 3W
                ("Three-wheeler", [162, 334, 218, 420], "none", False, False, None, None),
                ("Two-wheeler", [0, 418, 36, 468], "partial", True, False, None, None),
                ("Two-wheeler", [38, 384, 78, 456], "partial", False, False, None, None),
                ("Two-wheeler", [76, 380, 112, 444], "partial", False, False, None, None),
                ("Two-wheeler", [108, 362, 144, 405], "partial", False, True, ["Two-wheeler", "bicycle"], "Parked dark scooter beside shop."),
                # Right curb vehicles
                ("Three-wheeler", [468, 360, 540, 466], "partial", True, False, None, None),
                ("Three-wheeler", [442, 316, 516, 376], "partial", False, False, None, None),
                ("Three-wheeler", [478, 258, 540, 326], "partial", True, False, None, None),
                ("Two-wheeler", [476, 304, 504, 360], "partial", False, False, None, None),
                ("Three-wheeler", [362, 232, 412, 282], "partial", False, True, ["Three-wheeler", "Van"], "Auto-rickshaw crossed by cables."),
                ("Three-wheeler", [432, 234, 478, 284], "partial", False, False, None, None),
                ("Three-wheeler", [490, 222, 540, 274], "partial", True, False, None, None),
            ],
            "ignores": base_ig(),
            "confounders": [
                ([396, 794, 494, 954], "handcart", "Banana vendor pushcart."),
                ([310, 804, 372, 956], "pedestrian", "Woman in green carrying child beside parked motorcycle."),
                ([438, 496, 515, 760], "pedestrian_group", "Cluster of pedestrians along right shopfront."),
                ([240, 344, 272, 416], "pedestrian", "Walking man in white shirt left lane."),
                ([298, 260, 326, 320], "pedestrian", "Pedestrian in orange shirt walking away."),
                ([372, 578, 418, 694], "pedestrian", "Man in maroon shirt walking behind blue auto."),
            ],
        },
        125: {
            "scene_attributes": sa,
            "boxes": [
                # Foreground & lower half
                ("Two-wheeler", [28, 822, 118, 960], "none", True, False, None, None),
                ("Two-wheeler", [322, 774, 398, 960], "partial", True, False, None, None),
                ("bicycle", [180, 715, 236, 876], "none", False, False, None, None),
                ("Two-wheeler", [184, 650, 248, 782], "partial", False, False, None, None),
                ("Two-wheeler", [190, 610, 250, 720], "heavy", False, False, None, None),
                ("Two-wheeler", [278, 552, 326, 666], "partial", False, False, None, None),
                ("Three-wheeler", [328, 560, 410, 720], "none", False, False, None, None),
                ("bicycle", [256, 482, 298, 618], "partial", False, False, None, None),
                ("bicycle", [362, 658, 422, 793], "partial", False, False, None, None),
                ("bicycle", [412, 715, 440, 788], "partial", False, True, ["bicycle", "Two-wheeler"], "Parked bicycle beside barrier."),
                ("Two-wheeler", [486, 690, 540, 830], "partial", True, False, None, None),
                ("Two-wheeler", [488, 845, 540, 946], "partial", True, True, ["Two-wheeler", "bicycle"], "Parked black-red motorcycle tail behind banana cart."),
                ("Two-wheeler", [368, 502, 418, 572], "heavy", False, False, None, None),
                ("SUV", [328, 408, 448, 526], "partial", False, False, None, None),
                ("Hatchback", [386, 366, 474, 464], "partial", False, True, ["Hatchback", "SUV"], "Suzuki S-Presso blue compact hatchback behind white Creta."),
                # Left carriageway
                ("Two-wheeler", [14, 594, 72, 696], "none", False, False, None, None),
                ("Two-wheeler", [72, 524, 126, 632], "none", False, False, None, None),
                ("Two-wheeler", [192, 434, 232, 514], "none", False, False, None, None),
                ("Two-wheeler", [214, 402, 248, 472], "partial", False, False, None, None),
                ("Two-wheeler", [292, 312, 330, 386], "none", False, False, None, None),
                ("Two-wheeler", [296, 282, 332, 348], "none", False, False, None, None),
                ("Two-wheeler", [336, 282, 374, 352], "none", False, False, None, None),
                ("MUV", [344, 260, 434, 338], "partial", False, True, ["MUV", "Hatchback", "SUV"], "White Ertiga MUV mid-lane."),
                # Left parked bikes & 3W
                ("Three-wheeler", [146, 334, 202, 416], "none", False, False, None, None),
                ("Two-wheeler", [0, 418, 36, 468], "partial", True, False, None, None),
                ("Two-wheeler", [38, 384, 78, 456], "partial", False, False, None, None),
                ("Two-wheeler", [76, 380, 112, 444], "partial", False, False, None, None),
                ("Two-wheeler", [108, 362, 144, 405], "partial", False, True, ["Two-wheeler", "bicycle"], "Parked dark scooter beside shop."),
                ("Two-wheeler", [250, 350, 278, 406], "heavy", False, True, ["Two-wheeler", "bicycle"], "Dark scooter/bike behind utility pole."),
                # Right curb vehicles
                ("Three-wheeler", [462, 358, 538, 462], "partial", False, False, None, None),
                ("Three-wheeler", [418, 316, 490, 376], "partial", False, False, None, None),
                ("Three-wheeler", [466, 272, 538, 342], "partial", False, False, None, None),
                ("Three-wheeler", [492, 222, 540, 276], "partial", True, False, None, None),
                ("Three-wheeler", [448, 236, 496, 286], "partial", False, False, None, None),
                ("Three-wheeler", [406, 236, 452, 284], "partial", False, True, ["Three-wheeler", "Van"], "Light-tan E-rickshaw behind blue car."),
                ("Three-wheeler", [348, 224, 398, 274], "partial", False, True, ["Three-wheeler", "Van"], "Distant auto/mini-van crossed by cables."),
            ],
            "ignores": base_ig(),
            "confounders": [
                ([396, 794, 494, 954], "handcart", "Banana vendor pushcart."),
                ([190, 902, 250, 960], "pedestrian", "Walking man in maroon shirt foreground bottom."),
                ([256, 780, 324, 944], "pedestrian", "Woman in green carrying child on street."),
                ([252, 608, 312, 704], "pedestrian", "Crossing man in dark red shirt and jeans."),
                ([204, 342, 232, 412], "pedestrian", "Pedestrian walking along left lane."),
                ([438, 496, 515, 760], "pedestrian_group", "Cluster of pedestrians along right shopfront."),
            ],
        },
        165: {
            "scene_attributes": sa,
            "boxes": [
                ("bicycle", [118, 748, 176, 954], "none", False, False, None, None),
                ("Two-wheeler", [310, 774, 398, 960], "partial", True, False, None, None),
                ("Two-wheeler", [180, 672, 256, 822], "none", False, False, None, None),
                ("Two-wheeler", [140, 616, 206, 760], "none", False, False, None, None),
                ("Two-wheeler", [224, 558, 286, 686], "partial", False, False, None, None),
                ("bicycle", [214, 496, 260, 618], "partial", False, False, None, None),
                ("Three-wheeler", [296, 558, 382, 720], "none", False, False, None, None),
                ("Two-wheeler", [296, 514, 356, 578], "heavy", False, False, None, None),
                ("SUV", [304, 422, 426, 548], "partial", False, False, None, None),
                ("Hatchback", [366, 372, 456, 472], "partial", False, True, ["Hatchback", "SUV"], "Suzuki S-Presso blue compact hatchback behind white Creta."),
                ("bicycle", [354, 656, 416, 790], "partial", False, False, None, None),
                ("bicycle", [404, 712, 434, 788], "partial", False, True, ["bicycle", "Two-wheeler"], "Parked bicycle beside barrier."),
                ("Two-wheeler", [486, 690, 540, 830], "partial", True, False, None, None),
                ("Two-wheeler", [488, 845, 540, 946], "partial", True, True, ["Two-wheeler", "bicycle"], "Parked black-red motorcycle tail behind banana cart."),
                ("Two-wheeler", [286, 476, 344, 548], "heavy", False, False, None, None),
                # Left carriageway
                ("bicycle", [0, 488, 42, 594], "none", True, False, None, None),
                ("Two-wheeler", [100, 526, 146, 646], "none", False, False, None, None),
                ("Two-wheeler", [128, 452, 168, 538], "partial", False, False, None, None),
                ("Two-wheeler", [204, 418, 242, 504], "none", False, False, None, None),
                ("Two-wheeler", [254, 340, 286, 404], "partial", False, False, None, None),
                ("Two-wheeler", [318, 304, 354, 372], "none", False, False, None, None),
                ("Two-wheeler", [326, 280, 356, 340], "partial", False, False, None, None),
                ("Two-wheeler", [302, 274, 336, 330], "partial", False, False, None, None),
                ("MUV", [350, 260, 436, 336], "partial", False, True, ["MUV", "Hatchback", "SUV"], "White Ertiga MUV upper market lane."),
                # Left curb parked vehicles
                ("Three-wheeler", [142, 334, 200, 414], "none", False, False, None, None),
                ("Two-wheeler", [0, 418, 36, 468], "partial", True, False, None, None),
                ("Two-wheeler", [38, 384, 78, 456], "partial", False, False, None, None),
                ("Two-wheeler", [76, 380, 112, 444], "partial", False, False, None, None),
                ("Two-wheeler", [108, 362, 144, 405], "partial", False, True, ["Two-wheeler", "bicycle"], "Parked dark scooter beside shop."),
                # Right curb E-rickshaws
                ("Three-wheeler", [452, 362, 534, 464], "partial", False, False, None, None),
                ("Three-wheeler", [386, 314, 466, 376], "partial", False, False, None, None),
                ("Three-wheeler", [472, 280, 538, 344], "partial", False, False, None, None),
                ("Three-wheeler", [492, 224, 540, 278], "partial", True, False, None, None),
                ("Three-wheeler", [448, 240, 496, 288], "partial", False, False, None, None),
                ("Three-wheeler", [348, 224, 398, 274], "partial", False, True, ["Three-wheeler", "Van"], "Cargo-laden distant auto/van."),
            ],
            "ignores": base_ig(),
            "confounders": [
                ([396, 794, 494, 954], "handcart", "Banana vendor pushcart."),
                ([222, 822, 294, 960], "pedestrian", "Walking man in maroon shirt holding purple bag foreground."),
                ([276, 780, 342, 944], "pedestrian", "Woman in green carrying child on street."),
                ([438, 496, 515, 760], "pedestrian_group", "Cluster of pedestrians along right shopfront."),
                ([192, 342, 224, 412], "pedestrian", "Walking man in checked shirt."),
            ],
        },
        205: {
            "scene_attributes": sa,
            "boxes": [
                # Foreground & lower half
                ("bicycle", [16, 866, 80, 960], "none", True, False, None, None),
                ("Two-wheeler", [310, 774, 398, 960], "partial", True, False, None, None),
                ("Two-wheeler", [32, 720, 128, 902], "none", False, False, None, None),
                ("Two-wheeler", [176, 730, 260, 922], "none", False, False, None, None),
                ("Two-wheeler", [140, 620, 206, 764], "none", False, False, None, None),
                ("Three-wheeler", [240, 612, 356, 764], "none", False, False, None, None),
                ("Two-wheeler", [218, 558, 282, 668], "partial", False, False, None, None),
                ("Two-wheeler", [312, 580, 374, 686], "heavy", False, False, None, None),
                ("SUV", [266, 452, 410, 622], "partial", False, False, None, None),
                ("Hatchback", [354, 376, 448, 486], "partial", False, True, ["Hatchback", "SUV"], "Suzuki S-Presso blue compact hatchback cleanly visible."),
                ("bicycle", [336, 656, 405, 792], "partial", False, False, None, None),
                ("bicycle", [384, 675, 428, 786], "partial", False, True, ["bicycle", "Two-wheeler"], "Parked bicycle beside barrier."),
                ("Two-wheeler", [480, 682, 540, 838], "partial", True, False, None, None),
                ("Two-wheeler", [486, 845, 540, 946], "partial", True, True, ["Two-wheeler", "bicycle"], "Parked black-red motorcycle tail behind banana cart."),
                # Left carriageway
                ("Two-wheeler", [0, 576, 44, 668], "none", True, False, None, None),
                ("Two-wheeler", [50, 544, 114, 658], "none", False, False, None, None),
                ("bicycle", [58, 444, 98, 538], "none", False, False, None, None),
                ("Two-wheeler", [138, 434, 186, 542], "none", False, False, None, None),
                ("Two-wheeler", [168, 396, 206, 474], "partial", False, False, None, None),
                ("bicycle", [188, 502, 238, 622], "partial", False, False, None, None),
                ("Two-wheeler", [268, 312, 316, 374], "none", False, False, None, None),
                ("Three-wheeler", [274, 344, 358, 444], "partial", False, False, None, None),
                ("Two-wheeler", [330, 294, 366, 356], "none", False, False, None, None),
                ("MUV", [356, 262, 440, 338], "partial", False, True, ["MUV", "Hatchback", "SUV"], "White Ertiga MUV upper market lane."),
                # Left curb parked vehicles
                ("Three-wheeler", [140, 334, 198, 414], "none", False, False, None, None),
                ("Two-wheeler", [0, 418, 36, 468], "partial", True, False, None, None),
                ("Two-wheeler", [38, 384, 78, 456], "partial", False, False, None, None),
                ("Two-wheeler", [76, 380, 112, 444], "partial", False, False, None, None),
                ("Two-wheeler", [108, 362, 144, 405], "partial", False, True, ["Two-wheeler", "bicycle"], "Parked dark scooter beside shop."),
                # Right curb E-rickshaws
                ("Three-wheeler", [416, 386, 510, 494], "partial", False, False, None, None),
                ("Three-wheeler", [468, 366, 540, 446], "partial", True, False, None, None),
                ("Three-wheeler", [422, 326, 484, 388], "partial", False, False, None, None),
                ("Three-wheeler", [480, 330, 540, 396], "partial", True, False, None, None),
                ("Three-wheeler", [454, 290, 518, 342], "partial", False, False, None, None),
                ("Three-wheeler", [488, 250, 540, 310], "partial", True, False, None, None),
                ("Three-wheeler", [348, 224, 398, 274], "partial", False, True, ["Three-wheeler", "Van"], "Cargo-laden distant auto/van."),
            ],
            "ignores": base_ig(),
            "confounders": [
                ([396, 794, 494, 954], "handcart", "Banana vendor pushcart."),
                ([240, 774, 298, 944], "pedestrian", "Walking man in maroon shirt holding bag foreground."),
                ([300, 780, 360, 944], "pedestrian", "Woman in green carrying child on street."),
                ([438, 496, 515, 760], "pedestrian_group", "Cluster of pedestrians along right shopfront."),
                ([196, 342, 228, 412], "pedestrian", "Walking man in checked shirt left lane."),
            ],
        },
    }
    build_and_render_video_batch("V5_portrait_dense_market", v5_data)


if __name__ == "__main__":
    run()
