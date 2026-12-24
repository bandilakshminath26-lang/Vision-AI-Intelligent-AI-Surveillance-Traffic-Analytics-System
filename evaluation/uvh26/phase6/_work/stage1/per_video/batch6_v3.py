import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_stage1c import build_and_render_video_batch


def _v3_right_parking_base(extra_autos=None, ertiga_occ="none"):
    boxes = [
        ("Van", [864, 52, 958, 120], "partial", False, True, ["Van", "tempo-traveller"], "ambulance parked under right-side shed"),
        ("SUV", [682, 82, 764, 128], "partial", False, False, None, None),
        ("Two-wheeler", [890, 144, 938, 198], "none", False, False, None, None),
        ("Van", [800, 162, 906, 234], "none", False, False, None, None),
        ("Three-wheeler", [876, 220, 960, 298], "none", True, False, None, None),
        ("MUV", [754, 344, 938, 540], ertiga_occ, True, False, None, None),
    ]
    if extra_autos:
        boxes.extend(extra_autos)
    return boxes


V3_DATA = {
    35: {
        "scene_attributes": {
            "lighting": "daylight",
            "weather": "clear",
            "camera_angle": "elevated_flyover_overhead",
            "road_type": "urban_dense_junction",
            "motion_blur": "none",
            "density": "extreme",
        },
        "boxes": [
            # Left flyover lane
            ("Sedan", [258, 98, 286, 140], "heavy", False, True, ["Sedan", "Hatchback", "SUV", "MUV"], "white-and-blue car partially occluded behind tricolor pillar"),
            ("Three-wheeler", [214, 106, 240, 144], "partial", False, False, None, None),
            ("Hatchback", [122, 168, 200, 224], "none", False, False, None, None),
            ("SUV", [148, 444, 282, 540], "none", True, True, ["SUV", "Hatchback"], "dark foreground car with panoramic sunroof truncated at bottom"),
            ("Two-wheeler", [204, 382, 256, 464], "none", False, False, None, None),
            ("Two-wheeler", [254, 380, 304, 486], "partial", False, False, None, None),
            ("Two-wheeler", [294, 398, 348, 524], "partial", False, False, None, None),
            ("Two-wheeler", [330, 434, 382, 540], "none", True, False, None, None),
            # Right parking plaza
            *_v3_right_parking_base(
                extra_autos=[
                    ("Three-wheeler", [654, 108, 696, 154], "partial", False, False, None, None),
                    ("Three-wheeler", [702, 112, 752, 160], "none", False, False, None, None),
                ]
            ),
            # Main road foreground & lower road
            ("LCV", [486, 430, 650, 540], "none", True, False, None, None),
            ("Three-wheeler", [432, 374, 512, 514], "partial", False, False, None, None),
            ("Three-wheeler", [228, 284, 304, 412], "partial", False, False, None, None),
            ("Three-wheeler", [354, 292, 412, 412], "none", False, False, None, None),
            ("Three-wheeler", [414, 308, 474, 426], "partial", False, False, None, None),
            ("Three-wheeler", [504, 310, 584, 446], "none", False, False, None, None),
            # Mid-pack
            ("MUV", [292, 202, 368, 302], "none", False, False, None, None),
            ("Two-wheeler", [292, 184, 316, 218], "heavy", False, False, None, None),
            ("Van", [332, 156, 394, 248], "partial", False, True, ["Van", "Hatchback", "MUV"], "Silver tall-boy Maruti Eeco Van in dense lane."),
            ("Two-wheeler", [376, 212, 408, 256], "heavy", False, False, None, None),
            ("Three-wheeler", [364, 234, 420, 324], "partial", False, False, None, None),
            ("Sedan", [384, 154, 440, 234], "partial", False, True, ["Sedan", "Hatchback"], "dark blue car partly occluded in dense queue"),
            ("Three-wheeler", [424, 192, 468, 256], "partial", False, False, None, None),
            ("Three-wheeler", [426, 226, 476, 306], "partial", False, False, None, None),
            ("Three-wheeler", [456, 244, 514, 330], "partial", False, False, None, None),
            ("Three-wheeler", [516, 234, 578, 340], "none", False, False, None, None),
            ("Two-wheeler", [584, 254, 622, 338], "partial", False, False, None, None),
            ("Three-wheeler", [442, 154, 482, 206], "partial", False, False, None, None),
            ("Three-wheeler", [476, 174, 516, 240], "partial", False, False, None, None),
            ("Three-wheeler", [462, 146, 502, 198], "partial", False, False, None, None),
            ("Three-wheeler", [510, 194, 558, 258], "partial", False, False, None, None),
            ("Three-wheeler", [508, 158, 552, 218], "partial", False, False, None, None),
            # Top queue
            ("MUV", [334, 102, 376, 160], "partial", False, False, None, None),
            ("Two-wheeler", [366, 78, 386, 108], "partial", False, False, None, None),
            ("Bus", [372, 32, 422, 126], "partial", False, False, None, None),
            ("Bus", [388, 12, 436, 96], "partial", False, False, None, None),
            ("Three-wheeler", [382, 126, 414, 172], "partial", False, False, None, None),
            ("Three-wheeler", [414, 124, 446, 170], "partial", False, False, None, None),
            ("Three-wheeler", [442, 126, 476, 174], "partial", False, False, None, None),
            ("Three-wheeler", [480, 126, 514, 176], "partial", False, False, None, None),
            ("Three-wheeler", [514, 124, 550, 174], "partial", False, False, None, None),
            ("Three-wheeler", [396, 104, 426, 142], "partial", False, False, None, None),
            ("Three-wheeler", [424, 94, 454, 132], "partial", False, False, None, None),
            ("Three-wheeler", [454, 84, 484, 124], "partial", False, False, None, None),
            ("Three-wheeler", [470, 102, 504, 138], "partial", False, False, None, None),
            ("Three-wheeler", [498, 86, 532, 124], "partial", False, False, None, None),
            ("Three-wheeler", [426, 62, 456, 96], "heavy", False, True, ["Three-wheeler", "Others"], "distant upper-queue vehicle next to red bus"),
            ("Three-wheeler", [484, 62, 512, 96], "heavy", False, True, ["Three-wheeler", "Others"], "distant upper-queue auto near footbridge stairs"),
        ],
        "ignores": [
            ([430, 0, 518, 56], "unresolvable_tiny_crowd", "Distant congested traffic & pedestrians on upper road horizon"),
        ],
        "confounders": [
            ([276, 108, 300, 150], "roadside_fixture", "Median bronze statue near tricolor pillar"),
            ([612, 88, 656, 122], "roadside_fixture", "Static grey-black sidewalk utility booth with white signboard"),
            ([114, 326, 138, 376], "pedestrian", "Man leaning beside median wall on left lane"),
            ([558, 202, 594, 262], "pedestrian", "Woman walking past right lane autos"),
            ([574, 252, 592, 314], "pedestrian", "Standing man beside yellow-jacket scooterist"),
            ([624, 252, 666, 326], "pedestrian_group", "Two women standing on pavement right of yellow-jacket scooterist"),
        ],
    },
    195: {
        "scene_attributes": {
            "lighting": "daylight",
            "weather": "clear",
            "camera_angle": "elevated_flyover_overhead",
            "road_type": "urban_dense_junction",
            "motion_blur": "none",
            "density": "extreme",
        },
        "boxes": [
            # Left flyover lane
            ("Two-wheeler", [200, 120, 228, 166], "partial", False, False, None, None),
            ("Two-wheeler", [192, 166, 222, 220], "none", False, False, None, None),
            ("Three-wheeler", [104, 198, 166, 274], "none", False, False, None, None),
            ("Three-wheeler", [6, 224, 70, 306], "none", False, False, None, None),
            ("Two-wheeler", [172, 492, 232, 540], "partial", True, False, None, None),
            ("Two-wheeler", [242, 494, 296, 540], "partial", True, False, None, None),
            # Right parking plaza
            *_v3_right_parking_base(
                extra_autos=[
                    ("Three-wheeler", [654, 110, 692, 154], "partial", False, False, None, None),
                    ("Three-wheeler", [698, 116, 750, 166], "none", False, False, None, None),
                ]
            ),
            # Main road foreground & lower road
            ("Two-wheeler", [666, 428, 738, 540], "none", True, False, None, None),
            ("Three-wheeler", [486, 444, 616, 540], "none", True, False, None, None),
            ("SUV", [340, 486, 420, 540], "heavy", True, True, ["SUV", "Hatchback"], "dark car roof exiting bottom center-left frame"),
            ("Three-wheeler", [182, 346, 276, 488], "none", False, False, None, None),
            ("Two-wheeler", [228, 294, 268, 354], "partial", False, False, None, None),
            ("Three-wheeler", [324, 376, 398, 514], "none", False, False, None, None),
            ("Three-wheeler", [408, 344, 476, 482], "partial", False, False, None, None),
            ("Three-wheeler", [486, 310, 562, 446], "none", False, False, None, None),
            # Mid-pack
            ("MUV", [278, 240, 362, 362], "none", False, False, None, None),
            ("Two-wheeler", [348, 312, 390, 392], "partial", False, False, None, None),
            ("Three-wheeler", [404, 246, 464, 354], "partial", False, False, None, None),
            ("Three-wheeler", [522, 232, 586, 344], "none", False, False, None, None),
            ("Van", [324, 174, 388, 262], "partial", False, True, ["Van", "Hatchback", "MUV"], "Silver tall-boy Maruti Eeco Van in dense lane."),
            ("Sedan", [380, 152, 440, 236], "partial", False, True, ["Sedan", "Hatchback"], "dark blue car partly occluded in dense queue"),
            ("Three-wheeler", [426, 186, 480, 272], "partial", False, False, None, None),
            ("Three-wheeler", [476, 204, 524, 294], "partial", False, False, None, None),
            ("Three-wheeler", [518, 198, 570, 258], "partial", False, False, None, None),
            ("Three-wheeler", [516, 166, 560, 218], "partial", False, False, None, None),
            # Top queue
            ("Two-wheeler", [304, 158, 340, 206], "none", False, False, None, None),
            ("MUV", [324, 114, 376, 174], "partial", False, False, None, None),
            ("Three-wheeler", [338, 154, 386, 198], "partial", False, False, None, None),
            ("Three-wheeler", [386, 130, 422, 174], "partial", False, False, None, None),
            ("Three-wheeler", [422, 134, 458, 176], "partial", False, False, None, None),
            ("Three-wheeler", [444, 164, 482, 206], "partial", False, False, None, None),
            ("Three-wheeler", [476, 146, 510, 196], "partial", False, False, None, None),
            ("Two-wheeler", [368, 114, 392, 152], "partial", False, False, None, None),
            ("Bus", [354, 50, 404, 140], "partial", False, False, None, None),
            ("Bus", [376, 24, 426, 108], "partial", False, False, None, None),
            ("Three-wheeler", [414, 104, 446, 142], "partial", False, False, None, None),
            ("Three-wheeler", [432, 118, 466, 156], "partial", False, False, None, None),
            ("Three-wheeler", [460, 96, 492, 136], "partial", False, False, None, None),
            ("Three-wheeler", [484, 108, 516, 146], "partial", False, False, None, None),
            ("Three-wheeler", [506, 122, 542, 166], "partial", False, False, None, None),
            ("Three-wheeler", [424, 82, 454, 114], "partial", False, False, None, None),
            ("Three-wheeler", [458, 68, 488, 100], "partial", False, False, None, None),
            ("Three-wheeler", [494, 70, 526, 104], "partial", False, False, None, None),
        ],
        "ignores": [
            ([430, 0, 518, 56], "unresolvable_tiny_crowd", "Distant congested traffic & pedestrians on upper road horizon"),
        ],
        "confounders": [
            ([276, 108, 300, 150], "roadside_fixture", "Median bronze statue near tricolor pillar"),
            ([612, 88, 656, 122], "roadside_fixture", "Static grey-black sidewalk utility booth with white signboard"),
            ([114, 326, 138, 376], "pedestrian", "Man leaning beside median wall on left lane"),
            ([534, 126, 554, 174], "pedestrian", "Red-shirt pedestrian in upper right traffic lane"),
            ([584, 260, 608, 314], "pedestrian", "Man standing beside right lane auto"),
            ([642, 248, 672, 312], "pedestrian", "Woman walking on open curb"),
        ],
    },
    315: {
        "scene_attributes": {
            "lighting": "daylight",
            "weather": "clear",
            "camera_angle": "elevated_flyover_overhead",
            "road_type": "urban_dense_junction",
            "motion_blur": "none",
            "density": "extreme",
        },
        "boxes": [
            # Left flyover lane
            ("Three-wheeler", [134, 148, 168, 182], "partial", False, False, None, None),
            ("Three-wheeler", [46, 196, 106, 254], "heavy", False, False, None, None),
            ("Three-wheeler", [74, 214, 140, 296], "partial", False, False, None, None),
            # Right parking plaza
            *_v3_right_parking_base(
                extra_autos=[
                    ("Three-wheeler", [652, 108, 692, 152], "partial", False, False, None, None),
                    ("Three-wheeler", [702, 116, 748, 162], "none", False, False, None, None),
                ]
            ),
            # Main road foreground
            ("Three-wheeler", [148, 396, 256, 540], "none", True, False, None, None),
            ("Two-wheeler", [202, 344, 248, 444], "partial", False, False, None, None),
            ("Three-wheeler", [324, 394, 408, 540], "none", True, False, None, None),
            ("SUV", [338, 486, 422, 540], "heavy", True, True, ["SUV", "Hatchback"], "dark car roof exiting bottom center-left frame"),
            ("Three-wheeler", [412, 408, 492, 540], "none", True, False, None, None),
            ("Three-wheeler", [508, 424, 608, 540], "none", True, False, None, None),
            ("Three-wheeler", [518, 298, 612, 428], "none", False, False, None, None),
            ("Three-wheeler", [410, 286, 482, 398], "partial", False, False, None, None),
            ("Two-wheeler", [896, 496, 960, 540], "partial", True, True, ["Two-wheeler"], "Helmeted rider and pillion passenger on bottom-right truncated motorcycle."),
            # Mid-pack
            ("MUV", [272, 278, 360, 412], "none", False, False, None, None),
            ("Van", [316, 206, 388, 304], "partial", False, True, ["Van", "Hatchback", "MUV"], "Silver tall-boy Maruti Eeco Van in dense lane."),
            ("Three-wheeler", [426, 246, 492, 356], "partial", False, False, None, None),
            ("Sedan", [382, 152, 442, 238], "partial", False, True, ["Sedan", "Hatchback"], "dark blue car partly occluded in dense queue"),
            ("Three-wheeler", [480, 214, 536, 306], "partial", False, False, None, None),
            ("Three-wheeler", [522, 224, 586, 328], "none", False, False, None, None),
            ("Three-wheeler", [516, 184, 566, 242], "partial", False, False, None, None),
            # Top queue
            ("Two-wheeler", [308, 168, 344, 216], "none", False, False, None, None),
            ("MUV", [322, 114, 374, 176], "partial", False, False, None, None),
            ("Three-wheeler", [330, 178, 380, 226], "partial", False, False, None, None),
            ("Three-wheeler", [340, 154, 388, 196], "partial", False, False, None, None),
            ("Three-wheeler", [398, 134, 438, 180], "partial", False, False, None, None),
            ("Three-wheeler", [444, 160, 488, 220], "partial", False, False, None, None),
            ("Three-wheeler", [478, 144, 518, 202], "partial", False, False, None, None),
            ("Three-wheeler", [506, 128, 546, 178], "partial", False, False, None, None),
            ("Bus", [346, 60, 398, 148], "partial", False, False, None, None),
            ("Bus", [378, 26, 426, 108], "partial", False, False, None, None),
            ("Two-wheeler", [380, 116, 404, 150], "partial", False, False, None, None),
            ("Three-wheeler", [406, 104, 434, 136], "partial", False, False, None, None),
            ("Three-wheeler", [434, 114, 466, 154], "partial", False, False, None, None),
            ("Three-wheeler", [462, 98, 494, 138], "partial", False, False, None, None),
            ("Three-wheeler", [480, 118, 514, 160], "partial", False, False, None, None),
            ("Three-wheeler", [434, 74, 464, 108], "partial", False, False, None, None),
            ("Three-wheeler", [462, 74, 490, 106], "partial", False, False, None, None),
            ("Three-wheeler", [488, 82, 518, 118], "partial", False, False, None, None),
        ],
        "ignores": [
            ([430, 0, 518, 56], "unresolvable_tiny_crowd", "Distant congested traffic & pedestrians on upper road horizon"),
        ],
        "confounders": [
            ([280, 108, 304, 150], "roadside_fixture", "Median bronze statue near tricolor pillar"),
            ([612, 88, 656, 122], "roadside_fixture", "Static grey-black sidewalk utility booth with white signboard"),
            ([114, 326, 138, 376], "pedestrian", "Man leaning beside median wall on left lane"),
            ([694, 336, 738, 404], "pedestrian", "Woman walking across open lane"),
        ],
    },
    370: {
        "scene_attributes": {
            "lighting": "daylight",
            "weather": "clear",
            "camera_angle": "elevated_flyover_overhead",
            "road_type": "urban_dense_junction",
            "motion_blur": "none",
            "density": "extreme",
        },
        "boxes": [
            # Left flyover lane
            ("Three-wheeler", [188, 134, 230, 186], "none", False, False, None, None),
            ("Three-wheeler", [104, 158, 148, 206], "partial", False, False, None, None),
            # Right parking plaza
            *_v3_right_parking_base(
                extra_autos=[
                    ("Three-wheeler", [652, 108, 692, 152], "partial", False, False, None, None),
                    ("Three-wheeler", [700, 118, 748, 168], "none", False, False, None, None),
                ]
            ),
            # Main road foreground
            ("Three-wheeler", [128, 412, 240, 540], "none", True, False, None, None),
            ("Two-wheeler", [198, 354, 248, 448], "partial", False, False, None, None),
            ("Three-wheeler", [318, 404, 400, 540], "none", True, False, None, None),
            ("Three-wheeler", [408, 434, 488, 540], "none", True, False, None, None),
            ("Three-wheeler", [556, 462, 668, 540], "none", True, False, None, None),
            ("Three-wheeler", [404, 326, 472, 444], "partial", False, False, None, None),
            ("Three-wheeler", [482, 304, 550, 424], "none", False, False, None, None),
            ("Two-wheeler", [896, 496, 960, 540], "partial", True, True, ["Two-wheeler"], "Helmeted rider and pillion passenger on bottom-right truncated motorcycle."),
            # Mid-pack
            ("MUV", [268, 296, 358, 424], "none", False, False, None, None),
            ("Two-wheeler", [332, 314, 370, 380], "partial", False, False, None, None),
            ("Van", [316, 222, 390, 316], "partial", False, True, ["Van", "Hatchback", "MUV"], "Silver tall-boy Maruti Eeco Van in dense lane."),
            ("Three-wheeler", [420, 260, 484, 368], "partial", False, False, None, None),
            ("Sedan", [380, 174, 442, 260], "partial", False, True, ["Sedan", "Hatchback"], "dark blue car partly occluded in dense queue"),
            ("Three-wheeler", [484, 208, 536, 298], "partial", False, False, None, None),
            ("Three-wheeler", [518, 240, 582, 350], "none", False, False, None, None),
            ("Three-wheeler", [510, 186, 556, 256], "partial", False, False, None, None),
            # Top queue
            ("Two-wheeler", [280, 200, 314, 252], "none", False, False, None, None),
            ("MUV", [320, 126, 376, 188], "partial", False, False, None, None),
            ("Three-wheeler", [316, 198, 364, 246], "partial", False, False, None, None),
            ("Three-wheeler", [334, 174, 378, 226], "partial", False, False, None, None),
            ("Three-wheeler", [394, 164, 432, 206], "partial", False, False, None, None),
            ("Three-wheeler", [438, 186, 480, 248], "partial", False, False, None, None),
            ("Three-wheeler", [468, 172, 508, 224], "partial", False, False, None, None),
            ("Three-wheeler", [492, 158, 532, 208], "partial", False, False, None, None),
            ("Bus", [336, 52, 392, 134], "partial", False, False, None, None),
            ("Bus", [372, 22, 424, 102], "partial", False, False, None, None),
            ("Two-wheeler", [380, 118, 406, 152], "partial", False, False, None, None),
            ("Two-wheeler", [400, 126, 426, 162], "partial", False, True, ["Two-wheeler"], "partially occluded scooterist beside front bus"),
            ("Three-wheeler", [428, 134, 462, 178], "partial", False, False, None, None),
            ("Three-wheeler", [462, 122, 496, 166], "partial", False, False, None, None),
            ("Three-wheeler", [496, 132, 530, 178], "partial", False, False, None, None),
            ("Three-wheeler", [444, 102, 474, 136], "partial", False, False, None, None),
            ("Three-wheeler", [472, 102, 502, 140], "partial", False, False, None, None),
            ("Three-wheeler", [428, 72, 458, 104], "partial", False, False, None, None),
            ("Three-wheeler", [458, 72, 486, 104], "partial", False, False, None, None),
            ("Three-wheeler", [482, 82, 512, 118], "partial", False, False, None, None),
        ],
        "ignores": [
            ([430, 0, 518, 56], "unresolvable_tiny_crowd", "Distant congested traffic & pedestrians on upper road horizon"),
        ],
        "confounders": [
            ([280, 108, 304, 150], "roadside_fixture", "Median bronze statue near tricolor pillar"),
            ([612, 88, 656, 122], "roadside_fixture", "Static grey-black sidewalk utility booth with white signboard"),
            ([154, 132, 174, 174], "pedestrian", "White-shirt pedestrian walking up left flyover lane"),
            ([114, 326, 138, 376], "pedestrian", "Man leaning beside median wall on left lane"),
            ([722, 366, 764, 434], "pedestrian", "Woman walking across right roadway"),
        ],
    },
    415: {
        "scene_attributes": {
            "lighting": "daylight",
            "weather": "clear",
            "camera_angle": "elevated_flyover_overhead",
            "road_type": "urban_dense_junction",
            "motion_blur": "none",
            "density": "extreme",
        },
        "boxes": [
            # Left flyover lane
            ("Three-wheeler", [194, 92, 226, 132], "partial", False, False, None, None),
            ("Three-wheeler", [148, 126, 192, 176], "partial", False, False, None, None),
            # Right parking plaza
            *_v3_right_parking_base(
                extra_autos=[
                    ("Three-wheeler", [664, 118, 718, 178], "none", False, False, None, None),
                    ("Three-wheeler", [698, 110, 750, 162], "partial", False, False, None, None),
                ]
            ),
            # Main road foreground
            ("Three-wheeler", [112, 428, 236, 540], "none", True, False, None, None),
            ("Two-wheeler", [196, 370, 250, 466], "partial", False, False, None, None),
            ("Three-wheeler", [308, 412, 392, 540], "none", True, False, None, None),
            ("Three-wheeler", [404, 444, 488, 540], "none", True, False, None, None),
            ("Three-wheeler", [592, 478, 690, 540], "none", True, False, None, None),
            ("Three-wheeler", [408, 344, 488, 476], "partial", False, False, None, None),
            ("Three-wheeler", [474, 322, 546, 444], "none", False, False, None, None),
            ("Two-wheeler", [896, 496, 960, 540], "partial", True, True, ["Two-wheeler"], "Helmeted rider and pillion passenger on bottom-right truncated motorcycle."),
            # Mid-pack
            ("MUV", [256, 308, 344, 434], "none", False, False, None, None),
            ("Van", [306, 236, 382, 336], "partial", False, True, ["Van", "Hatchback", "MUV"], "Silver tall-boy Maruti Eeco Van in dense lane."),
            ("Three-wheeler", [420, 272, 488, 376], "partial", False, False, None, None),
            ("Sedan", [376, 190, 438, 278], "partial", False, True, ["Sedan", "Hatchback"], "dark blue car partly occluded in dense queue"),
            ("Three-wheeler", [484, 228, 544, 326], "partial", False, False, None, None),
            ("Three-wheeler", [522, 238, 586, 348], "none", False, False, None, None),
            ("Three-wheeler", [516, 198, 566, 268], "partial", False, False, None, None),
            ("Three-wheeler", [510, 166, 556, 224], "partial", False, False, None, None),
            # Top queue
            ("Two-wheeler", [262, 228, 298, 282], "none", False, False, None, None),
            ("Three-wheeler", [304, 204, 356, 266], "partial", False, False, None, None),
            ("MUV", [310, 126, 368, 192], "partial", False, False, None, None),
            ("Three-wheeler", [324, 178, 372, 234], "partial", False, False, None, None),
            ("Three-wheeler", [396, 172, 436, 220], "partial", False, False, None, None),
            ("Three-wheeler", [446, 186, 490, 250], "partial", False, False, None, None),
            ("Three-wheeler", [478, 166, 518, 224], "partial", False, False, None, None),
            ("Bus", [336, 60, 392, 144], "partial", False, False, None, None),
            ("Bus", [368, 26, 422, 108], "partial", False, False, None, None),
            ("Two-wheeler", [376, 128, 406, 168], "partial", False, False, None, None),
            ("Two-wheeler", [408, 134, 436, 172], "partial", False, False, None, None),
            ("Three-wheeler", [430, 138, 466, 186], "partial", False, False, None, None),
            ("Three-wheeler", [466, 132, 500, 178], "partial", False, False, None, None),
            ("Three-wheeler", [502, 138, 538, 184], "partial", False, False, None, None),
            ("Three-wheeler", [442, 108, 472, 144], "partial", False, False, None, None),
            ("Three-wheeler", [470, 108, 502, 144], "partial", False, False, None, None),
            ("Three-wheeler", [428, 78, 456, 112], "partial", False, False, None, None),
            ("Three-wheeler", [458, 78, 486, 112], "partial", False, False, None, None),
            ("Three-wheeler", [484, 86, 516, 122], "partial", False, False, None, None),
        ],
        "ignores": [
            ([430, 0, 518, 56], "unresolvable_tiny_crowd", "Distant congested traffic & pedestrians on upper road horizon"),
        ],
        "confounders": [
            ([280, 108, 304, 150], "roadside_fixture", "Median bronze statue near tricolor pillar"),
            ([612, 88, 656, 122], "roadside_fixture", "Static grey-black sidewalk utility booth with white signboard"),
            ([224, 132, 242, 172], "pedestrian", "Pedestrian walking up left flyover lane"),
            ([114, 326, 138, 376], "pedestrian", "Man leaning beside median wall on left lane"),
            ([736, 404, 782, 474], "pedestrian", "Woman walking across right roadway"),
        ],
    },
    535: {
        "scene_attributes": {
            "lighting": "daylight",
            "weather": "clear",
            "camera_angle": "elevated_flyover_overhead",
            "road_type": "urban_dense_junction",
            "motion_blur": "none",
            "density": "extreme",
        },
        "boxes": [
            # Left flyover lane
            ("Two-wheeler", [190, 176, 222, 228], "none", False, False, None, None),
            # Right parking plaza
            *_v3_right_parking_base(
                extra_autos=[
                    ("Three-wheeler", [702, 122, 750, 174], "none", False, False, None, None),
                    ("Three-wheeler", [748, 116, 800, 168], "partial", False, False, None, None),
                ],
                ertiga_occ="partial",
            ),
            # Main road foreground
            ("Three-wheeler", [308, 442, 398, 540], "none", True, False, None, None),
            ("Three-wheeler", [404, 456, 490, 540], "none", True, False, None, None),
            ("Three-wheeler", [532, 476, 632, 540], "none", True, False, None, None),
            ("Three-wheeler", [412, 358, 496, 488], "none", False, False, None, None),
            ("Three-wheeler", [510, 332, 582, 454], "none", False, False, None, None),
            ("Two-wheeler", [896, 496, 960, 540], "partial", True, True, ["Two-wheeler"], "Helmeted rider and pillion passenger on bottom-right truncated motorcycle."),
            # Mid-pack
            ("MUV", [254, 314, 346, 452], "none", False, False, None, None),
            ("Van", [306, 246, 384, 346], "partial", False, True, ["Van", "Hatchback", "MUV"], "Silver tall-boy Maruti Eeco Van in dense lane."),
            ("Three-wheeler", [416, 280, 484, 386], "partial", False, False, None, None),
            ("Sedan", [374, 196, 434, 286], "partial", False, True, ["Sedan", "Hatchback"], "dark blue car partly occluded in dense queue"),
            ("Three-wheeler", [474, 232, 536, 336], "partial", False, False, None, None),
            ("Three-wheeler", [526, 240, 594, 350], "none", False, False, None, None),
            ("Three-wheeler", [514, 198, 570, 276], "partial", False, False, None, None),
            # Top queue
            ("Three-wheeler", [298, 224, 350, 284], "partial", False, False, None, None),
            ("MUV", [302, 138, 360, 206], "partial", False, False, None, None),
            ("Three-wheeler", [316, 194, 364, 246], "partial", False, False, None, None),
            ("Three-wheeler", [396, 190, 438, 234], "partial", False, False, None, None),
            ("Three-wheeler", [446, 204, 492, 268], "partial", False, False, None, None),
            ("Three-wheeler", [478, 178, 520, 238], "partial", False, False, None, None),
            ("Bus", [344, 72, 402, 156], "partial", False, False, None, None),
            ("Bus", [378, 26, 430, 112], "partial", False, False, None, None),
            ("Two-wheeler", [374, 152, 404, 198], "partial", False, False, None, None),
            ("Two-wheeler", [408, 152, 432, 194], "partial", False, False, None, None),
            ("Three-wheeler", [428, 148, 466, 202], "partial", False, False, None, None),
            ("Three-wheeler", [466, 138, 502, 186], "partial", False, False, None, None),
            ("Three-wheeler", [524, 138, 562, 188], "partial", False, False, None, None),
            ("Three-wheeler", [442, 112, 476, 150], "partial", False, False, None, None),
            ("Three-wheeler", [474, 114, 508, 152], "partial", False, False, None, None),
            ("Three-wheeler", [428, 84, 458, 118], "partial", False, False, None, None),
            ("Three-wheeler", [462, 84, 492, 120], "partial", False, False, None, None),
            ("Three-wheeler", [488, 90, 520, 128], "partial", False, False, None, None),
        ],
        "ignores": [
            ([430, 0, 518, 56], "unresolvable_tiny_crowd", "Distant congested traffic & pedestrians on upper road horizon"),
        ],
        "confounders": [
            ([280, 108, 304, 150], "roadside_fixture", "Median bronze statue near tricolor pillar"),
            ([612, 88, 656, 122], "roadside_fixture", "Static grey-black sidewalk utility booth with white signboard"),
            ([266, 72, 282, 114], "pedestrian", "Pedestrian on left flyover lane"),
            ([114, 326, 138, 376], "pedestrian", "Man leaning beside median wall on left lane"),
            ([736, 464, 780, 540], "pedestrian", "Man walking in front of parked white Ertiga"),
        ],
    },
    595: {
        "scene_attributes": {
            "lighting": "daylight",
            "weather": "clear",
            "camera_angle": "elevated_flyover_overhead",
            "road_type": "urban_dense_junction",
            "motion_blur": "none",
            "density": "extreme",
        },
        "boxes": [
            # Left flyover lane
            ("Three-wheeler", [268, 62, 294, 104], "partial", False, False, None, None),
            ("Two-wheeler", [120, 182, 178, 232], "none", False, False, None, None),
            # Right parking plaza
            *_v3_right_parking_base(
                extra_autos=[
                    ("Three-wheeler", [700, 122, 746, 174], "none", False, False, None, None),
                    ("Three-wheeler", [742, 112, 792, 166], "partial", False, False, None, None),
                ]
            ),
            # Main road foreground
            ("Three-wheeler", [304, 456, 398, 540], "none", True, False, None, None),
            ("Three-wheeler", [404, 470, 490, 540], "none", True, False, None, None),
            ("Three-wheeler", [554, 496, 650, 540], "none", True, False, None, None),
            ("Three-wheeler", [418, 364, 502, 496], "none", False, False, None, None),
            ("Three-wheeler", [522, 342, 592, 474], "none", False, False, None, None),
            ("Three-wheeler", [582, 346, 672, 478], "none", False, False, None, None),
            ("Two-wheeler", [896, 496, 960, 540], "partial", True, True, ["Two-wheeler"], "Helmeted rider and pillion passenger on bottom-right truncated motorcycle."),
            # Mid-pack
            ("MUV", [248, 326, 346, 466], "none", False, False, None, None),
            ("Van", [304, 248, 382, 348], "partial", False, True, ["Van", "Hatchback", "MUV"], "Silver tall-boy Maruti Eeco Van in dense lane."),
            ("Three-wheeler", [442, 294, 512, 404], "partial", False, False, None, None),
            ("Sedan", [372, 202, 434, 290], "partial", False, True, ["Sedan", "Hatchback"], "dark blue car partly occluded in dense queue"),
            ("Three-wheeler", [476, 250, 540, 356], "partial", False, False, None, None),
            ("Three-wheeler", [534, 214, 592, 294], "none", False, False, None, None),
            ("Three-wheeler", [468, 214, 524, 294], "partial", False, False, None, None),
            # Top queue
            ("Three-wheeler", [294, 220, 350, 276], "partial", False, False, None, None),
            ("MUV", [298, 146, 356, 212], "partial", False, False, None, None),
            ("Three-wheeler", [318, 192, 370, 246], "partial", False, False, None, None),
            ("Three-wheeler", [386, 198, 428, 244], "partial", False, False, None, None),
            ("Three-wheeler", [436, 214, 480, 274], "partial", False, False, None, None),
            ("Bus", [350, 72, 408, 158], "partial", False, False, None, None),
            ("Bus", [382, 22, 434, 108], "partial", False, False, None, None),
            ("Two-wheeler", [372, 166, 404, 206], "partial", False, False, None, None),
            ("Two-wheeler", [408, 168, 436, 204], "partial", False, False, None, None),
            ("Three-wheeler", [424, 162, 464, 214], "partial", False, False, None, None),
            ("Three-wheeler", [464, 146, 502, 198], "partial", False, False, None, None),
            ("Three-wheeler", [522, 140, 562, 192], "partial", False, False, None, None),
            ("Three-wheeler", [438, 120, 470, 160], "partial", False, False, None, None),
            ("Three-wheeler", [468, 118, 502, 158], "partial", False, False, None, None),
            ("Three-wheeler", [424, 92, 456, 128], "partial", False, False, None, None),
            ("Three-wheeler", [458, 92, 490, 128], "partial", False, False, None, None),
            ("Three-wheeler", [486, 96, 518, 134], "partial", False, False, None, None),
        ],
        "ignores": [
            ([430, 0, 518, 56], "unresolvable_tiny_crowd", "Distant congested traffic & pedestrians on upper road horizon"),
        ],
        "confounders": [
            ([280, 108, 304, 150], "roadside_fixture", "Median bronze statue near tricolor pillar"),
            ([612, 88, 656, 122], "roadside_fixture", "Static grey-black sidewalk utility booth with white signboard"),
            ([114, 326, 138, 376], "pedestrian", "Man leaning beside median wall on left lane"),
            ([702, 434, 750, 512], "pedestrian", "Man walking on open roadway beside parked white Ertiga"),
        ],
    },
}


if __name__ == "__main__":
    build_and_render_video_batch("V3_dense_auto_junction", V3_DATA)
