# VisionGuard AI — Phase 6, Stage 5: V8+ Dataset Acquisition, Quality & Annotation Protocol

## 1. Repository Audit: Why V8+ Collection Is Mandatory
Verified repository inventory ([stage5_preflight_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage5/stage5_preflight_audit.json)):
- Although `13` `.mp4` files exist in `datasets/`, SHA-256 deduplication proves they represent only **`8` unique source videos** (`REF_P34_highway` and `V1–V7`, with duplicate re-uploads under multiple timestamp prefixes in `datasets/uploaded_media/videos/`).
- **Zero `V8+` clips exist on disk.**
- Existing Stage 1 ground truth (`44` frames, `1,285` vehicles) contains **`0` night frames, `0` rain frames, `0` `tempo-traveller` instances, `0` `Others` instances, `8` `Mini-bus` instances**, and `793` unlinked COCO `person` boxes in `datasets/coco/` (usable solely as cut-out augmentation overlays, not Indian road evaluation frames).

---

## 2. Strict Scene Diversity, Anti-Duplication & Capture Quality Rules

### A. Anti-Near-Duplicate Acquisition Rules
1. **Hash & Perceptual Dedup Gate:** Compute raw video SHA-256 AND 1-fps perceptual frame pHash before ingesting any `V8+` clip. **Reject** re-encoded copies, trimmed sub-clips of an existing source ID (e.g. Pexels stock IDs already present: `13654799`, `14571103`, `13275503`, `15035729`, `14386292`, `13269027`), or clips sharing an identical background gantry/intersection within the same capture session unless separated strictly into different cameras/lighting windows and kept inside the **same `location_cluster_id`**.
2. **Minimum Geographic/Camera Separation:** No single static CCTV angle or road overpass may contribute `> 2` clips (`<= 12%` of total `V8+` frame budget). Every video must declare `location_cluster_id`, `camera_elevation` (`eye_level`, `mid_gantry`, `steep_overhead`), `aspect_orientation` (`landscape_16x9`, `portrait_9x16`), `lighting`, and `weather`.

### B. Minimum Capture Technical Quality Standards
- **Resolution Floor:** Native `>= 1280×720` (`720p`) landscape or `>= 720×1280` portrait before standardized downscale (`>= 1080p` / `4K` preferred so distant `<1024 px²` vehicles remain human-resolvable cleanly during manual annotation).
- **Frame Rate & Shutter:** `>= 15 fps` native, contiguous timeline (`>= 10 s` per clip, `>= 150–300` frames) to allow downstream ByteTrack E3 validation alongside frame detection; exclude heavily re-compressed (`< 2 Mbps` at 1080p), extreme motion-smear, or watermark-covered stock footage.
- **Standardized Ingestion Coordinates:** Preserve exact aspect ratio (`INTER_AREA`) — landscape `960×540` (or `1280×720`) and portrait `544×960` (or `720×1280`) matching dual-aspect inference geometry without crop/stretch distortion.

---

## 3. Target Collection Matrix (Grounded in Stage 3 & Stage 4 Failure Gaps)

| Scenario Bucket | Target Videos (`location_cluster` Distinct) | Target Annotated Frames | Minimum Instance / Condition Quotas | Stage 3 / Stage 4 Defect Addressed |
| :--- | :---: | :---: | :--- | :--- |
| **B1. Dense Urban Junctions & Mixed Autos** | `>= 4` (`>= 2` Land, `>= 2` Port) | 80–100 | `>= 600` instances; heavy queue overlaps & roadside stalls | Queue bleed (`406` loc FPs), `LCV <-> 3W` (`8` swaps), `Van` collapse |
| **B2. High-Speed Highways (Expressway / Flyover)** | `>= 4` (`>= 2` Land, `>= 2` Port) | 70–90 | `>= 180` distant `< 1024 px²` vehicles + `>= 80` `SUV` + `>= 80` `Sedan` | Horizon misses (`90` `<1024 px²` FNs), `SUV/Sedan/Hatchback` confusion |
| **B3. Commercial Fleet & Rare Subtypes** | `>= 5` (toll plaza / bus corridor / industrial feeder) | 80–100 | **`>= 70` `Mini-bus`, `>= 70` `tempo-traveller`, `>= 120` `Van`, `>= 120` `Truck`, `>= 40` `Others`** | Eliminates `Mini-bus` (`n=8`, `0` TP) & `tempo-traveller` (`0` GT / `9` FPs) deficits |
| **B4. Heavy Occlusion & Pedestrian-Dense Streets** | `>= 4` (markets, transit stops, bridge piers) | 70–90 | **`>= 300` `person` / `handcart` boxes** + `>= 120` `heavy` occlusion vehicles | Pedestrian->`Two-wheeler` (`21` FPs), fixture (`5` FPs), gantry bisection |
| **B5. Night & Low-Light Headlight Glare** | `>= 5` (sodium/LED arterial + unlit feeder + highway) | 80–100 | `>= 500` vehicles spanning halogen/LED bloom & dim `2W` silhouettes | Currently **`0`** Stage 1/5 night evaluation frames (`F-03`) |
| **B6. Rain, Wet Asphalt & Difficult Weather** | `>= 4` (monsoon rain, wiper streaks, wet specular glare, haze) | 60–80 | `>= 400` mixed vehicles + spray-occluded tail-lights | Currently **`0`** weather frames; wet reflection FPs untested |
| **B7. Steep Overhead & Close-Up Extremes + Negatives** | `>= 3` (`V6/V7`-style elevation extremes + empty roads) | 40–60 | `>= 15` empty road/static scenery negative frames + `>= 120` overhead vehicles | Fixes `V7` (`0/4` exact), `V6` (`F1=0.103`) pitch domain collapse |
| **TOTAL MINIMUM `V8+` TARGET** | **`>= 29` distinct location clips** | **`480–600` frames** | **`>= 3,500+` vehicles, `>= 300` `person` hard-negatives, `0` Stage 1 overlap** | Balanced coverage for `train_v2`, `val_v2`, and `test_extended_v2` |

### Portrait & Aspect Orientation Quota
Across the `>= 29` clips above, enforce **`>= 35%` native vertical (`9:16`) portrait videos** and **`<= 65%` native (`16:9`) landscape videos**, ensuring portrait performance in `V4/V5` is directly represented during both training and independent validation.

---

## 4. Independent Annotation, Parity & Visual QA Protocol (Section 6 Compliance)

All `V8+` frames MUST comply verbatim with **Stage 1 Protocol `v1.1`** ([annotation_guidelines.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/annotation_guidelines.md)) with automated enforcement via `_work/stage5/validate_v8_dataset.py`:

1. **Strict Prediction-Free Origination:**
   - Top-level JSON field `"detector_predictions_used": false` is mandatory.
   - Boxes must be created solely by inspecting standardized raw frames (plus zoomed coordinate-ruler grids for sub-32 px horizon objects) — **never imported from YOLO, OpenVINO, or ByteTrack predictions** (not even for pre-labeling review!).
2. **Tight XYXY & Class Consistency:**
   - Bounds `0 <= x1 < x2 <= image_width`, `0 <= y1 < y2 <= image_height`.
   - Exact 14-class UVH-26 taxonomy (`0..13`), plus **separate** `"hard_negative_persons"` (optional YOLO class `14` mapping during `D1` training) stored strictly outside the 14 vehicle evaluation categories.
   - `Kaali-Peeli` cabs labeled by physical body (`Hatchback` vs `Sedan`), never `Three-wheeler`. Riders stay merged into `Two-wheeler` / `bicycle`. Single box per rigid/articulated truck.
3. **Mandatory Instance Metadata (`distance_bin`, `occlusion`, `truncated`, `ambiguous`):**
   - `distance_bin`: `near` (`area >= 6400`), `mid` (`1024 <= area < 6400`), `distant` (`area < 1024`).
   - `occlusion`: `none` (`<10%`), `partial` (`10–50%`), `heavy` (`>=50%`); do not extrapolate hidden halves across gantry beams.
   - `truncated`: `true` if `x1 <= 1.0` or `y1 <= 1.0` or `x2 >= W - 1.0` or `y2 >= H - 1.0` while continuing past border; enforced deterministically by validator.
   - `ambiguous`: `true` + non-empty `candidate_classes` + `ambiguity_reason` whenever fine boundary is visually uncertain (`Hatchback`/`Sedan`/`SUV`).
4. **Ignore Regions (`IoA < 0.50` GT Disjointness) & Confounders:**
   - Sub-`6 px` horizon crowds / unresolvable dense overlap -> `ignore_regions` (`IoA` with every countable GT annotation strictly `< 0.50`).
   - Non-vehicle roadside objects (`pedestrian`, `pedestrian_group`, `handcart`, `roadside_fixture`) -> separate `non_vehicle_confounders`.
5. **COCO Export Parity & Multi-Pass Visual QA:**
   - Deterministic canonical -> COCO XYWH conversion verified by automated roundtrip check (`image_count`, `vehicle_count`, `ignore_count`, `per_class_counts`, and exact XYWH coordinates match 100%).
   - Mandatory Pass 1 (initial annotation) + Pass 2 (zoomed full-resolution visual overlay QA checking `<= 5 px` box tightness, zero duplicate instances, zero missed `>= 10 px` vehicles outside `ignore_regions`), logging every fix in `"revision_history"` and `"reviewer_feedback"`, and sealing each batch with an immutable SHA-256 integrity manifest.
