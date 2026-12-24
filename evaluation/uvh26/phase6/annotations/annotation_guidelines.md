# VisionGuard AI — Phase 6, Stage 1A: Independent Ground-Truth Annotation Guidelines

**Version:** `1.1` (updated after Stage 1B Pilot Secondary Visual QA audit)  
**Workspace:** `evaluation/uvh26/phase6/annotations/`  
**Purpose:** Establish an auditable, reproducible, **zero-circularity** vehicle detection dataset on standardized Phase 5 held-out frames (`V1–V7`), strictly avoiding any reuse, import, or visual inspection of detector predictions.

---

## 1. Non-Negotiable Zero-Circularity Principle

1. **No detector seeding:** Bounding boxes MUST NEVER be imported from `detections_*.json`, `gt_audit_candidates.json`, tracking outputs, or any YOLO / OpenVINO model prediction.
2. **Raw-frame visual origination:** Every annotation must originate solely from inspecting the raw standardized image (plus prediction-free zoomed pixel-coordinate ruler crops when labeling small distant objects).
3. **Immutable baseline:** Phase 5 `manual_gt_annotations.json` (`10` frames, `314` objects) MUST NOT be modified or merged into `phase6_detection_gt_v1.json`. All `44` Phase 6 frames must be strictly disjoint from the Phase 5 `10`-frame set.

---

## 2. Bounding-Box Drawing Rules (XYXY)

1. **Coordinate Format:** `[x1, y1, x2, y2]` in pixel coordinates of the **original standardized frame** (`960x540` for `V1, V2, V3`; `540x960` for `V4, V5`; `960x576` for `V6`; `768x432` for `V7`), with `0 <= x1 < x2 <= image_width` and `0 <= y1 < y2 <= image_height`. Coordinates are rounded to at most 1 decimal place (or integer pixels).
2. **Tight Visible Fit:**
   - The box must tightly enclose the visible exterior contour of the vehicle (tires/wheels at ground contact, bumpers, roof/windshield, load bed/cargo box, side mirrors if protruding only minimally).
   - For **Two-wheelers** and **bicycles**, include the rider(s) and helmets together with the cycle as one compound object (standard traffic detection convention).
   - For **Three-wheelers**, include canopy, handlebars, wheels, and any rear/side visible passengers/cargo enclosure.
   - Avoid including empty road asphalt, shadows beneath the vehicle (unless inseparable at extreme distance), or adjacent vehicles unnecessarily.
3. **Occluded & Overhead-Bisected Objects (Visible Extent Only):**
   - Draw ONLY around the visibly discernible portion of the vehicle.
   - **Never hallucinate or extrapolate** hidden body halves behind trucks, walls, foliage, or other cars.
   - **Opaque overhead beam/gantry bisection (e.g., `Two-wheeler` riders under an overhead beam):** Never bridge a single box across empty asphalt below the beam or across an opaque structural beam (`V1_F0240` pilot lesson). Annotate only each visibly connected fragment exceeding the minimum size rule (marking fragmented upper-body rider visibility `"occlusion": "heavy"` and `"ambiguous": true` if wheels/bike chassis are completely hidden).
4. **Truncated Edge Vehicles:**
   - Vehicles partially cropped at any image border must still be annotated down to `x=0`/`y=0` or `x=image_width`/`y=image_height` as long as enough visible cue (`>= 10` px width or height, identifiable exterior) remains; set `truncated=true`.
5. **Single Box per Physical Instance:**
   - Never place two overlapping boxes for the same physical vehicle (e.g., a cab + container of one articulated/rigid truck must be one single box, and a vehicle cannot carry simultaneous duplicate `SUV` and `Hatchback` labels).
6. **Evidence Threshold for Roadside Figures vs `Two-wheeler` / `bicycle`:**
   - Label a small or partially occluded roadside figure as `Two-wheeler` or `bicycle` ONLY when cycle structure (wheels, frame, handlebars/headlamp, clear straddling/riding posture) is visually discernible.
   - If standing/crouching pedestrian posture lacks cycle cues, record it in `non_vehicle_confounders` (`confounder_type="pedestrian"`) — or `ignore_regions` (`uncertain_vehicle_like_object`) if genuinely undecidable — rather than guessing a vehicle class.
7. **Minimum Annotatable Size:**
   - Individual clearly separable vehicles with both width/height `>= 6 px` and recognizable bounding shape are annotated as individual instances (and binned into `distant`).
   - Blurry distant vehicle packs or sub-`6 px` horizon specks whose individual instances or boundaries cannot be resolved visually are placed in `ignore_regions` rather than guessed.

---

## 3. Exact 14-Class UVH-26 Taxonomy

Preserve the exact UVH-26 checkpoint IDs and spelling (case-sensitive):

| `class_id` | `class_name` | Visual Definition & Indian Traffic Cues | Canonical `coarse_group` |
|---:|---|---|---|
| `0` | `Hatchback` | Compact 2-box car with steep rear hatch / no projecting boot (e.g., Swift, i10, Santro, WagonR, Alto, Mumbai Kaali-Peeli compact taxis) | `passenger_vehicle` |
| `1` | `Sedan` | 3-box passenger car with distinct protruding trunk/boot & lower roofline (e.g., Dzire, City, Ciaz, Accent, SX4) | `passenger_vehicle` |
| `2` | `SUV` | High-clearance upright utility vehicle / rugged crossover (e.g., Scorpio, Bolero, Creta, Brezza, Safari, Fortuner) | `passenger_vehicle` |
| `3` | `MUV` | Elongated multi-purpose / 3-row MPV (e.g., Innova, Ertiga, Xylo, Tavera, Marazzo, Triber) | `passenger_vehicle` |
| `4` | `Bus` | Full-size multi-passenger transit/coach vehicle (BEST/city buses, state/private coaches, typically `> 28–32` seats) | `heavy_commercial` |
| `5` | `Truck` | Heavy/medium commercial rigid or multi-axle goods truck, tipper, tanker, container lorry (`>= 6` tires / heavy cab) | `heavy_commercial` |
| `6` | `Three-wheeler` | 3-wheeled motorized auto-rickshaws (passenger black/yellow/green autos, e-rickshaws, closed/open cargo 3-wheelers such as Ape/Piaggio) | `three_wheeler` |
| `7` | `Two-wheeler` | Motorized 2-wheelers: scooters (Activa/Jupiter), commuter motorcycles, sports/cruiser bikes + rider(s) | `two_wheeler` |
| `8` | `LCV` | Light Commercial Vehicle: small 4-wheel goods pickups/mini-trucks (e.g., Tata Ace / Chota Hathi, Bolero Pik-Up, Dost, closed micro-vans with pickup cab) | `heavy_commercial` |
| `9` | `Mini-bus` | Mid-sized passenger bus smaller than a full city coach (`~15–26` seats, shorter wheelbase, taller/wider than a tempo-traveller van) | `heavy_commercial` |
| `10` | `tempo-traveller` | Force Traveller / Winger / boxy high-roof commercial passenger shuttle van | `heavy_commercial` |
| `11` | `bicycle` | Non-motorized pedal cycle + rider | `two_wheeler` |
| `12` | `Van` | Boxy compact passenger/cargo van with flat nose or sliding doors (e.g., Maruti Omni, Maruti Eeco, ambulance-van body) | `passenger_vehicle` |
| `13` | `Others` | Motor vehicles not fitting classes `0–12` cleanly (e.g., tractors, construction cranes/earthmovers, specialized municipal vehicles) | `others` |

### Ambiguity Policy (`ambiguous=true`)
- **Do not silently merge classes or drop clear vehicles.**
- Whenever exact class boundary is uncertain (e.g., tiny distant car silhouettes between `Hatchback` vs `Sedan` vs `SUV`, elevated rear view of `Ertiga/Innova` vs `SUV`, heavy commercial `Truck` vs `LCV`, or `Van` vs `Mini-bus`), assign the most plausible primary `class_name`, set `"ambiguous": true`, populate `"candidate_classes"` with the plausible alternatives (e.g., `["Hatchback", "Sedan"]`), and state a concrete `"ambiguity_reason"`.
- Note on **Kaali-Peeli taxis** in Mumbai/urban footage: classify by physical vehicle body (`Hatchback` for Santro/Alto/WagonR style; `Sedan` for Padmini/Indigo/Dzire style) — NEVER label a 4-wheel taxi as `Three-wheeler`.

---

## 4. Distance-Bin Metadata Definition

Computed automatically from standardized-frame box area (`bbox_area = (x2 - x1) * (y2 - y1)`):

| `distance_bin` | Condition (`px²`) | Typical Scale in `960x540` |
|---|---|---|
| `near` | `bbox_area >= 6400.0` | `>= 80x80` equivalent foreground vehicles |
| `mid` | `1024.0 <= bbox_area < 6400.0` | `32x32` to `80x80` mid-distance vehicles |
| `distant` | `bbox_area < 1024.0` | `< 32x32` small/horizon vehicles |

---

## 5. Occlusion Categories (`occlusion`)

- **`none`**: `< 10%` of the visible vehicle silhouette is blocked; full profile/corners are clear.
- **`partial`**: `10%` to `< 50%` of the vehicle is blocked by another vehicle, rider, pedestrian, gantry pillar, or frame foliage/sign, while main structure remains clear.
- **`heavy`**: `>= 50%` of the vehicle is blocked (e.g., only rear windshield, roof band, hood, or side fender peeks out between adjacent vehicles), yet a distinct physical vehicle is unambiguously present.

---

## 6. Truncation Rule (`truncated`)

- Set `"truncated": true` if the vehicle visibly touches/extends past a frame border (practically `x1 <= 1.0` or `y1 <= 1.0` or `x2 >= image_width - 1.0` or `y2 >= image_height - 1.0` where part of the car body continues out of view).
- Set `"truncated": false` otherwise.

---

## 7. Ignore Regions & Non-Vehicle Confounders (Separate Metadata)

Store separately from `annotations` per frame — **never mixed into primary countable vehicle GT**:

1. **`ignore_regions`**:
   - `ignore_type = "unresolvable_dense_overlap"`: packed queue/horizon cluster where multiple vehicles overlap so heavily that individual instance boundaries cannot be separated cleanly.
   - `ignore_type = "unresolvable_tiny_crowd"`: distant horizon strip (`< ~8-10 px` height) where indistinct specks exist.
   - `ignore_type = "uncertain_vehicle_like_object"`: heavily shadowed/blurred blob where it is uncertain whether it is a vehicle vs roadside structure.
   - *Evaluation rule for Stage 2+: predictions falling inside an `ignore_region` with Intersection-over-Prediction-Area (`IoA >= 0.50`) are excluded from False Positive penalties, and missed ignore regions never count as False Negatives.*
   - **Mandatory GT Disjointness Rule:** An `ignore_region` MUST NEVER overlap any countable vehicle box in `annotations` by `IoA >= 0.50` (of the annotation's area; target `IoA = 0.0`). Where resolvable boundary vehicles sit adjacent to an unresolvable cluster, carve/tighten the `ignore_region` strictly around the unresolvable remainder so GT boxes remain unaffected.
2. **`non_vehicle_confounders`**:
   - Track visible `pedestrian`, `pedestrian_group`, `handcart`, or `roadside_fixture` objects in congested/sidewalk zones (`bbox_xyxy` + `confounder_type` + `notes`).
   - *Evaluation rule: used solely for diagnostic FP attribution (e.g., measuring how many `Two-wheeler` false positives match walking pedestrians), never penalized as missed vehicles or merged into the 14-class taxonomy.*

---

## 8. Canonical JSON Schema & Derived COCO Export

- **Canonical Source of Truth:** `phase6_detection_gt_v1.json`
  - Top-level keys: `dataset_version`, `created_at`, `annotator`, `annotation_protocol_version`, `excluded_phase5_frames`, `taxonomy`, `coarse_mapping`, `frames` (per-frame metadata: `frame_key`, `video_id`, `frame_index`, `image_width`, `image_height`, `source_bmp_sha256`, `selection_reason`, `scene_attributes`), `annotations` (list matching exact canonical schema), `ignore_regions`, `non_vehicle_confounders`, `reviewer_feedback`, `revision_history`.
- **COCO Export:** `phase6_detection_gt_v1_coco.json`
  - Strictly generated deterministically from `phase6_detection_gt_v1.json`.
  - Categories `0..13` matching exact UVH-26 IDs; XYWH bounding boxes `[x1, y1, w, h]`; `area = w * h`; `iscrowd = 0` for vehicle instances; `ignore_regions` exported with `iscrowd = 1` / `"ignore": true`.

---

## 9. Quality Control & Reviewer Procedure

1. Every frame undergoes:
   - Pass 1: Raw frame + 50px-labeled zoomed gridded crop inspection -> initial manual coordinates.
   - Pass 2 (Quantitative QA Gate): Full-resolution & zoomed verification overlay inspection confirming every box edge lies within `<= 5 px` of the visible exterior contour (specifically auditing vertical coordinates in tall portrait frames and dense mid-distance clusters), removing duplicates/false positives, recovering missed `>= 10 px` vehicles outside `ignore_regions`, and verifying occlusion/truncation/ambiguity flags.
   - Structural validation: Automated schema, boundary, XYXY ordering, unique ID, area-bin formula, border-truncation consistency (`x1<=1` / `y1<=1` / `x2>=W-1` / `y2>=H-1` -> `truncated=true`), `ignore_region` vs GT `IoA < 0.50` disjointness, and canonical-vs-COCO parity check.
2. Independent Reviewer Disclosure:
   - Record reviewer identity honestly in `reviewer_feedback.json`. If a human second annotator is unavailable offline, state `"independent_human_reviewer": "NOT AVAILABLE"` explicitly while logging every disagreement/fix caught by a separate secondary visual QA pass (`reviewer_type`: `"secondary_agent_qa_audit"`).
