# VisionGuard AI — Phase 6, Stage 1B: Three-Frame Pilot Annotation Report

**Dataset Version:** `phase6_pilot_v1.1`  
**Protocol Version:** `1.1` ([annotation_guidelines.md](../annotation_guidelines.md))  
**Primary Annotator:** `senior_cv_engineer_primary`  
**Secondary Visual QA Pass:** `secondary_agent_qa_audit` (`db0582fc-e566-4b29-a66f-e57f52a033d5`)  
**Independent Human Reviewer:** `NOT AVAILABLE`  
**Zero-Circularity Status:** `VERIFIED (detector_predictions_used = false; Phase 5 10-frame GT and all prediction JSONs excluded and unread)`

---

## 1. Selected Pilot Frames & Selection Rationales

All three frames originate strictly from standardized Phase 5 held-out BMP sources, avoid the excluded 10-frame Phase 5 GT set (`V1_F150/F450`, `V3_F152/F456`, `V5_F106`), and were chosen strictly from raw candidate contact sheets (`pilot_candidates_V{1,3,5}.png`):

| Frame Key | Dimensions | Source BMP SHA-256 | Selection Rationale | Veh GT | Ignore Regions | Confounders |
|---|---:|---|---|---:|---:|---:|
| `V1_urban_gantry__F0240` | `960x540` | `FE9810F8AC815EE1D1E86E7BBF0E69FC8247063D208DA3387379AB5E31B68D7F` | Disjoint mid-clip urban arterial frame capturing BEST city bus behind gantry, container truck, Mumbai Kaali-Peeli taxis, white sedan, box LCV, motorcycles, bicycle, and multi-lane distant traffic. | `76` | `2` | `2` |
| `V3_dense_auto_junction__F0260` | `960x540` | `667895E7716942F264BA74A2508F4151E0B64C01222EB549FC681C3D8C2AAF97` | Disjoint mid-clip dense intersection frame with tightly stacked black-yellow `Three-wheeler`s, Ertiga `MUV`, Maruti Eeco `Van`, BEST `Bus`es, service-road ambulance `Van`, and crossing pedestrians. | `52` | `1` | `6` |
| `V5_portrait_dense_market__F0145` | `540x960` | `EDCB5F1AF0CE84750687426395E2CE9DCB60DADBA49E5FCA6CFE4A31EC32CCE4` | Disjoint 9:16 portrait market-street frame featuring cyclists (`bicycle`), numerous `Two-wheeler`s, E-rickshaws (`Three-wheeler`), Creta `SUV`, blue `LCV` pickup, and heavy pedestrian/pushcart clutter. | `36` | `2` | `7` |
| **Total** | — | — | **3 representative disjoint frames** | **164** | **5** | **15** |

---

## 2. Pilot Statistics (Post-QA v1.1)

- **Vehicle Instances:** `164` across `12` represented classes (`Three-wheeler=47`, `Two-wheeler=44`, `Hatchback=29`, `LCV=13`, `MUV=7`, `Sedan=6`, `Truck=4`, `bicycle=4`, `Bus=3`, `SUV=3`, `Van=3`, `Mini-bus=1`; `tempo-traveller=0`, `Others=0`).
- **Distance Bins:** `mid=86` (`52.4%`), `distant=54` (`32.9%`), `near=24` (`14.6%`).
- **Occlusion:** `partial=92`, `none=56`, `heavy=16`.
- **Ambiguous:** `55` instances logged with candidate alternatives and explicit reasons in [`pilot_ambiguity_log.json`](pilot_ambiguity_log.json).
- **Truncated Edge Vehicles:** `17` instances marked `truncated=true`.

---

## 3. Secondary Visual QA Audit Findings & Corrective Actions

Before scaling to 44 frames, an independent secondary visual QA reviewer (`secondary_agent_qa_audit`) inspected `annotation_guidelines.md`, `pilot_annotations.json`, the 50 px grid references, and all 3 overlays (`pilot_annotations.json` v1.0 had `153` vehicles). Every confirmed issue was re-verified on 2.0x–3.0x zoomed 50 px coordinate crops and resolved in Pilot `v1.1`:

1. **Cluster & Vertical Coordinate Shifts Fixed (`<= 3–5 px` tightness achieved):**
   - Corrected a ~15–22 px X/Y offset in `V1` right-midground cluster (`A060–A077`: parked taxi, green Ertiga `MUV`, dark `SUV`, Kaali-Peeli cabs, orange `Truck`, and distant receding cars), plus tightened Camry mirror (`A033`), LCV (`A035`), BEST bus (`A058` -> `A061`), and container truck top below building signage (`A059` -> `A062`, eliminating 36 px sign overlap).
   - Fixed vertical Y-coordinate offsets & lower wheel/bumper clipping across `V5` portrait (`540x960`), notably Hyundai Creta `SUV` bottom bumper/tires (`y2: 496 -> 535`), E-rickshaw `A011` (`y1: 540 -> 558, y2: 698 -> 722`), cyclists (`A003`, `A006`), riders (`A008`, `A012`, `A013`, `A016`, `A018`, `A019`), and right-lane E-rickshaws (`A029–A035`).
   - Fixed `V3` left auto right-fender clip (`A009` -> `A007`, `x2: 231 -> 255`), rider helmet clip (`A010` -> `A008`, `y1: 355 -> 333`), plaza auto shift (`A053` -> `A051`, `y: 132..174 -> 114..158`), and bottom border truncation flag (`A015` -> `A013`, `truncated=true`).
2. **False-Positive Boxes Removed / Reclassified (`5` removed from GT):**
   - `V1` former `A038` (`[486, 314, 509, 344]`) on empty asphalt removed; former `A071` shifted onto empty median recovered to actual maroon `Hatchback` `[525, 212, 544, 227]`.
   - `V3` former `A006` (`statue/fixture on median wall`) and `A007` (`roadside pedestrian beside ramp wall`) moved to `non_vehicle_confounders`; former `A032` spanning windshield of dark hatchback `A026` removed.
3. **Missed Vehicles Recovered & Ambiguity Flags Added:**
   - Recovered `V1` cream/white-shirt gantry riders (`[504, 327, 524, 345]`, `[555, 325, 576, 344]`), lower beam motorcycle (`[533, 370, 566, 408]`), 2 distant horizon vehicles outside `IG002`, and cab peeking left of orange truck.
   - Recovered `V3` occluded upper-queue `Three-wheeler` (`[406, 102, 442, 138]`) and kiosk-occluded plaza auto (`[606, 86, 655, 122]`).
   - Recovered `V5` parked right-edge motorcycle (`[488, 855, 540, 948]`), curb bicycle (`[412, 715, 438, 788]`), left-curb parked bikes (`[0, 394, 36, 468]`, `[106, 362, 142, 405]`), pole-occluded scooter (`[246, 354, 276, 410]`), and right-lane oncoming motorcycle (`[476, 312, 504, 362]`) & mid-distant E-rickshaws.
   - Relabeled `V1` compact school bus to `Mini-bus` (`ambiguous=true`, `["Mini-bus", "Bus"]`) and added required ambiguity flags to `V1_A011`, `V1_A063`, `V5_A020`, `V5_A028`.
4. **`ignore_regions` vs GT Disjointness Resolved:**
   - Tightened `V5_F0145_IG002` bottom to `y2=220` and `V3_F0260_IG001` bottom to `y2=58`, achieving `0` `ignore_gt_conflicts_ge_050`.
5. **Protocol Upgraded to `v1.1` & Validator Hardened:**
   - Updated [`annotation_guidelines.md`](../annotation_guidelines.md) with hard `ignore_region` disjointness, opaque overhead-beam bisection rules, pedestrian vs two-wheeler evidence threshold, and automated border-truncation checks in [`validate_and_export_stage1.py`](../../_work/stage1/validate_and_export_stage1.py).

---

## 4. Automated Acceptance Gate Summary (v1.1)

| Check | Outcome | Evidence |
|---|---|---|
| `validation_passed` / `error_count` / `warning_count` | `True / 0 / 0` | `pilot_val/val.json` |
| `phase5_disjoint_verified` | `True` | Verified against `manual_gt_annotations.json` |
| `high_overlap_pairs_ge_055` | `0` pairs | `pilot_checks.json` & `val.json` |
| `ignore_gt_conflicts_ge_050` | `0` conflicts | `val.json` |
| `canonical_vs_coco_parity` (all 5 checks) | `True` | `val.json` |
| Visual Overlay Inspection (3/3 refreshed overlays) | `PASS` | `pilot_visual_overlays/*.png` |

**Stage 1B Pilot Gate Decision:** **APPROVED TO SCALE TO STAGE 1C (44 FRAMES).**  
**Honest Reviewer Note:** `independent_human_reviewer = NOT AVAILABLE` in this offline engineering session; all QA checks were performed via independent secondary visual QA inspection plus automated geometry/schema checks.
