# VisionGuard AI — Phase 6, Stage 1: Independent Ground-Truth Annotation Quality Report

**Dataset Version:** `phase6_detection_gt_v1` (Protocol `v1.1`, Final QA revision `1.1.2`)  
**Workspace:** `evaluation/uvh26/phase6/annotations/`  
**Status:** **Stage 1 Complete — Validated (`0` Errors, `0` Warnings); STOPPED Prior to Stage 2**

---

## 1. Non-Circularity & Data Cleanliness Declaration

- **Zero Detector-Prediction Consultation (`detector_predictions_used = false`):** All `1,285` vehicle bounding boxes, `58` ignore regions, and `97` non-vehicle confounders across `44` held-out frames were drawn strictly from scratch using raw standardized video frames and prediction-free `50px` pixel-ruler grid overlays.
- **No Phase 5 Circularity Inheritance:** Neither `manual_gt_annotations.json` coordinates nor any `detections_*.json`, `tracking_*.json`, YOLO26n, or UVH-26 outputs were inspected, imported, or used as starting boxes.
- **Strict Phase 5 Frame Disjointness (`phase5_disjoint_verified = true`):** All `44` annotated frames (`3` Stage 1B Pilot + `41` Stage 1C expansion) are 100% disjoint from the `10` Phase 5 manual-GT frames (`V1 F150/450`, `V2 F180/560`, `V3 F152/456`, `V4 F190`, `V5 F106`, `V6 F36`, `V7 F214`).
- **Frozen Pilot History Preserved:** `annotations/pilot/pilot_annotations.json` remains preserved as Stage 1B `v1.1` historical evidence, while cross-frame and secondary-QA refinements (`V5_F0145_A017`, `V5_F0145_A023`, `V5_F0145_A037`, `V3_F0260_A015`) are tracked cleanly inside `phase6_detection_gt_v1.json` (`revision_history`).

---

## 2. Dataset Overview & Per-Video Allocation

| Video ID | Resolution (W×H) | Pilot Frames | Stage 1C Frames | Total Frames | Vehicle Instances |
|---|---:|---:|---:|---:|---:|
| `V1_urban_gantry` | `960×540` | `1` (`240`) | `7` (`30, 120, 195, 300, 360, 500, 600`) | `8` | `378` |
| `V2_highway_street_60fps` | `960×540` | `0` | `8` (`30, 95, 145, 290, 355, 420, 610, 725`) | `8` | `89` |
| `V3_dense_auto_junction` | `960×540` | `1` (`260`) | `7` (`35, 195, 315, 370, 415, 535, 595`) | `8` | `373` |
| `V4_portrait_highway` | `540×960` | `0` | `6` (`20, 110, 150, 265, 305, 370`) | `6` | `213` |
| `V5_portrait_dense_market` | `540×960` | `1` (`145`) | `5` (`15, 65, 125, 165, 205`) | `6` | `209` |
| `V6_indian_street_closeup` | `960×540` | `0` | `4` (`5, 18, 48, 70`) | `4` | `19` |
| `V7_overhead_sparse_road` | `768×432` | `0` | `4` (`80, 140*, 200, 335`) | `4` | `4` |
| **Total** | — | **`3`** | **`41`** | **`44`** | **`1,285`** |

\* `V7_overhead_sparse_road__F0140` is an intentional empty-road negative frame (`0` eligible vehicles inside roadway, `1` borderline parked sliver in `IG001`).

---

## 3. Class Distribution & Representation Analysis

| Class ID | Class Name | Coarse Group | Count | Share (%) | Representation Note |
|---:|---|---|---:|---:|---|
| 0 | `Hatchback` | `passenger_vehicle` | `242` | `18.83%` | Well represented |
| 1 | `Sedan` | `passenger_vehicle` | `53` | `4.12%` | Adequately represented |
| 2 | `SUV` | `passenger_vehicle` | `44` | `3.42%` | Adequately represented |
| 3 | `MUV` | `passenger_vehicle` | `62` | `4.82%` | Adequately represented |
| 4 | `Bus` | `heavy_commercial` | `30` | `2.33%` | Adequately represented |
| 5 | `Truck` | `heavy_commercial` | `44` | `3.42%` | Adequately represented |
| 6 | `Three-wheeler` | `three_wheeler` | `312` | `24.28%` | Well represented |
| 7 | `Two-wheeler` | `two_wheeler` | `349` | `27.16%` | Well represented |
| 8 | `LCV` | `heavy_commercial` | `81` | `6.30%` | Well represented |
| 9 | `Mini-bus` | `heavy_commercial` | `8` | `0.62%` | **Underrepresented (`< 15` instances)** |
| 10 | `tempo-traveller` | `heavy_commercial` | `0` | `0.00%` | **Absent (`0` instances in sampled videos)** |
| 11 | `bicycle` | `two_wheeler` | `29` | `2.26%` | Adequately represented |
| 12 | `Van` | `passenger_vehicle` | `31` | `2.41%` | Adequately represented |
| 13 | `Others` | `others` | `0` | `0.00%` | **Absent (`0` instances in sampled videos)** |

### Coarse-Group Breakdown
- `passenger_vehicle`: `432` (`33.62%`)
- `two_wheeler`: `378` (`29.42%`)
- `three_wheeler`: `312` (`24.28%`)
- `heavy_commercial`: `163` (`12.68%`)
- `others`: `0` (`0.00%`)

> **[!IMPORTANT]**
> Per-class mAP/AP evaluation in Stage 2 must explicitly exclude `tempo-traveller` (`0`) and `Others` (`0`) and treat `Mini-bus` (`8`, seen in `V1` and `V5`) with explicit low-support caveats; coarse-group evaluation (`passenger_vehicle`, `two_wheeler`, `three_wheeler`, `heavy_commercial`) provides stable support (`>= 163` instances each).

---

## 4. Distance, Occlusion, Truncation, Ambiguity & Exclusion Metadata

- **Distance Bins (`bbox_area = (x2-x1)*(y2-y1)`):**
  - `near` (`>= 6400 px²`): `280` (`21.79%`)
  - `mid` (`1024–6399 px²`): `708` (`55.10%`)
  - `distant` (`< 1024 px²`): `297` (`23.11%`)
- **Occlusion:** `none`: `615` (`47.86%`), `partial`: `591` (`45.99%`), `heavy`: `79` (`6.15%`)
- **Truncation (`truncated=true`):** `168` (`13.07%`) — automatically cross-checked against border-touch proximity (`<= 1 px` from image boundary)
- **Ambiguity (`ambiguous=true`):** `304` (`23.66%`) — all entries carry non-empty `candidate_classes` and visual `ambiguity_reason` logged in `annotation_ambiguity_log.json`
- **Ignore Regions (`58` total):**
  - `unresolvable_tiny_crowd`: `42`
  - `unresolvable_dense_overlap`: `12`
  - `uncertain_vehicle_like_object`: `4`
  - All `58` ignore regions satisfy hard `IoA < 0.50` disjointness against countable GT boxes (`ignore_gt_conflicts_ge_050 = []`).
- **Non-Vehicle Confounders (`97` total):**
  - `pedestrian`: `59`, `pedestrian_group`: `17`, `roadside_fixture`: `15`, `handcart`: `6` (normalized 100% to `annotation_guidelines.md v1.1` Section 7.2 vocabulary).

---

## 5. Multi-Pass Validation & Secondary QA Summary

1. **Automated Schema, Geometry & COCO Parity Validation (`annotation_validation_report.json`):**
   - `validation_passed`: `true` (`error_count = 0`, `warning_count = 0`)
   - `high_overlap_pairs_ge_055`: `[]` (`0` duplicate vehicle boxes)
   - `ignore_gt_conflicts_ge_050`: `[]` (`0` ignore vs GT overlaps `>= 0.50`)
   - `canonical_vs_coco_parity`: `image_count_match=true`, `vehicle_count_match=true`, `ignore_count_match=true`, `per_class_count_match=true`, `all_bbox_xywh_match=true`
   - `phase5_disjoint_verified`: `true`
2. **Independent Human Second Reviewer Availability:**
   - `"independent_human_reviewer": "NOT AVAILABLE"` (offline autonomous session; secondary QA conducted via independent agent visual overlay inspection).
3. **Iterative Visual QA Audit History (`reviewer_feedback.json`):**
   - **Stage 1B Pilot QA (`db0582fc-e566-4b29-a66f-e57f52a033d5`):** Identified coordinate shifts, gantry extrapolation, and 5 false positives in initial Pilot draft; resolved in Pilot `v1.1` (`PASSED_AFTER_V1_1_FIXES`).
   - **Stage 1C Pass 1 Secondary QA (`db0582fc-e566-4b29-a66f-e57f52a033d5`, 17 overlays sampled):** Flagged `pedestrian_cluster` schema mismatch, `V3` static sidewalk utility booth `[612, 88, 656, 122]`, `V3` bottom-right helmeted rider+pillion `[896, 496, 960, 540]`, `V3` Bus/Innova/Van drift, `V1` gantry beam/truck tire clips & F0120/F0500/F0600 errors, `V2` F0420/F0725 two-wheeler bounds, and `V5` F0205 `A022`/left-signboard bike bounds. All remediated in `v1.1.1`.
   - **Stage 1C Pass 2 Secondary QA (`0c12b71c-4140-436e-beef-109a971eac55`, 14 remediated overlays):** Verified 12 of 14 overlay checks PASS and caught `V1_F0300_A020` ghost road FP, `V1_F0600_A036` LCV vertical shift, `V5_F0165_A001` bicycle front-wheel clip, and minor missed/over-extended items in `V1_F0120`/`V1_F0500`.
   - **Stage 1C Pass 3 Final Verification (`v1.1.2`):** All Pass 2 items fixed, re-rendered, visually inspected on the final overlay PNGs, and re-validated with `0` errors and `0` warnings.

---

## 6. Stage 1 Acceptance Matrix

| Gate | Status | Notes |
|---|---|---|
| Protocol defined prior to annotation (`annotation_guidelines.md v1.1`) | **PASS** | Hard `IoA < 0.50`, border truncation, beam bisection enforced |
| 3-frame Pilot completed & audited (`annotations/pilot/`) | **PASS** | `164` vehicles in frozen Stage 1B Pilot (`v1.1`) |
| 44-frame stratified GT across `V1–V7` (`phase6_detection_gt_v1.json`) | **PASS** | `1,285` vehicles, `58` ignores, `97` confounders |
| Zero prediction / Phase 5 GT circularity | **PASS** | `detector_predictions_used = false`, `phase5_disjoint_verified = true` |
| COCO export & roundtrip parity | **PASS** | `phase6_detection_gt_v1_coco.json` 5/5 parity checks `true` |
| Visual overlay inspection + multi-pass QA | **PASS WITH LIMITATIONS** | Pass 1 (`17` overlays) + Pass 2 (`14` remediated overlays) + Pass 3 direct visual check on the final `5` updated overlays; `tempo-traveller` (`0`), `Others` (`0`), `Mini-bus` (`8`) low support; no night/rain footage in held-out videos |
| Independent human second reviewer sign-off | **NOT AVAILABLE** | Secondary agent visual QA (`secondary_agent_qa_audit`) used offline; human review optional |
| Production code, weights & Phase 3–5 integrity | **PASS** | Verified via `manifests/stage1_integrity_manifest.json` |

---

## 7. Next Action Constraint

**Stage 1 is complete. Execution is STOPPED here per protocol.** Do not proceed to Stage 2 (detector evaluation / benchmarking against `phase6_detection_gt_v1.json`) without explicit user authorization.
