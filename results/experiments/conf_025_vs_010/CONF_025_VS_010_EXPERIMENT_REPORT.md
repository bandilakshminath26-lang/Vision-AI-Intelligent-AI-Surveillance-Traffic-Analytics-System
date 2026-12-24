# VisionGuard Controlled Experiment: YOLO Confidence Threshold `0.25` vs `0.10`

**Experiment Directory:** `results/experiments/conf_025_vs_010/`  
**Mode:** Strictly read-only evaluation (zero production source, model, configuration, frontend, or live runtime setting edits).  

---

## 1. Environment, Power, & Baseline Integrity

| Check | Measured Value |
|---|---|
| Power State | `BatteryStatus = 2` (AC Online, `100%` charge) |
| Git HEAD | `3964069bcb96d63f574a52c819a2b636dda11f28` |
| OpenVINO Version | `2026.5.0-23836-f36b4c17f38-releases/2026/5` |
| Hardware Device | `GPU.0` — `Intel(R) UHD Graphics (iGPU)`, `v12.3.0`, `64 EU` (`device="xpu"`) |
| Model Artifact | `models/object_detection/yolo26n_640_openvino_model` (`YOLO26n`, static `1x3x640x640` FP32 input, `<Type: 'float16'>` default iGPU precision hint) |
| Test Source Video | `datasets/uploaded_media/videos/1796829077_13269027_3840_2160_30fps.mp4` (`3840x2160 @ 30.0 fps`, `299` frames) |
| Evaluated Frame Dimensions | `960x540` (`cv2.INTER_AREA`, matching `backend/server.py:1316-1320,1345`) |

### Model & Production File Checksums (Unchanged Baseline)
- `yolo26n.pt`: `9B09CC8BF347F0FC8A5F7657480587F25DB09B34BF33B0652110FB03A8AD4FEF`
- `yolo26n_640_openvino_model/yolo26n.xml`: `71CA8586C3C14DA217D26B6732BD2D57852325A497E4026271955E65ED1B71CB`
- `yolo26n_640_openvino_model/yolo26n.bin`: `88E7BD3CDFA8D1859C5A4DED9364CF520916ACEEC482266031B42D4F53657F37`
- `yolo26n_640_openvino_model/metadata.yaml`: `56731A948716242A257B02BD503AEC28AFA863BD82E840387CAC8A126726E9D2`
- `src/object_detector.py`: `FE071E8427D5B4D0073E74EF094A1AC6BD15D888C65269BCDDEA8FCBF2B57D93`
- `src/object_tracker.py`: `645510B568B82034C23A8416E5554ADEF25C789BD16A76ED9850D0D421F3B652`
- `src/pipeline.py`: `92A2890B65AB5BC8E898669658AC040021D0C27E9434839ACBDFB40214FEAED9`
- `backend/server.py`: `06335B56E2140220ABA5D0C676C1D3B228C21901BD516C11AD9DE5E28994B9E2`

---

## 2. Constant Parameters Held Across Both Arms

- **Detector:** `yolo26n_640_openvino_model`, `device="xpu"`, `imgsz=640`, `iou=0.45`, `max_det=300`, `classes=None`
- **ByteTrack (`ultralytics/cfg/trackers/bytetrack.yaml`):** `track_high_thresh=0.25`, `track_low_thresh=0.10`, `new_track_thresh=0.25`, `track_buffer=30`, `match_thresh=0.8`, `fuse_score=True`
- **Frames:** Decoded once into read-only uint8 NumPy buffers (`frame[6]` SHA-256 prefix `12e2f2fa63c23381`) shared identically by both arms.
- **Only Varied Parameter:** `conf` (`0.25` vs `0.10`)

---

## 3. Experiment A — Single-Frame Detection (`Frame 6`, `960x540`)

Raw Artifact: `A1_vs_B1_detection_comparison.json`  
Annotated Images: `A1_conf025_frame6.png`, `B1_conf010_frame6.png`, `A1_vs_B1_side_by_side_frame6.png`

### Quantitative Summary

| Metric | Arm A1 (`conf=0.25`) | Arm B1 (`conf=0.10`) | Delta (B1 - A1) |
|---|---:|---:|---:|
| Total Detections | `20` | `36` | **`+16`** |
| `car` | `13` | `23` | `+10` |
| `truck` | `2` | `5` | `+3` |
| `bus` | `4` | `6` | `+2` |
| `person` | `1` | `2` | `+1` |
| `motorcycle` | `0` | `0` | `0` |
| Arm A1 Subset Preserved in B1 | — | `20 / 20` (`True`) | `0` lost |
| Mean Preprocess (5 runs) | `13.45 ms` | `9.90 ms` | `-3.55 ms` |
| Mean OV GPU Inference (5 runs) | `22.63 ms` | `17.32 ms` | `-5.31 ms` |
| Mean NMS Postprocess (5 runs) | `4.24 ms` | `3.00 ms` | `-1.24 ms` |
| Mean / Median Wall Latency (5 runs) | `42.62 / 45.16 ms` | `31.97 / 32.32 ms` | `-10.65 ms` |
| OV GPU Calls / CPU Fallbacks | `5` / `0` | `5` / `0` | `GPU.0` 100% |

*Note on latency:* Arm B1 executed immediately after Arm A1 at steady-state GPU clocks (`31.97 ms` vs `42.62 ms`), confirming lowering `conf` from `0.25` to `0.10` introduced **zero NMS latency penalty** (`3.00 ms` vs `4.24 ms`, well under `max_det=300`).

### Visually Verified Audit of All 16 Newly Recovered `[0.10, 0.25)` Detections

All 16 boxes (`#R1..#R16`) were visually inspected against both the `960x540` context crops and zoomed `3840x2160` 4K crops:

| ID | Class | Conf | BBox (`x1, y1, x2, y2`) | Size (`px`) | Visual Category | Visual Verification Notes |
|---:|---|---:|---|---:|---|---|
| `#R1` | `car` | `0.24329` | `[253.59, 239.25, 300.66, 286.50]` | `47.1 x 47.2` | **1. Correct car** | Blue sedan, left carriageway |
| `#R2` | `car` | `0.22107` | `[621.75, 330.00, 696.00, 381.75]` | `74.2 x 51.8` | **1. Correct car** | Silver/white MPV (Innova), center-right lane |
| `#R3` | `truck` | `0.17566` | `[71.67, 207.19, 125.95, 277.31]` | `54.3 x 70.1` | **6. Other vehicle** | White shutter-door mini box truck on left shoulder |
| `#R4` | `car` | `0.17053` | `[119.44, 260.81, 168.38, 304.69]` | `48.9 x 43.9` | **1. Correct car** | White hatchback/SUV angled rear, left lanes |
| `#R5` | `car` | `0.17004` | `[768.38, 182.25, 812.62, 221.25]` | `44.2 x 39.0` | **1. Correct car** | Dark SUV approaching, right lanes |
| `#R6` | `bus` | `0.15527` | `[71.20, 209.06, 126.05, 278.44]` | `54.8 x 69.4` | **4. Duplicate detection** | Cross-class `bus` duplicating `#R3 truck` (`IoU ≈ 0.94`) |
| `#R7` | `truck` | `0.14258` | `[811.50, 270.94, 894.00, 374.06]` | `82.5 x 103.1` | **4. Duplicate detection** | Cross-class `truck` duplicating Arm A1 `#14 bus 0.279` on white/yellow delivery truck (`IoU = 0.968`) |
| `#R8` | `car` | `0.13977` | `[8.70, 516.75, 93.68, 540.00]` | `85.0 x 23.2` | **3. Auto-rickshaw incorrectly classified as a COCO class** | Curved black-and-silver canvas roof of foreground passenger auto-rickshaw entering bottom-left edge, labeled `car` |
| `#R9` | `car` | `0.13489` | `[28.57, 353.44, 74.55, 408.56]` | `46.0 x 55.1` | **1. Correct car** | Occluded rear car tucked behind Arm A1 `#9` blue car (`IoU = 0.235` partial overlap) |
| `#R10` | `person` | `0.13159` | `[521.06, 464.25, 572.44, 540.00]` | `51.4 x 75.8` | **6. Other vehicle** *(rider `person`)* | Valid `person` box on helmeted scooter rider; underlying two-wheeler missed as `motorcycle` |
| `#R11` | `truck` | `0.12354` | `[585.00, 376.50, 693.00, 498.75]` | `108.0 x 122.2` | **6. Other vehicle** | Blue-tarpaulin 3-wheeler cargo tempo / mini goods carrier (`IoU = 0.218` overlap with Arm A1 `#2`) |
| `#R12` | `car` | `0.11920` | `[883.50, 233.25, 919.50, 279.75]` | `36.0 x 46.5` | **1. Correct car** | White hatchback approaching, far-right lane |
| `#R13` | `bus` | `0.11871` | `[584.81, 377.81, 691.69, 498.19]` | `106.9 x 120.4` | **4. Duplicate detection** | Cross-class `bus` duplicating `#R11 truck` on same blue cargo tempo (`IoU ≈ 0.97`) |
| `#R14` | `car` | `0.10498` | `[713.44, 147.38, 743.06, 175.50]` | `29.6 x 28.1` | **1. Correct car** | Distant silver hatchback approaching, upper-right lanes |
| `#R15` | `car` | `0.10248` | `[897.38, 215.62, 947.62, 260.62]` | `50.2 x 45.0` | **1. Correct car** | Dark SUV approaching, far-right lane |
| `#R16` | `car` | `0.10016` | `[888.00, 382.50, 960.00, 464.25]` | `72.0 x 81.8` | **1. Correct car** | Black SUV/MPV rear, lower-right edge |

#### Experiment A Visual Classification Tally (`16` recovered boxes)
- **1. Correct car:** `9` (`#R1, #R2, #R4, #R5, #R9, #R12, #R14, #R15, #R16`)
- **2. Correct motorcycle/two-wheeler:** `0` (`0` `motorcycle` boxes; `#R10` detected rider only)
- **3. Auto-rickshaw incorrectly classified as a COCO class:** `1` (`#R8`, passenger auto-rickshaw roof as `car`)
- **4. Duplicate detection:** `3` (`#R6`, `#R7`, `#R13` — 100% class-aware `bus` vs `truck` NMS duplicates)
- **5. Background false positive:** `0`
- **6. Other vehicle (+ rider):** `3` (`#R3` white box truck, `#R11` blue cargo 3-wheeler tempo as `truck`, `#R10` helmeted rider on scooter as `person`)

---

## 4. Experiment B — ByteTrack Sequence (`Frames 0–14`, `960x540`)

Raw Artifact: `A2_vs_B2_tracking_comparison.json`  
Annotated Images: `A2_vs_B2_side_by_side_frame6.png`, `A2_vs_B2_side_by_side_frame14.png`

### Aggregate Sequence Comparison (`Frames 0–14`)

| Metric | Arm A2 (`conf=0.25`) | Arm B2 (`conf=0.10`) | Delta / Interpretation |
|---|---:|---:|---|
| Raw Post-NMS Inputs (Total) | `235` | `567` | `+332` low-conf candidates fed to ByteTrack |
| High-Conf (`>= 0.25`) / Low-Conf (`0.10..0.25`) | `235` / `0` | `235` / `332` | Stage-2 starved in A2; populated in B2 |
| Stage-1 High-Conf Matches | `200` | `200` | Identical Stage-1 association |
| Stage-1 Lost Track Reactivations | `13` | **`0`** | B2 prevented tracks from ever dropping to lost |
| **Stage-2 Low-Conf Matches** | **`0`** | **`77`** | **Active across `14 / 15` frames (`F1–F14`)** |
| New Tracks Initiated | `33` | `33` | `new_track_thresh=0.25` blocks `<0.25` new tracks |
| Unconfirmed Confirmed / Removed | `2` / `10` | `2` / `10` | Unchanged |
| Unconfirmed Detections Hidden (`F1–F14`) | `14` | `14` | Both hide 1st-frame unconfirmed boxes on `frame_id > 1` |
| **Output Tracked Detections (Total)** | **`221`** | **`298`** | **`+77` (`+34.8%`) tracked detections recovered** |
| Unique Output Track IDs | `21` (`[1..20, 26]`) | `21` (`[1..20, 26]`) | Zero spurious track IDs spawned in B2 |
| Spatial Track ID Switches | `0` | `0` | Zero ID switches in either arm |
| Intra-Track Class Flips | `2` (`ID 10`, `ID 15`) | `2` (`ID 10`, `ID 15`) | Box delivery trucks oscillating `truck <-> bus` |
| Mean OV Inference / NMS Postprocess / Wall | `26.69 / 6.99 / 69.65 ms` | `18.88 / 5.39 / 54.83 ms` | Zero slowdown at `0.10` |
| OV GPU Calls / CPU Fallbacks | `15` / `0` | `15` / `0` | `100% GPU.0`, `0` ORT sessions |

### Per-Frame ByteTrack Breakdown (`F0–F14`)

| Frame | `A2_raw` | `A2_s1` | `A2_refind` | `A2_hid` | `A2_out` | `B2_raw` | `B2_hi` | `B2_lo` | `B2_s1` | `B2_s2` | `B2_hid` | `B2_out` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `19` | `0` | `0` | `0` | `19` | `38` | `19` | `19` | `0` | `0` | `0` | `19` |
| `1` | `19` | `17` | `0` | `2` | `17` | `41` | `19` | `22` | `17` | `2` | `2` | `19` |
| `2` | `18` | `17` | `1` | `0` | `18` | `39` | `18` | `21` | `17` | `2` | `0` | `20` |
| `3` | `16` | `15` | `0` | `1` | `15` | `36` | `16` | `20` | `15` | `5` | `1` | `20` |
| `4` | `13` | `12` | `0` | `1` | `12` | `34` | `13` | `21` | `12` | `8` | `1` | `20` |
| `5` | `15` | `14` | `3` | `1` | `14` | `35` | `15` | `20` | `14` | `6` | `1` | `20` |
| `6` | `20` | `17` | `3` | `3` | `17` | `36` | `20` | `16` | `17` | `3` | `3` | `20` |
| `7` | `19` | `17` | `1` | `1` | `18` | `38` | `19` | `19` | `17` | `2` | `1` | `20` |
| `8` | `15` | `14` | `0` | `1` | `14` | `37` | `15` | `22` | `14` | `6` | `1` | `20` |
| `9` | `13` | `12` | `0` | `1` | `12` | `37` | `13` | `24` | `12` | `8` | `1` | `20` |
| `10` | `11` | `11` | `1` | `0` | `11` | `37` | `11` | `26` | `11` | `9` | `0` | `20` |
| `11` | `12` | `12` | `1` | `0` | `12` | `38` | `12` | `26` | `12` | `8` | `0` | `20` |
| `12` | `14` | `14` | `2` | `0` | `14` | `41` | `14` | `27` | `14` | `6` | `0` | `20` |
| `13` | `16` | `15` | `1` | `1` | `15` | `40` | `16` | `24` | `15` | `5` | `1` | `20` |
| `14` | `15` | `13` | `0` | `2` | `13` | `40` | `15` | `25` | `13` | `7` | `2` | `20` |

### Visual Audit of Recovered Tracks in Experiment B (`11` Tracks Accounting for `+77` Frame Recoveries)
- **Correct cars (`5` tracks):** `ID 11` (blue sedan), `ID 12` (white/silver sedan), `ID 18` (white sedan), `ID 19` (silver MPV), `ID 20` (grey hatchback)
- **Other valid vehicles (`4` tracks):** `ID 10` (white/yellow box truck, flips `truck <-> bus`), `ID 14` (blue bus), `ID 15` (foreground white box truck, flips `truck <-> bus`), `ID 16` (red/dark upper-right bus)
- **Auto-rickshaw misclassified as `car` (`1` track):** `ID 17` (black-and-yellow passenger auto-rickshaw in center-right lane — Stage-2 preserved tracking across frames incl. `F1` (`0.244`) and `F14` (`0.169`) where `A2` lost it)
- **Two-wheeler rider (`1` track):** `ID 8` (`person` on white scooter at `0.243` in `F2` / `0.132` in `F6`; `motorcycle` itself undetected)
- **Duplicates / Background FPs (`0`):** Zero spurious low-confidence duplicate tracks because `new_track_thresh=0.25` blocked track creation below `0.25`.

---

## 5. Key Limitations & Conclusions

1. **Why `conf=0.10` Helped Continuity (`+34.8%` tracked detections) Without Track Noise:** Feeding `[0.10, 0.25)` candidates into `BYTETracker` unlocked `77` Stage-2 matches (`0 -> 77`) across `14/15` frames, eliminating all `13` track dropouts while creating **zero** false new tracks or ID switches (protected by `new_track_thresh=0.25`).
2. **Why `conf=0.10` Still Leaves Many Visible Vehicles Undetected in Video Mode:**
   - **New track barrier:** In `F6`, `conf=0.10` recovered `16` raw single-frame detections (`13` non-duplicate true road users/vehicles + `3` cross-class duplicates), yet **`B2` tracked only `3` of those `16`** (`ID 11`, `ID 19`, `ID 8` which touched `>=0.25` elsewhere), because `new_track_thresh=0.25` prevented the remaining consistently-`<0.25` vehicles (`#R3, #R4, #R5, #R8, #R9, #R11, #R12, #R14, #R15, #R16`) from ever initiating tracks.
   - **Small-object scale collapse:** Dozens of midground/distant vehicles and auto-rickshaws on the `3840x2160` highway never clear even `0.10` after `server.py`'s `960x540` clamp + `640x360` LetterBox (`36x` area loss).
   - **Unconfirmed track hiding:** Both arms still suppressed `14` newly appearing `frame_id > 1` detections (`sum_hidden_unconfirmed_detections = 14`, removing `10` that blinked for 1 frame).
3. **Class-Aware NMS Duplicates at `0.10`:** Lowering raw threshold to `0.10` in single-frame mode produced `3/16` (`18.8%`) cross-class duplicate boxes (`bus` + `truck` co-existing at `IoU 0.94–0.97` because `nms.py` is class-aware).
4. **Taxonomy Limit Confirmed:** Zero confidence threshold can create an `auto-rickshaw` label on a COCO-80 model; both `#R8` and `ID 17` passenger auto-rickshaws were classified as `car`, and `#R11` (blue 3-wheeler cargo carrier) as `truck` / `#R13` `bus`.

**STOPPED:** Production `obj_conf`, `bytetrack.yaml`, resolutions, and weights remain untouched.
