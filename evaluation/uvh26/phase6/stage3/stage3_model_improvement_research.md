# VisionGuard AI — Phase 6, Stage 3: Hardware-Aware Model Improvement Research

## 1. Purpose, Constraints & Scientific Evidence Rule

This document evaluates **twelve improvement strategies (`A–L`)** targeting the exact failure modes diagnosed in Stage 3 without implementing, training, or modifying production code. Every feasibility estimate is anchored to the **verified VisionGuard host hardware and measured Stage 2 latency budget**:

- **CPU:** `13th Gen Intel(R) Core(TM) i7-13620H` (`10` physical / `16` logical cores)
- **GPU (Only Accelerator — No NVIDIA CUDA Available):** `Intel(R) UHD Graphics (iGPU)` (`GPU.0` OpenVINO FP16, shared `15.7 GB` UMA system memory; `~2.68 GB` observed free RAM margin during Stage 2 soak)
- **Measured UVH-26 `640×640` OpenVINO FP16 `GPU.0` Baseline (Stage 2):** `24.316 ms` pure inference (`41.12 FPS`) + `6.978 ms` preprocess + `2.779 ms` postprocess = **`34.079 ms` end-to-end (`29.34 FPS`, Peak WSet `500.75 MB`, `usm_device=69.6 MB`)** on Battery (`BatteryStatus=1`). OpenVINO CPU drops to `577.4 ms` (`1.73 FPS`), meaning **`GPU.0` FP16 execution is mandatory**.
- **System Co-Residency Constraint:** Inside VisionGuard, the detector shares `GPU.0` bandwidth and UMA memory concurrently with plate detection, PP-OCRv4 DBNet/CRNN OpenVINO GPU inference, and ByteTrack.

> **Scientific Discipline Note:** All baseline error counts come from measured Stage 3 JSONs; all expected improvements below are explicitly labeled **research hypotheses** requiring paired A/B validation before acceptance.

---

## 2. Strategy-by-Strategy Evaluation (`A–L`)

### A. Higher-Resolution Inference (`960×544` / `800×800` / `960×960` / `1280×1280`)
- **Problem Addressed:** Static `640×640` letterboxing downscales `960×540` landscape (`640×360` canvas) and `540×960` portrait (`360×640` canvas) by `0.667×`, shrinking `297` distant (`<1024 px²`) and `361` small-mid (`1024–2500 px²`) GT boxes below `12 px` (`73` FNs `<12 px` in letterbox) and causing `247` distant misses + portrait squeeze in `V4/V5` (`IoU=0.6338` in `V4`).
- **Expected Benefit (Hypothesis):** Exporting rectangular/native-aspect static OpenVINO IR (e.g., `960×544` or `960×960` square) avoids `0.667×` area loss (`1.5×` linear / `2.25×` pixel area retention on P3 stride-8), hypothesized to recover a substantial fraction of the `90` `Distant vehicle missed`, `44` `Small bounding box`, and `79` sub-threshold (`conf in [0.005, 0.10)`) objects.
- **Computational Cost:** Compute scales approximately quadratically with active input area (`1.0×` at `640×640` vs `1.27×` at `960×544` [no padding], `1.56×` at `800×800`, `2.25×` at `960×960`, `4.0×` at `1280×1280`). On `Intel UHD GPU.0`: `~31–38 ms` infer hypothesized for `800×800` / `960×544`, `~55–65 ms` for `960×960` (~`14–16 FPS`), and `~100+ ms` (`<10 FPS`) for `1280×1280`.
- **Possible Negative Effects:** Detectors trained purely at `640×640` can exhibit scale-shift hallucinations (large foreground trucks fragmented, extra background clutter) without fine-tuning, plus portrait frames (`540×960`) suffer wastefully on a horizontal `960×544` static IR (requiring either `960×960` square or two static OpenVINO IR shapes: `960×544` + `544×960`).
- **Hardware Compatibility:** Compatible with OpenVINO FP16 `GPU.0` provided static IR shapes are exported (`dynamic=False` avoids OpenVINO GPU recompilation stalls). `1280×1280` exceeds shared-GPU real-time budget (`>100 ms/frame`); **`960×960` (or dual orientation-matched `960×544` / `544×960`)** fits the feasible envelope if paired with frame skipping or OCR caching.
- **Validation Protocol:** Export isolated FP16 OpenVINO IRs (`800×800`, `960×960`, and `960×544`), run matched sequential benchmarks on AC (`BatteryStatus=2`) over `stage1/phase6_detection_gt_v1.json`, and measure distant (`<1024 px²`) recall gain vs end-to-end latency penalty.

### B. Tiled Inference / SAHI (Full-Frame + Targeted Horizon-Band Crops)
- **Problem Addressed:** Small distant lane crowds in `V1` (`<400 px²` recall = `11.4%`) and upper highway queues (`V4`).
- **Expected Benefit (Hypothesis):** Running zoomed crops upscales tiny distant vehicles `2×` effectively without retraining weights, potentially converting distant `Distant vehicle missed` / `Small bounding box` FNs into clean P3/P4 detections.
- **Computational Cost:** Standard full-grid `2×2` SAHI (`5` `640×640` passes per frame: 4 overlapping tiles + 1 global) multiplies inference from `24.3 ms` to **`~122+ ms` sequential** (`<7.5 FPS` end-to-end) plus cross-tile NMS merge overhead. Even batched `batch=5` stresses `Intel UHD` shared L3/USM bandwidth (`5×69.6 MB` working footprint). **Horizon-Targeted 2-Pass ROI Tiling** (1 global `640×640` + 1 single `640×640` crop over upper-middle distant lane ROI `y = 100..420`) costs only **`~49 ms` infer (`~16–18 FPS`)**.
- **Possible Negative Effects:** Tile-boundary truncation (`edge splits`) increases boundary duplicates (`truck/bus` cut across tiles) and demands careful IoA/IoS box merging; non-targeted full SAHI (`5×` compute) makes video streaming unusable on Intel UHD iGPU.
- **Hardware Compatibility:** Full multi-grid SAHI (`>=4` tiles/frame) is **NOT real-time compatible** on `Intel UHD GPU.0`. Only **single-crop horizon ROI tiling (2 passes max)** or keyframe-periodic background tiling fits `<= 60 ms` real-time latency.
- **Validation Protocol:** Benchmark global + 1 upper-lane ROI tile (`2` passes) vs full `640×640` on `stage1`, verifying cross-tile NMS does not inflate foreground duplicate FPs.

### C. Improved Small-Object Detection Architecture (P2 Head / SPD-Conv / NWD Loss)
- **Problem Addressed:** Standard YOLOv11-S uses P3 (`stride=8`), P4 (`stride=16`), P5 (`stride=32`). Under `0.667×` letterbox (`960×540 -> 640×360`), a `24×24 px` distant car becomes `16×16 px` (`2×2` cells at stride 8), producing coarse localization (`AP@75=0.0342`) and `247` distant FNs.
- **Expected Benefit (Hypothesis):** Adding a P2 (`stride=4`) fine-feature branch (or replacing strided conv downsampling with **SPD-Conv** / pairing CIoU with **Normalized Wasserstein Distance (NWD)** loss) doubles spatial grid density (`4×` cells on P2) and stabilizes gradients for tiny `8–20 px` boxes without forcing huge input image dimensions.
- **Computational Cost:** Adding a P2 head (`160×160` feature map + fourth Detect branch, expanding anchors from `8,400` to `34,000`) substantially raises OpenVINO GPU activation memory and NMS candidate sorting (`~35–48 ms` estimated pure infer, +40–90% over `24.3 ms`), whereas **NWD regression loss (`architecture unchanged`) adds ZERO inference cost**.
- **Possible Negative Effects:** Requires full model retraining on `V8+` datasets (`cannot apply directly to existing weights`), and `34,000` raw anchors increase false-positive clutter unless paired with stronger negative supervision.
- **Hardware Compatibility:** `NWD` / focal small-box loss changes are **100% hardware-free** at inference time; a **P2 head** increases Intel UHD memory bandwidth contention (`15.7 GB` UMA) and must be pruned cleanly (`remove P5` if targeting street CCTV small vehicles only, keeping anchor count moderate).
- **Validation Protocol:** Ablate CIoU vs CIoU+NWD first (zero inference cost) on `V8+` train/val split before evaluating pruned P2-only vs P2–P5 OpenVINO FP16 speed on `Intel UHD GPU.0`.

### D. Class-Aware NMS vs Hybrid Intra-Group NMS
- **Problem Addressed:** In Stage 2 & Stage 3, `agnostic_nms=True` (`iou=0.60`) suppressed **`33` exact-class predictions** (`470 -> 503` exact TP in Stage 2; `mAP@50: 0.1865 -> 0.2200`) because a wrong label (`Hatchback`, `Bus`, or `tempo-traveller`) scored slightly higher than the true class (`Van`, `Sedan`, `MUV`, `Mini-bus`) on the exact same car. Conversely, `agnostic_nms=False` emitted **`+188` cross-class duplicates** (`1265 -> 1453`).
- **Expected Benefit (Hypothesis):** Three zero-retrain NMS improvements:
  1. **Intra-Class-Group / Semantic-Aware NMS:** Suppress duplicates *across mutually exclusive coarse shapes* (`passenger_vehicle` vs `heavy_commercial`) ONLY at high IoU (`0.70+`), OR keep **multi-label hypothesis scoring** (`top-k class probs per kept box`) so temporal tracking votes across all candidates rather than letting `tempo-traveller 0.39` erase `MUV 0.37`!
  2. **Fixing `D4` Broken Near-Tie Gate:** Stage 2 (`visual_09`, `V4_F0020`) proved `UVH-26` emits triple `Truck` boxes at `conf=0.863, 0.858, 0.852` (`delta=0.005..0.011 < 0.04`) that bypass Phase 5 `D4`! Removing/tightening same-group NMS (`iou=0.45` with `conf_delta` agnostic suppression for IoU `>= 0.70` regardless of `0.04` score tie!) eliminates commercial stack duplicates (`93` Duplicate FPs).
- **Computational Cost:** **Zero neural network cost (`<0.2 ms` CPU vectorized numpy/OpenCV change)**; keeps `GPU.0` inference strictly at `24.3 ms`.
- **Possible Negative Effects:** Naive `agnostic_nms=False` without score-gap gating spikes FPs (`+188`). Multi-label retention requires downstream tracker compatibility (trivial to wrap cleanly without breaking downstream box count).
- **Hardware Compatibility:** **100% compatible** with OpenVINO `GPU.0` and CPU postprocessing (`Phase 6 postproc`).
- **Validation Protocol:** Grid-search postproc NMS parameters on a non-Phase6 validation split (e.g., Phase 5 videos / new `val_v2`) and verify on `stage1/phase6_detection_gt_v1.json` with zero threshold overfitting.

### E. Confidence Calibration (Temperature Scaling & Per-Class Calibration)
- **Problem Addressed:** UVH-26 shows severe per-class confidence miscalibration: `Bus`/`Mini-bus->Bus` fires at `0.91–0.94`, foreground `Truck` duplicates tie at `0.86`, `V3_CF002` roadside fixture fires `Three-wheeler` at `0.64`, while `Sedan`/`SUV`/`bicycle` valid detections cluster around `0.10–0.45` and **`79` valid vehicles sit in raw `[0.005, 0.10)`** (`+39` more masked by other categories = `118` raw `>=0.50 IoU` candidates below `0.10`).
- **Expected Benefit (Hypothesis):** Fitting per-class sigmoid temperature scaling $p_c = \sigma(\text{logit}(s_c)/T_c + b_c)$ or isotonic calibration align confidences across classes so `conf=0.25` reflects consistent physical likelihood across motorcycles, buses, and vans, also preparing calibrated probabilities for ByteTrack two-stage (`track_high_thresh / track_low_thresh`) association.
- **Computational Cost:** Neglible (`<0.05 ms` elementwise numpy vector op on post-thresholded raw array).
- **Possible Negative Effects:** Temperature scaling is monotonic per class, so it cannot separate an in-distribution `Van` from an in-distribution `Hatchback` predicted on the same anchor, nor create ranking separation where logits overlap (`SUV` vs `Sedan`).
- **Hardware Compatibility:** **100% compatible** on CPU/OpenVINO postprocessing.
- **Validation Protocol:** Fit calibration parameters ONLY on `val_v2` (disjoint cameras), then measure Expected Calibration Error (ECE) + precision/recall curve alignment on `test_holdout_v1`.

### F. Class-Specific Confidence Thresholds & Zero-Support Class Masking
- **Problem Addressed:** Global `conf=0.10` leaks `21` pedestrian `Two-wheeler` FPs + `57` background `Two-wheeler` FPs (`Two-wheeler` = **`213/789` = `27%` of all FPs**!), while also allowing **`9` spurious `tempo-traveller` FPs** (`0` GT support, `7` misclassified `MUV`s where underlying `MUV` box was often right below!) and noisy low-conf `LCV/Hatchback` border phantoms (`V4_F0020 LCV 0.229`, `V7_F0080 Hatchback 0.107`).
- **Expected Benefit (Hypothesis):** Masking/demoting `tempo-traveller` unless validated (or gating rare classes carefully) and setting class-specific confidence thresholds (e.g., higher `conf` floor for `Two-wheeler`/`Hatchback` clutter vs tuned floor for `SUV`/`Van`) improves precision without losing critical heavy commercial recalls. Stage 2 already showed raising uniform `conf=0.10 -> 0.25` improved exact F1 (`0.3695 -> 0.3808`) and coarse F1 (`0.4788 -> 0.4910`), cutting FPs by `-237` (`789 -> 552`) at `-38` exact TPs!
- **Computational Cost:** **Zero (`<0.02 ms` boolean mask before NMS)**.
- **Possible Negative Effects:** Over-tuning class thresholds on the 44-frame holdout risks brittle dataset overfitting; suppressing `tempo-traveller` blindly without retraining assumes `tempo-traveller` won't appear in real traffic — better handled via **top-k soft fallback / `val_v2` calibration**!
- **Hardware Compatibility:** **100% compatible** with existing OpenVINO pipeline.
- **Validation Protocol:** Tune per-class thresholds strictly via F1/Youden optimization on disjoint `val_v2`, NOT on `stage1`, and evaluate transfer to `test_holdout_v1`.

### G. Better Training-Data Representation (Rebalancing + Hard Negative `person` / `fixture` Class)
- **Problem Addressed:** Root cause of **`187` (`22.9%` of FNs) class errors + `26` confounder FPs + `Van` collapse (`1/31` exact TP)**:
  - Extreme label confusion (`Van->Hatchback 15`, `Van->MUV 6`, `Sedan->Hatchback 16`, `SUV->Sedan 10`, `Truck->LCV 12`, `LCV->Three-wheeler 8`).
  - Absence of a `person` / `pedestrian` class or negative background mining caused **`21` Pedestrian/Group FPs (`Two-wheeler`) + `5` Roadside Fixture FPs (`Three-wheeler`)**.
  - Elevation domain gap (`V6` close-up `15.8%` exact recall vs `89.5%` geom; `V7` overhead `0/4` exact vs `75%` geom).
- **Expected Benefit (Hypothesis):** Fine-tuning on balanced `V8+` dataset containing `>= 120` each of `Van`, `SUV`, `Sedan`, `Mini-bus`, `tempo-traveller`, explicit `person` (as either an auxiliary discarded class `class_14=person` or dense hard-negative background crops), and overhead/street-level viewpoints directly targets both classification precision (`187` swaps) and confounder rejection (`26` FPs) **with zero inference latency increase**!
- **Computational Cost:** Offline training cost only (requires external GPU training environment; zero runtime compute penalty if keeping `YOLOv11-S` `640×640`, `+0.1 ms` if adding 1 output logit for `person` discrimination).
- **Possible Negative Effects:** Naive oversampling without viewpoint diversity can overfit camera backgrounds; adding an explicit `person` head requires re-exporting OpenVINO IR (`[1, 19, 8400]`).
- **Hardware Compatibility:** **100% compatible** once re-exported to OpenVINO FP16 (`GPU.0` stays `~24.3 ms`).
- **Validation Protocol:** Fine-tune using strictly disjoint `train_v2 / val_v2` (`V8+` only), keeping Stage 1 `test_holdout_v1` locked until final evaluation.

### H. Occlusion Augmentation (CutOut / Random Erasing / Crowd-Bisection Synthesis)
- **Problem Addressed:** Recall crashes under occlusion: **geom recall drops `0.6211 (none) -> 0.4349 (partial) -> 0.2278 (heavy)`** (`Spearman r = -0.2274`), accounting for `39` `Heavy occlusion` + `19` pure `Partial occlusion` FNs plus cases like `V5_F0065_A007` where a standing pedestrian visibly bisects an un-occluded foreground `Three-wheeler` (`area=12,312 px²`).
- **Expected Benefit (Hypothesis):** Adding structured rectangular occlusion (`CutOut` / vertical bar masking simulating gantry beams & lamp posts + pasting pedestrian cutouts over 15–40% of vehicle boxes during training) forces YOLOv11-S to classify from partial car/auto silhouettes (roof, wheels, rear corners) instead of requiring unobstructed full-body visibility.
- **Computational Cost:** **Zero inference cost** (training-time augmentation only).
- **Possible Negative Effects:** Excessive erasing (`>50%` area or unlabeled full occlusions) teaches false hallucinations over empty road or causes sloppy oversized bounding-box predictions.
- **Hardware Compatibility:** **100% compatible** (inference model unchanged).
- **Validation Protocol:** Measure occlusion-stratified recall (`partial` + `heavy`) and negative-frame (`V7_F0140`) FP count before/after augmentation on `val_v2` and `test_holdout_v1`.

### I. Mosaic, MixUp & Aspect-Preserving Multi-Scale Training (`9:16` Portrait & `16:9` Landscape)
- **Problem Addressed:** Scale degradation (`log(area)` vs geom IoU `Spearman r = +0.5008`; geom hit `r = +0.4429`) and portrait degradation (`V4` mean `IoU = 0.6338`, triple oversized foreground truck boxes in `V4_F0020`, `L1` border phantoms in portrait margins).
- **Expected Benefit (Hypothesis):** Multi-scale training (`scale=0.5..1.5`, mosaic=1.0 -> mosaic_off final 15 epochs, copy-paste dense queues, plus **randomized vertical portrait crops/padding (`9:16` / `16:9`) during training**) teaches features across compressed aspect scales and dense overlapping queues (`94` `Dense traffic overlap` FNs + `233` `Localization failure` drift cases).
- **Computational Cost:** **Zero inference cost** (training recipe only).
- **Possible Negative Effects:** Keeping Mosaic active through final epochs causes tight-box drift (one likely cause of Stage 3's `AP@75 = 0.0342` cliff!). Must follow `close_mosaic=15..20` epochs cleanly on clean un-mosaicked frames with CIoU/DFL localization refinement.
- **Hardware Compatibility:** **100% compatible** (`GPU.0` stays `24.3 ms`).
- **Validation Protocol:** Validate `IoU >= 0.75` (`AP@75`) and `V4/V5` portrait recall improvement cleanly against `640×640` baseline.

### J. Knowledge Distillation (YOLOv11-M/L Teacher -> YOLOv11-S / YOLO26n Student)
- **Problem Addressed:** Capacity ceiling of a lightweight edge detector (`9.43M` params `YOLOv11-S` or `2.57M` `YOLO26n`) trying to simultaneously localize crowded tiny vehicles (`<1024 px²`), reject pedestrians, and distinguish fine-grained `Hatchback/Sedan/SUV/MUV/Van` body shapes under real-time `24 ms` GPU latency.
- **Expected Benefit (Hypothesis):** Training a large `YOLOv11-L/X` teacher (possibly at `960–1280 px` on `V8+`) to distill soft logits (`Van/Hatchback/Sedan` dark-knowledge distributions) + CWD/FGD intermediate neck FPN features into `YOLOv11-S` (or `YOLO26n`) improves both fine classification (`187` errors) and tight DFL box regression (`233` localization failures) **at identical runtime latency (`24.3 ms` or even faster if distilled into smaller `YOLO26n`-size Indian backbone!)**.
- **Computational Cost:** **Zero inference overhead** (requires GPU server offline for teacher training + distillation).
- **Possible Negative Effects:** If teacher suffers noisy/imbalanced Indian labels, student inherits teacher bias (`Mini-bus->Bus`); requires clean `V8+` labels first.
- **Hardware Compatibility:** **Ideal hardware fit** — pushes accuracy gains into a fixed `~16–24 ms` OpenVINO FP16 budget for `Intel UHD GPU.0`.
- **Validation Protocol:** Compare identically initialized & data-trained `YOLOv11-S` (no distillation) vs `YOLOv11-S` (distilled from `YOLOv11-L` teacher) on identical held-out videos.

### K. Temporal Information from Object Tracking (ByteTrack Class Smoothing & FP Filtering)
- **Problem Addressed:** Single-frame jitter (`187` exact-class swaps despite `89.5%/75%` geom loc on closeups/overheads; transient single-frame low-conf FPs like `V4` sidewalk clutter or `23` single-frame near misses). (Cross-reference Phase 4/5: single-frame `majority voting` on noisy detections previously struggled when raw `track_label_accuracy` was `47.3%`, showing temporal smoothing must use **confidence-weighted + area-weighted keyframes**, NOT unweighted frame counts!).
- **Expected Benefit (Hypothesis):** Propagating detections across ByteTrack (`Phase 5/Stage 2`):
  1. Weighting class votes by `(confidence² × bbox_area)` or taking peak-size clear-view keyframes prevents distant blurry frame labels (`MUV->tempo-traveller 0.28`) from overriding close crisp views (`MUV 0.78`), AND suppresses isolated `1–2`-frame transient FPs (`Unknown = 32`).
  2. Multi-hypothesis association (`preserving top-2 class probabilities per track`) cures intermittent `Van<->Hatchback` or `Three-wheeler<->LCV` flicker during video tracking.
- **Computational Cost:** Very low (`~0.5–1.5 ms` Python/NumPy per frame inside `object_tracker.py` / pipeline); **does NOT invoke extra GPU calls**.
- **Possible Negative Effects:** **Applies ONLY to video streams**, zero benefit on single-image inputs (`ImageProcessor`), AND can **lock in** a systematic bias (e.g., if all 8 frames of `V3` call a `Van` `Hatchback` at `0.60`, temporal smoothing locks `Hatchback`!). Must therefore be combined with class bias fixes (D/F/G/L), NOT used as a solo band-aid!
- **Hardware Compatibility:** **100% compatible** with VisionGuard CPU/GPU pipeline (`Phase 4` already tested ByteTrack hooks).
- **Validation Protocol:** Benchmark on multi-frame Phase 5 / `V8+` tracked ground-truth clips with **ground-truth track IDs** (addressing audit finding F-03!), never extrapolating single-frame F1 directly without multi-frame labels.

### L. Improved Vehicle Classification (Hierarchical Coarse+Fine Loss OR Track-Keyframe Secondary Classifier)
- **Problem Addressed:** UVH-26 already localizes vehicles reasonably well cleanly (`51.1%` class-agnostic recall, `89.5%` on `V6`, `83.9%` on `MUV`), yet loses **`187` vehicles (`28.5%` of ALL localized vehicles!) purely to class confusion** — especially `Van (95.5% swapped)`, `SUV (85% swapped)`, `Truck (57% swapped)`, `Sedan (55% swapped)`, and spurious `tempo-traveller`.
- **Expected Benefit (Hypothesis):** Two complementary design paths:
  1. **Training-Level Hierarchical / Focal-Seesaw Classification Loss:** Decompose predictions into **`Coarse Group (4-way)` + `Fine Subtype (14-way)`** (or apply Seesaw/Class-Balanced Focal loss compensating rare `Van/Mini-bus/SUV/Truck` counts + label smoothing). Guarantees even ambiguous vehicles respect coarse boundaries (`eliminates 51 cross-group errors` like `LCV->Three-wheeler` or `MUV->tempo-traveller`).
  2. **Stage-2 ROI Crop Micro-Classifier on Intel UHD iGPU (for tracked keyframes):** Run an ultra-light FP16 `MobileNetV3-Small` / `EfficientNet-B0` crop classifier (`~1.2 ms` batched per `8–16` foreground crops once every `N` frames per ByteTrack ID!) ONLY on ambiguous/mid-near `passenger_vehicle` / `heavy_commercial` tracks (`area >= 2500 px²`) at native sharp crop resolution instead of `640×640` squeezed pixels!
- **Computational Cost:** Path 1 (training loss / hierarchical head) adds **near-zero inference cost** (`~0.1 ms` logit split). Path 2 (secondary crop classifier run asynchronously/per track once upon high-quality sharp frame confirmation, ~2–5 crops/frame amortized) adds **`~1–3 ms` amortized on Intel `GPU.0`**, easily fitting inside `29 FPS` (`34 ms`) or `15–20 FPS` pipeline budgets.
- **Possible Negative Effects:** Path 2 requires careful crop quality gating (distant blurry `20×20` crops won't help even a dedicated classifier) and adds another OpenVINO `.xml/.bin` lifecycle resource (must obey Phase F2.4 deterministic `.close()` lifecycle cleanly!).
- **Hardware Compatibility:** Both paths are **100% compatible with `Intel UHD GPU.0` FP16 OpenVINO**.
- **Validation Protocol:** Measure per-class confusion matrix off-diagonal drop (`187 -> target <80`), `Van/SUV/Sedan/Truck` AP@50 recovery, and shared-GPU end-to-end latency alongside PP-OCRv4 OCR running concurrently!

---

## 3. Comparative Feasibility Matrix (`Intel Core i7-13620H` + `Intel UHD GPU.0` FP16)

| Strategy | Root Error Targeted (`Stage 3` Counts) | Est. `GPU.0` Latency Impact (from `24.3 ms` infer) | Retrain Needed? | Shared-GPU Feasibility (`VisionGuard`) | Scientific Priority |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **D. Hybrid Semantic NMS + Tie Fix** | `33` agn-suppressed TPs + `93` duplicates (`V4` tie) | **`+0.1 ms` (Negligible)** | No | **Immediate** (CPU postproc) | **High** |
| **F/E. Calibration + Rare Thresholding** | `79` raw `[0.005,0.10)` + `9` `tempo-traveller` + `213` `2W` FPs | **`+0.1 ms` (Negligible)** | No | **Immediate** (`val_v2` fit) | **High** |
| **A. Higher-Res `960×544` / `960×960` IR** | `247` distant FNs + `73` `<12 px` + `V4/V5` squeeze | `+7 to +35 ms` (`~16–24 FPS`) | Recommended (`fine-tune`) | **High** (keep `<=960`) | **High** |
| **B. Targeted 2-Pass Horizon Tiling** | `90` distant misses + `<400 px²` (`11.4%` recall) | `+24 to +28 ms` (`~15–18 FPS`) | No | **Moderate** (only 1 ROI tile; full SAHI `+100 ms` unviable) | **Medium** |
| **G + H + I. Balanced `V8+` Data + Occlusion + Aspect Aug** | `187` class swaps + `26` confounder FPs + `58` heavy/partial occ | **`0.0 ms` (Fixed arch)** | Yes | **Essential long-term** | **Highest** |
| **C. NWD Box Loss (No P2) vs Full P2 Head** | `233` localization drift + `90` distant misses | `0.0 ms` (NWD) / `+12–22 ms` (P2) | Yes | **High (NWD) / Conditional (P2)** | **High (NWD)** |
| **J. Knowledge Distillation (`YOLOv11-L -> S/n`)** | Classification (`187`) + tight DFL boxes (`AP@75=0.034`) | **`0.0 ms` (Or `-8 ms` if `26n`)** | Yes | **Very High** | **High** |
| **K. Temporal ByteTrack Class Voting** | Frame-level label flicker + transient FPs (Video only) | `+0.5–1.5 ms` CPU | No | **High** (Video only; pair w/ D/G) | **Medium-High** |
| **L. Hierarchical Loss / Track Keyframe Crop Head** | `187` label swaps (`Van 95.5%`, `SUV`, `Sedan`, `Truck`) | `+0.1 ms` (Loss) / `+1–3 ms` (Crop) | Yes | **High** | **High** |
