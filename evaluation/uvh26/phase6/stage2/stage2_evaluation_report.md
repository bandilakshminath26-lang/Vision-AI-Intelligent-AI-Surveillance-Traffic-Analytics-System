# VisionGuard AI — Phase 6, Stage 2: Final Independent Detector Evaluation & Benchmarking Report

## 1. Mission, Integrity Verification & Dataset Compliance

This Stage 2 evaluation independently measures **UVH-26 (`UVH-26-MV-YOLOv11-S`)** (primary candidate) against **YOLO26n** (VisionGuard production reference baseline) on the frozen **Phase 6 Stage 1** dataset ([phase6_detection_gt_v1.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json): protocol `v1.1`, revision `1.1.2`, `44` held-out frames across `V1–V7`, `1,285` countable vehicle instances, `58` ignore regions, `97` non-vehicle confounders, `0` errors / `0` warnings).

- **Immutability & Preflight/Postflight Verification:** Verified `277/277` Stage 0 protected files, `60/60` frozen Stage 1 deliverables (manifest at `evaluation/uvh26/phase6/manifests/stage1_integrity_manifest.json`), all model checkpoints/IR weights, and Git tracked state unchanged in [stage2_integrity_manifest.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_integrity_manifest.json) and [stage2_execution.log](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/logs/stage2_execution.log).
- **Model Configuration Audit:** Documented in [model_configuration_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/model_configuration_audit.json) and [stage2_evaluation_protocol.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_evaluation_protocol.md):
  - **UVH-26:** `UVH-26-MV-YOLOv11-S.pt` (`9,433,210` params, `SHA-256: 12DBEB...D0150`) & OpenVINO FP16 IR (`[1,3,640,640] -> [1,18,8400]`, 14 Indian vehicle classes). Predefined baseline: `conf=0.10, iou=0.60, agnostic_nms=True, max_det=1000` on Intel `GPU.0`.
  - **YOLO26n:** `yolo26n.pt` (`SHA-256: 9B09CC...D4FEF`) & `yolo26n_640_openvino_model` (`[1,3,640,640] -> [1,84,8400]`, OpenVINO compiles FP16 on `GPU.0`). Production `Balanced` configuration (`src/pipeline.py`, `src/object_detector.py`): `conf=0.25, iou=0.45, max_det=300, VEHICLE_CLASS_IDS={2:car, 3:motorcycle, 5:bus, 7:truck}` (also evaluated with `{1:bicycle}` and matched `conf=0.10/iou=0.60`, plus native PyTorch `rect=True` rectangular inference vs static `640×640`).

---

## 2. Headline Quantitative Results: UVH-26 vs YOLO26n

From [detection_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/detection_metrics.json) and [coarse_group_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/coarse_group_metrics.json) (ignore-aware COCO 1-to-1 matching at `IoU >= 0.50` primary; all 10 IoUs `0.50..0.95` reported in JSON and [chart_04_iou_threshold_performance.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/chart_04_iou_threshold_performance.png)):

| Detector & Scope (`n` GT) | Config (`conf / iou`) | Preds | TP / FP (`Ign`) / FN | Prec | Rec | F1 | `mAP@50` | `mAP@75` | `mAP@50:95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UVH-26 Exact 14-Class** (`1,285` GT, 12 supp) | `0.10 / 0.60 agn` (Primary) | 1265 | `470 / 789 (6) / 815` | 0.3733 | 0.3658 | 0.3695 | 0.1865 | 0.0342 | 0.0640 |
| **UVH-26 Exact 14-Class** (`class-aware NMS`) | `0.10 / 0.60 ca` | 1453 | `503 / 944 (6) / 782` | 0.3476 | 0.3914 | 0.3682 | **0.2200** | **0.0523** | **0.0800** |
| **UVH-26 Exact 14-Class** (matched thr) | `0.25 / 0.45 agn` | 986 | `432 / 552 (2) / 853` | **0.4390** | 0.3362 | **0.3808** | 0.1858 | 0.0352 | 0.0643 |
| **UVH-26 Coarse 4-Group** (`1,285` GT) | `0.10 / 0.60 agn` (Primary) | 1265 | **`609 / 650 (6) / 676`** | 0.4837 | **0.4739** | 0.4788 | **0.3556** | **0.0510** | **0.1107** |
| **UVH-26 Coarse 4-Group** (`conf=0.25/0.45`) | `0.25 / 0.45 agn` | 986 | `557 / 427 (2) / 728` | **0.5661** | 0.4335 | **0.4910** | 0.3531 | 0.0510 | 0.1103 |
| **YOLO26n Prod Coarse 4-Group** (`{2,3,5,7}`) | `0.25 / 0.45 ca` (Prod) | 436 | `210 / 226 (0) / 1075` | 0.4817 | 0.1634 | 0.2440 | 0.1672 | 0.0285 | 0.0570 |
| **YOLO26n Matched Coarse 4-Group** (`+bike`) | `0.10 / 0.60 ca` | 801 | `278 / 523 (0) / 1007` | 0.3471 | 0.2163 | 0.2665 | 0.1812 | — | — |
| **UVH-26 Coarse 3-COCO Subset** (excl. 3W, `973`) | `0.10 / 0.60 agn` | — | **`460 / 471 (4) / 513`** | 0.4941 | **0.4728** | **0.4832** | **0.3513** | — | **0.1016** |
| **YOLO26n Prod Coarse 3-COCO Subset** (excl. 3W) | `0.25 / 0.45 ca` | 436 | `210 / 226 (0) / 763` | 0.4817 | 0.2158 | 0.2981 | 0.2229 | — | 0.0760 |
| **UVH-26 Class-Agnostic Localization** (`1,285`) | `0.10 / 0.60 agn` | 1265 | **`657 / 602 (6) / 628`** | 0.5218 | **0.5113** | **0.5165** | **0.3919** | **0.0709** | **0.1202** |
| **YOLO26n Prod Class-Agnostic Loc** (`{2,3,5,7}`) | `0.25 / 0.45 ca` | 436 | `308 / 128 (0) / 977` | **0.7064** | 0.2397 | 0.3579 | 0.3196 | 0.0617 | 0.1118 |

- **PyTorch FP32 vs OpenVINO FP16 GPU Parity:** Both models preserve accuracy cleanly after OpenVINO FP16 GPU compilation: UVH-26 matches `1,249 / 1,265` (`98.74%`) active boxes within `IoU >= 0.90` (`F1: 0.3695` OV FP16 vs `0.3712` PT FP32); YOLO26n static `640×640` emits `436` (OV) vs `435` (PT) vs `406` (PyTorch `rect=True`, lower because `384×640` loses aspect margin).

---

## 3. Direct Answers to the 10 Scientific Assessment Questions (Section 10)

1. **How accurately does UVH-26 detect Indian road vehicles?**
   - On the zero-circularity 44-frame GT (`n=1,285`), **measured** baseline performance (`conf=0.10, iou=0.60`) is **`0.3695` exact 14-class F1 (`P=0.3733, R=0.3658`, `mAP@50=0.1865`, `mAP@50:95=0.0640`)**, **`0.4788` coarse 4-group F1 (`P=0.4837, R=0.4739`, `mAP@50=0.3556`)**, and **`0.5165` class-agnostic localization F1 (`51.13%` recall at `IoU >= 0.50`)**.
   - **Interpretation:** Phase 5's `mAP@50 = 0.5332 / F1 = 0.754` figure over-estimated absolute performance because `253/314` GT boxes reused detector coordinates and sampled easier/larger subsets (`10` frames). Independently evaluated, UVH-26 finds just over half of physical vehicles above `IoU=0.50`, with high intra-group subtype label confusion (`139` within-group swaps) and weak localization tightness (`mAP@75 = 0.0342`).
2. **How does it compare with YOLO26n?**
   - UVH-26 decisively outperforms production YOLO26n (`436` total detections vs UVH-26 `1,265`): **`1.96×` higher 4-group coarse F1 (`0.4788` vs `0.2440`)**, **`2.90×` higher coarse recall (`47.39%` vs `16.34%`)**, **`2.13×` higher coarse `mAP@50` (`0.3556` vs `0.1672`)**, **`6.78×` higher `two_wheeler` TP count (`183` vs `27`)**, and retains a decisive lead even when excluding `Three-wheeler` (`3`-group F1 `0.4832` vs `0.2981`) or lowering YOLO26n to `conf=0.10` (best YOLO26n grid F1 `0.2796` vs UVH-26 `0.4910`).
   - Production YOLO26n mislabels `79 / 312` auto-rickshaws as `car`, `8` as `truck`, and misses `225` outright (`0/29` bicycles), whereas YOLO26n excels only in higher raw precision (`0.7064` agnostic P), zero pedestrian->vehicle FPs (via COCO `person`), and slightly tighter high-IoU boxes on clean close cars (`chart_04`).
3. **Which vehicle classes perform best and worst?** ([per_class_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/per_class_metrics.json), [chart_02_per_class_ap.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/chart_02_per_class_ap.png))
   - **Best:** `Three-wheeler` (`n=312`, `AP@50=0.3687, F1=0.4656`), `Two-wheeler` (`n=349`, `AP@50=0.3672, F1=0.4603`), `bicycle` (`n=29`, `AP@50=0.3540, P=0.9000, F1=0.4615`), `MUV` (`n=62`, `AP@50=0.2987, F1=0.3878`), `Bus` (`n=30`, `AP@50=0.2693, R=0.5667`).
   - **Worst (supported `>=15`):** `Van` (`n=31`, `AP@50=0.0396, R=0.0323`), `SUV` (`n=44`, `AP@50=0.0586, R=0.0909`), `Hatchback` (`n=242`, `AP@50=0.1060, R=0.2479`), `Truck` (`n=44`, `AP@50=0.1133`), `Sedan` (`n=53`, `AP@50=0.1170`), `LCV` (`n=81`, `AP@50=0.1458`).
   - **Low-Support / Excluded:** `Mini-bus` (`n=8`, **`low_support` warning**, `0/8` TP, `5` matched as `Bus`). `tempo-traveller` (`0` GT; `9` spurious FPs) and `Others` (`0` GT; `0` FPs) are **`N/A`** and excluded from macro `mAP`.
4. **How well does it detect distant vehicles?**
   - Poorly under static `640×640` inference: UVH-26 `distant` (`<1024 px²`, `n=297`) achieves **`0.1684` exact / `0.2121` coarse / `0.2357` geom recall** (dropping to **`0.1143` geom** below `400 px²`), vs `0.8286` geom recall for `near` (`>=6400 px²`). YOLO26n reaches only **`0.0303`** (`9/297`) on `distant`.
5. **How does occlusion affect detection?**
   - UVH-26 geometric recall drops sharply with occlusion: **`0.6211` (`none`, `n=615`) -> `0.4349` (`partial`, `n=591`) -> `0.2278` (`heavy`, `n=79`)**, exact recall **`0.4472 -> 0.3029 -> 0.2025`** (`YOLO26n`: `0.3382 -> 0.1591 -> 0.0759`).
6. **How many false positives occur on the negative frame (`V7_overhead_sparse_road__F0140`)?**
   - **`0` false positives** for **both UVH-26 and YOLO26n** across all evaluated confidence thresholds (`0.05, 0.10, 0.15, 0.25`) ([vis_05_V7_negative_F0140_gt_vs_uvh26_vs_yolo26n.png](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/evaluation_visualizations/vis_05_V7_negative_F0140_gt_vs_uvh26_vs_yolo26n.png)).
7. **Does it produce duplicate detections?**
   - **Yes.** Even with `agnostic_nms=True`, `31` GTs retain `>=2` overlapping predictions (`IoU >= 0.45`, e.g., triple near-tied `Truck` boxes on `V4_F0020`, `4` stacked boxes on `V2_F0290`), and `319` (`53.0%`) of UVH-26's `602` unmatched FPs overlap existing GT vehicles at `IoU >= 0.30`. Turning `agnostic_nms=False` adds `+188` cross-class duplicates (`1265 -> 1453`). YOLO26n has fewer (`16` duplicated GTs at `0.25/0.45`, rising to `59` at `0.10/0.60`).
8. **What is its actual CPU versus Intel GPU performance?** ([performance_benchmark.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/performance_benchmark.json), executed sequentially on **Battery power `BatteryStatus=1`, `70% -> 57%`**)
   - **UVH-26 (`YOLOv11-S`):** Intel `GPU.0` achieves **`24.316 ms` pure inference (`41.12 FPS`) / `34.079 ms` end-to-end (`29.34 FPS`, Peak RAM `500.8 MB`)**, `16.94×` faster than OpenVINO CPU (`577.429 ms` = `1.73 FPS`) and `91.79×` faster than PyTorch CPU (`3128.151 ms` = `0.32 FPS`). `AUTO` compiled on `GPU.0` (`28.22 FPS`).
   - **YOLO26n:** Intel `GPU.0` achieves **`16.012 ms` pure inference (`62.45 FPS`) / `27.338 ms` end-to-end (`36.58 FPS`, Peak RAM `469.4 MB`)**, vs OpenVINO CPU `140.897 ms` (`7.10 FPS`) and PyTorch CPU (`163.35 ms` static `6.12 FPS` / `76.49 ms` `rect=True` `13.07 FPS`). On `GPU.0`, switching YOLO26n to UVH-26 adds only `+8.3 ms` pure inference.
9. **Is it sufficiently reliable for the next VisionGuard integration stage?**
   - **Research verdict (not ready for production deployment):** **UVH-26 is clearly the stronger candidate for downstream Indian traffic analytics (catching `2.9×` more vehicles coarsely and adding critical `Three-wheeler` + `Two-wheeler` coverage at `29.3 FPS` on Intel GPU)** — **HOWEVER**, exact `mAP@50 = 0.1865` (`F1 = 0.3695`), loose boxes (`AP@75 = 0.0342`), pedestrian confounders (`27` FPs), duplicate ties (`V2_F0290`, `V4_F0020`), and low-light/night/rain absence mean Stage 2 **does NOT validate production readiness** and **Stage 3 targeted post-processing / resolution / tracker-integration experiments should proceed before any `src/` integration.**
10. **What are the remaining limitations?**
    - Dataset limitations: `44` daytime clear/overcast frames (`tempo-traveller=0`, `Others=0`, `Mini-bus=8` low support, no night/rain scenes, no human second reviewer offline — audited via multi-pass secondary visual QA).
    - Benchmark power state: Benchmarked on `BatteryStatus=1` (`70% -> 57%`), so relative ratios across matched sequential runs hold cleanly while AC-power latency (`BatteryStatus=2`) is expected to be slightly lower.
    - Architectural model gaps: `640×640` spatial downscaling caps `<1024 px²` recall; lack of `person` class causes sidewalk pedestrian->two-wheeler FPs; `Van`/`SUV`/`Mini-bus`/`LCV` labels collide heavily without temporal track stabilization or fine-tuning.

---

## 4. Stage 2 Complete Deliverable Index (All 15 Required Artifacts Verified)

1. [stage2_evaluation_protocol.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_evaluation_protocol.md)
2. [model_configuration_audit.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/model_configuration_audit.json)
3. [uvh26_predictions.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/uvh26_predictions.json)
4. [yolo26n_predictions.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/yolo26n_predictions.json)
5. [detection_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/detection_metrics.json)
6. [per_class_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/per_class_metrics.json)
7. [coarse_group_metrics.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/coarse_group_metrics.json)
8. [difficulty_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/difficulty_analysis.json)
9. [confidence_threshold_analysis.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/confidence_threshold_analysis.json)
10. [confusion_matrix.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/confusion_matrix.json)
11. [performance_benchmark.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/performance_benchmark.json)
12. `evaluation/uvh26/phase6/stage2/evaluation_visualizations/` (`chart_01..chart_06`, `vis_01..vis_05` `GT | UVH-26 | YOLO26n` comparisons, `visual_01..visual_09` error diagnostics)
13. [error_analysis_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/error_analysis_report.md)
14. [stage2_evaluation_report.md](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_evaluation_report.md)
15. [stage2_integrity_manifest.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/stage2/stage2_integrity_manifest.json)

**STAGE 2 COMPLETE — STOPPING PRIOR TO STAGE 3 AS REQUIRED.**
