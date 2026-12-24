# VisionGuard AI — Final Model Selection & System Validation Report

**Date:** `2026-12-24`  
**Selected Production Model:** **YOLO26n OpenVINO FP16 (`640×640`) + E5B PP-OCRv4 OpenVINO (`ov_gpu`)**  
**Retained Research Candidate (Pending `V8+` Retraining):** **UVH-26 `EXP_S7_COMB1 + ByteTrack E3`** (`NOT APPROVED FOR PRODUCTION SWAP`)

---

## 1. Multi-Criteria Model Selection Comparison

| Criterion | `YOLO26n_PROD_025` (Selected Prod Default) | `YOLO26s_PROD_025` (Accuracy Preset) | `UVH26_BASE_640` | `EXP_S7_COMB1` | `EXP_S7_COMB2_800` | `EXP_S7_COMB1_E3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Coarse 4-Group F1 | 0.2440 | 0.3235 | **0.4814** | 0.4789 | 0.4709 | 0.4771 |
| Coarse `mAP@50` | 0.1649 | 0.2093 | **0.3537** | 0.3522 | 0.3489 | 0.3109 |
| Exact 14-Class F1 | N/A | N/A | 0.3715 | 0.3770 | 0.3743 | **0.3913** |
| Exact `mAP@50` (12 supp) | N/A | N/A | 0.1859 | **0.2114** | 0.2080 | 0.1944 |
| Exact `mAP@75` (12 supp) | N/A | N/A | 0.0346 | 0.0303 | **0.0377** | 0.0251 |
| Distant Geom Recall (`< 1024 px²`) | 0.0303 | 0.0943 | 0.2357 | 0.2727 | **0.2761** | 0.2626 |
| Confounder FPs (`44` frames) | **0** | 1 | 26 | 22 | 25 | 13 |
| Duplicate FPs (`44` frames) | **17** | 34 | 85 | 40 | 38 | **17** |
| `V6` Close-up Coarse / Exact F1 | 0.6154 / N/A | **0.6842** / N/A | 0.4490 / **0.1224** | 0.4103 / 0.1026 | 0.5128 / 0.1026 | 0.1818 / 0.1212 |
| `GPU.0` E2E Speed (FPS, AC) | 13.838 | 14.324 | **16.928** | 13.545 | 12.356 | 12.424 |
| CPU Fallbacks (`strict_gpu=True`) | **0** | **0** | **0** | **0** | **0** | **0** |
| **Acceptance Gates (`stage7`)** | **Active Prod Baseline** | **Prod Accuracy Preset** | `1/9` | `1/9` | `1/9` | `1/9` |

---

## 2. Decision Rationale (Why `YOLO26n` Remains Production Default)

1. **Un-retrained `UVH-26` Failed `8/9` Quantitative Integration Gates:**
   - Despite superior Indian-class recall (`Three-wheeler AP50 = 0.3560` vs COCO `0.0000`; `2.9×` higher coarse recall), even the best zero-retrain variant (`EXP_S7_COMB1 + E3`) exhibits `0.1944–0.2114` Exact `mAP@50` (gate `>= 0.45`), `0.0251–0.0377` `mAP@75` (gate `>= 0.15`), `13–22` confounder FPs (`0.295–0.500/frame`, gate `<= 0.15/frame`), weak `V6`/`V7` exact generalization, zero `V8+` training clips, and zero night/rain validation.
2. **`EXP_S7_DUAL_PERSON_GUARD` Explicitly Rejected:**
   - Running `YOLO26n` beside `UVH-26` (`6.845 FPS`) to veto pedestrian overlaps harmed real riders (`bicycle AP50` halved `0.3096 -> 0.1413`) and only filtered 1 extra confounder (`22 -> 21`). Native class-14 `person` supervision in `Group D` (`colab_uvh26_group_d_trainer.py`) is the correct fix.
3. **Production Stability & Hardware Integrity of Selected Pipeline:**
   - Selected production stack (`YOLO26n` + `exp5_yolo26n_416` ANPR + `PP-OCRv4 ov_gpu`) keeps **`0` confounder FPs on `44` held-out frames**, verified **600.0 s (`3,618` frames, `0` errors)** sustained GPU stability (`phase_e_stability_10min.json`), verified **ANPR `23/25` exact / `CER 0.0390`** (`test_f2_1_2_e5b_integration.py`), and verified clean `CPU`/`AUTO`/`INTEL_GPU` fallback plus missing/corrupt model rejection (`master_validation_results.json`).

---

## 3. Application Feature & Device Validation Summary

All 12 mandatory application checks verified cleanly in [master_validation_results.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/evaluation/uvh26/phase6/master_validation_results.json) and Stage 6 stability records:
- **CPU Inference:** `PyTorch CPU` (`TN18D1866` recognized, `2` objects).
- **Intel GPU Inference:** `OpenVINO GPU.0 FP16` (`Intel(R) UHD Graphics`, `64` EUs, `0` CPU fallbacks).
- **OpenVINO `AUTO` & Explicit `CPU` Fallback:** `AUTO` resolves to `INTEL_GPU` when GPU present, falls back cleanly to `CPU` with explicit `fallback_reason` when GPU absent or failing.
- **Missing & Corrupt Model Handling:** Verified clean `FileNotFoundError`/`TypeError`/`RuntimeError` across `ObjectDetector`, `AIVisionPipeline` (`CPU`/`INTEL_GPU`/`AUTO`), corrupt `.pt`, corrupt OpenVINO IR directory, AND fixed `backend/server.py` (`_resolve_object_weights` now raises `ValueError` -> HTTP `400` on invalid `object_model` instead of silently substituting `yolo26n.pt`).
- **Video Loading, Realtime Mode, Visualization, Tracking & ANPR:** Verified 10-frame video decode, `4` tracked IDs, `KL34A465` / `9447568804` plates, JPEG/PNG/EXIF/HEIC API handling, and visual overlay rendering (`mean_abs_pixel_delta = 1.2942`).
- **Long-Duration Stability:** Phase E `600.0 s` (`3,618` frames, `0` errors) + Stage 6 `440`-inference AC soak (`13.699 FPS`, `-0.7 MB` RSS drift, `5`-cycle deterministic `.close()` teardown).
