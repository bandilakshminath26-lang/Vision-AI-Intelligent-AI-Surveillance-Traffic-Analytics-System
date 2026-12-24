# VisionGuard AI — Release Limitations & Scope Disclosure (`VISIONGUARD_AI_LIMITATIONS.md`)

**Release Version:** `1.0.0` (Phase 7 Production Handoff)

---

## 1. Production Model & Detection Limitations

1. **COCO-80 Taxonomy in Active Production Detector (`YOLO26n`):**
   - Selected production weights (`yolo26n.xml`) accurately minimize false alarms (`0` confounder FPs on `44` held-out frames) and integrate reliably with ByteTrack/ANPR, **but cannot distinguish Indian `Three-wheeler` auto-rickshaws**, compact `LCV`s, `Van`s, or `Mini-bus`es natively (`Three-wheeler` frequently maps to `car` or drops on distant lanes; `bicycle` class 1 is treated as non-motor-vehicle).
2. **Un-Retrained `UVH-26` Held Strictly Outside Production:**
   - Candidate `UVH-26` failed `8/9` integration acceptance gates (`Exact mAP@50 = 0.2114 < 0.45`, `mAP@75 = 0.0377 < 0.15`, missing `person` class causing `13–26` confounder FPs/44 frames). It remains isolated in `evaluation/uvh26/phase6/` until `V8+` retraining.

---

## 2. Dataset & Training Data Limitations

1. **Zero `V8+` Training Videos on Disk:** All `13` repository `.mp4` files deduplicate to `8` clips (`V1–V7` frozen evaluation holdout + `1` unannotated `REF_P34` daytime highway clip). Group D `V8+` retraining is **BLOCKED**, not completed.
2. **Absent / Under-Represented Classes in Stage 1 (`44` frames, `1,285` vehicles):**
   - `tempo-traveller`: `0` instances (`N/A` excluded from mAP).
   - `Others`: `0` instances (`N/A` excluded from mAP).
   - `Mini-bus`: `8` instances (`low_support=true`).
3. **Environmental & Domain Blind Spots:** Holdout evaluation lacks night, heavy rain, fog, and dense glare scenes for vehicle detection, and lacks clip-wide multi-frame identity GT (`IDF1`, `HOTA`, `MOTA`) across `V1–V7`.
4. **Offline Independent Human Review:** `reviewer_feedback.json` documents `independent_human_reviewer = "NOT AVAILABLE"`; QA was conducted via multi-pass independent agent visual audits (`db0582fc...`, `0c12b71c...`), not human external reviewers.

---

## 3. Deployment & Hardware Caveats

1. **Local Windows / Intel iGPU Scope (No Cloud Deployment Claimed):** Verified locally on Windows 11 (`Intel Core i7-13620H`, `Intel UHD Graphics` `GPU.0`, Python `3.11.18` `.venv`). No cloud container/VM deployment was performed.
2. **No Local CUDA GPU:** Full 80-epoch `UVH-26` + `yolo11l.pt` teacher-student distillation (`colab_uvh26_group_d_trainer.py`) requires an external CUDA GPU (Colab L4/A100); only synthetic COCO CPU plumbing was executed locally.
3. **Battery Power Throttling:** Running on DC battery (`BatteryStatus=1`) reduces OpenVINO iGPU clocks and throughput significantly (`~2.3×` slower pipeline loads/tests than AC `BatteryStatus=2`).
4. **Live Webcam Requirement:** Browser MediaDevices camera capture requires `localhost` (`127.0.0.1`) or `HTTPS`.
