# VisionGuard AI — Reproducible Demonstration Guide (`VISIONGUARD_AI_DEMONSTRATION_GUIDE.md`)

**Automated Script:** [run_stage7e_demos.py](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/release/run_stage7e_demos.py)  
**Recorded Verification Output:** [stage7e_demonstration_results.json](file:///c:/Users/Lakshminath%20Bandi/OneDrive/Desktop/IMAGE%20AND%20VIDEO%20RECOGNIZATION-PROJ/AI-VISION-SYSTEM/release/stage7e_demonstration_results.json)  
**Run Conditions Verified:** Intel `GPU.0` (`INTEL_GPU` OpenVINO FP16) & `CPU`, `BatteryStatus = 2` (`AC power`, `49%`), `.venv` (`Python 3.11.18`, `openvino==2026.5.0`, `ultralytics==8.4.226`).

---

## Run All 8 Demonstration Scenarios in One Command

```powershell
.\.venv\Scripts\python.exe -u AI-VISION-SYSTEM\release\run_stage7e_demos.py
```

---

## Recorded Scenario Outputs (`Stage 7E`)

| # | Scenario | Input Asset | Device | Measured Output | Known Honest Failure / Limitation |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | Urban traffic detection | `V1_urban_gantry__F0030` (`960×540`) | `OpenVINO GPU.0 FP16` | `13` detected (`9` car, `2` person, `1` bus, `1` motorcycle) vs `46` GT veh; `obj=26.5 ms`, `E2E=119.48 ms` (`8.37 FPS`), `RSS=1060.2 MB` | Misses tiny distant flyover vehicles (`< 1024 px²`). |
| **2** | Dense junction detection | `V3_dense_auto_junction__F0035` (`960×540`) | `OpenVINO GPU.0 FP16` | `26` detected (`18` car, `8` person) vs `54` GT veh; `obj=25.82 ms`, `E2E=208.89 ms` (`4.79 FPS`) | COCO lacks `Three-wheeler`; auto-rickshaws mislabel as `car` or miss. |
| **3** | Highway vehicle detection | `V2_highway_street_60fps__F0030` (`960×540`) | `OpenVINO GPU.0 FP16` | `10` detected (`4` person, `4` motorcycle, `1` car, `1` truck) vs `11` GT veh; `obj=36.55 ms`, `E2E=243.31 ms` | Compact Indian LCVs can map into `car`/`truck`. |
| **4** | Two-wheeler detection | `V5_portrait_dense_market__F0015` (`540×960`) | `OpenVINO GPU.0 FP16` | `16` detected (`10` person, `4` car, `2` motorcycle) vs `32` GT veh; `obj=25.17 ms`, `E2E=157.69 ms` (`6.34 FPS`) | Portrait squashing & occlusion miss slow bicycles/scooters (`bicycle` not vehicle in COCO). |
| **5** | Vehicle tracking | `multi_vehicle_indian_street_gt.mp4` (`30` frames) | `OpenVINO GPU.0 FP16` | **`6` unique tracks (`[1,2,3,4,5,8]`)**, mean `189.6 ms` E2E (`5.27 FPS` full Obj+Track+Plate+OCR) | Static camera clip; multi-frame IDF1 evaluated in Phase 5/README (`0.8849`). |
| **6** | Plate detection & OCR | `dc_auto_image_000021_bMXgvtud5K.jpg` & `Datacluster_number_plates (22).jpg` | `OpenVINO GPU.0` + `PP-OCRv4 ov_gpu` | Img A (`5` plates): `KL35H5834` (`0.992 Confirmed`), `KL35F4337` (`0.946 Confirmed`), `KL34A465` (`0.986 Confirmed`), `KL34F` (`0.898 Uncertain`), `XL03S6894` (`0.959 Confirmed`), `E2E=467.3 ms`; Img B (`1` plate): `TN18D1866` (`0.993 Confirmed`), `plate=17.78 ms`, `ocr=45.93 ms`, `E2E=193.62 ms` | Severe truncation (`KL34F`) flagged honestly as `Uncertain` instead of fabricating final digits. |
| **7** | CPU vs Intel GPU (5-run mean, 5-plate 8MP scene) | `dc_auto_image_000021_bMXgvtud5K.jpg` | `PyTorch+ORT CPU` vs `OpenVINO GPU.0` | **`CPU`:** `obj=448.08 ms`, `E2E=2776.61 ms` (`0.36 FPS`). **`INTEL_GPU`:** `obj=36.64 ms` (**`12.23x`**), `E2E=579.90 ms` (`1.72 FPS`, **`4.79x`** E2E). Identical `6` objects & `5` plates! | End-to-end 8MP scene speedup dominated by multi-crop plate + OCR GPU execution. |
| **8** | Missing-model error handling | Non-existent `.pt` / missing IR | `CPU` & `INTEL_GPU` | Clean `FileNotFoundError` (`CPU`) & `RuntimeError` (`INTEL_GPU`) without orphan processes | Unknown API model strings also rejected (`HTTP 400`). |
