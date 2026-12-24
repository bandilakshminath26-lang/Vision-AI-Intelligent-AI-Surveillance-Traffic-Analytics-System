# VisionGuard AI — Operator User Guide (`VISIONGUARD_AI_USER_GUIDE.md`)

**Dashboard Title:** `AI VisionGuard — Intelligent AI Surveillance System`  
**URL (Local Production Server):** `http://127.0.0.1:8080`

---

## 1. Live Surveillance Dashboard (`Live View`)

1. **Annotated Display & Overlays:**
   - Top-left pill displays active source label, timestamp, and frame dimensions (`W × H`).
   - Top-right pill shows real-time status (`LIVE` or `PROCESSING frame/total`) and live throughput (`FPS`).
   - Drag and drop any image (`.jpg`, `.png`, `.webp`, `.bmp`, `.tif`, `.heic`) or video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) onto the main canvas.
2. **Action Control Bar:**
   - **Upload Photo / Run Sample:** Analyze high-res street photos with EXIF auto-orientation.
   - **Upload Video / Stream / Stop / MP4:** Select `ByteTrack` or `BoT-SORT`, pick frame stride (`1x / 2x / 4x`), stream annotated frames live over WebSocket, and download the output MP4.
   - **Live Camera / Reset IDs:** Captures browser webcam frames cleanly (auto drop-oldest queue) and clears track/plate/alert state per camera without affecting other sessions.
   - **Processing Mode Preset:** Switch live between `Accuracy` (`YOLO26s` + Dual-Pass OCR), `Balanced` (`YOLO26n 640` + Fast OCR), and `Real-Time` (`YOLO26n 416` + single-candidate OCR).
   - **Live Hardware & Telemetry Strip:** Displays clickable hardware status (`HW: INTEL_GPU`, amber fallback badge if CPU fallback active, linking to `Settings`) alongside real per-stage timings (`Obj ms • Plate ms • OCR ms`).
3. **Right Sidebar (`Statistics`, `Detections`, `Number Plate Recognition`):**
   - Toggle `Current Frame` vs `Unique Tracked` object counts (`People`, `Vehicles`, `Cars`, `Motorcycles`, `Buses`, `Trucks`, `Bicycles`, `Number Plates`).
   - Tracked items display `ID:<track_id>`, confidence score badge, cropped thumbnail, and Flag icon for HITL review.
   - Lower panel shows live OCR metrics (`Det / Att / Uniq`, `Avg / P95 ms`, `Cache / Retry`, `OCR Engine`, `Success %`), CSV download link (`/api/export/csv`), and clickable plate cards opening the **Plate Crop Inspector & HITL Flagging Modal** (`Confirmed` / `Uncertain` / `Unreadable`).

---

## 2. Secondary Navigation Tabs

- **Connected Pipelines (`Cameras`):** Jump between Image, Video, and Camera sources with live preview thumbnails.
- **Analytics:** Inspect real-time detection timelines, per-stage latency charts (`ObjDet`, `PlateDet`, `OCR`, `FPS`), confidence distribution bars, and historical COCO / custom ANPR validation charts.
- **Alerts & Recordings:** Review auto-generated high-confidence plate/density alerts and download recorded MP4 clips.
- **Search Gallery (`People`, `Vehicles`, `Plates`):** Filter detections or plate numbers (also triggered from the top header search bar).
- **Reports:** View historical phase technical reports directly inside the browser.
- **Settings & HITL Curation:** Configure accelerator (`INTEL_GPU` / `AUTO` / `CPU`), object detector override, tracker (`bytetrack` / `botsort`), confidence sliders, inspect verified `EXECUTION_DEVICES`, and approve/reject pending HITL samples into `datasets/hitl_curated/v1/`.
