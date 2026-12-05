# Complete Code Explanation (Plain-English & Code Guide) — AI VisionGuard

> **How to Read This Project in 2 Minutes:** Every file inside `AI-VISION-SYSTEM/` has one single job. Images or video frames enter through the FastAPI backend (`backend/server.py`) or CLI into `src/pipeline.py`, which coordinates four specialist modules—Object Detection (`src/object_detector.py`), Tracking (`src/object_tracker.py`), Plate Localization (`src/plate_detector.py`), and OCR (`src/ocr_engine.py`)—before sending annotated results and statistics to the React UI (`frontend/`).

## Big-Picture File Map

| Folder / File | What It Does (Plain English) |
| --- | --- |
| `src/__init__.py` | Prevents OpenMP/TBB CPU thread contention at import time. |
| `src/object_detector.py` | Loads YOLO & fixes portrait phone EXIF rotation; finds people & vehicles. |
| `src/plate_detector.py` | Zooms inside vehicle boxes to find Indian number plates quickly. |
| `src/ocr_engine.py` | Upscales, deskews, brightens, reads two-line plates, and filters `IND` stickers. |
| `src/object_tracker.py` | Keeps persistent IDs across video frames & skips repeat OCR via voting. |
| `src/image_processor.py` & `video_processor.py` | Handles `.jpg/.png/.webp` images, `.mp4/.avi/.mov` videos, boxes, and MP4 saving. |
| `src/pipeline.py` | Single orchestrator tying all 4 models + `Accuracy/Balanced/Real-Time` presets. |
| `backend/server.py` | FastAPI + WebSocket server connecting Python AI inference to the web UI & HITL queue. |
| `frontend/src/` | VisionGuard dark-navy React dashboard (Live View, Search, Analytics, HITL Settings). |

## 1. `src/__init__.py` — Thread-Pool & OpenMP Guardrails

**What Problem It Solves:** Sets safe CPU threading environment variables BEFORE PyTorch, OpenVINO, or ONNX Runtime load into memory so multiple C++ runtimes never fight for the same CPU cores.

**Inputs & Outputs:** Sets `OMP_WAIT_POLICY=PASSIVE` and `KMP_BLOCKTIME=0` at import time (nothing to pass manually).

**How It Works Step-by-Step:**
- Prevents spin-waiting worker threads from starving RapidOCR ONNX inference inside the same process.
- Eliminated a 12x OCR slowdown observed during mixed OpenVINO/PyTorch CPU execution.

```python
import os

# Prevent OpenMP busy-wait thread-pool contention across PyTorch, ONNX Runtime & OpenCV on CPU
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

from .object_detector import DetectedObject, ObjectDetector
from .plate_detector import DetectedPlate, PlateDetector
from .ocr_engine import NumberPlateOCR, OCRResult
from .object_tracker import ObjectTracker, TrackPlateAssociation, TrackPlateState
from .image_processor import ImageProcessor, ImageAnnotationResult
from .video_processor import VideoProcessor, VideoProcessingResult
from .pipeline import AIVisionPipeline, FrameResult
```

## 2. `src/object_detector.py` — General 80-Class COCO Object Detector

**What Problem It Solves:** Loads YOLO (`yolo26n`, `yolo26s`, or `yolo11`) safely on GPU or CPU, fixes upside-down smartphone photos using EXIF metadata, detects 80 COCO categories, and flags motor vehicles (`car`, `motorcycle`, `bus`, `truck`).

**Inputs & Outputs:** Input: image path, PIL image, or BGR NumPy array -> Output: list of `DetectedObject` (box, class name, confidence, `is_vehicle`, optional `track_id`).

**How It Works Step-by-Step:**
- `load_image_bgr()` applies `ImageOps.exif_transpose()` so portrait mobile photos are upright before any box or OCR step.
- `ObjectDetector.__init__()` sets `task='detect'`, pins CPU PyTorch threads (`num_threads=6`), and caches COCO class names.
- `warmup()` runs one dummy black frame at startup so the first real photo has zero JIT delay.
- `track_frame()` wraps Ultralytics `model.track(persist=True)` for ByteTrack or BoT-SORT in video/webcam streams.

```python
def load_image_bgr(image_source: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """Load an image into BGR uint8 format while applying EXIF orientation safely."""
    if isinstance(image_source, np.ndarray):
        if image_source.ndim == 2:
            return cv2.cvtColor(image_source, cv2.COLOR_GRAY2BGR)
        if image_source.shape[2] == 4:
            return cv2.cvtColor(image_source, cv2.COLOR_BGRA2BGR)
        return image_source.copy()

    if isinstance(image_source, Image.Image):
        pil_im = ImageOps.exif_transpose(image_source).convert("RGB")
        return cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)

    path = Path(image_source)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    pil_im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)
```

## 3. `src/plate_detector.py` — Custom Indian License Plate Detector

**What Problem It Solves:** Uses our custom-trained IURS Indian license plate detector (`models/number_plate/best.pt`, `YOLO26s` + ONNX export) inside zoomed vehicle bumper regions (`ROIs`) so distant plates are much easier to find.

**Inputs & Outputs:** Input: full BGR frame + list of vehicle boxes -> Output: `DetectedPlate` objects with padded plate crops (`crop_bgr`).

**How It Works Step-by-Step:**
- `crop_plate()` adds `+6%` left/right and `+8%` top/bottom margin so edge characters (`K`, `1`, `7`) never get clipped.
- `detect_in_vehicle_rois_batched()` crops an 8%-padded window around every car/bike/bus/truck (skipping tiny background boxes below 44 px) and runs one batched inference call instead of slow one-by-one loops.
- Maps every plate box cleanly back into full-image pixel coordinates by adding `(rx1, ry1)`.

```python
    @staticmethod
    def crop_plate(
        image_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
        pad_x_ratio: float = 0.06,
        pad_y_ratio: float = 0.08,
    ) -> np.ndarray:
        """Extract a boundary-clamped BGR crop around the number plate with small padding."""
        h_img, w_img = image_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        px = bw * pad_x_ratio
        py = bh * pad_y_ratio
        ix1 = max(0, int(np.floor(x1 - px)))
        iy1 = max(0, int(np.floor(y1 - py)))
        ix2 = min(w_img, int(np.ceil(x2 + px)))
        iy2 = min(h_img, int(np.ceil(y2 + py)))
        if ix2 <= ix1 or iy2 <= iy1:
            return np.empty((0, 0, 3), dtype=np.uint8)
        return image_bgr[iy1:iy2, ix1:ix2].copy()
```

## 4. `src/ocr_engine.py` — Image Enhancement & PP-OCRv4 Number Plate Reader

**What Problem It Solves:** Prepares small, blurry, tilted, or stacked two-line Indian license plate crops so PP-OCRv4 reads the registration string quickly without hallucinating fake digits.

**Inputs & Outputs:** Input: cropped plate BGR -> Output: `OCRResult` (`text`, `confidence`, `recognition_status`: `Confirmed` / `Uncertain` / `Unreadable`, `blur_score`).

**How It Works Step-by-Step:**
- **Fast DBNet Sizing:** Configures RapidOCR with `det_limit_type='max'` (`320` Balanced / `384` Accuracy) instead of the `736 min` default—removing the 19-second upscaling bottleneck.
- **Pre-checks:** Computes Laplacian blur variance (`min_blur_variance=6.0`) and crop dimensions before wasting OCR cycles on hopeless blobs.
- **Enhancement:** Upsizes small plates to `>=112 px` with Lanczos4, straightens mild skew (`3–26 deg`, avoiding 90-degree flips on square two-line scooter plates), and boosts contrast with LAB CLAHE.
- **Two-Line Sorting & HSRP Cleaning:** Sorts boxes top-to-bottom (`0.48 * median_height`) and strips `'IND'`, `'SUZUKI'`, and `'AA20...'` hologram tokens.
- **Safe Decision Status:** Only marks `'Confirmed'` when character length >= 7, confidence passes threshold, and format matches Indian RTO patterns (`KL35H5834`, `22BH6517A`).

```python
    def classify_recognition_status(
        status: str,
        is_valid_indian_format: bool,
        confidence: float,
        clean_text: str,
    ) -> str:
        """Map internal OCR result onto Phase 5 taxonomy: Confirmed / Uncertain / Unreadable."""
        if not clean_text or status == "UNREADABLE":
            return "Unreadable"
        if status == "OK" and is_valid_indian_format and len(clean_text) >= 7 and confidence >= 0.70:
            return "Confirmed"
        return "Uncertain"
```

## 5. `src/object_tracker.py` — Multi-Object Tracking, Geometry Linking & OCR Cache

**What Problem It Solves:** Prevents flickering track IDs, stops false plate-to-wrong-car links in dense traffic, and avoids running expensive OCR on every single video frame once a car's plate is reliably read.

**Inputs & Outputs:** Input: tracked vehicle boxes + detected plates -> Output: linked vehicle-plate pairs plus `TrackPlateState` vote cache.

**How It Works Step-by-Step:**
- `associate_plate_to_vehicle()` requires >= 65% of the plate box to sit inside the lower portion of the vehicle box (`0.15 <= rel_y <= 1.05`).
- `TrackPlateState` stores weighted text votes across frames and locks a track's reading once confidence accumulates.
- `should_run_ocr()` runs OCR only once every `ocr_interval` frames (or sooner if unlocked), saving dozens of neural forward passes per clip.

```python
def associate_plate_to_vehicle(
    plate_bbox: Tuple[float, float, float, float],
    vehicles: List[Tuple[int, DetectedObject]],
    min_containment: float = 0.65,
) -> Optional[TrackPlateAssociation]:
    """Associate a plate with a vehicle ONLY when geometry strongly supports containment.

    Checks:
      1. Containment = intersection(plate, vehicle) / area(plate) >= min_containment
      2. Vertical plausibility: plate center lies in the lower 80% of the vehicle box
         (with slight tolerance for two-wheelers / close-up bumpers)
      3. Tie-breaks by highest containment and proximity to horizontal vehicle center.
    """
    px1, py1, px2, py2 = plate_bbox
    p_area = max(1.0, (px2 - px1) * (py2 - py1))
    pcx = 0.5 * (px1 + px2)
    pcy = 0.5 * (py1 + py2)

    best_score = -1.0
    best_assoc: Optional[TrackPlateAssociation] = None

    for veh_idx, veh in vehicles:
# ... (see src/object_tracker.py for complete listing)
```

## 6. `src/image_processor.py` — Image Validation, Drawing & Zoom Insets

**What Problem It Solves:** Validates uploaded photo formats (`.jpg`, `.png`, `.webp`), runs single-frame inference, draws color-coded boxes (Person=Green, Car=Blue, Bus=Red, Motorcycle=Yellow, Truck=Purple) plus zoomed plate thumbnails in the corner.

**Inputs & Outputs:** Input: image file -> Output: annotated JPEG/PNG + structured JSON summary.

**How It Works Step-by-Step:**
- Validates extensions cleanly (`SUPPORTED_IMAGE_EXTENSIONS`) and rejects invalid files before model work.
- `draw_frame_annotations()` draws boxes, confidence percentages, tracking IDs, plate text callouts, and an FPS telemetry strip.

```python
def draw_frame_annotations(
    image_bgr: np.ndarray,
    objects: List[DetectedObject],
    plate_records: List[PlateOutputRecord],
    fps: float = 0.0,
    show_plate_inset: bool = True,
    show_banner: bool = True,
) -> np.ndarray:
    """Draw object boxes, tracking IDs, plate boxes, OCR badges, and FPS overlay."""
    canvas = image_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    scale_factor = max(0.55, min(1.4, max(h_img, w_img) / 1000.0))
    thickness = max(2, int(round(2 * scale_factor)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55 * scale_factor

    # Map vehicle index/track_id -> best plate text for unified vehicle label
    plate_by_veh_idx: Dict[int, str] = {}
    plate_by_track_id: Dict[int, str] = {}
    for rec in plate_records:
        if rec.ocr.text:
            lbl = f"{rec.ocr.text} ({rec.ocr.confidence:.2f})"
# ... (see src/image_processor.py for complete listing)
```

## 7. `src/video_processor.py` — Video Stream Processing & Transparent Metrics

**What Problem It Solves:** Streams MP4/AVI/MOV frames through OpenCV, resets tracker IDs per video, measures per-stage latency, and honestly separates analyzed vs skipped frames when `stride > 1`.

**Inputs & Outputs:** Input: video path + tracker/stride settings -> Output: annotated `.mp4` + `VideoProcessingResult` metrics.

**How It Works Step-by-Step:**
- `_open_video_writer()` tries web-friendly `avc1`/`H264` codecs first and falls back smoothly to `mp4v` on Windows/Colab.
- Tracks `analyzed_frames` vs `skipped_frames`, `unique_track_ids`, per-stage mean milliseconds, and `ocr_calls_saved` by track caching.

```python
    def process(
        self,
        video_path: Union[str, Path],
        output_video_path: Union[str, Path],
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        save_json_path: Optional[Union[str, Path]] = None,
    ) -> VideoProcessingResult:
        """Process a video frame-by-frame, maintain tracking IDs, and write annotated MP4."""
        in_path = self.validate_video_path(video_path)
        out_path = Path(output_video_path)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {in_path}")

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# ... (see src/video_processor.py for complete listing)
```

## 8. `src/pipeline.py` — Unified Orchestrator & Speed Presets

**What Problem It Solves:** Connects all four AI models behind a single `AIVisionPipeline.process_frame()` method used identically by CLI benchmarks, unit tests, FastAPI, and Google Colab.

**Inputs & Outputs:** Input: mode preset (`accuracy` / `balanced` / `realtime`) + frame -> Output: `FrameResult` with detections, plates, timing breakdown, and ROI skip counts.

**How It Works Step-by-Step:**
- Applies resolution guard (`max_infer_dim`) cleanly while rescaling boxes back to original image pixels.
- Deduplicates overlapping vehicle-ROI plates and full-frame plates (`IoU >= 0.45`).
- Aggregates stage timings (`obj_det_ms`, `plate_det_ms`, `ocr_ms`, `total_ms`) per frame for live monitoring.

```python
    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        track: bool = False,
        run_full_frame_plate_fallback: Optional[bool] = None,
    ) -> FrameResult:
        """Execute detection -> tracking -> batched size-gated ROI plate localization -> cached OCR."""
        import cv2

        t0 = time.perf_counter()
        ocr_calls_made = 0

        # Downscale mega-resolution photos for detection speed while preserving full-res crops for OCR
        h_orig, w_orig = frame_bgr.shape[:2]
        infer_frame = frame_bgr
        inv_scale = 1.0
        if self.max_infer_dim > 0 and max(h_orig, w_orig) > self.max_infer_dim:
            sc = self.max_infer_dim / float(max(h_orig, w_orig))
            inv_scale = 1.0 / sc
            infer_frame = cv2.resize(
                frame_bgr,
# ... (see src/pipeline.py for complete listing)
```

## 9. `backend/server.py` — VisionGuard FastAPI & WebSocket Backend

**What Problem It Solves:** Exposes REST APIs and real-time WebSockets connecting the React UI to `AIVisionPipeline`, including live webcam latest-frame drop-oldest queueing, CSV export, and controlled HITL sample verification.

**Inputs & Outputs:** HTTP (`/api/health`, `/api/infer/image`, `/api/upload/video`, `/api/hitl/*`, `/api/export/csv`) + `/ws/stream` WebSocket -> JSON telemetry + base64 JPEG frames.

**How It Works Step-by-Step:**
- `/api/infer/image` validates uploaded photos, runs inference, returns annotated frames + cropped thumbnails for every detected object and plate.
- `/ws/stream` drops stale queued webcam frames whenever inference is busy (`stale_frames_dropped`), keeping live camera lag near zero.
- `/api/hitl/flag` and `/api/hitl/verify` save only human-verified samples into `datasets/hitl_curated/v1/`.

```python
@app.post("/api/infer/image")
async def infer_image(
    file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
) -> dict:
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_UI_IMAGE_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_UI_IMAGE_EXTS)}",
            )
        raw_bytes = await file.read()
        up_dir = UPLOAD_DIR / "images"
        up_dir.mkdir(parents=True, exist_ok=True)
        save_p = up_dir / Path(file.filename).name
        save_p.write_bytes(raw_bytes)
        bgr = load_image_bgr(save_p)
        label = f"Cam 01 - {save_p.name}"
    elif sample_name:
        target = SAMPLE_IMAGES_DIR / Path(sample_name).name
        if not target.exists():
# ... (see backend/server.py for complete listing)
```

## 10. `frontend/src/` — AI VisionGuard React + Tailwind Dashboard

**What Problem It Solves:** Renders the dark-navy surveillance UI (`Live View`, `Cameras`, `Analytics`, `Alerts`, `Recordings`, `People Search`, `Vehicle Search`, `Number Plate Search`, `Reports`, `Settings`) driven strictly by live backend inference.

**Inputs & Outputs:** Consumes REST state + live WebSocket frames -> Interactive video feed, 8 statistic cards, plate inspector, Recharts analytics, CSV download, and HITL queue.

**How It Works Step-by-Step:**
- `App.jsx` manages WebSocket connections, upload triggers (photo & video), webcam frame capture, and global search filtering.
- `LiveView.jsx` displays the center video feed, bottom input switcher, right-hand statistics (`Current Frame` vs `Unique Tracked`), recent detections, and plate cards with **Flag / HITL** review controls.
- `SecondaryViews.jsx` renders Analytics charts, People/Vehicle/Plate galleries, HTML/MD/PDF reports, and live Settings presets.

```jsx
export default function App() {
  const [activeTab, setActiveTab] = useState('live')
  const [activeMode, setActiveMode] = useState('image')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [state, setState] = useState(null)
  const [samples, setSamples] = useState({ images: [], videos: [] })
  const [benchmarks, setBenchmarks] = useState(null)
  const [recordings, setRecordings] = useState([])
  const [reports, setReports] = useState([])
  const [hitlData, setHitlData] = useState({ pending: [], verified: [], promotion_gate: {} })
  const [busy, setBusy] = useState(false)
  const [wsConnected, setWsConnected] = useState(false)

  const wsRef = useRef(null)
  const camInFlightRef = useRef(false)
  const pendingStreamCmdRef = useRef(null)
  const [errorBanner, setErrorBanner] = useState('')
  const [toastMsg, setToastMsg] = useState('')

  const showToast = (msg) => {
    setToastMsg(msg)
# ... (see frontend/src/App.jsx for complete listing)
```
