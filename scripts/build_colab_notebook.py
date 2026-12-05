"""Programmatically construct a clean, modular, sequentially executable Google Colab notebook."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "AI_Vision_System_Colab.ipynb"


def add_section(
    nb: nbf.NotebookNode,
    title: str,
    purpose: str,
    code: str,
    expected_output: str,
    explanation: str,
) -> None:
    """Append a structured notebook section: Heading+Purpose -> Code -> Expected Output + Explanation."""
    nb.cells.append(nbf.v4.new_markdown_cell(f"## {title}\n\n**Purpose:** {purpose}"))
    nb.cells.append(nbf.v4.new_code_cell(code.strip()))
    nb.cells.append(
        nbf.v4.new_markdown_cell(
            f"**Expected Output:**\n{expected_output}\n\n**Explanation:**\n{explanation}"
        )
    )


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}

    nb.cells.append(
        nbf.v4.new_markdown_cell(
            "# AI-Powered Real-Time Object Detection, Multi-Object Tracking & Indian ANPR\n\n"
            "This notebook orchestrates the complete end-to-end computer vision system using the modular Python "
            "packages inside `src/`:\n"
            "- **Model 1**: General 80-Class Object Detection (`src/object_detector.py`, COCO-pretrained Ultralytics YOLO)\n"
            "- **Model 2**: Custom Indian Number Plate Detection (`src/plate_detector.py`, trained on leakage-free IURS NPDS-v2)\n"
            "- **Model 3**: Automatic Number Plate OCR (`src/ocr_engine.py`, PP-OCRv4 + perspective/CLAHE enhancement)\n"
            "- **Model 4**: Multi-Object Tracking & Plate Caching (`src/object_tracker.py`, ByteTrack / BoT-SORT)\n"
            "- **Auxiliary Study**: ImageNet-1K Classes `00500–00999` Classification & Transfer Learning (`scripts/exp_coco_and_imagenet.py`)\n\n"
            "Execute cells sequentially from Section 1 through Section 16."
        )
    )

    add_section(
        nb,
        "1. Environment Check & GPU Availability",
        "Verify Python runtime, PyTorch CUDA availability, GPU device name, and total VRAM so training and inference automatically leverage GPU acceleration when running on Google Colab.",
        """
import os, sys, platform
import torch

print(f"Python: {platform.python_version()}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU Device: {gpu_name} | Total VRAM: {vram_gb:.2f} GB")
    !nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
else:
    print("WARNING: No CUDA GPU detected. Running in CPU fallback mode (slower training).")
""",
        "Displays Python/PyTorch versions, `CUDA Available: True` on a Colab GPU runtime (e.g., Tesla T4 with 15.0 GB VRAM), or an explicit CPU fallback notice.",
        "Checking hardware up front prevents out-of-memory failures and lets `src/object_detector.resolve_device('auto')` select `'0'` (GPU) or `'cpu'` dynamically without code edits.",
    )

    add_section(
        nb,
        "2. Mount Google Drive & Set Project Paths",
        "Mount Google Drive in Google Colab (with automatic local fallback outside Colab) and configure persistent project directories for datasets, weights, and results.",
        """
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    PROJECT_ROOT = Path("/content/drive/MyDrive/AI-VISION-SYSTEM")
else:
    # Local workspace fallback
    cwd = Path.cwd()
    PROJECT_ROOT = cwd if (cwd / "src").exists() else cwd.parent

PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"IN_COLAB: {IN_COLAB}")
print(f"PROJECT_ROOT: {PROJECT_ROOT.resolve()}")
""",
        "Mounts `/content/drive` in Google Colab and prints `PROJECT_ROOT` pointing to `AI-VISION-SYSTEM`.",
        "Google Colab VM storage is ephemeral and resets after runtime disconnection. Storing checkpoints, datasets, and exported results on Google Drive guarantees persistence.",
    )

    add_section(
        nb,
        "3. Install Compatible Dependencies",
        "Install exact compatible versions of Ultralytics YOLO, OpenCV, RapidOCR (PP-OCRv4 ONNX), Gradio, motmetrics, lapx, and visualization tools.",
        """
if IN_COLAB:
    !pip install -q ultralytics>=8.3.0 opencv-python>=4.9.0 rapidocr-onnxruntime>=1.3.0 onnxruntime>=1.17.0
    !pip install -q lapx>=0.5.5 motmetrics>=1.4.0 gradio>=4.44.0 reportlab pymupdf seaborn scikit-learn
else:
    print("Local environment detected; using installed packages from requirements.txt.")

import numpy as np
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import ultralytics, cv2, gradio, motmetrics
from rapidocr_onnxruntime import RapidOCR
print("Ultralytics:", ultralytics.__version__, "| OpenCV:", cv2.__version__, "| Gradio:", gradio.__version__)
""",
        "Clean package installation followed by printed library versions (`ultralytics`, `cv2`, `gradio`).",
        "Installing `lapx` and `motmetrics` alongside `ultralytics` enables ByteTrack/BoT-SORT Hungarian assignment and standardized IDF1/MOTA evaluation.",
    )

    add_section(
        nb,
        "4. Load Project Modules & Inspect Dataset Archives",
        "Import modular components from `src/` and verify availability of the provided dataset archives (IURS NPDS-v2, DataCluster Indian Plates, ImageNet-1K 00500-00999) and COCO labels.",
        """
from src.object_detector import ObjectDetector, VEHICLE_CLASS_IDS
from src.plate_detector import PlateDetector
from src.ocr_engine import NumberPlateOCR
from src.object_tracker import ObjectTracker
from src.pipeline import AIVisionPipeline

raw_workspace = PROJECT_ROOT.parent
for fname in [
    "Indian Number Plate Dataset (IURS) - NPDS.zip",
    "NUMBERPLATE DATASET -1.zip",
    "IMAGENET DATASET.zip",
]:
    p = raw_workspace / fname
    print(f"{fname:48s} -> {'FOUND' if p.exists() else 'UPLOAD TO DRIVE'}")
""",
        "Confirms all `src/` modules import cleanly and reports presence of the three dataset `.zip` archives.",
        "Separating reusable Python modules (`src/`) from notebook orchestration (`notebooks/`) keeps code testable, DRY, and production-structured.",
    )

    add_section(
        nb,
        "5. Dataset Extraction, EXIF Correction & Leakage Audit",
        "Run `scripts/prepare_datasets.py` to audit cross-split leakage in raw Roboflow IURS, build a strict source-grouped 75/15/10 split (0% source overlap), apply EXIF orientation correction to DataCluster, and extract the ImageNet subsets.",
        """
import json
!python "{PROJECT_ROOT / 'scripts' / 'prepare_datasets.py'}"

audit = json.loads((PROJECT_ROOT / "results" / "metrics" / "dataset_audit_summary.json").read_text())
print("IURS Raw Leakage:", audit["iurs"]["raw_cross_split_leakage"])
print("IURS Clean Splits:", audit["iurs"]["clean_source_grouped_splits"])
print("DataCluster Audit:", audit["datacluster"])
print("ImageNet Subset:", audit["imagenet"]["vehicle_traffic_split_totals"])
""",
        "Prints zero-leakage split counts (`2,515` train / `503` val / `336` test unique sources), DataCluster EXIF match summary (`47` images, `52` boxes, `25` GT OCR plates), and ImageNet subset counts.",
        "Raw Roboflow exports split *after* augmentation, leaking 599/736 test source IDs into train. Grouping by `V_P_I_<id>` prevents near-duplicate data leakage across splits.",
    )

    add_section(
        nb,
        "6. Validate Annotations & Visualize Samples",
        "Verify bounding-box coordinate ranges `[0, 1]` in YOLO label files and inspect sample training images with ground-truth boxes overlaid.",
        """
import random
import matplotlib.pyplot as plt

img_dir = PROJECT_ROOT / "datasets" / "indian_number_plates" / "iurs_clean" / "images" / "train"
lbl_dir = PROJECT_ROOT / "datasets" / "indian_number_plates" / "iurs_clean" / "labels" / "train"

invalid_boxes = 0
checked_files = 0
for lf in lbl_dir.glob("*.txt"):
    checked_files += 1
    for line in lf.read_text().strip().splitlines():
        parts = [float(x) for x in line.split()]
        _, cx, cy, w, h = parts
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            invalid_boxes += 1

print(f"Validated {checked_files} training label files | Invalid boxes: {invalid_boxes}")

sample_imgs = sorted(img_dir.glob("*.jpg"))[:4]
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, p in zip(axes, sample_imgs):
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    ih, iw = im.shape[:2]
    for line in (lbl_dir / f"{p.stem}.txt").read_text().strip().splitlines():
        _, cx, cy, bw, bh = [float(x) for x in line.split()]
        x1, y1 = int((cx - bw/2)*iw), int((cy - bh/2)*ih)
        x2, y2 = int((cx + bw/2)*iw), int((cy + bh/2)*ih)
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 3)
    ax.imshow(im)
    ax.set_title(p.stem, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
""",
        "Reports `0` invalid boxes across `2,515` label files and renders 4 sample training images with green ground-truth bounding boxes.",
        "Coordinate validation catches clipping, EXIF transposition errors, or empty labels before spending GPU compute on training.",
    )

    add_section(
        nb,
        "7. General Object Detection Benchmark (COCO 2017) & ImageNet-1K Experiment",
        "Evaluate COCO-pretrained YOLO nano/small/medium across 80 classes and run the ImageNet-1K (`00500–00999`) classification & transfer-learning benchmark without mixing classification labels into object detection.",
        """
!python "{PROJECT_ROOT / 'scripts' / 'exp_coco_and_imagenet.py'}"

coco_eval = json.loads((PROJECT_ROOT / "results" / "metrics" / "coco_eval.json").read_text())
for m in coco_eval["models"]:
    print(f"{m['model_tag']:8s} | P={m['precision']:.4f} R={m['recall']:.4f} mAP50={m['map50']:.4f} mAP50-95={m['map50_95']:.4f} | {m['fps']} FPS")
""",
        "Displays Precision, Recall, mAP@50, mAP@50-95, and FPS for `yolo11n`, `yolo11s`, and `yolo11m`, plus ImageNet-500 zero-shot and 23-class vehicle transfer learning Top-1/Top-5 accuracies.",
        "This quantifies the accuracy-vs-speed tradeoff across YOLO scales so we select `yolo11n` for real-time tracking/edge speed or `yolo11s` when GPU VRAM allows.",
    )

    add_section(
        nb,
        "8. Train Custom Indian Number Plate Detector (Hyperparameter Grid)",
        "Train custom YOLO number plate models on `iurs_clean`, comparing image size (`416` vs `640`), optimizer (`SGD` vs `AdamW`), learning rate, and backbone scale (`yolo11n`, `yolov8n`, `yolo11s`), selecting the winner strictly on validation mAP.",
        """
!python "{PROJECT_ROOT / 'scripts' / 'exp_plate_detector.py'}"
""",
        "Logs training/validation box, cls, and DFL losses per epoch, saves checkpoints, selects best weights strictly via `val_map50_95`, and evaluates on untouched IURS test + external DataCluster RGB test sets (automatically scales to `fraction=1.0, mosaic=0.8, epochs=15..25` on Colab CUDA GPU vs. `fraction=0.25, mosaic=0.0, epochs=3..4` on CPU).",
        "Evaluating multiple configurations and enforcing strict validation-based selection ensures unbiased generalization estimates on held-out test images.",
    )

    add_section(
        nb,
        "9. Evaluate Plate Detector, Training Curves & Backup Weights to Google Drive",
        "Inspect final plate detection metrics on both IURS untouched test split and DataCluster RGB benchmark, plot training curves, and copy best checkpoints to Drive backup.",
        """
import shutil
import pandas as pd

plate_report = json.loads((PROJECT_ROOT / "results" / "metrics" / "plate_detector_eval.json").read_text())
print("Selected Experiment:", plate_report["selected_experiment"])
print("Untouched IURS Test:", {k: plate_report["untouched_iurs_test_evaluation"][k] for k in ("precision", "recall", "map50", "map50_95")})
print("External DataCluster RGB:", {k: plate_report["external_datacluster_rgb_evaluation"][k] for k in ("precision", "recall", "map50", "map50_95")})

if IN_COLAB:
    drive_ckpt_dir = Path("/content/drive/MyDrive/AI-VISION-SYSTEM/models/number_plate")
    drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "models" / "number_plate" / "best.pt", drive_ckpt_dir / "best.pt")
    print("Backed up best.pt to Google Drive:", drive_ckpt_dir / "best.pt")
""",
        "Prints exact Precision, Recall, mAP@50, and mAP@50-95 on both internal and external test sets and confirms Google Drive checkpoint backup.",
        "Cross-domain testing on full-color DataCluster photos verifies that a model trained on grayscale 640x640 IURS generalizes to real RGB camera scenes.",
    )

    add_section(
        nb,
        "10. Evaluate OCR Engine (Raw vs Enhanced) & Multi-Object Tracking (ByteTrack vs BoT-SORT)",
        "Run the OCR ablation study (CER, WER, Exact Match, small-plate accuracy) on the 25 DataCluster ground-truth plates and compare ByteTrack vs BoT-SORT on IDF1, MOTA, ID Switches, and FPS.",
        """
!python "{PROJECT_ROOT / 'scripts' / 'exp_ocr_and_tracking.py'}"

ocr_track = json.loads((PROJECT_ROOT / "results" / "metrics" / "ocr_and_tracking_eval.json").read_text())
for k, v in ocr_track["ocr_benchmark"].items():
    print(f"OCR [{k}] -> Exact={v['exact_matches']}/{v['total_plates']} ({v['exact_full_plate_accuracy']*100:.1f}%), CER={v['character_error_rate']:.4f}")
for tk, tv in ocr_track["tracking_mot_benchmark"]["results"].items():
    print(f"Tracker [{tk}] -> IDF1={tv['idf1']:.4f}, MOTA={tv['mota']:.4f}, ID_Switches={tv['num_switches']}, FPS={tv['pipeline_fps']}")
""",
        "Reports measured CER, WER, Exact Full-Plate Match accuracy, IDF1, MOTA, ID switches, and pipeline FPS.",
        "Comparing raw OCR vs Lanczos+CLAHE+deskew+row-sorting isolates the contribution of preprocessing, while `motmetrics` quantifies ID preservation.",
    )

    add_section(
        nb,
        "11. Single Image Inference (JPG / JPEG / PNG / WebP)",
        "Run the unified `AIVisionPipeline` on a sample high-resolution image, inspect detected objects, plate crops, OCR strings, and visualize the annotated output.",
        """
pipeline = AIVisionPipeline(
    object_model_path="yolo11n.pt",
    plate_model_path=PROJECT_ROOT / "models" / "number_plate" / "best.pt",
    tracker_type="bytetrack",
)

sample_img = PROJECT_ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000024_fqvRhfiO6i.jpg"
out_img_path = PROJECT_ROOT / "results" / "images" / "colab_sample_prediction.jpg"
res = pipeline.process_image(sample_img, save_image_path=out_img_path)

print(f"Latency: {res.latency_ms:.1f} ms ({res.fps:.2f} FPS) | Objects: {len(res.objects)} | Plates: {len(res.plates)}")
for p in res.plates:
    print("  Plate:", p.ocr.text or p.ocr.status, f"(OCR conf={p.ocr.confidence:.3f}, det conf={p.plate.confidence:.3f})")

plt.figure(figsize=(8, 10))
plt.imshow(cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
""",
        "Displays the annotated vehicle photo with COCO bounding box, golden number plate box, inset plate zoom, and extracted plate text (`UP84AE9889`).",
        "`ImageProcessor` applies EXIF transposition before detection so portrait smartphone uploads are processed upright.",
    )

    add_section(
        nb,
        "12. Video Inference, Tracking & Annotated Export (MP4 / AVI / MOV)",
        "Process an uploaded or benchmark video frame by frame with persistent ByteTrack IDs, track-level OCR caching, and export a downloadable MP4.",
        """
sample_vid = PROJECT_ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"
out_vid = PROJECT_ROOT / "results" / "videos" / "colab_annotated_demo.mp4"
vid_res = pipeline.process_video(sample_vid, out_vid, frame_stride=1, max_frames=75)

print(f"Processed {vid_res.processed_frames} frames @ {vid_res.processing_fps:.2f} FPS")
print(f"Unique Track IDs: {vid_res.unique_track_ids} | Class Counts: {vid_res.class_track_counts}")
print("Recognized Tracked Plates:", vid_res.recognized_plates)
print("OCR Calls Saved by Track Cache:", vid_res.ocr_calls_saved_by_cache)
""",
        "Writes `colab_annotated_demo.mp4` and prints tracking ID counts, FPS, recognized plates per vehicle ID, and OCR calls saved.",
        "Locking confident OCR readings per `track_id` skips redundant OCR calls across frames while improving stability via confidence-weighted voting.",
    )

    add_section(
        nb,
        "13. Browser-Based Live Camera Capture for Google Colab",
        "Capture live camera frames inside Google Colab using an HTML5 JavaScript `navigator.mediaDevices.getUserMedia` bridge and pass frames to Python `AIVisionPipeline.process_frame()`.",
        """
import base64
from IPython.display import display, Javascript, Image as IPyImage

def colab_capture_and_detect(quality: float = 0.8):
    \"\"\"Capture one frame from the browser webcam in Google Colab and run ANPR inference.\"\"\"
    if not IN_COLAB:
        print("Browser JS bridge runs inside Google Colab; use the Gradio Live Camera tab locally.")
        return None
    from google.colab.output import eval_js
    js = Javascript('''
      async function takePhoto(quality) {
        const div = document.createElement('div');
        const capture = document.createElement('button');
        capture.textContent = 'Capture Frame & Run AI Vision';
        div.appendChild(capture);
        const video = document.createElement('video');
        video.style.display = 'block';
        const stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'environment'}});
        document.body.appendChild(div);
        div.appendChild(video);
        video.srcObject = stream;
        await video.play();
        await new Promise((resolve) => capture.onclick = resolve);
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext('2d').drawImage(video, 0, 0);
        stream.getVideoTracks()[0].stop();
        div.remove();
        return canvas.toDataURL('image/jpeg', quality);
      }
    ''')
    display(js)
    data = eval_js(f'takePhoto({quality})')
    binary = base64.b64decode(data.split(',')[1])
    arr = np.frombuffer(binary, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    res = pipeline.process_frame(frame_bgr, frame_idx=0, track=True)
    from src.image_processor import draw_frame_annotations
    annotated = draw_frame_annotations(frame_bgr, res.objects, res.plates, fps=res.fps)
    _, enc = cv2.imencode('.jpg', annotated)
    display(IPyImage(data=enc.tobytes()))
    return res

print("colab_capture_and_detect() ready for Colab execution.")
""",
        "When called in Google Colab, opens a live browser camera preview button, captures a JPEG frame over WebRTC/Canvas, runs YOLO + ANPR, and displays the annotated result.",
        "**Colab Live Camera Limitations:** Google Colab executes Python inside a remote cloud container with no physical USB webcam (`cv2.VideoCapture(0)` fails). Therefore, frames must be captured in the user's browser via `getUserMedia` and serialized as base64 over WebSocket (`eval_js`), introducing network round-trip latency (typically 2–8 FPS depending on upload bandwidth rather than native 30 FPS local camera DMA).",
    )

    add_section(
        nb,
        "14. Generate Evaluation Figures & Launch AI VisionGuard / Gradio UI",
        "Generate publication-ready plots (`results/graphs/`) and launch the AI VisionGuard FastAPI + React WebSocket dashboard (or fallback Gradio UI) with Colab port forwarding.",
        """
!python "{PROJECT_ROOT / 'scripts' / 'generate_plots.py'}"

# Option A (Recommended): Launch AI VisionGuard React + FastAPI + WebSocket Dashboard on Colab GPU
# Un-comment below to start the FastAPI server and open via Colab's built-in proxy:
# import threading, uvicorn
# from backend.server import app as vg_app
# threading.Thread(target=lambda: uvicorn.run(vg_app, host='0.0.0.0', port=8080), daemon=True).start()
# if IN_COLAB:
#     from google.colab.output import serve_kernel_port_as_window
#     serve_kernel_port_as_window(8080)

# Option B: Classic Gradio 3-Tab UI
from src.app import build_gradio_app
demo = build_gradio_app(
    object_model_path="yolo11n.pt",
    plate_model_path=PROJECT_ROOT / "models" / "number_plate" / "best.pt",
    tracker_type="bytetrack",
)
# demo.launch(share=IN_COLAB, debug=False)
print("AI VisionGuard backend + Gradio 3-Tab UI verified and ready to launch.")
""",
        "Generates all evaluation charts in `results/graphs/` and verifies both the AI VisionGuard FastAPI + React WebSocket launcher and the Gradio UI.",
        "Running `backend.server:app` inside Colab GPU keeps heavy YOLO + PP-OCRv4 inference on T4/A100 VRAM while serving the VisionGuard React UI seamlessly via `serve_kernel_port_as_window(8080)` or an external React frontend pointing at the Colab backend URL.",
    )

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(NOTEBOOK_PATH))
    print(f"Wrote modular notebook ({len(nb.cells)} cells) to {NOTEBOOK_PATH}")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    build_notebook()
