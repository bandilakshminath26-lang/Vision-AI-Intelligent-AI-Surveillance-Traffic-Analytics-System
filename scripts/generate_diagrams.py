"""Generate all 9 crisp vector-rendered architecture and workflow diagrams for documentation."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


ROOT = Path(__file__).resolve().parent.parent
DIAG_DIR = ROOT / "results" / "graphs" / "diagrams"


def _box(ax, x, y, w, h, title, sub="", fill="#EFF6FF", edge="#2563EB", title_size=9.5, sub_size=7.8):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.10,rounding_size=0.16",
        facecolor=fill, edgecolor=edge, linewidth=1.6,
    )
    ax.add_patch(rect)
    if sub:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontweight="bold", fontsize=title_size, color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=sub_size, color="#334155")
    else:
        ax.text(x + w / 2, y + h * 0.5, title, ha="center", va="center", fontweight="bold", fontsize=title_size, color="#0F172A")


def _arrow(ax, x1, y1, x2, y2, label="", color="#334155"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6))
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.14, label, ha="center", va="bottom", fontsize=7.5, color=color, fontweight="bold")


def diag_01_overall():
    fig, ax = plt.subplots(figsize=(14, 6.0))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    ax.text(7.0, 5.65, "1. Overall AI Vision System Architecture", ha="center", fontsize=13, fontweight="bold", color="#0F172A")

    _box(ax, 0.3, 3.8, 2.3, 1.3, "Input Media", "JPG/PNG/WebP\nMP4/AVI/MOV\nBrowser Live Cam", "#F1F5F9", "#475569")
    _box(ax, 3.0, 3.8, 2.3, 1.3, "EXIF & Frame Prep", "exif_transpose()\nRGB->BGR uint8", "#EFF6FF", "#2563EB")
    _box(ax, 5.7, 3.8, 2.5, 1.3, "General Detector", "COCO-80 YOLO11n\nBoxes + Scores", "#DBEAFE", "#1D4ED8")
    _box(ax, 8.6, 3.8, 2.5, 1.3, "MOT Tracker", "ByteTrack / BoT-SORT\nTrack IDs + Cache", "#ECFDF5", "#059669")
    _box(ax, 11.5, 3.8, 2.2, 1.3, "Vehicle Filter", "car, motorcycle,\nbus, truck", "#FEF3C7", "#D97706")

    _arrow(ax, 2.72, 4.45, 2.88, 4.45)
    _arrow(ax, 5.42, 4.45, 5.58, 4.45)
    _arrow(ax, 8.32, 4.45, 8.48, 4.45)
    _arrow(ax, 11.22, 4.45, 11.38, 4.45)
    _arrow(ax, 12.6, 3.68, 12.6, 2.72)

    _box(ax, 11.2, 1.3, 2.5, 1.3, "Plate Detector", "Custom YOLO best.pt\nVehicle ROI + Fallback", "#FEF3C7", "#D97706")
    _box(ax, 8.3, 1.3, 2.5, 1.3, "Plate Enhancement", "Lanczos + Deskew\nCLAHE + Unsharp", "#FFF7ED", "#EA580C")
    _box(ax, 5.4, 1.3, 2.5, 1.3, "PP-OCRv4 Engine", "Row-Sorted Text\nAnti-Hallucination", "#FDF2F8", "#DB2777")
    _box(ax, 2.6, 1.3, 2.4, 1.3, "Geometry + Vote", "Containment >= 0.65\nTrack Majority Vote", "#F5F3FF", "#7C3AED")
    _box(ax, 0.3, 1.3, 1.9, 1.3, "Outputs", "Annotated Frame\nMP4 / JSON / UI", "#DCFCE7", "#15803D")

    _arrow(ax, 11.08, 1.95, 10.92, 1.95)
    _arrow(ax, 8.18, 1.95, 8.02, 1.95)
    _arrow(ax, 5.28, 1.95, 5.12, 1.95)
    _arrow(ax, 2.48, 1.95, 2.32, 1.95)

    ax.text(7.0, 0.45, "Unified Orchestrator: src/pipeline.py (AIVisionPipeline)", ha="center", fontsize=9.5, color="#475569")
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_01_overall_system.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def diag_02_object_detection():
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.text(6.5, 3.85, "2. General 80-Class Object Detection Architecture (Model 1: YOLO11n)", ha="center", fontsize=12, fontweight="bold")

    _box(ax, 0.3, 1.3, 2.0, 1.5, "Input Image", "Letterbox 640x640\nNormalized [0, 1]", "#F1F5F9", "#475569")
    _box(ax, 2.7, 1.3, 2.5, 1.5, "CSPDarknet Backbone", "C3k2 + SPPF + C2PSA\nP3(80), P4(40), P5(20)", "#DBEAFE", "#1D4ED8")
    _box(ax, 5.6, 1.3, 2.3, 1.5, "PAN-FPN Neck", "Multi-Scale Top-Down\n& Bottom-Up Fusion", "#EFF6FF", "#2563EB")
    _box(ax, 8.3, 1.3, 2.2, 1.5, "Decoupled Head", "Anchor-Free DFL Box\n+ 80-Class Logits", "#ECFDF5", "#059669")
    _box(ax, 10.9, 1.3, 1.8, 1.5, "NMS Filter", "conf >= 0.25\nIoU <= 0.45", "#FEF3C7", "#D97706")

    for x1, x2 in [(2.42, 2.58), (5.32, 5.48), (8.02, 8.18), (10.62, 10.78)]:
        _arrow(ax, x1, 2.05, x2, 2.05)

    ax.text(6.5, 0.45, "COCO 2017 Pretrained 80 Classes -> Outputs DetectedObject(bbox_xyxy, class_id, class_name, confidence, is_vehicle)", ha="center", fontsize=9, color="#334155")
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_02_object_detection.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def diag_03_plate_detection():
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    ax.text(6.5, 4.45, "3. Custom Indian Number Plate Detection Training & Inference (Model 2)", ha="center", fontsize=12, fontweight="bold")

    # Training branch (top)
    _box(ax, 0.3, 2.6, 2.4, 1.3, "IURS NPDS-v2 (19,309)", "Group by Source V_P_I_*\n0% Cross-Split Leakage", "#FEF3C7", "#D97706")
    _box(ax, 3.2, 2.6, 2.4, 1.3, "Clean Splits (3,354)", "2,516 Train / 503 Val\n335 Untouched Test", "#FFF7ED", "#EA580C")
    _box(ax, 6.1, 2.6, 2.7, 1.3, "Transfer Learning", "COCO Pretrained Init\nHSV, Rotation, Mosaic", "#DBEAFE", "#2563EB")
    _box(ax, 9.3, 2.6, 3.3, 1.3, "Val-Selected Checkpoint", "Best by Val mAP@50-95\nmodels/number_plate/best.pt", "#DCFCE7", "#15803D")
    for x1, x2 in [(2.82, 3.08), (5.72, 5.98), (8.92, 9.18)]:
        _arrow(ax, x1, 3.25, x2, 3.25)

    # Inference branch (bottom)
    _box(ax, 0.3, 0.5, 2.7, 1.3, "Vehicle ROI Extraction", "Pad Vehicle Box +8%\n+ Full-Frame Fallback", "#F1F5F9", "#475569")
    _box(ax, 3.6, 0.5, 2.7, 1.3, "Custom Plate YOLO", "Single Class: number_plate\nMaps ROI -> Global Coords", "#FEF3C7", "#D97706")
    _box(ax, 6.9, 0.5, 2.6, 1.3, "IoU Deduplication", "Merge ROI + Full-Frame\nNMS IoU >= 0.45", "#F5F3FF", "#7C3AED")
    _box(ax, 10.1, 0.5, 2.5, 1.3, "Plate Cropping", "Pad +6% W, +8% H\nClamped Crop BGR", "#ECFDF5", "#059669")
    for x1, x2 in [(3.12, 3.48), (6.42, 6.78), (9.62, 9.98)]:
        _arrow(ax, x1, 1.15, x2, 1.15)
    _arrow(ax, 10.95, 2.48, 4.95, 1.92, "Loads best.pt")

    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_03_plate_detection.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def diag_04_ocr_workflow():
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.text(6.75, 4.25, "4. Number Plate Image Enhancement & PP-OCRv4 Recognition Workflow (Model 3)", ha="center", fontsize=12, fontweight="bold")

    _box(ax, 0.25, 1.8, 1.9, 1.5, "Plate Crop BGR", "Tight + Padded\nMin size check", "#F1F5F9", "#475569")
    _box(ax, 2.45, 1.8, 2.0, 1.5, "Lanczos Upscale", "If h < 112 px\nScale 1.5x - 4.0x", "#FFF7ED", "#EA580C")
    _box(ax, 4.75, 1.8, 2.1, 1.5, "Deskew + CLAHE", "Canny minAreaRect\nLAB CLAHE + Unsharp", "#FEF3C7", "#D97706")
    _box(ax, 7.15, 1.8, 2.1, 1.5, "PP-OCRv4 Engine", "DBNet Text Det\n+ SVTR/CRNN Rec\n+ Direct Rec Fallback", "#FDF2F8", "#DB2777")
    _box(ax, 9.55, 1.8, 2.0, 1.5, "Row-Sorted Merge", "Y-band Two-Line Fix\nStrip 'IND' & Noise", "#F5F3FF", "#7C3AED")
    _box(ax, 11.85, 1.8, 1.4, 1.5, "Guardrail", "Conf >= 0.45\nElse UNREADABLE", "#DCFCE7", "#15803D")

    for x1, x2 in [(2.25, 2.36), (4.55, 4.66), (6.95, 7.06), (9.35, 9.46), (11.65, 11.76)]:
        _arrow(ax, x1, 2.55, x2, 2.55)

    ax.text(6.75, 0.7, "Dual-Candidate Scoring: Evaluates both Enhanced & Plain-Upscaled crops, preferring valid Indian RTO syntax ^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$.", ha="center", fontsize=8.8, color="#334155")
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_04_ocr_workflow.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def diag_05_tracking_workflow():
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.text(6.5, 4.15, "5. Multi-Object Tracking & Track-Level Plate Cache Workflow (Model 4)", ha="center", fontsize=12, fontweight="bold")

    _box(ax, 0.3, 1.6, 2.1, 1.5, "Frame Detections", "All 80 COCO Boxes\nHigh & Low Score Bins", "#DBEAFE", "#2563EB")
    _box(ax, 2.8, 1.6, 2.5, 1.5, "Kalman + Hungarian", "ByteTrack 2-Stage IoU\n(or BoT-SORT + ReID)", "#ECFDF5", "#059669")
    _box(ax, 5.7, 1.6, 2.3, 1.5, "Persistent Track ID", "Maintains IDs across\nocclusion & motion", "#F0FDF4", "#15803D")
    _box(ax, 8.4, 1.6, 2.2, 1.5, "Geometry Linker", "Containment >= 0.65\nLower Bumper Check", "#F5F3FF", "#7C3AED")
    _box(ax, 11.0, 1.6, 1.7, 1.5, "Track OCR Cache", "Interval=8 frames\nConfidence Voting", "#FEF3C7", "#D97706")

    for x1, x2 in [(2.5, 2.7), (5.4, 5.6), (8.1, 8.3), (10.7, 10.9)]:
        _arrow(ax, x1, 2.35, x2, 2.35)

    ax.text(6.5, 0.65, "Locked tracks (conf >= 0.85 with accumulated votes >= 2.2) skip redundant per-frame OCR, cutting OCR calls while stabilizing plate text.", ha="center", fontsize=8.8, color="#334155")
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_05_tracking_workflow.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def diag_06_07_08_workflows():
    # 6. Image Inference Workflow
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.text(6.25, 3.25, "6. Complete Image Inference Workflow (src/image_processor.py)", ha="center", fontsize=12, fontweight="bold")
    steps = [
        ("Upload Image", "JPG/JPEG/PNG/WebP", "#F1F5F9", "#475569"),
        ("EXIF Transpose", "Correct Portrait Rot.", "#EFF6FF", "#2563EB"),
        ("YOLO11n + Plate", "Objects + Vehicle ROIs", "#DBEAFE", "#1D4ED8"),
        ("Enhance & OCR", "CLAHE + PP-OCRv4", "#FDF2F8", "#DB2777"),
        ("Annotate & Export", "Boxes + Inset + JSON", "#DCFCE7", "#15803D"),
    ]
    for i, (t, s, f, e) in enumerate(steps):
        x = 0.25 + i * 2.45
        _box(ax, x, 1.0, 2.15, 1.4, t, s, f, e)
        if i < len(steps) - 1:
            _arrow(ax, x + 2.22, 1.7, x + 2.38, 1.7)
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_06_image_workflow.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 7. Video Inference Workflow
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.text(6.25, 3.25, "7. Complete Video Inference Workflow (src/video_processor.py)", ha="center", fontsize=12, fontweight="bold")
    vsteps = [
        ("Upload Video", "MP4 / AVI / MOV", "#F1F5F9", "#475569"),
        ("VideoCapture Loop", "Reset Tracker + Stride", "#EFF6FF", "#2563EB"),
        ("Track + ROI Plate", "ByteTrack/BoT-SORT IDs", "#ECFDF5", "#059669"),
        ("Cached OCR Vote", "Skip Locked Vehicles", "#FEF3C7", "#D97706"),
        ("Export MP4 + Stats", "FPS, IDs, Download", "#DCFCE7", "#15803D"),
    ]
    for i, (t, s, f, e) in enumerate(vsteps):
        x = 0.25 + i * 2.45
        _box(ax, x, 1.0, 2.15, 1.4, t, s, f, e)
        if i < len(vsteps) - 1:
            _arrow(ax, x + 2.22, 1.7, x + 2.38, 1.7)
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_07_video_workflow.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 8. Live Camera Workflow
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.text(6.25, 3.25, "8. Google Colab Browser Live Camera Workflow (WebRTC / JS Bridge)", ha="center", fontsize=12, fontweight="bold")
    lsteps = [
        ("Browser Camera", "getUserMedia() Video", "#F1F5F9", "#475569"),
        ("Canvas / Base64", "eval_js / Gradio Stream", "#EFF6FF", "#2563EB"),
        ("Python Decode", "cv2.imdecode -> BGR", "#DBEAFE", "#1D4ED8"),
        ("Stream Pipeline", "Track=True + ANPR", "#FEF3C7", "#D97706"),
        ("Live Annotated UI", "Boxes + IDs + Plates", "#DCFCE7", "#15803D"),
    ]
    for i, (t, s, f, e) in enumerate(lsteps):
        x = 0.25 + i * 2.45
        _box(ax, x, 1.0, 2.15, 1.4, t, s, f, e)
        if i < len(lsteps) - 1:
            _arrow(ax, x + 2.22, 1.7, x + 2.38, 1.7)
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_08_live_camera_workflow.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def diag_09_module_dataflow():
    fig, ax = plt.subplots(figsize=(13.5, 6.7))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.7)
    ax.axis("off")
    ax.text(6.75, 6.40, "9. Data Flow Across Modular Python Source Files (AI-VISION-SYSTEM/src/)", ha="center", fontsize=12.5, fontweight="bold")

    _box(ax, 0.4, 4.1, 2.6, 1.2, "app.py / Colab Notebook", "Gradio 3-Tab UI &\nJS Camera Bridge", "#F1F5F9", "#475569")
    _box(ax, 3.8, 4.1, 2.8, 1.2, "image_processor.py", "EXIF Load, Annotate\nInset + JSON Export", "#EFF6FF", "#2563EB")
    _box(ax, 7.2, 4.1, 2.8, 1.2, "video_processor.py", "VideoCapture, Stride\nVideoWriter + Summary", "#EFF6FF", "#2563EB")
    _box(ax, 5.2, 2.3, 3.2, 1.25, "pipeline.py (AIVisionPipeline)", "process_frame() Orchestrator\nROI + Fallback + Cache", "#DBEAFE", "#1D4ED8")

    _box(ax, 0.4, 0.45, 2.8, 1.25, "object_detector.py", "YOLO11n 80-Class\nDetectedObject + Track", "#ECFDF5", "#059669")
    _box(ax, 3.7, 0.45, 2.8, 1.25, "object_tracker.py", "ByteTrack/BoT-SORT\nGeometry Link + Cache", "#F5F3FF", "#7C3AED")
    _box(ax, 7.0, 0.45, 2.8, 1.25, "plate_detector.py", "Custom IURS YOLO\nDetectedPlate + Crops", "#FEF3C7", "#D97706")
    _box(ax, 10.3, 0.45, 2.8, 1.25, "ocr_engine.py", "CLAHE + Deskew + PP-OCRv4\nOCRResult + CER Guard", "#FDF2F8", "#DB2777")

    _arrow(ax, 3.1, 4.7, 3.7, 4.7)
    ax.annotate("", xy=(8.6, 5.42), xytext=(1.7, 5.42), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.6, connectionstyle="arc3,rad=-0.14"))
    _arrow(ax, 5.2, 4.0, 6.2, 3.65)
    _arrow(ax, 8.6, 4.0, 7.4, 3.65)
    _arrow(ax, 5.6, 2.2, 1.8, 1.8)
    _arrow(ax, 6.3, 2.2, 5.1, 1.8)
    _arrow(ax, 7.3, 2.2, 8.4, 1.8)
    _arrow(ax, 8.0, 2.2, 11.7, 1.8)

    plt.tight_layout()
    plt.savefig(DIAG_DIR / "diag_09_module_dataflow.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    diag_01_overall()
    diag_02_object_detection()
    diag_03_plate_detection()
    diag_04_ocr_workflow()
    diag_05_tracking_workflow()
    diag_06_07_08_workflows()
    diag_09_module_dataflow()
    print("Generated all 9 architecture & workflow diagrams in", DIAG_DIR)


if __name__ == "__main__":
    main()
