"""AI-Powered Real-Time Object Detection, Tracking, and ANPR System."""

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

__all__ = [
    "DetectedObject",
    "ObjectDetector",
    "DetectedPlate",
    "PlateDetector",
    "NumberPlateOCR",
    "OCRResult",
    "ObjectTracker",
    "TrackPlateAssociation",
    "TrackPlateState",
    "ImageProcessor",
    "ImageAnnotationResult",
    "VideoProcessor",
    "VideoProcessingResult",
    "AIVisionPipeline",
    "FrameResult",
]
