"""Unit and integration verification tests for AI-VISION-SYSTEM modules."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import nbformat
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.image_processor import ImageProcessor  # noqa: E402
from src.object_detector import DetectedObject, load_image_bgr  # noqa: E402
from src.object_tracker import TrackPlateState, associate_plate_to_vehicle, compute_iou  # noqa: E402
from src.ocr_engine import NumberPlateOCR, compute_cer, levenshtein_distance  # noqa: E402
from src.video_processor import VideoProcessor  # noqa: E402


def test_levenshtein_and_cer():
    assert levenshtein_distance("KL35H5834", "KL35H5834") == 0
    assert compute_cer("WB42AX7446", "WBZ2AX7446") == 0.1
    assert compute_cer("", "") == 0.0
    assert compute_cer("ABC", "") == 1.0


def test_geometry_vehicle_plate_association():
    car = DetectedObject((100, 100, 500, 450), class_id=2, class_name="car", confidence=0.92, is_vehicle=True, track_id=7)
    # Plate cleanly inside lower bumper of car
    assoc_ok = associate_plate_to_vehicle((240, 340, 360, 390), [(0, car)], min_containment=0.65)
    assert assoc_ok is not None
    assert assoc_ok.vehicle_track_id == 7
    assert assoc_ok.containment_ratio >= 0.99

    # Disjoint plate outside vehicle box must NOT be forced onto the vehicle
    assoc_bad = associate_plate_to_vehicle((600, 340, 720, 390), [(0, car)], min_containment=0.65)
    assert assoc_bad is None


def test_track_plate_cache_and_majority_vote():
    st = TrackPlateState(track_id=1, vehicle_class="car")
    assert st.should_run_ocr(0, ocr_interval=8) is True
    st.update("KL35H5834", 0.92, 0, (10, 10, 80, 30))
    st.update("KL35H5834", 0.94, 4, (10, 10, 80, 30))
    st.update("KL35H5834", 0.95, 8, (10, 10, 80, 30))
    assert st.best_text == "KL35H5834"
    assert st.locked is True
    assert st.should_run_ocr(12, ocr_interval=8) is False

    # Uncertain partial reads must NEVER lock or promote to Confirmed
    unc = TrackPlateState(track_id=2, vehicle_class="car")
    for f in (0, 2, 4, 6):
        unc.update("KL35", 0.99, f, (10, 10, 80, 30), recognition_status="Uncertain")
    assert unc.best_status == "Uncertain"
    assert unc.locked is False


def test_exif_transpose_image_loader(tmp_path: Path):
    # Create an image with EXIF Orientation=6 (90 deg CW rotated in viewer)
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    pil_im = Image.fromarray(arr)
    exif = pil_im.getexif()
    exif[274] = 6
    out_p = tmp_path / "rotated.jpg"
    pil_im.save(out_p, exif=exif)
    bgr = load_image_bgr(out_p)
    assert bgr.shape[:2] == (200, 100)  # Transposed upright height=200, width=100


def test_extension_validators(tmp_path: Path):
    bad_img = tmp_path / "doc.txt"
    bad_img.write_text("hi")
    try:
        ImageProcessor.validate_image_path(bad_img)
        raise AssertionError("Should reject .txt")
    except ValueError:
        pass

    bad_vid = tmp_path / "clip.mkv"
    bad_vid.write_bytes(b"00")
    try:
        VideoProcessor.validate_video_path(bad_vid)
        raise AssertionError("Should reject .mkv")
    except ValueError:
        pass


def test_colab_notebook_structure():
    nb_path = ROOT / "notebooks" / "AI_Vision_System_Colab.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(str(nb_path), as_version=4)
    assert len(nb.cells) >= 40
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) == 14
    for c in code_cells:
        cleaned = re.sub(r"^(\s*)!", r"\1pass  # ", c.source, flags=re.MULTILINE)
        compile(cleaned, "<nb_cell>", "exec")


if __name__ == "__main__":
    import tempfile

    tests_no_arg = [
        ("test_levenshtein_and_cer", test_levenshtein_and_cer),
        ("test_geometry_vehicle_plate_association", test_geometry_vehicle_plate_association),
        ("test_track_plate_cache_and_majority_vote", test_track_plate_cache_and_majority_vote),
        ("test_colab_notebook_structure", test_colab_notebook_structure),
    ]
    for name, fn in tests_no_arg:
        fn()
        print(f"[PASS] {name}")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in [
            ("test_exif_transpose_image_loader", test_exif_transpose_image_loader),
            ("test_extension_validators", test_extension_validators),
        ]:
            fn(tmp)
            print(f"[PASS] {name}")

    print("ALL 6 UNIT & NOTEBOOK TESTS PASSED!")
