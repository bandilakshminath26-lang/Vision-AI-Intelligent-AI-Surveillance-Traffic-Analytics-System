import hashlib
import json
import time
from pathlib import Path

import cv2
import openvino as ov

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
VIDEO_PATH = ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"
PHASE3_DIR = ROOT / "evaluation" / "uvh26" / "phase3"
CACHE_DIR = PHASE3_DIR / "cache"
WORK_DIR = ROOT / "evaluation" / "uvh26" / "_phase3_work"
FRAMES_DIR = WORK_DIR / "frames_bmp"
EXPECTED_F6_SHA256 = "12e2f2fa63c23381d98642a67d6321f6c046e1a02c627eb510774aa23a0ae496"


def main():
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    # Quick check that ov.Core subclassing works cleanly with CACHE_DIR
    _RealCore = ov.Core
    class _TestCachedCore(_RealCore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_property({"CACHE_DIR": str(CACHE_DIR)})

    c = _TestCachedCore()
    assert isinstance(c, _RealCore)
    print("Verified ov.Core subclass CACHE_DIR =", c.get_property("CACHE_DIR"))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {VIDEO_PATH}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS))
    prop_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = 6
    target_count = 300
    end_target = start_frame + target_count - 1

    t0 = time.perf_counter()
    extracted = []
    idx = 0
    f6_sha = None
    while True:
        ok, frame4k = cap.read()
        if not ok or frame4k is None:
            break
        if start_frame <= idx <= end_target:
            resized = cv2.resize(frame4k, (960, 540), interpolation=cv2.INTER_AREA)
            if idx == 6:
                f6_sha = hashlib.sha256(resized.tobytes()).hexdigest()
                if f6_sha != EXPECTED_F6_SHA256:
                    raise RuntimeError(f"Frame 6 hash mismatch: {f6_sha} != {EXPECTED_F6_SHA256}")
            out_path = FRAMES_DIR / f"frame_{idx:04d}.bmp"
            cv2.imwrite(str(out_path), resized)
            extracted.append(idx)
        idx += 1
        if idx > end_target:
            break
    cap.release()
    extract_s = round(time.perf_counter() - t0, 3)

    meta = {
        "video_path": str(VIDEO_PATH),
        "original_dimensions": f"{orig_w}x{orig_h}",
        "original_fps": orig_fps,
        "video_total_frames_header": prop_frame_count,
        "total_frames_decoded_or_reached": idx,
        "requested_frames_from_frame6": target_count,
        "actual_start_frame": extracted[0],
        "actual_end_frame": extracted[-1],
        "actual_frames_processed": len(extracted),
        "resize_method": "cv2.INTER_AREA",
        "resized_dimensions": "960x540",
        "frame6_raw_sha256": f6_sha,
        "frame6_sha256_verified": f6_sha == EXPECTED_F6_SHA256,
        "extraction_and_resize_seconds": extract_s,
        "frames_dir": str(FRAMES_DIR),
    }
    (WORK_DIR / "segment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
