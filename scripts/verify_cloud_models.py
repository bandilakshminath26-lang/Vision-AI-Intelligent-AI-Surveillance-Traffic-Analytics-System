"""Verify VisionGuard model checkpoints (SHA-256) and enforce core mandatory model presence."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

UVH26_HF_URL = "https://huggingface.co/iisc-aim/UVH-26/resolve/main/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"

CORE_MANDATORY_MODELS = {
    "models/object_detection/yolo26n.pt": "9B09CC8BF347F0FC8A5F7657480587F25DB09B34BF33B0652110FB03A8AD4FEF",
    "models/object_detection/yolo26n_640_openvino_model/yolo26n.xml": "71CA8586C3C14DA217D26B6732BD2D57852325A497E4026271955E65ED1B71CB",
    "models/object_detection/yolo26n_640_openvino_model/yolo26n.bin": "88E7BD3CDFA8D1859C5A4DED9364CF520916ACEEC482266031B42D4F53657F37",
    "models/number_plate/best.pt": "5AF05BED92129D9A81FC75893C55618457C8D4C5C3FA35FB243D6517AD7456AE",
    "models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best.pt": "1363BB933F18DC5E5F18322F69870B85229CDEB79903905EAB6A4965B3FD7321",
    "models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best_416_openvino_model/best.xml": "7342A8C514A1A3445263B8FAC76AD3F11671713AB36264E44840DD92E18DDEEF",
}

OPTIONAL_ENHANCED_MODELS = {
    "models/object_detection/yolo26s.pt": "646F8BC3FE0A656803D95C294F7852321748CB29D13466A1AF8862E2DB384A1B",
    "models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt": "12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150",
    "models/object_detection/imagenet_vehicle23_mobilenetv3.pt": "EFAC65F947426DAE3E88C04B2B4343F4D9FFF43CEDACEE1F957F606C36EFC31D",
}

EXPECTED_MODELS = {**CORE_MANDATORY_MODELS, **OPTIONAL_ENHANCED_MODELS}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_all(download_uvh26: bool = False, strict_core: bool = True, root_dir: Optional[Path] = None) -> int:
    base = Path(root_dir) if root_dir is not None else ROOT
    uvh_rel = "models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"
    uvh_path = base / uvh_rel
    if download_uvh26 and not uvh_path.exists():
        uvh_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dl = uvh_path.with_suffix(".pt.tmp")
        print(f"Downloading UVH-26 checkpoint from {UVH26_HF_URL} ...")
        with urllib.request.urlopen(UVH26_HF_URL, timeout=120) as resp, tmp_dl.open("wb") as out:
            shutil.copyfileobj(resp, out)
        got = sha256_file(tmp_dl)
        if got != EXPECTED_MODELS[uvh_rel]:
            tmp_dl.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded UVH-26 SHA-256 mismatch: got {got}, expected {EXPECTED_MODELS[uvh_rel]}")
        tmp_dl.replace(uvh_path)

    targets = CORE_MANDATORY_MODELS if (strict_core and root_dir is not None) else EXPECTED_MODELS
    missing_or_bad = 0
    for rel, expected_sha in targets.items():
        p = base / rel
        if not p.exists():
            tag = "MISSING_REQUIRED" if rel in CORE_MANDATORY_MODELS else "MISSING_OPTIONAL"
            print(f"[{tag}] {rel}")
            if strict_core or rel in CORE_MANDATORY_MODELS or root_dir is None:
                missing_or_bad += 1
            continue
        got_sha = sha256_file(p)
        ok = got_sha == expected_sha
        status = "OK" if ok else "MISMATCH"
        print(f"[{status}] {rel} ({p.stat().st_size} bytes) sha256={got_sha}")
        if not ok:
            missing_or_bad += 1
    return 1 if missing_or_bad else 0


if __name__ == "__main__":
    from typing import Optional

    parser = argparse.ArgumentParser(description="Verify VisionGuard cloud/local model checkpoints")
    parser.add_argument("--download-uvh26", action="store_true", help="Fetch missing UVH-26 checkpoint from iisc-aim/UVH-26")
    parser.add_argument("--strict", action="store_true", help="Fail if any mandatory or optional checkpoint is missing")
    args = parser.parse_args()
    raise SystemExit(verify_all(download_uvh26=args.download_uvh26, strict_core=True))
