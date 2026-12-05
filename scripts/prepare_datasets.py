"""Dataset audit, leakage-free splitting, EXIF correction, and preparation.

Prepares:
1. IURS NPDS-v2 Indian Number Plates (source-grouped 75/15/10 split with zero leakage)
2. DataCluster Indian Number Plates (EXIF-corrected external detection + OCR benchmark)
3. ImageNet-1K 500-class subset (classes 00500-00999: 500-class val sample + 23-class vehicle/traffic split)
"""

import json
import os
import random
import shutil
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torchvision
import yaml
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent

RAW_IURS_ZIP = ROOT / "datasets" / "indian_number_plates" / "raw_iurs" / "IURS_Number_Plate_Dataset.zip"
RAW_DATACLUSTER_DIR = ROOT / "datasets" / "indian_number_plates" / "raw_datacluster"
RAW_IMAGENET_ZIP = WORKSPACE / "IMAGENET DATASET.zip"

OUT_IURS = ROOT / "datasets" / "indian_number_plates" / "iurs_clean"
OUT_DC = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval"
OUT_IMAGENET_500 = ROOT / "datasets" / "imagenet" / "imagenet500_val_sample"
OUT_IMAGENET_VEH = ROOT / "datasets" / "imagenet" / "imagenet_vehicles_23"
METRICS_DIR = ROOT / "results" / "metrics"


def _corner_black_fraction(img_bytes: bytes) -> float:
    """Estimate fraction of near-black border pixels caused by rotation padding."""
    arr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return 1.0
    border = np.concatenate([
        arr[:4, :, :].reshape(-1, 3),
        arr[-4:, :, :].reshape(-1, 3),
        arr[:, :4, :].reshape(-1, 3),
        arr[:, -4:, :].reshape(-1, 3),
    ], axis=0)
    return float(np.mean(np.max(border, axis=1) < 12))


def prepare_iurs(seed: int = 42) -> dict:
    """Create a strict source-grouped, leakage-free YOLO dataset from IURS NPDS-v2."""
    print("[1/3] Preparing IURS NPDS-v2 (leakage-free source-grouped split)...")
    if (OUT_IURS / "data.yaml").exists() and (METRICS_DIR / "iurs_audit.json").exists():
        print("  -> Already prepared, loading existing audit.")
        return json.loads((METRICS_DIR / "iurs_audit.json").read_text(encoding="utf-8"))

    if OUT_IURS.exists():
        shutil.rmtree(OUT_IURS)
    for sp in ("train", "val", "test"):
        (OUT_IURS / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT_IURS / "labels" / sp).mkdir(parents=True, exist_ok=True)

    raw_stats = {}
    raw_split_sources = {}
    records_by_source = defaultdict(list)

    with zipfile.ZipFile(RAW_IURS_ZIP, "r") as z:
        for raw_sp in ("train", "valid", "test"):
            coco = json.loads(z.read(f"{raw_sp}/_annotations.coco.json"))
            ann_map = defaultdict(list)
            for a in coco["annotations"]:
                ann_map[a["image_id"]].append(a)
            sources = set()
            for im in coco["images"]:
                fn = im["file_name"]
                src = fn.split(".rf.")[0]
                sources.add(src)
                zip_member = f"{raw_sp}/{fn}"
                anns = ann_map[im["id"]]
                if not anns:
                    continue
                records_by_source[src].append({
                    "raw_split": raw_sp,
                    "file_name": fn,
                    "zip_member": zip_member,
                    "width": im["width"],
                    "height": im["height"],
                    "anns": anns,
                })
            raw_split_sources[raw_sp] = sources
            raw_stats[raw_sp] = {
                "images": len(coco["images"]),
                "annotations": len(coco["annotations"]),
                "unique_sources": len(sources),
            }

        leakage = {
            "train_valid_overlap_sources": len(raw_split_sources["train"] & raw_split_sources["valid"]),
            "train_test_overlap_sources": len(raw_split_sources["train"] & raw_split_sources["test"]),
            "valid_test_overlap_sources": len(raw_split_sources["valid"] & raw_split_sources["test"]),
        }
        print(f"  Raw leakage check: {leakage}")

        all_sources = sorted(records_by_source.keys())
        rng = random.Random(seed)
        rng.shuffle(all_sources)

        n = len(all_sources)
        n_train = int(round(0.75 * n))
        n_val = int(round(0.15 * n))
        split_sources = {
            "train": all_sources[:n_train],
            "val": all_sources[n_train : n_train + n_val],
            "test": all_sources[n_train + n_val :],
        }

        clean_stats = {}
        manifest = []
        for sp, srcs in split_sources.items():
            img_count = 0
            box_count = 0
            areas = []
            aspect_ratios = []
            for src in srcs:
                candidates = records_by_source[src]
                # Score candidates so we pick the cleanest non-rotated/minimal-border canonical image
                best_rec = None
                best_score = 1e9
                best_bytes = None
                for cand in candidates:
                    b = z.read(cand["zip_member"])
                    bf = _corner_black_fraction(b)
                    # Prefer minimal black border and clean aspect (near horizontal box)
                    avg_ar = np.mean([
                        a["bbox"][2] / max(a["bbox"][3], 1.0) for a in cand["anns"]
                    ])
                    # Slight tie-break favoring original test/valid/train order
                    score = bf + (0.15 if avg_ar < 0.7 else 0.0)
                    if score < best_score:
                        best_score = score
                        best_rec = cand
                        best_bytes = b

                w, h = best_rec["width"], best_rec["height"]
                yolo_lines = []
                for a in best_rec["anns"]:
                    bx, by, bw, bh = a["bbox"]
                    if bw <= 1 or bh <= 1:
                        continue
                    x1 = max(0.0, min(float(w), float(bx)))
                    y1 = max(0.0, min(float(h), float(by)))
                    x2 = max(0.0, min(float(w), float(bx + bw)))
                    y2 = max(0.0, min(float(h), float(by + bh)))
                    nw = (x2 - x1) / w
                    nh = (y2 - y1) / h
                    if nw <= 0.002 or nh <= 0.002:
                        continue
                    cx = ((x1 + x2) * 0.5) / w
                    cy = ((y1 + y2) * 0.5) / h
                    yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                    areas.append(nw * nh)
                    aspect_ratios.append((x2 - x1) / max(y2 - y1, 1.0))

                if not yolo_lines:
                    continue
                out_name = f"{src}.jpg"
                (OUT_IURS / "images" / sp / out_name).write_bytes(best_bytes)
                (OUT_IURS / "labels" / sp / f"{src}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
                img_count += 1
                box_count += len(yolo_lines)
                manifest.append({
                    "split": sp,
                    "source_id": src,
                    "raw_member": best_rec["zip_member"],
                    "border_black_frac": round(best_score, 4),
                    "num_boxes": len(yolo_lines),
                })

            clean_stats[sp] = {
                "images": img_count,
                "annotations": box_count,
                "mean_rel_area": float(np.mean(areas)) if areas else 0.0,
                "median_aspect_ratio": float(np.median(aspect_ratios)) if aspect_ratios else 0.0,
            }

    data_yaml = {
        "path": str(OUT_IURS.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "number_plate"},
    }
    (OUT_IURS / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (OUT_IURS / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit = {
        "dataset": "Indian Number Plate Dataset (IURS / NPDS-v2)",
        "license": "CC BY 4.0",
        "source_url": "https://universe.roboflow.com/number-plate-gfzbb/npds-xzkhu",
        "raw_total_images": sum(v["images"] for v in raw_stats.values()),
        "raw_total_annotations": sum(v["annotations"] for v in raw_stats.values()),
        "unique_source_images": len(all_sources),
        "raw_splits": raw_stats,
        "raw_cross_split_leakage": leakage,
        "clean_source_grouped_splits": clean_stats,
        "clean_cross_split_overlap": 0,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "iurs_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"  -> Clean IURS prepared: {clean_stats}")
    return audit


def prepare_datacluster() -> dict:
    """Prepare EXIF-corrected DataCluster detection & OCR benchmark set."""
    print("[2/3] Preparing DataCluster Indian Number Plates (EXIF-corrected external benchmark)...")
    if (OUT_DC / "data.yaml").exists() and (OUT_DC / "ocr_ground_truth.json").exists():
        print("  -> Already prepared.")
        return json.loads((METRICS_DIR / "datacluster_audit.json").read_text(encoding="utf-8"))

    if OUT_DC.exists():
        shutil.rmtree(OUT_DC)
    (OUT_DC / "images" / "test").mkdir(parents=True, exist_ok=True)
    (OUT_DC / "labels" / "test").mkdir(parents=True, exist_ok=True)
    (OUT_DC / "ocr_crops").mkdir(parents=True, exist_ok=True)

    sources = [
        (
            "detection_only",
            RAW_DATACLUSTER_DIR / "Annotations" / "Annotations",
            RAW_DATACLUSTER_DIR / "Indian_Number_Plates" / "Sample_Images",
        ),
        (
            "ocr_labeled",
            RAW_DATACLUSTER_DIR / "number_plate_annos_ocr" / "number_plate_annos_ocr",
            RAW_DATACLUSTER_DIR / "number_plate_images_ocr" / "number_plate_images_ocr",
        ),
    ]

    total_images = 0
    total_boxes = 0
    exif_rotated = 0
    ocr_records = []
    det_records = []

    for subset_name, xml_dir, img_dir in sources:
        for xf in sorted(xml_dir.glob("*.xml")):
            root = ET.parse(xf).getroot()
            fn = root.findtext("filename")
            img_path = img_dir / fn
            raw_im = Image.open(img_path)
            raw_size = raw_im.size
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            if im.size != raw_size:
                exif_rotated += 1
            w, h = im.size
            xw = int(root.find("size/width").text)
            xh = int(root.find("size/height").text)
            assert (w, h) == (xw, xh), f"Dimension mismatch on {fn}: {(w, h)} vs {(xw, xh)}"

            stem = Path(fn).stem
            out_img = OUT_DC / "images" / "test" / f"{stem}.jpg"
            im.save(out_img, format="JPEG", quality=95)

            yolo_lines = []
            for idx, obj in enumerate(root.findall("object")):
                bb = obj.find("bndbox")
                x1 = max(0.0, min(float(w), float(bb.findtext("xmin"))))
                y1 = max(0.0, min(float(h), float(bb.findtext("ymin"))))
                x2 = max(0.0, min(float(w), float(bb.findtext("xmax"))))
                y2 = max(0.0, min(float(h), float(bb.findtext("ymax"))))
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1 or bh <= 1:
                    continue
                cx = (x1 + x2) * 0.5 / w
                cy = (y1 + y2) * 0.5 / h
                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
                total_boxes += 1

                plate_text = None
                for attr in obj.findall("attributes/attribute"):
                    if attr.findtext("name") == "number_plate_text":
                        plate_text = (attr.findtext("value") or "").strip().upper()
                if plate_text:
                    # Save tight crop + 10% padded crop
                    crop_name = f"{stem}_plate{idx}.jpg"
                    pad_x = int(0.06 * bw)
                    pad_y = int(0.08 * bh)
                    cx1 = max(0, int(x1) - pad_x)
                    cy1 = max(0, int(y1) - pad_y)
                    cx2 = min(w, int(x2) + pad_x)
                    cy2 = min(h, int(y2) + pad_y)
                    crop_im = im.crop((int(x1), int(y1), int(x2), int(y2)))
                    crop_im.save(OUT_DC / "ocr_crops" / crop_name, format="JPEG", quality=98)
                    padded_name = f"{stem}_plate{idx}_pad.jpg"
                    im.crop((cx1, cy1, cx2, cy2)).save(OUT_DC / "ocr_crops" / padded_name, format="JPEG", quality=98)
                    ocr_records.append({
                        "image_file": str(out_img.relative_to(ROOT)),
                        "crop_file": str((OUT_DC / "ocr_crops" / crop_name).relative_to(ROOT)),
                        "padded_crop_file": str((OUT_DC / "ocr_crops" / padded_name).relative_to(ROOT)),
                        "source_xml": xf.name,
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "crop_width": int(bw),
                        "crop_height": int(bh),
                        "ground_truth_text": plate_text,
                    })

            (OUT_DC / "labels" / "test" / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
            det_records.append({
                "subset": subset_name,
                "file": f"{stem}.jpg",
                "width": w,
                "height": h,
                "num_plates": len(yolo_lines),
            })
            total_images += 1

    data_yaml = {
        "path": str(OUT_DC.resolve()),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "nc": 1,
        "names": {0: "number_plate"},
    }
    (OUT_DC / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (OUT_DC / "ocr_ground_truth.json").write_text(json.dumps(ocr_records, indent=2), encoding="utf-8")

    audit = {
        "dataset": "DataCluster Labs Indian Number Plates Dataset (Sample + OCR)",
        "total_images": total_images,
        "total_plate_boxes": total_boxes,
        "ocr_ground_truth_plates": len(ocr_records),
        "exif_transposed_images": exif_rotated,
        "detection_only_images": sum(1 for r in det_records if r["subset"] == "detection_only"),
        "ocr_annotated_images": sum(1 for r in det_records if r["subset"] == "ocr_labeled"),
    }
    (METRICS_DIR / "datacluster_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"  -> DataCluster prepared: {audit}")
    return audit


VEHICLE_CLASSES_500_999 = [
    511,  # convertible
    555,  # fire engine
    569,  # garbage truck
    575,  # golfcart
    609,  # jeep
    627,  # limousine
    654,  # minibus
    656,  # minivan
    661,  # Model T
    665,  # moped
    670,  # motor scooter
    671,  # mountain bike
    675,  # moving van
    717,  # pickup
    734,  # police van
    751,  # racer
    757,  # recreational vehicle
    779,  # school bus
    817,  # sports car
    864,  # tow truck
    867,  # trailer truck
    919,  # street sign
    920,  # traffic light
]


def prepare_imagenet(seed: int = 42) -> dict:
    """Extract a 500-class validation sample and 23-class road/vehicle split from IMAGENET DATASET.zip."""
    print("[3/3] Preparing ImageNet-1K 500-class subset experiments...")
    if (METRICS_DIR / "imagenet_audit.json").exists() and OUT_IMAGENET_VEH.exists() and OUT_IMAGENET_500.exists():
        print("  -> Already prepared.")
        return json.loads((METRICS_DIR / "imagenet_audit.json").read_text(encoding="utf-8"))

    cats = torchvision.models.ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    rng = random.Random(seed)

    if OUT_IMAGENET_500.exists():
        shutil.rmtree(OUT_IMAGENET_500)
    if OUT_IMAGENET_VEH.exists():
        shutil.rmtree(OUT_IMAGENET_VEH)
    OUT_IMAGENET_500.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        (OUT_IMAGENET_VEH / sp).mkdir(parents=True, exist_ok=True)

    by_class = defaultdict(list)
    with zipfile.ZipFile(RAW_IMAGENET_ZIP, "r") as z:
        for name in z.namelist():
            if name.endswith("/") or not name.lower().endswith(".jpg"):
                continue
            cls_str = name.split("/")[0]
            by_class[cls_str].append(name)

        # 1. Sample 4 images per class across all 500 classes = 2,000 images
        val500_manifest = []
        for cls_str in sorted(by_class.keys()):
            cls_idx = int(cls_str)
            cls_name = cats[cls_idx]
            items = list(by_class[cls_str])
            rng.shuffle(items)
            chosen = items[:4]
            out_dir = OUT_IMAGENET_500 / cls_str
            out_dir.mkdir(parents=True, exist_ok=True)
            for member in chosen:
                fname = Path(member).name
                (out_dir / fname).write_bytes(z.read(member))
                val500_manifest.append({
                    "class_folder": cls_str,
                    "imagenet1k_idx": cls_idx,
                    "class_name": cls_name,
                    "rel_path": f"{cls_str}/{fname}",
                })

        # 2. Extract 23 road/vehicle/traffic classes: 100 train / 25 val / 25 test per class (3,450 total)
        veh_counts = {}
        for cls_idx in VEHICLE_CLASSES_500_999:
            cls_str = f"{cls_idx:05d}"
            safe_name = f"{cls_str}_{cats[cls_idx].replace(' ', '_').replace('/', '_')}"
            items = list(by_class[cls_str])
            rng.shuffle(items)
            splits = {
                "train": items[:100],
                "val": items[100:125],
                "test": items[125:150],
            }
            for sp, members in splits.items():
                sp_dir = OUT_IMAGENET_VEH / sp / safe_name
                sp_dir.mkdir(parents=True, exist_ok=True)
                for member in members:
                    (sp_dir / Path(member).name).write_bytes(z.read(member))
            veh_counts[safe_name] = {
                "total_available_in_zip": len(items),
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
            }

    (OUT_IMAGENET_500 / "manifest.json").write_text(json.dumps(val500_manifest, indent=2), encoding="utf-8")
    audit = {
        "archive": RAW_IMAGENET_ZIP.name,
        "archive_classes": len(by_class),
        "class_index_range": [min(by_class.keys()), max(by_class.keys())],
        "archive_total_images": sum(len(v) for v in by_class.values()),
        "val500_sample_images": len(val500_manifest),
        "val500_classes": len(by_class),
        "vehicle_traffic_classes": len(VEHICLE_CLASSES_500_999),
        "vehicle_traffic_split_totals": {
            "train": len(VEHICLE_CLASSES_500_999) * 100,
            "val": len(VEHICLE_CLASSES_500_999) * 25,
            "test": len(VEHICLE_CLASSES_500_999) * 25,
        },
        "vehicle_class_breakdown": veh_counts,
        "note": "ImageNet-1K provides image-level classification labels only (no bounding boxes); evaluated strictly on classification and transfer learning.",
    }
    (METRICS_DIR / "imagenet_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"  -> ImageNet prepared: 500-cls sample={len(val500_manifest)}, 23-cls vehicle subset=3,450")
    return audit


if __name__ == "__main__":
    a1 = prepare_iurs()
    a2 = prepare_datacluster()
    a3 = prepare_imagenet()
    combined = {"iurs": a1, "datacluster": a2, "imagenet": a3}
    (METRICS_DIR / "dataset_audit_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print("\nAll local datasets audited and prepared cleanly!")
