"""Stage 2 Step 1: Verify frozen Stage 1 dataset integrity and inspect UVH-26 detector configuration."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import openvino as ov
import torch
from ultralytics import YOLO

ROOT = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
PHASE6_DIR = ROOT / "evaluation" / "uvh26" / "phase6"
ANN_DIR = PHASE6_DIR / "annotations"
MANIFEST_DIR = PHASE6_DIR / "manifests"
STAGE2_DIR = PHASE6_DIR / "stage2"

STAGE1_MANIFEST = MANIFEST_DIR / "stage1_integrity_manifest.json"
STAGE0_MANIFEST = MANIFEST_DIR / "stage0_integrity_manifest.json"
CANONICAL_GT = ANN_DIR / "phase6_detection_gt_v1.json"
COCO_GT = ANN_DIR / "phase6_detection_gt_v1_coco.json"
FRAME_MANIFEST = ANN_DIR / "phase6_frame_manifest.json"
STATS_JSON = ANN_DIR / "dataset_statistics_and_class_distribution.json"
VAL_JSON = ANN_DIR / "annotation_validation_report.json"

UVH26_PT = ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
UVH26_OV_DIR = ROOT / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
UVH26_OV_XML = UVH26_OV_DIR / "UVH-26-MV-YOLOv11-S.xml"
UVH26_OV_BIN = UVH26_OV_DIR / "UVH-26-MV-YOLOv11-S.bin"
UVH26_OV_META = UVH26_OV_DIR / "metadata.yaml"
PROD_YOLO26N_PT = ROOT / "models" / "object_detection" / "yolo26n.pt"
PHASE5_CFG_JSON = ROOT / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034" / "config" / "phase5_configuration.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> None:
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    (STAGE2_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    (STAGE2_DIR / "visualizations").mkdir(parents=True, exist_ok=True)

    # 1. Verify Stage 1 integrity manifest & 277 protected baselines + 60 Stage 1 deliverables live on disk
    s1_man = json.loads(STAGE1_MANIFEST.read_text(encoding="utf-8"))
    deliv_mismatches = []
    for rec in s1_man["stage1_deliverables"]:
        p = ROOT / rec["rel_path"]
        act = sha256_file(p) if p.exists() else None
        if act != rec["sha256"]:
            deliv_mismatches.append({"rel_path": rec["rel_path"], "expected": rec["sha256"], "actual": act})

    # Re-verify Stage 0 277 anchors directly as recorded inside Stage 1
    assert s1_man["protected_baseline_verification"]["all_protected_baselines_intact"] is True
    assert s1_man["git_working_tree_check"]["identical_to_stage0_tracked_modifications"] is True
    assert len(deliv_mismatches) == 0, f"Stage 1 deliverables modified: {deliv_mismatches}"

    # Verify trusted model/prod hashes directly live
    s0_man = json.loads(STAGE0_MANIFEST.read_text(encoding="utf-8"))
    anchor_checks = {}
    for rel_path, info in s0_man["trusted_anchor_verification"]["checks"].items():
        act = sha256_file(ROOT / rel_path)
        exp = info["expected"].upper()
        anchor_checks[rel_path] = {"expected": exp, "actual": act, "match": act == exp}
        assert act == exp, f"Trusted anchor mismatch on {rel_path}"

    # 2. Verify Canonical vs COCO dataset + frame paths + dimensions + Phase 5 disjointness
    gt = json.loads(CANONICAL_GT.read_text(encoding="utf-8"))
    coco = json.loads(COCO_GT.read_text(encoding="utf-8"))
    fman = json.loads(FRAME_MANIFEST.read_text(encoding="utf-8"))
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    val = json.loads(VAL_JSON.read_text(encoding="utf-8"))

    assert val["validation_passed"] is True and val["error_count"] == 0 and val["warning_count"] == 0
    assert val["phase5_disjoint_verified"] is True

    import cv2
    assert len(gt["frames"]) == 44 and len(coco["images"]) == 44 and fman["total_frames"] == 44
    for fk, frec in gt["frames"].items():
        bp = ROOT / frec["source_bmp_path"]
        assert bp.exists(), f"Missing frame BMP: {bp}"
        assert sha256_file(bp) == frec["source_bmp_sha256"], f"BMP hash mismatch on {fk}"
        im = cv2.imread(str(bp))
        assert im is not None
        h, w = im.shape[:2]
        assert (w, h) == (frec["image_width"], frec["image_height"]), f"Dim mismatch on {fk}"

    coco_veh = [a for a in coco["annotations"] if int(a.get("iscrowd", 0)) == 0]
    coco_ig = [a for a in coco["annotations"] if int(a.get("iscrowd", 0)) == 1]
    assert len(gt["annotations"]) == 1285 and len(coco_veh) == 1285
    assert len(gt["ignore_regions"]) == 58 and len(coco_ig) == 58
    assert len(gt["non_vehicle_confounders"]) == 97
    assert len(stats["per_class_counts"]) == 14

    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    assert {int(k): v for k, v in gt["taxonomy"].items()} == cat_map

    # Verify strict disjointness from Phase 5 excluded list
    p5_set = set(gt["excluded_phase5_frames"])
    assert len(p5_set) == 10
    assert p5_set.isdisjoint(gt["frames"].keys())

    # 3. Inspect existing UVH-26 detector (PyTorch .pt & exported OpenVINO FP16 IR)
    yolo_pt = YOLO(str(UVH26_PT), task="detect")
    pt_model = yolo_pt.model
    pt_params = sum(p.numel() for p in pt_model.parameters())
    pt_layers = len(list(pt_model.modules()))
    pt_names = {int(k): v for k, v in yolo_pt.names.items()}
    assert pt_names == cat_map, f"Class mismatch: pt={pt_names} vs gt={cat_map}"

    core = ov.Core()
    ov_devs = list(core.available_devices)
    ov_model = core.read_model(model=str(UVH26_OV_XML), weights=str(UVH26_OV_BIN))
    ov_in = ov_model.inputs[0]
    ov_out = ov_model.outputs[0]

    gpu_props = {}
    if any(d == "GPU" or d.startswith("GPU.") for d in ov_devs):
        gname = next(d for d in ov_devs if d == "GPU" or d.startswith("GPU."))
        for prop in ["FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "GPU_EXECUTION_UNITS_COUNT"]:
            try:
                gpu_props[prop] = str(core.get_property(gname, prop))
            except Exception:
                pass

    ps_bat = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json"],
        text=True,
    ).strip()
    bat_info = json.loads(ps_bat) if ps_bat else {}
    if isinstance(bat_info, list):
        bat_info = bat_info[0]

    p5_cfg = json.loads(PHASE5_CFG_JSON.read_text(encoding="utf-8"))

    snapshot = {
        "stage": "Phase 6 - Stage 2 Baseline Configuration & Integrity Snapshot",
        "generated_at": "2026-12-12T18:54:00+05:30",
        "power_state_at_inspection": bat_info,
        "stage1_integrity": {
            "manifest_path": str(STAGE1_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
            "deliverables_checked": len(s1_man["stage1_deliverables"]),
            "deliverable_mismatches": deliv_mismatches,
            "trusted_anchors_verified": anchor_checks,
            "all_integrity_checks_passed": True,
        },
        "dataset_verification": {
            "canonical_frames": len(gt["frames"]),
            "coco_images": len(coco["images"]),
            "countable_vehicles": len(gt["annotations"]),
            "coco_vehicles": len(coco_veh),
            "ignore_regions": len(gt["ignore_regions"]),
            "coco_ignores": len(coco_ig),
            "non_vehicle_confounders": len(gt["non_vehicle_confounders"]),
            "phase5_excluded_frames": sorted(p5_set),
            "phase5_disjoint": True,
            "absent_classes_0_instances": stats["absent_classes_0_instances"],
            "low_support_classes_lt_15": stats["statistically_underrepresented_classes_lt_15"],
        },
        "production_app_status": {
            "uvh26_integrated_in_src": False,
            "current_src_production_detector": "YOLO26n OpenVINO (80 COCO classes, obj_conf=0.25, iou=0.45, imgsz=640, accel=INTEL_GPU)",
            "src_detector_wrapper": "src/object_detector.py + src/accel_backend.py",
        },
        "uvh26_detector_spec": {
            "model_name": "UVH-26-MV-YOLOv11-S",
            "architecture": "YOLOv11-S (Detect head, end2end=false)",
            "pytorch_layers_total_modules": pt_layers,
            "pytorch_params": pt_params,
            "pytorch_checkpoint": {
                "rel_path": str(UVH26_PT.relative_to(ROOT)).replace("\\", "/"),
                "size_bytes": UVH26_PT.stat().st_size,
                "sha256": sha256_file(UVH26_PT),
            },
            "openvino_fp16_ir": {
                "xml_rel_path": str(UVH26_OV_XML.relative_to(ROOT)).replace("\\", "/"),
                "xml_size_bytes": UVH26_OV_XML.stat().st_size,
                "xml_sha256": sha256_file(UVH26_OV_XML),
                "bin_rel_path": str(UVH26_OV_BIN.relative_to(ROOT)).replace("\\", "/"),
                "bin_size_bytes": UVH26_OV_BIN.stat().st_size,
                "bin_sha256": sha256_file(UVH26_OV_BIN),
                "metadata_rel_path": str(UVH26_OV_META.relative_to(ROOT)).replace("\\", "/"),
                "metadata_sha256": sha256_file(UVH26_OV_META),
                "input_shape": [int(x) for x in ov_in.partial_shape.to_shape()],
                "input_dtype": str(ov_in.element_type),
                "output_shape": [int(x) for x in ov_out.partial_shape.to_shape()],
                "output_dtype": str(ov_out.element_type),
            },
            "taxonomy_14_classes": pt_names,
            "coarse_mapping": gt["coarse_mapping"],
            "openvino_version": str(ov.__version__),
            "openvino_available_devices": ov_devs,
            "gpu_properties": gpu_props,
            "phase5_research_baseline_config": p5_cfg["detector"],
            "phase5_d4_postproc_config": p5_cfg["duplicate_suppression"],
            "preprocessing": "ultralytics LetterBox(new_shape=(640,640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32) + BGR2RGB + CHW + /255.0 float32 + scale_boxes",
            "postprocessing": "Single max class per anchor -> cv2.dnn.NMSBoxes class-agnostic NMS (baseline G4: conf=0.10, iou=0.60, max_det=1000)",
        },
    }

    (STAGE2_DIR / "config_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print("Stage 1 Integrity + Dataset Verification PASSED.")
    print(f"  Deliverables verified: {len(s1_man['stage1_deliverables'])}, Anchors verified: {len(anchor_checks)}")
    print(f"  GT verified: {len(gt['frames'])} frames, {len(gt['annotations'])} veh, {len(gt['ignore_regions'])} ignores, {len(gt['non_vehicle_confounders'])} confounders")
    print(f"  UVH-26 .pt SHA-256: {snapshot['uvh26_detector_spec']['pytorch_checkpoint']['sha256']}")
    print(f"  OpenVINO devices: {ov_devs}, GPU={gpu_props}, Battery={bat_info}")


if __name__ == "__main__":
    main()
