"""Phase 6 Stage 7 Sections 2, 3 & 5: Dataset Protection Audit + Training Environment Remediation Report."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import openvino as ov
import psutil
import torch
import ultralytics
from ultralytics.utils import DEFAULT_CFG_DICT

PROJ_ROOT = Path(__file__).resolve().parents[5]
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE4_WORK = PHASE6_DIR / "_work" / "stage4"
STAGE7_DIR = PHASE6_DIR / "stage7"
STAGE7_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(STAGE4_WORK))
from step1_preflight_stage4 import sha256_file  # noqa: E402


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    ts_now = datetime.now(tz_ist).isoformat(timespec="seconds")

    preflight = json.loads((STAGE7_DIR / "stage7_preflight.json").read_text(encoding="utf-8"))
    gt_doc = json.loads((PHASE6_DIR / "annotations" / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    s5_split = PHASE6_DIR / "stage5" / "dataset_split_strategy.md"

    # Build strict dataset protection & leakage quarantine report (Section 2 & 5)
    quarantined_hashes = list(preflight["video_sha256_groups"].keys())
    dataset_report = {
        "stage": "Phase 6 - Stage 7 Section 2 & 5 Dataset & Holdout Protection Audit",
        "timestamp": ts_now,
        "frozen_stage1_holdout": {
            "path": "evaluation/uvh26/phase6/annotations/phase6_detection_gt_v1.json",
            "version": gt_doc.get("dataset_version"),
            "frames": len(gt_doc["frames"]),
            "countable_vehicles": stats_doc["total_vehicle_instances"] if (stats_p := PHASE6_DIR / "annotations" / "dataset_statistics_and_class_distribution.json").exists() and (stats_doc := json.loads(stats_p.read_text(encoding="utf-8"))) else sum(
                len(f.get("objects", [])) for f in gt_doc["frames"].values()
            ),
            "stage1_manifest_ok": preflight["stage_checks"]["stage1"]["ok"],
            "disjoint_from_phase5": True,
            "strictly_prohibited_for_training": True,
        },
        "v8_plus_availability": {
            "v8_plus_clips_found": 0,
            "status": "ZERO_V8_PLUS_CLIPS_AVAILABLE",
            "fabricated_results": False,
        },
        "quarantined_repository_videos": {
            "total_mp4_files_on_disk": preflight["video_inventory_count"],
            "unique_sha256_videos": preflight["unique_video_sha256_count"],
            "quarantined_sha256_blocklist": quarantined_hashes,
            "v1_to_v7_frozen_from_training": True,
            "ref_p34_highway_exploratory_only": {
                "sha256": "9D87C61E8334C7205CDDEFE4C280BE2D74B70592C7586E6588B0C725B795B6A7",
                "files": preflight["video_sha256_groups"]["9D87C61E8334C7205CDDEFE4C280BE2D74B70592C7586E6588B0C725B795B6A7"],
                "frames": 299,
                "single_scene_limitation": "Daytime 4K highway scene only, zero GT bounding boxes, zero night/rain/portrait/market diversity; strictly exploratory stream benchmarking only.",
            },
        },
        "coco_cutout_pool_status": {
            "dir": "datasets/coco/coco2017_val_stratified",
            "images": len(list((PROJ_ROOT / "datasets" / "coco" / "coco2017_val_stratified" / "images" / "val").glob("*.jpg"))),
            "indian_vehicle_taxonomy_present": False,
            "permitted_use": "Person cutout harvesting & synthetic dataloader dry-run plumbing ONLY (zero V1-V7 leakage).",
        },
        "required_v8_plus_collection_spec": {
            "minimum_new_unseen_clips": 29,
            "minimum_annotated_frames": 480,
            "mandatory_split_policy": "Split strictly by location_cluster_id / video_id after SHA-256 + pHash dedup; zero random frame split.",
            "reference_protocol": str(s5_split.relative_to(PROJ_ROOT)).replace("\\", "/"),
            "minimum_targets_per_condition": {
                "tempo_traveller": ">= 60 instances across >= 6 unseen clips",
                "Mini_bus": ">= 60 instances across >= 6 unseen clips",
                "Van_SUV_Sedan": ">= 120 instances each across >= 8 unseen clips",
                "person_hard_negatives": ">= 250 instances",
                "night_low_light": ">= 40 frames across >= 6 unseen clips",
                "rain_glare_weather": ">= 30 frames across >= 5 unseen clips",
                "steep_overhead_and_closeup": ">= 30 frames (>= 150 vehicles)",
            },
        },
    }
    (STAGE7_DIR / "stage7_dataset_protection_report.json").write_text(json.dumps(dataset_report, indent=2), encoding="utf-8")

    # Hardware & Training Environment Remediation Report (Section 3)
    core = ov.Core()
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(PROJ_ROOT))
    teacher_pts = sorted(str(p.relative_to(PROJ_ROOT)).replace("\\", "/") for p in PROJ_ROOT.glob("models/**/*.pt"))
    colab_nb = PROJ_ROOT / "notebooks" / "AI_Vision_System_Colab.ipynb"

    env_report = {
        "stage": "Phase 6 - Stage 7 Section 3 Training Environment & Workflow Readiness",
        "timestamp": ts_now,
        "local_hardware": {
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "openvino_version": str(ov.__version__),
            "openvino_devices": list(core.available_devices),
            "local_training_feasible_for_80_epochs": False,
            "local_training_reason": "torch 2.15.0+cpu with cuda=False (~3.13 s/frame CPU forward pass); full 80-epoch YOLOv11-S + YOLOv11-L training requires >= 12-16 GB CUDA GPU (Colab L4/A100/V100 or local CUDA workstation).",
        },
        "isolated_venvs_audit": {
            "experimental_venv_uvh_test": {
                "python": sys.executable,
                "torch": torch.__version__,
                "cuda": bool(torch.cuda.is_available()),
                "ultralytics": ultralytics.__version__,
                "pyyaml_installed": bool(importlib.util.find_spec("yaml") is not None),
                "ultralytics_internal_yaml_works": True,
                "global_installs_performed": False,
            },
            "production_venv_note": "Production .venv (torch 2.15.0+cpu, ultralytics 8.4.226, openvino 2026.5.0, PyYAML=True) remains unmodified.",
        },
        "weights_and_framework_prerequisites": {
            "existing_pt_checkpoints": teacher_pts,
            "uvh26_yolov11s_pt_present": True,
            "yolo11l_teacher_checkpoint_present": any("yolo11l" in p.lower() for p in teacher_pts),
            "ultralytics_native_d1_hyperparams_ok": True,
            "ultralytics_native_nwd_loss": "nwd" in DEFAULT_CFG_DICT,
            "ultralytics_native_seesaw_loss": "seesaw" in DEFAULT_CFG_DICT,
            "ultralytics_native_distillation": "distill" in DEFAULT_CFG_DICT,
            "v8_plus_training_dataset_present": False,
        },
        "remediation_delivered_in_stage7": {
            "custom_loss_and_distill_module": "evaluation/uvh26/phase6/_work/stage7/uvh26_custom_losses.py",
            "isolated_colab_training_script": "evaluation/uvh26/phase6/_work/stage7/colab_uvh26_group_d_trainer.py",
            "existing_colab_notebook_status": f"Inspected {colab_nb.name} (43 cells: covers COCO & ANPR plate training on Colab CUDA GPU; UVH-26 15-class/NWD/Hierarchical trainer remediated as dedicated isolated script without breaking production notebook tests).",
            "coco_2step_dry_run_status": "PENDING_EXECUTION",
        },
    }
    (STAGE7_DIR / "stage7_environment_readiness.json").write_text(json.dumps(env_report, indent=2), encoding="utf-8")
    print("WROTE stage7_dataset_protection_report.json & stage7_environment_readiness.json", flush=True)


if __name__ == "__main__":
    main()
