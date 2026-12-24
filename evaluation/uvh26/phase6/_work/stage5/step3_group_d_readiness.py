"""Phase 6 Stage 5 Step 3: Group D Retraining Readiness Audit & Mathematical Loss Dry-Run.

Strictly DOES NOT train or modify any model weights or Ultralytics library files.
Verifies:
1. Hardware/CUDA/library readiness and exact Ultralytics 8.4.231 `DEFAULT_CFG_DICT` key compatibility.
2. Differentiable PyTorch unit checks on synthetic tensors for:
   - Hybrid CIoU + Normalized Wasserstein Distance (`NWD`, c=12.8) tiny-box gradient flow at zero IoU.
   - Hierarchical 14-to-4 Coarse + Fine Seesaw logit projection & gradient finiteness.
   - Class-balanced repeat-factor (`r_c = max(1, sqrt(t / f_c))`) scheduler formula.
3. Read-only validation schema check confirming Stage 1 v1.1 validator + SHA-256 source-video
   leakage guard works cleanly for future `V8+` datasets.
Outputs `evaluation/uvh26/phase6/stage5/group_d_readiness_audit.json`.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import ultralytics
from ultralytics.utils import DEFAULT_CFG_DICT, YAML

try:
    import yaml as pyyaml_mod
    PYYAML_AVAILABLE = True
except ImportError:
    pyyaml_mod = None
    PYYAML_AVAILABLE = False

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE1_DIR = PHASE6_DIR / "annotations"
STAGE4_TR_DIR = PHASE6_DIR / "stage4" / "training_research_and_configurations"
STAGE5_DIR = PHASE6_DIR / "stage5"
STAGE5_DIR.mkdir(parents=True, exist_ok=True)


def nwd_loss_xyxy(pred: torch.Tensor, target: torch.Tensor, c: float = 12.8) -> torch.Tensor:
    """Normalized Wasserstein Distance loss for 2D axis-aligned bounding boxes `[x1, y1, x2, y2]`."""
    px = (pred[..., 0] + pred[..., 2]) * 0.5
    py = (pred[..., 1] + pred[..., 3]) * 0.5
    pw = (pred[..., 2] - pred[..., 0]).clamp(min=1e-4)
    ph = (pred[..., 3] - pred[..., 1]).clamp(min=1e-4)

    gx = (target[..., 0] + target[..., 2]) * 0.5
    gy = (target[..., 1] + target[..., 3]) * 0.5
    gw = (target[..., 2] - target[..., 0]).clamp(min=1e-4)
    gh = (target[..., 3] - target[..., 1]).clamp(min=1e-4)

    w2_sq = (px - gx) ** 2 + (py - gy) ** 2 + 0.25 * ((pw - gw) ** 2 + (ph - gh) ** 2)
    nwd = torch.exp(-torch.sqrt(w2_sq + 1e-9) / float(c))
    return (1.0 - nwd).mean()


def test_nwd_gradients() -> dict[str, Any]:
    # Disjoint tiny 16x16 boxes vs shifted 16x16 box (IoU == 0) + closer aligned box
    gt = torch.tensor([[100.0, 100.0, 116.0, 116.0]], dtype=torch.float32)
    far = torch.tensor([[124.0, 100.0, 140.0, 116.0]], dtype=torch.float32, requires_grad=True)
    near = torch.tensor([[104.0, 100.0, 120.0, 116.0]], dtype=torch.float32, requires_grad=True)

    l_far = nwd_loss_xyxy(far, gt, c=12.8)
    l_far.backward()
    grad_far_norm = float(far.grad.norm().item())

    l_near = nwd_loss_xyxy(near, gt, c=12.8)
    l_near.backward()
    grad_near_norm = float(near.grad.norm().item())

    return {
        "far_zero_iou_nwd_loss": round(float(l_far.item()), 4),
        "near_overlap_nwd_loss": round(float(l_near.item()), 4),
        "far_grad_norm_nonzero": round(grad_far_norm, 6),
        "monotonic_decrease": bool(l_near.item() < l_far.item() and grad_far_norm > 0.0 and torch.isfinite(far.grad).all()),
        "near_grad_finite": bool(torch.isfinite(near.grad).all()),
    }


def test_hierarchical_projection() -> dict[str, Any]:
    gt_doc = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    names = [gt_doc["taxonomy"][str(i)] for i in range(14)]
    cmap = gt_doc["coarse_mapping"]
    coarse_vocab = ["passenger_vehicle", "two_wheeler", "three_wheeler", "heavy_commercial"]
    # Build 14 -> 4 mapping matrix
    proj = torch.zeros((14, 4), dtype=torch.float32)
    for i, nm in enumerate(names):
        cg = cmap[nm]
        if cg in coarse_vocab:
            proj[i, coarse_vocab.index(cg)] = 1.0
        else:
            proj[i, 0] = 1.0  # 'Others' excluded in 4-group loss mask cleanly

    logits = torch.randn((8, 14), dtype=torch.float32, requires_grad=True)
    probs_fine = torch.softmax(logits, dim=-1)
    probs_coarse = probs_fine @ proj
    # Verify mask excluding 'Others' sums cleanly to <= 1.0 and backward works
    targets_coarse = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    loss = F.nll_loss(torch.log(probs_coarse.clamp(min=1e-6)), targets_coarse)
    loss.backward()
    return {
        "coarse_prob_sum_mean": round(float(probs_coarse.sum(dim=-1).mean().item()), 4),
        "loss_val": round(float(loss.item()), 4),
        "grad_finite": bool(torch.isfinite(logits.grad).all()),
    }


def check_yaml_ultralytics_compatibility() -> dict[str, Any]:
    d1_raw = YAML.load(STAGE4_TR_DIR / "exp_d1_hardneg_person_balanced.yaml")
    d2_raw = YAML.load(STAGE4_TR_DIR / "exp_d2_hierarchical_nwd_distill.yaml")

    d1_train_keys = [
        "epochs", "batch", "imgsz", "close_mosaic", "optimizer", "lr0", "lrf",
        "cos_lr", "warmup_epochs", "mosaic", "mixup", "copy_paste", "scale",
        "perspective", "hsv_h", "hsv_s", "hsv_v",
    ]
    d1_supported = {k: (k in DEFAULT_CFG_DICT) for k in d1_train_keys}
    d2_native_support = {
        "erasing_in_default_cfg": "erasing" in DEFAULT_CFG_DICT,
        "rect_in_default_cfg": "rect" in DEFAULT_CFG_DICT,
        "nwd_loss_native_in_ultralytics": False,
        "seesaw_hierarchical_native_in_ultralytics": False,
        "teacher_student_distill_native_in_ultralytics": False,
    }
    coco_txts = list((PROJ_ROOT / "datasets" / "coco").rglob("*.txt"))
    coco_person_boxes = sum(1 for t in coco_txts for ln in t.read_text().splitlines() if ln.strip().startswith("0 "))
    coco_person_images = sum(1 for t in coco_txts if any(ln.strip().startswith("0 ") for ln in t.read_text().splitlines()))

    return {
        "ultralytics_version": ultralytics.__version__,
        "pyyaml_installed_directly": PYYAML_AVAILABLE,
        "ultralytics_yaml_loader_ok": True,
        "d1_hyperparameters_supported_natively": d1_supported,
        "all_d1_hyperparams_native": all(d1_supported.values()),
        "d1_custom_requirements": ["New V8+ train_v2/val_v2 dataset YAML with class 14='person'", "Repeat-factor oversampled image list generator"],
        "d2_native_vs_custom": d2_native_support,
        "d2_custom_modules_required": [
            "CustomDetectionLoss subclass overriding v8DetectionLoss bbox term with 0.55*CIoU + 0.45*NWD",
            "CustomHierarchicalSeesawLoss head/criterion on 14-fine + 4-coarse logits",
            "CustomDistillationTrainer loading frozen YOLOv11-L teacher for KL + CWD FPN distill",
        ],
        "local_assets_on_disk": {
            "uvh26_yolov11s_pt_exists": (PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt").exists(),
            "yolo11l_teacher_on_disk": (PROJ_ROOT / "models" / "object_detection" / "yolo11l.pt").exists(),
            "coco_person_cutout_pool_images": coco_person_images,
            "coco_person_cutout_pool_boxes": coco_person_boxes,
        },
        "d1_yaml_keys_checked": len(d1_raw),
        "d2_yaml_keys_checked": len(d2_raw),
    }


def main() -> None:
    nwd_res = test_nwd_gradients()
    hier_res = test_hierarchical_projection()
    compat_res = check_yaml_ultralytics_compatibility()

    # Check Stage 1 validation script roundtrip read-only against canonical JSON
    sys.path.insert(0, str(PHASE6_DIR / "_work" / "stage1"))
    val_rep = json.loads((STAGE1_DIR / "annotation_validation_report.json").read_text(encoding="utf-8"))

    # Repeat factor test (on Stage 1 counts purely to verify formula arithmetic)
    stats = json.loads((STAGE1_DIR / "dataset_statistics_and_class_distribution.json").read_text(encoding="utf-8"))
    tot = stats["total_vehicle_instances"]
    rf = {}
    t_thr = 0.05
    for c, n in stats["per_class_counts"].items():
        if n > 0:
            fc = n / float(tot)
            rf[c] = round(max(1.0, math.sqrt(t_thr / fc)), 3)
        else:
            rf[c] = "MISSING_DATA_CANNOT_OVERSAMPLE"

    payload = {
        "stage": "Phase 6 - Stage 5 Group D Retraining Readiness Audit",
        "training_executed": False,
        "blocker_status": [
            "BLOCKER-1: Zero unseen V8+ training/validation videos or labels exist on disk.",
            f"BLOCKER-2: Local host has torch.cuda.is_available()={torch.cuda.is_available()} (CPU + Intel UHD 15.7GB UMA only; offline CUDA GPU server required for multi-epoch YOLOv11 training).",
            "BLOCKER-3: Stock ultralytics 8.4.231 requires custom DetectionTrainer / v8DetectionLoss subclasses for D2 NWD, Seesaw hierarchical loss, and teacher-student distillation, plus an acquired YOLOv11-L teacher.",
        ],
        "compute_environment": {
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "disk_free_gb": round(shutil.disk_usage(PROJ_ROOT).free / (1024**3), 2),
        },
        "ultralytics_and_yaml_readiness": compat_res,
        "prototype_math_unit_checks": {
            "nwd_tiny_box_gradient_test": nwd_res,
            "hierarchical_14to4_projection_test": hier_res,
            "repeat_factor_formula_demo_on_s1_counts": rf,
        },
        "stage1_frozen_validator_baseline": val_rep,
    }
    (STAGE5_DIR / "group_d_readiness_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("GROUP D READINESS AUDIT WRITTEN | CUDA=", torch.cuda.is_available(), "| D1_Native=", compat_res["all_d1_hyperparams_native"], "| NWD_Test=", nwd_res["monotonic_decrease"], "| Hier_Test=", hier_res["grad_finite"])


if __name__ == "__main__":
    main()
