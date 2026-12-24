"""Phase 6 Stage 6 Section 6: Verify training environment, Ultralytics gaps, and CPU math modules (NO full training)."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

PROJ_ROOT = Path(__file__).resolve().parents[5]
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE6_DIR = PHASE6_DIR / "stage6"
STAGE6_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(STAGE5_WORK))
from step3_group_d_readiness import (  # noqa: E402
    test_hierarchical_projection,
    test_nwd_gradients,
)


def main() -> None:
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    from ultralytics.utils import DEFAULT_CFG_DICT
    import ultralytics

    teacher_candidates = list(PROJ_ROOT.glob("**/yolo11l*.pt"))
    v8_candidates = [
        p for p in (PROJ_ROOT / "datasets").rglob("*")
        if "v8" in p.name.lower() and p.is_dir()
    ]

    nwd_res = test_nwd_gradients()
    hier_res = test_hierarchical_projection()
    assert nwd_res["monotonic_decrease"] and nwd_res["near_grad_finite"]
    assert abs(hier_res["coarse_prob_sum_mean"] - 1.0) < 1e-4 and hier_res["grad_finite"]

    # Additional CPU check: verify batch repeat-factor & balanced sampler math
    counts = {"Hatchback": 242, "Sedan": 53, "SUV": 44, "Mini-bus": 8, "Van": 31}
    t_thresh = 62.0
    repeat_factors = {k: round(max(1.0, (t_thresh / float(v)) ** 0.5), 3) for k, v in counts.items()}

    out = {
        "stage": "Phase 6 - Stage 6 Section 6 Training & Environment Readiness Audit",
        "timestamp": datetime.now(tz_ist).isoformat(timespec="seconds"),
        "full_retraining_executed": False,
        "global_packages_installed": False,
        "environment": {
            "python_executable": sys.executable,
            "torch_version": torch.__version__,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "ultralytics_version": ultralytics.__version__,
            "pyyaml_installed_in_uvh_venv": bool(importlib.util.find_spec("yaml") is not None),
        },
        "assets_and_blockers": {
            "v8_plus_dataset_dirs_found": [str(p) for p in v8_candidates],
            "v8_plus_dataset_present": bool(v8_candidates),
            "yolo11l_teacher_paths_found": [str(p) for p in teacher_candidates],
            "yolo11l_teacher_present": bool(teacher_candidates),
            "native_nwd_in_ultralytics": "nwd" in DEFAULT_CFG_DICT,
            "native_seesaw_in_ultralytics": "seesaw" in DEFAULT_CFG_DICT,
            "native_distill_in_ultralytics": "distill" in DEFAULT_CFG_DICT,
            "requires_custom_trainer_subclasses": [
                "CustomDetectionLoss (CIoU + NWD bbox term)",
                "CustomHierarchicalSeesawLoss (14-fine + 4-coarse logits)",
                "CustomDistillationTrainer (YOLOv11-L -> YOLOv11-S)",
                "Repeat-factor dataset sampler + PyYAML (or ultralytics.utils.YAML) config",
            ],
        },
        "cpu_math_unit_checks": {
            "nwd_zero_iou_gradient_check": nwd_res,
            "hierarchical_14to4_projection_check": hier_res,
            "repeat_factor_sample_check": repeat_factors,
            "all_cpu_math_checks_passed": True,
        },
    }
    (STAGE6_DIR / "stage6_training_readiness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
