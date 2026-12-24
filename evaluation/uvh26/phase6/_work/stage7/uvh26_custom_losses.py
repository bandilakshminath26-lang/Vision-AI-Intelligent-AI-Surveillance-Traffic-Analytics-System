"""Isolated Group D Training Losses, Hierarchical Seesaw & CWD Distillation Modules (Phase 6 Stage 7).

Strictly isolated inside `evaluation/uvh26/phase6/_work/stage7/`.
Never modifies site-packages `ultralytics` or production `src/` / `models/`.
Implements:
1. `_NWDAwareBboxLoss`: Drop-in `BboxLoss` subclass computing `0.55 * CIoU + 0.45 * NWD(c=12.8)` in pixel space.
2. `HierarchicalCoarseSeesawLoss`: Maps 14/15 fine vehicle classes into 4 coarse super-groups + tail Seesaw scaling.
3. `TeacherStudentCWDKLDistillLoss`: Channel-Wise Spatial FPN Distillation + Temperature KL Logit Distillation.
4. `_UVH26GroupDCriterion`: Drop-in `v8DetectionLoss` subclass uniting NWD + Hierarchical Seesaw cleanly in Ultralytics 8.4.231.
5. Repeat-factor class balancer (`r_c = max(1.0, sqrt(t / f_c))`) and PyYAML-free dataset YAML serializer.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss

UVH26_FINE_CLASSES_14 = [
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "tempo-traveller",
    "bicycle",
    "Van",
    "Others",
]

# Maps UVH-26 14 vehicle classes (+ optional class 14 'person' -> 4) into 4 coarse groups:
# 0: passenger_vehicle, 1: two_wheeler, 2: three_wheeler, 3: heavy_commercial, (optional 4: person)
UVH26_COARSE_GROUP_MAP = {
    0: 0,  # Hatchback -> passenger
    1: 0,  # Sedan -> passenger
    2: 0,  # SUV -> passenger
    3: 0,  # MUV -> passenger
    4: 3,  # Bus -> heavy_commercial
    5: 3,  # Truck -> heavy_commercial
    6: 2,  # Three-wheeler -> three_wheeler
    7: 1,  # Two-wheeler -> two_wheeler
    8: 3,  # LCV -> heavy_commercial
    9: 3,  # Mini-bus -> heavy_commercial
    10: 3, # tempo-traveller -> heavy_commercial
    11: 1, # bicycle -> two_wheeler
    12: 0, # Van -> passenger
    13: 0, # Others (fallback mask excluded cleanly where needed)
}


def compute_nwd_xyxy(pred_px: torch.Tensor, gt_px: torch.Tensor, c: float = 12.8) -> torch.Tensor:
    """Compute Normalized Wasserstein Distance similarity in [0, 1] on pixel-scale `[x1, y1, x2, y2]` boxes."""
    px = (pred_px[..., 0] + pred_px[..., 2]) * 0.5
    py = (pred_px[..., 1] + pred_px[..., 3]) * 0.5
    pw = (pred_px[..., 2] - pred_px[..., 0]).clamp(min=1e-4)
    ph = (pred_px[..., 3] - pred_px[..., 1]).clamp(min=1e-4)

    gx = (gt_px[..., 0] + gt_px[..., 2]) * 0.5
    gy = (gt_px[..., 1] + gt_px[..., 3]) * 0.5
    gw = (gt_px[..., 2] - gt_px[..., 0]).clamp(min=1e-4)
    gh = (gt_px[..., 3] - gt_px[..., 1]).clamp(min=1e-4)

    w2_sq = (px - gx) ** 2 + (py - gy) ** 2 + 0.25 * ((pw - gw) ** 2 + (ph - gh) ** 2)
    return torch.exp(-torch.sqrt(w2_sq + 1e-9) / float(c))


class _NWDAwareBboxLoss(BboxLoss):
    """Ultralytics 8.4.231 BboxLoss subclass blending CIoU and small-object NWD loss."""

    def __init__(self, reg_max: int, ciou_weight: float = 0.55, nwd_weight: float = 0.45, nwd_c: float = 12.8):
        super().__init__(reg_max)
        self.ciou_weight = float(ciou_weight)
        self.nwd_weight = float(nwd_weight)
        self.nwd_c = float(nwd_c)
        self._last_target_scores: torch.Tensor | None = None

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._last_target_scores = target_scores.detach()
        loss_ciou, loss_dfl = super().forward(
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride,
        )
        fg_idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_idx].sum(-1, keepdim=True)
        # stride_tensor has shape (num_anchors, 1); fg_idx[1] indexes anchor dimension
        s_fg = stride[fg_idx[1]]
        nwd = compute_nwd_xyxy(pred_bboxes[fg_idx] * s_fg, target_bboxes[fg_idx] * s_fg, c=self.nwd_c).unsqueeze(-1)
        loss_nwd = ((1.0 - nwd) * weight).sum() / target_scores_sum
        return self.ciou_weight * loss_ciou + self.nwd_weight * loss_nwd, loss_dfl


class HierarchicalCoarseSeesawLoss(nn.Module):
    """Combines 14/15-fine classification with hierarchical coarse-group consistency & Seesaw weighting."""

    def __init__(self, nc: int = 15, coarse_weight: float = 0.25, p_mitigate: float = 0.8):
        super().__init__()
        self.nc = int(nc)
        self.coarse_weight = float(coarse_weight)
        self.p_mitigate = float(p_mitigate)
        n_coarse = 5 if nc >= 15 else 4
        proj = torch.zeros((self.nc, n_coarse), dtype=torch.float32)
        for cid in range(min(14, self.nc)):
            proj[cid, UVH26_COARSE_GROUP_MAP.get(cid, 0)] = 1.0
        if self.nc >= 15:
            proj[14, 4] = 1.0
        self.register_buffer("proj", proj)

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_scores: torch.Tensor,
        class_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # pred_logits, target_scores: (B, N, nc); cast to fp32 so CUDA AMP autocast never errors on BCE
        logits_f = pred_logits.float()
        targets_f = target_scores.float()
        proj_f = self.proj.float()
        prob_fine = torch.sigmoid(logits_f)
        # Coarse probability = clipped aggregate probability over super-group logits
        prob_coarse = torch.clamp(torch.matmul(prob_fine, proj_f), 1e-6, 1.0 - 1e-6)
        tgt_coarse = torch.clamp(torch.matmul(targets_f, proj_f), 0.0, 1.0)
        denom = max(1.0, float(targets_f.sum().item()))
        coarse_bce = F.binary_cross_entropy(prob_coarse, tgt_coarse, reduction="sum") / denom

        if class_counts is not None and len(class_counts) == self.nc:
            ratios = class_counts.float().clamp(min=1.0).unsqueeze(0).unsqueeze(0)
            max_cnt = float(class_counts.max().item())
            tail_boost = torch.pow(max_cnt / ratios, 0.25 * self.p_mitigate).clamp(max=2.5)
            weighted_bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none") * tail_boost
            fine_term = weighted_bce.sum() / denom
            return fine_term + self.coarse_weight * coarse_bce
        return coarse_bce


class TeacherStudentCWDKLDistillLoss(nn.Module):
    """Channel-Wise FPN Spatial Distillation + Softened Logit KL for YOLOv11-L -> YOLOv11-S."""

    def __init__(self, temp: float = 2.0, cwd_weight: float = 0.5, logit_weight: float = 0.5):
        super().__init__()
        self.temp = float(temp)
        self.cwd_weight = float(cwd_weight)
        self.logit_weight = float(logit_weight)

    def forward(
        self,
        student_feats: list[torch.Tensor],
        teacher_feats: list[torch.Tensor],
        student_logits: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cwd_total = pred_zero = sum(f.sum() * 0.0 for f in student_feats)
        for sf, tf in zip(student_feats, teacher_feats):
            if sf.shape[1] != tf.shape[1] or sf.shape[2:] != tf.shape[2:]:
                # Interpolate / slice cleanly if teacher channel width exceeds student during multi-scale FPN test
                c_min = min(sf.shape[1], tf.shape[1])
                sf_a = sf[:, :c_min]
                tf_a = F.interpolate(tf[:, :c_min], size=sf.shape[2:], mode="bilinear", align_corners=False) if sf.shape[2:] != tf.shape[2:] else tf[:, :c_min]
            else:
                sf_a, tf_a = sf, tf
            b, c, h, w = sf_a.shape
            s_flat = F.log_softmax((sf_a / self.temp).view(b, c, h * w), dim=-1)
            t_flat = F.softmax((tf_a.detach() / self.temp).view(b, c, h * w), dim=-1)
            cwd_total = cwd_total + F.kl_div(s_flat, t_flat, reduction="batchmean") * (self.temp ** 2)

        kl_logit = pred_zero
        if student_logits is not None and teacher_logits is not None:
            kl_logit = F.kl_div(
                F.log_softmax(student_logits / self.temp, dim=-1),
                F.softmax(teacher_logits.detach() / self.temp, dim=-1),
                reduction="batchmean",
            ) * (self.temp ** 2)
        return self.cwd_weight * cwd_total + self.logit_weight * kl_logit


class _UVH26GroupDCriterion(v8DetectionLoss):
    """Drop-in Ultralytics v8DetectionLoss using Hybrid CIoU+NWD box loss + optional Hierarchical Coarse term."""

    def __init__(
        self,
        model,
        ciou_weight: float = 0.55,
        nwd_weight: float = 0.45,
        nwd_c: float = 12.8,
        coarse_weight: float = 0.20,
        enable_hierarchical_coarse: bool = True,
        **kwargs,
    ):
        super().__init__(model, **kwargs)
        self.bbox_loss = _NWDAwareBboxLoss(
            self.reg_max,
            ciou_weight=ciou_weight,
            nwd_weight=nwd_weight,
            nwd_c=nwd_c,
        ).to(self.device)
        self.enable_hierarchical_coarse = bool(enable_hierarchical_coarse and self.nc >= 14)
        self.hier_loss = HierarchicalCoarseSeesawLoss(nc=self.nc, coarse_weight=coarse_weight).to(self.device)

    def get_assigned_targets_and_loss(self, preds: dict[str, Any], batch: dict[str, Any], **assign_kwargs) -> tuple:
        assigned, loss, loss_detach = super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
        tgt_scores = getattr(self.bbox_loss, "_last_target_scores", None)
        if self.enable_hierarchical_coarse and tgt_scores is not None:
            pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
            coarse_term = self.hier_loss(pred_scores, tgt_scores)
            loss[1] = loss[1] + coarse_term * 0.10
            loss_detach["cls_loss"] = loss[1].detach()
        return assigned, loss, loss_detach


def compute_repeat_factor_weights(class_counts: dict[str, int], t_thresh: float = 0.05) -> dict[str, float]:
    """Compute square-root class repeat factors (`r_c = max(1, sqrt(t / f_c))`) cleanly."""
    total = max(1, sum(max(0, int(v)) for v in class_counts.values()))
    factors: dict[str, float] = {}
    for cls_name, cnt in class_counts.items():
        if cnt <= 0:
            factors[cls_name] = 0.0
        else:
            f_c = float(cnt) / float(total)
            factors[cls_name] = round(max(1.0, math.sqrt(float(t_thresh) / f_c)), 4)
    return factors


def write_yaml_without_pyyaml(out_path: Path, data_dict: dict[str, Any]) -> Path:
    """Serialize simple dataset YAML deterministically even when standalone PyYAML is absent."""
    lines: list[str] = []
    for k, v in data_dict.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            for item in v:
                lines.append(f"  - {item}")
        elif isinstance(v, dict):
            lines.append(f"{k}:")
            for sk, sv in v.items():
                lines.append(f"  {sk}: {sv}")
        else:
            lines.append(f"{k}: {v}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
