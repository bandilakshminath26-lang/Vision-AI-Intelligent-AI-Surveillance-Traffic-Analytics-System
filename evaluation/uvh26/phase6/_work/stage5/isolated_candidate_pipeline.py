"""Isolated Experimental Reference Pipeline: EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER + EXP-E3.

Strictly isolated inside `evaluation/uvh26/phase6/_work/stage5/`.
Zero edits or runtime dependencies on `src/`, `backend/`, or production `models/`.
Implements:
1. Dual-Aspect static OpenVINO FP16 inference (`544x960` landscape, `960x544` portrait) on Intel GPU.0 / AUTO.
2. Exact scale_boxes coordinate recovery + border sliver rejection (preserving truncated edge vehicles).
3. Controlled D4Fix intra-group & same-class duplicate suppression (shielding Small VRUs).
4. Causal ByteTrack E3 (`conf^2 * sqrt(area)` + soft Top-2 temporal class smoothing, coasting disabled).
5. Strict output separation between `raw_detections` and `tracked_detections`, plus idempotent `.close()`.
"""
from __future__ import annotations

import gc
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker, STrack, parse_bboxes
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH
from ultralytics.utils.ops import scale_boxes

FOUR_WHEELERS = {"Hatchback", "Sedan", "SUV", "MUV", "Van"}
HEAVY_COMMERCIAL = {"Bus", "Truck", "LCV", "tempo-traveller", "Mini-bus"}
SMALL_VRU = {"Two-wheeler", "bicycle"}
_FOUR_W_CIDS = np.zeros(14, dtype=bool)
_FOUR_W_CIDS[[0, 1, 2, 3, 12]] = True
_HEAVY_C_CIDS = np.zeros(14, dtype=bool)
_HEAVY_C_CIDS[[4, 5, 8, 9, 10]] = True
_SMALL_VRU_CIDS = np.zeros(14, dtype=bool)
_SMALL_VRU_CIDS[[7, 11]] = True


class _FastKalmanFilterXYAH(KalmanFilterXYAH):
    """KalmanFilterXYAH eliminating diagonal allocation & multi_dot Python dispatch overhead."""

    def project(self, mean: np.ndarray, covariance: np.ndarray, confidence: float | None = None):
        s_pos = self._std_weight_position * mean[3]
        s_pos2 = s_pos * s_pos
        cov_out = covariance[:4, :4].copy()
        if confidence is not None:
            scale = max(1.0 - float(confidence), 0.05)
            d0 = s_pos2 * scale
            cov_out[0, 0] += d0
            cov_out[1, 1] += d0
            cov_out[2, 2] += 0.01 * scale
            cov_out[3, 3] += d0
        else:
            cov_out[0, 0] += s_pos2
            cov_out[1, 1] += s_pos2
            cov_out[2, 2] += 0.01
            cov_out[3, 3] += s_pos2
        return mean[:4].copy(), cov_out

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray, confidence: float | None = None):
        projected_mean, projected_cov = self.project(mean, covariance, confidence)
        kalman_gain = np.linalg.solve(projected_cov, covariance[:, :4].T).T
        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.dot(np.dot(kalman_gain, projected_cov), kalman_gain.T)
        return new_mean, new_covariance


class _FastSTrack(STrack):
    """STrack with cached mean->xyxy view invalidated solely on Kalman state mutations."""

    def __init__(self, tlwh, score, cls):
        super().__init__(tlwh, score, cls)
        self._tlwh_cached: np.ndarray | None = None
        self._xyxy_cached: np.ndarray | None = None

    def _invalidate_cache(self) -> None:
        self._tlwh_cached = None
        self._xyxy_cached = None

    def predict(self):
        self._invalidate_cache()
        super().predict()

    def activate(self, kalman_filter, frame_id):
        self._invalidate_cache()
        super().activate(kalman_filter, frame_id)

    def re_activate(self, new_track, frame_id, new_id=False):
        self._invalidate_cache()
        super().re_activate(new_track, frame_id, new_id=new_id)

    def update(self, new_track, frame_id):
        self._invalidate_cache()
        super().update(new_track, frame_id)

    @property
    def tlwh(self) -> np.ndarray:
        if self.mean is None:
            return self._tlwh.copy()
        if self._tlwh_cached is None:
            ret = self.mean[:4].copy()
            ret[2] *= ret[3]
            ret[:2] -= ret[2:] / 2
            self._tlwh_cached = ret
        return self._tlwh_cached.copy()

    @property
    def xyxy(self) -> np.ndarray:
        if self.mean is not None:
            if self._xyxy_cached is None:
                if self._tlwh_cached is None:
                    tl = self.mean[:4].copy()
                    tl[2] *= tl[3]
                    tl[:2] -= tl[2:] / 2
                    self._tlwh_cached = tl
                else:
                    tl = self._tlwh_cached
                xy = tl.copy()
                xy[2:] += xy[:2]
                self._xyxy_cached = xy
            return self._xyxy_cached.copy()
        ret = self._tlwh.copy()
        ret[2:] += ret[:2]
        return ret


class _FastBYTETracker(BYTETracker):
    """BYTETracker subclass using _FastKalmanFilterXYAH + _FastSTrack without altering tracker math."""

    def __init__(self, args) -> None:
        super().__init__(args)
        self.kalman_filter = _FastKalmanFilterXYAH()

    def init_track(self, results, img: np.ndarray | None = None) -> list[STrack]:
        if len(results) == 0:
            return []
        bboxes = parse_bboxes(results)
        return [_FastSTrack(xywh, s, c) for (xywh, s, c) in zip(bboxes, results.conf, results.cls)]

    def multi_predict(self, tracks) -> None:
        for st in tracks:
            if hasattr(st, "_invalidate_cache"):
                st._invalidate_cache()
        super().multi_predict(tracks)


class _FastTrackBoxes:
    """Zero-torch NumPy detection view matching BYTETracker.update() contract."""

    __slots__ = ("xyxy", "xywh", "conf", "cls")

    def __init__(self, xyxy: np.ndarray, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_FastTrackBoxes":
        return _FastTrackBoxes(self.xyxy[mask], self.xywh[mask], self.conf[mask], self.cls[mask])


def _d4fix_keep_mask_np(xyxy: np.ndarray, is_4w: np.ndarray, is_hc: np.ndarray, is_vru: np.ndarray, cls_ids: np.ndarray) -> np.ndarray:
    """Vectorized NxN D4Fix overlap matrix with exact sequential greedy acceptance order."""
    n = len(xyxy)
    if n <= 1:
        return np.ones(n, dtype=bool)
    boxes = xyxy.astype(np.float64, copy=False)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(1e-6, (x2 - x1) * (y2 - y1))

    ix1 = np.maximum(x1[:, None], x1[None, :])
    iy1 = np.maximum(y1[:, None], y1[None, :])
    ix2 = np.minimum(x2[:, None], x2[None, :])
    iy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    iou = inter / (areas[:, None] + areas[None, :] - inter + 1e-9)
    ios = inter / np.minimum(areas[:, None], areas[None, :])

    same_cls = (cls_ids[:, None] == cls_ids[None, :])
    any_vru = is_vru[:, None] | is_vru[None, :]
    both_4w = is_4w[:, None] & is_4w[None, :]
    both_hc = is_hc[:, None] & is_hc[None, :]

    cross_vru_skip = (~same_cls) & any_vru
    drop_same = same_cls & ((iou >= 0.50) | ((ios >= 0.82) & (iou >= 0.42)))
    drop_group = (~same_cls) & (both_4w | both_hc) & ((iou >= 0.52) | ((ios >= 0.82) & (iou >= 0.40)))
    drop_other = (~same_cls) & (~both_4w) & (~both_hc) & (iou >= 0.65)
    conflict = (~cross_vru_skip) & (drop_same | drop_group | drop_other)

    keep = np.zeros(n, dtype=bool)
    kept_idxs: list[int] = []
    for i in range(n):
        if not kept_idxs:
            keep[i] = True
            kept_idxs.append(i)
        else:
            # Fast pure-C check against already kept rows
            if not np.any(conflict[kept_idxs, i]):
                keep[i] = True
                kept_idxs.append(i)
    return keep


def box_pair_metrics(a: list[float], b: list[float]) -> tuple[float, float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (aa + ba - inter + 1e-9)
    ios = inter / min(aa, ba)
    ar = min(aa, ba) / max(aa, ba)
    return iou, ios, ar


def letterbox_hw(img: np.ndarray, target_hw: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Static rectangular LetterBox preserving aspect ratio and padding symmetrically to target (H, W)."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    oh, ow = img.shape[:2]
    r = min(th / oh, tw / ow)
    nw, nh = int(round(ow * r)), int(round(oh * r))
    dw, dh = (tw - nw) / 2.0, (th - nh) / 2.0
    if (ow, oh) != (nw, nh):
        img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        img_r = img
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img_r, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    assert padded.shape[:2] == (th, tw), f"Got {padded.shape[:2]} != {(th, tw)}"
    blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(blob[None, ...]), (oh, ow)


def apply_sliver_filter(
    dets: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> list[dict[str, Any]]:
    """Reject impossible ultra-thin / tiny border slivers while keeping valid truncated edge vehicles."""
    if not dets:
        return dets
    xyxy = np.asarray([d["bbox_xyxy"] for d in dets], dtype=np.float64)
    bw = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0])
    bh = np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
    min_s = np.minimum(bw, bh)
    max_s = np.maximum(bw, bh)
    aspect = max_s / np.maximum(1e-6, min_s)
    touches_edge = (xyxy[:, 0] <= 1.5) | (xyxy[:, 1] <= 1.5) | (xyxy[:, 2] >= img_w - 1.5) | (xyxy[:, 3] >= img_h - 1.5)
    drop = touches_edge & ((min_s < 6.0) | (aspect > 8.5))
    if not np.any(drop):
        return dets
    return [d for d, dr in zip(dets, drop) if not dr]


def apply_d4fix_suppression(dets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Controlled vectorized same-class and intra-group duplicate filter with Small-VRU protection."""
    n = len(dets)
    if n == 0:
        return []
    xyxy = np.asarray([d["bbox_xyxy"] for d in dets], dtype=np.float64)
    names = [d["class_name"] for d in dets]
    uniq_names: dict[str, int] = {}
    cls_ids = np.empty(n, dtype=np.int32)
    is_4w = np.empty(n, dtype=bool)
    is_hc = np.empty(n, dtype=bool)
    is_vru = np.empty(n, dtype=bool)
    for i, nm in enumerate(names):
        cid = uniq_names.get(nm)
        if cid is None:
            cid = len(uniq_names)
            uniq_names[nm] = cid
        cls_ids[i] = cid
        is_4w[i] = nm in FOUR_WHEELERS
        is_hc[i] = nm in HEAVY_COMMERCIAL
        is_vru[i] = nm in SMALL_VRU
    keep = _d4fix_keep_mask_np(xyxy, is_4w, is_hc, is_vru, cls_ids)
    kept = [d for d, kp in zip(dets, keep) if kp]
    for i, d in enumerate(kept):
        d["index"] = i
    return kept


def postprocess_raw_tensor(
    raw_t: np.ndarray,
    model_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    class_names: list[str],
    conf_th: float = 0.10,
    iou_th: float = 0.60,
    max_det: int = 1000,
) -> list[dict[str, Any]]:
    """Decode raw `(8400|10710, 18)` OpenVINO output with vectorized SliverFilter + D4Fix + Top2 metadata."""
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    cls_scores = raw_t[:, 4:]
    cids = cls_scores.argmax(axis=1)
    s1 = cls_scores[np.arange(len(raw_t)), cids]
    mask = s1 > conf_th
    if not np.any(mask):
        return []

    af = raw_t[mask]
    sf = s1[mask]
    cf = cids[mask]
    cmat = cls_scores[mask]

    boxes_lb = np.column_stack([
        af[:, 0] - af[:, 2] * 0.5,
        af[:, 1] - af[:, 3] * 0.5,
        af[:, 0] + af[:, 2] * 0.5,
        af[:, 1] + af[:, 3] * 0.5,
    ]).astype(np.float32)
    oxy = scale_boxes(model_hw, boxes_lb, orig_hw)

    offset = cf.astype(np.float32) * 4096.0
    b_cv = np.column_stack([
        oxy[:, 0] + offset,
        oxy[:, 1],
        np.maximum(0.0, oxy[:, 2] - oxy[:, 0]),
        np.maximum(0.0, oxy[:, 3] - oxy[:, 1]),
    ]).tolist()
    idxs = cv2.dnn.NMSBoxes(b_cv, sf.tolist(), conf_th, iou_th)
    if len(idxs) == 0:
        return []
    idxs = np.array(idxs).reshape(-1)
    idxs = idxs[np.argsort(-sf[idxs], kind="stable")[:max_det]]

    # Exact rounded clipped coordinates BEFORE vectorized sliver + D4Fix
    xyxy_clipped = np.round(
        np.column_stack([
            np.clip(oxy[idxs, 0], 0.0, float(ow)),
            np.clip(oxy[idxs, 1], 0.0, float(oh)),
            np.clip(oxy[idxs, 2], 0.0, float(ow)),
            np.clip(oxy[idxs, 3], 0.0, float(oh)),
        ]).astype(np.float64),
        2,
    )
    cf_sel = cf[idxs]
    sf_sel = sf[idxs]
    cmat_sel = cmat[idxs]

    # Vectorized Sliver Filter BEFORE constructing dicts
    bw = np.maximum(0.0, xyxy_clipped[:, 2] - xyxy_clipped[:, 0])
    bh = np.maximum(0.0, xyxy_clipped[:, 3] - xyxy_clipped[:, 1])
    min_s = np.minimum(bw, bh)
    max_s = np.maximum(bw, bh)
    aspect = max_s / np.maximum(1e-6, min_s)
    touches_edge = (
        (xyxy_clipped[:, 0] <= 1.5)
        | (xyxy_clipped[:, 1] <= 1.5)
        | (xyxy_clipped[:, 2] >= ow - 1.5)
        | (xyxy_clipped[:, 3] >= oh - 1.5)
    )
    sliv_keep = ~(touches_edge & ((min_s < 6.0) | (aspect > 8.5)))
    if not np.any(sliv_keep):
        return []

    xyxy_sliv = xyxy_clipped[sliv_keep]
    cf_sliv = cf_sel[sliv_keep]
    sf_sliv = sf_sel[sliv_keep]
    cmat_sliv = cmat_sel[sliv_keep]

    # Vectorized D4Fix Suppression BEFORE constructing dicts
    d4_keep = _d4fix_keep_mask_np(
        xyxy_sliv,
        _FOUR_W_CIDS[cf_sliv],
        _HEAVY_C_CIDS[cf_sliv],
        _SMALL_VRU_CIDS[cf_sliv],
        cf_sliv,
    )
    if not np.any(d4_keep):
        return []

    xyxy_final = xyxy_sliv[d4_keep]
    cf_final = cf_sliv[d4_keep]
    sf_final = sf_sliv[d4_keep]
    cmat_final = cmat_sliv[d4_keep]

    # Vectorized Top-2 class selection (exact match to per-row np.argsort(-cmat[idx])[1])
    c2_ids = np.argsort(-cmat_final, axis=1)[:, 1]
    c2_confs = cmat_final[np.arange(len(c2_ids)), c2_ids]

    xyxy_list = xyxy_final.tolist()
    sf_list = sf_final.tolist()
    cf_list = cf_final.tolist()
    c2_id_list = c2_ids.tolist()
    c2_conf_list = c2_confs.tolist()

    return [
        {
            "index": k,
            "class_id": cid,
            "class_name": class_names[cid],
            "confidence": round(s1_v, 6),
            "bbox_xyxy": bbox,
            "top2_class_name": class_names[c2_id],
            "top2_confidence": round(s2_v, 6),
        }
        for k, (cid, s1_v, bbox, c2_id, s2_v) in enumerate(
            zip(cf_list, sf_list, xyxy_list, c2_id_list, c2_conf_list)
        )
    ]


class ExperimentalUVH26Pipeline:
    """Self-contained isolated implementation of EXP-COMB1_DUAL_ASPECT_D4FIX_SLIVER + EXP-E3."""

    def __init__(
        self,
        xml_landscape: Path,
        xml_portrait: Path,
        class_names: list[str],
        cache_dir: Path,
        device: str = "GPU",
        strict_gpu: bool = True,
        conf_th: float = 0.10,
        iou_th: float = 0.60,
    ) -> None:
        os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"
        import openvino as ov

        self.closed = False
        self.class_names = list(class_names)
        self.conf_th = float(conf_th)
        self.iou_th = float(iou_th)
        self.device = device
        self.strict_gpu = strict_gpu
        self.hw_landscape = (544, 960)
        self.hw_portrait = (960, 544)

        self.core = ov.Core()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.core.set_property({"CACHE_DIR": str(cache_dir)})

        self.ov_land = self.core.read_model(str(xml_landscape))
        self.cm_land = self.core.compile_model(self.ov_land, device, {"PERFORMANCE_HINT": "LATENCY"})
        self.req_land = self.cm_land.create_infer_request()
        self.in_land = self.cm_land.input(0).get_any_name()
        self.out_land = self.cm_land.output(0)

        self.ov_port = self.core.read_model(str(xml_portrait))
        self.cm_port = self.core.compile_model(self.ov_port, device, {"PERFORMANCE_HINT": "LATENCY"})
        self.req_port = self.cm_port.create_infer_request()
        self.in_port = self.cm_port.input(0).get_any_name()
        self.out_port = self.cm_port.output(0)

        self.exec_devices_landscape = list(self.cm_land.get_property("EXECUTION_DEVICES"))
        self.exec_devices_portrait = list(self.cm_port.get_property("EXECUTION_DEVICES"))
        if strict_gpu and device in ("GPU", "AUTO"):
            if not (
                all("GPU" in str(d) for d in self.exec_devices_landscape)
                and all("GPU" in str(d) for d in self.exec_devices_portrait)
            ):
                raise RuntimeError(
                    f"CPU fallback detected under strict_gpu=True! L={self.exec_devices_landscape}, P={self.exec_devices_portrait}"
                )

        self.tracker: BYTETracker | None = None
        self.cls_votes: dict[int, Counter] = defaultdict(Counter)
        self.track_obs: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.reset_tracker()

    def route_aspect(self, width: int, height: int) -> tuple[str, tuple[int, int]]:
        if height > width:
            return "portrait", self.hw_portrait
        return "landscape", self.hw_landscape

    def warmup(self, n_iters: int = 5) -> None:
        dummy_l = np.zeros((1, 3, *self.hw_landscape), dtype=np.float32)
        dummy_p = np.zeros((1, 3, *self.hw_portrait), dtype=np.float32)
        for _ in range(n_iters):
            self.req_land.infer({self.in_land: dummy_l})
            self.req_port.infer({self.in_port: dummy_p})

    def reset_tracker(self) -> None:
        args = SimpleNamespace(
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
            track_buffer=45,
            match_thresh=0.85,
            fuse_score=True,
        )
        self.tracker = _FastBYTETracker(args)
        self.tracker.reset_id()
        self.cls_votes.clear()
        if not hasattr(self, "_cls_top"):
            self._cls_top: dict[int, tuple[str, float]] = {}
        else:
            self._cls_top.clear()
        self.track_obs.clear()

    def detect_frame(self, img_bgr: np.ndarray) -> dict[str, Any]:
        """Run isolated Dual-Aspect EXP-COMB1 detector without mutating tracker state."""
        assert not self.closed, "Pipeline already closed"
        oh, ow = img_bgr.shape[:2]
        branch, thw = self.route_aspect(ow, oh)
        t0 = time.perf_counter()
        blob, orig_hw = letterbox_hw(img_bgr, thw)
        t1 = time.perf_counter()
        if branch == "portrait":
            self.req_port.infer({self.in_port: blob})
            raw_t = self.req_port.get_tensor(self.out_port).data[0].T
        else:
            self.req_land.infer({self.in_land: blob})
            raw_t = self.req_land.get_tensor(self.out_land).data[0].T
        t2 = time.perf_counter()
        dets = postprocess_raw_tensor(raw_t, thw, orig_hw, self.class_names, conf_th=self.conf_th, iou_th=self.iou_th)
        t3 = time.perf_counter()
        return {
            "branch": branch,
            "model_hw": list(thw),
            "raw_detections": dets,
            "timings_ms": {
                "preprocess_ms": (t1 - t0) * 1000.0,
                "infer_ms": (t2 - t1) * 1000.0,
                "postprocess_ms": (t3 - t2) * 1000.0,
                "e2e_ms": (t3 - t0) * 1000.0,
            },
        }

    def track_step(self, dets: list[dict[str, Any]], img_w: int, img_h: int, t_step: int, frame_index: int) -> list[dict[str, Any]]:
        """Causal ByteTrack E3 association + conf^2 * sqrt(area) Top-2 temporal smoothing (separate from raw)."""
        assert self.tracker is not None
        t0 = time.perf_counter()
        n_dets = len(dets)
        if n_dets > 0:
            xyxy = np.asarray([d["bbox_xyxy"] for d in dets], dtype=np.float32)
            confs = np.asarray([d["confidence"] for d in dets], dtype=np.float32)
            xywh = np.empty((n_dets, 4), dtype=np.float32)
            xywh[:, 0] = 0.5 * (xyxy[:, 0] + xyxy[:, 2])
            xywh[:, 1] = 0.5 * (xyxy[:, 1] + xyxy[:, 3])
            xywh[:, 2] = xyxy[:, 2] - xyxy[:, 0]
            xywh[:, 3] = xyxy[:, 3] - xyxy[:, 1]
            boxes_np = _FastTrackBoxes(xyxy, xywh, confs, np.zeros(n_dets, dtype=np.float32))
        else:
            z0 = np.zeros((0, 4), dtype=np.float32)
            z1 = np.zeros(0, dtype=np.float32)
            boxes_np = _FastTrackBoxes(z0, z0, z1, z1)

        tracks = self.tracker.update(boxes_np, None)
        if len(tracks) == 0:
            return []

        cls_votes = self.cls_votes
        if not hasattr(self, "_cls_top"):
            self._cls_top = {}
        cls_top = self._cls_top
        track_obs = self.track_obs
        out: list[dict[str, Any]] = []
        step_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        for row in tracks:
            tx1 = float(row[0])
            ty1 = float(row[1])
            tx2 = float(row[2])
            ty2 = float(row[3])
            tid = int(row[4])
            tconf = float(row[5])
            det_idx = int(row[7]) if len(row) > 7 and not np.isnan(row[7]) else -1
            if 0 <= det_idx < n_dets:
                d = dets[det_idx]
                raw_cname = d["class_name"]
                area = (tx2 - tx1) * (ty2 - ty1)
                if area < 1.0:
                    area = 1.0
                w_top1 = (tconf * tconf) * (area ** 0.5)
                cv_map = cls_votes[tid]
                s1 = cv_map[raw_cname] + w_top1
                cv_map[raw_cname] = s1
                top_info = cls_top.get(tid)
                if top_info is None:
                    best_n, best_s = raw_cname, s1
                elif s1 > top_info[1]:
                    best_n, best_s = raw_cname, s1
                elif top_info[0] == raw_cname:
                    best_n, best_s = raw_cname, s1
                else:
                    best_n, best_s = top_info
                t2c = float(d.get("top2_confidence", 0.0))
                if t2c >= 0.10:
                    t2name = d["top2_class_name"]
                    s2 = cv_map[t2name] + 0.35 * (t2c * t2c) * (area ** 0.5)
                    cv_map[t2name] = s2
                    if t2name == best_n:
                        best_s = s2
                    elif s2 > best_s:
                        best_n, best_s = t2name, s2
                cls_top[tid] = (best_n, best_s)
                smoothed = best_n
            else:
                top_info = cls_top.get(tid)
                if top_info is not None:
                    raw_cname = top_info[0]
                    smoothed = top_info[0]
                else:
                    raw_cname = "Hatchback"
                    smoothed = "Hatchback"
            rec = {
                "track_id": tid,
                "t_step": t_step,
                "frame_index": frame_index,
                "bbox_xyxy": [round(tx1, 2), round(ty1, 2), round(tx2, 2), round(ty2, 2)],
                "confidence": round(tconf, 4),
                "raw_class_name": raw_cname,
                "smoothed_class_name": smoothed,
                "class_name": smoothed,
                "source": "detector_tracked_causal",
                "track_step_ms": step_ms,
            }
            track_obs[tid].append(rec)
            out.append(rec)
        return out

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.tracker = None
        self.cls_votes.clear()
        self.track_obs.clear()
        for attr in ("req_land", "cm_land", "ov_land", "req_port", "cm_port", "ov_port", "core"):
            if hasattr(self, attr):
                try:
                    delattr(self, attr)
                except Exception:
                    setattr(self, attr, None)
        gc.collect()
