"""Phase 6 Stage 4 Step 4: Group C Targeted Tiled Inference vs Full SAHI on Intel UHD GPU.0.

Measures accuracy, distant (<1024 px2) recall, duplicate merge stability, GPU.0 execution
integrity, latency, FPS, and RAM for:
- EXP-C0: Global 640x640 (1 pass/frame)
- EXP-C1: Global + Adaptive Horizon-Band ROI Tile (2 passes/frame)
- EXP-C2: Overlapping Spatial Half-Tiles w/ Seam Filter (2 passes/frame)
- EXP-C3: Full 2x2 SAHI + Global Grid (5 passes/frame - latency ceiling benchmark)
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

STAGE4_WORK = Path(__file__).resolve().parent
STAGE2_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage2"
sys.path.insert(0, str(STAGE4_WORK))
sys.path.insert(0, str(STAGE2_WORK))

from step2_group_a_zero_retrain import box_pair_metrics, eval_full_suite  # noqa: E402
from step3_group_b_resolution import BASE_640_XML, OV_CACHE_DIR, check_ac_power, letterbox_hw  # noqa: E402

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE4_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage4"


def get_tiles_for_frame(img_w: int, img_h: int, mode: str) -> list[dict[str, Any]]:
    """Define deterministic spatial crops `(x1, y1, x2, y2)` per tiling scheme."""
    is_port = img_h > img_w
    full = {"name": "global", "rect": (0, 0, img_w, img_h), "is_global": True}
    if mode == "C0_GLOBAL":
        return [full]
    if mode == "C1_HORIZON_2PASS":
        if not is_port:
            # 960x540 -> central-upper horizon/mid road corridor (120..840, 110..410) = 720x300
            crop = (int(0.125 * img_w), int(0.20 * img_h), int(0.875 * img_w), int(0.76 * img_h))
        else:
            # 540x960 portrait -> upper-mid approaching highway corridor (30..510, 220..560) = 480x340
            crop = (int(0.055 * img_w), int(0.23 * img_h), int(0.945 * img_w), int(0.58 * img_h))
        return [full, {"name": "horizon_roi", "rect": crop, "is_global": False}]
    if mode == "C2_HALF_OVERLAP_2PASS":
        if not is_port:
            mid = img_w // 2
            ovl = int(0.10 * img_w)
            return [
                {"name": "left", "rect": (0, 0, mid + ovl, img_h), "is_global": False},
                {"name": "right", "rect": (mid - ovl, 0, img_w, img_h), "is_global": False},
            ]
        mid = img_h // 2
        ovl = int(0.10 * img_h)
        return [
            {"name": "top", "rect": (0, 0, img_w, mid + ovl), "is_global": False},
            {"name": "bottom", "rect": (0, mid - ovl, img_w, img_h), "is_global": False},
        ]
    if mode == "C3_FULL_SAHI_5PASS":
        mw, mh = img_w // 2, img_h // 2
        ow, oh = int(0.12 * img_w), int(0.12 * img_h)
        return [
            full,
            {"name": "tl", "rect": (0, 0, mw + ow, mh + oh), "is_global": False},
            {"name": "tr", "rect": (mw - ow, 0, img_w, mh + oh), "is_global": False},
            {"name": "bl", "rect": (0, mh - oh, mw + ow, img_h), "is_global": False},
            {"name": "br", "rect": (mw - ow, mh - oh, img_w, img_h), "is_global": False},
        ]
    raise ValueError(mode)


def merge_tile_detections(
    tile_dets: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    img_w: int,
    img_h: int,
    mode: str,
    iou_merge: float = 0.55,
    max_det: int = 1000,
) -> list[dict[str, Any]]:
    """Controlled cross-tile merge filtering seam artifacts while preserving legitimate overlaps."""
    collected = []
    for tile_info, dets in tile_dets:
        tx1, ty1, tx2, ty2 = tile_info["rect"]
        is_glob = tile_info["is_global"]
        for d in dets:
            bx1, by1, bx2, by2 = d["bbox_xyxy"]
            if not is_glob:
                # Reject tile-crop detections truncated cleanly against an INTERNAL crop boundary when mode uses global anchor
                seam_l = tx1 > 2 and bx1 <= tx1 + 4.0
                seam_r = tx2 < img_w - 2 and bx2 >= tx2 - 4.0
                seam_t = ty1 > 2 and by1 <= ty1 + 4.0
                seam_b = ty2 < img_h - 2 and by2 >= ty2 - 4.0
                if mode in ("C1_HORIZON_2PASS", "C3_FULL_SAHI_5PASS"):
                    if seam_l or seam_r or seam_t or seam_b:
                        continue
                    area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                    # Keep horizon/SAHI tiles focused on small/mid objects so foreground objects aren't sliced by tile edges
                    if mode == "C1_HORIZON_2PASS" and area > 6400.0:
                        continue
            rec = dict(d)
            rec["_is_global"] = is_glob
            rec["_area"] = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            collected.append(rec)

    # Sort priority: confidence descending (for C1/C3, slight boost isn't needed cleanly unless controlled; keep exact score sort)
    collected.sort(key=lambda x: -float(x["confidence"]))
    kept = []
    for d in collected:
        drop = False
        for k in kept:
            iou, ios, _ = box_pair_metrics(d["bbox_xyxy"], k["bbox_xyxy"])
            if iou >= iou_merge or (ios >= 0.80 and iou >= 0.35):
                drop = True
                break
        if not drop:
            kept.append(d)
    kept = kept[:max_det]
    for i, d in enumerate(kept):
        d.pop("_is_global", None)
        d.pop("_area", None)
        d["index"] = i
    return kept


def run_tiling_worker(spec_path: str) -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"
    import openvino as ov
    from ultralytics.utils.ops import scale_boxes

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    mode = spec["mode"]
    out_json = Path(spec["out_json"])
    pred_out = Path(spec["pred_json"])
    rk_out = Path(spec["ranked_json"])
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    frames_meta = gt_data["frames"]

    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)

    ov_m = core.read_model(str(BASE_640_XML))
    cm = core.compile_model(ov_m, "GPU", {"PERFORMANCE_HINT": "LATENCY"})
    req = cm.create_infer_request()
    in_name = cm.input(0).get_any_name()
    out_port = cm.output(0)
    exec_devs = list(cm.get_property("EXECUTION_DEVICES"))
    assert all("GPU" in str(d) for d in exec_devs), f"Unexpected CPU fallback: {exec_devs}"

    frames_bgr = {fk: cv2.imread(str(PROJ_ROOT / m["source_bmp_path"])) for fk, m in frames_meta.items()}
    fk0 = next(iter(frames_meta))
    b0, _ = letterbox_hw(frames_bgr[fk0], (640, 640))
    for _ in range(10):
        req.infer({in_name: b0})

    # 2 timed passes across all 44 frames for latency & memory stability
    pre_ms, inf_ms, merge_ms, e2e_ms = [], [], [], []
    op_preds_by_f: dict[str, list[dict[str, Any]]] = {}
    rk_preds_by_f: dict[str, list[dict[str, Any]]] = {}

    for p_idx in range(2):
        for fk, m in frames_meta.items():
            img = frames_bgr[fk]
            iw, ih = int(m["image_width"]), int(m["image_height"])
            tiles = get_tiles_for_frame(iw, ih, mode)

            t_all0 = time.perf_counter()
            t_pre = t_inf = 0.0
            tile_op = []
            tile_rk = []

            for tinfo in tiles:
                tx1, ty1, tx2, ty2 = tinfo["rect"]
                crop = img[ty1:ty2, tx1:tx2]
                t0 = time.perf_counter()
                blob, ch_hw = letterbox_hw(crop, (640, 640))
                t1 = time.perf_counter()
                req.infer({in_name: blob})
                raw = req.get_tensor(out_port).data[0].T
                t2 = time.perf_counter()
                t_pre += (t1 - t0) * 1000.0
                t_inf += (t2 - t1) * 1000.0

                cls_scores = raw[:, 4:]
                cids = cls_scores.argmax(axis=1)
                scores = cls_scores[np.arange(len(raw)), cids]

                def dec(thr: float, maxd: int) -> list[dict[str, Any]]:
                    mk = scores > thr
                    if not np.any(mk):
                        return []
                    af, sf, cf = raw[mk], scores[mk], cids[mk]
                    boxes_cv = np.column_stack([af[:, 0] - af[:, 2] * 0.5, af[:, 1] - af[:, 3] * 0.5, af[:, 2], af[:, 3]]).tolist()
                    idxs = cv2.dnn.NMSBoxes(boxes_cv, sf.tolist(), thr, 0.60)
                    if len(idxs) == 0:
                        return []
                    idxs = np.array(idxs).reshape(-1)
                    idxs = idxs[np.argsort(-sf[idxs], kind="stable")[:maxd]]
                    sel = af[idxs]
                    xyxy_lb = np.column_stack([sel[:, 0] - sel[:, 2] * 0.5, sel[:, 1] - sel[:, 3] * 0.5, sel[:, 0] + sel[:, 2] * 0.5, sel[:, 1] + sel[:, 3] * 0.5]).astype(np.float32)
                    xyxy_c = scale_boxes((640, 640), xyxy_lb, ch_hw)
                    out_list = []
                    for k, idx_i in enumerate(idxs):
                        cid = int(cf[idx_i])
                        out_list.append({
                            "index": k,
                            "class_id": cid,
                            "class_name": class_names[cid],
                            "confidence": round(float(sf[idx_i]), 6),
                            "bbox_xyxy": [
                                round(float(xyxy_c[k, 0] + tx1), 2),
                                round(float(xyxy_c[k, 1] + ty1), 2),
                                round(float(xyxy_c[k, 2] + tx1), 2),
                                round(float(xyxy_c[k, 3] + ty1), 2),
                            ],
                        })
                    return out_list

                tile_op.append((tinfo, dec(0.10, 1000)))
                if p_idx == 0:
                    tile_rk.append((tinfo, dec(0.01, 1500)))

            tm0 = time.perf_counter()
            merged_op = merge_tile_detections(tile_op, iw, ih, mode=mode, iou_merge=0.55, max_det=1000)
            tm1 = time.perf_counter()
            e2e = (tm1 - t_all0) * 1000.0
            m_ms = (tm1 - tm0) * 1000.0

            pre_ms.append(t_pre)
            inf_ms.append(t_inf)
            merge_ms.append(m_ms)
            e2e_ms.append(e2e)
            if p_idx == 0:
                op_preds_by_f[fk] = merged_op
                rk_preds_by_f[fk] = merge_tile_detections(tile_rk, iw, ih, mode=mode, iou_merge=0.55, max_det=3000)

    pred_out.write_text(json.dumps(op_preds_by_f, indent=2), encoding="utf-8")
    rk_out.write_text(json.dumps(rk_preds_by_f, indent=2), encoding="utf-8")
    rss_after = proc.memory_info().rss / (1024 * 1024)
    try:
        peak_ws = proc.memory_info().peak_wset / (1024 * 1024)
    except Exception:
        peak_ws = rss_after

    e2e_mean = float(np.mean(e2e_ms))
    inf_mean = float(np.mean(inf_ms))
    perf = {
        "mode": mode,
        "passes_per_frame": 1 if mode == "C0_GLOBAL" else (2 if "2PASS" in mode else 5),
        "execution_devices": exec_devs,
        "cpu_fallback": False,
        "preprocess_ms_mean": round(float(np.mean(pre_ms)), 3),
        "inference_ms_mean": round(inf_mean, 3),
        "merge_postproc_ms_mean": round(float(np.mean(merge_ms)), 3),
        "end_to_end_ms_mean": round(e2e_mean, 3),
        "end_to_end_ms_p95": round(float(np.percentile(e2e_ms, 95)), 3),
        "pure_infer_fps": round(1000.0 / inf_mean, 3),
        "end_to_end_fps": round(1000.0 / e2e_mean, 3),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "peak_wset_mb": round(peak_ws, 2),
    }
    out_json.write_text(json.dumps(perf, indent=2), encoding="utf-8")
    del req, cm, ov_m, core
    gc.collect()


def main() -> None:
    bat_start = check_ac_power()
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]

    modes = [
        ("EXP-C0_GLOBAL_640", "C0_GLOBAL"),
        ("EXP-C1_HORIZON_2PASS", "C1_HORIZON_2PASS"),
        ("EXP-C2_HALF_OVERLAP_2PASS", "C2_HALF_OVERLAP_2PASS"),
        ("EXP-C3_FULL_SAHI_5PASS", "C3_FULL_SAHI_5PASS"),
    ]
    (STAGE4_DIR / "experimental_configurations" / "group_c_tiling_configs.json").write_text(
        json.dumps([{"id": e, "mode": m} for e, m in modes], indent=2), encoding="utf-8"
    )
    tmp_w = STAGE4_DIR / "predictions" / "_tmp_tiling"
    tmp_w.mkdir(parents=True, exist_ok=True)
    res_out = {}

    for eid, mode in modes:
        check_ac_power()
        spec_p = tmp_w / f"{eid}_spec.json"
        perf_p = tmp_w / f"{eid}_perf.json"
        pred_p = STAGE4_DIR / "predictions" / f"{eid}.json"
        rk_p = tmp_w / f"{eid}_rk.json"
        spec_p.write_text(json.dumps({"mode": mode, "out_json": str(perf_p), "pred_json": str(pred_p), "ranked_json": str(rk_p)}), encoding="utf-8")
        subprocess.run([sys.executable, __file__, "--worker", str(spec_p)], check=True)

        op_preds = json.loads(pred_p.read_text(encoding="utf-8"))
        rk_preds = json.loads(rk_p.read_text(encoding="utf-8"))
        perf = json.loads(perf_p.read_text(encoding="utf-8"))
        acc = eval_full_suite(gt_data, op_preds, rk_preds, class_names, coarse_map)
        res_out[eid] = {"experiment_id": eid, "performance_ac_gpu": perf, "accuracy": acc}
        print(
            f"[{eid}] Passes={perf['passes_per_frame']} | e2e={perf['end_to_end_ms_mean']} ms ({perf['end_to_end_fps']} FPS) "
            f"| DistantExactR={acc['subsets']['distant_exact_recall']} DistantGeomR={acc['subsets']['distant_geom_recall']} "
            f"| F1={acc['exact_14_class']['f1']} | mAP50={acc['exact_14_class']['map50_12supp']}"
        )

    import shutil
    shutil.rmtree(tmp_w, ignore_errors=True)
    bat_end = check_ac_power()
    (STAGE4_DIR / "tiling_experiments.json").write_text(
        json.dumps({"group": "C_Targeted_Tiled_Inference", "battery_start": bat_start, "battery_end": bat_end, "experiments": res_out}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        run_tiling_worker(sys.argv[2])
    else:
        main()
