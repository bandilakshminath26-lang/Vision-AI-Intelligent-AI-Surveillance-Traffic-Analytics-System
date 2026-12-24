"""Phase 6 Stage 4 Step 3: Group B Input Resolution Export, Accuracy & Multi-Device AC Benchmarks.

Safety:
- Never modifies or exports inside `models/` or `evaluation/uvh26/intel_gpu/`.
- Exports experimental OpenVINO FP16 IRs via a temporary copy inside `stage4/experimental_models/`.
- Runs every OpenVINO device benchmark in an isolated worker subprocess with
  `OPENVINO_TELEMETRY_ENABLED=0`, AC power verification (`BatteryStatus==2`),
  `SetThreadExecutionState` sleep lock, and explicit reverse teardown (`req -> cm -> ov_m -> core`).
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

PROJ_ROOT = Path(__file__).resolve().parents[5]
assert (PROJ_ROOT / "models").is_dir()

STAGE2_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage2"
STAGE4_WORK = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "_work" / "stage4"
sys.path.insert(0, str(STAGE2_WORK))
sys.path.insert(0, str(STAGE4_WORK))

from step2_group_a_zero_retrain import eval_full_suite, nms_generic  # noqa: E402
from step3_evaluate_metrics_and_errors import frame_key_of  # noqa: E402

STAGE1_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "annotations"
STAGE4_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6" / "stage4"
EXP_MODELS_DIR = STAGE4_DIR / "experimental_models"
OV_CACHE_DIR = EXP_MODELS_DIR / "ov_cache"
SRC_PT = PROJ_ROOT / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"
BASE_640_XML = PROJ_ROOT / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model" / "UVH-26-MV-YOLOv11-S.xml"


def check_ac_power() -> dict[str, Any]:
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json -Compress"],
        text=True,
    ).strip()
    d = json.loads(out)
    if isinstance(d, list):
        d = d[0]
    bs = int(d["BatteryStatus"])
    assert bs == 2, f"AC power required for Section 9 GPU benchmarks! Current BatteryStatus={bs}"
    return {"BatteryStatus": bs, "EstimatedChargeRemaining": int(d["EstimatedChargeRemaining"])}


def letterbox_hw(img: np.ndarray, target_hw: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Static rectangular LetterBox(target_hw=(H, W), auto=False, scaleup=True, center=True, stride=32)."""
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


def export_isolated_ir(target_dir: Path, imgsz_hw: tuple[int, int]) -> Path:
    xml_out = target_dir / "UVH-26-MV-YOLOv11-S.xml"
    if xml_out.exists():
        return xml_out
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = EXP_MODELS_DIR / "_tmp_export"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = tmp_dir / "UVH-26-MV-YOLOv11-S.pt"
    shutil.copy2(SRC_PT, tmp_pt)
    try:
        code = (
            f"from ultralytics import YOLO; "
            f"m = YOLO(r'{tmp_pt}'); "
            f"p = m.export(format='openvino', half=True, imgsz=[{imgsz_hw[0]}, {imgsz_hw[1]}], dynamic=False); "
            f"print('EXPORTED:', p)"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
        exp_sub = tmp_dir / "UVH-26-MV-YOLOv11-S_openvino_model"
        assert exp_sub.is_dir(), f"Missing export output dir {exp_sub}"
        for f in exp_sub.iterdir():
            shutil.copy2(f, target_dir / f.name)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    assert xml_out.exists()
    return xml_out


def worker_infer_and_benchmark(spec_json_path: str) -> None:
    """Isolated OpenVINO worker (inference accuracy + Section 9 GPU/CPU/AUTO benchmark)."""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ["OPENVINO_TELEMETRY_ENABLED"] = "0"
    import openvino as ov
    from ultralytics.utils.ops import scale_boxes

    spec = json.loads(Path(spec_json_path).read_text(encoding="utf-8"))
    device = spec["device"]  # "GPU", "CPU", or "AUTO"
    exp_id = spec["exp_id"]
    xml_land = Path(spec["xml_landscape"])
    hw_land = tuple(spec["hw_landscape"])
    xml_port = Path(spec["xml_portrait"])
    hw_port = tuple(spec["hw_portrait"])
    dual_mode = bool(spec["dual_aspect"])
    run_bench = bool(spec["run_bench"])
    out_path = Path(spec["out_json"])
    save_npz_path = Path(spec["save_npz"]) if spec.get("save_npz") else None

    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    frames_meta = gt_data["frames"]
    frames_bgr = {}
    for fk, m in frames_meta.items():
        img = cv2.imread(str(PROJ_ROOT / m["source_bmp_path"]))
        assert img is not None
        frames_bgr[fk] = (img, m["image_height"] > m["image_width"])

    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)

    t_load0 = time.perf_counter()
    ov_m_l = core.read_model(str(xml_land))
    cm_l = core.compile_model(ov_m_l, device, {"PERFORMANCE_HINT": "LATENCY"})
    req_l = cm_l.create_infer_request()
    in_name_l = cm_l.input(0).get_any_name()
    out_port_l = cm_l.output(0)

    ov_m_p = cm_p = req_p = in_name_p = out_port_p = None
    if dual_mode and str(xml_port) != str(xml_land):
        ov_m_p = core.read_model(str(xml_port))
        cm_p = core.compile_model(ov_m_p, device, {"PERFORMANCE_HINT": "LATENCY"})
        req_p = cm_p.create_infer_request()
        in_name_p = cm_p.input(0).get_any_name()
        out_port_p = cm_p.output(0)
    else:
        cm_p, req_p, in_name_p, out_port_p, hw_port = cm_l, req_l, in_name_l, out_port_l, hw_land
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    exec_devs_l = list(cm_l.get_property("EXECUTION_DEVICES"))
    exec_devs_p = list(cm_p.get_property("EXECUTION_DEVICES"))
    try:
        prec_hint_l = str(cm_l.get_property("INFERENCE_PRECISION_HINT"))
    except Exception:
        prec_hint_l = "unknown"
    try:
        cached_l = str(cm_l.get_property("LOADED_FROM_CACHE"))
    except Exception:
        cached_l = "unknown"

    if device == "GPU":
        assert all("GPU" in str(d) for d in exec_devs_l) and all("GPU" in str(d) for d in exec_devs_p), (
            f"CPU fallback detected on GPU! L={exec_devs_l}, P={exec_devs_p}"
        )

    # Warmup (10 iterations on first landscape & portrait frame)
    fk0 = next(iter(frames_meta.keys()))
    b0, _ = letterbox_hw(frames_bgr[fk0][0], hw_land)
    t_cold0 = time.perf_counter()
    req_l.infer({in_name_l: b0})
    cold_infer_ms = (time.perf_counter() - t_cold0) * 1000.0
    for _ in range(9):
        req_l.infer({in_name_l: b0})
    if dual_mode:
        fk_p = next((k for k, v in frames_bgr.items() if v[1]), fk0)
        bp, _ = letterbox_hw(frames_bgr[fk_p][0], hw_port)
        for _ in range(5):
            req_p.infer({in_name_p: bp})

    # Timed passes (3 passes for benchmarks, 1 pass if accuracy-only)
    passes = 3 if run_bench else 1
    pre_ms, inf_ms, post_ms, e2e_ms = [], [], [], []
    raw_npz: dict[str, np.ndarray] = {}

    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    for p_idx in range(passes):
        for fk, (img, is_port) in frames_bgr.items():
            thw = hw_port if (dual_mode and is_port) else hw_land
            req = req_p if (dual_mode and is_port) else req_l
            iname = in_name_p if (dual_mode and is_port) else in_name_l
            oport = out_port_p if (dual_mode and is_port) else out_port_l

            t0 = time.perf_counter()
            blob, orig_hw = letterbox_hw(img, thw)
            t1 = time.perf_counter()
            req.infer({iname: blob})
            raw = req.get_tensor(oport).data[0]  # (18, N_anchors)
            t2 = time.perf_counter()

            # Decode agnostic conf=0.10, iou=0.60 into orig XYXY + save NPZ on pass 0
            arr = raw.T  # (N_anchors, 18)
            cls_scores = arr[:, 4:]
            cls_ids = cls_scores.argmax(axis=1)
            scores = cls_scores[np.arange(len(arr)), cls_ids]
            mask = scores > 0.10
            if np.any(mask):
                af = arr[mask]
                sf = scores[mask]
                boxes_cv = np.column_stack([af[:, 0] - af[:, 2] * 0.5, af[:, 1] - af[:, 3] * 0.5, af[:, 2], af[:, 3]]).tolist()
                idxs = cv2.dnn.NMSBoxes(boxes_cv, sf.tolist(), 0.10, 0.60)
                if len(idxs) > 0:
                    idxs_a = np.array(idxs).reshape(-1)
                    sel = af[idxs_a]
                    xyxy_lb = np.column_stack([sel[:, 0] - sel[:, 2] * 0.5, sel[:, 1] - sel[:, 3] * 0.5, sel[:, 0] + sel[:, 2] * 0.5, sel[:, 1] + sel[:, 3] * 0.5]).astype(np.float32)
                    _ = scale_boxes(thw, xyxy_lb, orig_hw)
            t3 = time.perf_counter()

            pre_ms.append((t1 - t0) * 1000.0)
            inf_ms.append((t2 - t1) * 1000.0)
            post_ms.append((t3 - t2) * 1000.0)
            e2e_ms.append((t3 - t0) * 1000.0)

            if p_idx == 0 and save_npz_path is not None:
                raw_cand_mask = scores >= 0.001
                cand_sub = arr[raw_cand_mask].astype(np.float32)
                # Convert candidate cx,cy,w,h into canonical orig coords directly OR save thw metadata + raw array
                # Store xyxy_orig in columns 0..3 as [cx_orig, cy_orig, w_orig, h_orig] cleanly scaled so decode_from_npz works with fixed scale!
                # Even cleaner: store [x1_orig, y1_orig, x2_orig, y2_orig, cls0..cls13] directly!
                if len(cand_sub):
                    cxyxy = np.column_stack([
                        cand_sub[:, 0] - cand_sub[:, 2] * 0.5,
                        cand_sub[:, 1] - cand_sub[:, 3] * 0.5,
                        cand_sub[:, 0] + cand_sub[:, 2] * 0.5,
                        cand_sub[:, 1] + cand_sub[:, 3] * 0.5,
                    ]).astype(np.float32)
                    oxy = scale_boxes(thw, cxyxy, orig_hw)
                    packed = np.hstack([oxy.astype(np.float32), cand_sub[:, 4:]])
                else:
                    packed = np.zeros((0, 18), dtype=np.float32)
                raw_npz[fk] = packed

    if save_npz_path is not None:
        save_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(save_npz_path), **raw_npz)

    rss_after = proc.memory_info().rss / (1024 * 1024)
    try:
        peak_ws = proc.memory_info().peak_wset / (1024 * 1024)
    except Exception:
        peak_ws = rss_after
    try:
        gpu_mem = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
    except Exception:
        gpu_mem = {}

    def stat_dict(vals: list[float]) -> dict[str, Any]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(a)),
            "mean": round(float(a.mean()), 3),
            "median": round(float(np.median(a)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "min": round(float(a.min()), 3),
            "max": round(float(a.max()), 3),
        }

    e2e_mean = float(np.mean(e2e_ms))
    inf_mean = float(np.mean(inf_ms))
    res_obj = {
        "exp_id": exp_id,
        "requested_device": device,
        "execution_devices_landscape": exec_devs_l,
        "execution_devices_portrait": exec_devs_p,
        "cpu_fallback": not (all("GPU" in str(d) for d in exec_devs_l) and all("GPU" in str(d) for d in exec_devs_p)) if device == "GPU" else False,
        "precision_hint": prec_hint_l,
        "loaded_from_cache": cached_l,
        "load_compile_ms": round(load_ms, 2),
        "cold_first_infer_ms": round(cold_infer_ms, 2),
        "hw_landscape": list(hw_land),
        "hw_portrait": list(hw_port),
        "input_pixels_landscape": int(hw_land[0] * hw_land[1]),
        "preprocess_ms": stat_dict(pre_ms),
        "inference_ms": stat_dict(inf_ms),
        "postprocess_ms": stat_dict(post_ms),
        "end_to_end_ms": stat_dict(e2e_ms),
        "pure_infer_fps": round(1000.0 / inf_mean, 3),
        "end_to_end_fps": round(1000.0 / e2e_mean, 3),
        "memory": {
            "rss_before_mb": round(rss_before, 2),
            "rss_after_mb": round(rss_after, 2),
            "peak_wset_mb": round(peak_ws, 2),
            "avail_system_ram_mb": round(psutil.virtual_memory().available / (1024 * 1024), 1),
            "gpu_memory_stats": {str(k): int(v) for k, v in gpu_mem.items()} if isinstance(gpu_mem, dict) else {},
        },
    }
    out_path.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")

    # Mandatory reverse teardown to avoid OpenVINO Windows C++ exit crash
    del req_l, cm_l, ov_m_l
    if dual_mode and str(xml_port) != str(xml_land):
        del req_p, cm_p, ov_m_p
    del core
    gc.collect()


def decode_xyxy_packed_npz(
    npz_path: Path,
    frames_meta: dict[str, Any],
    class_names: list[str],
    conf_th: float = 0.10,
    iou_th: float = 0.60,
    agnostic_nms: bool = True,
    max_det: int = 1000,
) -> dict[str, list[dict[str, Any]]]:
    z = np.load(str(npz_path))
    out = {}
    for fk in frames_meta:
        arr = z[fk]
        if len(arr) == 0:
            out[fk] = []
            continue
        cls_scores = arr[:, 4:]
        cids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(arr)), cids]
        mask = scores > conf_th
        if not np.any(mask):
            out[fk] = []
            continue
        af = arr[mask]
        sf = scores[mask]
        cf = cids[mask]
        offset = np.zeros_like(cf, dtype=np.float32) if agnostic_nms else (cf.astype(np.float32) * 4096.0)
        b_cv = np.column_stack([af[:, 0] + offset, af[:, 1], af[:, 2] - af[:, 0], af[:, 3] - af[:, 1]]).tolist()
        idxs = cv2.dnn.NMSBoxes(b_cv, sf.tolist(), conf_th, iou_th)
        if len(idxs) == 0:
            out[fk] = []
            continue
        idxs = np.array(idxs).reshape(-1)
        order = np.argsort(-sf[idxs], kind="stable")[:max_det]
        idxs = idxs[order]
        dets = []
        for k, idx in enumerate(idxs):
            cid = int(cf[idx])
            dets.append({
                "index": k,
                "class_id": cid,
                "class_name": class_names[cid],
                "confidence": round(float(sf[idx]), 6),
                "bbox_xyxy": [round(float(v), 2) for v in af[idx, :4]],
            })
        out[fk] = dets
    return out


def main() -> None:
    bat_start = check_ac_power()
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]
    coarse_map = gt_data["coarse_mapping"]
    frames_meta = gt_data["frames"]

    # 1. Export experimental FP16 IRs strictly inside stage4/experimental_models/
    xml_800 = export_isolated_ir(EXP_MODELS_DIR / "ov_fp16_800x800", (800, 800))
    xml_960x544 = export_isolated_ir(EXP_MODELS_DIR / "ov_fp16_h544_w960", (544, 960))
    xml_544x960 = export_isolated_ir(EXP_MODELS_DIR / "ov_fp16_h960_w544", (960, 544))

    res_configs = [
        {
            "exp_id": "EXP-B0_640x640_BASE",
            "xml_landscape": str(BASE_640_XML),
            "hw_landscape": [640, 640],
            "xml_portrait": str(BASE_640_XML),
            "hw_portrait": [640, 640],
            "dual_aspect": False,
        },
        {
            "exp_id": "EXP-B1_800x800",
            "xml_landscape": str(xml_800),
            "hw_landscape": [800, 800],
            "xml_portrait": str(xml_800),
            "hw_portrait": [800, 800],
            "dual_aspect": False,
        },
        {
            "exp_id": "EXP-B2_960x544_LAND",
            "xml_landscape": str(xml_960x544),
            "hw_landscape": [544, 960],
            "xml_portrait": str(xml_960x544),
            "hw_portrait": [544, 960],
            "dual_aspect": False,
        },
        {
            "exp_id": "EXP-B3_DUAL_ASPECT_960x544_544x960",
            "xml_landscape": str(xml_960x544),
            "hw_landscape": [544, 960],
            "xml_portrait": str(xml_544x960),
            "hw_portrait": [960, 544],
            "dual_aspect": True,
        },
    ]
    (STAGE4_DIR / "experimental_configurations" / "group_b_resolution_configs.json").write_text(
        json.dumps(res_configs, indent=2), encoding="utf-8"
    )

    results = {}
    tmp_work = STAGE4_DIR / "predictions" / "_tmp_worker"
    tmp_work.mkdir(parents=True, exist_ok=True)

    for cfg in res_configs:
        eid = cfg["exp_id"]
        npz_path = STAGE4_DIR / "predictions" / f"{eid}_raw_gt001_orig_xyxy.npz"
        gpu_json = tmp_work / f"{eid}_gpu.json"
        cpu_json = tmp_work / f"{eid}_cpu.json"
        auto_json = tmp_work / f"{eid}_auto.json"

        # GPU benchmark + raw candidate save
        check_ac_power()
        spec_gpu = {**cfg, "device": "GPU", "run_bench": True, "out_json": str(gpu_json), "save_npz": str(npz_path)}
        sp_gpu_p = tmp_work / f"{eid}_spec_gpu.json"
        sp_gpu_p.write_text(json.dumps(spec_gpu), encoding="utf-8")
        subprocess.run([sys.executable, __file__, "--worker", str(sp_gpu_p)], check=True)

        # CPU benchmark (single-pass timing for slow CPU, 100% same frames or 1 full pass 44 frames!)
        check_ac_power()
        spec_cpu = {**cfg, "device": "CPU", "run_bench": False, "out_json": str(cpu_json), "save_npz": None}
        sp_cpu_p = tmp_work / f"{eid}_spec_cpu.json"
        sp_cpu_p.write_text(json.dumps(spec_cpu), encoding="utf-8")
        subprocess.run([sys.executable, __file__, "--worker", str(sp_cpu_p)], check=True)

        # AUTO benchmark on 640 base & best resolution candidates
        check_ac_power()
        spec_auto = {**cfg, "device": "AUTO", "run_bench": True, "out_json": str(auto_json), "save_npz": None}
        sp_auto_p = tmp_work / f"{eid}_spec_auto.json"
        sp_auto_p.write_text(json.dumps(spec_auto), encoding="utf-8")
        subprocess.run([sys.executable, __file__, "--worker", str(sp_auto_p)], check=True)

        op_preds = decode_xyxy_packed_npz(npz_path, frames_meta, class_names, conf_th=0.10, iou_th=0.60, agnostic_nms=True, max_det=1000)
        rk_preds = decode_xyxy_packed_npz(npz_path, frames_meta, class_names, conf_th=0.005, iou_th=0.60, agnostic_nms=True, max_det=3000)
        (STAGE4_DIR / "predictions" / f"{eid}.json").write_text(json.dumps(op_preds, indent=2), encoding="utf-8")

        acc_metrics = eval_full_suite(gt_data, op_preds, rk_preds, class_names, coarse_map)
        gpu_perf = json.loads(gpu_json.read_text(encoding="utf-8"))
        cpu_perf = json.loads(cpu_json.read_text(encoding="utf-8"))
        auto_perf = json.loads(auto_json.read_text(encoding="utf-8"))

        results[eid] = {
            "experiment_id": eid,
            "config": cfg,
            "accuracy": acc_metrics,
            "benchmarks_ac_power": {
                "GPU.0": gpu_perf,
                "CPU": cpu_perf,
                "AUTO": auto_perf,
            },
        }
        print(
            f"[{eid}] GPU={gpu_perf['pure_infer_fps']} infer FPS / {gpu_perf['end_to_end_fps']} e2e FPS "
            f"| CPU={cpu_perf['end_to_end_fps']} FPS | Distant ExactR={acc_metrics['subsets']['distant_exact_recall']} "
            f"| F1={acc_metrics['exact_14_class']['f1']} | mAP50={acc_metrics['exact_14_class']['map50_12supp']}"
        )

    shutil.rmtree(tmp_work, ignore_errors=True)
    bat_end = check_ac_power()
    (STAGE4_DIR / "resolution_experiments.json").write_text(
        json.dumps({"group": "B_Input_Resolution_Experiments", "battery_start": bat_start, "battery_end": bat_end, "experiments": results}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        worker_infer_and_benchmark(sys.argv[2])
    else:
        main()
