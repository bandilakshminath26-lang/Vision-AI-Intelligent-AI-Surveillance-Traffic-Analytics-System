import argparse
import csv
import gc
import hashlib
import io
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import openvino as ov
import psutil
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
OV_MODEL_DIR = PROJ / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
OV_XML = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.xml"
OV_BIN = OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.bin"
CACHE_DIR = RUN_DIR / "cache"

CLASS_NAMES = [
    "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler",
    "Two-wheeler", "LCV", "Mini-bus", "tempo-traveller", "bicycle", "Van", "Others",
]


def check_ac_and_hw():
    ps = (
        "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_Processor | Select-Object Name,CurrentClockSpeed,MaxClockSpeed | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json"
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True)
    parts = [p.strip() for p in out.split("---")]
    bat = json.loads(parts[0]) if parts[0] else {}
    cpu = json.loads(parts[1]) if len(parts) > 1 and parts[1] else {}
    gpu = json.loads(parts[2]) if len(parts) > 2 and parts[2] else {}
    if isinstance(bat, list):
        bat = bat[0]
    if int(bat.get("BatteryStatus", 0)) != 2:
        raise RuntimeError(f"STOP: Machine is NOT on AC power (BatteryStatus={bat})!")
    return {"battery": bat, "cpu": cpu, "gpu": gpu}


class GCMonitor:
    def __init__(self):
        self.events = []
        self._t0 = None
        self.cur_vid = ""
        self.cur_f = -1

    def _cb(self, phase, info):
        if phase == "start":
            self._t0 = time.perf_counter()
        elif phase == "stop" and self._t0 is not None:
            dt = (time.perf_counter() - self._t0) * 1000.0
            self._t0 = None
            self.events.append({
                "video": self.cur_vid,
                "frame": self.cur_f,
                "gen": info.get("generation", -1),
                "collected": info.get("collected", 0),
                "duration_ms": round(dt, 3),
            })

    def __enter__(self):
        gc.callbacks.append(self._cb)
        return self

    def __exit__(self, *args):
        if self._cb in gc.callbacks:
            gc.callbacks.remove(self._cb)


class TypeperfMonitor:
    def __init__(self, csv_path: Path, pid: int):
        self.csv_path = csv_path
        self.pid = pid
        self.proc = None

    def start(self):
        if self.csv_path.exists():
            self.csv_path.unlink()
        cmd = [
            "typeperf.exe", "-si", "1", "-f", "CSV", "-o", str(self.csv_path), "-y",
            r"\Processor(_Total)\% Processor Time",
            r"\Memory\Available MBytes",
            r"\Memory\Page Faults/sec",
            r"\GPU Engine(*)\Utilization Percentage",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.5)

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if not self.csv_path.exists():
            return {"status": "missing"}
        txt = self.csv_path.read_text(encoding="utf-8", errors="replace")
        reader = csv.reader(io.StringIO(txt))
        header = next(reader, None)
        if not header:
            return {"status": "empty"}
        cpu_i = next((i for i, h in enumerate(header) if "% Processor Time" in h), None)
        ram_i = next((i for i, h in enumerate(header) if "Available MBytes" in h), None)
        pf_i = next((i for i, h in enumerate(header) if "Page Faults/sec" in h), None)
        tag = f"pid_{self.pid}_"
        my_idxs = [i for i, h in enumerate(header) if "\\GPU Engine(" in h and tag in h]
        oth_idxs = [i for i, h in enumerate(header) if "\\GPU Engine(" in h and tag not in h]

        samples = []
        for r in reader:
            if len(r) < len(header):
                continue
            def _f(ix):
                if ix is None:
                    return 0.0
                try:
                    return float(r[ix])
                except Exception:
                    return 0.0
            my_g = [_f(i) for i in my_idxs]
            oth_g = [_f(i) for i in oth_idxs]
            samples.append({
                "ts": r[0],
                "cpu_pct": round(_f(cpu_i), 2),
                "avail_ram_mb": round(_f(ram_i), 1),
                "page_faults_per_sec": round(_f(pf_i), 1),
                "our_gpu_max_pct": round(max(my_g) if my_g else 0.0, 2),
                "other_gpu_sum_pct": round(sum(oth_g), 2),
            })
        if not samples:
            return {"status": "no_rows"}
        return {
            "status": "ok",
            "sample_count": len(samples),
            "summary": {
                "cpu_pct_mean": round(float(np.mean([s["cpu_pct"] for s in samples])), 2),
                "cpu_pct_max": round(max(s["cpu_pct"] for s in samples), 2),
                "our_gpu_max_pct_mean": round(float(np.mean([s["our_gpu_max_pct"] for s in samples])), 2),
                "our_gpu_max_pct_peak": round(max(s["our_gpu_max_pct"] for s in samples), 2),
                "other_gpu_sum_pct_mean": round(float(np.mean([s["other_gpu_sum_pct"] for s in samples])), 2),
                "other_gpu_sum_pct_peak": round(max(s["other_gpu_sum_pct"] for s in samples), 2),
                "avail_ram_min_mb": round(min(s["avail_ram_mb"] for s in samples), 1),
                "page_faults_mean": round(float(np.mean([s["page_faults_per_sec"] for s in samples])), 1),
            },
            "samples": samples,
        }


def stats_ms(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {}
    return {
        "count": int(a.size),
        "mean": round(float(np.mean(a)), 3),
        "median": round(float(np.median(a)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "p99": round(float(np.percentile(a, 99)), 3),
        "min": round(float(np.min(a)), 3),
        "max": round(float(np.max(a)), 3),
        "std": round(float(np.std(a)), 3),
        "sum_s": round(float(np.sum(a) / 1000.0), 3),
    }


def g4_decode(raw_out, orig_hw, conf_th, iou_th=0.60, max_det=1000):
    arr = raw_out[0].T
    cls_scores = arr[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(arr)), cls_ids]
    mask = scores > conf_th
    if not np.any(mask):
        return []
    arr_f = arr[mask]
    sc_f = scores[mask]
    cid_f = cls_ids[mask]
    boxes_cv = np.column_stack([
        arr_f[:, 0] - arr_f[:, 2] * 0.5,
        arr_f[:, 1] - arr_f[:, 3] * 0.5,
        arr_f[:, 2],
        arr_f[:, 3],
    ]).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes_cv, sc_f.tolist(), conf_th, iou_th)
    if len(idxs) == 0:
        return []
    idxs = np.array(idxs).reshape(-1)
    order = np.argsort(-sc_f[idxs], kind="stable")[:max_det]
    idxs = idxs[order]
    sel = arr_f[idxs]
    xyxy_lb = np.column_stack([
        sel[:, 0] - sel[:, 2] * 0.5,
        sel[:, 1] - sel[:, 3] * 0.5,
        sel[:, 0] + sel[:, 2] * 0.5,
        sel[:, 1] + sel[:, 3] * 0.5,
    ]).astype(np.float32)
    xyxy = scale_boxes((640, 640), xyxy_lb, orig_hw)
    dets = []
    for k in range(len(idxs)):
        cid = int(cid_f[idxs[k]])
        dets.append({
            "index": k,
            "class_id": cid,
            "class_name": CLASS_NAMES[cid],
            "confidence": round(float(sc_f[idxs[k]]), 5),
            "bbox_xyxy": [round(float(v), 2) for v in xyxy[k]],
        })
    return dets


def run_pass(conf_th: float):
    tag = f"conf{int(round(conf_th * 100)):03d}"
    hw_before = check_ac_and_hw()
    proc = psutil.Process(os.getpid())
    manifest = json.loads((RUN_DIR / "datasets" / "phase5_dataset_manifest.json").read_text(encoding="utf-8"))
    heldout = [v for v in manifest["videos"] if v["split"].startswith("phase5_heldout")]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(CACHE_DIR)})
    ov_model = core.read_model(model=str(OV_XML), weights=str(OV_BIN))
    compile_cfg = {
        "PERFORMANCE_HINT": "LATENCY",
        "GPU_HOST_TASK_PRIORITY": "HIGH",
        "GPU_QUEUE_PRIORITY": "HIGH",
    }
    cm = core.compile_model(ov_model, device_name="GPU.0", config=compile_cfg)
    req = cm.create_infer_request()
    load_plus_compile_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    exec_devs = list(cm.get_property("EXECUTION_DEVICES"))
    if exec_devs != ["GPU.0"]:
        raise RuntimeError(f"CPU fallback or unexpected device! EXECUTION_DEVICES={exec_devs}")

    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    inp = np.empty((1, 3, 640, 640), dtype=np.float32)

    # Cold first inference on V1 frame 0
    v1_f0 = cv2.imread(str(Path(heldout[0]["frames_dir"]) / "frame_0000.bmp"))
    t_c0 = time.perf_counter()
    limg = lb(image=v1_f0)
    rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
    np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
    raw0 = next(iter(req.infer({0: inp}).values()))
    _ = g4_decode(raw0, v1_f0.shape[:2], conf_th)
    cold_first_infer_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)

    # 10 warm-up iterations
    t_wu0 = time.perf_counter()
    for _ in range(10):
        _ = req.infer({0: inp})
    warmup_ms = round((time.perf_counter() - t_wu0) * 1000.0, 2)

    gpu_mem_before = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
    tp = TypeperfMonitor(RUN_DIR / "logs" / f"typeperf_{tag}.csv", os.getpid())
    tp.start()

    all_video_dets = {}
    per_video_bench = {}
    parity_hashes = {}
    all_pre, all_inf, all_post, all_wall = [], [], [], []

    t_pass0 = time.perf_counter()
    with GCMonitor() as gcm:
        for v in heldout:
            vid_id = v["video_id"]
            fdir = Path(v["frames_dir"])
            fc = v["decoded_frame_count"]
            gcm.cur_vid = vid_id

            # Load into sequential frame paths
            v_frames = []
            v_pre, v_inf, v_post, v_wall = [], [], [], []
            v_cls_counts = Counter()
            t_v0 = time.perf_counter()

            for idx in range(fc):
                gcm.cur_f = idx
                fp = fdir / f"frame_{idx:04d}.bmp"
                im = cv2.imread(str(fp))
                if idx == 0:
                    exp_sha = v["sample_frame_sha256"].get("0")
                    act_sha = hashlib.sha256(im.tobytes()).hexdigest()
                    if exp_sha and act_sha != exp_sha:
                        raise RuntimeError(f"Parity error on {vid_id} frame 0!")

                t0 = time.perf_counter()
                tp0 = time.perf_counter()
                limg = lb(image=im)
                rgb = cv2.cvtColor(limg, cv2.COLOR_BGR2RGB)
                np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
                pre_ms = (time.perf_counter() - tp0) * 1000.0

                if idx == 0:
                    parity_hashes[vid_id] = {
                        "bgr_sha256": hashlib.sha256(im.tobytes()).hexdigest(),
                        "nchw_f32_sha256": hashlib.sha256(inp.tobytes()).hexdigest(),
                    }

                ti0 = time.perf_counter()
                raw = next(iter(req.infer({0: inp}).values()))
                inf_ms = (time.perf_counter() - ti0) * 1000.0

                tpo0 = time.perf_counter()
                dets = g4_decode(raw, im.shape[:2], conf_th=conf_th, iou_th=0.60, max_det=1000)
                post_ms = (time.perf_counter() - tpo0) * 1000.0
                wall_ms = (time.perf_counter() - t0) * 1000.0

                for d in dets:
                    v_cls_counts[d["class_name"]] += 1

                v_pre.append(pre_ms)
                v_inf.append(inf_ms)
                v_post.append(post_ms)
                v_wall.append(wall_ms)
                all_pre.append(pre_ms)
                all_inf.append(inf_ms)
                all_post.append(post_ms)
                all_wall.append(wall_ms)

                v_frames.append({
                    "video_id": vid_id,
                    "frame_index": idx,
                    "detection_count": len(dets),
                    "preprocess_ms": round(pre_ms, 3),
                    "inference_ms": round(inf_ms, 3),
                    "postprocess_ms": round(post_ms, 3),
                    "total_proc_ms": round(wall_ms, 3),
                    "detections": dets,
                })

            v_wall_s = round(time.perf_counter() - t_v0, 3)
            all_video_dets[vid_id] = {
                "video_id": vid_id,
                "split": v["split"],
                "processed_wh": [v["processed_width"], v["processed_height"]],
                "frame_count": fc,
                "total_detections": sum(v_cls_counts.values()),
                "class_counts": dict(v_cls_counts),
                "frames": v_frames,
            }
            per_video_bench[vid_id] = {
                "frame_count": fc,
                "total_detections": sum(v_cls_counts.values()),
                "avg_dets_per_frame": round(sum(v_cls_counts.values()) / max(1, fc), 2),
                "preprocess_ms": stats_ms(v_pre),
                "inference_ms": stats_ms(v_inf),
                "postprocess_ms": stats_ms(v_post),
                "pipeline_proc_ms": stats_ms(v_wall),
                "wall_with_bmp_read_s": v_wall_s,
                "effective_pipeline_fps_excl_disk": round(1000.0 / float(np.mean(v_wall)), 3),
                "effective_wall_fps_incl_disk": round(fc / v_wall_s, 3),
            }
            print(f"[{tag}] {vid_id:25s} | fc={fc:3d} dets={sum(v_cls_counts.values()):5d} | inf_mean={np.mean(v_inf):.2f}ms med={np.median(v_inf):.2f} p95={np.percentile(v_inf,95):.2f} max={np.max(v_inf):.2f} | pipe_fps={per_video_bench[vid_id]['effective_pipeline_fps_excl_disk']:.2f}", flush=True)

    total_wall_s = round(time.perf_counter() - t_pass0, 3)
    tp_res = tp.stop()
    gpu_mem_after = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
    hw_after = check_ac_and_hw()

    det_payload = {
        "conf_threshold": conf_th,
        "iou_threshold": 0.60,
        "agnostic_nms": True,
        "max_det": 1000,
        "execution_devices": exec_devs,
        "precision_hint": str(cm.get_property("INFERENCE_PRECISION_HINT")),
        "loaded_from_cache": str(cm.get_property("LOADED_FROM_CACHE")),
        "input_parity_sha256": parity_hashes,
        "videos": all_video_dets,
    }
    (RUN_DIR / "detections" / f"detections_{tag}.json").write_text(json.dumps(det_payload), encoding="utf-8")

    bench_payload = {
        "conf_threshold": conf_th,
        "total_frames_processed": len(all_inf),
        "execution_devices": exec_devs,
        "cpu_fallback_count": 0 if exec_devs == ["GPU.0"] else 1,
        "precision_hint": str(cm.get_property("INFERENCE_PRECISION_HINT")),
        "loaded_from_cache": str(cm.get_property("LOADED_FROM_CACHE")),
        "model_load_plus_compile_ms": load_plus_compile_ms,
        "cold_first_infer_ms": cold_first_infer_ms,
        "warmup_10_iters_ms": warmup_ms,
        "cumulative_wall_with_disk_s": total_wall_s,
        "cumulative_effective_wall_fps": round(len(all_inf) / total_wall_s, 3),
        "cumulative_effective_pipeline_fps_excl_disk": round(1000.0 / float(np.mean(all_wall)), 3),
        "overall_preprocess_ms": stats_ms(all_pre),
        "overall_inference_ms": stats_ms(all_inf),
        "overall_postprocess_ms": stats_ms(all_post),
        "overall_pipeline_proc_ms": stats_ms(all_wall),
        "spikes_gt_100ms": int(sum(1 for x in all_inf if x > 100.0)),
        "spikes_gt_150ms": int(sum(1 for x in all_inf if x > 150.0)),
        "gc_events_count": len(gcm.events),
        "gc_total_pause_ms": round(sum(e["duration_ms"] for e in gcm.events), 3),
        "process_memory_end": {
            "rss_mb": round(proc.memory_info().rss / 1024**2, 2),
            "peak_wset_mb": round(getattr(proc.memory_info(), "peak_wset", 0) / 1024**2, 2),
            "avail_ram_mb": round(psutil.virtual_memory().available / 1024**2, 1),
        },
        "gpu_memory_before": gpu_mem_before,
        "gpu_memory_after": gpu_mem_after,
        "hw_before": hw_before,
        "hw_after": hw_after,
        "typeperf": tp_res,
        "per_video": per_video_bench,
    }
    (RUN_DIR / "benchmarks" / f"gpu_benchmark_{tag}.json").write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")
    print(f"SAVED {tag}: overall inf_mean={bench_payload['overall_inference_ms']['mean']}ms, med={bench_payload['overall_inference_ms']['median']}ms, p95={bench_payload['overall_inference_ms']['p95']}ms, max={bench_payload['overall_inference_ms']['max']}ms, wall_fps={bench_payload['cumulative_effective_wall_fps']}", flush=True)
    del req
    del cm
    del ov_model
    del core
    gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, required=True)
    args = ap.parse_args()
    run_pass(args.conf)
