import csv
import gc
import io
import json
import os
import subprocess
import time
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


def check_ac_and_hw():
    ps = (
        "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_Processor | Select-Object Name,CurrentClockSpeed,MaxClockSpeed | ConvertTo-Json"
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True)
    parts = [p.strip() for p in out.split("---")]
    bat = json.loads(parts[0]) if parts[0] else {}
    cpu = json.loads(parts[1]) if len(parts) > 1 and parts[1] else {}
    if isinstance(bat, list):
        bat = bat[0]
    if int(bat.get("BatteryStatus", 0)) != 2:
        raise RuntimeError(f"STOP: Not on AC power ({bat})")
    return {"battery": bat, "cpu": cpu}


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
        return {
            "status": "ok",
            "sample_count": len(samples),
            "summary": {
                "cpu_pct_mean": round(float(np.mean([s["cpu_pct"] for s in samples])), 2) if samples else 0.0,
                "cpu_pct_max": round(max(s["cpu_pct"] for s in samples), 2) if samples else 0.0,
                "our_gpu_max_pct_mean": round(float(np.mean([s["our_gpu_max_pct"] for s in samples])), 2) if samples else 0.0,
                "our_gpu_max_pct_peak": round(max(s["our_gpu_max_pct"] for s in samples), 2) if samples else 0.0,
                "other_gpu_sum_pct_mean": round(float(np.mean([s["other_gpu_sum_pct"] for s in samples])), 2) if samples else 0.0,
                "other_gpu_sum_pct_peak": round(max(s["other_gpu_sum_pct"] for s in samples), 2) if samples else 0.0,
                "avail_ram_min_mb": round(min(s["avail_ram_mb"] for s in samples), 1) if samples else 0.0,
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
    }


def main():
    duration_target_s = 305.0  # > 5 minutes cumulative inference
    hw_before = check_ac_and_hw()
    proc = psutil.Process(os.getpid())
    manifest = json.loads((RUN_DIR / "datasets" / "phase5_dataset_manifest.json").read_text(encoding="utf-8"))
    heldout = [v for v in manifest["videos"] if v["split"] == "phase5_heldout_validation"]

    # Build cyclic ordered path list across all 6 held-out Indian traffic videos (2,658 frames/cycle)
    frame_list = []
    for v in heldout:
        fdir = Path(v["frames_dir"])
        for idx in range(v["decoded_frame_count"]):
            frame_list.append((v["video_id"], idx, str(fdir / f"frame_{idx:04d}.bmp")))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(CACHE_DIR)})
    cm = core.compile_model(
        core.read_model(model=str(OV_XML), weights=str(OV_BIN)),
        device_name="GPU.0",
        config={"PERFORMANCE_HINT": "LATENCY", "GPU_HOST_TASK_PRIORITY": "HIGH", "GPU_QUEUE_PRIORITY": "HIGH"},
    )
    req = cm.create_infer_request()
    init_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    exec_devs = list(cm.get_property("EXECUTION_DEVICES"))
    if exec_devs != ["GPU.0"]:
        raise RuntimeError(f"CPU fallback detected: {exec_devs}")

    lb = LetterBox((640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    inp = np.empty((1, 3, 640, 640), dtype=np.float32)

    # Warmup 10 iters
    im0 = cv2.imread(frame_list[0][2])
    rgb0 = cv2.cvtColor(lb(image=im0), cv2.COLOR_BGR2RGB)
    np.multiply(np.transpose(rgb0, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
    for _ in range(10):
        _ = req.infer({0: inp})

    gpu_mem_before = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
    tp = TypeperfMonitor(RUN_DIR / "logs" / "typeperf_soak_300s.csv", os.getpid())
    tp.start()

    buckets = {i: {"inf": [], "pre": [], "post": [], "wall": [], "rss": []} for i in range(6)}
    all_inf, all_pre, all_post, all_wall = [], [], [], []
    spike_events = []

    t_start = time.perf_counter()
    cursor = 0
    total_frames = 0
    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= duration_target_s:
            break
        vid_id, fidx, fpath = frame_list[cursor % len(frame_list)]
        cursor += 1
        im = cv2.imread(fpath)

        tw0 = time.perf_counter()
        tp0 = time.perf_counter()
        rgb = cv2.cvtColor(lb(image=im), cv2.COLOR_BGR2RGB)
        np.multiply(np.transpose(rgb, (2, 0, 1)), 1.0 / 255.0, out=inp[0], dtype=np.float32)
        pre_ms = (time.perf_counter() - tp0) * 1000.0

        ti0 = time.perf_counter()
        raw = next(iter(req.infer({0: inp}).values()))
        inf_ms = (time.perf_counter() - ti0) * 1000.0

        tpo0 = time.perf_counter()
        arr = raw[0].T
        cids = arr[:, 4:].argmax(axis=1)
        sc = arr[np.arange(len(arr)), 4 + cids]
        m = sc > 0.10
        if np.any(m):
            af, sf = arr[m], sc[m]
            bcv = np.column_stack([af[:, 0] - af[:, 2] * 0.5, af[:, 1] - af[:, 3] * 0.5, af[:, 2], af[:, 3]]).tolist()
            idxs = cv2.dnn.NMSBoxes(bcv, sf.tolist(), 0.10, 0.60)
            if len(idxs) > 0:
                idxs = np.array(idxs).reshape(-1)[:1000]
                sel = af[idxs]
                _ = scale_boxes((640, 640), np.column_stack([sel[:, 0] - sel[:, 2] * 0.5, sel[:, 1] - sel[:, 3] * 0.5, sel[:, 0] + sel[:, 2] * 0.5, sel[:, 1] + sel[:, 3] * 0.5]).astype(np.float32), im.shape[:2])
        post_ms = (time.perf_counter() - tpo0) * 1000.0
        wall_ms = (time.perf_counter() - tw0) * 1000.0

        b_idx = min(5, int(elapsed // 60.0))
        buckets[b_idx]["inf"].append(inf_ms)
        buckets[b_idx]["pre"].append(pre_ms)
        buckets[b_idx]["post"].append(post_ms)
        buckets[b_idx]["wall"].append(wall_ms)
        if total_frames % 50 == 0:
            buckets[b_idx]["rss"].append(round(proc.memory_info().rss / 1024**2, 2))
        all_inf.append(inf_ms)
        all_pre.append(pre_ms)
        all_post.append(post_ms)
        all_wall.append(wall_ms)
        if inf_ms > 100.0:
            spike_events.append({"iter": total_frames, "elapsed_s": round(elapsed, 2), "video_id": vid_id, "frame": fidx, "inf_ms": round(inf_ms, 2)})
        total_frames += 1

    total_elapsed_s = round(time.perf_counter() - t_start, 3)
    tp_res = tp.stop()
    gpu_mem_after = core.get_property("GPU", "GPU_MEMORY_STATISTICS")
    hw_after = check_ac_and_hw()

    minute_summary = {}
    for b, d in sorted(buckets.items()):
        if not d["inf"]:
            continue
        minute_summary[f"minute_{b}_{b*60}_{(b+1)*60}s"] = {
            "frames": len(d["inf"]),
            "inference_ms": stats_ms(d["inf"]),
            "pipeline_fps_excl_disk": round(1000.0 / float(np.mean(d["wall"])), 3),
            "rss_mb_samples": d["rss"],
        }

    payload = {
        "purpose": "Sustained >=5-minute GPU thermal, memory-growth, and latency-drift soak test (cycling V1..V6 held-out frames)",
        "conf_threshold": 0.10,
        "execution_devices": exec_devs,
        "cpu_fallback_count": 0 if exec_devs == ["GPU.0"] else 1,
        "loaded_from_cache": str(cm.get_property("LOADED_FROM_CACHE")),
        "init_plus_compile_ms": init_ms,
        "elapsed_seconds": total_elapsed_s,
        "total_frames_inferred": total_frames,
        "dataset_cycles_completed": round(total_frames / len(frame_list), 2),
        "overall_inference_ms": stats_ms(all_inf),
        "overall_preprocess_ms": stats_ms(all_pre),
        "overall_postprocess_ms": stats_ms(all_post),
        "overall_pipeline_proc_ms": stats_ms(all_wall),
        "effective_pipeline_fps_excl_disk": round(1000.0 / float(np.mean(all_wall)), 3),
        "effective_wall_fps_incl_disk": round(total_frames / total_elapsed_s, 3),
        "spikes_gt_100ms": len(spike_events),
        "spikes_gt_150ms": sum(1 for s in spike_events if s["inf_ms"] > 150.0),
        "spike_events": spike_events[:50],
        "minute_by_minute": minute_summary,
        "gpu_memory_before": gpu_mem_before,
        "gpu_memory_after": gpu_mem_after,
        "rss_end_mb": round(proc.memory_info().rss / 1024**2, 2),
        "peak_wset_mb": round(getattr(proc.memory_info(), "peak_wset", 0) / 1024**2, 2),
        "hw_before": hw_before,
        "hw_after": hw_after,
        "typeperf": tp_res,
    }
    out_p = RUN_DIR / "benchmarks" / "gpu_telemetry.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("SOAK_DONE", total_frames, "frames in", total_elapsed_s, "s | mean_inf=", payload["overall_inference_ms"]["mean"], "max=", payload["overall_inference_ms"]["max"], "wall_fps=", payload["effective_wall_fps_incl_disk"], flush=True)
    del req
    del cm
    del core
    gc.collect()


if __name__ == "__main__":
    main()
