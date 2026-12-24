import hashlib
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import psutil
import torch
import ultralytics
from ultralytics.trackers.byte_tracker import BYTETracker

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
FRAMES_ROOT = RUN_DIR / "datasets" / "validation_splits" / "frames"

OV_MODEL_DIR = PROJ / "evaluation" / "uvh26" / "intel_gpu" / "UVH-26-MV-YOLOv11-S_openvino_model"
SRC_PT = PROJ / "models" / "uvh26" / "weights" / "YOLOv11-S" / "UVH-26-MV-YOLOv11-S.pt"

VIDEO_SPECS = [
    {
        "video_id": "REF_P34_highway",
        "split": "phase3_4_reference_baseline",
        "used_in_phase3_4": True,
        "path": PROJ / "datasets/uploaded_media/videos/1796829077_13269027_3840_2160_30fps.mp4",
        "duplicate_paths_in_datasets": [
            "datasets/uploaded_media/videos/1796828791_13269027_3840_2160_30fps.mp4",
        ],
        "target_size_wh": (960, 540),
        "scenario": "Reference Daytime Highway (Phase 3/4 Anchor)",
        "scenarios_covered": ["Highway", "Distant"],
        "lighting_condition": "Daylight (clear)",
        "weather_condition": "Dry/clear",
        "camera_viewpoint": "Elevated overpass looking down multi-lane highway",
        "extract_frames": False,
    },
    {
        "video_id": "V1_urban_gantry",
        "split": "phase5_heldout_validation",
        "used_in_phase3_4": False,
        "path": PROJ / "datasets/uploaded_media/videos/1796475786_13654799_1920_1080_30fps.mp4",
        "duplicate_paths_in_datasets": [
            "datasets/uploaded_media/videos/1796564971_13654799_1920_1080_30fps.mp4",
            "datasets/uploaded_media/videos/1796823284_13654799_1920_1080_30fps.mp4",
        ],
        "target_size_wh": (960, 540),
        "scenario": "Scenario A (Urban arterial traffic) + Scenario F (Distant vehicles)",
        "scenarios_covered": ["Urban", "Distant"],
        "lighting_condition": "Daylight (sunlit + tree/building shadows)",
        "weather_condition": "Dry/clear",
        "camera_viewpoint": "Elevated pedestrian bridge / flyover looking down urban arterial with yellow height gantry",
        "extract_frames": True,
    },
    {
        "video_id": "V2_highway_street_60fps",
        "split": "phase5_heldout_validation",
        "used_in_phase3_4": False,
        "path": PROJ / "datasets/uploaded_media/videos/1796823420_14571103_3840_2160_60fps.mp4",
        "duplicate_paths_in_datasets": [],
        "target_size_wh": (960, 540),
        "scenario": "Scenario B (Highway / multi-lane fast road) + high-frame-rate motion",
        "scenarios_covered": ["Highway", "Distant"],
        "lighting_condition": "Daylight (overcast)",
        "weather_condition": "Overcast, minor damp road shoulder patches (no active rain)",
        "camera_viewpoint": "Street-level eye-height view of fast-moving LCV, heavy truck, cars, and 2-wheelers",
        "extract_frames": True,
    },
    {
        "video_id": "V3_dense_auto_junction",
        "split": "phase5_heldout_validation",
        "used_in_phase3_4": False,
        "path": PROJ / "datasets/uploaded_media/videos/1796828468_13275503_3840_2160_30fps.mp4",
        "duplicate_paths_in_datasets": [
            "datasets/uploaded_media/videos/1796913707_13275503_3840_2160_30fps.mp4",
        ],
        "target_size_wh": (960, 540),
        "scenario": "Scenario C (Dense intersection / auto-rickshaw bottleneck) + Scenario A (Urban)",
        "scenarios_covered": ["Dense_Intersection", "Urban"],
        "lighting_condition": "Daylight (bright sunlight, bridge shadow band)",
        "weather_condition": "Dry/clear",
        "camera_viewpoint": "Elevated foot-overbridge view packed with tandem auto-rickshaws, taxis, SUVs, 2W, pedestrians",
        "extract_frames": True,
    },
    {
        "video_id": "V4_portrait_highway",
        "split": "phase5_heldout_validation",
        "used_in_phase3_4": False,
        "path": PROJ / "datasets/uploaded_media/videos/1796823548_15035729_2160_3840_30fps.mp4",
        "duplicate_paths_in_datasets": [
            "datasets/uploaded_media/videos/1796823640_15035729_2160_3840_30fps.mp4",
        ],
        "target_size_wh": (540, 960),
        "scenario": "Scenario B (Highway / multi-lane elevated road) + Scenario F (Distant vehicles, 9:16 portrait)",
        "scenarios_covered": ["Highway", "Distant"],
        "lighting_condition": "Daylight (hazy bright sky)",
        "weather_condition": "Dry/hazy",
        "camera_viewpoint": "Portrait 9:16 elevated flyover view with buses, LCVs, trucks, taxis, motorcycles, distant horizon",
        "extract_frames": True,
    },
    {
        "video_id": "V5_portrait_dense_market",
        "split": "phase5_heldout_validation",
        "used_in_phase3_4": False,
        "path": PROJ / "datasets/uploaded_media/videos/1796828350_14386292_2160_3840_30fps.mp4",
        "duplicate_paths_in_datasets": [],
        "target_size_wh": (540, 960),
        "scenario": "Scenario C (Dense market street intersection) + Scenario A (Urban + heavy pedestrian mix, 9:16)",
        "scenarios_covered": ["Dense_Intersection", "Urban"],
        "lighting_condition": "Daylight (partly shaded market street)",
        "weather_condition": "Dry/clear",
        "camera_viewpoint": "Portrait 9:16 elevated view looking down congested street packed with pedestrians, autos, 2W, cars",
        "extract_frames": True,
    },
    {
        "video_id": "V6_indian_street_closeup",
        "split": "phase5_heldout_validation",
        "used_in_phase3_4": False,
        "path": PROJ / "datasets/sample_videos/multi_vehicle_indian_street_gt.mp4",
        "duplicate_paths_in_datasets": [],
        "target_size_wh": (960, 576),
        "scenario": "Scenario A (Urban street close-up, cargo 3W + passenger auto + MPV/cars)",
        "scenarios_covered": ["Urban"],
        "lighting_condition": "Daylight (bright sun)",
        "weather_condition": "Dry/clear",
        "camera_viewpoint": "Street-level close rear-quarter view showing cargo three-wheeler, passenger auto, MPV/SUV, cars",
        "extract_frames": True,
    },
    {
        "video_id": "V7_overhead_sparse_road",
        "split": "phase5_heldout_validation_control",
        "used_in_phase3_4": False,
        "path": PROJ / "datasets/sample_videos/real_traffic_sample.mp4",
        "duplicate_paths_in_datasets": [],
        "target_size_wh": (768, 432),
        "scenario": "Sparse Overhead Road / Empty-Frame False-Positive Control",
        "scenarios_covered": ["Sparse_Control"],
        "lighting_condition": "Daylight / Diffuse",
        "weather_condition": "Dry",
        "camera_viewpoint": "Top-down vertical camera facing empty road asphalt with occasional isolated passing sedans",
        "extract_frames": True,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def compute_letterbox_params(src_wh, dst_wh=640):
    w, h = src_wh
    r = min(dst_wh / h, dst_wh / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (dst_wh - new_w) / 2.0, (dst_wh - new_h) / 2.0
    return {
        "scale_ratio": round(r, 6),
        "unpadded_wh": [new_w, new_h],
        "pad_lr_tb": [round(dw, 2), round(dw, 2), round(dh, 2), round(dh, 2)],
        "input_wh": [dst_wh, dst_wh],
    }


def main():
    ps_cmd = (
        "Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_Processor | Select-Object Name,CurrentClockSpeed,MaxClockSpeed | ConvertTo-Json;"
        "Write-Output '---';"
        "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json"
    )
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True)
    parts = [p.strip() for p in out.split("---")]
    wmi_info = {
        "battery": json.loads(parts[0]) if parts[0] else None,
        "cpu": json.loads(parts[1]) if len(parts) > 1 and parts[1] else None,
        "gpu": json.loads(parts[2]) if len(parts) > 2 and parts[2] else None,
    }
    import lap
    disk = shutil.disk_usage(str(PROJ))
    vm = psutil.virtual_memory()
    core = ov.Core()
    env_doc = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "openvino_version": ov.__version__,
        "openvino_available_devices": core.available_devices,
        "ultralytics_version": ultralytics.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "bytetrack_impl": f"{BYTETracker.__module__}.{BYTETracker.__name__}",
        "lap_version": getattr(lap, "__version__", "unknown"),
        "wmi_hardware": wmi_info,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "isolated_cache_dir": str(RUN_DIR / "cache"),
        "uvh26_pt_sha256": sha256_file(SRC_PT),
    }
    (RUN_DIR / "reports" / "phase5_environment.json").write_text(json.dumps(env_doc, indent=2), encoding="utf-8")

    # Save exact locked Phase 5 configuration (Phase 4 winning stack)
    cfg_doc = {
        "phase5_candidate_name": "Phase4_Winning_Stack_G4_D4_B4d_S4a",
        "detector": {
            "model_name": "UVH-26-MV-YOLOv11-S",
            "format": "OpenVINO IR FP16",
            "xml_path": str(OV_MODEL_DIR / "UVH-26-MV-YOLOv11-S.xml"),
            "device": "GPU.0",
            "input_shape": [1, 3, 640, 640],
            "compile_config": {
                "PERFORMANCE_HINT": "LATENCY",
                "GPU_HOST_TASK_PRIORITY": "HIGH",
                "GPU_QUEUE_PRIORITY": "HIGH",
            },
            "nms": {"iou": 0.60, "agnostic_nms": True, "max_det": 1000, "backend": "cv2.dnn.NMSBoxes"},
            "conf_experiments": [0.10, 0.15],
        },
        "duplicate_suppression": {
            "rule": "D4_GeoPlusTemporal",
            "same_nested_ios": 0.80,
            "same_nested_iou": 0.44,
            "same_nested_max_ar": 0.80,
            "same_nested_conf_gap": 0.04,
            "cross_group_iou": 0.48,
            "cross_other_iou": 0.54,
            "temporal_orphan_conf_lt": 0.22,
            "temporal_overlap_iou": 0.45,
            "temporal_match_iou": 0.35,
        },
        "bytetrack_B4d": {
            "track_high_thresh": 0.25,
            "track_low_thresh": 0.10,
            "new_track_thresh": 0.25,
            "track_buffer": 45,
            "match_thresh": 0.85,
            "fuse_score": True,
        },
        "classification_stabilization": {
            "strategy": "S4a_MinObs3_ConfVote",
            "min_obs": 3,
            "score_weight": "conf_squared_cumulative",
            "switch_hysteresis": 1.15,
        },
    }
    cfg_bytes = json.dumps(cfg_doc, sort_keys=True, indent=2).encode("utf-8")
    cfg_doc["config_sha256"] = hashlib.sha256(cfg_bytes).hexdigest().upper()
    (RUN_DIR / "config" / "phase5_configuration.json").write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")

    # Build source manifest & extract standardized frames once for parity
    manifest_entries = []
    for spec in VIDEO_SPECS:
        vp = spec["path"]
        file_sha = sha256_file(vp)
        cap = cv2.VideoCapture(str(vp))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_fps = float(cap.get(cv2.CAP_PROP_FPS))
        header_fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tw, th = spec["target_size_wh"]

        decoded_count = 0
        resize_times_ms = []
        sample_hashes = {}
        extract_s = 0.0
        v_dir = FRAMES_ROOT / spec["video_id"]

        if spec["extract_frames"]:
            v_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                tr0 = time.perf_counter()
                if (frame.shape[1], frame.shape[0]) != (tw, th):
                    proc = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
                else:
                    proc = frame
                resize_times_ms.append((time.perf_counter() - tr0) * 1000.0)
                out_f = v_dir / f"frame_{decoded_count:04d}.bmp"
                cv2.imwrite(str(out_f), proc)
                if decoded_count in (0, 10, 50, 100):
                    sample_hashes[str(decoded_count)] = hashlib.sha256(proc.tobytes()).hexdigest()
                decoded_count += 1
            extract_s = round(time.perf_counter() - t0, 3)
        else:
            decoded_count = header_fc
        cap.release()

        dur_s = round(decoded_count / orig_fps, 2) if orig_fps > 0 else 0.0
        entry = {
            "video_id": spec["video_id"],
            "split": spec["split"],
            "used_in_phase3_4": spec["used_in_phase3_4"],
            "filename": vp.name,
            "source_path": str(vp.relative_to(PROJ)),
            "duplicate_paths_in_datasets": spec["duplicate_paths_in_datasets"],
            "sha256": file_sha,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "original_fps": round(orig_fps, 3),
            "header_frame_count": header_fc,
            "decoded_frame_count": decoded_count,
            "duration_seconds": dur_s,
            "processed_width": tw,
            "processed_height": th,
            "resize_method": "cv2.INTER_AREA" if (orig_w, orig_h) != (tw, th) else "native_no_resize",
            "letterbox_params": compute_letterbox_params((tw, th), 640),
            "extraction_and_resize_seconds": extract_s,
            "mean_decode_plus_resize_ms": round(float(np.mean(resize_times_ms)), 3) if resize_times_ms else 0.0,
            "sample_frame_sha256": sample_hashes,
            "traffic_scenario": spec["scenario"],
            "scenarios_covered": spec["scenarios_covered"],
            "lighting_condition": spec["lighting_condition"],
            "weather_condition": spec["weather_condition"],
            "camera_viewpoint": spec["camera_viewpoint"],
            "frames_dir": str(v_dir) if spec["extract_frames"] else None,
        }
        manifest_entries.append(entry)
        print(f"PREPARED {spec['video_id']:24s} | {orig_w}x{orig_h}->{tw}x{th} | fc={decoded_count:3d} ({dur_s:5.2f}s) | ext={extract_s}s")

    heldout_india = [e for e in manifest_entries if e["split"] == "phase5_heldout_validation"]
    heldout_all = [e for e in manifest_entries if e["split"].startswith("phase5_heldout")]
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase3_4_reference_count": 1,
        "heldout_indian_traffic_count": len(heldout_india),
        "heldout_total_count_with_control": len(heldout_all),
        "heldout_indian_traffic_frames": sum(e["decoded_frame_count"] for e in heldout_india),
        "heldout_indian_traffic_duration_s": round(sum(e["duration_seconds"] for e in heldout_india), 2),
        "heldout_all_frames": sum(e["decoded_frame_count"] for e in heldout_all),
        "heldout_all_duration_s": round(sum(e["duration_seconds"] for e in heldout_all), 2),
        "unavailable_scenarios": {
            "Scenario D — Night traffic": "NOT AVAILABLE in project datasets (all available videos are daytime lighting, mean luma 96.6-136.8).",
            "Scenario E — Rain / difficult visibility": "NOT AVAILABLE in project datasets (V2 is overcast with dry/damp patches, no active rain, fog, headlight glare, or water droplets).",
            "Clip duration >=30-60s": "Partially met: V7 sparse control is 30.16s, whereas Indian traffic clips V1..V6 are 5.00s-20.83s.",
        },
        "videos": manifest_entries,
    }
    (RUN_DIR / "datasets" / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (RUN_DIR / "datasets" / "phase5_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("MANIFEST WRITTEN. Held-out total frames:", manifest["heldout_all_frames"])

if __name__ == "__main__":
    main()
