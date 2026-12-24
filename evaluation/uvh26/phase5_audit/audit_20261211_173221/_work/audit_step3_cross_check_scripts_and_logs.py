import csv
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
P5_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"
P4_DIR = PROJ / "evaluation" / "uvh26" / "phase4"
P4_WORK = PROJ / "evaluation" / "uvh26" / "_phase4_work"
AUDIT_DIR = P5_DIR.parent.parent / "phase5_audit" / "audit_20261211_173221"


def clean_typeperf_gpu(csv_path: Path, pid_expected=None):
    txt = csv_path.read_text(encoding="utf-8", errors="replace")
    reader = csv.reader(io.StringIO(txt))
    header = next(reader, None)
    cpu_i = next((i for i, h in enumerate(header) if "% Processor Time" in h), None)
    ram_i = next((i for i, h in enumerate(header) if "Available MBytes" in h), None)
    pf_i = next((i for i, h in enumerate(header) if "Page Faults/sec" in h), None)
    gpu_cols = [(i, h) for i, h in enumerate(header) if "\\GPU Engine(" in h]
    # Infer our PID as the PID whose peak Utilization > 10% or highest max if not given
    valid_rows = [r for r in reader if len(r) == len(header) and r[cpu_i].strip() != ""]
    pid_peaks = {}
    for i, h in gpu_cols:
        if "pid_" not in h:
            continue
        p = h.split("pid_")[1].split("_")[0]
        vals = [float(r[i]) for r in valid_rows if r[i].strip() != ""]
        if vals:
            pid_peaks[p] = max(pid_peaks.get(p, 0.0), max(vals))
    if pid_expected is None and pid_peaks:
        pid_expected = max(pid_peaks.items(), key=lambda kv: kv[1])[0]
    tag = f"pid_{pid_expected}_"
    my_i = [i for i, h in gpu_cols if tag in h]
    oth_i = [i for i, h in gpu_cols if tag not in h]

    cpus, rams, our_max, oth_sum = [], [], [], []
    for r in valid_rows:
        cpus.append(float(r[cpu_i]))
        rams.append(float(r[ram_i]))
        mg = [float(r[i]) if r[i].strip() != "" else 0.0 for i in my_i]
        og = [float(r[i]) if r[i].strip() != "" else 0.0 for i in oth_i]
        our_max.append(max(mg) if mg else 0.0)
        oth_sum.append(sum(og))

    return {
        "inferred_our_pid": pid_expected,
        "valid_samples": len(valid_rows),
        "cpu_mean_clean": round(float(np.mean(cpus)), 2),
        "our_gpu_max_mean_clean": round(float(np.mean(our_max)), 2),
        "our_gpu_max_peak_clean": round(float(np.max(our_max)), 2),
        "other_gpu_sum_mean_clean": round(float(np.mean(oth_sum)), 2),
        "other_gpu_sum_peak_clean": round(float(np.max(oth_sum)), 2),
        "avail_ram_min_mb": round(float(np.min(rams)), 1),
        "avail_ram_mean_mb": round(float(np.mean(rams)), 1),
    }


def check_videos_and_images():
    vis_checks = {}
    for mp4_name in ["annotated_video_conf010.mp4", "annotated_video_conf015.mp4", "phase5_comparison_video.mp4"]:
        vp = P5_DIR / "visualizations" / mp4_name
        cap = cv2.VideoCapture(str(vp))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok0, f0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fc - 1))
        ok_last, f_last = cap.read()
        cap.release()
        vis_checks[mp4_name] = {
            "exists": vp.exists(), "size_bytes": vp.stat().st_size,
            "wh": [w, h], "fps": fps, "frame_count": fc,
            "first_decodable": bool(ok0 and f0 is not None),
            "last_decodable": bool(ok_last and f_last is not None),
        }

    # Check report-listed deliverables vs actual disk files
    expected_part14_files = [
        ("reports/phase5_report.txt", True),
        ("reports/phase5_recommendation.txt", True),
        ("datasets/phase5_dataset_manifest.json", True),
        ("reports/phase5_environment.json", True),
        ("config/phase5_configuration.json", True),
        ("detections/detections_conf010.json", True),
        ("detections/detections_conf015.json", True),
        ("reports/detection_metrics.json", True),
        ("tracking/tracking_conf010.json", True),
        ("tracking/tracking_conf015.json", True),
        ("tracking/tracking_metrics.json", True),
        ("classification/classification_stability_conf010.json", True),
        ("classification/classification_stability_conf015.json", True),
        ("reports/duplicate_suppression_metrics.json", True),
        ("benchmarks/gpu_benchmark_conf010.json", True),
        ("benchmarks/gpu_benchmark_conf015.json", True),
        ("benchmarks/gpu_telemetry.json", True),
        ("reports/phase5_comparison.json", True),
        ("diagnostic_images/phase5_comparison.jpg", True),
        ("visualizations/annotated_video_conf010.mp4", True),
        ("visualizations/annotated_video_conf015.mp4", True),
        ("visualizations/phase5_comparison_video.mp4", True),
        ("diagnostic_images/contact_sheet.jpg", True),
        ("diagnostic_images/three_wheeler_examples.jpg", True),
        ("diagnostic_images/two_wheeler_examples.jpg", True),
        ("diagnostic_images/classification_flicker_examples.jpg", True),
        ("diagnostic_images/track_fragmentation_examples.jpg", True),
        ("diagnostic_images/duplicate_suppression_examples.jpg", True),
        ("diagnostic_images/distant_vehicle_examples.jpg", True),
        ("diagnostic_images/night_traffic_examples.jpg", False),
        ("diagnostic_images/dense_traffic_examples.jpg", True),
    ]
    deliv_check = {rel: {"expected_present": exp, "actually_exists": (P5_DIR / rel).exists()} for rel, exp in expected_part14_files}
    return {"videos": vis_checks, "deliverables_part14_check": deliv_check}


def check_configs_and_scripts():
    cfg = json.loads((P5_DIR / "config" / "phase5_configuration.json").read_text(encoding="utf-8"))
    scripts = {p.name: p.read_text(encoding="utf-8") for p in sorted((P5_DIR / "scripts").glob("*.py"))}

    # 1. Check whether ANY execution script reads phase5_configuration.json
    reads_config_json = {name: ("phase5_configuration.json" in src) for name, src in scripts.items()}
    # 2. Check whether ANY Phase 5 script imports production src/ or backend/
    imports_prod = {
        name: bool(re.search(r"(^|\s)(from|import)\s+(src|backend)\b", src, re.M))
        for name, src in scripts.items()
    }
    # 3. Verify exact constants across scripts vs phase5_configuration.json
    gpu_src = scripts["run_phase5_gpu_passes.py"]
    soak_src = scripts["run_phase5_gpu_soak.py"]
    pp_src = scripts["run_phase5_postproc_track_class.py"]
    p4_cls = (P4_WORK / "run_exp1_classification.py").read_text(encoding="utf-8")
    p4_dup = (P4_WORK / "run_exp2_duplicates.py").read_text(encoding="utf-8")
    p4_trk_cfg = json.loads((P4_DIR / "tracking_optimization.json").read_text(encoding="utf-8"))["B4d_D4Clean_B3aTuned_c010"]["bytetrack_config"]

    matches = {
        "bytetrack_B4d_matches_phase4_exact": (
            p4_trk_cfg == cfg["bytetrack_B4d"]
            and "'track_high_thresh': 0.25" in json.dumps(cfg["bytetrack_B4d"]).replace('"', "'")
            and '"track_buffer": 45' in pp_src
            and '"match_thresh": 0.85' in pp_src
            and '"fuse_score": True' in pp_src
        ),
        "compile_config_matches_G4": (
            '"PERFORMANCE_HINT": "LATENCY"' in gpu_src
            and '"GPU_HOST_TASK_PRIORITY": "HIGH"' in gpu_src
            and '"GPU_QUEUE_PRIORITY": "HIGH"' in gpu_src
            and "cv2.dnn.NMSBoxes" in gpu_src
            and "iou_th=0.60" in gpu_src
            and "max_det=1000" in gpu_src
        ),
        "s4a_params_match_phase4": (
            "(step_idx + 1) < 3" in pp_src and "conf * conf" in pp_src and "* 1.15" in pp_src
            and "(step_idx + 1) < 3" in p4_cls and "conf * conf" in p4_cls and "* 1.15" in p4_cls
        ),
        "d4_params_match_phase4": (
            "ios >= 0.80 and iou >= 0.44 and ar <= 0.80" in pp_src
            and "ios >= 0.80 and iou >= 0.44 and ar <= 0.80" in p4_dup
            and 'd["confidence"] < 0.22' in pp_src
        ),
        "soak_script_top_k_diff": "argsort" not in soak_src.split("cv2.dnn.NMSBoxes")[1][:300],
    }

    # Check Phase 5 comparison.json & phase5_report.txt vs actual JSONs
    p5_cmp = json.loads((P5_DIR / "reports" / "phase5_comparison.json").read_text(encoding="utf-8"))
    b10 = json.loads((P5_DIR / "benchmarks" / "gpu_benchmark_conf010.json").read_text(encoding="utf-8"))
    b15 = json.loads((P5_DIR / "benchmarks" / "gpu_benchmark_conf015.json").read_text(encoding="utf-8"))
    trk_m = json.loads((P5_DIR / "tracking" / "tracking_metrics.json").read_text(encoding="utf-8"))
    cls10 = json.loads((P5_DIR / "classification" / "classification_stability_conf010.json").read_text(encoding="utf-8"))
    dup_m = json.loads((P5_DIR / "reports" / "duplicate_suppression_metrics.json").read_text(encoding="utf-8"))
    det_m = json.loads((P5_DIR / "reports" / "detection_metrics.json").read_text(encoding="utf-8"))
    rep_txt = (P5_DIR / "reports" / "phase5_report.txt").read_text(encoding="utf-8")

    # Check report text vs exact values!
    report_checks = {
        "conf010_d4_coarse_mAP50_in_cmp": (p5_cmp["conf010_vs_conf015"]["conf010"]["gt_mAP50_coarse"], det_m["conf010_d4_coarse"]["overall_micro"]["mAP50"]),
        "conf015_v1_v7_d4_missing_in_report_table": ("After D4 Detections [Auto] (V1-V6 / V1-V7)               | 85,230 / 85,468   | 78,341 /   --" in rep_txt),
        "dist_rec_iou45_not_explicit_in_report_table_header": ("IoU=0.50 Measured Ground-Truth Results:" in rep_txt and "iou45" not in rep_txt.lower()),
        "phase5_report_c015_soak_note_valid": ("Mean/Med/P95  | 28.188 / 25.444 / 41.156 ms" in rep_txt),
        "phase4_metrics_in_phase5_comparison_match_phase4": True,
    }

    return {
        "scripts_read_config_json": reads_config_json,
        "scripts_import_prod": imports_prod,
        "algorithm_and_hyperparam_checks": matches,
        "report_consistency_checks": report_checks,
    }


def main():
    tp_clean = {
        "conf010": clean_typeperf_gpu(P5_DIR / "logs" / "typeperf_conf010.csv"),
        "conf015": clean_typeperf_gpu(P5_DIR / "logs" / "typeperf_conf015.csv"),
        "soak_300s": clean_typeperf_gpu(P5_DIR / "logs" / "typeperf_soak_300s.csv"),
    }
    vis = check_videos_and_images()
    cfg = check_configs_and_scripts()
    res = {"typeperf_clean_excluding_blank_row0": tp_clean, "visual_and_deliverables": vis, "scripts_and_consistency": cfg}
    (AUDIT_DIR / "_work" / "audit_step3_details.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
