"""Phase 6 Stage 7 Step 3b: Exploratory REF_P34 Check, CPU Fallback Verification & Full JSON Table Dump."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[5]
PHASE6_DIR = PROJ_ROOT / "evaluation" / "uvh26" / "phase6"
STAGE1_DIR = PHASE6_DIR / "annotations"
STAGE4_DIR = PHASE6_DIR / "stage4"
STAGE5_WORK = PHASE6_DIR / "_work" / "stage5"
STAGE7_DIR = PHASE6_DIR / "stage7"

sys.path.insert(0, str(STAGE5_WORK))
from isolated_candidate_pipeline import ExperimentalUVH26Pipeline  # noqa: E402

UVH26_LAND_XML = STAGE4_DIR / "experimental_models" / "ov_fp16_h544_w960" / "UVH-26-MV-YOLOv11-S.xml"
UVH26_PORT_XML = STAGE4_DIR / "experimental_models" / "ov_fp16_h960_w544" / "UVH-26-MV-YOLOv11-S.xml"
OV_CACHE = STAGE4_DIR / "experimental_models" / "ov_cache"
REF_P34_MP4 = PROJ_ROOT / "datasets" / "uploaded_media" / "videos" / "1796829077_13269027_3840_2160_30fps.mp4"


def main() -> None:
    gt_data = json.loads((STAGE1_DIR / "phase6_detection_gt_v1.json").read_text(encoding="utf-8"))
    class_names = [gt_data["taxonomy"][str(i)] for i in range(14)]

    # 1. Verify strict_gpu=True rejects CPU, and strict_gpu=False falls back cleanly to CPU
    strict_rejected = False
    try:
        ExperimentalUVH26Pipeline(UVH26_LAND_XML, UVH26_PORT_XML, class_names, OV_CACHE, device="CPU", strict_gpu=True)
    except RuntimeError as exc:
        strict_rejected = "strict_gpu=True" in str(exc)

    first_fk = sorted(gt_data["frames"].keys())[0]
    test_img = cv2.imread(str(PROJ_ROOT / gt_data["frames"][first_fk]["source_bmp_path"]))
    pipe_gpu = ExperimentalUVH26Pipeline(UVH26_LAND_XML, UVH26_PORT_XML, class_names, OV_CACHE, device="GPU", strict_gpu=True)
    pipe_cpu = ExperimentalUVH26Pipeline(UVH26_LAND_XML, UVH26_PORT_XML, class_names, OV_CACHE, device="CPU", strict_gpu=False)
    gpu_res = pipe_gpu.detect_frame(test_img)
    cpu_res = pipe_cpu.detect_frame(test_img)
    cpu_devs = list(pipe_cpu.exec_devices_landscape)
    gpu_devs = list(pipe_gpu.exec_devices_landscape)
    pipe_gpu.close()
    pipe_cpu.close()

    fallback_info = {
        "strict_gpu_true_rejects_cpu": strict_rejected,
        "cpu_fallback_exec_devices": cpu_devs,
        "gpu_exec_devices": gpu_devs,
        "sample_frame": first_fk,
        "gpu_det_count": len(gpu_res["raw_detections"]),
        "cpu_det_count": len(cpu_res["raw_detections"]),
        "gpu_e2e_ms": round(gpu_res["timings_ms"]["e2e_ms"], 3),
        "cpu_e2e_ms": round(cpu_res["timings_ms"]["e2e_ms"], 3),
    }

    # 2. Exploratory REF_P34 (unannotated 4K highway clip downscaled to 960x540 INTER_AREA, first 60 frames)
    pipe_ref = ExperimentalUVH26Pipeline(UVH26_LAND_XML, UVH26_PORT_XML, class_names, OV_CACHE, device="GPU", strict_gpu=True)
    pipe_ref.warmup(3)
    cap = cv2.VideoCapture(str(REF_P34_MP4))
    assert cap.isOpened(), f"Cannot open {REF_P34_MP4}"
    cls_counts: Counter[str] = Counter()
    e2e_list = []
    trk_ids = set()
    frames_read = 0
    for f_idx in range(60):
        ok, frame = cap.read()
        if not ok:
            break
        im_960 = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        dr = pipe_ref.detect_frame(im_960)
        tr = pipe_ref.track_step(dr["raw_detections"], 960, 540, f_idx, f_idx)
        e2e_list.append(dr["timings_ms"]["e2e_ms"])
        for obj in tr:
            cls_counts[obj["smoothed_class_name"]] += 1
            trk_ids.add(obj["track_id"])
        frames_read += 1
    cap.release()
    pipe_ref.close()

    ref_info = {
        "video": str(REF_P34_MP4.relative_to(PROJ_ROOT)).replace("\\", "/"),
        "frames_evaluated": frames_read,
        "unique_confirmed_track_ids": len(trk_ids),
        "e2e_det_ms_mean": round(float(np.mean(e2e_list)), 3),
        "e2e_det_fps": round(1000.0 / float(np.mean(e2e_list)), 3),
        "tracked_class_observations": dict(cls_counts.most_common()),
        "note": "Unannotated external reference clip; exploratory consistency & GPU speed verification only.",
    }

    # 3. Enrich stage7_detection_comparison.json cleanly with fallback & ref_p34 blocks & print exact breakdown
    comp_path = STAGE7_DIR / "stage7_detection_comparison.json"
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    comp["fallback_verification"] = fallback_info
    comp["exploratory_ref_p34"] = ref_info
    comp_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")

    print("=== FALLBACK & REF_P34 ===")
    print(json.dumps({"fallback": fallback_info, "ref_p34": ref_info}, indent=2))
    print("=== EXPERIMENT MATRIX ===")
    for name, ed in comp["experiments"].items():
        m = ed["metrics"]
        ex = m["exact_14_class"]
        co = m["coarse_4_group"]
        sub = m["subsets"]
        dups = m["duplicates_and_confounders"]
        print(json.dumps({
            "exp": name,
            "lat": ed["latency_ms"],
            "preds": m["pred_count_total"],
            "ex": {"tp": ex["tp"], "fp": ex["fp"], "fn": ex["fn"], "P": ex["precision"], "R": ex["recall"], "F1": ex["f1"], "mAP50_12": ex["map50_12supp"], "mAP75_12": ex["map75_12supp"], "mAP50_95_12": ex["map50_95_12supp"], "mIoU": ex["mean_matched_iou"]},
            "co": {"tp": co["tp"], "fp": co["fp"], "fn": co["fn"], "P": co["precision"], "R": co["recall"], "F1": co["f1"], "mAP50": co["map50"], "mAP75": co["map75"], "mAP50_95": co["map50_95"], "per_coarse": co["per_coarse_ap50"]},
            "ag": {"geom_R": m["class_agnostic_geom_recall"], "ap50": m["class_agnostic_ap50"], "ap75": m["class_agnostic_ap75"]},
            "sub": sub,
            "dups": dups,
            "per_class_ap50": ex["per_class_ap50"],
            "per_video": m["per_video"],
        }))


if __name__ == "__main__":
    main()
