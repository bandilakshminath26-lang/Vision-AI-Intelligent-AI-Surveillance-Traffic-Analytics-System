import json
from collections import Counter, defaultdict
from pathlib import Path

PROJ = Path(r"C:\Users\Lakshminath Bandi\OneDrive\Desktop\IMAGE AND VIDEO RECOGNIZATION-PROJ\AI-VISION-SYSTEM")
RUN_DIR = PROJ / "evaluation" / "uvh26" / "phase5" / "run_20261210_210034"

# Visually verified physical GT for all 29 sampled tracks from track_cls_audit_part1/2.jpg
# Tuple: (audit_idx, physical_gt_class, tag, notes)
VIS_TRACK_GT = {
    0:  ("Hatchback", "kaali_peeli_taxi", "Kaali-Peeli black-yellow taxi (Hatchback/Santro-style body)"),
    1:  ("Hatchback", "kaali_peeli_taxi", "Kaali-Peeli taxi; S4a drifted/locked onto Three-wheeler after F405"),
    2:  ("Van", "clean", "White Maruti Eeco Van; S4a preserved Van against early MUV/Hatch flicker"),
    3:  ("LCV", "clean", "Orange-white mini delivery LCV; S4a filtered F154 raw Three-wheeler spike"),
    4:  ("LCV", "heavy_boundary", "White closed-container LCV/Truck; S4a settled on Bus (wrong heavy class)"),
    5:  ("Sedan", "clean", "White/silver compact Sedan; S4a filtered F624 raw Hatchback flicker"),
    6:  ("Hatchback", "kaali_peeli_taxi", "Kaali-Peeli taxi; detector predicted Three-wheeler consistently"),
    7:  ("MUV", "track_drift_overlap", "Track jumped from blue HP Gas LCV at F0 onto white Ertiga MUV at F208-522 (S4a=Hatchback)"),
    8:  ("Three-wheeler", "clean", "Yellow passenger Auto-rickshaw; S4a blocked F734 raw LCV spike"),
    9:  ("SUV", "heavy_overlap", "White Bolero/Scorpio SUV initially, overlapped WagonR later (S4a=Truck)"),
    10: ("LCV", "heavy_boundary", "Blue HP Gas LCV pickup; predicted Truck (heavy commercial confusion)"),
    11: ("SUV", "track_drift_overlap", "White Bolero/SUV initially, drifted to WagonR at edge (S4a=Truck)"),
    12: ("MUV", "4w_boundary", "White crossover/SUV/MUV side view; raw SUV/MUV, S4a locked early Sedan"),
    13: ("Three-wheeler", "clean", "Black-yellow Auto-rickshaw; S4a filtered late F282 Hatchback spike"),
    14: ("Van", "4w_boundary", "White Eeco/minivan; raw switched MUV->tempo-traveller, S4a settled tempo-traveller"),
    15: ("Three-wheeler", "low_conf_miss", "Black-yellow Auto-rickshaw emerging lower-left; S4a drifted to Two-wheeler"),
    16: ("Hatchback", "kaali_peeli_taxi", "Yellow-top Kaali-Peeli WagonR/Hatchback taxi; S4a kept Hatchback"),
    17: ("MUV", "clean", "White Maruti Ertiga MUV; S4a preserved MUV despite repeated raw Hatchback (44-48%) frames"),
    18: ("Three-wheeler", "clean", "Black-yellow Auto-rickshaw; recovered Three-wheeler after brief early Hatchback deficit"),
    19: ("Bus", "heavy_boundary", "White/orange front City Bus; detector predicted tempo-traveller/LCV"),
    20: ("LCV", "lcv_as_3w", "Green tarpaulin LCV pickup; detector misclassified as Three-wheeler"),
    21: ("Sedan", "clean", "White Sedan; S4a preserved Sedan against F261/F382 Hatchback flicker"),
    22: ("Bus", "heavy_boundary", "Blue Bus rear view; detector predicted LCV/Truck"),
    23: ("MUV", "clean", "White Maruti Ertiga MUV; S4a preserved MUV against repeated late Sedan flickers"),
    24: ("Three-wheeler", "clean", "Blue E-rickshaw / Auto-rickshaw; S4a kept Three-wheeler"),
    25: ("SUV", "4w_boundary", "White large SUV (Creta/Innova-style); predicted Sedan/Hatchback"),
    26: ("MUV", "4w_boundary", "White Maruti Ertiga MUV; predicted SUV"),
    27: ("Hatchback", "4w_boundary", "Silver Hatchback front-right corner; predicted Sedan/SUV"),
    28: ("Three-wheeler", "cargo_3w", "Black Cargo Three-wheeler (KL.34 A.465); predicted Truck across all sampled frames"),
}

COARSE = {
    "Hatchback": "4W_Car", "Sedan": "4W_Car", "SUV": "4W_Car", "MUV": "4W_Car", "Van": "4W_Car",
    "Bus": "Heavy_Commercial", "Truck": "Heavy_Commercial", "LCV": "Heavy_Commercial",
    "Mini-bus": "Heavy_Commercial", "tempo-traveller": "Heavy_Commercial",
    "Three-wheeler": "Three-wheeler", "Two-wheeler": "Two-wheeler", "bicycle": "Two-wheeler",
}

HANDOFF_AUDIT_10 = [
    {"video": "V1_urban_gantry", "ended_id": 518, "started_id": 632, "gap": 11, "iou": 0.433, "verdict": "confirmed_id_switch", "cause": "Occlusion behind yellow gantry pillar"},
    {"video": "V1_urban_gantry", "ended_id": 611, "started_id": 650, "gap": 7, "iou": 0.409, "verdict": "confirmed_id_switch", "cause": "Brief mid-lane detection drop"},
    {"video": "V2_highway_street_60fps", "ended_id": 106, "started_id": 118, "gap": 15, "iou": 0.732, "verdict": "confirmed_id_switch", "cause": "15-frame detector drop on slow foreground scooter"},
    {"video": "V2_highway_street_60fps", "ended_id": 9, "started_id": 11, "gap": 12, "iou": 0.288, "verdict": "confirmed_id_switch", "cause": "Moving scooter in white shawl dropped across 12 frames"},
    {"video": "V3_dense_auto_junction", "ended_id": 96, "started_id": 185, "gap": 10, "iou": 0.749, "verdict": "confirmed_id_switch", "cause": "Auto-rickshaw in dense upper junction dropped 10 frames"},
    {"video": "V3_dense_auto_junction", "ended_id": 186, "started_id": 188, "gap": 2, "iou": 0.680, "verdict": "confirmed_id_switch", "cause": "Left frame-edge entry detection drop (gap=2)"},
    {"video": "V4_portrait_highway", "ended_id": 30, "started_id": 53, "gap": 6, "iou": 0.154, "verdict": "different_physical_vehicles", "cause": "ID30 is a scooter, ID53 is a distinct white hatchback behind it"},
    {"video": "V4_portrait_highway", "ended_id": 15, "started_id": 56, "gap": 4, "iou": 0.000, "verdict": "confirmed_id_switch", "cause": "Lateral motorcycle lane shift over 4-frame miss"},
    {"video": "V5_portrait_dense_market", "ended_id": 16, "started_id": 80, "gap": 2, "iou": 0.549, "verdict": "confirmed_id_switch", "cause": "Curbside motorcycle briefly dropped beside pedestrians"},
    {"video": "V5_portrait_dense_market", "ended_id": 21, "started_id": 70, "gap": 10, "iou": 0.144, "verdict": "possible_id_switch", "cause": "Rider partially occluded by white SUV mirror"},
]


def main():
    cands = json.loads((RUN_DIR / "datasets" / "annotations" / "track_cls_audit_candidates.json").read_text())
    trk10 = json.loads((RUN_DIR / "tracking" / "tracking_conf010.json").read_text())

    # Map (video_id, track_id) -> per-frame raw & s4a sequences
    seqs = defaultdict(list)
    for vid_id, vdata in trk10["videos"].items():
        for fr in vdata["frames_tracking"]:
            for tr in fr["tracks"]:
                seqs[(vid_id, tr["track_id"])].append((tr["class_name"], tr["s4a_class_name"]))

    raw_f_ok, s4a_f_ok, tot_f = 0, 0, 0
    raw_c_ok, s4a_c_ok = 0, 0
    final_exact_ok, final_coarse_ok = 0, 0
    raw_dom_ok = 0
    correct_tracks, incorrect_tracks = [], []
    per_scenario = defaultdict(lambda: {"tracks": 0, "frames": 0, "raw_ok": 0, "s4a_ok": 0, "final_ok": 0})

    for row in cands:
        aidx = row["audit_idx"]
        gt_cls, tag, note = VIS_TRACK_GT[aidx]
        gt_c = COARSE.get(gt_cls, gt_cls)
        vid_id, tid = row["video_id"], row["track_id"]
        obs = seqs[(vid_id, tid)]
        n = len(obs)
        r_ok = sum(1 for r, _ in obs if r == gt_cls)
        s_ok = sum(1 for _, s in obs if s == gt_cls)
        rc_ok = sum(1 for r, _ in obs if COARSE.get(r, r) == gt_c)
        sc_ok = sum(1 for _, s in obs if COARSE.get(s, s) == gt_c)

        raw_f_ok += r_ok
        s4a_f_ok += s_ok
        raw_c_ok += rc_ok
        s4a_c_ok += sc_ok
        tot_f += n

        fin = row["s4a_final_class"]
        if fin == gt_cls:
            final_exact_ok += 1
            correct_tracks.append({"audit_idx": aidx, "video": vid_id, "track_id": tid, "gt": gt_cls, "s4a_final": fin, "raw_dom": row["raw_dominant_class"]})
        else:
            incorrect_tracks.append({"audit_idx": aidx, "video": vid_id, "track_id": tid, "gt": gt_cls, "s4a_final": fin, "raw_dom": row["raw_dominant_class"], "tag": tag, "note": note})
        if COARSE.get(fin, fin) == gt_c:
            final_coarse_ok += 1
        if row["raw_dominant_class"] == gt_cls:
            raw_dom_ok += 1

        per_scenario[vid_id]["tracks"] += 1
        per_scenario[vid_id]["frames"] += n
        per_scenario[vid_id]["raw_ok"] += r_ok
        per_scenario[vid_id]["s4a_ok"] += s_ok
        per_scenario[vid_id]["final_ok"] += (1 if fin == gt_cls else 0)

    # Also evaluate Three-wheeler specific frame accuracy across audited Three-wheeler tracks (#8, #13, #15, #18, #24 passenger; #28 cargo separately)
    pax_3w = [cands[i] for i in (8, 13, 15, 18, 24)]
    pax_r = sum(sum(1 for r, _ in seqs[(c["video_id"], c["track_id"])] if r == "Three-wheeler") for c in pax_3w)
    pax_s = sum(sum(1 for _, s in seqs[(c["video_id"], c["track_id"])] if s == "Three-wheeler") for c in pax_3w)
    pax_n = sum(len(seqs[(c["video_id"], c["track_id"])]) for c in pax_3w)

    out = {
        "audited_tracks_count": len(cands),
        "total_audited_frames": tot_f,
        "frame_accuracy_before_s4a_exact_pct": round(100.0 * raw_f_ok / tot_f, 2),
        "frame_accuracy_after_s4a_exact_pct": round(100.0 * s4a_f_ok / tot_f, 2),
        "frame_accuracy_before_s4a_coarse_pct": round(100.0 * raw_c_ok / tot_f, 2),
        "frame_accuracy_after_s4a_coarse_pct": round(100.0 * s4a_c_ok / tot_f, 2),
        "final_track_exact_accuracy_before_pct": round(100.0 * raw_dom_ok / len(cands), 2),
        "final_track_exact_accuracy_after_s4a_pct": round(100.0 * final_exact_ok / len(cands), 2),
        "final_track_coarse_accuracy_after_s4a_pct": round(100.0 * final_coarse_ok / len(cands), 2),
        "correct_stabilized_labels": final_exact_ok,
        "incorrect_stabilized_labels": len(cands) - final_exact_ok,
        "passenger_3w_subset_5tracks_frame_acc_raw_pct": round(100.0 * pax_r / pax_n, 2),
        "passenger_3w_subset_5tracks_frame_acc_s4a_pct": round(100.0 * pax_s / pax_n, 2),
        "per_video_summary": {k: {**v, "raw_pct": round(100*v["raw_ok"]/v["frames"], 2), "s4a_pct": round(100*v["s4a_ok"]/v["frames"], 2)} for k, v in per_scenario.items()},
        "incorrect_stabilized_details": incorrect_tracks,
        "handoff_visual_audit_10": {
            "counts": dict(Counter(h["verdict"] for h in HANDOFF_AUDIT_10)),
            "items": HANDOFF_AUDIT_10,
        },
    }
    (RUN_DIR / "reports" / "track_gt_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("TRACK_CLS_AUDIT:", {k: out[k] for k in ["audited_tracks_count", "total_audited_frames", "frame_accuracy_before_s4a_exact_pct", "frame_accuracy_after_s4a_exact_pct", "frame_accuracy_before_s4a_coarse_pct", "frame_accuracy_after_s4a_coarse_pct", "correct_stabilized_labels", "incorrect_stabilized_labels", "passenger_3w_subset_5tracks_frame_acc_raw_pct", "passenger_3w_subset_5tracks_frame_acc_s4a_pct"]})
    print("HANDOFF_AUDIT_COUNTS:", out["handoff_visual_audit_10"]["counts"])


if __name__ == "__main__":
    main()
