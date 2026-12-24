"""Phase F2.4-1 Tests: Deterministic Session Lifecycle, Cycle Removal, Settings Cleanup & OCR Concurrency."""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import onnxruntime as ort
import openvino as ov
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.exp_phase_e_ocr_baseline_and_eval import GT_JSON, _apply_low_light  # noqa: E402
from src.accel_backend import probe_openvino_devices  # noqa: E402
from src.ocr_engine import NumberPlateOCR, _OpenVINOOCRSessAdapter  # noqa: E402
from src.pipeline import AIVisionPipeline  # noqa: E402

SAMPLE_IMG = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "Datacluster_number_plates (22).jpg"
SAMPLE_SCENE = ROOT / "datasets" / "indian_number_plates" / "datacluster_eval" / "images" / "test" / "dc_auto_image_000021_bMXgvtud5K.jpg"
SAMPLE_VID = ROOT / "datasets" / "sample_videos" / "multi_vehicle_indian_street_gt.mp4"


def _mem_mb(proc: psutil.Process) -> dict:
    mi = proc.memory_info()
    mf = proc.memory_full_info()
    return {
        "ws_mb": round(mi.wset / (1024 ** 2), 2),
        "uss_mb": round(mf.uss / (1024 ** 2), 2),
    }


def _count_live_objects() -> dict:
    # Avoid scanning openvino Python-only frame noise beyond real instances
    objs = gc.get_objects()
    return {
        "ai_vision_pipeline": sum(1 for o in objs if type(o) is AIVisionPipeline),
        "number_plate_ocr": sum(1 for o in objs if type(o) is NumberPlateOCR),
        "ov_ocr_adapters": sum(1 for o in objs if isinstance(o, _OpenVINOOCRSessAdapter)),
        "ov_core": sum(1 for o in objs if isinstance(o, ov.Core)),
        "ov_infer_request": sum(1 for o in objs if isinstance(o, ov.InferRequest)),
        "ort_sessions": sum(1 for o in objs if isinstance(o, ort.InferenceSession)),
    }


def test_processor_weakref_and_functional_image_video():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        print("[SKIP] Intel GPU unavailable")
        return

    gc.collect()
    pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe.warmup()
    img_proc = pipe.image_processor
    vid_proc = pipe.video_processor

    # Image & video processing work cleanly while pipeline is open
    im_res = img_proc.process(SAMPLE_IMG)
    assert any(p.ocr.text == "TN18D1866" for p in im_res.plates)

    with tempfile.TemporaryDirectory() as td:
        out_mp4 = Path(td) / "f24_1_vid.mp4"
        vid_res = vid_proc.process(SAMPLE_VID, out_mp4, frame_stride=1, max_frames=4)
        assert vid_res.processed_frames == 4
        assert out_mp4.exists() and out_mp4.stat().st_size > 4000

    # After close(), processor access raises RuntimeError cleanly & close() is idempotent
    pipe.close()
    pipe.close()
    assert pipe.is_closed is True
    for bad_fn in (
        lambda: img_proc.pipeline,
        lambda: vid_proc.pipeline,
        lambda: pipe.process_image(SAMPLE_IMG),
        lambda: pipe.reset_tracking(),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected RuntimeError after close()")
        except RuntimeError:
            pass

    del pipe
    # NO gc.collect(): weakref processors must NOT keep pipeline or OpenVINO objects alive
    live = _count_live_objects()
    assert live["ai_vision_pipeline"] == 0, live
    assert live["number_plate_ocr"] == 0, live
    assert live["ov_core"] == 0, live
    assert live["ov_infer_request"] == 0, live

    # Check del pipe WITHOUT close() too (cycle freedom)
    pipe2 = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
    pipe2.warmup()
    img_proc2 = pipe2.image_processor
    del pipe2
    live2 = _count_live_objects()
    assert live2["ai_vision_pipeline"] == 0, live2
    assert live2["ov_core"] == 0 and live2["ov_infer_request"] == 0, live2
    try:
        _ = img_proc2.pipeline
        raise AssertionError("Expected RuntimeError after garbage-collected pipeline")
    except RuntimeError:
        pass


def test_repeated_pipeline_lifecycle_no_gc() -> list:
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return []

    proc = psutil.Process(os.getpid())
    scene = cv2.imread(str(SAMPLE_SCENE))
    assert scene is not None
    gc.collect()
    cycles = []

    for cycle in range(1, 4):
        pre_live = _count_live_objects()
        pre_mem = _mem_mb(proc)

        pipe = AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
        pipe.warmup()
        _ = pipe.process_frame(scene, frame_idx=0, track=True)

        alive_live = _count_live_objects()
        alive_mem = _mem_mb(proc)
        assert alive_live["ai_vision_pipeline"] == 1
        assert alive_live["ov_core"] == 3
        assert alive_live["ov_infer_request"] == 7
        assert alive_live["ort_sessions"] == 0

        pipe.close()
        pipe.close()
        after_close_live = _count_live_objects()
        after_close_mem = _mem_mb(proc)
        # Immediately after close(), all OpenVINO GPU resources must already be released
        assert after_close_live["ov_ocr_adapters"] == 0, after_close_live
        assert after_close_live["ov_core"] == 0, after_close_live
        assert after_close_live["ov_infer_request"] == 0, after_close_live
        assert after_close_live["ort_sessions"] == 0, after_close_live

        del pipe
        # CRITICAL CHECK: BEFORE gc.collect()
        after_del_no_gc_live = _count_live_objects()
        after_del_no_gc_mem = _mem_mb(proc)
        assert after_del_no_gc_live == {
            "ai_vision_pipeline": 0,
            "number_plate_ocr": 0,
            "ov_ocr_adapters": 0,
            "ov_core": 0,
            "ov_infer_request": 0,
            "ort_sessions": 0,
        }, after_del_no_gc_live

        gc.collect()
        after_gc_live = _count_live_objects()
        after_gc_mem = _mem_mb(proc)

        cycles.append({
            "cycle": cycle,
            "before_init": {"live": pre_live, "mem": pre_mem},
            "after_init_and_infer": {"live": alive_live, "mem": alive_mem},
            "after_close": {"live": after_close_live, "mem": after_close_mem},
            "after_del_pre_gc": {"live": after_del_no_gc_live, "mem": after_del_no_gc_mem},
            "after_gc_collect": {"live": after_gc_live, "mem": after_gc_mem},
        })
    return cycles


def test_partial_init_and_active_inference_close_safety():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return

    gc.collect()
    # 1a. Partial initialization cleanup when PlateDetector fails after ObjectDetector constructed
    with patch("src.pipeline.PlateDetector", side_effect=RuntimeError("Simulated partial init error")):
        try:
            AIVisionPipeline(processing_mode="balanced", accel_backend="INTEL_GPU")
            raise AssertionError("Expected RuntimeError")
        except RuntimeError:
            pass
    live_partial = _count_live_objects()
    assert live_partial["ov_core"] == 0 and live_partial["ov_infer_request"] == 0, live_partial
    assert live_partial["number_plate_ocr"] == 0 and live_partial["ov_ocr_adapters"] == 0, live_partial
    gc.collect()
    assert _count_live_objects()["ai_vision_pipeline"] == 0

    # 1b. Partial initialization cleanup when rec adapter fails after det adapter succeeded in NumberPlateOCR
    from src import ocr_engine as ocr_mod
    orig_ad_cls = ocr_mod._OpenVINOOCRSessAdapter

    def _fail_on_rec(*args, **kwargs):
        if kwargs.get("is_rec"):
            raise RuntimeError("Simulated rec adapter compile error")
        return orig_ad_cls(*args, **kwargs)

    ocr_mod._OpenVINOOCRSessAdapter = _fail_on_rec
    try:
        try:
            NumberPlateOCR(ocr_runtime="ov_gpu", strict_gpu=True)
            raise AssertionError("Expected RuntimeError")
        except RuntimeError:
            pass
    finally:
        ocr_mod._OpenVINOOCRSessAdapter = orig_ad_cls
    live_ocr_part = _count_live_objects()
    assert live_ocr_part["ov_ocr_adapters"] == 0 and live_ocr_part["ov_core"] == 0 and live_ocr_part["ov_infer_request"] == 0, live_ocr_part

    # 2. Active-inference close() wait on NumberPlateOCR
    ocr = NumberPlateOCR(ocr_runtime="ov_gpu", fast_mode=True, strict_gpu=True)
    ocr.warmup()
    crop = cv2.imread(str(ROOT / json.loads(GT_JSON.read_text(encoding="utf-8"))[0]["padded_crop_file"]))

    orig_runner = ocr._run_rapidocr_candidate
    entered = threading.Event()
    release_call = threading.Event()

    def _slow_runner(img):
        entered.set()
        release_call.wait(timeout=3.0)
        return orig_runner(img)

    ocr._run_rapidocr_candidate = _slow_runner
    res_holder = {}
    close_done = threading.Event()

    def _rec_thread():
        res_holder["res"] = ocr.recognize(crop)

    t_rec = threading.Thread(target=_rec_thread)
    t_rec.start()
    assert entered.wait(timeout=5.0)

    def _close_thread():
        ocr.close()
        close_done.set()

    t_cls = threading.Thread(target=_close_thread)
    t_cls.start()
    time.sleep(0.15)
    # close() MUST wait while active recognize() is in-flight!
    assert not close_done.is_set()
    assert not ocr.is_closed
    release_call.set()

    t_rec.join(timeout=10.0)
    t_cls.join(timeout=10.0)
    assert close_done.is_set()
    assert ocr.is_closed
    assert res_holder["res"].text == "KL34A465"
    stats_post = ocr.get_execution_stats()
    assert stats_post["det_gpu_calls"] >= 1
    del ocr
    assert _count_live_objects()["ov_core"] == 0


def test_runtime_update_settings_closes_old_pipeline():
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return

    from fastapi.testclient import TestClient
    import backend.server as srv

    gc.collect()
    client = TestClient(srv.app)
    r1 = client.get("/api/health")
    assert r1.status_code == 200
    _ = client.post("/api/settings", json={
        "processing_mode": "accuracy",
        "object_model": "auto",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    # Without manual gc.collect(), only 1 pipeline's OpenVINO resources should remain alive
    live_acc = _count_live_objects()
    assert live_acc["ai_vision_pipeline"] == 1, live_acc
    assert live_acc["ov_ocr_adapters"] <= 3, live_acc

    # Invalid replacement triggers rollback cleanly without leaving 0 usable pipeline
    bad = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "yolo26m",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert bad.status_code == 400
    assert srv.runtime.pipeline is not None and not srv.runtime.pipeline.is_closed

    ok_back = client.post("/api/settings", json={
        "processing_mode": "balanced",
        "object_model": "auto",
        "accel_backend": "INTEL_GPU",
        "tracker_type": "bytetrack",
        "obj_conf": 0.25,
        "plate_conf": 0.25,
        "ocr_min_conf": 0.45,
        "ocr_interval": 6,
    })
    assert ok_back.status_code == 200
    if srv.runtime.pipeline is not None:
        srv.runtime.pipeline.close()
        srv.runtime.pipeline = None
    live_end = _count_live_objects()
    assert live_end["ai_vision_pipeline"] == 0, live_end
    assert live_end["ov_core"] == 0 and live_end["ov_infer_request"] == 0, live_end


def test_d4_concurrent_recognize_isolation() -> dict:
    probe = probe_openvino_devices()
    if not probe["intel_gpu_available"]:
        return {}

    gt_rows = json.loads(GT_JSON.read_text(encoding="utf-8"))
    sample_indices = [0, 3, 9, 10]
    crops = []
    for idx in sample_indices:
        row = gt_rows[idx]
        im = cv2.imread(str(ROOT / row["padded_crop_file"]))
        if idx == 9:
            im = _apply_low_light(im)
        crops.append((idx, row["ground_truth_text"], im))

    with NumberPlateOCR(
        fast_mode=True,
        use_cls=False,
        det_limit_side_len=416,
        upscale_max_width=284,
        early_exit_conf=0.80,
        ocr_runtime="ov_gpu",
        strict_gpu=True,
    ) as ocr:
        ocr.warmup()
        seq_ref = {}
        for idx, gt, im in crops:
            r = ocr.recognize(im)
            seq_ref[idx] = {
                "text": r.text,
                "passes": r.preprocessing_metadata.get("passes", []),
            }

        det_ad = ocr._ov_det_adapter
        rec_ad = ocr._ov_rec_adapter
        ocr.det_gpu_calls = 0
        ocr.rec_gpu_calls = 0
        det_base = det_ad.gpu_bucket_calls
        rec_base = rec_ad.gpu_bucket_calls

        tasks = [crops[i % len(crops)] for i in range(40)]
        barrier = threading.Barrier(4)

        def _worker(item):
            idx, gt, im = item
            try:
                barrier.wait(timeout=5)
            except Exception:
                pass
            res = ocr.recognize(im)
            return idx, res.text, res.preprocessing_metadata.get("passes", [])

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_worker, tasks))

        actual_det = det_ad.gpu_bucket_calls - det_base
        actual_rec = rec_ad.gpu_bucket_calls - rec_base
        rep_det = ocr.det_gpu_calls
        rep_rec = ocr.rec_gpu_calls

        text_mismatches = 0
        metadata_mismatches = 0
        for idx, txt, passes in results:
            ref = seq_ref[idx]
            if txt != ref["text"]:
                text_mismatches += 1
            if len(passes) != len(ref["passes"]):
                metadata_mismatches += 1
            else:
                for p_got, p_exp in zip(passes, ref["passes"]):
                    for k in ("preprocessed_hw", "det_input_hw", "det_tensor_shape", "det_bucket_shape", "rec_tensor_shape"):
                        if p_got.get(k) != p_exp.get(k):
                            metadata_mismatches += 1
                            break

        assert rep_det == actual_det, f"det_counter_drift={rep_det - actual_det}"
        assert rep_rec == actual_rec, f"rec_counter_drift={rep_rec - actual_rec}"
        assert text_mismatches == 0
        assert metadata_mismatches == 0

    assert _count_live_objects()["ov_core"] == 0
    return {
        "concurrent_calls": len(results),
        "actual_det_adapter_gpu_calls": actual_det,
        "reported_ocr_det_gpu_calls": rep_det,
        "det_counter_drift": rep_det - actual_det,
        "actual_rec_adapter_gpu_calls": actual_rec,
        "reported_ocr_rec_gpu_calls": rep_rec,
        "rec_counter_drift": rep_rec - actual_rec,
        "text_mismatches": text_mismatches,
        "metadata_mismatches": metadata_mismatches,
    }


if __name__ == "__main__":
    test_processor_weakref_and_functional_image_video()
    print("[PASS] test_processor_weakref_and_functional_image_video", flush=True)
    cycles_out = test_repeated_pipeline_lifecycle_no_gc()
    print("[PASS] test_repeated_pipeline_lifecycle_no_gc", flush=True)
    test_partial_init_and_active_inference_close_safety()
    print("[PASS] test_partial_init_and_active_inference_close_safety", flush=True)
    test_runtime_update_settings_closes_old_pipeline()
    print("[PASS] test_runtime_update_settings_closes_old_pipeline", flush=True)
    d4_out = test_d4_concurrent_recognize_isolation()
    print("[PASS] test_d4_concurrent_recognize_isolation", flush=True)
    out_dir = ROOT / "results" / "metrics" / "phase_f24_stage_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1_lifecycle_and_d4.json").write_text(
        json.dumps({"lifecycle_cycles": cycles_out, "d4_concurrency_fixed": d4_out}, indent=2),
        encoding="utf-8",
    )
    print("ALL PHASE F2.4 STAGE 1 SESSION LIFECYCLE TESTS PASSED!")
