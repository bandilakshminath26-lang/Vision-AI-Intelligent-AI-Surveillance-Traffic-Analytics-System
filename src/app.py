"""Gradio 3-Tab User Interface for Image Detection, Video Tracking, and Live Camera ANPR."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from .image_processor import draw_frame_annotations
from .pipeline import AIVisionPipeline


def build_gradio_app(
    object_model_path: str = "yolo11n.pt",
    plate_model_path: Optional[str] = None,
    tracker_type: str = "bytetrack",
) -> gr.Blocks:
    """Create a 3-tab Gradio Blocks interface compatible with local execution and Google Colab."""
    pipeline = AIVisionPipeline(
        object_model_path=object_model_path,
        plate_model_path=plate_model_path,
        tracker_type=tracker_type,
    )
    live_frame_counter = {"idx": 0}

    def run_image_tab(image_rgb: Optional[np.ndarray], obj_conf: float, plate_conf: float):
        if image_rgb is None:
            return None, pd.DataFrame(), pd.DataFrame(), "Please upload an image (JPG/JPEG/PNG/WebP)."
        pipeline.object_detector.conf_threshold = float(obj_conf)
        pipeline.plate_detector.conf_threshold = float(plate_conf)
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        res = pipeline.process_image(bgr)

        obj_rows = [
            {
                "Class": o.class_name,
                "Confidence": round(o.confidence, 3),
                "Vehicle": o.is_vehicle,
                "BBox [x1,y1,x2,y2]": str([round(v, 1) for v in o.bbox_xyxy]),
            }
            for o in res.objects
        ]
        plate_rows = [
            {
                "Plate Text": p.ocr.text if p.ocr.text else f"({p.ocr.status})",
                "OCR Conf": round(p.ocr.confidence, 3),
                "Plate Det Conf": round(p.plate.confidence, 3),
                "Indian Format": p.ocr.is_valid_indian_format,
                "BBox [x1,y1,x2,y2]": str([round(v, 1) for v in p.plate.bbox_xyxy]),
            }
            for p in res.plates
        ]
        annotated_rgb = cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB)
        summary = (
            f"Detected {len(res.objects)} objects and {len(res.plates)} number plates "
            f"in {res.latency_ms:.1f} ms ({res.fps:.2f} FPS)."
        )
        return annotated_rgb, pd.DataFrame(obj_rows), pd.DataFrame(plate_rows), summary

    def run_video_tab(video_file: Optional[str], selected_tracker: str, stride: int, max_frames: int):
        if not video_file:
            return None, pd.DataFrame(), None, "Please upload an MP4, AVI, or MOV video."
        if selected_tracker != pipeline.tracker.tracker_type:
            pipeline.tracker.tracker_type = selected_tracker
            pipeline.tracker.tracker_cfg = f"{selected_tracker}.yaml"

        out_dir = Path(tempfile.mkdtemp(prefix="ai_vision_vid_"))
        out_mp4 = out_dir / "annotated_output.mp4"
        res = pipeline.process_video(
            video_path=video_file,
            output_video_path=out_mp4,
            frame_stride=int(stride),
            max_frames=int(max_frames) if max_frames > 0 else None,
        )
        plate_rows = [
            {
                "Track ID": tid,
                "Vehicle Class": info["vehicle_class"],
                "Recognized Plate": info["plate_text"],
                "OCR Conf": round(info["confidence"], 3),
                "OCR Calls": info["ocr_calls"],
            }
            for tid, info in sorted(res.recognized_plates.items())
        ]
        summary = (
            f"Processed {res.processed_frames}/{res.total_frames} frames in {res.total_elapsed_sec:.1f}s "
            f"| Processing FPS: {res.processing_fps:.2f} | Unique Tracks: {res.unique_track_ids} "
            f"| Recognized Plates: {len(res.recognized_plates)} "
            f"| OCR Calls Saved by Cache: {res.ocr_calls_saved_by_cache}"
        )
        return str(out_mp4), pd.DataFrame(plate_rows), str(out_mp4), summary

    def run_live_camera_tab(frame_rgb: Optional[np.ndarray], track_enabled: bool):
        if frame_rgb is None:
            return None, "Waiting for browser camera frame..."
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        idx = live_frame_counter["idx"]
        live_frame_counter["idx"] += 1
        res = pipeline.process_frame(bgr, frame_idx=idx, track=track_enabled)
        annotated = draw_frame_annotations(
            bgr,
            objects=res.objects,
            plate_records=res.plates,
            fps=res.fps,
            show_plate_inset=True,
        )
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        plates_str = ", ".join(
            f"{p.ocr.text or p.ocr.status} ({p.ocr.confidence:.2f})" for p in res.plates
        ) or "None"
        status = (
            f"Frame #{idx} | Objects: {len(res.objects)} | Plates: {plates_str} "
            f"| Latency: {res.latency_ms:.1f} ms ({res.fps:.1f} FPS)"
        )
        return annotated_rgb, status

    def reset_live_tracks():
        live_frame_counter["idx"] = 0
        pipeline.reset_tracking()
        return "Live tracking IDs reset."

    with gr.Blocks(title="AI Vision System: Detection, Tracking & ANPR") as demo:
        gr.Markdown(
            "# AI-Powered Object Detection, Multi-Object Tracking & Indian ANPR\n"
            "General COCO 80-class YOLO detection + Custom IURS Indian Number Plate YOLO + "
            "PP-OCRv4 Enhancement Engine + ByteTrack / BoT-SORT."
        )

        with gr.Tab("1. Image Detection"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="numpy", label="Upload Image (JPG, JPEG, PNG, WebP)")
                    obj_conf_sl = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Object Confidence Threshold")
                    plate_conf_sl = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Plate Confidence Threshold")
                    btn_img = gr.Button("Run Image Detection & ANPR", variant="primary")
                with gr.Column(scale=1):
                    out_img = gr.Image(type="numpy", label="Annotated Output Image")
                    img_summary = gr.Textbox(label="Inference Telemetry", interactive=False)
            with gr.Row():
                obj_df = gr.Dataframe(label="Detected Objects", interactive=False)
                plate_df = gr.Dataframe(label="Detected Number Plates & OCR", interactive=False)
            btn_img.click(
                run_image_tab,
                inputs=[in_img, obj_conf_sl, plate_conf_sl],
                outputs=[out_img, obj_df, plate_df, img_summary],
            )

        with gr.Tab("2. Video Detection"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_vid = gr.Video(label="Upload Video (MP4, AVI, MOV)")
                    tracker_dd = gr.Dropdown(["bytetrack", "botsort"], value="bytetrack", label="Tracker Algorithm")
                    stride_num = gr.Slider(1, 5, value=1, step=1, label="Frame Stride (1 = every frame)")
                    max_f_num = gr.Number(value=300, precision=0, label="Max Frames (0 = full video)")
                    btn_vid = gr.Button("Process Video with Tracking & ANPR", variant="primary")
                with gr.Column(scale=1):
                    out_vid = gr.Video(label="Annotated Output Video")
                    vid_download = gr.File(label="Download Processed Video")
                    vid_summary = gr.Textbox(label="Video Processing Metrics", interactive=False)
            vid_plates_df = gr.Dataframe(label="Tracked Vehicle Number Plates", interactive=False)
            btn_vid.click(
                run_video_tab,
                inputs=[in_vid, tracker_dd, stride_num, max_f_num],
                outputs=[out_vid, vid_plates_df, vid_download, vid_summary],
            )

        with gr.Tab("3. Live Camera"):
            gr.Markdown(
                "Stream webcam frames via your browser. In Google Colab, this pairs with our "
                "JavaScript MediaDevices bridge because Colab kernels run on remote cloud VMs without USB webcam hardware."
            )
            with gr.Row():
                cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live Browser Camera")
                cam_out = gr.Image(type="numpy", label="Live Annotated Feed")
            with gr.Row():
                cam_track_chk = gr.Checkbox(value=True, label="Enable Persistent Tracking IDs")
                btn_reset_cam = gr.Button("Reset Live Track IDs")
                cam_status = gr.Textbox(label="Live Frame Telemetry", interactive=False)
            cam_in.stream(
                run_live_camera_tab,
                inputs=[cam_in, cam_track_chk],
                outputs=[cam_out, cam_status],
            )
            btn_reset_cam.click(reset_live_tracks, outputs=[cam_status])

    return demo


if __name__ == "__main__":
    # Ensure Gradio's internal localhost startup check does not route through a system HTTP proxy
    for key in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(key, "")
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
        os.environ[key] = ",".join(parts)

    root_dir = Path(__file__).resolve().parent.parent
    default_obj = root_dir / "models" / "object_detection" / "yolo11n.pt"
    app = build_gradio_app(
        object_model_path=str(default_obj) if default_obj.exists() else "yolo11n.pt",
        plate_model_path=str(root_dir / "models" / "number_plate" / "best.pt"),
    )
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
