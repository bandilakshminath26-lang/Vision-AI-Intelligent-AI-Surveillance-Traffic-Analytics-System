# Viva Preparation & Interview Guide — AI VisionGuard

Speakable scripts, zero-jargon explanations, and 15 core technical questions & answers backed directly by measured results.

## 1. 2-Minute Elevator Pitch (Ready to Speak)

> My project is AI VisionGuard — an end-to-end Object Detection, Multi-Object Tracking, and Automatic Number Plate Recognition (ANPR) system built with a modular four-stage deep learning pipeline and a real-time FastAPI + React surveillance dashboard. First, a COCO-pretrained YOLO26 model detects 80 object categories including people, cars, motorcycles, buses, and trucks. Second, ByteTrack or BoT-SORT assigns persistent tracking IDs across video frames and live camera streams. Third, I trained a custom Indian Number Plate YOLO26s detector on a strictly leakage-free split of 3,354 unique scenes from IURS NPDS-v2 after fixing an 81% source leakage in the raw Roboflow export—achieving 91.62% mAP@50 (63.72% mAP@50-95) on untouched IURS test photos and 62.4% mAP@50 on external full-color DataCluster RGB photos. Fourth, zoomed plate crops undergo Lanczos upscaling, tilt correction, CLAHE contrast boosting, HSRP ('IND') filtering, and row-sorted PP-OCRv4 recognition achieving 84.0% exact plate match (95.2% char accuracy, 4.76% CER), while end-to-end optimizations cut CPU processing latency by 2.37x over warm baseline (12.6x over cold).

## 2. 5-Minute Structured Presentation

- **Minute 1 — Real-World Problem:** Traffic analytics, toll collection, parking access, and security teams need consistent vehicle IDs plus accurate reading of messy Indian plates—white private, yellow commercial, stacked two-line bike plates, 'IND' holograms, and angled smartphone shots.
- **Minute 2 — Clean, Honest Datasets:** Four datasets used strictly by role: COCO 2017 (80-class object boxes), ImageNet-1K classes 00500–00999 (classification + 23-class vehicle transfer learning, never mixed into detection), IURS NPDS-v2 (source-grouped split with 0% overlap), and DataCluster Labs RGB (47 photos with 13 EXIF rotation fixes + 25 GT plate strings).
- **Minute 3 — Modular 4-Stage Pipeline:** ObjectDetector (YOLO26n/s), ObjectTracker (ByteTrack IDF1=0.8849 + weighted OCR vote cache), PlateDetector (YOLO26s best.pt in batched vehicle ROIs + full-frame fallback), and NumberPlateOCR (det_limit_type='max', HSRP filter, Confirmed/Uncertain/Unreadable safety states).
- **Minute 4 — Performance Breakthroughs:** Discovering PP-OCRv4's `736 min` upscaling bug and fixing C++ OpenMP thread-pool contention improved OCR exact match from 76.0% to 84.0%, reduced OCR mean latency from 13.3s to 0.80s/plate, and made Real-Time mode 2.37x faster on 8 MP images.
- **Minute 5 — Full-Stack App & Controlled HITL:** Replaced prototype UI with the VisionGuard React + FastAPI + WebSocket dashboard (Live View, Analytics, Search, CSV export, latest-frame drop-oldest webcam queue) plus a human-verified HITL queue saving only reviewed labels into `datasets/hitl_curated/v1/`.

## 3. Simple Explanation for Non-Technical Listeners

> Imagine a smart security guard watching traffic CCTV. First, the guard spots everything in the road—people, cars, bikes, buses—like highlighting them on a screen (Object Detection). Second, as cars drive forward, the guard gives each car a sticky number tag (#1, #2) so we always know which car is which (Object Tracking). Third, for each vehicle, the guard zooms straight into the bumper area to find the license plate rectangle (Custom Plate Detection). Fourth, if the zoomed plate is dark, tilted, or stacked across two lines, the guard straightens and sharpens it before reading the letters (OCR), skipping any unreadable blobs instead of guessing—and writes the confirmed plate onto that car's sticky note so it doesn't waste time re-reading the same plate on every frame!

## 4. Essential Viva & Interview Questions (Q1–Q15)

### Q1. What is the difference between Image Classification and Object Detection?
Classification assigns ONE label to the entire photo (like ImageNet). Object Detection predicts BOTH what objects exist AND exact `[x1, y1, x2, y2]` bounding boxes for each instance. Because ImageNet-1K has no bounding boxes, we never mix it into YOLO object detection training.

### Q2. Why use YOLO instead of older R-CNN detectors?
R-CNN uses two slow steps (propose regions, then classify each). YOLO ('You Only Look Once') predicts bounding boxes and class scores in a single forward pass across grid scales, enabling much faster CPU/GPU inference.

### Q3. Explain IoU and Non-Maximum Suppression (NMS) simply.
IoU (`Area(Overlap) / Area(Union)`) measures how much two boxes agree (0 to 1). Because detectors sometimes draw 2–3 overlapping boxes around one car, NMS keeps only the highest-confidence box and deletes overlapping duplicates (`IoU > 0.45`).

### Q4. What do Precision, Recall, mAP@50, and mAP@50–95 tell you?
Precision (`TP/(TP+FP)`) asks: 'When I predict a plate, how often is it actually a plate?' Recall (`TP/(TP+FN)`) asks: 'How many of the real plates did I manage to find?' mAP@50 checks detection accuracy at a generous 50% overlap; mAP@50-95 averages from 50% to 95% overlap to verify tight boxes.

### Q5. How did Transfer Learning help your custom plate detector?
Instead of teaching neural layers how edges and shapes work from scratch on 2,516 plate images, we initialized `YOLO26n/s` from COCO-pretrained weights and fine-tuned on our source-grouped IURS plate dataset (and separately fine-tuned ImageNet MobileNetV3-Large on 23 vehicle types).

### Q6. How did you discover and eliminate data leakage in IURS NPDS-v2?
Roboflow's raw export contained 19,309 augmented copies generated from only 3,354 original `V_P_I_*` scenes—with 599/736 test scenes duplicated inside train! Grouping strictly by source prefix before splitting (2,516 train / 503 val / 335 test) guaranteed zero leakage.

### Q7. Why did smartphone images in DataCluster need EXIF transposition?
Phones store sideways pixel buffers paired with an EXIF orientation header. In DataCluster, 13/47 images needed `ImageOps.exif_transpose()` so pixel rows matched XML boxes and license plate text stood upright for OCR.

### Q8. How does your OCR handle stacked two-line plates and stop hallucinations?
PP-OCRv4 detects word polygons, which we group into horizontal rows (`0.48 * median_height`) and sort left-to-right per row so stacked two-line scooter plates assemble correctly. We also strip `'IND'`/`'SUZUKI'` markings, block guesses on tiny/blurry blobs, and output `Confirmed` only for valid >=7-char reads.

### Q9. How do you evaluate OCR mathematically?
We measure Character Error Rate `CER = (Substitutions + Deletions + Insertions) / len(ground_truth)`, Character Accuracy (`1 - CER`), and Exact Full-Plate Match %.

### Q10. How do ByteTrack and BoT-SORT differ?
ByteTrack predicts motion with a Kalman filter and matches BOTH high-confidence AND low-confidence boxes in two stages so tracked cars don't lose IDs during brief occlusion. BoT-SORT adds camera motion compensation and appearance Re-ID at higher CPU cost.

### Q11. Why run OCR inside vehicle ROIs + cache results per track ID?
Running plate detection inside zoomed `+8%` vehicle crops makes distant plates larger and clearer, and linking via `containment >= 0.65` ensures plates belong to the right car. Caching majority votes per track ID skips redundant OCR calls once a plate is confirmed.

### Q12. What are FPS and real limitations you measured honestly?
FPS = `analyzed_frames / total_seconds`. When stride skipping is active, we report both `analyzed_frames` and `skipped_frames`. Real limitations: local Intel CPU processes multi-vehicle 8 MP images in 2.8–4.6s (GPU is needed for 30+ FPS HD video), grayscale IURS vs color RGB leaves a domain gap (recall `46.15%` on DataCluster RGB), and extreme motion blur/tiny `<30px` plates are conservatively marked `Unreadable`.

### Q13. Why did YOLO26 outperform YOLO11, and what happened with OpenVINO + OCR threads?
YOLO26's end-to-end head improved untouched IURS test mAP@50-95 from 0.5757 to 0.6372 and COCO `yolo26n` mAP@50 from 0.5544 to 0.5745. Isolated OpenVINO hit 50.4 FPS (`19.83 ms`), but running OpenVINO TBB + PyTorch libomp + ONNX Runtime simultaneously caused CPU thread contention that slowed OCR 12x—fixed via `OMP_WAIT_POLICY=PASSIVE` and unified execution presets.

### Q14. How did you improve OCR exact match to 84.0% while cutting latency >10x?
Default RapidOCR `det_limit_type='min'` (736px) blew small plates up to huge `736x2100` tensors. Switching to `det_limit_type='max'` (320-384px), 4 ONNX intra-op threads, smart HSRP filtering, and early-exit lifted exact match from 19/25 (76%) to 21/25 (84%, 95.2% char acc) and dropped mean latency from 13.3s to 0.80s (P50 ~0.25-0.31s).

### Q15. How does Controlled HITL learning work safely without model drift?
Flagged frames enter `/api/hitl/flag` for human inspection—never auto-retraining on unverified predictions. Only human-approved labels enter `datasets/hitl_curated/v1/`, and new checkpoints promote only if validation `mAP@50-95` beats our `0.6175` baseline.
