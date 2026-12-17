# System Test Plan — Vietnamese Traffic Sign Detection & Tracking

## 1. Scope & Objectives
Verify end-to-end correctness, accuracy, robustness, API contract compliance, and CPU inference performance of the 51-class Vietnamese Traffic Sign Detection system (`QCVN 41:2019/BGTVT`).

## 2. Test Layers & Scenarios

| ID | Layer | Scenario | Input / Setup | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Data Integrity | Clean split file & label completeness | `data/processed/vn_traffic_signs_clean` | Every image has matching `.txt` label; all class IDs in `[0, 50]`; all normalized boxes in `[0, 1]` with `w, h > 0` |
| **TC-02** | Data Integrity | Zero cross-split exact duplicate leakage | SHA-256 hash of all images across `train`, `valid`, `test` | Zero SHA-256 overlap between `train`, `valid`, and `test` |
| **TC-03** | Data Integrity | Class coverage across splits | `train`, `valid`, `test` labels | All 51 classes present in `train`, `valid`, and `test` |
| **TC-04** | Core / Unit | Extreme aspect ratios & tiny image preprocessing | `1920x200`, `200x1920`, `32x32` images | `letterbox` outputs exact `(640, 640, 3)` without crash; scale > 0 |
| **TC-05** | Core / Unit | Class-aware NMS preservation | Two identical boxes with *different* class IDs | Both boxes retained (NMS suppresses same-class overlaps only) |
| **TC-06** | Core / Unit | Empty model output handling | All-zero ONNX output tensor | Returns empty list `[]`, no exceptions |
| **TC-07** | Tracker | Occlusion persistence, expiration & flicker smoothing | Sequence with brief 2-frame miss, 1-frame wrong class, then > `max_misses` gap | Track ID persists through short occlusion, wrong class smoothed out, expired after `max_misses` |
| **TC-08** | Model E2E | Full held-out Test Set ONNX evaluation | All 189 images in `test/images` (`weights/best.onnx`) | Image-level class hit rate >= 90%, zero NaN/out-of-bounds bboxes |
| **TC-09** | Robustness | Degraded road conditions (low-light, blur, tilt) | Sample test images darkened (0.45x), Gaussian-blurred (k=5), rotated (+8 deg) | Detector maintains >= 75% class hit rate under each perturbation |
| **TC-10** | API Functional | Health check contract | `GET /health` | HTTP `200`, `status="ok"`, `model_loaded=True`, `num_classes=51` |
| **TC-11** | API Functional | Multi-format image upload (JPEG, PNG, WEBP) | `POST /predict/image` with encoded JPEG/PNG/WEBP | HTTP `200`, valid JSON schema (`code`, `name_vi`, `group`, `confidence`, `bbox_xyxy`) |
| **TC-12** | API Negative | Corrupt / empty payload handling | Empty bytes & random non-image bytes to `POST /predict/image` | HTTP `400` with descriptive error message |
| **TC-13** | API Negative | Query parameter validation | `conf=1.5`, `conf=0.0`, `iou=0.99` | HTTP `422` validation error |
| **TC-14** | API Concurrency | Concurrent inference stability | 5 simultaneous `POST /predict/image` requests | All 5 return HTTP `200` with consistent detection counts |
| **TC-15** | Video Pipeline | End-to-end dashcam video with tracker ON vs OFF | Synthetic 10-frame MP4 from real road images | Both modes produce valid 10-frame MP4 with positive FPS |
| **TC-16** | Video Pipeline | Invalid video path error handling | Non-existent video path passed to `process_video` | Raises `RuntimeError` cleanly |
| **TC-17** | Rendering | Visualization overlay sanity | `draw_detections` with detections + tracked signs + FPS HUD | Returns same-shape BGR image with non-zero pixel diff |
| **TC-18** | Performance SLA | CPU ONNX inference latency budget | 20 warmup + timed runs on `1280x720` frame | Mean latency `< 250 ms`, p95 latency `< 350 ms`, FPS `> 4.0` |
