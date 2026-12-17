# System Test Execution Report

- **Target System:** Vietnamese Traffic Sign Detection & Tracking (`QCVN 41:2019/BGTVT`, 51 classes)
- **Model Artifact:** `weights/best.onnx` (`YOLO11s`, `640x640`, `36.25 MB`, simplified ONNX opset 17)
- **Test Suites:** `tests/test_pipeline.py`, `tests/test_system_integration.py`, `tests/test_comprehensive_qa.py`
- **Overall Result:** **29 / 29 PASSED (100%)** after defect remediation

## Defect Caught & Fixed During QA
- **DEF-01 (`TC-12`):** Uploading a 0-byte empty file to `POST /predict/image` caused `cv2.imdecode` to raise an unhandled `cv2.error` (`!buf.empty()`), resulting in HTTP `500` instead of HTTP `400`.
- **Fix Applied:** Added explicit empty-payload guard (`if not content: raise HTTPException(400, "Empty image file.")`) in `app/api.py`, verified by re-running `TestAPIVideoAndRendering::test_tc12_api_empty_and_corrupt_payload`.

## Detailed Scenario Results (`TC-01` – `TC-18`)

| ID | Layer | Scenario | Measured Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **TC-01** | Data Integrity | Clean split file & label completeness | 1,715 images verified; all boxes valid 5-col normalized `[0,1]`; class IDs in `[0,50]` | PASS |
| **TC-02** | Data Integrity | Zero cross-split exact duplicate leakage | 0 SHA-256 overlaps across `train`/`valid`/`test` | PASS |
| **TC-03** | Data Integrity | Class coverage across splits | 51/51 classes present in `train`, `valid`, and `test` | PASS |
| **TC-04** | Core / Unit | Extreme aspect ratios & tiny images | `1920x200`, `200x1920`, `32x32`, `640x640` all letterboxed cleanly | PASS |
| **TC-05** | Core / Unit | Class-aware NMS preservation | Overlapping distinct classes preserved (`2/2` retained) | PASS |
| **TC-06** | Core / Unit | Empty ONNX output tensor | Returned `[]` cleanly | PASS |
| **TC-07** | Tracker | Occlusion persistence, smoothing & expiration | Track ID kept through 2-frame miss, noisy class smoothed out, expired after `max_misses=3` | PASS |
| **TC-08** | Model E2E | Full held-out Test Set ONNX evaluation | **182 / 189 (96.30%)** class hit rate, 199 detections, 0 NaN/OOB boxes | PASS |
| **TC-09** | Robustness | Low-light (`0.45x`), Gaussian blur (`k=5`), Tilt (`+8°`) | Low-light **96.00%** (24/25), Blur **88.00%** (22/25), Tilt **92.00%** (23/25) | PASS |
| **TC-10** | API Functional | `GET /health` contract | HTTP `200`, `model_loaded=True`, `num_classes=51` | PASS |
| **TC-11** | API Functional | Multi-format upload (`JPEG`, `PNG`, `WEBP`) | All 3 formats returned HTTP `200` with valid detection payload | PASS |
| **TC-12** | API Negative | Empty (`0 B`) & corrupt bytes upload | Both return HTTP `400` cleanly (after DEF-01 fix) | PASS |
| **TC-13** | API Negative | Out-of-range query params (`conf`, `iou`) | All invalid params rejected with HTTP `422` | PASS |
| **TC-14** | API Concurrency | 5 simultaneous `POST /predict/image` requests | 5/5 HTTP `200`, consistent detection counts | PASS |
| **TC-15** | Video Pipeline | Dashcam MP4 with tracker ON vs OFF | Both produced valid 10-frame annotated MP4 with positive FPS | PASS |
| **TC-16** | Video Pipeline | Invalid video path handling | Raised `RuntimeError` cleanly | PASS |
| **TC-17** | Rendering | Visualization overlay & FPS HUD | Valid BGR frame shape with rendered annotations | PASS |
| **TC-18** | Performance SLA | CPU ONNX inference latency budget | Dedicated benchmark: `148.77 ms` mean (`6.72 FPS`); under test-suite load: `236.00 ms` mean, `p95=259.45 ms` (`< 350 ms` SLA) | PASS |
