# Vietnamese Traffic Sign Detection & Tracking (QCVN 41:2019)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://vn-traffic-sign-detection.streamlit.app)
[![Tests](https://img.shields.io/badge/QA%20Tests-29%2F29%20Passed-2ea44f)](reports/test_execution_report.md)

**Live Demo:** https://vn-traffic-sign-detection.streamlit.app

End-to-end computer vision pipeline for real-time Vietnamese traffic sign detection, multi-frame tracking, and CPU-optimized ONNX deployment covering **51 traffic sign classes** under **QCVN 41:2019/BGTVT** (Prohibition, Warning, and Mandatory signs).

## System Architecture

```mermaid
flowchart LR
    A[Raw Roboflow Dataset<br/>329 fragmented classes] --> B[Data Audit & Cleaning<br/>51 QCVN classes + Group-Stratified Split]
    B --> C[Colab GPU Training<br/>YOLO11n / YOLO11s / YOLOv8n]
    C --> D[Error Analysis &<br/>ONNX Export]
    D --> E[CPU ONNX Runtime<br/>+ IoU Temporal Tracker]
    E --> F[FastAPI REST Service<br/>& Streamlit Demo]
```

## Key Engineering Highlights

### 1. Data-Centric Audit & Cleaning (`scripts/audit_and_clean_dataset.py`)
Automated inspection of the raw dataset uncovered and resolved three critical data quality issues before training:
- **Class Fragmentation (`329 → 51` classes):** Merged duplicated per-sample class fragments (e.g., `102`, `102_1`..`102_50`, `p102` → `p102`) into 51 canonical QCVN 41:2019 codes.
- **Annotation Format Unification:** Converted `1,496` polygon annotations and `313` bounding boxes into `1,808` normalized YOLO bounding boxes.
- **Leakage Prevention:** Removed `1` exact duplicate (SHA-256) and clustered `147` near-duplicate groups (`437` images, including `83` cross-split leak clusters in the raw split) via 64-bit perceptual dHash, then performed **Group-Stratified Splitting** (`1,255` train / `271` valid / `189` test) so every single class is represented across all splits without data leakage.

Full statistics are available in [reports/data_audit_summary.md](reports/data_audit_summary.md).

### 2. Domain-Specific Training Strategy (`notebooks/01_train_and_export_colab.ipynb`)
- **Disabled Horizontal Flip (`fliplr=0.0`):** Preserves directional semantics (e.g., *No Left Turn* `P.123a` vs. *No Right Turn* `P.123b`, *Turn Left Only* `R.301c` vs. *Turn Right Only* `R.301b`).
- **Real-World Road Augmentations:** Online rotation (`degrees=12.0`), perspective warp, brightness/saturation jitter (`hsv_v=0.45`, `hsv_s=0.6`), and multi-scale training (`scale=0.6`) for night/glare/tilted signs.
- **Controlled Benchmarking:** Compares `YOLO11n (baseline)` vs. `YOLO11n (tuned)` vs. `YOLO11s (tuned)` vs. `YOLOv8n (tuned)` on the held-out test set.

### 3. CPU ONNX Runtime + Video Temporal Smoothing (`src/vn_traffic_sign/`)
- **Zero PyTorch Runtime Dependency:** Pure NumPy + OpenCV + ONNX Runtime inference (`TrafficSignONNXDetector`) with vectorized decoding and class-aware NMS.
- **Dashcam Stability:** `TrafficSignTracker` associates signs across frames via IoU matching and applies sliding-window majority voting to eliminate single-frame label flicker.

## Project Structure

```text
.
├── app/
│   ├── api.py                      # FastAPI REST service (/health, /predict/image)
│   └── demo_ui.py                  # Streamlit interactive image & dashcam video demo
├── configs/
│   └── vn_signs_qcvn41.json        # 51-class QCVN 41:2019 Vietnamese/English metadata
├── notebooks/
│   └── 01_train_and_export_colab.ipynb  # Colab GPU training, benchmarking & ONNX export
├── reports/
│   ├── data_audit_report.json      # Machine-readable dataset audit metrics
│   └── data_audit_summary.md       # Human-readable dataset cleaning summary
├── scripts/
│   ├── audit_and_clean_dataset.py  # Deduplication, polygon->bbox, group-stratified split
│   └── benchmark_onnx_cpu.py       # CPU latency (mean/p50/p95 ms) and FPS benchmark
├── src/vn_traffic_sign/
│   ├── detector.py                 # ONNX Runtime YOLO11/YOLOv8 detector
│   ├── labels.py                   # QCVN 41:2019 catalog & color palette
│   ├── tracker.py                  # Multi-object IoU tracker + temporal smoothing
│   └── video_pipeline.py           # Annotated frame rendering & video processor
├── tests/
│   └── test_pipeline.py            # Unit tests for cleaning, decoding, NMS, and tracking
├── Dockerfile
└── requirements.txt
```

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Audit & Clean Raw Dataset
```bash
python scripts/audit_and_clean_dataset.py --zip
```
This outputs the cleaned YOLO dataset to `data/processed/vn_traffic_signs_clean/` and creates `data/processed/vn_traffic_signs_clean.zip` for Colab training.

### 3. Train & Export ONNX on Google Colab
1. Upload `data/processed/vn_traffic_signs_clean.zip` to Google Drive at `/MyDrive/vn_traffic_signs/vn_traffic_signs_clean.zip`.
2. Open `notebooks/01_train_and_export_colab.ipynb` in Google Colab (T4 GPU) and run all cells.
3. Download `best.onnx` from Google Drive and place it at `weights/best.onnx`.

### 4. Benchmark CPU Inference & Run Services
```bash
# Measure CPU latency & FPS
python scripts/benchmark_onnx_cpu.py --model weights/best.onnx

# Launch Streamlit Demo UI
streamlit run app/demo_ui.py

# Launch FastAPI REST Service
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

### 5. Run with Docker
```bash
docker build -t vn-traffic-sign-api .
docker run -p 8000:8000 -v "%cd%/weights:/app/weights" vn-traffic-sign-api
```

### 6. Run Test Suite (Unit + FastAPI Integration + End-to-End ONNX & Video)
```bash
pytest -v
```
All **11/11 tests** pass (`test_pipeline.py` + `test_system_integration.py`), verifying class canonicalization, polygon-to-bbox conversion, letterbox/NMS decoding, temporal tracking, FastAPI error handling (`200`/`400`/`422`), real ONNX inference accuracy on the held-out test set, and end-to-end video processing.

## Benchmark Results (Held-Out Test Set — 189 Images, 51 Classes)

| Experiment | Backbone | Input | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | PyTorch Size (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1 (Baseline, `fliplr=0.5`) | YOLO11n | 640 | 0.9419 | 0.8713 | 0.8908 | 0.8894 | 5.27 |
| Exp 2 (Tuned, `fliplr=0.0`) | YOLO11n | 640 | 0.9487 | 0.8584 | 0.9019 | 0.8804 | 5.27 |
| **Exp 3 (Tuned, `fliplr=0.0`)** | **YOLO11s** | **640** | **0.9681** | **0.8832** | **0.9283** | **0.9257** | **18.33** |
| Exp 4 (Tuned, `fliplr=0.0`) | YOLOv8n | 640 | 0.9745 | 0.8800 | 0.9150 | 0.9124 | 6.23 |

### CPU ONNX Runtime Benchmark (`Exp 3 — YOLO11s`, `weights/best.onnx`)
Measured locally on CPU without GPU (`python scripts/benchmark_onnx_cpu.py --model weights/best.onnx --runs 30`):
- **ONNX Model Size:** `36.25 MB` (simplified ONNX opset 17, `640x640`)
- **Mean Latency:** `148.77 ms` (`p50 = 144.22 ms`, `p95 = 200.07 ms`)
- **Throughput:** `6.72 FPS` on CPU

### Test-Set Error Analysis (`reports/per_class_test_ap50.csv`)
- **42 / 51 classes** achieved `AP@0.5 = 1.000` on the leak-free held-out test set.
- Lowest-performing classes prioritized for future hard-example collection:
  - `p112` (P.112 — No pedestrians): `0.6634`
  - `p136` (P.136 — No straight ahead): `0.6634`
  - `p103c` (P.103c — No left turn for cars): `0.6940`
  - `p205a` (W.205a — Crossroads): `0.7525`
  - `p304` (R.304 — Non-motorized vehicles only): `0.8625`
