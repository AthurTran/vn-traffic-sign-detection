"""Streamlit interactive demo for Vietnamese traffic sign detection & video tracking."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vn_traffic_sign.detector import TrafficSignONNXDetector
from vn_traffic_sign.labels import SignCatalog
from vn_traffic_sign.video_pipeline import draw_detections, process_video

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "weights" / "best.onnx"
CATALOG_PATH = ROOT / "configs" / "vn_signs_qcvn41.json"
EXAMPLES_DIR = ROOT / "examples"

st.set_page_config(page_title="VN Traffic Sign Detector", layout="wide")
st.title("Vietnamese Traffic Sign Detection (QCVN 41:2019)")
st.caption("CPU ONNX Runtime inference with multi-frame IoU tracking & temporal class smoothing")

catalog = SignCatalog(CATALOG_PATH)

with st.sidebar:
    st.header("Inference Settings")
    conf_thres = st.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
    iou_thres = st.slider("NMS IoU Threshold", 0.20, 0.80, 0.45, 0.05)
    use_tracker = st.checkbox("Enable Video Tracking + Temporal Smoothing", value=True)
    st.divider()
    st.markdown(f"**Classes:** {len(catalog.ordered_keys)} signs ({catalog.standard})")
    st.markdown("**Runtime:** ONNX Runtime (CPU)")


@st.cache_resource
def load_detector(path: str) -> TrafficSignONNXDetector:
    return TrafficSignONNXDetector(model_path=path)


if not MODEL_PATH.exists():
    st.warning(
        f"ONNX weights not found at `{MODEL_PATH}`. "
        "Place `best.onnx` in `weights/` to run live inference."
    )
    st.stop()

detector = load_detector(str(MODEL_PATH))

tab_img, tab_vid = st.tabs(["Image Detection", "Dashcam Video Tracking"])

with tab_img:
    sample_files = sorted(EXAMPLES_DIR.glob("*.jpg")) if EXAMPLES_DIR.exists() else []
    selected_sample = None
    if sample_files:
        sample_names = ["-- Upload your own image --"] + [p.name for p in sample_files]
        choice = st.selectbox("Quick test with a sample road image:", sample_names)
        if choice != "-- Upload your own image --":
            selected_sample = EXAMPLES_DIR / choice

    uploaded_img = st.file_uploader("Or upload a road image", type=["jpg", "jpeg", "png", "webp"])

    image_bgr = None
    if uploaded_img is not None:
        buf = np.frombuffer(uploaded_img.read(), dtype=np.uint8)
        image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif selected_sample is not None:
        image_bgr = cv2.imread(str(selected_sample))

    if image_bgr is not None:
        dets, latency_ms = detector.predict(
            image_bgr, conf_threshold=conf_thres, iou_threshold=iou_thres
        )
        annotated = draw_detections(image_bgr, dets, catalog)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col2:
            st.metric("CPU Inference Latency", f"{latency_ms:.1f} ms")
            st.metric("Detected Signs", len(dets))
            if dets:
                rows = []
                for d in dets:
                    info = catalog.get_by_id(d.class_id)
                    rows.append(
                        {
                            "Code": info.code,
                            "Vietnamese": info.vi,
                            "Group": info.group,
                            "Conf": round(d.score, 3),
                        }
                    )
                st.dataframe(rows, use_container_width=True)

with tab_vid:
    uploaded_vid = st.file_uploader("Upload a dashcam video (MP4/AVI/MOV)", type=["mp4", "avi", "mov"])
    if uploaded_vid is not None and st.button("Run Detection on Video", type="primary"):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / uploaded_vid.name
            out_path = Path(tmpdir) / "annotated.mp4"
            in_path.write_bytes(uploaded_vid.read())

            with st.spinner("Processing video frames on CPU..."):
                frames, avg_fps = process_video(
                    input_path=in_path,
                    output_path=out_path,
                    detector=detector,
                    catalog=catalog,
                    use_tracker=use_tracker,
                    conf_threshold=conf_thres,
                )

            st.success(f"Processed {frames} frames at {avg_fps:.1f} FPS (CPU ONNX).")
            st.video(out_path.read_bytes())
