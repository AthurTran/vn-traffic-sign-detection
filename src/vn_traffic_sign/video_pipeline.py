"""Visualization helpers and dashcam video inference pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np

from .detector import Detection, TrafficSignONNXDetector
from .labels import SignCatalog
from .tracker import TrackedSign, TrafficSignTracker


def draw_detections(
    image_bgr: np.ndarray,
    items: Iterable[Detection | TrackedSign],
    catalog: SignCatalog,
    fps: float | None = None,
) -> np.ndarray:
    """Render traffic sign bounding boxes, QCVN codes, and optional FPS overlay."""
    canvas = image_bgr.copy()
    for item in items:
        info = catalog.get_by_id(item.class_id)
        color = info.color_bgr
        x1, y1, x2, y2 = int(item.x1), int(item.y1), int(item.x2), int(item.y2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        prefix = f"#{item.track_id} " if isinstance(item, TrackedSign) else ""
        label = f"{prefix}{info.code} ({item.score:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y1 - th - 8)
        cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 8, y_top + th + 8), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, y_top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if fps is not None:
        hud = f"CPU ONNX | {fps:.1f} FPS"
        cv2.rectangle(canvas, (10, 10), (230, 42), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            hud,
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 255, 120),
            2,
            cv2.LINE_AA,
        )
    return canvas


def process_video(
    input_path: Path | str,
    output_path: Path | str,
    detector: TrafficSignONNXDetector,
    catalog: SignCatalog,
    use_tracker: bool = True,
    conf_threshold: float = 0.30,
) -> Tuple[int, float]:
    """Run frame-by-frame detection + tracking on a video file and return (frames, avg_fps)."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps_in, (width, height))

    tracker = TrafficSignTracker(iou_threshold=0.3, max_misses=8, history_len=7)
    total_frames = 0
    total_latency_ms = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets, latency_ms = detector.predict(frame, conf_threshold=conf_threshold)
            total_frames += 1
            total_latency_ms += latency_ms
            cur_fps = 1000.0 / max(1e-3, latency_ms)

            items = tracker.update(dets) if use_tracker else dets
            annotated = draw_detections(frame, items, catalog, fps=cur_fps)
            writer.write(annotated)
    finally:
        cap.release()
        writer.release()

    avg_fps = (total_frames * 1000.0 / total_latency_ms) if total_latency_ms > 0 else 0.0
    return total_frames, avg_fps
