"""Lightweight ONNX Runtime detector for YOLO11/YOLOv8 traffic sign models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


def letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize image with unchanged aspect ratio using padding."""
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (pad_w, pad_h)


def compute_iou_matrix(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(1e-6, area_a + area_b - inter)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = compute_iou_matrix(boxes[i], boxes[order[1:]])
        remaining = np.where(ious <= iou_threshold)[0]
        order = order[remaining + 1]
    return keep


def decode_yolo_output(
    raw_output: np.ndarray,
    orig_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[float, float],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    channels_first: bool = True,
) -> List[Detection]:
    """Decode Ultralytics YOLO11/YOLOv8 ONNX output tensor of shape (1, 4+C, N)."""
    preds = raw_output
    if preds.ndim == 3:
        preds = preds[0]
    # Ultralytics exports (4 + num_classes, num_anchors); transpose to (num_anchors, 4 + C)
    if channels_first:
        preds = preds.T

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(class_scores)), class_ids]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # Convert cx, cy, w, h -> x1, y1, x2, y2 and undo letterbox
    pad_w, pad_h = pad
    orig_h, orig_w = orig_shape
    x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_w) / scale
    y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_h) / scale
    x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_w) / scale
    y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_h) / scale

    boxes_xyxy = np.stack(
        [
            np.clip(x1, 0, orig_w),
            np.clip(y1, 0, orig_h),
            np.clip(x2, 0, orig_w),
            np.clip(y2, 0, orig_h),
        ],
        axis=1,
    )

    # Class-aware NMS via coordinate offset
    max_wh = max(orig_w, orig_h) + 1.0
    offsets = class_ids.astype(np.float32) * max_wh
    keep_idx = nms_boxes(boxes_xyxy + offsets[:, None], scores, iou_threshold)

    return [
        Detection(
            x1=float(boxes_xyxy[i, 0]),
            y1=float(boxes_xyxy[i, 1]),
            x2=float(boxes_xyxy[i, 2]),
            y2=float(boxes_xyxy[i, 3]),
            score=float(scores[i]),
            class_id=int(class_ids[i]),
        )
        for i in keep_idx
    ]


class TrafficSignONNXDetector:
    """CPU-optimized ONNX Runtime inference wrapper for YOLO traffic sign models."""

    def __init__(
        self,
        model_path: Path | str,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        num_threads: int = 0,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            sess_options.intra_op_num_threads = num_threads

        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=sess_options, providers=providers
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        padded, scale, pad = letterbox(image_bgr, (self.imgsz, self.imgsz))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(tensor), scale, pad

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> Tuple[List[Detection], float]:
        """Run inference and return (detections, latency_ms)."""
        t0 = time.perf_counter()
        tensor, scale, pad = self.preprocess(image_bgr)
        raw_out = self.session.run([self.output_name], {self.input_name: tensor})[0]
        detections = decode_yolo_output(
            raw_output=raw_out,
            orig_shape=image_bgr.shape[:2],
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold if conf_threshold is None else conf_threshold,
            iou_threshold=self.iou_threshold if iou_threshold is None else iou_threshold,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return detections, latency_ms
