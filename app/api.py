"""FastAPI REST service for Vietnamese traffic sign detection."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vn_traffic_sign.detector import TrafficSignONNXDetector
from vn_traffic_sign.labels import SignCatalog

MODEL_PATH = Path(os.getenv("MODEL_PATH", "weights/best.onnx"))
CATALOG_PATH = Path(os.getenv("CATALOG_PATH", "configs/vn_signs_qcvn41.json"))

app = FastAPI(
    title="Vietnamese Traffic Sign Detection API",
    version="1.0.0",
    description="Real-time QCVN 41:2019 traffic sign detection powered by ONNX Runtime.",
)

catalog = SignCatalog(CATALOG_PATH)
_detector: TrafficSignONNXDetector | None = None


def get_detector() -> TrafficSignONNXDetector:
    global _detector
    if _detector is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model weights not found at {MODEL_PATH}.",
            )
        _detector = TrafficSignONNXDetector(model_path=MODEL_PATH)
    return _detector


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
        "num_classes": len(catalog.ordered_keys),
        "standard": catalog.standard,
    }


@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    conf: float = Query(0.30, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.10, le=0.90),
) -> Dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image file.")
    buf = np.frombuffer(content, dtype=np.uint8)
    image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    detector = get_detector()
    dets, latency_ms = detector.predict(image_bgr, conf_threshold=conf, iou_threshold=iou)

    results: List[Dict[str, Any]] = []
    for d in dets:
        info = catalog.get_by_id(d.class_id)
        results.append(
            {
                "class_id": d.class_id,
                "key": info.key,
                "code": info.code,
                "name_vi": info.vi,
                "name_en": info.en,
                "group": info.group,
                "confidence": round(d.score, 4),
                "bbox_xyxy": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)],
            }
        )

    return {
        "filename": file.filename,
        "image_size": [int(image_bgr.shape[1]), int(image_bgr.shape[0])],
        "latency_ms": round(latency_ms, 2),
        "count": len(results),
        "detections": results,
    }
