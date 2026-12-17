"""Benchmark ONNX Runtime CPU latency and throughput for a trained traffic sign model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vn_traffic_sign.detector import TrafficSignONNXDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ONNX traffic sign detector on CPU.")
    parser.add_argument("--model", type=Path, default=Path("weights/best.onnx"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(
            f"ONNX model not found at {args.model}. Export it from Colab and place it in weights/best.onnx."
        )

    detector = TrafficSignONNXDetector(
        model_path=args.model, imgsz=args.imgsz, num_threads=args.threads
    )
    dummy = np.random.randint(0, 255, size=(720, 1280, 3), dtype=np.uint8)

    for _ in range(args.warmup):
        detector.predict(dummy)

    latencies = [detector.predict(dummy)[1] for _ in range(args.runs)]
    arr = np.asarray(latencies, dtype=np.float64)
    mean_ms = float(np.mean(arr))

    summary = {
        "model": str(args.model),
        "model_size_mb": round(args.model.stat().st_size / (1024 * 1024), 2),
        "imgsz": args.imgsz,
        "runs": args.runs,
        "mean_latency_ms": round(mean_ms, 2),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "avg_fps": round(1000.0 / max(1e-6, mean_ms), 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
