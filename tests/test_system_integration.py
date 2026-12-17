"""System integration & end-to-end tests for ONNX inference, FastAPI service, and video pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from app.api import app
from vn_traffic_sign.detector import TrafficSignONNXDetector
from vn_traffic_sign.labels import SignCatalog
from vn_traffic_sign.video_pipeline import process_video

MODEL_PATH = ROOT / "weights" / "best.onnx"
TEST_IMG_DIR = ROOT / "data" / "processed" / "vn_traffic_signs_clean" / "test" / "images"
TEST_LBL_DIR = ROOT / "data" / "processed" / "vn_traffic_signs_clean" / "test" / "labels"


@unittest.skipUnless(MODEL_PATH.exists(), "weights/best.onnx is required for system integration tests")
class TestFastAPIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.sample_images = sorted(TEST_IMG_DIR.glob("*"))

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["num_classes"], 51)
        self.assertEqual(body["standard"], "QCVN 41:2019/BGTVT")

    def test_predict_valid_test_image(self) -> None:
        self.assertTrue(self.sample_images, "No test images found")
        img_path = self.sample_images[0]
        with img_path.open("rb") as f:
            resp = self.client.post(
                "/predict/image",
                params={"conf": 0.25, "iou": 0.45},
                files={"file": (img_path.name, f, "image/jpeg")},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["filename"], img_path.name)
        self.assertGreater(body["latency_ms"], 0.0)
        self.assertGreaterEqual(body["count"], 1)
        det = body["detections"][0]
        self.assertIn("code", det)
        self.assertIn("name_vi", det)
        self.assertGreaterEqual(det["confidence"], 0.25)
        self.assertEqual(len(det["bbox_xyxy"]), 4)

    def test_predict_invalid_image_returns_400(self) -> None:
        resp = self.client.post(
            "/predict/image",
            files={"file": ("corrupt.jpg", b"not-a-valid-image", "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 400)

    def test_predict_invalid_query_params_returns_422(self) -> None:
        img_path = self.sample_images[0]
        with img_path.open("rb") as f:
            resp = self.client.post(
                "/predict/image",
                params={"conf": 1.5},
                files={"file": (img_path.name, f, "image/jpeg")},
            )
        self.assertEqual(resp.status_code, 422)


@unittest.skipUnless(MODEL_PATH.exists(), "weights/best.onnx is required for end-to-end tests")
class TestEndToEndONNXAndVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = TrafficSignONNXDetector(model_path=MODEL_PATH)
        cls.catalog = SignCatalog(ROOT / "configs" / "vn_signs_qcvn41.json")
        cls.sample_images = sorted(TEST_IMG_DIR.glob("*"))[:15]

    def test_onnx_accuracy_on_held_out_test_batch(self) -> None:
        matched = 0
        evaluated = 0

        for img_path in self.sample_images:
            lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
            gt_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not gt_lines:
                continue
            gt_classes = {int(ln.split()[0]) for ln in gt_lines}

            img_bgr = cv2.imread(str(img_path))
            self.assertIsNotNone(img_bgr)
            dets, latency_ms = self.detector.predict(img_bgr, conf_threshold=0.25)
            self.assertGreater(latency_ms, 0.0)

            h, w = img_bgr.shape[:2]
            for d in dets:
                self.assertGreaterEqual(d.x1, 0.0)
                self.assertGreaterEqual(d.y1, 0.0)
                self.assertLessEqual(d.x2, w + 1e-3)
                self.assertLessEqual(d.y2, h + 1e-3)

            pred_classes = {d.class_id for d in dets}
            if gt_classes & pred_classes:
                matched += 1
            evaluated += 1

        self.assertGreater(evaluated, 0)
        hit_rate = matched / evaluated
        self.assertGreaterEqual(hit_rate, 0.80, f"Expected >=80% class hit rate, got {hit_rate:.2%}")

    def test_video_pipeline_end_to_end(self) -> None:
        frames_src = []
        for img_path in self.sample_images[:5]:
            im = cv2.imread(str(img_path))
            if im is not None:
                frames_src.append(cv2.resize(im, (640, 480)))
        self.assertTrue(frames_src)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_vid = Path(tmpdir) / "sample_dashcam.mp4"
            out_vid = Path(tmpdir) / "annotated.mp4"

            writer = cv2.VideoWriter(
                str(in_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480)
            )
            # Duplicate each frame twice so tracker can associate across consecutive frames
            for fr in frames_src:
                writer.write(fr)
                writer.write(fr)
            writer.release()

            total_frames, avg_fps = process_video(
                input_path=in_vid,
                output_path=out_vid,
                detector=self.detector,
                catalog=self.catalog,
                use_tracker=True,
                conf_threshold=0.25,
            )
            self.assertEqual(total_frames, len(frames_src) * 2)
            self.assertGreater(avg_fps, 0.0)
            self.assertTrue(out_vid.exists())
            self.assertGreater(out_vid.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
