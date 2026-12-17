"""Comprehensive QA test suite covering TC-01 through TC-18 from reports/test_plan.md."""

from __future__ import annotations

import concurrent.futures
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Set

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from app.api import app
from vn_traffic_sign.detector import Detection, TrafficSignONNXDetector, decode_yolo_output, letterbox
from vn_traffic_sign.labels import SignCatalog
from vn_traffic_sign.tracker import TrafficSignTracker
from vn_traffic_sign.video_pipeline import draw_detections, process_video

CLEAN_DIR = ROOT / "data" / "processed" / "vn_traffic_signs_clean"
MODEL_PATH = ROOT / "weights" / "best.onnx"
TEST_IMG_DIR = CLEAN_DIR / "test" / "images"
TEST_LBL_DIR = CLEAN_DIR / "test" / "labels"


class TestDataIntegrity(unittest.TestCase):
    """TC-01 to TC-03: Cleaned dataset integrity, zero leakage, and class coverage."""

    @unittest.skipUnless(CLEAN_DIR.exists(), "Cleaned dataset directory not found")
    def test_tc01_labels_and_boxes_valid(self) -> None:
        total_images = 0
        for split in ("train", "valid", "test"):
            img_dir = CLEAN_DIR / split / "images"
            lbl_dir = CLEAN_DIR / split / "labels"
            imgs = sorted(img_dir.glob("*"))
            self.assertGreater(len(imgs), 0, f"Empty {split} image folder")
            for img_path in imgs:
                total_images += 1
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                self.assertTrue(lbl_path.exists(), f"Missing label for {img_path}")
                for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    parts = ln.split()
                    self.assertEqual(len(parts), 5, f"Non-bbox label in {lbl_path}: {ln}")
                    cid = int(parts[0])
                    xc, yc, w, h = (float(x) for x in parts[1:])
                    self.assertGreaterEqual(cid, 0)
                    self.assertLess(cid, 51)
                    self.assertTrue(0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0)
                    self.assertTrue(0.0 < w <= 1.0 and 0.0 < h <= 1.0)
        self.assertGreaterEqual(total_images, 1700)

    @unittest.skipUnless(CLEAN_DIR.exists(), "Cleaned dataset directory not found")
    def test_tc02_zero_cross_split_exact_duplicates(self) -> None:
        hashes_by_split: Dict[str, Set[str]] = {}
        for split in ("train", "valid", "test"):
            s_hashes: Set[str] = set()
            for img_path in (CLEAN_DIR / split / "images").glob("*"):
                s_hashes.add(hashlib.sha256(img_path.read_bytes()).hexdigest())
            hashes_by_split[split] = s_hashes

        self.assertEqual(len(hashes_by_split["train"] & hashes_by_split["valid"]), 0)
        self.assertEqual(len(hashes_by_split["train"] & hashes_by_split["test"]), 0)
        self.assertEqual(len(hashes_by_split["valid"] & hashes_by_split["test"]), 0)

    @unittest.skipUnless(CLEAN_DIR.exists(), "Cleaned dataset directory not found")
    def test_tc03_all_51_classes_present_in_every_split(self) -> None:
        for split in ("train", "valid", "test"):
            present: Set[int] = set()
            for lbl_path in (CLEAN_DIR / split / "labels").glob("*.txt"):
                for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        present.add(int(ln.split()[0]))
            self.assertEqual(len(present), 51, f"Split {split} has only {len(present)}/51 classes")


class TestCoreEdgeCasesAndTracker(unittest.TestCase):
    """TC-04 to TC-07: Preprocessing edge cases, class-aware NMS, and tracker lifecycle."""

    def test_tc04_extreme_aspect_ratios(self) -> None:
        for h, w in ((200, 1920), (1920, 200), (32, 32), (640, 640)):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            padded, scale, _ = letterbox(img, (640, 640))
            self.assertEqual(padded.shape, (640, 640, 3))
            self.assertGreater(scale, 0.0)

    def test_tc05_class_aware_nms_preserves_different_classes(self) -> None:
        raw = np.zeros((1, 55, 2), dtype=np.float32)
        raw[0, :4, 0] = [320.0, 320.0, 80.0, 80.0]
        raw[0, 4 + 3, 0] = 0.88
        raw[0, :4, 1] = [320.0, 320.0, 80.0, 80.0]
        raw[0, 4 + 7, 1] = 0.82
        dets = decode_yolo_output(raw, orig_shape=(640, 640), scale=1.0, pad=(0.0, 0.0))
        self.assertEqual(len(dets), 2)
        self.assertEqual({d.class_id for d in dets}, {3, 7})

    def test_tc06_empty_output_returns_empty_list(self) -> None:
        raw = np.zeros((1, 55, 10), dtype=np.float32)
        dets = decode_yolo_output(raw, orig_shape=(640, 640), scale=1.0, pad=(0.0, 0.0))
        self.assertEqual(dets, [])

    def test_tc07_tracker_occlusion_smoothing_and_expiration(self) -> None:
        tracker = TrafficSignTracker(iou_threshold=0.3, max_misses=3, history_len=5)
        box = (100.0, 100.0, 160.0, 160.0)

        # Build stable track for class 5
        for _ in range(3):
            out = tracker.update([Detection(*box, 0.9, 5)])
            self.assertEqual(out[0].track_id, 1)
            self.assertEqual(out[0].class_id, 5)

        # Brief 2-frame occlusion (<= max_misses=3)
        self.assertEqual(tracker.update([]), [])
        self.assertEqual(tracker.update([]), [])

        # Re-appears with 1 noisy class prediction -> same track_id=1, smoothed class stays 5
        out = tracker.update([Detection(*box, 0.8, 9)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].track_id, 1)
        self.assertEqual(out[0].class_id, 5)

        # Prolonged occlusion (> max_misses=3) -> expires old track, spawns track_id=2
        for _ in range(4):
            tracker.update([])
        out = tracker.update([Detection(*box, 0.9, 5)])
        self.assertEqual(out[0].track_id, 2)


@unittest.skipUnless(MODEL_PATH.exists(), "weights/best.onnx required")
class TestModelAccuracyRobustnessAndSLA(unittest.TestCase):
    """TC-08, TC-09, TC-18: Full test set E2E accuracy, perturbation robustness, and CPU SLA."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = TrafficSignONNXDetector(model_path=MODEL_PATH)
        cls.catalog = SignCatalog(ROOT / "configs" / "vn_signs_qcvn41.json")
        cls.test_images = sorted(TEST_IMG_DIR.glob("*"))

    def test_tc08_full_held_out_test_set_accuracy(self) -> None:
        self.assertEqual(len(self.test_images), 189)
        matched = 0
        evaluated = 0
        total_dets = 0

        for img_path in self.test_images:
            lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
            gt_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not gt_lines:
                continue
            gt_classes = {int(ln.split()[0]) for ln in gt_lines}

            img_bgr = cv2.imread(str(img_path))
            self.assertIsNotNone(img_bgr)
            dets, _ = self.detector.predict(img_bgr, conf_threshold=0.25)
            total_dets += len(dets)

            h, w = img_bgr.shape[:2]
            for d in dets:
                self.assertFalse(np.isnan(d.score) or np.isinf(d.score))
                self.assertTrue(0.0 <= d.x1 <= w + 1e-2 and 0.0 <= d.y1 <= h + 1e-2)
                self.assertTrue(0.0 <= d.x2 <= w + 1e-2 and 0.0 <= d.y2 <= h + 1e-2)

            if gt_classes & {d.class_id for d in dets}:
                matched += 1
            evaluated += 1

        hit_rate = matched / max(1, evaluated)
        print(f"\n[TC-08] Full Test Set ONNX Hit Rate: {matched}/{evaluated} ({hit_rate:.2%}), total_dets={total_dets}")
        self.assertGreaterEqual(hit_rate, 0.90)

    def test_tc09_robustness_under_low_light_blur_and_rotation(self) -> None:
        subset = self.test_images[:25]
        scenarios = {
            "low_light_0.45x": lambda im: np.clip(im.astype(np.float32) * 0.45, 0, 255).astype(np.uint8),
            "gaussian_blur_k5": lambda im: cv2.GaussianBlur(im, (5, 5), 0),
            "rotated_8deg": lambda im: cv2.warpAffine(
                im,
                cv2.getRotationMatrix2D((im.shape[1] / 2.0, im.shape[0] / 2.0), 8.0, 1.0),
                (im.shape[1], im.shape[0]),
                borderMode=cv2.BORDER_REPLICATE,
            ),
        }

        for name, transform in scenarios.items():
            matched = 0
            evaluated = 0
            for img_path in subset:
                lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
                gt_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not gt_lines:
                    continue
                gt_classes = {int(ln.split()[0]) for ln in gt_lines}
                im = transform(cv2.imread(str(img_path)))
                dets, _ = self.detector.predict(im, conf_threshold=0.25)
                if gt_classes & {d.class_id for d in dets}:
                    matched += 1
                evaluated += 1
            rate = matched / max(1, evaluated)
            print(f"\n[TC-09] Robustness ({name}): {matched}/{evaluated} ({rate:.2%})")
            self.assertGreaterEqual(rate, 0.75, f"Robustness too low under {name}: {rate:.2%}")

    def test_tc18_cpu_performance_sla(self) -> None:
        dummy = np.random.randint(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        for _ in range(3):
            self.detector.predict(dummy)
        latencies = [self.detector.predict(dummy)[1] for _ in range(15)]
        mean_ms = float(np.mean(latencies))
        p95_ms = float(np.percentile(latencies, 95))
        fps = 1000.0 / mean_ms
        print(f"\n[TC-18] CPU SLA: mean={mean_ms:.2f}ms, p95={p95_ms:.2f}ms, fps={fps:.2f}")
        self.assertLess(mean_ms, 250.0)
        self.assertLess(p95_ms, 350.0)
        self.assertGreater(fps, 4.0)


@unittest.skipUnless(MODEL_PATH.exists(), "weights/best.onnx required")
class TestAPIVideoAndRendering(unittest.TestCase):
    """TC-10 to TC-17: API multi-format, negative, concurrency, video pipeline, and rendering."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.detector = TrafficSignONNXDetector(model_path=MODEL_PATH)
        cls.catalog = SignCatalog(ROOT / "configs" / "vn_signs_qcvn41.json")
        cls.sample_images = sorted(TEST_IMG_DIR.glob("*"))[:5]

    def test_tc10_api_health(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["num_classes"], 51)

    def test_tc11_api_multiformat_uploads(self) -> None:
        im = cv2.imread(str(self.sample_images[0]))
        for ext, mime in ((".jpg", "image/jpeg"), (".png", "image/png"), (".webp", "image/webp")):
            ok, buf = cv2.imencode(ext, im)
            self.assertTrue(ok)
            r = self.client.post(
                "/predict/image",
                files={"file": (f"sample{ext}", buf.tobytes(), mime)},
            )
            self.assertEqual(r.status_code, 200, f"Failed on format {ext}")
            self.assertGreaterEqual(r.json()["count"], 1)

    def test_tc12_api_empty_and_corrupt_payload(self) -> None:
        for payload in (b"", b"random-non-image-bytes"):
            r = self.client.post(
                "/predict/image",
                files={"file": ("bad.jpg", payload, "image/jpeg")},
            )
            self.assertEqual(r.status_code, 400)

    def test_tc13_api_invalid_query_params(self) -> None:
        raw_bytes = self.sample_images[0].read_bytes()
        for params in ({"conf": 1.5}, {"conf": 0.0}, {"iou": 0.99}):
            r = self.client.post(
                "/predict/image",
                params=params,
                files={"file": ("test.jpg", raw_bytes, "image/jpeg")},
            )
            self.assertEqual(r.status_code, 422)

    def test_tc14_api_concurrent_requests(self) -> None:
        raw_bytes = self.sample_images[0].read_bytes()

        def call_once() -> int:
            r = self.client.post(
                "/predict/image",
                files={"file": ("concurrent.jpg", raw_bytes, "image/jpeg")},
            )
            self.assertEqual(r.status_code, 200)
            return int(r.json()["count"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            counts = list(ex.map(lambda _: call_once(), range(5)))
        self.assertEqual(len(set(counts)), 1, f"Inconsistent concurrent results: {counts}")

    def test_tc15_video_pipeline_tracker_on_and_off(self) -> None:
        frames = [cv2.resize(cv2.imread(str(p)), (640, 480)) for p in self.sample_images[:5]]
        with tempfile.TemporaryDirectory() as tmpdir:
            in_vid = Path(tmpdir) / "dashcam.mp4"
            writer = cv2.VideoWriter(str(in_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
            for fr in frames:
                writer.write(fr)
                writer.write(fr)
            writer.release()

            for use_tracker in (True, False):
                out_vid = Path(tmpdir) / f"out_tracker_{use_tracker}.mp4"
                n_frames, fps = process_video(
                    in_vid, out_vid, self.detector, self.catalog, use_tracker=use_tracker
                )
                self.assertEqual(n_frames, 10)
                self.assertGreater(fps, 0.0)
                self.assertTrue(out_vid.exists() and out_vid.stat().st_size > 0)

    def test_tc16_video_invalid_path_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            process_video("non_existent_video.mp4", "out.mp4", self.detector, self.catalog)

    def test_tc17_rendering_overlay_sanity(self) -> None:
        im = cv2.imread(str(self.sample_images[0]))
        dets, _ = self.detector.predict(im, conf_threshold=0.25)
        rendered = draw_detections(im, dets, self.catalog, fps=6.7)
        self.assertEqual(rendered.shape, im.shape)
        self.assertGreater(int(np.abs(rendered.astype(int) - im.astype(int)).sum()), 0)


if __name__ == "__main__":
    unittest.main()
