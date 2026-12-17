"""Unit tests for dataset cleaning, YOLO ONNX decoding, and temporal tracking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_and_clean_dataset import canonicalize_class_name, parse_yolo_line_to_bbox
from vn_traffic_sign.detector import Detection, decode_yolo_output, letterbox
from vn_traffic_sign.labels import SignCatalog
from vn_traffic_sign.tracker import TrafficSignTracker


class TestDataCleaning(unittest.TestCase):
    def test_canonicalize_fragmented_classes(self) -> None:
        self.assertEqual(canonicalize_class_name("102"), "p102")
        self.assertEqual(canonicalize_class_name("102_17"), "p102")
        self.assertEqual(canonicalize_class_name("p102"), "p102")
        self.assertEqual(canonicalize_class_name("103a_51"), "p103a")
        self.assertEqual(canonicalize_class_name("p301c"), "p301c")

    def test_polygon_to_bbox_conversion(self) -> None:
        # 4-point polygon spanning x in [0.2, 0.4], y in [0.1, 0.5]
        line = "5 0.2 0.1 0.4 0.1 0.4 0.5 0.2 0.5"
        parsed = parse_yolo_line_to_bbox(line)
        self.assertIsNotNone(parsed)
        cid, xc, yc, w, h, is_poly = parsed
        self.assertEqual(cid, 5)
        self.assertTrue(is_poly)
        self.assertAlmostEqual(xc, 0.3, places=5)
        self.assertAlmostEqual(yc, 0.3, places=5)
        self.assertAlmostEqual(w, 0.2, places=5)
        self.assertAlmostEqual(h, 0.4, places=5)


class TestDetectorAndCatalog(unittest.TestCase):
    def test_catalog_loads_51_signs(self) -> None:
        catalog = SignCatalog(ROOT / "configs" / "vn_signs_qcvn41.json")
        self.assertEqual(len(catalog.ordered_keys), 51)
        info = catalog.get_by_key("p102")
        self.assertEqual(info.code, "P.102")
        self.assertEqual(info.group, "prohibition")

    def test_letterbox_and_decode_nms(self) -> None:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        padded, scale, pad = letterbox(img, (640, 640))
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 1.0, places=5)
        self.assertEqual(pad, (0.0, 140.0))

        # Synthetic YOLO output tensor (1, 4 + 51, 2) with two overlapping boxes of class 1
        raw = np.zeros((1, 55, 2), dtype=np.float32)
        # Anchor 0: higher confidence
        raw[0, :4, 0] = [320.0, 320.0, 100.0, 100.0]
        raw[0, 4 + 1, 0] = 0.90
        # Anchor 1: overlapping lower confidence same class -> should be suppressed by NMS
        raw[0, :4, 1] = [325.0, 322.0, 100.0, 100.0]
        raw[0, 4 + 1, 1] = 0.65

        dets = decode_yolo_output(raw, orig_shape=(360, 640), scale=scale, pad=pad)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 1)
        self.assertAlmostEqual(dets[0].score, 0.90, places=4)


class TestTemporalTracker(unittest.TestCase):
    def test_temporal_majority_smoothing(self) -> None:
        tracker = TrafficSignTracker(iou_threshold=0.3, history_len=5)
        # 3 frames of class 10, then 1 noisy frame of class 12 -> smoothed stays 10
        for cls_id in (10, 10, 10, 12):
            tracks = tracker.update([Detection(100, 100, 160, 160, 0.85, cls_id)])
            self.assertEqual(len(tracks), 1)
            self.assertEqual(tracks[0].track_id, 1)
            self.assertEqual(tracks[0].class_id, 10)


if __name__ == "__main__":
    unittest.main()
