"""Multi-object IoU tracker with temporal class smoothing for dashcam video."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

import numpy as np

from .detector import Detection


@dataclass
class TrackedSign:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    raw_class_id: int
    hits: int
    misses: int = 0
    class_history: Deque[int] = field(default_factory=lambda: deque(maxlen=7))

    @property
    def smoothed_class_id(self) -> int:
        if not self.class_history:
            return self.raw_class_id
        return Counter(self.class_history).most_common(1)[0][0]


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


class TrafficSignTracker:
    """Associates detections across frames and stabilizes class predictions via majority vote."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_misses: int = 8,
        history_len: int = 7,
        min_hits: int = 1,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.history_len = history_len
        self.min_hits = min_hits
        self._next_id = 1
        self._tracks: Dict[int, TrackedSign] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, detections: List[Detection]) -> List[TrackedSign]:
        track_ids = list(self._tracks.keys())
        matched_tracks = set()
        matched_dets = set()

        if track_ids and detections:
            iou_mat = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
            for ti, tid in enumerate(track_ids):
                tr = self._tracks[tid]
                for di, det in enumerate(detections):
                    iou_mat[ti, di] = _box_iou((tr.x1, tr.y1, tr.x2, tr.y2), det.bbox)

            # Greedy highest-IoU matching
            while True:
                ti, di = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                best_iou = float(iou_mat[ti, di])
                if best_iou < self.iou_threshold:
                    break
                tid = track_ids[int(ti)]
                det = detections[int(di)]
                tr = self._tracks[tid]
                tr.x1, tr.y1, tr.x2, tr.y2 = det.x1, det.y1, det.x2, det.y2
                tr.score = det.score
                tr.raw_class_id = det.class_id
                tr.class_history.append(det.class_id)
                tr.class_id = tr.smoothed_class_id
                tr.hits += 1
                tr.misses = 0

                matched_tracks.add(tid)
                matched_dets.add(int(di))
                iou_mat[ti, :] = -1.0
                iou_mat[:, di] = -1.0

        # Age unmatched tracks
        expired = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.misses += 1
                if tr.misses > self.max_misses:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            hist: Deque[int] = deque([det.class_id], maxlen=self.history_len)
            self._tracks[self._next_id] = TrackedSign(
                track_id=self._next_id,
                x1=det.x1,
                y1=det.y1,
                x2=det.x2,
                y2=det.y2,
                score=det.score,
                class_id=det.class_id,
                raw_class_id=det.class_id,
                hits=1,
                misses=0,
                class_history=hist,
            )
            self._next_id += 1

        return [
            tr
            for tr in self._tracks.values()
            if tr.misses == 0 and tr.hits >= self.min_hits
        ]
