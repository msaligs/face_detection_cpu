"""Unit tests for ROI filtering and lightweight centroid + IoU tracking."""

from __future__ import annotations

import unittest

import numpy as np

from src.config import ROIConfig, TrackingConfig
from src.detector import DetectedFace
from src.roi import ROIFilter
from src.tracker import CentroidIoUTracker


def _make_det(x: float, y: float, w: float = 80.0, h: float = 80.0, score: float = 0.92) -> DetectedFace:
    bbox = np.array([x, y, w, h], dtype=np.float32)
    landmarks = np.array(
        [
            [x + 0.30 * w, y + 0.35 * h],
            [x + 0.70 * w, y + 0.35 * h],
            [x + 0.50 * w, y + 0.55 * h],
            [x + 0.35 * w, y + 0.75 * h],
            [x + 0.65 * w, y + 0.75 * h],
        ],
        dtype=np.float32,
    )
    raw = np.zeros((15,), dtype=np.float32)
    raw[0:4] = bbox
    raw[4:14] = landmarks.reshape(-1)
    raw[14] = score
    return DetectedFace(bbox=bbox, landmarks=landmarks, score=score, raw_row=raw)


class TestROIFilter(unittest.TestCase):
    def test_normalized_center_filtering(self) -> None:
        roi = ROIFilter(ROIConfig(enabled=True, normalized=True, x1=0.25, y1=0.25, x2=0.75, y2=0.75))
        inside = _make_det(260, 200, 80, 80)
        outside = _make_det(10, 10, 80, 80)
        filtered = roi.filter_detections([inside, outside], 640, 480)
        self.assertEqual(len(filtered), 1)
        self.assertAlmostEqual(float(filtered[0].bbox[0]), 260.0)

    def test_overlap_mode(self) -> None:
        roi = ROIFilter(
            ROIConfig(
                enabled=True,
                normalized=False,
                x1=100,
                y1=100,
                x2=300,
                y2=300,
                match_mode="overlap",
                min_overlap=0.5,
            )
        )
        mostly_in = _make_det(120, 120, 80, 80)
        mostly_out = _make_det(30, 120, 80, 80)
        filtered = roi.filter_detections([mostly_in, mostly_out], 640, 480)
        self.assertEqual(len(filtered), 1)


class TestCentroidIoUTracker(unittest.TestCase):
    def test_enter_move_leave_and_reenter(self) -> None:
        tracker = CentroidIoUTracker(
            TrackingConfig(max_missed_frames=2, iou_threshold=0.15, max_centroid_distance=2.2)
        )

        tracks = tracker.update([_make_det(100, 100, 80, 80)], now_ts=1.0)
        self.assertEqual(len(tracks), 1)
        tid1 = tracks[0].track_id

        tracks = tracker.update([_make_det(170, 102, 80, 80)], now_ts=2.0)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, tid1)

        tracker.update([], now_ts=3.0)
        tracker.update([], now_ts=4.0)
        tracks = tracker.update([], now_ts=5.0)
        self.assertEqual(len(tracks), 0)

        tracks = tracker.update([_make_det(110, 100, 80, 80)], now_ts=6.0)
        self.assertEqual(len(tracks), 1)
        self.assertNotEqual(tracks[0].track_id, tid1)

    def test_crossing_people_with_brief_occlusion(self) -> None:
        tracker = CentroidIoUTracker(TrackingConfig(max_missed_frames=2, velocity_damping=0.85))

        tracks = tracker.update([_make_det(80, 120), _make_det(400, 120)], now_ts=1.0)
        left_id, right_id = tracks[0].track_id, tracks[1].track_id

        tracks = tracker.update([_make_det(150, 120), _make_det(330, 120)], now_ts=2.0)
        self.assertEqual({t.track_id for t in tracks}, {left_id, right_id})

        tracks = tracker.update([_make_det(220, 120)], now_ts=3.0)
        by_id = {t.track_id: t for t in tracks}
        self.assertIn(left_id, by_id)
        self.assertIn(right_id, by_id)

        tracks = tracker.update([_make_det(290, 120), _make_det(190, 120)], now_ts=4.0)
        by_id = {t.track_id: t for t in tracks}
        self.assertEqual(set(by_id.keys()), {left_id, right_id})
        self.assertGreater(by_id[left_id].centroid[0], by_id[right_id].centroid[0])


if __name__ == "__main__":
    unittest.main()
