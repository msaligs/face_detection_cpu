"""Unit tests for LK multi-face tracking and temporal identity stabilization."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.detector import DetectedFace
from src.recognizer import MatchResult
from src.stabilizer import IdentityStabilizer
from src.tracker import MultiFaceTracker, compute_iou_matrix


class TestTrackerAndStabilizer(unittest.TestCase):
    def test_stabilizer_prevents_single_frame_flicker(self) -> None:
        stab = IdentityStabilizer(window_size=7, confirm_frames=2, hysteresis_margin=0.04)
        thresh = 0.38

        # Two consistent hits confirm Alice
        n, _, known = stab.update(MatchResult("Alice", 0.44, "Alice", 0.44, True), thresh)
        self.assertFalse(known)
        n, _, known = stab.update(MatchResult("Alice", 0.45, "Alice", 0.45, True), thresh)
        self.assertTrue(known)
        self.assertEqual(n, "Alice")

        # A brief 1-frame dip below threshold must NOT flicker to UNKNOWN
        n, _, known = stab.update(MatchResult("UNKNOWN", 0.30, "Alice", 0.30, False), thresh)
        self.assertTrue(known)
        self.assertEqual(n, "Alice")

        # Sustained low scores eventually transition back to UNKNOWN
        for _ in range(5):
            n, _, known = stab.update(MatchResult("UNKNOWN", 0.15, "Bob", 0.15, False), thresh)
        self.assertFalse(known)
        self.assertEqual(n, "UNKNOWN")

    def test_multi_face_iou_and_optical_flow_tracking(self) -> None:
        boxes_a = np.array([[10, 10, 50, 50], [200, 100, 60, 60]], dtype=np.float32)
        boxes_b = np.array([[12, 12, 50, 50]], dtype=np.float32)
        iou = compute_iou_matrix(boxes_a, boxes_b)
        self.assertGreater(iou[0, 0], 0.8)
        self.assertEqual(iou[1, 0], 0.0)

        tracker = MultiFaceTracker(iou_threshold=0.25, max_missed=4)
        frame1 = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(frame1, (100, 100), 30, (200, 200, 200), -1)
        cv2.circle(frame1, (90, 92), 4, (20, 20, 20), -1)
        cv2.circle(frame1, (110, 92), 4, (20, 20, 20), -1)
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

        bbox = np.array([70.0, 70.0, 60.0, 60.0], dtype=np.float32)
        lm = np.array([[90, 92], [110, 92], [100, 102], [92, 114], [108, 114]], dtype=np.float32)
        raw = np.concatenate([bbox, lm.reshape(-1), [0.95]]).astype(np.float32)
        det = DetectedFace(bbox=bbox, landmarks=lm, score=0.95, raw_row=raw)

        tracks = tracker.update_with_detections(gray1, [det])
        self.assertEqual(len(tracks), 1)
        tid = tracks[0].track_id

        # Shift texture by +8 px right and verify optical flow follows
        frame2 = np.roll(frame1, 8, axis=1)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        tracks2 = tracker.track_only(gray2)
        self.assertEqual(len(tracks2), 1)
        self.assertEqual(tracks2[0].track_id, tid)
        self.assertGreater(tracks2[0].bbox[0], 73.0)


if __name__ == "__main__":
    unittest.main()
