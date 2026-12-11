"""Unit tests for pluggable recognition, quality gate, caching, and state machine."""

from __future__ import annotations

import unittest

import numpy as np

from src.config import QualityConfig, RecognitionConfig
from src.recognizer import (
    BaseFaceRecognizer,
    GalleryMatcher,
    create_recognizer,
    register_recognizer,
)
from src.tracker import FaceTrack, TrackRecognitionController, TrackState


def _sharp_frame(w: int = 320, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            img[y : y + 8, x : x + 8] = 200 if ((x // 8) + (y // 8)) % 2 == 0 else 60
    return img


def _blurry_frame(w: int = 320, h: int = 240) -> np.ndarray:
    return np.full((h, w, 3), 128, dtype=np.uint8)


def _make_track(track_id: int = 1, size: float = 80.0, score: float = 0.90) -> FaceTrack:
    x, y = 100.0, 80.0
    bbox = np.array([x, y, size, size], dtype=np.float32)
    landmarks = np.array(
        [
            [x + 0.30 * size, y + 0.35 * size],
            [x + 0.70 * size, y + 0.35 * size],
            [x + 0.50 * size, y + 0.55 * size],
            [x + 0.35 * size, y + 0.75 * size],
            [x + 0.65 * size, y + 0.75 * size],
        ],
        dtype=np.float32,
    )
    raw = np.zeros((15,), dtype=np.float32)
    raw[0:4] = bbox
    raw[4:14] = landmarks.reshape(-1)
    raw[14] = score
    return FaceTrack(
        track_id=track_id,
        bbox=bbox,
        centroid=(x + size * 0.5, y + size * 0.5),
        landmarks=landmarks,
        det_score=score,
        raw_row=raw,
        last_seen_ts=1.0,
    )


class _FakeRecognizer(BaseFaceRecognizer):
    architecture_name = "fake"

    def __init__(self, embedding_dim: int = 128) -> None:
        self.embedding_dim = embedding_dim
        self.calls = 0
        self.next_embedding = np.zeros((embedding_dim,), dtype=np.float32)
        self.next_embedding[0] = 1.0

    def align_crop(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray:
        return np.zeros((112, 112, 3), dtype=np.uint8)

    def extract_embedding_from_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        self.calls += 1
        emb = self.next_embedding.copy()
        emb /= np.linalg.norm(emb)
        return emb


class TestRecognitionStateMachine(unittest.TestCase):
    def _build_gallery(self) -> GalleryMatcher:
        alice = np.zeros((1, 128), dtype=np.float32)
        alice[0, 0] = 1.0
        bob = np.zeros((1, 128), dtype=np.float32)
        bob[0, 1] = 1.0
        return GalleryMatcher({"Alice": alice, "Bob": bob})

    def test_confirmed_track_caches_identity_and_skips_sface(self) -> None:
        rec = _FakeRecognizer()
        ctrl = TrackRecognitionController(
            recognizer=rec,
            matcher=self._build_gallery(),
            rec_config=RecognitionConfig(similarity_threshold=0.38, strong_threshold=0.48),
            quality_config=QualityConfig(
                min_face_size=40, min_det_score=0.72, min_sharpness=20.0
            ),
        )
        frame = _sharp_frame()
        track = _make_track()

        res1 = ctrl.evaluate_track(track, frame, now_ts=1.0)
        self.assertTrue(res1.ran_recognition)
        self.assertEqual(track.state, TrackState.CONFIRMED)
        self.assertEqual(track.confirmed_gallery_key, "Alice")
        self.assertEqual(rec.calls, 1)

        for t in range(2, 7):
            res = ctrl.evaluate_track(track, frame, now_ts=float(t))
            self.assertFalse(res.ran_recognition)
        self.assertEqual(rec.calls, 1)

    def test_quality_gate_skips_blurry_and_small_faces(self) -> None:
        rec = _FakeRecognizer()
        ctrl = TrackRecognitionController(
            recognizer=rec,
            matcher=self._build_gallery(),
            rec_config=RecognitionConfig(),
            quality_config=QualityConfig(min_face_size=50, min_sharpness=25.0),
        )
        res_blur = ctrl.evaluate_track(_make_track(size=80.0), _blurry_frame(), now_ts=1.0)
        self.assertFalse(res_blur.ran_recognition)
        self.assertEqual(rec.calls, 0)

        res_small = ctrl.evaluate_track(_make_track(size=30.0), _sharp_frame(), now_ts=2.0)
        self.assertFalse(res_small.ran_recognition)
        self.assertEqual(rec.calls, 0)

    def test_borderline_temporal_confirmation(self) -> None:
        rec = _FakeRecognizer()
        emb = np.zeros((128,), dtype=np.float32)
        emb[0] = 0.42
        emb[2] = float(np.sqrt(1.0 - 0.42**2))
        rec.next_embedding = emb

        ctrl = TrackRecognitionController(
            recognizer=rec,
            matcher=self._build_gallery(),
            rec_config=RecognitionConfig(
                similarity_threshold=0.38,
                strong_threshold=0.48,
                confirm_hits=2,
                confirm_window=4,
            ),
            quality_config=QualityConfig(
                min_face_size=40, min_det_score=0.72, min_sharpness=20.0
            ),
        )
        frame = _sharp_frame()
        track = _make_track()

        res1 = ctrl.evaluate_track(track, frame, now_ts=1.0)
        self.assertTrue(res1.ran_recognition)
        self.assertEqual(track.state, TrackState.UNCERTAIN)

        res2 = ctrl.evaluate_track(track, frame, now_ts=2.0)
        self.assertTrue(res2.ran_recognition)
        self.assertEqual(track.state, TrackState.CONFIRMED)
        self.assertEqual(track.confirmed_gallery_key, "Alice")

        res3 = ctrl.evaluate_track(track, frame, now_ts=3.0)
        self.assertFalse(res3.ran_recognition)
        self.assertEqual(rec.calls, 2)

    def test_unknown_cooldown_and_quality_improvement_retry(self) -> None:
        rec = _FakeRecognizer()
        emb = np.zeros((128,), dtype=np.float32)
        emb[5] = 1.0
        rec.next_embedding = emb

        ctrl = TrackRecognitionController(
            recognizer=rec,
            matcher=self._build_gallery(),
            rec_config=RecognitionConfig(
                unknown_confirm_attempts=1,
                unknown_retry_cooldown=10.0,
                quality_improvement_margin=0.15,
            ),
            quality_config=QualityConfig(
                min_face_size=40, min_det_score=0.72, min_sharpness=20.0
            ),
        )
        frame = _sharp_frame()
        track = _make_track(size=55.0, score=0.75)

        res1 = ctrl.evaluate_track(track, frame, now_ts=1.0)
        self.assertTrue(res1.ran_recognition)
        self.assertEqual(track.state, TrackState.UNKNOWN_COOLDOWN)
        self.assertEqual(rec.calls, 1)

        res2 = ctrl.evaluate_track(track, frame, now_ts=3.0)
        self.assertFalse(res2.ran_recognition)
        self.assertEqual(rec.calls, 1)

        track.bbox = np.array([60.0, 40.0, 160.0, 160.0], dtype=np.float32)
        track.det_score = 0.99
        track.landmarks = _make_track(size=160.0, score=0.99).landmarks
        res3 = ctrl.evaluate_track(track, frame, now_ts=4.0)
        self.assertTrue(res3.ran_recognition)
        self.assertEqual(rec.calls, 2)

        res4 = ctrl.evaluate_track(track, frame, now_ts=15.0)
        self.assertTrue(res4.ran_recognition)
        self.assertEqual(rec.calls, 3)

    def test_pluggable_recognizer_registration(self) -> None:
        register_recognizer("custom_test_arch", lambda model_path, **kw: _FakeRecognizer(embedding_dim=256))
        inst = create_recognizer("custom_test_arch", model_path="unused.onnx")
        self.assertEqual(inst.embedding_dim, 256)
        matcher = GalleryMatcher({"UserA": np.ones((1, 256), dtype=np.float32)}, embedding_dim=256)
        emb = inst.extract_embedding_from_aligned(np.zeros((112, 112, 3), dtype=np.uint8))
        self.assertTrue(matcher.match(emb, threshold=0.01).is_known)


if __name__ == "__main__":
    unittest.main()
