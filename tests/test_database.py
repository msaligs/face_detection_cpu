"""Unit tests for SQLite + local .npy database and diversity selection."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.config import AppConfig
from src.database import FaceDatabase, select_diverse_embeddings
from src.recognizer import GalleryMatcher


def _unit_vec(seed: int, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(128,)).astype(np.float32)
    if noise > 0:
        v += rng.normal(scale=noise, size=(128,)).astype(np.float32)
    return v / np.linalg.norm(v)


class TestDatabaseAndMatcher(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.config = AppConfig(
            data_dir=root / "data",
            db_path=root / "data" / "face_db.sqlite",
            embeddings_dir=root / "data" / "embeddings",
            thumbnails_dir=root / "data" / "thumbnails",
        )
        self.db = FaceDatabase(self.config)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_enroll_replace_append_and_delete(self) -> None:
        base_a = _unit_vec(1)
        embs_a = np.vstack([base_a + np.random.default_rng(i).normal(0, 0.05, 128) for i in range(6)]).astype(np.float32)
        quals = np.linspace(0.5, 0.9, 6, dtype=np.float32)
        thumb = np.full((112, 112, 3), 120, dtype=np.uint8)

        rec = self.db.enroll_identity("Alice", embs_a, quals, "webcam", thumbnail=thumb, mode="replace")
        self.assertEqual(rec.display_name, "Alice")
        self.assertTrue(rec.embedding_path.exists())
        self.assertTrue(rec.thumbnail_path is not None and rec.thumbnail_path.exists())

        # Append mode preserves/augments samples
        embs_a2 = np.vstack([base_a + np.random.default_rng(i + 100).normal(0, 0.08, 128) for i in range(4)]).astype(np.float32)
        rec2 = self.db.enroll_identity("alice", embs_a2, np.ones(4, dtype=np.float32) * 0.85, "video", mode="append")
        self.assertEqual(rec2.id, rec.id)
        self.assertGreaterEqual(rec2.sample_count, 5)

        # Replace mode overwrites
        rec3 = self.db.enroll_identity("Alice", embs_a[:3], quals[:3], "video", mode="replace")
        self.assertEqual(rec3.id, rec.id)
        self.assertLessEqual(rec3.sample_count, 3)

        # Matcher lookup + unknown rejection
        gallery = self.db.load_gallery()
        matcher = GalleryMatcher(gallery)
        res_known = matcher.match(base_a, threshold=0.38)
        self.assertTrue(res_known.is_known)
        self.assertEqual(res_known.name, "Alice")

        stranger = _unit_vec(999)
        res_unknown = matcher.match(stranger, threshold=0.38)
        self.assertFalse(res_unknown.is_known)
        self.assertEqual(res_unknown.name, "UNKNOWN")

        # Deletion removes SQLite entry and local files
        deleted = self.db.delete_identity("Alice")
        self.assertTrue(deleted)
        self.assertEqual(len(self.db.list_identities()), 0)
        self.assertFalse(rec3.embedding_path.exists())
        self.assertFalse(rec.thumbnail_path.exists())

    def test_diversity_selection_bounds(self) -> None:
        rng = np.random.default_rng(42)
        embs = rng.normal(size=(30, 128)).astype(np.float32)
        quals = rng.uniform(0.3, 1.0, size=(30,)).astype(np.float32)
        sel, idx = select_diverse_embeddings(embs, quals, max_samples=10, diversity_cos_threshold=0.90)
        self.assertEqual(sel.shape, (10, 128))
        self.assertEqual(len(idx), 10)
        norms = np.linalg.norm(sel, axis=1)
        np.testing.assert_allclose(norms, np.ones(10, dtype=np.float32), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
