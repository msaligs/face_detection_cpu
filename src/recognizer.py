"""CPU-only SFace face alignment, embedding extraction, and cosine similarity matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class MatchResult:
    """Result of matching a probe embedding against the enrolled gallery."""

    name: str
    similarity: float
    best_candidate: str
    best_score: float
    is_known: bool


class SFaceRecognizer:
    """Wrapper around cv2.FaceRecognizerSF forced to CPU execution."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SFace model not found: {self.model_path}")

        self._recognizer = cv2.FaceRecognizerSF.create(
            model=str(self.model_path),
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def align_crop(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray:
        """Align and crop a 112x112 face patch using YuNet landmarks."""
        return self._recognizer.alignCrop(frame, raw_face_row)

    def extract_embedding_from_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 128-D float32 embedding from an aligned 112x112 face."""
        feat = self._recognizer.feature(aligned_face).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 1e-12:
            feat /= norm
        return feat

    def extract_embedding(
        self, frame: np.ndarray, raw_face_row: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Align face and extract its L2-normalized 128-D embedding."""
        aligned = self.align_crop(frame, raw_face_row)
        embedding = self.extract_embedding_from_aligned(aligned)
        return aligned, embedding


class GalleryMatcher:
    """Vectorized cosine-similarity matcher over locally stored identity embeddings."""

    def __init__(self, gallery: dict[str, np.ndarray] | None = None) -> None:
        self._names: list[str] = []
        self._slices: list[tuple[int, int]] = []
        self._matrix: np.ndarray = np.empty((0, 128), dtype=np.float32)
        self.update_gallery(gallery or {})

    @property
    def identity_count(self) -> int:
        return len(self._names)

    @property
    def embedding_count(self) -> int:
        return int(self._matrix.shape[0])

    def update_gallery(self, gallery: dict[str, np.ndarray]) -> None:
        """Rebuild contiguous normalized embedding matrix from {name: (N, 128)} dict."""
        names: list[str] = []
        slices: list[tuple[int, int]] = []
        blocks: list[np.ndarray] = []
        offset = 0

        for name, embs in gallery.items():
            if embs is None or len(embs) == 0:
                continue
            arr = np.asarray(embs, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            arr = arr / norms
            n = arr.shape[0]
            names.append(name)
            slices.append((offset, offset + n))
            blocks.append(arr)
            offset += n

        self._names = names
        self._slices = slices
        self._matrix = (
            np.ascontiguousarray(np.vstack(blocks), dtype=np.float32)
            if blocks
            else np.empty((0, 128), dtype=np.float32)
        )

    def match(
        self,
        embedding: np.ndarray,
        threshold: float = 0.38,
        top_k: int = 3,
        margin: float = 0.02,
    ) -> MatchResult:
        """Match a normalized 128-D probe embedding against all enrolled identities."""
        if self._matrix.shape[0] == 0:
            return MatchResult(
                name="UNKNOWN",
                similarity=0.0,
                best_candidate="UNKNOWN",
                best_score=0.0,
                is_known=False,
            )

        probe = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(probe))
        if norm > 1e-12:
            probe = probe / norm

        all_sims = self._matrix @ probe  # Single vectorized dot product

        person_scores: list[tuple[str, float]] = []
        for name, (start, end) in zip(self._names, self._slices):
            sims = all_sims[start:end]
            max_sim = float(np.max(sims))
            if len(sims) > 1 and top_k > 1:
                k = min(top_k, len(sims))
                top_vals = np.partition(sims, -k)[-k:]
                topk_mean = float(np.mean(top_vals))
                score = 0.7 * max_sim + 0.3 * topk_mean
            else:
                score = max_sim
            person_scores.append((name, score))

        person_scores.sort(key=lambda item: item[1], reverse=True)
        best_name, best_score = person_scores[0]
        second_score = person_scores[1][1] if len(person_scores) > 1 else -1.0

        passes_threshold = best_score >= threshold
        passes_margin = (
            len(person_scores) == 1
            or (best_score - second_score) >= margin
            or best_score >= (threshold + 0.08)
        )

        if passes_threshold and passes_margin:
            return MatchResult(
                name=best_name,
                similarity=best_score,
                best_candidate=best_name,
                best_score=best_score,
                is_known=True,
            )

        return MatchResult(
            name="UNKNOWN",
            similarity=best_score,
            best_candidate=best_name,
            best_score=best_score,
            is_known=False,
        )
