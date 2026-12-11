"""CPU-only pluggable face recognition, alignment, and cosine similarity matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable

import cv2
import numpy as np


# Standard 112x112 5-point reference landmarks (ArcFace / SFace canonical alignment)
_ARCFACE_REF_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(slots=True)
class MatchResult:
    """Result of matching a probe embedding against the enrolled gallery."""

    name: str
    similarity: float
    best_candidate: str
    best_score: float
    is_known: bool


class BaseFaceRecognizer(ABC):
    """Abstract base interface so recognition models/architectures are swappable."""

    architecture_name: str = "base"
    embedding_dim: int = 128

    @abstractmethod
    def align_crop(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray:
        """Align and crop a face patch suitable for the model."""

    @abstractmethod
    def extract_embedding_from_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        """Compute L2-normalized float32 embedding from an aligned face patch."""

    def extract_embedding(
        self, frame: np.ndarray, raw_face_row: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Align face and extract its L2-normalized embedding."""
        aligned = self.align_crop(frame, raw_face_row)
        embedding = self.extract_embedding_from_aligned(aligned)
        return aligned, embedding


class SFaceRecognizer(BaseFaceRecognizer):
    """Wrapper around cv2.FaceRecognizerSF forced to CPU execution."""

    architecture_name: str = "sface"
    embedding_dim: int = 128

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SFace model not found: {self.model_path}")

        self._lock = threading.Lock()
        self._recognizer = cv2.FaceRecognizerSF.create(
            model=str(self.model_path),
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def align_crop(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray:
        """Align and crop a 112x112 face patch using YuNet landmarks."""
        with self._lock:
            return self._recognizer.alignCrop(frame, raw_face_row)

    def extract_embedding_from_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 128-D float32 embedding from an aligned 112x112 face."""
        with self._lock:
            feat = self._recognizer.feature(aligned_face).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 1e-12:
            feat /= norm
        return feat


class ONNXEmbeddingRecognizer(BaseFaceRecognizer):
    """Generic CPU-only ONNX face embedding recognizer (e.g. ArcFace/MobileFaceNet).

    Allows swapping the recognition model/architecture via config without changing
    tracking, attendance, or matching code.
    """

    architecture_name: str = "onnx"

    def __init__(
        self,
        model_path: str | Path,
        embedding_dim: int = 512,
        input_size: tuple[int, int] = (112, 112),
        mean: tuple[float, float, float] = (127.5, 127.5, 127.5),
        scale: float = 1.0 / 128.0,
        swap_rb: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX recognition model not found: {self.model_path}")
        self.embedding_dim = int(embedding_dim)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.mean = mean
        self.scale = float(scale)
        self.swap_rb = bool(swap_rb)

        self._lock = threading.Lock()
        self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def align_crop(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray:
        """Align face using 5 YuNet landmarks to canonical 112x112 coordinates."""
        landmarks = np.asarray(raw_face_row[4:14], dtype=np.float32).reshape(5, 2)
        ref = _ARCFACE_REF_112
        if self.input_size != (112, 112):
            sx = self.input_size[0] / 112.0
            sy = self.input_size[1] / 112.0
            ref = ref * np.array([[sx, sy]], dtype=np.float32)
        mat, _ = cv2.estimateAffinePartial2D(landmarks, ref, method=cv2.LMEDS)
        if mat is None:
            x, y, w, h = [int(round(v)) for v in raw_face_row[0:4]]
            fh, fw = frame.shape[:2]
            crop = frame[max(0, y) : min(fh, y + max(1, h)), max(0, x) : min(fw, x + max(1, w))]
            if crop.size == 0:
                return np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
            return cv2.resize(crop, self.input_size, interpolation=cv2.INTER_LINEAR)
        return cv2.warpAffine(
            frame,
            mat,
            self.input_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def extract_embedding_from_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_face,
            scalefactor=self.scale,
            size=self.input_size,
            mean=self.mean,
            swapRB=self.swap_rb,
            crop=False,
        )
        with self._lock:
            self._net.setInput(blob)
            feat = self._net.forward().reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 1e-12:
            feat /= norm
        return feat


RecognizerFactory = Callable[..., BaseFaceRecognizer]
RECOGNIZER_REGISTRY: dict[str, RecognizerFactory] = {
    "sface": lambda model_path, **kwargs: SFaceRecognizer(model_path=model_path),
    "onnx": lambda model_path, **kwargs: ONNXEmbeddingRecognizer(
        model_path=model_path,
        embedding_dim=int(kwargs.get("embedding_dim", 512)),
    ),
    "arcface_onnx": lambda model_path, **kwargs: ONNXEmbeddingRecognizer(
        model_path=model_path,
        embedding_dim=int(kwargs.get("embedding_dim", 512)),
    ),
}


def register_recognizer(architecture: str, factory: RecognizerFactory) -> None:
    """Register a custom face recognition architecture by name."""
    RECOGNIZER_REGISTRY[architecture.strip().lower()] = factory


def create_recognizer(
    architecture: str,
    model_path: str | Path,
    **kwargs: Any,
) -> BaseFaceRecognizer:
    """Instantiate a configured face recognizer architecture."""
    key = (architecture or "sface").strip().lower()
    factory = RECOGNIZER_REGISTRY.get(key)
    if factory is None:
        supported = ", ".join(sorted(RECOGNIZER_REGISTRY))
        raise ValueError(
            f"Unsupported recognition architecture '{architecture}'. Supported: {supported}"
        )
    return factory(model_path=model_path, **kwargs)


class GalleryMatcher:
    """Vectorized cosine-similarity matcher over locally stored identity embeddings."""

    def __init__(
        self,
        gallery: dict[str, np.ndarray] | None = None,
        embedding_dim: int = 128,
    ) -> None:
        self._names: list[str] = []
        self._slices: list[tuple[int, int]] = []
        self._embedding_dim = int(embedding_dim)
        self._matrix: np.ndarray = np.empty((0, self._embedding_dim), dtype=np.float32)
        self.update_gallery(gallery or {})

    @property
    def identity_count(self) -> int:
        return len(self._names)

    @property
    def embedding_count(self) -> int:
        return int(self._matrix.shape[0])

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def update_gallery(self, gallery: dict[str, np.ndarray]) -> None:
        """Rebuild contiguous normalized embedding matrix from {name: (N, D)} dict."""
        names: list[str] = []
        slices: list[tuple[int, int]] = []
        blocks: list[np.ndarray] = []
        offset = 0
        detected_dim = self._embedding_dim

        for name, embs in gallery.items():
            if embs is None or len(embs) == 0:
                continue
            arr = np.asarray(embs, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[0] == 0:
                continue
            detected_dim = int(arr.shape[1])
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
        self._embedding_dim = detected_dim
        self._matrix = (
            np.ascontiguousarray(np.vstack(blocks), dtype=np.float32)
            if blocks
            else np.empty((0, self._embedding_dim), dtype=np.float32)
        )

    def match(
        self,
        embedding: np.ndarray,
        threshold: float = 0.38,
        top_k: int = 3,
        margin: float = 0.02,
    ) -> MatchResult:
        """Match a normalized probe embedding against all enrolled identities."""
        if self._matrix.shape[0] == 0:
            return MatchResult(
                name="UNKNOWN",
                similarity=0.0,
                best_candidate="UNKNOWN",
                best_score=0.0,
                is_known=False,
            )

        probe = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if probe.shape[0] != self._matrix.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: probe={probe.shape[0]} vs gallery={self._matrix.shape[1]}"
            )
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
