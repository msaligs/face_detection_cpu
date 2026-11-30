"""SQLite metadata store and local NumPy embedding storage."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading

import cv2
import numpy as np

from src.config import AppConfig


@dataclass(slots=True)
class IdentityRecord:
    """Enrolled identity metadata stored in SQLite."""

    id: int
    name: str
    display_name: str
    source_type: str
    sample_count: int
    avg_quality: float
    embedding_path: Path
    thumbnail_path: Path | None
    created_at: str
    updated_at: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def select_diverse_embeddings(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    max_samples: int,
    diversity_cos_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Select high-quality, non-redundant representative embeddings via greedy diversity."""
    if len(embeddings) == 0:
        return embeddings, np.empty((0,), dtype=np.int64)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embs = embeddings / np.maximum(norms, 1e-12)
    order = np.argsort(-qualities)

    selected_indices: list[int] = []
    # Pass 1: enforce diversity threshold
    for idx in order:
        if len(selected_indices) >= max_samples:
            break
        if not selected_indices:
            selected_indices.append(int(idx))
            continue
        sims = embs[selected_indices] @ embs[idx]
        if float(np.max(sims)) < diversity_cos_threshold:
            selected_indices.append(int(idx))

    # Pass 2: if still under max_samples, fill with farthest remaining samples up to min(len, max_samples)
    if len(selected_indices) < min(max_samples, len(embs)):
        remaining = [int(i) for i in order if int(i) not in selected_indices]
        while remaining and len(selected_indices) < min(max_samples, len(embs)):
            # Pick sample with smallest max-similarity to already selected set (most diverse)
            sel_mat = embs[selected_indices]
            rem_mat = embs[remaining]
            max_sims = np.max(rem_mat @ sel_mat.T, axis=1)
            best_pos = int(np.argmin(max_sims))
            # Only fill up to a reasonable minimum set (e.g. 5) if all are very similar
            if len(selected_indices) >= 5 and float(max_sims[best_pos]) > 0.985:
                break
            selected_indices.append(remaining.pop(best_pos))

    sel_idx_arr = np.array(selected_indices, dtype=np.int64)
    return embs[sel_idx_arr].astype(np.float32), sel_idx_arr


class FaceDatabase:
    """Manages SQLite identity metadata and local .npy embedding files."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.config.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS identities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    display_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    avg_quality REAL NOT NULL,
                    embedding_path TEXT NOT NULL,
                    thumbnail_path TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> IdentityRecord:
        thumb = row["thumbnail_path"]
        return IdentityRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            display_name=str(row["display_name"]),
            source_type=str(row["source_type"]),
            sample_count=int(row["sample_count"]),
            avg_quality=float(row["avg_quality"]),
            embedding_path=Path(row["embedding_path"]),
            thumbnail_path=Path(thumb) if thumb else None,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def list_identities(self) -> list[IdentityRecord]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM identities ORDER BY display_name COLLATE NOCASE ASC"
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_identity(self, name: str) -> IdentityRecord | None:
        clean = name.strip()
        if not clean:
            return None
        with self._lock, contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM identities WHERE name = ? COLLATE NOCASE", (clean,)
            ).fetchone()
            return self._row_to_record(row) if row else None

    def enroll_identity(
        self,
        name: str,
        embeddings: np.ndarray,
        qualities: np.ndarray,
        source_type: str,
        thumbnail: np.ndarray | None = None,
        mode: str = "replace",
    ) -> IdentityRecord:
        """Create, replace, or append embeddings for an identity."""
        display_name = " ".join(name.strip().split())
        if not display_name:
            raise ValueError("Person name cannot be empty.")

        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim != 2 or embs.shape[0] == 0 or embs.shape[1] != 128:
            raise ValueError(f"Expected (N, 128) embeddings, got {embs.shape}.")

        quals = np.asarray(qualities, dtype=np.float32).reshape(-1)
        if len(quals) != len(embs):
            quals = np.ones((len(embs),), dtype=np.float32) * 0.5

        now = _utc_now_iso()

        with self._lock, contextlib.closing(self._connect()) as conn:
            existing_row = conn.execute(
                "SELECT * FROM identities WHERE name = ? COLLATE NOCASE", (display_name,)
            ).fetchone()

            if existing_row is None:
                # Insert placeholder first to obtain stable integer ID
                cur = conn.execute(
                    """
                    INSERT INTO identities (
                        name, display_name, source_type, sample_count,
                        avg_quality, embedding_path, thumbnail_path, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        display_name,
                        display_name,
                        source_type,
                        0,
                        0.0,
                        "",
                        None,
                        now,
                        now,
                    ),
                )
                person_id = int(cur.lastrowid)
                created_at = now
                final_embs, sel_idx = select_diverse_embeddings(
                    embs,
                    quals,
                    self.config.enroll_max_samples,
                    self.config.enroll_diversity_cos_threshold,
                )
                avg_quality = float(np.mean(quals[sel_idx]))
            else:
                person_id = int(existing_row["id"])
                created_at = str(existing_row["created_at"])
                old_emb_path = Path(existing_row["embedding_path"])

                if mode == "append" and old_emb_path.exists():
                    old_embs = np.load(old_emb_path).astype(np.float32)
                    combined_embs = np.vstack([old_embs, embs])
                    old_q = np.full(
                        (len(old_embs),), float(existing_row["avg_quality"]), dtype=np.float32
                    )
                    combined_q = np.concatenate([old_q, quals])
                    final_embs, sel_idx = select_diverse_embeddings(
                        combined_embs,
                        combined_q,
                        self.config.enroll_max_samples,
                        self.config.enroll_diversity_cos_threshold,
                    )
                    avg_quality = float(np.mean(combined_q[sel_idx]))
                else:
                    final_embs, sel_idx = select_diverse_embeddings(
                        embs,
                        quals,
                        self.config.enroll_max_samples,
                        self.config.enroll_diversity_cos_threshold,
                    )
                    avg_quality = float(np.mean(quals[sel_idx]))

            emb_path = self.config.embeddings_dir / f"person_{person_id}.npy"
            np.save(emb_path, final_embs.astype(np.float32))

            thumb_path: Path | None = None
            if existing_row is not None and existing_row["thumbnail_path"]:
                thumb_path = Path(existing_row["thumbnail_path"])
            if thumbnail is not None and thumbnail.size > 0:
                thumb_path = self.config.thumbnails_dir / f"person_{person_id}.jpg"
                cv2.imwrite(str(thumb_path), thumbnail)

            conn.execute(
                """
                UPDATE identities
                SET display_name = ?, source_type = ?, sample_count = ?,
                    avg_quality = ?, embedding_path = ?, thumbnail_path = ?,
                    created_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    display_name,
                    source_type,
                    int(len(final_embs)),
                    avg_quality,
                    str(emb_path),
                    str(thumb_path) if thumb_path else None,
                    created_at,
                    now,
                    person_id,
                ),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM identities WHERE id = ?", (person_id,)
            ).fetchone()
            return self._row_to_record(updated)

    def delete_identity(self, name_or_id: str | int) -> bool:
        """Delete an identity and remove its local embedding and thumbnail files."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            if isinstance(name_or_id, int):
                row = conn.execute(
                    "SELECT * FROM identities WHERE id = ?", (name_or_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM identities WHERE name = ? COLLATE NOCASE",
                    (name_or_id.strip(),),
                ).fetchone()

            if row is None:
                return False

            emb_path = Path(row["embedding_path"]) if row["embedding_path"] else None
            thumb_path = Path(row["thumbnail_path"]) if row["thumbnail_path"] else None

            conn.execute("DELETE FROM identities WHERE id = ?", (int(row["id"]),))
            conn.commit()

        if emb_path and emb_path.exists():
            emb_path.unlink(missing_ok=True)
        if thumb_path and thumb_path.exists():
            thumb_path.unlink(missing_ok=True)
        return True

    def load_gallery(self) -> dict[str, np.ndarray]:
        """Load all enrolled identity embeddings into memory keyed by display_name."""
        gallery: dict[str, np.ndarray] = {}
        for rec in self.list_identities():
            if rec.embedding_path.exists():
                arr = np.load(rec.embedding_path).astype(np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if len(arr) > 0:
                    gallery[rec.display_name] = arr
        return gallery
