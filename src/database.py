"""SQLite user & authentication log store and local NumPy embedding storage."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3
import threading

import cv2
import numpy as np

from src.config import AppConfig
from src.recognizer import GalleryMatcher


@dataclass(slots=True)
class UserRecord:
    """Enrolled user metadata stored in the SQLite 'users' table."""

    id: int
    fullName: str
    email: str
    phone: str
    status: bool
    faceStatus: bool
    source_type: str
    sample_count: int
    avg_quality: float
    embedding_path: Path
    thumbnail_path: Path | None
    created_at: str
    updated_at: str


@dataclass(slots=True)
class EnrollDBOutcome:
    """Outcome of persisting user embeddings with duplicate-embedding handling."""

    record: UserRecord
    matched_existing: bool
    replaced_embeddings: bool
    new_confidence: float
    previous_confidence: float | None


@dataclass(slots=True)
class AuthLogRecord:
    """Single authentication event stored in SQLite 'auth_logs'."""

    id: int
    user_id: int | None
    fullName: str | None
    authenticated: bool
    status: str
    code: str
    similarity: float
    max_similarity: float
    source_type: str
    auth_date: str
    auth_time: str
    authenticated_at: str
    message: str


# Backward-compatible alias
IdentityRecord = UserRecord


def _now_parts() -> tuple[str, str, str]:
    """Return local (YYYY-MM-DD, HH:MM:SS, ISO-8601 timestamp)."""
    now = datetime.now().astimezone().replace(microsecond=0)
    return now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), now.isoformat()


def _now_iso() -> str:
    return _now_parts()[2]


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
    for idx in order:
        if len(selected_indices) >= max_samples:
            break
        if not selected_indices:
            selected_indices.append(int(idx))
            continue
        sims = embs[selected_indices] @ embs[idx]
        if float(np.max(sims)) < diversity_cos_threshold:
            selected_indices.append(int(idx))

    if len(selected_indices) < min(max_samples, len(embs)):
        remaining = [int(i) for i in order if int(i) not in selected_indices]
        while remaining and len(selected_indices) < min(max_samples, len(embs)):
            sel_mat = embs[selected_indices]
            rem_mat = embs[remaining]
            max_sims = np.max(rem_mat @ sel_mat.T, axis=1)
            best_pos = int(np.argmin(max_sims))
            if len(selected_indices) >= 5 and float(max_sims[best_pos]) > 0.985:
                break
            selected_indices.append(remaining.pop(best_pos))

    sel_idx_arr = np.array(selected_indices, dtype=np.int64)
    return embs[sel_idx_arr].astype(np.float32), sel_idx_arr


class FaceDatabase:
    """Manages SQLite 'users' and 'auth_logs' tables plus local .npy embeddings."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.config.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _resolve_embedding_path(self, raw_path: str | None, person_id: int) -> Path:
        assert self.config.embeddings_dir is not None
        if raw_path:
            p = Path(raw_path)
            if p.exists():
                return p
            candidate = self.config.embeddings_dir / p.name
            if candidate.exists():
                return candidate
        return self.config.embeddings_dir / f"person_{person_id}.npy"

    def _resolve_thumbnail_path(self, raw_path: str | None) -> Path | None:
        if not raw_path:
            return None
        p = Path(raw_path)
        if p.exists():
            return p
        assert self.config.thumbnails_dir is not None
        candidate = self.config.thumbnails_dir / p.name
        return candidate if candidate.exists() else p

    def _init_schema(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fullName TEXT NOT NULL,
                    email TEXT NOT NULL DEFAULT '',
                    phone TEXT NOT NULL DEFAULT '',
                    status INTEGER NOT NULL DEFAULT 1,
                    faceStatus INTEGER NOT NULL DEFAULT 1,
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
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_nonempty
                ON users(email COLLATE NOCASE)
                WHERE email <> ''
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    fullName TEXT,
                    authenticated INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    code TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    max_similarity REAL NOT NULL,
                    source_type TEXT NOT NULL,
                    auth_date TEXT NOT NULL,
                    auth_time TEXT NOT NULL,
                    authenticated_at TEXT NOT NULL,
                    message TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_logs_date ON auth_logs(auth_date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_logs_name ON auth_logs(fullName COLLATE NOCASE)"
            )

            # Migrate legacy 'identities' table into 'users' if present
            legacy_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='identities'"
            ).fetchone()
            if legacy_exists is not None:
                legacy_rows = conn.execute("SELECT * FROM identities").fetchall()
                for row in legacy_rows:
                    existing = conn.execute(
                        "SELECT 1 FROM users WHERE id = ?", (int(row["id"]),)
                    ).fetchone()
                    if existing is None:
                        conn.execute(
                            """
                            INSERT INTO users (
                                id, fullName, email, phone, status, faceStatus,
                                source_type, sample_count, avg_quality,
                                embedding_path, thumbnail_path, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                int(row["id"]),
                                str(row["display_name"]),
                                "",
                                "",
                                1,
                                1,
                                str(row["source_type"]),
                                int(row["sample_count"]),
                                float(row["avg_quality"]),
                                str(row["embedding_path"]),
                                row["thumbnail_path"],
                                str(row["created_at"]),
                                str(row["updated_at"]),
                            ),
                        )
                conn.execute("DROP TABLE identities")
            conn.commit()

    def _row_to_user(self, row: sqlite3.Row) -> UserRecord:
        pid = int(row["id"])
        return UserRecord(
            id=pid,
            fullName=str(row["fullName"]),
            email=str(row["email"]),
            phone=str(row["phone"]),
            status=bool(row["status"]),
            faceStatus=bool(row["faceStatus"]),
            source_type=str(row["source_type"]),
            sample_count=int(row["sample_count"]),
            avg_quality=float(row["avg_quality"]),
            embedding_path=self._resolve_embedding_path(row["embedding_path"], pid),
            thumbnail_path=self._resolve_thumbnail_path(row["thumbnail_path"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _row_to_auth_log(self, row: sqlite3.Row) -> AuthLogRecord:
        return AuthLogRecord(
            id=int(row["id"]),
            user_id=int(row["user_id"]) if row["user_id"] is not None else None,
            fullName=str(row["fullName"]) if row["fullName"] is not None else None,
            authenticated=bool(row["authenticated"]),
            status=str(row["status"]),
            code=str(row["code"]),
            similarity=float(row["similarity"]),
            max_similarity=float(row["max_similarity"]),
            source_type=str(row["source_type"]),
            auth_date=str(row["auth_date"]),
            auth_time=str(row["auth_time"]),
            authenticated_at=str(row["authenticated_at"]),
            message=str(row["message"]),
        )

    def list_users(self) -> list[UserRecord]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM users ORDER BY fullName COLLATE NOCASE ASC, id ASC"
            ).fetchall()
            return [self._row_to_user(r) for r in rows]

    def list_identities(self) -> list[UserRecord]:
        """Alias for list_users()."""
        return self.list_users()

    def get_user(self, identifier: str | int) -> UserRecord | None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            if isinstance(identifier, int):
                row = conn.execute(
                    "SELECT * FROM users WHERE id = ?", (identifier,)
                ).fetchone()
            else:
                clean = identifier.strip()
                if not clean:
                    return None
                row = conn.execute(
                    """
                    SELECT * FROM users
                    WHERE email = ? COLLATE NOCASE OR fullName = ? COLLATE NOCASE
                    ORDER BY id ASC LIMIT 1
                    """,
                    (clean, clean),
                ).fetchone()
            return self._row_to_user(row) if row else None

    def get_identity(self, name: str) -> UserRecord | None:
        """Alias for get_user()."""
        return self.get_user(name)

    def _find_matching_user_by_embedding(
        self, candidate_embs: np.ndarray
    ) -> UserRecord | None:
        """Check whether candidate embeddings match an existing user in 'users'."""
        users = self.list_users()
        gallery_by_id: dict[str, np.ndarray] = {}
        users_by_id: dict[str, UserRecord] = {}
        for u in users:
            if u.embedding_path.exists():
                arr = np.load(u.embedding_path).astype(np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if len(arr) > 0:
                    key = str(u.id)
                    gallery_by_id[key] = arr
                    users_by_id[key] = u

        if not gallery_by_id:
            return None

        matcher = GalleryMatcher(gallery_by_id)
        hit_scores: dict[str, list[float]] = {}
        for probe in candidate_embs:
            m = matcher.match(
                probe,
                threshold=self.config.similarity_threshold,
                top_k=self.config.top_k_embeddings,
                margin=self.config.margin_threshold,
            )
            if m.is_known and m.name in users_by_id:
                hit_scores.setdefault(m.name, []).append(float(m.similarity))

        if not hit_scores:
            return None

        best_key, sims = max(
            hit_scores.items(),
            key=lambda item: (len(item[1]), float(np.mean(item[1]))),
        )
        # Require at least half of probe samples (or >= 2 hits) to agree
        min_hits = min(2, len(candidate_embs))
        if len(sims) >= min_hits:
            return users_by_id[best_key]
        return None

    def enroll_user(
        self,
        fullName: str,
        email: str,
        phone: str,
        embeddings: np.ndarray,
        qualities: np.ndarray,
        source_type: str,
        status: bool = True,
        faceStatus: bool = True,
        thumbnail: np.ndarray | None = None,
        mode: str = "replace",
    ) -> EnrollDBOutcome:
        """Enroll a user; if same face/user exists, keep higher-confidence embeddings and update timestamp."""
        clean_name = " ".join(fullName.strip().split())
        if not clean_name:
            raise ValueError("fullName cannot be empty.")
        clean_email = email.strip()
        clean_phone = phone.strip()

        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim != 2 or embs.shape[0] == 0 or embs.shape[1] != 128:
            raise ValueError(f"Expected (N, 128) embeddings, got {embs.shape}.")

        quals = np.asarray(qualities, dtype=np.float32).reshape(-1)
        if len(quals) != len(embs):
            quals = np.ones((len(embs),), dtype=np.float32) * 0.5

        final_embs, sel_idx = select_diverse_embeddings(
            embs,
            quals,
            self.config.enroll_max_samples,
            self.config.enroll_diversity_cos_threshold,
        )
        new_conf = float(np.mean(quals[sel_idx]))
        now = _now_iso()

        with self._lock, contextlib.closing(self._connect()) as conn:
            existing_row = None
            if clean_email:
                existing_row = conn.execute(
                    "SELECT * FROM users WHERE email = ? COLLATE NOCASE", (clean_email,)
                ).fetchone()

            matched_by_embedding = False
            if existing_row is None:
                matched_user = self._find_matching_user_by_embedding(final_embs)
                if matched_user is not None:
                    matched_by_embedding = True
                    existing_row = conn.execute(
                        "SELECT * FROM users WHERE id = ?", (matched_user.id,)
                    ).fetchone()

            if existing_row is None:
                cur = conn.execute(
                    """
                    INSERT INTO users (
                        fullName, email, phone, status, faceStatus,
                        source_type, sample_count, avg_quality,
                        embedding_path, thumbnail_path, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_name,
                        clean_email,
                        clean_phone,
                        1 if status else 0,
                        1 if faceStatus else 0,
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
                assert self.config.embeddings_dir is not None
                emb_path = self.config.embeddings_dir / f"person_{person_id}.npy"
                np.save(emb_path, final_embs.astype(np.float32))

                thumb_path: Path | None = None
                if thumbnail is not None and thumbnail.size > 0:
                    assert self.config.thumbnails_dir is not None
                    thumb_path = self.config.thumbnails_dir / f"person_{person_id}.jpg"
                    cv2.imwrite(str(thumb_path), thumbnail)

                conn.execute(
                    """
                    UPDATE users
                    SET sample_count = ?, avg_quality = ?, embedding_path = ?, thumbnail_path = ?
                    WHERE id = ?
                    """,
                    (
                        int(len(final_embs)),
                        new_conf,
                        str(emb_path),
                        str(thumb_path) if thumb_path else None,
                        person_id,
                    ),
                )
                conn.commit()
                created = conn.execute(
                    "SELECT * FROM users WHERE id = ?", (person_id,)
                ).fetchone()
                return EnrollDBOutcome(
                    record=self._row_to_user(created),
                    matched_existing=False,
                    replaced_embeddings=True,
                    new_confidence=new_conf,
                    previous_confidence=None,
                )

            # Existing user matched (either by embedding similarity or email)
            person_id = int(existing_row["id"])
            old_conf = float(existing_row["avg_quality"])
            old_emb_path = self._resolve_embedding_path(
                existing_row["embedding_path"], person_id
            )

            if mode == "append" and old_emb_path.exists():
                old_embs = np.load(old_emb_path).astype(np.float32)
                combined_embs = np.vstack([old_embs, embs])
                old_q = np.full((len(old_embs),), old_conf, dtype=np.float32)
                combined_q = np.concatenate([old_q, quals])
                merged_embs, merged_idx = select_diverse_embeddings(
                    combined_embs,
                    combined_q,
                    self.config.enroll_max_samples,
                    self.config.enroll_diversity_cos_threshold,
                )
                merged_conf = float(np.mean(combined_q[merged_idx]))
                np.save(old_emb_path, merged_embs.astype(np.float32))
                if thumbnail is not None and thumbnail.size > 0:
                    assert self.config.thumbnails_dir is not None
                    thumb_path = self.config.thumbnails_dir / f"person_{person_id}.jpg"
                    cv2.imwrite(str(thumb_path), thumbnail)
                    conn.execute(
                        "UPDATE users SET thumbnail_path = ? WHERE id = ?",
                        (str(thumb_path), person_id),
                    )
                conn.execute(
                    """
                    UPDATE users
                    SET source_type = ?, sample_count = ?, avg_quality = ?,
                        status = ?, faceStatus = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        source_type,
                        int(len(merged_embs)),
                        merged_conf,
                        1 if status else 0,
                        1 if faceStatus else 0,
                        now,
                        person_id,
                    ),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM users WHERE id = ?", (person_id,)
                ).fetchone()
                return EnrollDBOutcome(
                    record=self._row_to_user(updated),
                    matched_existing=True,
                    replaced_embeddings=True,
                    new_confidence=merged_conf,
                    previous_confidence=old_conf,
                )

            # Keep higher-confidence embeddings and update timestamp
            should_replace = (new_conf > old_conf) or (not old_emb_path.exists())
            if should_replace:
                assert self.config.embeddings_dir is not None
                emb_path = self.config.embeddings_dir / f"person_{person_id}.npy"
                np.save(emb_path, final_embs.astype(np.float32))
                thumb_path_str = existing_row["thumbnail_path"]
                if thumbnail is not None and thumbnail.size > 0:
                    assert self.config.thumbnails_dir is not None
                    thumb_path = self.config.thumbnails_dir / f"person_{person_id}.jpg"
                    cv2.imwrite(str(thumb_path), thumbnail)
                    thumb_path_str = str(thumb_path)

                next_full_name = (
                    str(existing_row["fullName"]) if matched_by_embedding else clean_name
                )
                next_email = str(existing_row["email"]) or clean_email
                next_phone = str(existing_row["phone"]) or clean_phone

                conn.execute(
                    """
                    UPDATE users
                    SET fullName = ?, email = ?, phone = ?, status = ?, faceStatus = ?,
                        source_type = ?, sample_count = ?, avg_quality = ?,
                        embedding_path = ?, thumbnail_path = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        next_full_name,
                        next_email,
                        next_phone,
                        1 if status else 0,
                        1 if faceStatus else 0,
                        source_type,
                        int(len(final_embs)),
                        new_conf,
                        str(emb_path),
                        thumb_path_str,
                        now,
                        person_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE users SET updated_at = ? WHERE id = ?",
                    (now, person_id),
                )

            conn.commit()
            updated = conn.execute(
                "SELECT * FROM users WHERE id = ?", (person_id,)
            ).fetchone()
            return EnrollDBOutcome(
                record=self._row_to_user(updated),
                matched_existing=True,
                replaced_embeddings=should_replace,
                new_confidence=new_conf,
                previous_confidence=old_conf,
            )

    def record_authentication(
        self,
        user_id: int | None,
        fullName: str | None,
        authenticated: bool,
        status: str,
        code: str,
        similarity: float,
        max_similarity: float,
        source_type: str,
        message: str,
    ) -> AuthLogRecord:
        """Persist an authentication attempt with local date and time."""
        auth_date, auth_time, auth_iso = _now_parts()
        with self._lock, contextlib.closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO auth_logs (
                    user_id, fullName, authenticated, status, code,
                    similarity, max_similarity, source_type,
                    auth_date, auth_time, authenticated_at, message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    fullName,
                    1 if authenticated else 0,
                    status,
                    code,
                    float(similarity),
                    float(max_similarity),
                    source_type,
                    auth_date,
                    auth_time,
                    auth_iso,
                    message,
                ),
            )
            log_id = int(cur.lastrowid)
            conn.commit()
            row = conn.execute(
                "SELECT * FROM auth_logs WHERE id = ?", (log_id,)
            ).fetchone()
            return self._row_to_auth_log(row)

    def list_authentications(
        self,
        person: str | None = None,
        user_id: int | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        time_from: str | None = None,
        time_to: str | None = None,
        authenticated: bool | None = None,
        limit: int = 100,
    ) -> list[AuthLogRecord]:
        """Query past authentication logs filtered by person, date, time, or outcome."""
        clauses: list[str] = []
        params: list[object] = []

        if person and person.strip():
            clauses.append("fullName LIKE ? COLLATE NOCASE")
            params.append(f"%{person.strip()}%")
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(int(user_id))
        if date and date.strip():
            clauses.append("auth_date = ?")
            params.append(date.strip())
        if date_from and date_from.strip():
            clauses.append("auth_date >= ?")
            params.append(date_from.strip())
        if date_to and date_to.strip():
            clauses.append("auth_date <= ?")
            params.append(date_to.strip())
        if time_from and time_from.strip():
            tf = time_from.strip()
            if len(tf) == 5:
                tf = f"{tf}:00"
            clauses.append("auth_time >= ?")
            params.append(tf)
        if time_to and time_to.strip():
            tt = time_to.strip()
            if len(tt) == 5:
                tt = f"{tt}:59"
            clauses.append("auth_time <= ?")
            params.append(tt)
        if authenticated is not None:
            clauses.append("authenticated = ?")
            params.append(1 if authenticated else 0)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(1000, int(limit)))
        params.append(lim)

        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM auth_logs {where_sql} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_auth_log(r) for r in rows]

    def delete_identity(self, name_or_id: str | int) -> bool:
        """Delete a user and remove its local embedding and thumbnail files."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            if isinstance(name_or_id, int):
                row = conn.execute(
                    "SELECT * FROM users WHERE id = ?", (name_or_id,)
                ).fetchone()
            else:
                clean = name_or_id.strip()
                row = conn.execute(
                    "SELECT * FROM users WHERE email = ? COLLATE NOCASE OR fullName = ? COLLATE NOCASE",
                    (clean, clean),
                ).fetchone()

            if row is None:
                return False

            pid = int(row["id"])
            emb_path = self._resolve_embedding_path(row["embedding_path"], pid)
            thumb_path = self._resolve_thumbnail_path(row["thumbnail_path"])

            conn.execute("DELETE FROM users WHERE id = ?", (pid,))
            conn.commit()

        if emb_path and emb_path.exists():
            emb_path.unlink(missing_ok=True)
        if thumb_path and thumb_path.exists():
            thumb_path.unlink(missing_ok=True)
        return True

    def load_gallery(self) -> dict[str, np.ndarray]:
        """Load active enrolled user embeddings keyed by fullName."""
        gallery: dict[str, np.ndarray] = {}
        for rec in self.list_users():
            if not (rec.status and rec.faceStatus):
                continue
            if rec.embedding_path.exists():
                arr = np.load(rec.embedding_path).astype(np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if len(arr) > 0:
                    key = rec.fullName if rec.fullName not in gallery else f"{rec.fullName}#{rec.id}"
                    gallery[key] = arr
        return gallery
