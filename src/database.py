"""SQLite storage for users, embeddings, daily attendance deduplication, auth logs, and API outbox."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time

import cv2
import numpy as np

from src.config import AppConfig


@dataclass(slots=True)
class UserRecord:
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
class AttendanceRecord:
    id: int
    user_id: int
    full_name: str
    attendance_date: str
    marked_at: str
    camera_id: str
    track_id: int | None
    similarity: float
    confidence_state: str
    auth_log_id: int | None
    idempotency_key: str
    created_at: str


@dataclass(slots=True)
class AttendanceMarkResult:
    created: bool
    duplicate: bool
    record: AttendanceRecord
    outbox_id: int | None = None


@dataclass(slots=True)
class OutboxItem:
    id: int
    attendance_id: int
    idempotency_key: str
    endpoint_url: str
    payload_json: str
    status: str
    attempt_count: int
    max_attempts: int
    next_retry_at: float
    last_error: str | None
    last_http_status: int | None
    created_at: str
    updated_at: str
    delivered_at: str | None


def _format_api_timestamp(marked_at: str, fmt: str) -> str:
    """Format ISO timestamp as UTC ('...Z') or local ISO string."""
    if not marked_at:
        dt = datetime.now(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if fmt == "utc" else dt.isoformat()
    if (fmt or "utc").strip().lower() == "local":
        return marked_at
    try:
        dt = datetime.fromisoformat(marked_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return marked_at


def _now_iso() -> str:
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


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
    """Manages SQLite tables and local .npy face embeddings."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.config.paths.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _resolve_embedding_path(self, raw_path: str | None, person_id: int) -> Path:
        assert self.config.paths.embeddings_dir is not None
        if raw_path:
            p = Path(raw_path)
            if p.exists():
                return p
            candidate = self.config.paths.embeddings_dir / p.name
            if candidate.exists():
                return candidate
        return self.config.paths.embeddings_dir / f"person_{person_id}.npy"

    def _resolve_thumbnail_path(self, raw_path: str | None) -> Path | None:
        if not raw_path:
            return None
        p = Path(raw_path)
        if p.exists():
            return p
        assert self.config.paths.thumbnails_dir is not None
        candidate = self.config.paths.thumbnails_dir / p.name
        return candidate if candidate.exists() else p

    def _init_schema(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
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
                """
                CREATE TABLE IF NOT EXISTS attendance_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    full_name TEXT NOT NULL,
                    attendance_date TEXT NOT NULL,
                    marked_at TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER,
                    similarity REAL NOT NULL,
                    confidence_state TEXT NOT NULL DEFAULT 'CONFIRMED',
                    auth_log_id INTEGER,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id),
                    FOREIGN KEY (auth_log_id) REFERENCES auth_logs(id),
                    UNIQUE(user_id, attendance_date)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_records(attendance_date)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    attendance_id INTEGER NOT NULL UNIQUE,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    endpoint_url TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 10,
                    next_retry_at REAL NOT NULL DEFAULT 0.0,
                    last_error TEXT,
                    last_http_status INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    delivered_at TEXT,
                    FOREIGN KEY (attendance_id) REFERENCES attendance_records(id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_outbox_status_retry ON attendance_outbox(status, next_retry_at)"
            )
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

    @staticmethod
    def _row_to_attendance(row: sqlite3.Row) -> AttendanceRecord:
        return AttendanceRecord(
            id=int(row["id"]),
            user_id=int(row["user_id"]),
            full_name=str(row["full_name"]),
            attendance_date=str(row["attendance_date"]),
            marked_at=str(row["marked_at"]),
            camera_id=str(row["camera_id"]),
            track_id=int(row["track_id"]) if row["track_id"] is not None else None,
            similarity=float(row["similarity"]),
            confidence_state=str(row["confidence_state"]),
            auth_log_id=int(row["auth_log_id"]) if row["auth_log_id"] is not None else None,
            idempotency_key=str(row["idempotency_key"]),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _row_to_outbox(row: sqlite3.Row) -> OutboxItem:
        return OutboxItem(
            id=int(row["id"]),
            attendance_id=int(row["attendance_id"]),
            idempotency_key=str(row["idempotency_key"]),
            endpoint_url=str(row["endpoint_url"]),
            payload_json=str(row["payload_json"]),
            status=str(row["status"]),
            attempt_count=int(row["attempt_count"]),
            max_attempts=int(row["max_attempts"]),
            next_retry_at=float(row["next_retry_at"]),
            last_error=str(row["last_error"]) if row["last_error"] is not None else None,
            last_http_status=(
                int(row["last_http_status"]) if row["last_http_status"] is not None else None
            ),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            delivered_at=str(row["delivered_at"]) if row["delivered_at"] is not None else None,
        )

    def list_users(self) -> list[UserRecord]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
            return [self._row_to_user(r) for r in rows]

    def count_users(self) -> int:
        with self._lock, contextlib.closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def get_user(self, identifier: str | int) -> UserRecord | None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            if isinstance(identifier, int):
                row = conn.execute(
                    "SELECT * FROM users WHERE id = ?", (identifier,)
                ).fetchone()
            else:
                clean = identifier.strip()
                row = conn.execute(
                    "SELECT * FROM users WHERE fullName = ? COLLATE NOCASE ORDER BY id ASC LIMIT 1",
                    (clean,),
                ).fetchone()
            return self._row_to_user(row) if row else None

    def load_gallery_with_users(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, UserRecord]]:
        """Load active enrolled embeddings and UserRecord objects keyed by gallery key."""
        gallery: dict[str, np.ndarray] = {}
        user_map: dict[str, UserRecord] = {}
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
                    user_map[key] = rec
        return gallery, user_map

    def enroll_user(
        self,
        full_name: str,
        embeddings: np.ndarray,
        qualities: np.ndarray,
        user_id: int | None = None,
        email: str = "",
        phone: str = "",
        status: bool = True,
        face_status: bool = True,
        source_type: str = "video",
        thumbnail: np.ndarray | None = None,
        mode: str = "replace",
    ) -> UserRecord:
        """Create or update an enrolled user and store diverse L2-normalized embeddings."""
        clean_name = " ".join((full_name or "").strip().split())
        if not clean_name:
            raise ValueError("fullName cannot be empty.")

        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)
        if embs.ndim != 2 or embs.shape[0] == 0:
            raise ValueError("At least one valid face embedding is required.")

        quals = np.asarray(qualities, dtype=np.float32).reshape(-1)
        if len(quals) != len(embs):
            quals = np.full((len(embs),), 0.75, dtype=np.float32)

        enroll_cfg = self.config.server.enrollment
        final_embs, sel_idx = select_diverse_embeddings(
            embs,
            quals,
            max_samples=max(1, int(enroll_cfg.max_samples)),
            diversity_cos_threshold=float(enroll_cfg.diversity_cos_threshold),
        )
        avg_conf = float(np.mean(quals[sel_idx]))
        now_iso = _now_iso()
        clean_email = (email or "").strip()
        clean_phone = (phone or "").strip()

        with self._lock, contextlib.closing(self._connect()) as conn:
            existing_row = None
            if user_id is not None:
                existing_row = conn.execute(
                    "SELECT * FROM users WHERE id = ?", (int(user_id),)
                ).fetchone()
            elif clean_email:
                existing_row = conn.execute(
                    "SELECT * FROM users WHERE email = ? COLLATE NOCASE LIMIT 1",
                    (clean_email,),
                ).fetchone()

            if existing_row is None:
                if user_id is not None:
                    conn.execute(
                        """
                        INSERT INTO users (
                            id, fullName, email, phone, status, faceStatus,
                            source_type, sample_count, avg_quality,
                            embedding_path, thumbnail_path, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', NULL, ?, ?)
                        """,
                        (
                            int(user_id),
                            clean_name,
                            clean_email,
                            clean_phone,
                            1 if status else 0,
                            1 if face_status else 0,
                            source_type,
                            int(len(final_embs)),
                            avg_conf,
                            now_iso,
                            now_iso,
                        ),
                    )
                    person_id = int(user_id)
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO users (
                            fullName, email, phone, status, faceStatus,
                            source_type, sample_count, avg_quality,
                            embedding_path, thumbnail_path, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', NULL, ?, ?)
                        """,
                        (
                            clean_name,
                            clean_email,
                            clean_phone,
                            1 if status else 0,
                            1 if face_status else 0,
                            source_type,
                            int(len(final_embs)),
                            avg_conf,
                            now_iso,
                            now_iso,
                        ),
                    )
                    person_id = int(cur.lastrowid)
            else:
                person_id = int(existing_row["id"])
                old_emb_path = self._resolve_embedding_path(
                    existing_row["embedding_path"], person_id
                )
                if mode == "append" and old_emb_path.exists():
                    old_embs = np.load(old_emb_path).astype(np.float32)
                    if old_embs.ndim == 1:
                        old_embs = old_embs.reshape(1, -1)
                    if old_embs.shape[1] == embs.shape[1] and len(old_embs) > 0:
                        old_q = np.full(
                            (len(old_embs),), float(existing_row["avg_quality"]), dtype=np.float32
                        )
                        combined_embs = np.vstack([old_embs, embs])
                        combined_q = np.concatenate([old_q, quals])
                        final_embs, sel_idx = select_diverse_embeddings(
                            combined_embs,
                            combined_q,
                            max_samples=max(1, int(enroll_cfg.max_samples)),
                            diversity_cos_threshold=float(enroll_cfg.diversity_cos_threshold),
                        )
                        avg_conf = float(np.mean(combined_q[sel_idx]))

            assert self.config.paths.embeddings_dir is not None
            emb_path = self.config.paths.embeddings_dir / f"person_{person_id}.npy"
            np.save(emb_path, final_embs.astype(np.float32))

            thumb_path_str = existing_row["thumbnail_path"] if existing_row else None
            if thumbnail is not None and thumbnail.size > 0:
                assert self.config.paths.thumbnails_dir is not None
                thumb_path = self.config.paths.thumbnails_dir / f"person_{person_id}.jpg"
                cv2.imwrite(str(thumb_path), thumbnail)
                thumb_path_str = str(thumb_path)

            if existing_row is not None:
                conn.execute(
                    """
                    UPDATE users
                    SET fullName = ?, email = ?, phone = ?, status = ?, faceStatus = ?,
                        source_type = ?, sample_count = ?, avg_quality = ?,
                        embedding_path = ?, thumbnail_path = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        clean_name,
                        clean_email or str(existing_row["email"]),
                        clean_phone or str(existing_row["phone"]),
                        1 if status else 0,
                        1 if face_status else 0,
                        source_type,
                        int(len(final_embs)),
                        avg_conf,
                        str(emb_path),
                        thumb_path_str,
                        now_iso,
                        person_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE users SET embedding_path = ?, thumbnail_path = ? WHERE id = ?",
                    (str(emb_path), thumb_path_str, person_id),
                )

            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id = ?", (person_id,)).fetchone()
            return self._row_to_user(row)

    def get_marked_user_ids_for_date(self, attendance_date: str) -> set[int]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT user_id FROM attendance_records WHERE attendance_date = ?",
                (attendance_date,),
            ).fetchall()
            return {int(r["user_id"]) for r in rows}

    def mark_daily_attendance(
        self,
        user_id: int,
        full_name: str,
        attendance_date: str,
        marked_at: str,
        auth_time: str,
        camera_id: str,
        similarity: float,
        source_type: str = "rtsp",
        track_id: int | None = None,
        confidence_state: str = "CONFIRMED",
        endpoint_url: str = "",
        max_attempts: int = 10,
        user_email: str = "",
        user_phone: str = "",
        image_base64: str = "",
    ) -> AttendanceMarkResult:
        """Atomically record daily attendance (once per user per calendar day) + auth_log + outbox."""
        idem_key = f"att-{int(user_id)}-{attendance_date}"
        now_iso = marked_at or _now_iso()

        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    INSERT INTO attendance_records (
                        user_id, full_name, attendance_date, marked_at, camera_id,
                        track_id, similarity, confidence_state, auth_log_id,
                        idempotency_key, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        int(user_id),
                        full_name,
                        attendance_date,
                        marked_at,
                        camera_id,
                        track_id,
                        float(similarity),
                        confidence_state,
                        idem_key,
                        now_iso,
                    ),
                )
                attendance_id = int(cur.lastrowid)
            except sqlite3.IntegrityError:
                conn.rollback()
                existing = conn.execute(
                    "SELECT * FROM attendance_records WHERE user_id = ? AND attendance_date = ?",
                    (int(user_id), attendance_date),
                ).fetchone()
                if existing is None:
                    raise
                return AttendanceMarkResult(
                    created=False,
                    duplicate=True,
                    record=self._row_to_attendance(existing),
                    outbox_id=None,
                )

            msg = (
                f"Attendance marked for '{full_name}' on {attendance_date} "
                f"(camera={camera_id}, similarity={similarity:.2f})."
            )
            auth_cur = conn.execute(
                """
                INSERT INTO auth_logs (
                    user_id, fullName, authenticated, status, code,
                    similarity, max_similarity, source_type,
                    auth_date, auth_time, authenticated_at, message
                ) VALUES (?, ?, 1, 'attendance_marked', 'ATTENDANCE_MARKED', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(user_id),
                    full_name,
                    float(similarity),
                    float(similarity),
                    source_type,
                    attendance_date,
                    auth_time,
                    marked_at,
                    msg,
                ),
            )
            auth_log_id = int(auth_cur.lastrowid)
            conn.execute(
                "UPDATE attendance_records SET auth_log_id = ? WHERE id = ?",
                (auth_log_id, attendance_id),
            )

            payload_cfg = self.config.api.payload
            api_ts = _format_api_timestamp(marked_at, payload_cfg.timestamp_format)
            context = {
                "idempotency_key": idem_key,
                "attendance_id": attendance_id,
                "user_id": int(user_id),
                "full_name": full_name,
                "fullName": full_name,
                "email": user_email,
                "phone": user_phone,
                "attendance_date": attendance_date,
                "marked_at": marked_at,
                "timestamp": api_ts,
                "camera_id": camera_id,
                "track_id": track_id,
                "similarity": round(float(similarity), 4),
                "source_type": source_type,
                "status": "present",
                "image_base64": image_base64,
                "image_data_uri": (
                    f"data:image/jpeg;base64,{image_base64}" if image_base64 else ""
                ),
            }
            if payload_cfg.fields:
                payload: dict[str, object] = {}
                for out_key, src_key in payload_cfg.fields.items():
                    if not payload_cfg.include_image and src_key in (
                        "image_base64",
                        "image_data_uri",
                    ):
                        continue
                    if src_key in context:
                        payload[out_key] = context[src_key]
                    elif isinstance(src_key, str) and src_key.startswith("literal:"):
                        payload[out_key] = src_key[len("literal:") :]
                    else:
                        payload[out_key] = src_key
            else:
                payload = dict(context)
            if payload_cfg.extra_fields:
                payload.update(payload_cfg.extra_fields)
            out_cur = conn.execute(
                """
                INSERT INTO attendance_outbox (
                    attendance_id, idempotency_key, endpoint_url, payload_json,
                    status, attempt_count, max_attempts, next_retry_at,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', 0, ?, 0.0, ?, ?)
                """,
                (
                    attendance_id,
                    idem_key,
                    endpoint_url,
                    json.dumps(payload),
                    int(max_attempts),
                    now_iso,
                    now_iso,
                ),
            )
            outbox_id = int(out_cur.lastrowid)
            conn.commit()

            row = conn.execute(
                "SELECT * FROM attendance_records WHERE id = ?", (attendance_id,)
            ).fetchone()
            return AttendanceMarkResult(
                created=True,
                duplicate=False,
                record=self._row_to_attendance(row),
                outbox_id=outbox_id,
            )

    def list_attendance(self, date: str | None = None, limit: int = 100) -> list[AttendanceRecord]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            if date:
                rows = conn.execute(
                    "SELECT * FROM attendance_records WHERE attendance_date = ? ORDER BY id DESC LIMIT ?",
                    (date, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM attendance_records ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_attendance(r) for r in rows]

    def recover_inflight_outbox(self) -> int:
        with self._lock, contextlib.closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE attendance_outbox SET status = 'pending', updated_at = ? WHERE status = 'in_flight'",
                (_now_iso(),),
            )
            conn.commit()
            return int(cur.rowcount)

    def claim_pending_outbox(
        self, now_epoch: float | None = None, limit: int = 10
    ) -> list[OutboxItem]:
        ts = time.time() if now_epoch is None else float(now_epoch)
        now_iso = _now_iso()
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """
                SELECT * FROM attendance_outbox
                WHERE status = 'pending' AND next_retry_at <= ?
                ORDER BY id ASC LIMIT ?
                """,
                (ts, max(1, int(limit))),
            ).fetchall()
            if not rows:
                conn.rollback()
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"UPDATE attendance_outbox SET status = 'in_flight', updated_at = ? WHERE id IN ({placeholders})",
                [now_iso, *ids],
            )
            conn.commit()
            claimed = conn.execute(
                f"SELECT * FROM attendance_outbox WHERE id IN ({placeholders}) ORDER BY id ASC",
                ids,
            ).fetchall()
            return [self._row_to_outbox(r) for r in claimed]

    def mark_outbox_delivered(self, outbox_id: int, http_status: int | None) -> None:
        now_iso = _now_iso()
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE attendance_outbox
                SET status = 'delivered', attempt_count = attempt_count + 1,
                    last_http_status = ?, last_error = NULL,
                    delivered_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (http_status, now_iso, now_iso, int(outbox_id)),
            )
            conn.commit()

    def mark_outbox_retry(
        self,
        outbox_id: int,
        attempt_count: int,
        next_retry_at: float,
        last_error: str,
        http_status: int | None = None,
    ) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE attendance_outbox
                SET status = 'pending', attempt_count = ?, next_retry_at = ?,
                    last_error = ?, last_http_status = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    int(attempt_count),
                    float(next_retry_at),
                    last_error[:500],
                    http_status,
                    _now_iso(),
                    int(outbox_id),
                ),
            )
            conn.commit()

    def mark_outbox_dead_letter(
        self,
        outbox_id: int,
        attempt_count: int,
        last_error: str,
        http_status: int | None = None,
    ) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE attendance_outbox
                SET status = 'dead_letter', attempt_count = ?,
                    last_error = ?, last_http_status = ?, updated_at = ?
                WHERE id = ?
                """,
                (int(attempt_count), last_error[:500], http_status, _now_iso(), int(outbox_id)),
            )
            conn.commit()

    def get_outbox_summary(self) -> dict[str, int]:
        summary = {"pending": 0, "in_flight": 0, "delivered": 0, "dead_letter": 0, "total": 0}
        with self._lock, contextlib.closing(self._connect()) as conn:
            for r in conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM attendance_outbox GROUP BY status"
            ).fetchall():
                st = str(r["status"])
                cnt = int(r["cnt"])
                summary[st] = cnt
                summary["total"] += cnt
            return summary
