"""SQLite storage consolidated into two tables (`users` and `auth_logs`) plus .npy embeddings."""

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
from src.logger import logger


error_log = logger["error"]
debug_log = logger["debug"]


class UserAlreadyExistsError(ValueError):
    """Raised when enrolling with mode='create' for an already registered userId."""


def format_api_user_id(user_id: str) -> int | str:
    """Serialize numeric userId (e.g. '6990') as int for JSON payloads, else keep string."""
    s = str(user_id).strip()
    if s.isdigit() and (len(s) == 1 or not s.startswith("0")):
        return int(s)
    return s


@dataclass(slots=True)
class UserRecord:
    id: int
    user_id: str
    hub_id: str
    full_name: str
    email: str
    phone: str
    status: bool
    sample_count: int
    avg_quality: float
    embedding_path: Path
    thumbnail_path: Path | None
    created_at: str
    updated_at: str


@dataclass(slots=True)
class AuthLogRecord:
    id: int
    user_id: str
    hub_id: str
    full_name: str
    status: str
    similarity: float
    timestamp: str
    auth_date: str
    camera_id: str
    remarks: str | None
    api_status: str
    api_payload: str
    attempt_count: int
    next_retry_at: float
    last_error: str | None
    last_http_status: int | None
    delivered_at: str | None
    updated_at: str

    @property
    def idempotency_key(self) -> str:
        return f"att-{self.user_id}-{self.auth_date}"


@dataclass(slots=True)
class AttendanceMarkResult:
    created: bool
    duplicate: bool
    record: AuthLogRecord


def _format_api_timestamp(ts_iso: str, fmt: str) -> str:
    """Format ISO timestamp as UTC ('...Z') or local ISO string."""
    if (fmt or "utc").strip().lower() == "local":
        return ts_iso
    dt = datetime.fromisoformat(ts_iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    """Manages the two SQLite tables and local .npy embeddings."""

    _USERS_REQUIRED_COLS = {
        "id",
        "user_id",
        "hub_id",
        "full_name",
        "email",
        "phone",
        "status",
        "sample_count",
        "avg_quality",
        "embedding_path",
        "thumbnail_path",
        "created_at",
        "updated_at",
    }
    _AUTH_LOGS_REQUIRED_COLS = {
        "id",
        "user_id",
        "hub_id",
        "full_name",
        "status",
        "similarity",
        "timestamp",
        "auth_date",
        "camera_id",
        "remarks",
        "api_status",
        "api_payload",
        "attempt_count",
        "next_retry_at",
        "last_error",
        "last_http_status",
        "delivered_at",
        "updated_at",
    }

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

    def _init_schema(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL UNIQUE,
                    hub_id TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    status INTEGER NOT NULL DEFAULT 1,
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
                    user_id TEXT NOT NULL,
                    hub_id TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('authenticated', 'failed')),
                    similarity REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    auth_date TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    remarks TEXT,
                    api_status TEXT NOT NULL DEFAULT 'pending',
                    api_payload TEXT NOT NULL DEFAULT '',
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    next_retry_at REAL NOT NULL DEFAULT 0.0,
                    last_error TEXT,
                    last_http_status INTEGER,
                    delivered_at TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_auth_logs_daily_unique
                ON auth_logs(user_id, auth_date)
                WHERE status = 'authenticated'
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_logs_date ON auth_logs(auth_date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_logs_api_retry ON auth_logs(status, api_status, next_retry_at)"
            )
            conn.commit()

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> UserRecord:
        return UserRecord(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            hub_id=str(row["hub_id"]),
            full_name=str(row["full_name"]),
            email=str(row["email"]),
            phone=str(row["phone"]),
            status=bool(row["status"]),
            sample_count=int(row["sample_count"]),
            avg_quality=float(row["avg_quality"]),
            embedding_path=Path(str(row["embedding_path"])),
            thumbnail_path=Path(str(row["thumbnail_path"])) if row["thumbnail_path"] else None,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _row_to_auth_log(row: sqlite3.Row) -> AuthLogRecord:
        return AuthLogRecord(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            hub_id=str(row["hub_id"]),
            full_name=str(row["full_name"]),
            status=str(row["status"]),
            similarity=float(row["similarity"]),
            timestamp=str(row["timestamp"]),
            auth_date=str(row["auth_date"]),
            camera_id=str(row["camera_id"]),
            remarks=str(row["remarks"]) if row["remarks"] is not None else None,
            api_status=str(row["api_status"]),
            api_payload=str(row["api_payload"]),
            attempt_count=int(row["attempt_count"]),
            next_retry_at=float(row["next_retry_at"]),
            last_error=str(row["last_error"]) if row["last_error"] is not None else None,
            last_http_status=(
                int(row["last_http_status"]) if row["last_http_status"] is not None else None
            ),
            delivered_at=str(row["delivered_at"]) if row["delivered_at"] is not None else None,
            updated_at=str(row["updated_at"]),
        )

    def list_users(self) -> list[UserRecord]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
            return [self._row_to_user(r) for r in rows]

    def count_users(self) -> int:
        with self._lock, contextlib.closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def get_user(self, user_id: str | int) -> UserRecord | None:
        clean_id = str(user_id).strip()
        if not clean_id:
            return None
        with self._lock, contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (clean_id,)
            ).fetchone()
            return self._row_to_user(row) if row else None

    def load_gallery_with_users(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, UserRecord]]:
        """Load active enrolled embeddings and UserRecord objects keyed by user_id."""
        gallery: dict[str, np.ndarray] = {}
        user_map: dict[str, UserRecord] = {}
        for rec in self.list_users():
            if not rec.status:
                continue
            if not rec.embedding_path.exists():
                error_log.error(
                    "[DB] Missing embedding file for user_id=%s path=%s",
                    rec.user_id,
                    rec.embedding_path,
                )
                continue
            arr = np.load(rec.embedding_path).astype(np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if len(arr) > 0:
                gallery[rec.user_id] = arr
                user_map[rec.user_id] = rec
        return gallery, user_map

    def enroll_user(
        self,
        user_id: str | int,
        hub_id: str,
        full_name: str,
        email: str,
        phone: str,
        embeddings: np.ndarray,
        qualities: np.ndarray,
        status: bool = True,
        thumbnail: np.ndarray | None = None,
        mode: str = "create",
    ) -> UserRecord:
        """Create or update an enrolled user using caller-supplied userId."""
        clean_user_id = str(user_id).strip()
        clean_hub_id = str(hub_id).strip()
        clean_name = " ".join((full_name or "").strip().split())
        clean_email = (email or "").strip()
        clean_phone = (phone or "").strip()
        clean_mode = (mode or "create").strip().lower()

        if not clean_user_id:
            raise ValueError("userId cannot be empty.")
        if not clean_hub_id:
            raise ValueError("hubId cannot be empty.")
        if not clean_name:
            raise ValueError("fullName cannot be empty.")
        if not clean_email:
            raise ValueError("email cannot be empty.")
        if not clean_phone:
            raise ValueError("phone cannot be empty.")
        if clean_mode not in ("create", "replace", "append"):
            raise ValueError(f"Unsupported mode '{mode}'. Use create, replace, or append.")

        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)
        if embs.ndim != 2 or embs.shape[0] == 0:
            raise ValueError("At least one valid face embedding is required.")

        quals = np.asarray(qualities, dtype=np.float32).reshape(-1)
        if len(quals) != len(embs):
            raise ValueError("qualities length must match embeddings count.")

        enroll_cfg = self.config.server.enrollment
        final_embs, sel_idx = select_diverse_embeddings(
            embs,
            quals,
            max_samples=max(1, int(enroll_cfg.max_samples)),
            diversity_cos_threshold=float(enroll_cfg.diversity_cos_threshold),
        )
        avg_qual = float(np.mean(quals[sel_idx]))
        now_iso = _now_iso()

        with self._lock, contextlib.closing(self._connect()) as conn:
            existing = conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (clean_user_id,)
            ).fetchone()

            if existing is not None and clean_mode == "create":
                raise UserAlreadyExistsError(
                    f"Another identity already has userId '{clean_user_id}'."
                )

            if existing is None:
                cur = conn.execute(
                    """
                    INSERT INTO users (
                        user_id, hub_id, full_name, email, phone, status,
                        sample_count, avg_quality, embedding_path, thumbnail_path,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', NULL, ?, ?)
                    """,
                    (
                        clean_user_id,
                        clean_hub_id,
                        clean_name,
                        clean_email,
                        clean_phone,
                        1 if status else 0,
                        int(len(final_embs)),
                        avg_qual,
                        now_iso,
                        now_iso,
                    ),
                )
                identity_id = int(cur.lastrowid)
                thumb_path_str: str | None = None
            else:
                identity_id = int(existing["id"])
                thumb_path_str = existing["thumbnail_path"]
                old_emb_path = Path(str(existing["embedding_path"]))
                if clean_mode == "append" and old_emb_path.exists():
                    old_embs = np.load(old_emb_path).astype(np.float32)
                    if old_embs.ndim == 1:
                        old_embs = old_embs.reshape(1, -1)
                    if old_embs.shape[1] == embs.shape[1] and len(old_embs) > 0:
                        old_q = np.full(
                            (len(old_embs),), float(existing["avg_quality"]), dtype=np.float32
                        )
                        combined_embs = np.vstack([old_embs, embs])
                        combined_q = np.concatenate([old_q, quals])
                        final_embs, sel_idx = select_diverse_embeddings(
                            combined_embs,
                            combined_q,
                            max_samples=max(1, int(enroll_cfg.max_samples)),
                            diversity_cos_threshold=float(enroll_cfg.diversity_cos_threshold),
                        )
                        avg_qual = float(np.mean(combined_q[sel_idx]))

            emb_path = self.config.paths.embeddings_dir / f"user_{identity_id}.npy"
            np.save(emb_path, final_embs.astype(np.float32))

            if thumbnail is not None and thumbnail.size > 0:
                thumb_path = self.config.paths.thumbnails_dir / f"user_{identity_id}.jpg"
                cv2.imwrite(str(thumb_path), thumbnail)
                thumb_path_str = str(thumb_path)

            conn.execute(
                """
                UPDATE users
                SET hub_id = ?, full_name = ?, email = ?, phone = ?, status = ?,
                    sample_count = ?, avg_quality = ?, embedding_path = ?,
                    thumbnail_path = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    clean_hub_id,
                    clean_name,
                    clean_email,
                    clean_phone,
                    1 if status else 0,
                    int(len(final_embs)),
                    avg_qual,
                    str(emb_path),
                    thumb_path_str,
                    now_iso,
                    identity_id,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id = ?", (identity_id,)).fetchone()
            return self._row_to_user(row)

    def get_marked_user_ids_for_date(self, auth_date: str) -> set[str]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT user_id FROM auth_logs WHERE auth_date = ? AND status = 'authenticated'",
                (auth_date,),
            ).fetchall()
            return {str(r["user_id"]) for r in rows}

    def _build_api_payload(
        self,
        user_id: str,
        hub_id: str,
        full_name: str,
        user_email: str,
        user_phone: str,
        auth_date: str,
        timestamp: str,
        camera_id: str,
        similarity: float,
        image_base64: str,
    ) -> str:
        payload_cfg = self.config.api.payload
        api_ts = _format_api_timestamp(timestamp, payload_cfg.timestamp_format)
        context: dict[str, object] = {
            "idempotency_key": f"att-{user_id}-{auth_date}",
            "user_id": format_api_user_id(user_id),
            "hub_id": hub_id,
            "full_name": full_name,
            "email": user_email,
            "phone": user_phone,
            "auth_date": auth_date,
            "timestamp": api_ts,
            "camera_id": camera_id,
            "similarity": round(float(similarity), 4),
            "status": "authenticated",
            "image_base64": image_base64,
        }

        payload: dict[str, object] = {}
        for out_key, src_key in payload_cfg.fields.items():
            if not payload_cfg.include_image and src_key == "image_base64":
                continue
            if src_key in context:
                payload[out_key] = context[src_key]
            elif isinstance(src_key, str) and src_key.startswith("literal:"):
                payload[out_key] = src_key[len("literal:") :]
            else:
                payload[out_key] = src_key

        if payload_cfg.extra_fields:
            payload.update(payload_cfg.extra_fields)
        return json.dumps(payload)

    def mark_attendance(
        self,
        user_id: str,
        hub_id: str,
        full_name: str,
        auth_date: str,
        timestamp: str,
        camera_id: str,
        similarity: float,
        user_email: str,
        user_phone: str,
        image_base64: str = "",
    ) -> AttendanceMarkResult:
        """Atomically record once-per-day attendance in auth_logs with pending API state."""
        clean_user_id = str(user_id).strip()
        payload_json = self._build_api_payload(
            user_id=clean_user_id,
            hub_id=hub_id,
            full_name=full_name,
            user_email=user_email,
            user_phone=user_phone,
            auth_date=auth_date,
            timestamp=timestamp,
            camera_id=camera_id,
            similarity=similarity,
            image_base64=image_base64,
        )

        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    INSERT INTO auth_logs (
                        user_id, hub_id, full_name, status, similarity,
                        timestamp, auth_date, camera_id, remarks,
                        api_status, api_payload, attempt_count, next_retry_at, updated_at
                    ) VALUES (?, ?, ?, 'authenticated', ?, ?, ?, ?, NULL, 'pending', ?, 0, 0.0, ?)
                    """,
                    (
                        clean_user_id,
                        hub_id,
                        full_name,
                        float(similarity),
                        timestamp,
                        auth_date,
                        camera_id,
                        payload_json,
                        timestamp,
                    ),
                )
                row_id = int(cur.lastrowid)
                conn.commit()
                row = conn.execute("SELECT * FROM auth_logs WHERE id = ?", (row_id,)).fetchone()
                return AttendanceMarkResult(
                    created=True, duplicate=False, record=self._row_to_auth_log(row)
                )
            except sqlite3.IntegrityError:
                conn.rollback()
                existing = conn.execute(
                    """
                    SELECT * FROM auth_logs
                    WHERE user_id = ? AND auth_date = ? AND status = 'authenticated'
                    """,
                    (clean_user_id, auth_date),
                ).fetchone()
                if existing is None:
                    raise
                return AttendanceMarkResult(
                    created=False, duplicate=True, record=self._row_to_auth_log(existing)
                )

    def list_auth_logs(
        self,
        date: str | None = None,
        status: str | None = "authenticated",
        limit: int = 100,
    ) -> list[AuthLogRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if date:
            clauses.append("auth_date = ?")
            params.append(date)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM auth_logs {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_auth_log(r) for r in rows]

    def recover_inflight_auth_api(self) -> int:
        with self._lock, contextlib.closing(self._connect()) as conn:
            cur = conn.execute(
                """
                UPDATE auth_logs
                SET api_status = 'pending', updated_at = ?
                WHERE status = 'authenticated' AND api_status = 'in_flight'
                """,
                (_now_iso(),),
            )
            conn.commit()
            return int(cur.rowcount)

    def claim_pending_auth_api(
        self, now_epoch: float | None = None, limit: int = 10
    ) -> list[AuthLogRecord]:
        ts = time.time() if now_epoch is None else float(now_epoch)
        now_iso = _now_iso()
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """
                SELECT * FROM auth_logs
                WHERE status = 'authenticated' AND api_status = 'pending' AND next_retry_at <= ?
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
                f"UPDATE auth_logs SET api_status = 'in_flight', updated_at = ? WHERE id IN ({placeholders})",
                [now_iso, *ids],
            )
            conn.commit()
            claimed = conn.execute(
                f"SELECT * FROM auth_logs WHERE id IN ({placeholders}) ORDER BY id ASC",
                ids,
            ).fetchall()
            return [self._row_to_auth_log(r) for r in claimed]

    def mark_auth_api_delivered(self, auth_log_id: int, http_status: int | None) -> None:
        now_iso = _now_iso()
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE auth_logs
                SET api_status = 'delivered', attempt_count = attempt_count + 1,
                    last_http_status = ?, last_error = NULL,
                    delivered_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (http_status, now_iso, now_iso, int(auth_log_id)),
            )
            conn.commit()

    def mark_auth_api_retry(
        self,
        auth_log_id: int,
        attempt_count: int,
        next_retry_at: float,
        last_error: str,
        http_status: int | None = None,
    ) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE auth_logs
                SET api_status = 'pending', attempt_count = ?, next_retry_at = ?,
                    last_error = ?, last_http_status = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    int(attempt_count),
                    float(next_retry_at),
                    last_error[:500],
                    http_status,
                    _now_iso(),
                    int(auth_log_id),
                ),
            )
            conn.commit()

    def mark_auth_api_dead_letter(
        self,
        auth_log_id: int,
        attempt_count: int,
        last_error: str,
        http_status: int | None = None,
    ) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE auth_logs
                SET api_status = 'dead_letter', attempt_count = ?,
                    last_error = ?, last_http_status = ?, updated_at = ?
                WHERE id = ?
                """,
                (int(attempt_count), last_error[:500], http_status, _now_iso(), int(auth_log_id)),
            )
            conn.commit()

    def get_api_delivery_summary(self) -> dict[str, int]:
        summary = {"pending": 0, "in_flight": 0, "delivered": 0, "dead_letter": 0, "total": 0}
        with self._lock, contextlib.closing(self._connect()) as conn:
            for r in conn.execute(
                "SELECT api_status, COUNT(*) AS cnt FROM auth_logs WHERE status = 'authenticated' GROUP BY api_status"
            ).fetchall():
                st = str(r["api_status"])
                cnt = int(r["cnt"])
                summary[st] = cnt
                summary["total"] += cnt
            return summary
