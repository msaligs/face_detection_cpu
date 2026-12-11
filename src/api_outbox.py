"""Asynchronous background worker delivering authenticated attendance events from auth_logs."""

from __future__ import annotations

from dataclasses import dataclass
import random
import threading
import time
from typing import Callable
import urllib.error
import urllib.request

from src.config import APIConfig
from src.database import AuthLogRecord, FaceDatabase
from src.logger import logger


log = logger["info"]
debug_log = logger["debug"]
error_log = logger["error"]


@dataclass(slots=True)
class DeliveryResponse:
    success: bool
    status_code: int | None
    retryable: bool
    error: str | None = None


SenderFn = Callable[[str, str, dict[str, str], bytes, float], DeliveryResponse]


def default_http_sender(
    url: str,
    method: str,
    headers: dict[str, str],
    body: bytes,
    timeout: float,
) -> DeliveryResponse:
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method.upper())
    debug_log.debug(
        "[API] HTTP %s %s | header_keys=%s body_bytes=%d",
        method.upper(),
        url,
        sorted(headers.keys()),
        len(body),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = int(resp.getcode() or 200)
            if 200 <= code < 300:
                return DeliveryResponse(True, code, False)
            return DeliveryResponse(
                False, code, code >= 500 or code in (408, 429), f"HTTP {code}"
            )
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        detail = exc.reason
        try:
            body_text = exc.read().decode("utf-8", errors="replace").strip()
            if body_text:
                detail = f"{exc.reason} | body={body_text[:300]}"
        except Exception:
            pass
        return DeliveryResponse(
            False, code, code >= 500 or code in (408, 429), f"HTTP {code}: {detail}"
        )
    except urllib.error.URLError as exc:
        return DeliveryResponse(False, None, True, f"Network error: {exc.reason}")
    except Exception as exc:
        return DeliveryResponse(False, None, True, str(exc))


class APIOutboxWorker:
    """Delivers pending attendance rows from `auth_logs` in the background."""

    def __init__(
        self,
        database: FaceDatabase,
        config: APIConfig,
        sender: SenderFn | None = None,
    ) -> None:
        self.database = database
        self.config = config
        self._sender: SenderFn = sender or default_http_sender
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if not self.config.enabled:
            log.info("[API] Integration disabled in config; events stored locally in auth_logs")
            return
        if self.is_running:
            return
        recovered = self.database.recover_inflight_auth_api()
        if recovered:
            log.info("[API] Recovered %d interrupted auth_logs API delivery row(s)", recovered)
        self._stop_event.clear()
        self._wake_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="api-outbox-worker", daemon=True
        )
        self._thread.start()
        log.info("[API] Delivery worker started | endpoint=%s", self.config.endpoint_url)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def notify(self) -> None:
        self._wake_event.set()

    def _compute_backoff(self, attempt_count: int) -> float:
        base = max(0.1, float(self.config.base_backoff_seconds))
        cap = max(base, float(self.config.max_backoff_seconds))
        exp = min(cap, base * (2 ** max(0, attempt_count - 1)))
        return min(cap, exp + exp * random.uniform(0.0, 0.15))

    def _build_headers(self, item: AuthLogRecord) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Rastaa-Attendance-Edge/1.0",
        }
        for k, v in self.config.headers.items():
            headers[str(k)] = str(v)
        if self.config.bearer_token:
            headers["Authorization"] = f"Bearer {self.config.bearer_token}"
        if self.config.idempotency_header:
            headers[self.config.idempotency_header] = item.idempotency_key
        return headers

    def process_batch(self, now_epoch: float | None = None) -> int:
        if not self.config.enabled:
            return 0
        ts = time.time() if now_epoch is None else float(now_epoch)
        items = self.database.claim_pending_auth_api(ts, limit=self.config.batch_size)
        if not items:
            return 0

        url = self.config.endpoint_url.strip()
        for item in items:
            if not url:
                attempt = item.attempt_count + 1
                delay = self._compute_backoff(attempt)
                self.database.mark_auth_api_retry(
                    item.id, attempt, time.time() + delay, "Empty endpoint_url in config.yaml"
                )
                error_log.error("[API] Cannot deliver auth_log_id=%d: endpoint_url is empty", item.id)
                continue

            resp = self._sender(
                url,
                self.config.method,
                self._build_headers(item),
                item.api_payload.encode("utf-8"),
                float(self.config.timeout_seconds),
            )
            if resp.success:
                self.database.mark_auth_api_delivered(item.id, resp.status_code)
                log.info(
                    "[API] Delivered | auth_log_id=%d user_id=%s key=%s http_status=%s",
                    item.id,
                    item.user_id,
                    item.idempotency_key,
                    resp.status_code,
                )
                continue

            attempt = item.attempt_count + 1
            exceeded = self.config.max_attempts > 0 and attempt >= self.config.max_attempts
            if not resp.retryable or exceeded:
                self.database.mark_auth_api_dead_letter(
                    item.id, attempt, resp.error or "Delivery failed", resp.status_code
                )
                log.error(
                    '[API] Dead-letter | auth_log_id=%d key=%s attempts=%d error="%s"',
                    item.id,
                    item.idempotency_key,
                    attempt,
                    resp.error,
                )
            else:
                delay = self._compute_backoff(attempt)
                self.database.mark_auth_api_retry(
                    item.id,
                    attempt,
                    time.time() + delay,
                    resp.error or "Transient failure",
                    resp.status_code,
                )
                log.warning(
                    '[API] Retry scheduled | auth_log_id=%d key=%s attempt=%d retry_in=%.1fs error="%s"',
                    item.id,
                    item.idempotency_key,
                    attempt,
                    delay,
                    resp.error,
                )
        return len(items)

    def _run_loop(self) -> None:
        poll = max(0.2, float(self.config.poll_interval_seconds))
        while not self._stop_event.is_set():
            try:
                if self.process_batch() > 0:
                    continue
            except Exception as exc:
                log.exception("[API] Delivery worker error: %s", exc)
            self._wake_event.wait(timeout=poll)
            self._wake_event.clear()
