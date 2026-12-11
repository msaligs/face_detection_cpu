"""Unit and loopback HTTP tests for async auth_logs API delivery and retries."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from src.api_outbox import APIOutboxWorker, DeliveryResponse
from src.config import APIConfig, APIPayloadConfig, AppConfig, PathsConfig
from src.database import FaceDatabase


class TestAPIOutboxWorker(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = AppConfig(paths=PathsConfig(data_dir=Path(self._tmp.name)))
        self.db = FaceDatabase(self.cfg)
        self.user = self.db.enroll_user(
            user_id="7154",
            hub_id="4979",
            full_name="Bob Outbox",
            email="bob@example.com",
            phone="8888888888",
            embeddings=np.ones((3, 128), dtype=np.float32),
            qualities=np.array([0.85, 0.85, 0.85], dtype=np.float32),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _enqueue_one(self, date_str: str = "2026-12-07") -> str:
        res = self.db.mark_attendance(
            user_id=self.user.user_id,
            hub_id=self.user.hub_id,
            full_name=self.user.full_name,
            auth_date=date_str,
            timestamp=f"{date_str}T09:00:00+05:30",
            camera_id="cam-01",
            similarity=0.68,
            user_email=self.user.email,
            user_phone=self.user.phone,
        )
        return res.record.idempotency_key

    def test_disabled_then_reenabled_drains_backlog(self) -> None:
        key = self._enqueue_one()
        sent: list[dict[str, str]] = []

        def fake_sender(url, method, headers, body, timeout):
            sent.append(headers)
            return DeliveryResponse(success=True, status_code=201, retryable=False)

        worker_off = APIOutboxWorker(
            self.db,
            APIConfig(enabled=False, endpoint_url="http://example.local/att"),
            sender=fake_sender,
        )
        worker_off.start()
        self.assertFalse(worker_off.is_running)
        self.assertEqual(worker_off.process_batch(), 0)
        self.assertEqual(self.db.get_api_delivery_summary()["pending"], 1)

        worker_on = APIOutboxWorker(
            self.db,
            APIConfig(enabled=True, endpoint_url="http://example.local/att"),
            sender=fake_sender,
        )
        self.assertEqual(worker_on.process_batch(), 1)
        self.assertEqual(sent[0]["Idempotency-Key"], key)
        self.assertEqual(self.db.get_api_delivery_summary()["delivered"], 1)

    def test_retry_exponential_backoff_and_dead_letter(self) -> None:
        self._enqueue_one()
        attempts = 0

        def flaky_sender(url, method, headers, body, timeout):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return DeliveryResponse(False, 503, True, "Service Unavailable")
            return DeliveryResponse(True, 200, False)

        worker = APIOutboxWorker(
            self.db,
            APIConfig(
                enabled=True,
                endpoint_url="http://example.local/att",
                base_backoff_seconds=0.05,
                max_backoff_seconds=0.2,
                max_attempts=3,
            ),
            sender=flaky_sender,
        )
        self.assertEqual(worker.process_batch(now_epoch=time.time() + 1.0), 1)
        time.sleep(0.08)
        self.assertEqual(worker.process_batch(now_epoch=time.time() + 1.0), 1)
        time.sleep(0.15)
        self.assertEqual(worker.process_batch(now_epoch=time.time() + 1.0), 1)
        self.assertEqual(self.db.get_api_delivery_summary()["delivered"], 1)
        self.assertEqual(attempts, 3)

        self._enqueue_one("2026-12-08")
        worker_bad = APIOutboxWorker(
            self.db,
            APIConfig(enabled=True, endpoint_url="http://example.local/att"),
            sender=lambda *a: DeliveryResponse(False, 400, False, "Bad Request"),
        )
        worker_bad.process_batch(now_epoch=time.time() + 1.0)
        self.assertEqual(self.db.get_api_delivery_summary()["dead_letter"], 1)

    def test_recover_inflight_and_real_http_delivery(self) -> None:
        idem_key = self._enqueue_one()
        self.assertEqual(len(self.db.claim_pending_auth_api(time.time() + 1.0, limit=5)), 1)
        self.assertEqual(self.db.get_api_delivery_summary()["in_flight"], 1)

        received: list[tuple[str, dict]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append((self.headers.get("Idempotency-Key", ""), body))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

            def log_message(self, format, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

        try:
            worker = APIOutboxWorker(
                self.db,
                APIConfig(
                    enabled=True,
                    endpoint_url=f"http://127.0.0.1:{port}/attendance",
                    poll_interval_seconds=0.1,
                    timeout_seconds=2.0,
                ),
            )
            worker.start()
            deadline = time.time() + 3.0
            while time.time() < deadline and self.db.get_api_delivery_summary()["delivered"] != 1:
                time.sleep(0.05)
            worker.stop()
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(self.db.get_api_delivery_summary()["delivered"], 1)
        self.assertEqual(received[0][0], idem_key)

    def test_configurable_payload_and_custom_headers(self) -> None:
        res = self.db.mark_attendance(
            user_id=self.user.user_id,
            hub_id=self.user.hub_id,
            full_name=self.user.full_name,
            auth_date="2026-12-07",
            timestamp="2026-12-07T09:15:00+05:30",
            camera_id="cam-01",
            similarity=0.80,
            user_email=self.user.email,
            user_phone=self.user.phone,
            image_base64="/9j/testbase64",
        )
        self.assertTrue(res.created)

        captured: list[tuple[dict[str, str], dict]] = []

        def fake_sender(url, method, headers, body, timeout):
            captured.append((headers, json.loads(body.decode("utf-8"))))
            return DeliveryResponse(True, 200, False)

        worker = APIOutboxWorker(
            self.db,
            APIConfig(
                enabled=True,
                endpoint_url="https://staging-api.rastaa.ai/api/external/hubs/attendance",
                headers={
                    "client-app-id": "app-123",
                    "client-secret": "sec-456",
                },
            ),
            sender=fake_sender,
        )
        self.assertEqual(worker.process_batch(), 1)
        headers, body = captured[0]
        self.assertEqual(headers["client-app-id"], "app-123")
        self.assertEqual(headers["client-secret"], "sec-456")
        self.assertEqual(
            body,
            {
                "userId": 7154,
                "timestamp": "2026-12-07T03:45:00Z",
                "image": "/9j/testbase64",
            },
        )

        # Custom field mapping with include_image=False and local timestamp
        self.db.config.api.payload = APIPayloadConfig(
            timestamp_format="local",
            include_image=False,
            fields={
                "employeeId": "user_id",
                "markedAt": "timestamp",
                "cam": "camera_id",
                "image": "image_base64",
            },
            extra_fields={"source": "edge"},
        )
        self.db.mark_attendance(
            user_id=self.user.user_id,
            hub_id=self.user.hub_id,
            full_name=self.user.full_name,
            auth_date="2026-12-08",
            timestamp="2026-12-08T09:15:00+05:30",
            camera_id="cam-01",
            similarity=0.80,
            user_email=self.user.email,
            user_phone=self.user.phone,
            image_base64="/9j/ignored",
        )
        self.assertEqual(worker.process_batch(), 1)
        _, body2 = captured[1]
        self.assertEqual(
            body2,
            {
                "employeeId": 7154,
                "markedAt": "2026-12-08T09:15:00+05:30",
                "cam": "cam-01",
                "source": "edge",
            },
        )


if __name__ == "__main__":
    unittest.main()
