"""Unit and FastAPI endpoint tests for GET /health, POST /enroll/video, and CORS."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from src.attendance import AttendanceSystem
from src.config import AppConfig, EnrollmentConfig, PathsConfig, ScheduleConfig, ServerConfig
from src.database import FaceDatabase
from src.detector import DetectedFace
from src.enroller import VideoEnroller
from src.quality import assess_face_quality
from src.recognizer import BaseFaceRecognizer
from src.web_api import create_app


def _sharp_frame(w: int = 320, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            img[y : y + 8, x : x + 8] = 200 if ((x // 8) + (y // 8)) % 2 == 0 else 60
    return img


def _make_det(
    x: float = 100.0,
    y: float = 70.0,
    w: float = 90.0,
    h: float = 90.0,
    score: float = 0.92,
) -> DetectedFace:
    bbox = np.array([x, y, w, h], dtype=np.float32)
    lm = np.array(
        [
            [x + 0.30 * w, y + 0.35 * h],
            [x + 0.70 * w, y + 0.35 * h],
            [x + 0.50 * w, y + 0.55 * h],
            [x + 0.35 * w, y + 0.75 * h],
            [x + 0.65 * w, y + 0.75 * h],
        ],
        dtype=np.float32,
    )
    raw = np.zeros((15,), dtype=np.float32)
    raw[0:4] = bbox
    raw[4:14] = lm.reshape(-1)
    raw[14] = score
    return DetectedFace(bbox=bbox, landmarks=lm, score=score, raw_row=raw)


class _StubDetector:
    def __init__(self, detections: list[DetectedFace] | None = None) -> None:
        self.detections = [_make_det()] if detections is None else detections

    def detect(self, _frame: np.ndarray) -> list[DetectedFace]:
        return list(self.detections)


class _DiverseStubRecognizer(BaseFaceRecognizer):
    architecture_name = "stub"
    embedding_dim = 128

    def __init__(self) -> None:
        self._idx = 0

    def align_crop(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray:
        return np.full((112, 112, 3), 128, dtype=np.uint8)

    def extract_embedding_from_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        emb = np.zeros((128,), dtype=np.float32)
        emb[self._idx % 10] = 1.0
        self._idx += 1
        return emb


def _write_temp_mp4(path: Path, frames: int = 12, fps: float = 4.0) -> None:
    frame = _sharp_frame(320, 240)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    assert writer.isOpened(), "Failed to open VideoWriter for test"
    try:
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()


class TestWebAPIAndEnrollment(unittest.TestCase):
    def test_enrollment_quality_checks_size_and_blur(self) -> None:
        cfg = EnrollmentConfig(min_face_size=48, min_sharpness=25.0)
        sharp = _sharp_frame()
        blurry = np.full((240, 320, 3), 128, dtype=np.uint8)
        self.assertTrue(assess_face_quality(sharp, _make_det(), cfg).acceptable)
        self.assertFalse(assess_face_quality(blurry, _make_det(), cfg).acceptable)
        self.assertFalse(assess_face_quality(sharp, _make_det(w=30, h=30), cfg).acceptable)

    def test_health_enroll_video_errors_and_user_id_taken(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = AppConfig(
                paths=PathsConfig(data_dir=tmp_dir),
                schedule=ScheduleConfig(enabled=False),
                server=ServerConfig(
                    enabled=True,
                    allowed_origins=["https://platform.rastaa.ai", "https://admin.rastaa.ai"],
                    enrollment=EnrollmentConfig(target_fps=4.0, min_samples=3, max_samples=10),
                ),
            )
            db = FaceDatabase(cfg)
            det = _StubDetector()
            rec = _DiverseStubRecognizer()
            att_sys = AttendanceSystem(
                config=cfg,
                database=db,
                detector=det,  # type: ignore[arg-type]
                recognizer=rec,
            )
            enroller = VideoEnroller(
                config=cfg,
                database=db,
                detector=det,  # type: ignore[arg-type]
                recognizer=rec,
            )
            app = create_app(
                config=cfg,
                database=db,
                enroller=enroller,
                attendance_system=att_sys,
                start_attendance=False,
            )
            client = TestClient(app)

            # 1. GET /health always works
            h1 = client.get("/health")
            self.assertEqual(h1.status_code, 200)
            self.assertEqual(h1.json()["enrolled_users"], 0)

            # 2. Disallowed domain -> 403 ORIGIN_NOT_ALLOWED
            blocked = client.post(
                "/enroll/video",
                headers={"Origin": "https://unauthorized.example.com"},
                data={
                    "userId": "6990",
                    "hubId": "4979",
                    "fullName": "Abhinav",
                    "email": "a@example.com",
                    "phone": "8142702373",
                },
            )
            self.assertEqual(blocked.status_code, 403)
            self.assertEqual(blocked.json()["code"], "ORIGIN_NOT_ALLOWED")

            # 3. MISSING_VIDEO
            no_vid = client.post(
                "/enroll/video",
                headers={"Origin": "https://platform.rastaa.ai"},
                data={
                    "userId": "6990",
                    "hubId": "4979",
                    "fullName": "Abhinav",
                    "email": "a@example.com",
                    "phone": "8142702373",
                },
            )
            self.assertEqual(no_vid.status_code, 400)
            self.assertEqual(no_vid.json()["code"], "MISSING_VIDEO")

            # 4. EMPTY_UPLOAD
            empty_vid = client.post(
                "/enroll/video",
                headers={"Origin": "https://platform.rastaa.ai"},
                data={
                    "userId": "6990",
                    "hubId": "4979",
                    "fullName": "Abhinav",
                    "email": "a@example.com",
                    "phone": "8142702373",
                },
                files={"video": ("empty.mp4", b"", "video/mp4")},
            )
            self.assertEqual(empty_vid.status_code, 400)
            self.assertEqual(empty_vid.json()["code"], "EMPTY_UPLOAD")

            # 5. INVALID_VIDEO
            bad_vid = client.post(
                "/enroll/video",
                headers={"Origin": "https://platform.rastaa.ai"},
                data={
                    "userId": "6990",
                    "hubId": "4979",
                    "fullName": "Abhinav",
                    "email": "a@example.com",
                    "phone": "8142702373",
                },
                files={"video": ("corrupt.mp4", b"not-a-real-video", "video/mp4")},
            )
            self.assertEqual(bad_vid.status_code, 422)
            self.assertEqual(bad_vid.json()["code"], "INVALID_VIDEO")

            # 6. Upload valid video -> exact response contract & reloads live gallery
            vid_path = tmp_dir / "enroll.mp4"
            _write_temp_mp4(vid_path, frames=10, fps=4.0)
            with vid_path.open("rb") as fh:
                resp = client.post(
                    "/enroll/video",
                    headers={"Origin": "https://platform.rastaa.ai"},
                    data={
                        "userId": "6990",
                        "hubId": "4979",
                        "fullName": "LK Bellandur Supervisor 2",
                        "email": "tech+livekit-ds-sup4@rastaa.ai",
                        "phone": "8142702373",
                    },
                    files={"video": ("enroll.mp4", fh, "video/mp4")},
                )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(
                set(body.keys()),
                {"success", "identity_id", "userId", "fullName", "email", "sample_count"},
            )
            self.assertTrue(body["success"])
            self.assertEqual(body["identity_id"], 1)
            self.assertEqual(body["userId"], 6990)
            self.assertEqual(body["fullName"], "LK Bellandur Supervisor 2")
            self.assertEqual(body["email"], "tech+livekit-ds-sup4@rastaa.ai")
            self.assertGreaterEqual(body["sample_count"], 3)
            self.assertTrue((tmp_dir / "embeddings" / "user_1.npy").exists())
            self.assertEqual(att_sys.matcher.identity_count, 1)

            # 7. Duplicate userId without mode=replace/append -> 409 USER_ID_TAKEN
            with vid_path.open("rb") as fh:
                dup = client.post(
                    "/enroll/video",
                    headers={"Origin": "https://platform.rastaa.ai"},
                    data={
                        "userId": "6990",
                        "hubId": "4979",
                        "fullName": "Another Person",
                        "email": "other@rastaa.ai",
                        "phone": "8142702373",
                    },
                    files={"video": ("enroll.mp4", fh, "video/mp4")},
                )
            self.assertEqual(dup.status_code, 409)
            self.assertFalse(dup.json()["success"])
            self.assertEqual(dup.json()["code"], "USER_ID_TAKEN")

            # 8. Explicit mode=replace updates the existing identity
            with vid_path.open("rb") as fh:
                rep = client.post(
                    "/enroll/video",
                    headers={"Origin": "https://platform.rastaa.ai"},
                    data={
                        "userId": "6990",
                        "hubId": "4979",
                        "fullName": "Updated Supervisor",
                        "email": "tech+livekit-ds-sup4@rastaa.ai",
                        "phone": "8142702373",
                        "mode": "replace",
                    },
                    files={"video": ("enroll.mp4", fh, "video/mp4")},
                )
            self.assertEqual(rep.status_code, 200)
            self.assertEqual(rep.json()["identity_id"], 1)
            self.assertEqual(rep.json()["fullName"], "Updated Supervisor")

            # 9. INSUFFICIENT_SAMPLES when detector yields no faces
            det.detections = []
            with vid_path.open("rb") as fh:
                insuff = client.post(
                    "/enroll/video",
                    headers={"Origin": "https://platform.rastaa.ai"},
                    data={
                        "userId": "7777",
                        "hubId": "4979",
                        "fullName": "No Face",
                        "email": "noface@rastaa.ai",
                        "phone": "8142702373",
                    },
                    files={"video": ("enroll.mp4", fh, "video/mp4")},
                )
            self.assertEqual(insuff.status_code, 422)
            self.assertEqual(insuff.json()["code"], "INSUFFICIENT_SAMPLES")

    def test_require_origin_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                paths=PathsConfig(data_dir=Path(tmp)),
                server=ServerConfig(
                    enabled=True,
                    allowed_origins=["https://platform.rastaa.ai"],
                    require_origin=True,
                ),
            )
            db = FaceDatabase(cfg)
            enroller = VideoEnroller(
                config=cfg,
                database=db,
                detector=_StubDetector(),  # type: ignore[arg-type]
                recognizer=_DiverseStubRecognizer(),
            )
            app = create_app(config=cfg, database=db, enroller=enroller, start_attendance=False)
            client = TestClient(app)

            self.assertEqual(client.get("/health").status_code, 200)
            no_origin = client.post("/enroll/video", data={"fullName": "Bob"})
            self.assertEqual(no_origin.status_code, 403)
            self.assertEqual(no_origin.json()["code"], "ORIGIN_REQUIRED")

    def test_cors_headers_for_exact_wildcard_and_bare_domains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                paths=PathsConfig(data_dir=Path(tmp)),
                server=ServerConfig(
                    enabled=True,
                    allowed_origins=["https://*.rastaa.ai", "custom.example.com"],
                    require_origin=False,
                ),
            )
            db = FaceDatabase(cfg)
            enroller = VideoEnroller(
                config=cfg,
                database=db,
                detector=_StubDetector(),  # type: ignore[arg-type]
                recognizer=_DiverseStubRecognizer(),
            )
            app = create_app(config=cfg, database=db, enroller=enroller, start_attendance=False)
            client = TestClient(app)

            h_ok = client.get("/health", headers={"Origin": "https://sidsfarm.rastaa.ai"})
            self.assertEqual(h_ok.status_code, 200)
            self.assertEqual(
                h_ok.headers.get("access-control-allow-origin"),
                "https://sidsfarm.rastaa.ai",
            )

            preflight = client.options(
                "/enroll/video",
                headers={
                    "Origin": "https://sidsfarm.rastaa.ai",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Private-Network": "true",
                },
            )
            self.assertEqual(preflight.status_code, 200)
            self.assertEqual(
                preflight.headers.get("access-control-allow-origin"),
                "https://sidsfarm.rastaa.ai",
            )
            self.assertEqual(
                preflight.headers.get("access-control-allow-private-network"),
                "true",
            )

            h_bare = client.get("/health", headers={"Origin": "https://custom.example.com"})
            self.assertEqual(h_bare.status_code, 200)
            self.assertEqual(
                h_bare.headers.get("access-control-allow-origin"),
                "https://custom.example.com",
            )

            h_bad = client.get("/health", headers={"Origin": "https://evil.com"})
            self.assertEqual(h_bad.status_code, 200)
            self.assertIsNone(h_bad.headers.get("access-control-allow-origin"))
            p_bad = client.post(
                "/enroll/video",
                headers={"Origin": "https://evil.com"},
                data={"fullName": "Evil"},
            )
            self.assertEqual(p_bad.status_code, 403)
            self.assertEqual(p_bad.json()["code"], "ORIGIN_NOT_ALLOWED")

    def test_server_config_loads_from_yaml(self) -> None:
        root = Path(__file__).resolve().parent.parent
        cfg = AppConfig.from_yaml(root / "config.yaml")
        self.assertTrue(cfg.server.enabled)
        self.assertEqual(cfg.server.port, 8000)
        self.assertGreaterEqual(len(cfg.server.allowed_origins), 1)


if __name__ == "__main__":
    unittest.main()
