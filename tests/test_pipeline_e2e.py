"""End-to-end integration tests for headless CLI, FastAPI, enrollment, recognition, and resource costs."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import main as app_cli_main
from src.api import create_app
from src.config import AppConfig
from src.service import FaceService


def _find_two_face_images() -> tuple[Path, Path] | None:
    lfw_dir = Path.home() / "scikit_learn_data" / "lfw_home" / "lfw_funneled"
    if lfw_dir.exists():
        people = [
            p
            for p in sorted(lfw_dir.iterdir())
            if p.is_dir() and len(list(p.glob("*.jpg"))) >= 2
        ]
        if len(people) >= 2:
            return sorted(people[0].glob("*.jpg"))[0], sorted(people[1].glob("*.jpg"))[0]

    thumb_dir = Path(__file__).resolve().parent.parent / "data" / "thumbnails"
    thumbs = sorted(thumb_dir.glob("person_*.jpg"))
    if len(thumbs) >= 2:
        return thumbs[0], thumbs[1]
    return None


def _make_sample_face_video(
    img_path: Path, out_video: Path, seconds: float = 2.0, fps: float = 15.0
) -> None:
    im = cv2.imread(str(img_path))
    assert im is not None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, fps, (640, 480))
    for i in range(int(seconds * fps)):
        canvas = np.full((480, 640, 3), 80, dtype=np.uint8)
        x = 220 + int(15 * np.sin(i * 0.25))
        canvas[160 : 160 + 160, x : x + 160] = cv2.resize(im, (160, 160))
        writer.write(canvas)
    writer.release()


class _FakeVideoCapture:
    """In-memory mock cv2.VideoCapture backed by an image on a 640x480 canvas."""

    def __init__(self, img_path: Path | None, opened: bool = True) -> None:
        self._opened = opened
        self._idx = 0
        self._img = cv2.imread(str(img_path)) if img_path else None

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return 20.0
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        time.sleep(0.04)
        canvas = np.full((480, 640, 3), 80, dtype=np.uint8)
        if self._img is not None:
            x = 220 + int(12 * np.sin(self._idx * 0.3))
            canvas[160 : 160 + 160, x : x + 160] = cv2.resize(self._img, (160, 160))
        self._idx += 1
        return True, canvas

    def release(self) -> None:
        self._opened = False


class TestHeadlessPipelineAndAPI(unittest.TestCase):
    def _temp_config(self, tmp: Path) -> AppConfig:
        return AppConfig(
            data_dir=tmp / "data",
            db_path=tmp / "data" / "face_db.sqlite",
            embeddings_dir=tmp / "data" / "embeddings",
            thumbnails_dir=tmp / "data" / "thumbnails",
            enroll_min_samples=2,
            auth_record_seconds=1.0,
            webcam_enroll_seconds=1.2,
        )

    def test_video_enroll_camera_recognize_and_resource_costs(self) -> None:
        imgs = _find_two_face_images()
        if imgs is None:
            self.skipTest("No sample face images available for E2E test")
        p1_img, p2_img = imgs

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid1 = tmp / "p1_enroll.mp4"
            _make_sample_face_video(p1_img, vid1, seconds=2.0)

            cfg = self._temp_config(tmp)
            service = FaceService(cfg)

            # 1. Video enrollment + resource cost verification
            enroll_res = service.enroll_from_video("Alice", vid1)
            self.assertTrue(enroll_res.success, enroll_res.message)
            self.assertGreaterEqual(enroll_res.stored_samples, 2)
            self.assertIsNotNone(enroll_res.resource_cost)
            assert enroll_res.resource_cost is not None
            self.assertGreater(enroll_res.resource_cost.wall_seconds, 0.0)
            self.assertGreater(enroll_res.resource_cost.peak_ram_mb, 0.0)

            # 2. Camera recognition (known person) -> returns success + name + CPU/RAM cost
            rec_known = service.recognize_from_camera(
                duration_seconds=1.0,
                capture_factory=lambda _idx: _FakeVideoCapture(p1_img),
            )
            self.assertTrue(rec_known.success, rec_known.message)
            self.assertEqual(rec_known.name, "Alice")
            self.assertIn("Alice", rec_known.message)
            self.assertIsNotNone(rec_known.resource_cost)
            self.assertIsNotNone(rec_known.capture_cost)
            self.assertIsNotNone(rec_known.processing_cost)

            # 3. Camera recognition (unknown person) -> fails cleanly
            rec_unknown = service.recognize_from_camera(
                duration_seconds=1.0,
                capture_factory=lambda _idx: _FakeVideoCapture(p2_img),
            )
            self.assertFalse(rec_unknown.success)
            self.assertIsNone(rec_unknown.name)
            self.assertTrue(rec_unknown.faces_detected)

            # 4. Camera recognition (no face) -> fails cleanly
            rec_empty = service.recognize_from_camera(
                duration_seconds=0.8,
                capture_factory=lambda _idx: _FakeVideoCapture(None),
            )
            self.assertFalse(rec_empty.success)
            self.assertFalse(rec_empty.faces_detected)

            # 5. Camera enrollment -> opens, records, exits, enrolls
            cam_enroll = service.enroll_from_camera(
                "Bob",
                duration_seconds=1.2,
                capture_factory=lambda _idx: _FakeVideoCapture(p2_img),
            )
            self.assertTrue(cam_enroll.success, cam_enroll.message)
            self.assertIsNotNone(cam_enroll.capture_cost)
            self.assertIsNotNone(cam_enroll.processing_cost)
            self.assertIsNotNone(cam_enroll.resource_cost)

            # Recognize Bob via camera
            rec_bob = service.recognize_from_camera(
                duration_seconds=1.0,
                capture_factory=lambda _idx: _FakeVideoCapture(p2_img),
            )
            self.assertTrue(rec_bob.success, rec_bob.message)
            self.assertEqual(rec_bob.name, "Bob")

            # Delete clears gallery
            self.assertTrue(service.delete_identity("Alice"))
            self.assertTrue(service.delete_identity("Bob"))
            self.assertEqual(len(service.list_identities()), 0)

    def test_fastapi_endpoints(self) -> None:
        imgs = _find_two_face_images()
        if imgs is None:
            self.skipTest("No sample face images available for FastAPI E2E test")
        p1_img, p2_img = imgs

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid1 = tmp / "alice.mp4"
            _make_sample_face_video(p1_img, vid1, seconds=2.0)

            cfg = self._temp_config(tmp)
            app = create_app(config=cfg)
            client = TestClient(app)

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["enrolled_identities"], 0)

            # Enroll via uploaded video file
            with open(vid1, "rb") as f:
                r_vid = client.post(
                    "/enroll/video",
                    data={"name": "Alice", "mode": "replace"},
                    files={"video": ("alice.mp4", f, "video/mp4")},
                )
            self.assertEqual(r_vid.status_code, 200)
            body_vid = r_vid.json()
            self.assertTrue(body_vid["success"], body_vid)
            self.assertEqual(body_vid["name"], "Alice")
            self.assertIn("resource_cost", body_vid)
            self.assertGreater(body_vid["resource_cost"]["peak_ram_mb"], 0)

            # Enroll via camera (mocked VideoCapture inside src.camera)
            with patch(
                "src.camera.cv2.VideoCapture",
                side_effect=lambda _idx: _FakeVideoCapture(p2_img),
            ):
                r_cam = client.post(
                    "/enroll/camera",
                    json={"name": "Bob", "duration_seconds": 1.2, "camera_index": 0},
                )
            self.assertEqual(r_cam.status_code, 200)
            body_cam = r_cam.json()
            self.assertTrue(body_cam["success"], body_cam)
            self.assertEqual(body_cam["name"], "Bob")
            self.assertIsNotNone(body_cam["capture_cost"])
            self.assertIsNotNone(body_cam["processing_cost"])

            # Mandatory camera recognition endpoint
            with patch(
                "src.camera.cv2.VideoCapture",
                side_effect=lambda _idx: _FakeVideoCapture(p1_img),
            ):
                r_rec = client.post(
                    "/recognize",
                    json={"duration_seconds": 1.0, "camera_index": 0},
                )
            self.assertEqual(r_rec.status_code, 200)
            body_rec = r_rec.json()
            self.assertTrue(body_rec["success"], body_rec)
            self.assertEqual(body_rec["name"], "Alice")
            self.assertIn("Alice", body_rec["message"])
            self.assertIsNotNone(body_rec["resource_cost"])

            # List and delete
            r_list = client.get("/identities")
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(r_list.json()["count"], 2)

            r_del = client.delete("/identities/Alice")
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(client.delete("/identities/Alice").status_code, 404)

    def test_cli_list_and_camera_failure(self) -> None:
        rc = app_cli_main(["list"])
        self.assertEqual(rc, 0)

        # CLI recognize fails gracefully when camera cannot open
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid1 = tmp / "alice.mp4"
            imgs = _find_two_face_images()
            if imgs is not None:
                _make_sample_face_video(imgs[0], vid1, seconds=1.5)
                cfg = self._temp_config(tmp)
                with patch("app.AppConfig", return_value=cfg):
                    rc_vid = app_cli_main(
                        ["enroll-video", "--name", "CliUser", "--video", str(vid1), "--json"]
                    )
                    self.assertEqual(rc_vid, 0)
                    with patch(
                        "src.camera.cv2.VideoCapture",
                        side_effect=lambda _idx: _FakeVideoCapture(None, opened=False),
                    ):
                        rc_rec = app_cli_main(["recognize", "--duration", "1.0", "--json"])
                        self.assertEqual(rc_rec, 1)


if __name__ == "__main__":
    unittest.main()
