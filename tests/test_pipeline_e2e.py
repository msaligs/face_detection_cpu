"""End-to-end integration tests for CLI, video/webcam enrollment, pipeline, and PyQt6 GUI."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from app import main as app_cli_main
from src.config import AppConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.enrollment import FaceEnroller
from src.pipeline import FaceRecognitionPipeline
from src.recognizer import SFaceRecognizer


def _make_sample_face_video(img_path: Path, out_video: Path, seconds: float = 3.0) -> None:
    im = cv2.imread(str(img_path))
    assert im is not None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, 15.0, (640, 480))
    for i in range(int(seconds * 15)):
        canvas = np.full((480, 640, 3), 50, dtype=np.uint8)
        x = 200 + int(20 * np.sin(i * 0.2))
        canvas[115 : 115 + 250, x : x + 250] = cv2.resize(im, (250, 250))
        writer.write(canvas)
    writer.release()


class TestPipelineE2E(unittest.TestCase):
    def test_video_enroll_recognize_and_delete_e2e(self) -> None:
        lfw_dir = Path.home() / "scikit_learn_data" / "lfw_home" / "lfw_funneled"
        if not lfw_dir.exists():
            self.skipTest("LFW sample photos not present")

        # Pick 2 distinct people from LFW
        people = [p for p in sorted(lfw_dir.iterdir()) if p.is_dir() and len(list(p.glob("*.jpg"))) >= 4]
        if len(people) < 2:
            self.skipTest("Insufficient LFW people")

        p1_imgs = sorted(people[0].glob("*.jpg"))
        p2_imgs = sorted(people[1].glob("*.jpg"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid1 = tmp / "p1_enroll.mp4"
            vid1_test = tmp / "p1_test.mp4"
            vid2_unknown = tmp / "p2_unknown.mp4"
            _make_sample_face_video(p1_imgs[0], vid1, seconds=3.0)
            _make_sample_face_video(p1_imgs[1], vid1_test, seconds=1.5)
            _make_sample_face_video(p2_imgs[0], vid2_unknown, seconds=1.5)

            cfg = AppConfig(
                data_dir=tmp / "data",
                db_path=tmp / "data" / "face_db.sqlite",
                embeddings_dir=tmp / "data" / "embeddings",
                thumbnails_dir=tmp / "data" / "thumbnails",
                enroll_min_samples=2,
            )
            db = FaceDatabase(cfg)
            det = YuNetDetector(cfg.yunet_model_path, input_size=(640, 480), conf_threshold=cfg.det_conf_threshold)
            rec = SFaceRecognizer(cfg.sface_model_path)
            enroller = FaceEnroller(cfg, det, rec, db)

            res = enroller.enroll_from_video("Test Person", vid1)
            self.assertTrue(res.success, res.message)
            self.assertGreaterEqual(res.stored_samples, 2)

            pipeline = FaceRecognitionPipeline(cfg, db)
            # Known test video
            cap = cv2.VideoCapture(str(vid1_test))
            seen_known = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                out = pipeline.process_frame(frame, draw_overlay=True)
                if out.faces:
                    seen_known.append(out.faces[0].name)
            cap.release()
            self.assertIn("Test Person", seen_known)

            # Unknown test video
            pipeline.reset_tracking()
            cap = cv2.VideoCapture(str(vid2_unknown))
            seen_unknown = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                out = pipeline.process_frame(frame, draw_overlay=False)
                if out.faces:
                    seen_unknown.append(out.faces[0].name)
            cap.release()
            self.assertTrue(len(seen_unknown) > 0)
            self.assertTrue(all(n == "UNKNOWN" for n in seen_unknown))

            # Deletion clears gallery
            self.assertTrue(db.delete_identity("Test Person"))
            self.assertEqual(pipeline.reload_gallery(), 0)

    def test_gui_window_instantiation(self) -> None:
        from PyQt6.QtWidgets import QApplication
        from src.gui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = AppConfig(
                data_dir=tmp / "data",
                db_path=tmp / "data" / "face_db.sqlite",
                embeddings_dir=tmp / "data" / "embeddings",
                thumbnails_dir=tmp / "data" / "thumbnails",
            )
            win = MainWindow(config=cfg)
            self.assertEqual(win.tabs.count(), 4)
            win.slider_thresh.setValue(42)
            self.assertAlmostEqual(cfg.similarity_threshold, 0.42, places=2)
            win.close()

    def test_cli_list_empty(self) -> None:
        rc = app_cli_main(["list"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
