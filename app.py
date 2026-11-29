"""Entrypoint for the local CPU-only face recognition desktop GUI and CLI tools."""

from __future__ import annotations

import argparse
import sys

from src.config import AppConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.enrollment import FaceEnroller
from src.recognizer import SFaceRecognizer


def launch_gui(config: AppConfig) -> int:
    from PyQt6.QtWidgets import QApplication
    from src.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow(config=config)
    window.show()
    return app.exec()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local CPU-only Face Recognition Application (YuNet + SFace)"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="Launch the PyQt6 desktop GUI (default)")

    p_vid = sub.add_parser("enroll-video", help="Enroll an identity from a local video")
    p_vid.add_argument("--name", required=True, help="Person name")
    p_vid.add_argument("--video", required=True, help="Path to local video file")
    p_vid.add_argument("--mode", choices=["replace", "append"], default="replace")

    p_wc = sub.add_parser("enroll-webcam", help="Enroll an identity from webcam")
    p_wc.add_argument("--name", required=True, help="Person name")
    p_wc.add_argument("--duration", type=float, default=8.0, help="Capture seconds (5-10)")
    p_wc.add_argument("--camera", type=int, default=0, help="Webcam index")
    p_wc.add_argument("--mode", choices=["replace", "append"], default="replace")

    sub.add_parser("list", help="List enrolled identities")

    p_del = sub.add_parser("delete", help="Delete an enrolled identity by name")
    p_del.add_argument("--name", required=True, help="Person name to delete")

    args = parser.parse_args(argv)
    config = AppConfig()

    if args.command in (None, "gui"):
        return launch_gui(config)

    db = FaceDatabase(config)

    if args.command == "list":
        records = db.list_identities()
        if not records:
            print("No identities enrolled.")
        for rec in records:
            print(
                f"[{rec.id}] {rec.display_name} | samples={rec.sample_count} "
                f"| quality={rec.avg_quality:.2f} | source={rec.source_type}"
            )
        return 0

    if args.command == "delete":
        ok = db.delete_identity(args.name)
        print(f"Deleted '{args.name}'" if ok else f"Identity '{args.name}' not found.")
        return 0 if ok else 1

    detector = YuNetDetector(
        model_path=config.yunet_model_path,
        input_size=(config.frame_width, config.frame_height),
        conf_threshold=config.det_conf_threshold,
        nms_threshold=config.det_nms_threshold,
        top_k=config.det_top_k,
        input_scale=config.det_input_scale,
    )
    recognizer = SFaceRecognizer(model_path=config.sface_model_path)
    enroller = FaceEnroller(config, detector, recognizer, db)

    if args.command == "enroll-video":
        res = enroller.enroll_from_video(args.name, args.video, mode=args.mode)
        print(res.message)
        return 0 if res.success else 1

    if args.command == "enroll-webcam":
        res = enroller.enroll_from_webcam(
            args.name,
            duration_seconds=args.duration,
            camera_index=args.camera,
            mode=args.mode,
        )
        print(res.message)
        return 0 if res.success else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
