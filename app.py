"""Single entrypoint initializing config, DB, models, attendance, and FastAPI server."""

from __future__ import annotations

from pathlib import Path

from src.attendance import AttendanceSystem
from src.config import AppConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.enroller import VideoEnroller
from src.logger import logger
from src.recognizer import create_recognizer


app_log = logger["info"]


def main() -> int:
    config_path = Path(__file__).resolve().parent / "config.yaml"
    config = AppConfig.from_yaml(config_path)
    config.apply_opencv_threading()

    database = FaceDatabase(config)
    detector = YuNetDetector(
        model_path=config.paths.yunet_model,
        input_size=(640, 480),
        conf_threshold=config.detection.conf_threshold,
        nms_threshold=config.detection.nms_threshold,
        top_k=config.detection.top_k,
        input_scale=config.detection.input_scale,
    )
    recognizer = create_recognizer(
        architecture=config.recognition.architecture,
        model_path=config.paths.sface_model,
        embedding_dim=config.recognition.embedding_dim,
    )

    attendance_system = AttendanceSystem(
        config=config,
        database=database,
        detector=detector,
        recognizer=recognizer,
    )

    if config.server.enabled:
        import uvicorn
        from src.web_api import create_app

        enroller = VideoEnroller(
            config=config,
            database=database,
            detector=detector,
            recognizer=recognizer,
        )
        app = create_app(
            config=config,
            database=database,
            enroller=enroller,
            attendance_system=attendance_system,
            start_attendance=True,
        )
        app_log.info("[APP] Starting uvicorn server on %s:%s", config.server.host, config.server.port)
        uvicorn.run(
            app,
            host=config.server.host,
            port=int(config.server.port),
            log_level="warning",
        )
        return 0

    attendance_system.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
