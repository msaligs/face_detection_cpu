"""Simple entrypoint for automated RTSP / webcam face recognition attendance."""

from __future__ import annotations

from pathlib import Path

from src.attendance import AttendanceSystem
from src.config import AppConfig


def main() -> int:
    config_path = Path(__file__).resolve().parent / "config.yaml"
    config = AppConfig.from_yaml(config_path)
    system = AttendanceSystem(config)

    if config.server.enabled:
        import uvicorn
        from src.web_api import create_app

        app = create_app(config=config, attendance_system=system, start_attendance=True)
        uvicorn.run(
            app,
            host=config.server.host,
            port=int(config.server.port),
            log_level="warning",
        )
        return 0

    system.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
