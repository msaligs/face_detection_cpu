"""Rotating file logger setup for info, face recognition, debug, and error streams."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"


def create_logger(
    name: str,
    log_file: str | Path,
    level: int = logging.INFO,
    formatter: logging.Formatter | None = None,
) -> logging.Logger:
    """Create a named logger backed by a RotatingFileHandler."""
    log = logging.getLogger(name)
    log.setLevel(level)
    log.propagate = False

    if not log.handlers:
        handler = RotatingFileHandler(
            str(log_file), mode="a", maxBytes=10 * 1024 * 1024, backupCount=10, encoding="utf-8"
        )
        handler.setLevel(level)
        handler.setFormatter(formatter or logging.Formatter(_LOG_FORMAT))
        log.addHandler(handler)

    return log


def init_loggers() -> dict[str, logging.Logger]:
    """Initialize separate rotating log files for app info, face events, debug, and errors."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_LOG_FORMAT)

    info_logger = create_logger("info_logger", LOG_DIR / "event_pp.log", logging.INFO, formatter)
    face_logger = create_logger("face_logger", LOG_DIR / "face_recognition.log", logging.INFO, formatter)
    debug_logger = create_logger("debug_logger", LOG_DIR / "debug.log", logging.DEBUG, formatter)
    error_logger = create_logger("error_logger", LOG_DIR / "error.log", logging.ERROR, formatter)

    # Mirror any .error() / .exception() calls made on info/face/debug loggers into error.log too.
    error_handler = error_logger.handlers[0]
    for target in (info_logger, face_logger, debug_logger):
        if error_handler not in target.handlers:
            target.addHandler(error_handler)

    return {
        "info": info_logger,
        "face": face_logger,
        "debug": debug_logger,
        "error": error_logger,
    }


logger = init_loggers()
