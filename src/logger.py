"""Rotating file logger setup for application state and face recognition pipelines."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os


# =============== LOGGER SETUP ============================
def create_logger(name, log_file, level=logging.INFO, formatter=None):
    """Utility to create a logger with a RotatingFileHandler"""
    log = logging.getLogger(name)
    log.setLevel(level)
    log.propagate = False  # Prevents log messages from being passed to the root logger

    if not log.handlers:  # Avoid duplicate handlers on multiple init
        handler = RotatingFileHandler(
            log_file, mode="a", maxBytes=10 * 1024 * 1024, backupCount=10
        )
        handler.setLevel(level)
        handler.setFormatter(
            formatter or logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )
        log.addHandler(handler)

    return log


def init_loggers():
    """Initialize separate loggers for application lifecycle and face detection/recognition."""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    info_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    info_logger = create_logger(
        "info_logger",
        f"{log_dir}/event_pp.log",
        level=logging.INFO,
        formatter=info_formatter,
    )

    face_logger = create_logger(
        "face_logger",
        f"{log_dir}/face_recognition.log",
        level=logging.INFO,
        formatter=info_formatter,
    )

    return {"info": info_logger, "face": face_logger}


logger = init_loggers()
