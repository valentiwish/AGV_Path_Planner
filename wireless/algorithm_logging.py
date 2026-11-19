"""Dedicated algorithm event log that is also mirrored to the console."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


_LOGGER_NAME = "agv_path_planner.algorithm"


def _logger() -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if getattr(logger, "_algorithm_configured", False):
        return logger

    level = getattr(logging, os.getenv("ALGORITHM_LOG_LEVEL", "INFO").upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    configured_path = os.getenv("ALGORITHM_LOG_FILE", "").strip()
    default_path = Path(__file__).resolve().parent / "logs" / "algorithm.log"
    path = Path(configured_path).expanduser() if configured_path else default_path
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        path,
        maxBytes=int(os.getenv("ALGORITHM_LOG_MAX_BYTES", "10485760")),
        backupCount=int(os.getenv("ALGORITHM_LOG_BACKUP_COUNT", "5")),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    setattr(logger, "_algorithm_configured", True)
    return logger


def algorithm_log(message: str, *, level: int = logging.INFO) -> None:
    """Write one algorithm event to both console and the dedicated log file."""
    _logger().log(level, str(message))


def algorithm_log_path() -> Path:
    configured_path = os.getenv("ALGORITHM_LOG_FILE", "").strip()
    if configured_path:
        return Path(configured_path).expanduser()
    return Path(__file__).resolve().parent / "logs" / "algorithm.log"
