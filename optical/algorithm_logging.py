"""Dedicated algorithm event log that is also mirrored to the console."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from planner_runtime import algorithm_logger


_DEFAULT_PATH = Path(__file__).resolve().parent / "logs" / "algorithm.log"


def _logger() -> logging.Logger:
    return algorithm_logger(_DEFAULT_PATH)


def algorithm_log(message: str, *, level: int = logging.INFO, stage_parts=None) -> None:
    """Write one algorithm event to both console and the dedicated log file."""
    _logger().log(level, str(message), extra={"stage_parts": stage_parts} if stage_parts else None)


def algorithm_log_path() -> Path:
    configured_path = os.getenv("ALGORITHM_LOG_FILE", "").strip()
    if configured_path:
        return Path(configured_path).expanduser()
    return _DEFAULT_PATH
