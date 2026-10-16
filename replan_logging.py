"""Algorithm-side replan process log, split by trigger source.

- ``logs/replan_active.log``   : replan triggered by an active-planning request (ITER loop)
- ``logs/replan_realtime.log`` : replan triggered by a realtime snapshot push

Each trigger keeps the *complete* replan process (conflicts, node/time windows,
involved AGVs, initial paths, per-iteration strategies, final paths).  Kept
separate from the operational run log and the algorithm decision summary.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


_ACTIVE_LOGGER_NAME = "agv_path_planner.replan_active"
_REALTIME_LOGGER_NAME = "agv_path_planner.replan_realtime"


def _log_path(env_name: str, default_name: str) -> Path:
    """<env override> when set, else <repo>/logs/<default_name>."""
    configured = os.getenv(env_name, "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parent / "logs" / default_name


def _channel_logger(logger_name: str, env_name: str, default_name: str) -> logging.Logger:
    """Console + rotating-file channel for one replan trigger source."""
    logger = logging.getLogger(logger_name)
    if getattr(logger, "_replan_configured", False):
        return logger

    level = (
        os.getenv("REPLAN_LOG_LEVEL", "").strip()
        or os.getenv("ALGORITHM_LOG_LEVEL", "INFO").strip()
        or "INFO"
    )
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    formatter = logging.Formatter("%(message)s")

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    path = _log_path(env_name, default_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        path,
        maxBytes=int(
            os.getenv("REPLAN_LOG_MAX_BYTES", "")
            or os.getenv("ALGORITHM_LOG_MAX_BYTES", "10485760")
        ),
        backupCount=int(
            os.getenv("REPLAN_LOG_BACKUP_COUNT", "")
            or os.getenv("ALGORITHM_LOG_BACKUP_COUNT", "5")
        ),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    setattr(logger, "_replan_configured", True)
    return logger


def replan_active_log(message: str, *, level: int = logging.INFO) -> None:
    """Active-planning replan process (logs/replan_active.log)."""
    _channel_logger(
        _ACTIVE_LOGGER_NAME, "REPLAN_ACTIVE_LOG_FILE", "replan_active.log"
    ).log(level, str(message))


def replan_realtime_log(message: str, *, level: int = logging.INFO) -> None:
    """Realtime-triggered replan process (logs/replan_realtime.log)."""
    _channel_logger(
        _REALTIME_LOGGER_NAME, "REPLAN_REALTIME_LOG_FILE", "replan_realtime.log"
    ).log(level, str(message))


def replan_active_log_path() -> Path:
    return _log_path("REPLAN_ACTIVE_LOG_FILE", "replan_active.log")


def replan_realtime_log_path() -> Path:
    return _log_path("REPLAN_REALTIME_LOG_FILE", "replan_realtime.log")


# Backwards-compatible alias: the original single replan log covered the
# realtime trigger, which now lives in logs/replan_realtime.log.
def replan_log(message: str, *, level: int = logging.INFO) -> None:
    replan_realtime_log(message, level=level)


def replan_log_path() -> Path:
    return replan_realtime_log_path()
