from __future__ import annotations
import base64
import contextlib
import contextvars
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, List, Optional, Tuple


_LOGGER_NAME = "rds.path_planner.interface"
_DELTA_LOGGER_NAME = "rds.path_planner.realtime_delta"
_ACTIVE_REQUEST_LOGGER_NAME = "rds.path_planner.active_requests"
_REALTIME_SNAPSHOT_LOGGER_NAME = "rds.path_planner.realtime_snapshots"
_REQUEST_ID_LOCK = threading.Lock()
_REQUEST_ID_SECOND = ""
_REQUEST_ID_SEQUENCE = 0


def _log_path(env_name: str, default_name: str) -> Path:
    """<env override> when set, else <repo>/logs/<default_name>."""
    configured = os.getenv(env_name, "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parent.parent / "logs" / default_name


def _channel_logger(logger_name: str, env_name: str, default_name: str) -> logging.Logger:
    """One console + rotating-file channel per log category."""
    logger = logging.getLogger(logger_name)
    if getattr(logger, "_rds_configured", False):
        return logger

    logger.setLevel(getattr(logging, os.getenv("RDS_LOG_LEVEL", "INFO").upper(), logging.INFO))
    logger.propagate = False
    formatter = logging.Formatter("%(message)s")

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    path = _log_path(env_name, default_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        path,
        maxBytes=int(os.getenv("RDS_LOG_MAX_BYTES", "10485760")),
        backupCount=int(os.getenv("RDS_LOG_BACKUP_COUNT", "5")),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    setattr(logger, "_rds_configured", True)
    return logger


def _logger() -> logging.Logger:
    """Per-request interface trace (logs/interface.log)."""
    return _channel_logger(_LOGGER_NAME, "RDS_LOG_FILE", "interface.log")


def _delta_logger() -> logging.Logger:
    """Realtime push change log (logs/realtime_delta.log)."""
    return _channel_logger(_DELTA_LOGGER_NAME, "RDS_DELTA_LOG_FILE", "realtime_delta.log")


class _PayloadHandler(RotatingFileHandler):
    def handleError(self, record):
        # The entry point catches this and records the write failure in the
        # interface trace. A silent drop would make a partial log look complete.
        raise


def _payload_logger(logger_name: str, env_name: str, default_name: str) -> logging.Logger:
    """File-only channel for complete inbound request bodies."""
    logger = logging.getLogger(logger_name)
    if getattr(logger, "_rds_payload_configured", False):
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    path = _log_path(env_name, default_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = _PayloadHandler(
        path,
        maxBytes=int(os.getenv("RDS_PAYLOAD_LOG_MAX_BYTES", "52428800")),
        backupCount=int(os.getenv("RDS_PAYLOAD_LOG_BACKUP_COUNT", "20")),
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    setattr(logger, "_rds_payload_configured", True)
    return logger


def _log_request_body(logger: logging.Logger, raw_body: bytes, *, request_id: str,
                      received_at: float, client_ip: str, content_type: str) -> None:
    record = {
        "received_at": datetime.fromtimestamp(received_at).astimezone().isoformat(timespec="milliseconds"),
        "request_id": request_id,
        "client_ip": client_ip,
        "content_type": content_type,
        "body_bytes": len(raw_body),
    }
    try:
        record["body"] = raw_body.decode("utf-8")
    except UnicodeDecodeError:
        record["body_base64"] = base64.b64encode(raw_body).decode("ascii")
    logger.info(json.dumps(record, ensure_ascii=False, separators=(",", ":")))


def active_request_body_log(raw_body: bytes, *, request_id: str, received_at: float,
                            client_ip: str, content_type: str) -> None:
    _log_request_body(
        _payload_logger(_ACTIVE_REQUEST_LOGGER_NAME, "RDS_ACTIVE_REQUEST_LOG_FILE", "active_requests.log"),
        raw_body, request_id=request_id, received_at=received_at,
        client_ip=client_ip, content_type=content_type,
    )


def realtime_snapshot_body_log(raw_body: bytes, *, request_id: str, received_at: float,
                               client_ip: str, content_type: str) -> None:
    _log_request_body(
        _payload_logger(_REALTIME_SNAPSHOT_LOGGER_NAME, "RDS_REALTIME_SNAPSHOT_LOG_FILE", "realtime_snapshots.log"),
        raw_body, request_id=request_id, received_at=received_at,
        client_ip=client_ip, content_type=content_type,
    )


def interface_log(message: str, *, level: int = logging.INFO) -> None:
    """Write one interface event to both console and the interface log file."""
    _logger().log(level, str(message))


def delta_log(message: str, *, level: int = logging.INFO) -> None:
    """Write one realtime-push change block to the dedicated delta log file."""
    _delta_logger().log(level, str(message))


def interface_log_path() -> Path:
    return _log_path("RDS_LOG_FILE", "interface.log")


def delta_log_path() -> Path:
    return _log_path("RDS_DELTA_LOG_FILE", "realtime_delta.log")


def new_request_id(now: float | None = None) -> str:
    """Return YYYYMMDDHHMMSS + a process-local three-digit sequence."""
    global _REQUEST_ID_SECOND, _REQUEST_ID_SEQUENCE
    stamp = time.strftime("%Y%m%d%H%M%S", time.localtime(now or time.time()))
    with _REQUEST_ID_LOCK:
        if stamp != _REQUEST_ID_SECOND:
            _REQUEST_ID_SECOND = stamp
            _REQUEST_ID_SEQUENCE = 0
        _REQUEST_ID_SEQUENCE += 1
        return f"{stamp}{_REQUEST_ID_SEQUENCE:03d}"


def _display(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).replace("\r", " ").replace("\n", " ")


@dataclass
class RequestTrace:
    """One interface call session: inbound request plus its whole chain.

    Covers the four contract interfaces (2.3.2 / 2.3.3 inbound, 2.3.4 / 2.3.5
    outbound) and the three success gates: conversion-in, algorithm,
    conversion-out.  Outbound calls made while handling this session append to
    the same timeline through ``trace_step`` (see ``bind_trace``).
    """

    interface: str
    request_id: str
    received_at: float
    label: str = ""
    client_ip: str = ""
    request_summary: str = ""
    result: str = ""
    timeline: List[Tuple[float, str, Optional[bool], List[Tuple[str, Any]]]] = field(
        default_factory=list
    )

    started_tick: float = field(default_factory=time.perf_counter, init=False, repr=False, compare=False)
    _previous_tick: Optional[float] = field(default=None, init=False, repr=False, compare=False)

    def mark(self, message: str, *, ok: Optional[bool] = None, **values: Any) -> None:
        """Append one step; ``ok`` renders as ✓ / ✗ / ·."""
        if self.interface == "active":
            now = time.perf_counter()
            previous = self.started_tick if self._previous_tick is None else self._previous_tick
            values["step_ms"] = round((now - previous) * 1000, 3)
            values["request_ms"] = round((now - self.started_tick) * 1000, 3)
            self._previous_tick = now
        self.timeline.append((time.time(), str(message), ok, list(values.items())))

    def set_request_summary(self, text: str) -> None:
        self.request_summary = str(text)

    def set_result(self, text: str) -> None:
        self.result = str(text)

    def emit(self, *, level: int = logging.INFO) -> None:
        lines = [
            datetime.fromtimestamp(self.received_at).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "",
            f"[REQUEST] {self.label or self.interface}",
            f"request_id = {self.request_id}",
        ]
        if self.client_ip:
            lines.append(f"client_ip = {self.client_ip}")
        if self.request_summary:
            lines.append(f"received = {self.request_summary}")
        lines.append("")
        lines.append("[TIMELINE]")
        for occurred_at, message, ok, values in sorted(
            self.timeline, key=lambda item: item[0]
        ):
            clock = datetime.fromtimestamp(occurred_at).strftime("%H:%M:%S.%f")[:-3]
            icon = "✓" if ok is True else ("✗" if ok is False else "·")
            details = " ".join(f"{key}={_display(value)}" for key, value in values)
            lines.append(f"{clock} {icon} {message}" + (f" | {details}" if details else ""))
        if self.result:
            lines.append(f"[RESULT] {self.result}")
        _logger().log(level, "\n".join(lines))


_CURRENT_TRACE: "contextvars.ContextVar[Optional[RequestTrace]]" = contextvars.ContextVar(
    "rds_request_trace", default=None
)


@contextlib.contextmanager
def bind_trace(trace: Optional[RequestTrace]):
    """Bind a trace so nested algorithm/outbound code appends to it."""
    token = _CURRENT_TRACE.set(trace)
    try:
        yield trace
    finally:
        _CURRENT_TRACE.reset(token)


def current_trace() -> Optional[RequestTrace]:
    return _CURRENT_TRACE.get()


def trace_step(message: str, *, ok: Optional[bool] = None, **values: Any) -> None:
    """Append one step to the bound trace; silently no-op when unbound."""
    trace = _CURRENT_TRACE.get()
    if trace is None:
        return
    try:
        trace.mark(message, ok=ok, **values)
    except Exception:
        pass


def trace_summary(
    inbound: str,
    ok: bool,
    *,
    http: Optional[int] = None,
    duration_ms: Optional[int] = None,
    detail: str = "",
) -> str:
    """One grep-friendly result line shared by all four interfaces."""
    parts = [f"{inbound} {'✓' if ok else '✗'}"]
    if http is not None:
        parts.append(f"http={http}")
    if duration_ms is not None:
        parts.append(f"duration_ms={duration_ms}")
    if detail:
        parts.append(detail)
    return " | ".join(parts)


def steps_summary(steps: List[Tuple[float, str, Optional[bool], List[Tuple[str, Any]]]]) -> str:
    """成功/失败计数汇总，便于快速判断本次会话是否正常。"""
    ok_count = sum(1 for _, _, ok, _ in steps if ok is True)
    fail_count = sum(1 for _, _, ok, _ in steps if ok is False)
    return f"steps={ok_count}✓/{fail_count}✗"
