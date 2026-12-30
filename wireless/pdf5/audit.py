"""WiFi interface events. Logging must never alter a planning response."""
from datetime import datetime
import json
import logging
import time
import traceback

from rds_planner import __version__ as SDK_VERSION
from wireless.rds_http_interface_package.interface_logging import (
    interface_log, realtime_snapshot_body_log,
)

log = logging.getLogger(__name__)


def event(stage, task_id=None, *, error=None, **values):
    try:
        if task_id:
            values["taskId"] = task_id
        if error is not None:
            values["error"] = str(error)
            if isinstance(error, Exception):
                values["exception"] = type(error).__name__
                frames = traceback.extract_tb(error.__traceback__)
                if frames:
                    frame = frames[-1]
                    values["location"] = f"{frame.filename}:{frame.lineno} ({frame.name})"
        stamp = datetime.now().isoformat(timespec="milliseconds")
        detail = json.dumps(values, ensure_ascii=False, default=str, separators=(",", ":"))
        interface_log(f"{stamp} [WiFi] {stage} {detail}",
                      level=logging.ERROR if error is not None else logging.INFO)
    except Exception:
        log.exception("Cannot write WiFi event %s taskId=%s error=%s", stage, task_id, error)


def admission(trace, reply):
    try:
        ok = reply.get("status") == "success"
        trace.mark(f"WiFi {SDK_VERSION} 主动受理", ok=ok, taskId=reply.get("taskId"),
                   robotIds=reply.get("robotIds"), error=reply.get("info"))
        trace.set_result("WAITING_ACK" if ok else "FAILED")
        trace.emit(level=logging.INFO if ok else logging.ERROR)
    except Exception:
        log.exception("Cannot write WiFi receipt request_id=%s taskId=%s",
                      trace.request_id, reply.get("taskId"))


def snapshot(frame, received_at):
    rid, version = frame["runtimeId"], frame["version"]
    try:
        raw = json.dumps(frame, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        realtime_snapshot_body_log(raw, request_id=f"{rid}:{version}",
                                   received_at=received_at or time.time(),
                                   client_ip="PusherGo", content_type="application/json")
    except Exception as exc:
        event("实时快照写入失败", runtimeId=rid, version=version, error=exc)
