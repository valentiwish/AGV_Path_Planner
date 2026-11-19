from __future__ import annotations
import threading
import time
import traceback
from copy import deepcopy
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple
from fastapi import APIRouter, HTTPException, Request, Response
from wireless.rds_http_interface_package.interface_logging import (
    RequestTrace,
    bind_trace,
    delta_log,
    new_request_id,
    realtime_snapshot_body_log,
    steps_summary,
    trace_summary,
)
from wireless.rds_http_interface_package.realtime_delta import RealtimeDeltaTracker
from wireless.rds_http_interface_package.rms_conversion_layer import (
    ContractError,
    normalize_realtime_for_processing,
    robot_id_for_name,
    validate_realtime_envelope,
)

SnapshotProcessor = Callable[[Dict[str, Any], float], Any]
router = APIRouter()
DELTA_TRACKER = RealtimeDeltaTracker()


def _count(value: Any) -> int:
    try:
        return len(value or [])
    except TypeError:
        return 0


def _body_size(request: Request) -> Any:
    """请求体 Content-Length；缺失或非法时返回 '-'。"""
    raw = request.headers.get("content-length")
    if raw is None:
        return "-"
    try:
        return int(raw)
    except ValueError:
        return "-"


def _summarize_realtime_payload(data: Mapping[str, Any]) -> str:
    """收到的关键字段摘要（不落全量原文）。"""
    forbidden = data.get("forbiddenArea")
    forbidden = forbidden if isinstance(forbidden, Mapping) else {}
    running = data.get("runningTaskMap") or {}
    nav = data.get("navTaskQueueMap") or {}
    return (
        f"agents={_count(data.get('agents'))} path_edges={_count(data.get('pathList'))}"
        f" running_tasks={sum(_count(v) for v in running.values())}"
        f" nav_tasks={sum(_count(v) for v in nav.values())}"
        f" task_status={_count(data.get('taskStatusMap'))}"
        f" locked={_count(data.get('lockedStations'))}"
        f" forbidden_points={_count(forbidden.get('forbiddenPoints'))}"
        f" forbidden_paths={_count(forbidden.get('forbiddenPaths'))}"
        f" elevator={_count(data.get('robotForElevatorFSMMap'))}"
    )


def _log_realtime_delta(payload: Mapping[str, Any], request_id: str) -> None:
    """Persist an explicit change block whenever a pushed frame differs.

    Written to the dedicated logs/realtime_delta.log channel so the regular
    request trace file stays readable.  Best-effort: a logging failure must
    never disturb request handling.
    """
    try:
        block = DELTA_TRACKER.observe(payload, request_id=request_id)
    except Exception:
        return
    if not block:
        return
    try:
        delta_log(block)
    except Exception:
        pass

class LatestSnapshotDispatcher:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: Optional[
            Tuple[Dict[str, Any], float, RequestTrace, Optional[int]]
        ] = None
        self._processor: Optional[SnapshotProcessor] = None
        self._stopped = False
        self.received = 0
        self.processed = 0
        self.replaced = 0
        self.last_error: Optional[str] = None
        self.last_result: Any = None
        self.input_available = False
        self.invalidated_reason: Optional[str] = None
        self.valid_until_ms: Optional[int] = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="rds-realtime-latest-worker")
        self._thread.start()

    def configure(self, processor: SnapshotProcessor) -> None:
        with self._condition:
            self._processor = processor
            self._condition.notify_all()

    def submit(
        self,
        payload: Dict[str, Any],
        received_at: float,
        trace: RequestTrace,
        valid_until_ms: Optional[int] = None,
    ) -> bool:
        """Return True when an older unprocessed frame was replaced."""
        with self._condition:
            replaced = self._pending is not None
            if replaced:
                self.replaced += 1
                replaced_trace = self._pending[2]
                replaced_trace.mark(
                    "被新快照取代，未处理", ok=False, reason="replaced_by_newer_snapshot"
                )
                replaced_trace.set_result(
                    trace_summary(
                        "2.3.3", False, http=200,
                        duration_ms=int(
                            round((time.time() - replaced_trace.received_at) * 1000)
                        ),
                        detail="未处理，已被新快照取代",
                    )
                )
                replaced_trace.emit()
            self.received += 1
            self.input_available = True
            self.invalidated_reason = None
            self.valid_until_ms = valid_until_ms
            self._pending = (
                deepcopy(payload), float(received_at), trace, valid_until_ms
            )
            self._condition.notify_all()
            return replaced

    def invalidate(self, reason: str) -> None:
        """Stop exposing the previous Socket.IO snapshot as usable input."""
        with self._condition:
            self.input_available = False
            self.invalidated_reason = str(reason)
            self.valid_until_ms = None
            if self._pending is not None:
                pending_trace = self._pending[2]
                pending_trace.mark(
                    "实时输入已失效，未处理", ok=False, reason=str(reason)
                )
                pending_trace.set_result(
                    trace_summary(
                        "2.3.3", False, http=200,
                        duration_ms=int(
                            round((time.time() - pending_trace.received_at) * 1000)
                        ),
                        detail=f"实时输入已失效: {reason}",
                    )
                )
                pending_trace.emit()
                self._pending = None
            self._condition.notify_all()

    def stats(self) -> Dict[str, Any]:
        with self._condition:
            return {
                "received": self.received,
                "processed": self.processed,
                "replacedPending": self.replaced,
                "processorConfigured": self._processor is not None,
                "lastError": self.last_error,
                "inputAvailable": self.input_available,
                "invalidatedReason": self.invalidated_reason,
                "validUntil": self.valid_until_ms,
            }

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._stopped and (self._pending is None or self._processor is None):
                    self._condition.wait(timeout=0.5)
                if self._stopped:
                    return
                payload, received_at, trace, valid_until_ms = self._pending
                self._pending = None
                processor = self._processor
            try:
                if (
                    valid_until_ms is not None
                    and int(time.time() * 1000) >= int(valid_until_ms)
                ):
                    self.invalidate("validUntil expired before processing")
                    trace.mark(
                        "实时快照已过期，未进入算法", ok=False,
                        validUntil=valid_until_ms,
                    )
                    trace.set_result(
                        trace_summary(
                            "2.3.3", False, http=200,
                            duration_ms=int(round((time.time() - received_at) * 1000)),
                            detail="实时快照已过期，未处理",
                        )
                    )
                    trace.emit()
                    continue
                with bind_trace(trace):
                    self.last_result = (
                        processor(payload, received_at) if processor is not None else None
                    )
                self.last_error = None
                conflicts = _result_conflict_count(self.last_result)
                decision = _result_decision(self.last_result)
                duration_ms = int(round((time.time() - received_at) * 1000))
                if decision == "ERROR":
                    error = _result_error(self.last_result)
                    error_location = _result_error_location(self.last_result)
                    trace.mark(
                        "算法执行失败", ok=False, error=error, location=error_location
                    )
                    trace.mark(
                        "转换层输出转换跳过", ok=False, reason="算法未产出可用结果"
                    )
                    trace.set_result(
                        trace_summary(
                            "2.3.3", False, http=200, duration_ms=duration_ms,
                            detail=f"算法失败 | {steps_summary(trace.timeline)}",
                        )
                    )
                    trace.emit(level=40)
                else:
                    replan_agents = _result_replan_agents(self.last_result, payload)
                    trace.mark(
                        "算法执行成功", ok=True, decision=decision, conflicts=conflicts
                    )
                    if replan_agents == "-":
                        trace.mark("无重规划回执（无需输出转换）", ok=None)
                    trace.set_result(
                        trace_summary(
                            "2.3.3", True, http=200, duration_ms=duration_ms,
                            detail=(
                                f"decision={decision} conflicts={conflicts} "
                                f"replan={replan_agents} | {steps_summary(trace.timeline)}"
                            ),
                        )
                    )
                    trace.emit()
            except Exception as exc:  # Worker errors are logged/statted; endpoint has already ACKed.
                self.last_error = f"{type(exc).__name__}: {exc}"
                error_location = _exception_location(exc)
                trace.mark(
                    "算法执行异常", ok=False, error=self.last_error, location=error_location
                )
                trace.set_result(
                    trace_summary(
                        "2.3.3", False, http=200,
                        duration_ms=int(round((time.time() - received_at) * 1000)),
                        detail=f"算法异常 | {steps_summary(trace.timeline)}",
                    )
                )
                trace.emit(level=40)
            finally:
                with self._condition:
                    self.processed += 1

DISPATCHER = LatestSnapshotDispatcher()

def _result_value(result: Any, name: str, default: Any) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)

def _result_conflict_count(result: Any) -> int:
    conflicts = _result_value(result, "conflicts", []) or []
    try:
        return len(conflicts)
    except TypeError:
        return 0

def _result_decision(result: Any) -> str:
    return str(_result_value(result, "decision", ""))

def _result_error(result: Any) -> str:
    diagnostics = _result_value(result, "diagnostics", []) or []
    return str(diagnostics[-1]) if diagnostics else "algorithm returned ERROR"

def _result_error_location(result: Any) -> str:
    metadata = _result_value(result, "metadata", {}) or {}
    if isinstance(metadata, Mapping) and metadata.get("error_location"):
        return str(metadata["error_location"])
    return "realtime_conflict_monitor.handle_snapshot"

def _exception_location(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "unknown"
    frame = frames[-1]
    return f"{frame.filename}:{frame.lineno} ({frame.name})"

def _result_replan_agents(result: Any, payload: Mapping[str, Any]) -> str:
    replan_results: Iterable[Any] = _result_value(result, "replan_results", []) or []
    agents = payload.get("data", {}).get("agents", [])
    robot_by_agv_id = {
        robot_id_for_name(str(agent["robotName"])): str(agent["robotName"])
        for agent in agents
        if isinstance(agent, Mapping)
    }
    names = []
    for item in replan_results:
        if not isinstance(item, Mapping):
            continue
        raw_id = item.get("agv_id", item.get("agvId"))
        try:
            name = robot_by_agv_id.get(int(raw_id), f"AGV{int(raw_id):02d}")
        except (TypeError, ValueError):
            name = str(item.get("robotName", "")).strip()
        if name and name not in names:
            names.append(name)
    return ",".join(names) if names else "-"

def configure_snapshot_processor(processor: SnapshotProcessor) -> None:
    """Inject e.g. ``RealtimeConflictMonitor.handle_snapshot`` after active planning."""
    DISPATCHER.configure(processor)


def prepare_realtime_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize one complete nine-field realtime snapshot."""
    validate_realtime_envelope(payload)
    return normalize_realtime_for_processing(payload)


def submit_socketio_snapshot(
    payload: Dict[str, Any],
    *,
    received_at: float,
    runtime_id: str,
    version: int,
    valid_until_ms: int,
) -> None:
    """Queue an already validated Socket.IO snapshot without blocking the client."""
    trace = RequestTrace(
        interface="realtime_socketio",
        request_id=f"{runtime_id}:{version}",
        received_at=float(received_at),
        label="Socket.IO robot_navigation_snapshot",
        client_ip="PusherGo",
    )
    trace.mark(
        "收到 Socket.IO 实时快照",
        ok=True,
        runtimeId=runtime_id,
        version=version,
        validUntil=valid_until_ms,
    )
    trace.set_request_summary(_summarize_realtime_payload(payload["data"]))
    _log_realtime_delta(payload, trace.request_id)
    DISPATCHER.submit(
        payload,
        received_at,
        trace,
        valid_until_ms=valid_until_ms,
    )

@router.post("/pathPlanning/robotCurrentInfo", status_code=200)
async def robot_current_info(request: Request) -> Response:
    received_at = time.time()
    trace = RequestTrace(
        interface="realtime",
        request_id=new_request_id(received_at),
        received_at=received_at,
        label="2.3.3 POST /pathPlanning/robotCurrentInfo",
        client_ip=request.client.host if request.client is not None else "unknown",
    )
    trace.mark("收到请求")
    phase = "输入校验"
    try:
        raw_body = await request.body()
        try:
            realtime_snapshot_body_log(
                raw_body, request_id=trace.request_id, received_at=received_at,
                client_ip=trace.client_ip,
                content_type=request.headers.get("content-type", "-"),
            )
        except Exception as exc:
            trace.mark("完整实时数据日志写入失败", ok=False, error=str(exc))
        payload = await request.json()
        trace.mark(
            "实时数据接收成功",
            ok=True,
            bytes=_body_size(request),
            content_type=request.headers.get("content-type", "-"),
        )
        validate_realtime_envelope(payload)
        trace.mark("输入校验通过", ok=True)
        phase = "转换层输入转换"
        payload = normalize_realtime_for_processing(payload)
        trace.mark("转换层输入转换成功", ok=True)
    except ContractError as exc:
        error_location = _exception_location(exc)
        trace.mark(f"{phase}失败", ok=False, error=str(exc), location=error_location)
        trace.set_result(
            trace_summary("2.3.3", False, http=400, detail=f"{phase}失败 | {str(exc)[:160]}")
        )
        trace.emit(level=30)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        error_location = _exception_location(exc)
        trace.mark(
            f"{phase}异常", ok=False, error=f"invalid JSON: {exc}", location=error_location
        )
        trace.set_result(
            trace_summary("2.3.3", False, http=400, detail=f"{phase}异常 | invalid JSON")
        )
        trace.emit(level=30)
        raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}") from exc

    data = payload["data"]
    trace.set_request_summary(_summarize_realtime_payload(data))
    trace.mark(
        "返回ACK 200",
        ok=True,
        mode="async_ack",
        duration_ms=int(round((time.time() - received_at) * 1000)),
    )
    # Record downstream payload changes (new nodes/edges, forbidden areas,
    # control areas, tasks, statuses, elevator states) before dispatching.
    _log_realtime_delta(payload, trace.request_id)
    DISPATCHER.submit(payload, received_at, trace)
    return Response(status_code=200)

@router.get("/_integration/realtime-stats")
def realtime_stats() -> Dict[str, Any]:
    return DISPATCHER.stats()
