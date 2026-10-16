from __future__ import annotations
import os
import contextlib
import io
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any, Callable, Dict, Mapping, Optional
from fastapi import APIRouter, HTTPException, Request, Response
from astar_module import NoPathError
from rds_http_interface_package.planner_config import rds_base_url as configured_rds_base_url
from interface_logging import (
    RequestTrace,
    active_request_body_log,
    bind_trace,
    new_request_id,
    steps_summary,
    trace_summary,
)
from interface_result_callback import callback_result
from rds_http_interface_package.rms_conversion_layer import (
    ContractError,
    RMSInputError,
    build_failure_callback,
    build_results_from_context,
    to_internal_active,
    validate_active_envelope,
)

PlanRunner = Callable[[Any, str, Mapping[str, Any]], Mapping[str, Any]]
ContextReadyHook = Callable[[str, Mapping[str, Any], Mapping[str, Any]], None]
router = APIRouter()
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rds-active-plan")
_LOCK = threading.RLock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_TRACES: Dict[str, RequestTrace] = {}
_PLAN_RUNNER: Optional[PlanRunner] = None
_CONTEXT_READY_HOOK: Optional[ContextReadyHook] = None
_NO_PATH_HOOK: Optional[ContextReadyHook] = None


def _exception_location(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "unknown"
    frame = frames[-1]
    return f"{frame.filename}:{frame.lineno} ({frame.name})"


def _pop_trace(task_id: str) -> Optional[RequestTrace]:
    with _LOCK:
        return _TRACES.pop(task_id, None)


def _body_size(request: Request) -> Any:
    """请求体 Content-Length；缺失或非法时返回 '-'。"""
    raw = request.headers.get("content-length")
    if raw is None:
        return "-"
    try:
        return int(raw)
    except ValueError:
        return "-"


def _count(value: Any) -> int:
    try:
        return len(value or [])
    except TypeError:
        return 0


def _summarize_active_payload(payload: Mapping[str, Any]) -> str:
    """收到的关键字段摘要（不落全量原文）。"""
    data = payload.get("data")
    data = data if isinstance(data, Mapping) else {}
    forbidden = data.get("forbiddenArea")
    forbidden = forbidden if isinstance(forbidden, Mapping) else {}
    runs = data.get("robotRunDTOListMap") or {}
    return (
        f"planId={payload.get('planId')} agents={_count(data.get('agents'))}"
        f" path_edges={_count(data.get('pathList'))}"
        f" robot_runs={_count(runs)}"
        f" running_tasks={sum(_count(v) for v in (data.get('runningTaskMap') or {}).values())}"
        f" nav_tasks={sum(_count(v) for v in (data.get('navTaskQueueMap') or {}).values())}"
        f" locked={_count(data.get('lockedStations'))}"
        f" forbidden_points={_count(forbidden.get('forbiddenPoints'))}"
        f" forbidden_paths={_count(forbidden.get('forbiddenPaths'))}"
        f" control_areas={_count(data.get('controlAreas'))}"
    )

def configure_plan_runner(runner: PlanRunner) -> None:
    """Inject an in-memory algorithm facade.

    Expected signature:
        runner(internal_planning_input, task_id, original_v2_payload) -> context

    The returned context should be the same style currently returned by main.main():
    map_data, tasks_data, path_results, agv_to_task, timeline_engine, ...
    """
    global _PLAN_RUNNER
    _PLAN_RUNNER = runner

def configure_context_ready_hook(hook: ContextReadyHook) -> None:
    """Optional hook used to construct/register a RealtimeConflictMonitor."""
    global _CONTEXT_READY_HOOK
    _CONTEXT_READY_HOOK = hook

def configure_no_path_hook(hook) -> None:
    global _NO_PATH_HOOK
    _NO_PATH_HOOK = hook


def _new_task_id() -> str:
    # Full UUID4 (122 bits of entropy) makes the id collision-safe across
    # processes, restarts and instances; the timestamp prefix keeps it readable.
    stamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
    return f"PLAN_{stamp}_{uuid.uuid4().hex.upper()}"


def _selected_robot_ids(internal, context):
    """Select robots whose executable path or wait changes under the normal solver."""
    timeline = context["timeline_engine"]
    if context.get("final_conflicts"):
        return [task["rms_robot_name"] for task in internal.tasks_data]
    selected = []
    for task in internal.tasks_data:
        robot = task["rms_robot_name"]
        profile = task["rms_execution_profile"]
        agv = internal.map_data["rms_context"]["agv_id_by_robot_name"][robot]
        planned = timeline.timelines.get(agv)
        if not profile["path"] or planned is None or list(planned.path) != profile["path"]:
            selected.append(robot)
            continue
        boundary = int(profile["boundary"])
        base_stay = float(planned.node_stay_time)
        for index in range(boundary, len(planned.path)):
            expected = (float(profile["fixed_waits"].get(index, 0))
                        if index == boundary and index in profile["fixed_waits"]
                        else base_stay + float(profile["waits"].get(index, 0)))
            actual = float(planned.leave_times[index] - planned.arrival_times[index])
            if abs(actual - expected) > 1e-6:
                selected.append(robot)
                break
    return selected

def get_job(task_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        value = _JOBS.get(task_id)
        return deepcopy(value) if value is not None else None

def _set_job(task_id: str, **updates: Any) -> None:
    with _LOCK:
        if task_id in _JOBS:
            _JOBS[task_id].update(updates)

def _run_job(task_id: str) -> None:
    job = get_job(task_id)
    if not job:
        _pop_trace(task_id)
        return
    payload = job["payload"]
    trace = _pop_trace(task_id) or RequestTrace(
        interface="active",
        request_id=task_id,
        received_at=float(job.get("received_at") or time.time()),
        label="2.3.2 POST /pathPlanningTask",
    )
    started = time.perf_counter()
    try:
        with bind_trace(trace):
            internal = to_internal_active(
                payload,
                active_plan_received_at=job["received_at"],
                task_id=task_id,
            )
            trace.mark("转换层输入转换成功", ok=True)
            runner = _PLAN_RUNNER
            if runner is None:
                raise RuntimeError(
                    "plan runner not configured. Expose an in-memory facade around the existing algorithm "
                    "and register it with configure_plan_runner()."
                )
            # Active planning starts only after RMS acknowledges its frozen scope.
            _set_job(task_id, state="PLANNING")
            context = runner(internal, task_id, payload)
            trace.mark("算法规划成功", ok=True)
            robot_ids = job["robot_ids"]
            if not set(_selected_robot_ids(internal, context)) <= set(robot_ids):
                raise RuntimeError("formal planning changed a robot outside accepted robotIds")
            inner = build_results_from_context(payload, context, robot_ids=robot_ids)
            trace.mark("转换层输出转换成功", ok=True, robots=len(inner or []))
            elapsed_ms = int(round((time.perf_counter() - started) * 1000))
            _set_job(task_id, state="CALLBACK", processing_time=f"{elapsed_ms}ms")
            if os.getenv("RDS_CALLBACK_DISABLED", "0") != "1":
                result = callback_result(
                    task_id=task_id,
                    active_payload=payload,
                    inner_results=inner,
                    processing_time=f"{elapsed_ms}ms",
                    expected_robot_ids=robot_ids,
                    status="success",
                )
            else:
                result = {"skipped": True}
                trace.mark("2.3.5 结果回调跳过", ok=False, reason="RDS_CALLBACK_DISABLED=1")
            # Do not replace the execution baseline with a plan whose callback
            # has failed. Active planning still uses its own initial planner.
            if _CONTEXT_READY_HOOK is not None:
                _CONTEXT_READY_HOOK(task_id, context, payload)
            _set_job(task_id, state="DONE", callback=result, inner_result=inner)
            elapsed_ms = int(round((time.perf_counter() - started) * 1000))
            trace.set_result(
                trace_summary(
                    "2.3.2", True, http=200, duration_ms=elapsed_ms,
                    detail=f"规划完成 robots={len(inner or [])} | {steps_summary(trace.timeline)}",
                )
            )
            trace.emit()
    except Exception as exc:
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))
        trace.mark(
            "算法执行失败", ok=False, error=f"{type(exc).__name__}: {exc}",
            location=_exception_location(exc),
        )
        _set_job(task_id, state="FAILED", error=f"{type(exc).__name__}: {exc}")
        from astar_module import NoPathError
        if isinstance(exc, NoPathError) and _NO_PATH_HOOK is not None:
            _NO_PATH_HOOK(task_id, internal, payload)

        rds_base_url = os.getenv("RDS_BASE_URL", configured_rds_base_url())
        if os.getenv("RDS_CALLBACK_DISABLED", "0") != "1" and rds_base_url:
            # Failure callback is still parseable and taskId-correlated.
            try:
                from interface_result_callback import ResultCallbackError
                import httpx
                failure = build_failure_callback(task_id=task_id, processing_time=f"{elapsed_ms}ms")
                trace.mark("→ 2.3.5 发送失败回调", ok=None, taskId=task_id, status="failed")
                with httpx.Client(timeout=5.0) as client:
                    response = client.post(
                        rds_base_url.rstrip("/") + "/pathPlanning/getPathPlanningTask",
                        json=failure,
                    )
                trace.mark(
                    "← 2.3.5 应答",
                    ok=200 <= response.status_code < 300,
                    http=response.status_code,
                )
                _set_job(task_id, failure_callback_http=response.status_code)
            except Exception as callback_exc:
                trace.mark(
                    "← 2.3.5 应答", ok=False,
                    error=f"{type(callback_exc).__name__}: {callback_exc}",
                )
                _set_job(task_id, failure_callback_error=f"{type(callback_exc).__name__}: {callback_exc}")
        else:
            trace.mark("2.3.5 失败回调跳过", ok=False, reason="RDS 回调被禁用或未配置")
        trace.set_result(
            trace_summary(
                "2.3.2", False, http=200, duration_ms=elapsed_ms,
                detail=f"算法失败 | {steps_summary(trace.timeline)}",
            )
        )
        trace.emit(level=40)

@router.post("/pathPlanningTask")
async def path_planning_task(request: Request) -> Dict[str, Any]:
    received_at = time.time()
    trace = RequestTrace(
        interface="active",
        request_id=new_request_id(received_at),
        received_at=received_at,
        label="2.3.2 POST /pathPlanningTask",
        client_ip=request.client.host if request.client is not None else "unknown",
    )
    trace.mark("收到请求")
    try:
        raw_body = await request.body()
        try:
            active_request_body_log(
                raw_body, request_id=trace.request_id, received_at=received_at,
                client_ip=trace.client_ip,
                content_type=request.headers.get("content-type", "-"),
            )
        except Exception as exc:
            trace.mark("完整主动规划请求日志写入失败", ok=False, error=str(exc))
        payload = await request.json()
        trace.mark(
            "规划任务数据接收成功",
            ok=True,
            bytes=_body_size(request),
            content_type=request.headers.get("content-type", "-"),
        )
        validate_active_envelope(payload)
    except ContractError as exc:
        trace.mark(
            "输入校验失败", ok=False, error=str(exc), location=_exception_location(exc)
        )
        trace.set_result(
            trace_summary("2.3.2", False, http=400, detail=f"输入校验失败 | {str(exc)[:160]}")
        )
        trace.emit(level=30)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        trace.mark(
            "输入校验异常", ok=False, error=f"invalid JSON: {exc}",
            location=_exception_location(exc),
        )
        trace.set_result(
            trace_summary("2.3.2", False, http=400, detail="输入校验异常 | invalid JSON")
        )
        trace.emit(level=30)
        raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}") from exc

    trace.mark("输入校验通过", ok=True)
    trace.set_request_summary(_summarize_active_payload(payload))
    task_id = _new_task_id()
    all_robot_ids = [agent["robotName"] for agent in payload["data"]["agents"]]
    robot_ids = all_robot_ids
    if len(all_robot_ids) > 1:
        try:
            internal = to_internal_active(payload, active_plan_received_at=received_at, task_id=task_id)
            runner = _PLAN_RUNNER
            if runner is not None:
                with contextlib.redirect_stdout(io.StringIO()):
                    preview = runner(internal, task_id, payload)
                robot_ids = _selected_robot_ids(internal, preview) or all_robot_ids
        except (NoPathError, RMSInputError):
            # Preserve the existing ACK -> failure callback behavior for invalid
            # or infeasible requests; the formal run reports the planning error.
            robot_ids = all_robot_ids
    with _LOCK:
        _JOBS[task_id] = {
            "task_id": task_id,
            "state": "WAITING_ACK",
            "received_at": received_at,
            "payload": deepcopy(payload),
            "robot_ids": robot_ids,
        }
        _TRACES[task_id] = trace
    trace.mark(
        "返回ACK 200",
        ok=True,
        taskId=task_id,
        mode="async_ack",
        duration_ms=int(round((time.time() - received_at) * 1000)),
    )
    # RMS freezes exactly the selected robots in this accepted request.
    return {
        "status": "success",
        "taskId": task_id,
        "robotIds": robot_ids,
    }


@router.post("/pathPlanning/ack", status_code=200)
async def path_planning_ack(request: Request) -> Response:
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}") from exc
    if not isinstance(payload, dict) or any(
        not isinstance(payload.get(field), str)
        for field in ("status", "taskId", "message")
    ):
        raise HTTPException(status_code=400, detail="status, taskId and message must be strings")
    task_id = payload["taskId"]
    if not task_id.strip() or not payload["status"].strip():
        raise HTTPException(status_code=400, detail="status and taskId must be non-empty")
    with _LOCK:
        job = _JOBS.get(task_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown taskId")
        job["ack"] = dict(payload)
        if payload["status"] in ("accepted", "duplicate") and job["state"] == "WAITING_ACK":
            trace = _TRACES.get(task_id)
            if trace is not None:
                trace.mark("收到 RMS 冻结确认", ok=True, taskId=task_id, status=payload["status"])
            _EXECUTOR.submit(_run_job, task_id)
            job["state"] = "ACCEPTED"
    return Response(status_code=200)

@router.get("/_integration/jobs/{task_id}")
def job_status(task_id: str) -> Dict[str, Any]:
    job = get_job(task_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown taskId")
    # Avoid echoing the large original topology body in diagnostics endpoint.
    job.pop("payload", None)
    return job
