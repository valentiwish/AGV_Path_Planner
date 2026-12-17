from __future__ import annotations
import os
import time
import threading
from collections import OrderedDict
from typing import Any, Dict, Mapping, Optional, Sequence
import httpx
from planner_runtime import callback_client
from wireless.rds_http_interface_package.planner_config import rds_base_url as configured_rds_base_url
from wireless.rds_http_interface_package.rms_conversion_layer import build_callback_payload, validate_algorithm_results

from wireless.rds_http_interface_package.interface_logging import trace_step

class ResultCallbackError(RuntimeError):
    pass

_CALLBACK_PAYLOADS = OrderedDict()
_CALLBACK_LOCK = threading.RLock()


def planning_failure_info(exc: BaseException) -> str:
    return f"规划失败：{exc}；请检查相关机器人任务、地图站点及禁行配置"

def callback_result(
    *,
    task_id: str,
    active_payload: Mapping[str, Any],
    inner_results: Sequence[Mapping[str, Any]],
    processing_time: str,
    expected_robot_ids=None,
    status: str = "success",
    info: Optional[str] = None,
    rds_base_url: Optional[str] = None,
    timeout_seconds: float = 5.0,
    max_attempts: int = 1,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    if status == "success":
        try:
            validate_algorithm_results(active_payload, inner_results, expected_robot_ids)
        except Exception as exc:
            trace_step(
                "输出结果契约校验失败",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        trace_step("输出结果契约校验通过", ok=True, robots=len(inner_results))
    payload = build_callback_payload(
        status=status,
        task_id=task_id,
        processing_time=processing_time,
        inner_results=inner_results,
        info=info,
    )
    return send_callback_payload(
        payload, rds_base_url=rds_base_url, timeout_seconds=timeout_seconds,
        max_attempts=max_attempts, client=client,
    )


def send_callback_payload(
    payload: Mapping[str, Any], *, rds_base_url: Optional[str] = None,
    timeout_seconds: float = 5.0, max_attempts: int = 1,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    # A retry must resend the first submitted result, including its elapsed time.
    with _CALLBACK_LOCK:
        from planning.active import HISTORY_SECONDS
        now = time.monotonic()
        while _CALLBACK_PAYLOADS and next(iter(_CALLBACK_PAYLOADS.values()))[0] < now - HISTORY_SECONDS:
            _CALLBACK_PAYLOADS.popitem(last=False)
        key = payload["taskId"]
        saved = _CALLBACK_PAYLOADS.get(key)
        if saved is not None:
            prior = saved[1]
            if (payload["status"], payload["result"], payload.get("info")) != (
                    prior["status"], prior["result"], prior.get("info")):
                raise ResultCallbackError("same taskId cannot carry a different callback")
            payload = prior
            _CALLBACK_PAYLOADS.move_to_end(key)
        _CALLBACK_PAYLOADS[key] = (now, dict(payload))
        payload = dict(payload)
    trace_step(
        "→ 2.3.5 POST /pathPlanning/getPathPlanningTask",
        ok=None,
        taskId=payload["taskId"],
        status=payload["status"],
    )
    base = (rds_base_url or os.getenv("RDS_BASE_URL", configured_rds_base_url())).rstrip("/")
    if not base:
        raise ResultCallbackError("RDS_BASE_URL is not configured")
    attempts = max(1, int(max_attempts))
    options = {}
    client_started = time.perf_counter()
    if client is None:
        client = callback_client()
        options["timeout"] = timeout_seconds
    trace_step("回调客户端就绪", client_ms=round((time.perf_counter() - client_started) * 1000, 3))
    last_error = None
    try:
        for attempt in range(1, attempts + 1):
            try:
                post_started = time.perf_counter()
                try:
                    response = client.post(base + "/pathPlanning/getPathPlanningTask", json=payload, **options)
                finally:
                    trace_step("回调 HTTP 尝试结束", attempt=attempt,
                               http_ms=round((time.perf_counter() - post_started) * 1000, 3))
                if 200 <= response.status_code < 300:
                    try:
                        body = response.json()
                    except Exception as exc:
                        raise ResultCallbackError("RDS callback returned non-JSON body") from exc
                    if body.get("code") == 200:
                        trace_step(
                            "← 2.3.5 应答",
                            ok=True,
                            http=response.status_code,
                            code=body.get("code"),
                            attempts=attempt,
                        )
                        return {
                            "httpStatus": response.status_code,
                            "body": body,
                            "attempt": attempt,
                            "payload": payload,
                        }
                    raise ResultCallbackError(f"RDS business rejection: {body}")
                if response.status_code < 500:
                    raise ResultCallbackError(
                        f"non-retryable callback rejection HTTP {response.status_code}: {response.text[:500]}"
                    )
                last_error = ResultCallbackError(
                    f"retryable callback HTTP {response.status_code}: {response.text[:500]}"
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
            if attempt < attempts:
                time.sleep(min(0.5 * (2 ** (attempt - 1)), 2.0))
        raise ResultCallbackError(f"result callback failed after {attempts} attempts: {last_error}")
    except ResultCallbackError as exc:
        trace_step("← 2.3.5 应答", ok=False, error=str(exc))
        raise
