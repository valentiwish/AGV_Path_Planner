"""Original active-request parsing, logging and error responses, shared once."""
import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
import traceback
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from wireless.rds_http_interface_package.interface_logging import (
    RequestTrace, active_request_body_log, new_request_id, trace_summary,
)
from wireless.rds_http_interface_package.interface_result_callback import planning_failure_info
from wireless.rds_http_interface_package.rms_conversion_layer import (
    ContractError as WirelessContractError, _obj, _exact_keys,
)
from optical.rds_http_interface_package.rms_conversion_layer import ContractError as OpticalContractError

CONTRACT_ERRORS = (WirelessContractError, OpticalContractError)


# The original bytes stay immutable until the log sink has written them.
# Limit queued requests. On congestion apply backpressure off the HTTP event loop.
_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="active-request-log")
_space = BoundedSemaphore(16)


def _write(raw, fields):
    try:
        active_request_body_log(raw, **fields)
    except Exception:
        logging.getLogger(__name__).exception("active request log failed for %s", fields["request_id"])
    finally:
        _space.release()


async def _enqueue(raw, **fields):
    if not _space.acquire(blocking=False):
        await asyncio.to_thread(_space.acquire)
    try:
        _writer.submit(_write, raw, fields)
    except Exception:
        _space.release()
        raise


def _exception_location(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "unknown"
    frame = frames[-1]
    return f"{frame.filename}:{frame.lineno} ({frame.name})"


def _body_size(request: Request) -> Any:
    """请求体 Content-Length；缺失或非法时返回 '-'。"""
    raw = request.headers.get("content-length")
    if raw is None:
        return "-"
    try:
        return int(raw)
    except ValueError:
        return "-"



def _invalid_input(trace, exc):
    trace.mark(
        "输入校验失败", ok=False, error=str(exc), location=_exception_location(exc)
    )
    trace.set_result(
        trace_summary("2.3.2", False, http=400, detail=f"输入校验失败 | {str(exc)[:160]}")
    )
    trace.emit(level=30)
    return JSONResponse(status_code=400, content={"status": "failed", "info": planning_failure_info(exc)})


async def handle_active_request(request: Request, resolve):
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
        trace.mark("请求体读取完成")
        try:
            await _enqueue(
                raw_body, request_id=trace.request_id, received_at=received_at,
                client_ip=trace.client_ip,
                content_type=request.headers.get("content-type", "-"),
            )
        except Exception as exc:
            trace.mark("完整主动规划请求日志写入失败", ok=False, error=str(exc))
        else:
            trace.mark("原始请求日志已入队")
        payload = await request.json()
        trace.mark(
            "规划任务数据接收成功",
            ok=True,
            bytes=_body_size(request),
            content_type=request.headers.get("content-type", "-"),
        )
        root = _obj(payload, "request")
        _exact_keys(root, ("data",), "request")
        data = _obj(root.get("data"), "request.data")
        validate, accept = resolve(data)
        validate(data)
    except CONTRACT_ERRORS as exc:
        return _invalid_input(trace, exc)
    except Exception as exc:
        trace.mark(
            "输入校验异常", ok=False, error=f"invalid JSON: {exc}",
            location=_exception_location(exc),
        )
        trace.set_result(
            trace_summary("2.3.2", False, http=400, detail="输入校验异常 | invalid JSON")
        )
        trace.emit(level=30)
        return JSONResponse(status_code=400, content={"status": "failed", "info": f"请求 JSON 无法解析：{exc}；请检查请求格式"})

    try:
        return await accept(payload, trace, received_at, validated=True)
    except CONTRACT_ERRORS as exc:
        # The multi-vehicle preview can detect a semantic input error after validation.
        return _invalid_input(trace, exc)
