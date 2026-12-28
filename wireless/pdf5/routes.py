"""HTTP / Socket.IO bindings for the existing dual-mode launcher."""
import os
from types import SimpleNamespace
from fastapi import FastAPI, HTTPException, Response
from starlette.concurrency import run_in_threadpool

from active_request import run_preview
from wireless.rds_http_interface_package.interface_socketio_realtime import PusherGoRealtimeClient
from wireless.rds_http_interface_package.planner_config import rds_base_url, pusher_go_url
from wireless.rds_http_interface_package.rms_conversion_layer import ContractError
from .service import Service, BAD_REQUEST
from .audit import admission, event


class Subscriber(PusherGoRealtimeClient):
    def _on_disconnect(self, reason=None):
        super()._on_disconnect(reason)
        service.disconnected()


service = Service(dict(rds_url=os.getenv("RDS_BASE_URL") or rds_base_url(),
                       hub_url=os.getenv("PUSHERGO_URL") or pusher_go_url(),
                       callbacks_disabled=os.getenv("RDS_CALLBACK_DISABLED")=="1"))
receiver = Subscriber()
socket = SimpleNamespace(SOCKETIO_REALTIME=receiver, SNAPSHOT_GATE=service)
app = FastAPI(title="RDS x Path Planner HTTP Integration", version="2.7.2")


def health():
    return dict(status="ok", service="path-planner", version="2.7.2",
                activePlanningReady=True,
                rdsCallbackConfigured=not service.cfg["callbacks_disabled"],
                realtimeProcessorConfigured=True, socketRealtime=receiver.status(),
                phase=service.phase, lastError=service.error)


def validate_active_data(data):
    # Semantic normalization and validation take place once in the serialized worker.
    if not isinstance(data,dict) or not isinstance(data.get("agents"),list):
        raise ContractError("主动规划缺少 agents")


async def accept_active_request(payload, trace, received_at, *, validated=False):
    try:
        reply = await run_preview(service.active, payload, received_at)
    except Exception as exc:
        event("主动受理异常", request_id=trace.request_id, error=exc)
        raise
    admission(trace, reply)
    return reply


async def path_planning_ack(request):
    ack = None
    try:
        ack = await request.json()
        await run_in_threadpool(service.ack, ack)
    except BAD_REQUEST as exc:
        event("主动 ACK 无效", ack.get("taskId") if isinstance(ack, dict) else None, error=exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(status_code=200)


def job_status(task_id):
    if task_id not in service.jobs:
        raise HTTPException(status_code=404, detail="unknown taskId")
    return dict(service.jobs[task_id])


async def robot_current_info(request):
    # PDF 4.1.2 is deprecated. Validate the legacy mirror, but never
    # manufacture a runtimeId, freshness deadline or post-ACK version.
    from .normalize import normalize
    try:
        body = await request.json()
        if not isinstance(body,dict) or set(body)!={"data"}:
            raise ValueError("快照根对象应只有 data")
        await run_in_threadpool(normalize,body["data"],False)
    except BAD_REQUEST as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(status_code=200)


def realtime_stats():
    return dict(processorConfigured=True, **service.status())


active = SimpleNamespace(validate_active_data=validate_active_data, accept_active_request=accept_active_request,
                         path_planning_ack=path_planning_ack, job_status=job_status)
realtime = SimpleNamespace(robot_current_info=robot_current_info, realtime_stats=realtime_stats)
