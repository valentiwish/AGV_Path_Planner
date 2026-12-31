"""HTTP / Socket.IO bindings for the existing dual-mode launcher."""
import asyncio
import os
import threading
from types import SimpleNamespace
from fastapi import FastAPI, HTTPException, Response
from starlette.concurrency import run_in_threadpool

from rds_planner import __version__ as SDK_VERSION
from active_request import run_preview
from wireless.rds_http_interface_package.interface_socketio_realtime import PusherGoRealtimeClient
from wireless.rds_http_interface_package.planner_config import rds_base_url, pusher_go_url
from wireless.rds_http_interface_package.rms_conversion_layer import ContractError
from .service import Service, BAD_REQUEST
from .audit import admission, event


class Subscriber(PusherGoRealtimeClient):
    def _snapshot_target(self, snapshot=None):
        # A WiFi READY envelope identifies its own protocol. The launcher may
        # have selected optical for a different request in the meantime.
        data = snapshot.get("data") if isinstance(snapshot, dict) else None
        if isinstance(data, dict) and "taskStatusMap" in data:
            return service
        return self.snapshot_gate

    def _on_disconnect(self, reason=None):
        super()._on_disconnect(reason)
        service.disconnected()


service = Service(dict(rds_url=os.getenv("RDS_BASE_URL") or rds_base_url(),
                       hub_url=os.getenv("PUSHERGO_URL") or pusher_go_url(),
                       state_file=os.environ.get("RDS_WIFI_STATE_FILE", ".runtime/wifi-session.json"),
                       callbacks_disabled=os.getenv("RDS_CALLBACK_DISABLED")=="1"))
receiver = Subscriber()
receiver.snapshot_gate = service
socket = SimpleNamespace(SOCKETIO_REALTIME=receiver, SNAPSHOT_GATE=service)
app = FastAPI(title="RDS x Path Planner HTTP Integration", version=SDK_VERSION)


def health():
    return dict(status="ok", service="path-planner", version=SDK_VERSION,
                activePlanningReady=True,
                rdsCallbackConfigured=not service.cfg["callbacks_disabled"],
                realtimeProcessorConfigured=True, socketRealtime=receiver.status(),
                phase=service.phase, lastError=service.error)


def validate_active_data(data):
    # Full normalization runs in prepare_active before serialized admission.
    if not isinstance(data,dict) or not isinstance(data.get("agents"),list):
        raise ContractError("主动规划缺少 agents")


async def accept_active_request(payload, trace, received_at, *, validated=False, request=None):
    cancel = threading.Event()

    async def admit():
        # Long telemetry waits must not consume the HTTP pool used by ACK and health.
        prepared = await asyncio.to_thread(service.prepare_active, payload, received_at, cancel)
        return await run_preview(prepared) if callable(prepared) else prepared

    worker = asyncio.create_task(admit())
    try:
        while request is not None:
            done, _ = await asyncio.wait({worker}, timeout=.15)
            # A quick admission can finish in the same poll as a disconnect.
            if await request.is_disconnected():
                cancel.set()
                await run_in_threadpool(service.cancel_admission, cancel)
                if not worker.done():
                    worker.cancel()
                break
            if done:
                break
        if cancel.is_set():
            await asyncio.gather(worker, return_exceptions=True)
            reply = dict(status="failed", info="CANCELLED 主动请求已撤销")
        else:
            reply = await worker
    except asyncio.CancelledError:
        cancel.set()
        await run_in_threadpool(service.cancel_admission, cancel)
        raise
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
