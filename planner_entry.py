"""Select a complete planner branch only when active planning is requested."""
from functools import partial
from typing import Any, Dict

from fastapi import FastAPI, Request, Response

import mode_selection
from active_request import handle_active_request
from wireless.pdf5 import routes as wireless
from optical.rds_http_interface_package import interface_server as optical


receiver = wireless.socket.SOCKETIO_REALTIME
app = FastAPI(title=wireless.app.title, version=wireless.app.version)
app.on_event("startup")(wireless.service.start)
app.on_event("startup")(receiver.start)


@app.on_event("shutdown")
def shutdown():
    receiver.stop()
    wireless.service.close()
    for branch in (wireless, optical):
        if branch.socket.SNAPSHOT_GATE is not receiver.snapshot_gate:
            branch.socket.SNAPSHOT_GATE.close()


def resolve_active_request(data, request=None):
    branch = mode_selection.select(data, wireless, optical)
    receiver.snapshot_gate = branch.socket.SNAPSHOT_GATE
    accept = branch.active.accept_active_request
    if branch is wireless and request is not None:
        accept = partial(accept, request=request)
    return branch.active.validate_active_data, accept


@app.post("/pathPlanningTask")
async def path_planning_task(request: Request) -> Dict[str, Any]:
    return await handle_active_request(request, partial(resolve_active_request, request=request))


@app.post("/pathPlanning/ack", status_code=200)
async def path_planning_ack(request: Request) -> Response:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and isinstance(body.get("taskId"), str) and body["taskId"] in wireless.service.jobs:
        return await wireless.active.path_planning_ack(request)
    return await (mode_selection.current or wireless).active.path_planning_ack(request)


@app.get("/_integration/jobs/{task_id}")
def job_status(task_id: str) -> Dict[str, Any]:
    if task_id in wireless.service.jobs:
        return wireless.active.job_status(task_id)
    return (mode_selection.current or wireless).active.job_status(task_id)


@app.post("/pathPlanning/robotCurrentInfo", status_code=200)
async def robot_current_info(request: Request) -> Response:
    return await (mode_selection.current or wireless).realtime.robot_current_info(request)


@app.get("/_integration/realtime-stats")
def realtime_stats() -> Dict[str, Any]:
    return (mode_selection.current or wireless).realtime.realtime_stats()


@app.get("/health")
def health():
    branch = mode_selection.current
    if branch is None:
        return wireless.health()
    return branch.health()
