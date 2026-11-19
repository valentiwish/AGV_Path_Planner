"""Select a complete planner branch only when active planning is requested."""
from typing import Any, Dict

from fastapi import FastAPI, Request, Response

import mode_selection
from active_request import handle_active_request
from wireless.rds_http_interface_package import interface_server as wireless
from optical.rds_http_interface_package import interface_server as optical


receiver = wireless.socket.SOCKETIO_REALTIME
app = FastAPI(title=wireless.app.title, version=wireless.app.version)
app.on_event("startup")(receiver.start)


@app.on_event("shutdown")
def shutdown():
    receiver.stop()
    for branch in (wireless, optical):
        if branch.socket.SNAPSHOT_GATE is not receiver.snapshot_gate:
            branch.socket.SNAPSHOT_GATE.close()


def resolve_active_request(data):
    branch = mode_selection.select(data, wireless, optical)
    receiver.snapshot_gate = branch.socket.SNAPSHOT_GATE
    return branch.active.validate_active_data, branch.active.accept_active_request


@app.post("/pathPlanningTask")
async def path_planning_task(request: Request) -> Dict[str, Any]:
    return await handle_active_request(request, resolve_active_request)


@app.post("/pathPlanning/ack", status_code=200)
async def path_planning_ack(request: Request) -> Response:
    return await mode_selection.current.active.path_planning_ack(request)


@app.get("/_integration/jobs/{task_id}")
def job_status(task_id: str) -> Dict[str, Any]:
    return mode_selection.current.active.job_status(task_id)


@app.post("/pathPlanning/robotCurrentInfo", status_code=200)
async def robot_current_info(request: Request) -> Response:
    return await mode_selection.current.realtime.robot_current_info(request)


@app.get("/_integration/realtime-stats")
def realtime_stats() -> Dict[str, Any]:
    return mode_selection.current.realtime.realtime_stats()


@app.get("/health")
def health():
    branch = mode_selection.current
    if branch is None:
        return wireless.health()
    return branch.health()
