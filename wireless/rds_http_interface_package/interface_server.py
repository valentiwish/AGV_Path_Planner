from wireless.rds_http_interface_package import interface_active_planning as active
from wireless.rds_http_interface_package import interface_realtime_snapshot as realtime
from wireless.rds_http_interface_package import interface_socketio_realtime as socket
from copy import deepcopy
import os
from planning.recovery import InitialNoPathRecovery
from fastapi import FastAPI

from wireless.rds_http_interface_package.interface_active_planning import (
    configure_context_ready_hook,
    configure_no_path_hook,
    configure_plan_runner,
    router as active_router,
)
from wireless.rds_http_interface_package.interface_realtime_snapshot import (
    DISPATCHER,
    configure_snapshot_processor,
    router as realtime_router,
)
from wireless.rds_http_interface_package.interface_socketio_realtime import SOCKETIO_REALTIME
from wireless.rds_http_interface_package.planner_settings import NODE_STAY_TIME
from wireless.rds_http_interface_package.planner_config import rds_base_url as configured_rds_base_url
from wireless.main import run_planning_internal
from wireless.realtime_conflict_monitor import RealtimeConflictMonitor

def _baseline_paths(context):
    timeline = context["timeline_engine"]
    paths = {}
    for agv_id, task_id in context["agv_to_task"].items():
        path = list(timeline.get_agv_path(int(agv_id)) or [])
        if not path:
            path = list((context["path_results"].get(task_id, {}) or {}).get("path", []) or [])
        paths[int(agv_id)] = path
    return paths

def _configure_realtime_monitor(task_id, context, original_payload):
    baseline_paths = _baseline_paths(context)
    # Active timelines already include the immutable controller prefix.
    execution_paths = {agv: list(path)
                       for agv, path in baseline_paths.items()}
    monitor = RealtimeConflictMonitor(
        map_data=context["map_data"],
        baseline_paths_by_agv=baseline_paths,
        execution_paths_by_agv=execution_paths,
        agv_to_task=context["agv_to_task"],
        robots_data=context.get("robots_data", []),
        baseline_timeline=deepcopy(context["timeline_engine"]),
        node_stay_time=NODE_STAY_TIME,
        safety_interval=2.0,
        occupy_ahead=2,
        # Internal replan closed loop: realtime conflict -> 2.3.4 -> recompute ->
        # 2.3.5, instead of only emitting an EXTERNAL_REPLAN request.
        execute_replan=True,
        verbose=False,
    )
    configure_snapshot_processor(monitor.handle_snapshot)


class _InitialNoPathRecovery(InitialNoPathRecovery):
    def __init__(self, task_id, internal, payload):
        super().__init__(task_id, internal, payload, active.service, RealtimeConflictMonitor)


def _configure_initial_no_path_recovery(task_id, internal, payload):
    recovery = _InitialNoPathRecovery(task_id, internal, payload)
    configure_snapshot_processor(recovery.handle_snapshot)


configure_plan_runner(run_planning_internal)
configure_no_path_hook(_configure_initial_no_path_recovery)
configure_context_ready_hook(_configure_realtime_monitor)

app = FastAPI(title="RDS x Path Planner HTTP Integration", version="2.0")
app.include_router(active_router)
# Compatibility/debug endpoint retained for legacy HTTP snapshot injection.
# The production realtime input is started below through PusherGo Socket.IO.
app.include_router(realtime_router)


@app.on_event("startup")
def start_socketio_realtime() -> None:
    SOCKETIO_REALTIME.start()


@app.on_event("shutdown")
def stop_socketio_realtime() -> None:
    SOCKETIO_REALTIME.stop()

@app.get("/health")
def health():
    realtime_stats = DISPATCHER.stats()
    return {
        "status": "ok",
        "service": "path-planner",
        "activePlanningReady": True,
        "rdsCallbackConfigured": bool(os.getenv("RDS_BASE_URL", configured_rds_base_url()))
        or os.getenv("RDS_CALLBACK_DISABLED", "0") == "1",
        "realtimeProcessorConfigured": realtime_stats["processorConfigured"],
        "socketRealtime": SOCKETIO_REALTIME.status(),
    }
