from wireless.rds_http_interface_package import interface_active_planning as active
from wireless.rds_http_interface_package import interface_realtime_snapshot as realtime
from wireless.rds_http_interface_package import interface_socketio_realtime as socket
from copy import deepcopy
import os
import time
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

class _InitialNoPathRecovery:
    """Retry only an initial route-search failure against changed RMS constraints."""

    def __init__(self, task_id, internal, payload):
        self.task_id = task_id
        self.original_payload = deepcopy(payload)
        self.last_key = self._occupancy_key(payload)
        self.candidate_key = None
        self.pending = None
        self.monitor = RealtimeConflictMonitor(
            map_data=internal.map_data, baseline_paths_by_agv={},
            execution_paths_by_agv={}, agv_to_task={}, execute_replan=True,
            verbose=False,
        )

    @staticmethod
    def _occupancy_key(payload):
        data = payload['data']
        return {
            'lockedStations': deepcopy(data['lockedStations']),
            'controlAreas': [
                {field: deepcopy(area.get(field)) for field in (
                    'areaName', 'mapName', 'areaType', 'areaContainPoints',
                    'occupiedStatus', 'robotId',
                )}
                for area in data['controlAreas']
            ],
        }

    def handle_snapshot(self, payload, received_at):
        from wireless.astar_module import NoPathError
        from wireless.rds_http_interface_package.rms_conversion_layer import to_internal_active, build_results_from_context, build_failure_callback
        from wireless.rds_http_interface_package.interface_result_callback import callback_result, planning_failure_info, send_callback_payload
        from wireless.realtime_conflict_monitor import RealtimeMonitorResult
        from types import SimpleNamespace
        import contextlib
        import io

        self.monitor.snapshot_seq += 1
        diagnostics = []
        decision = 'WAITING_INITIAL_PATH'
        started = time.perf_counter()

        def report_failure(exc):
            if self.pending is None:
                return
            try:
                send_callback_payload(build_failure_callback(
                    task_id=self.pending[2]['task_id'],
                    processing_time=f"{int(round((time.perf_counter() - started) * 1000))}ms",
                    info=planning_failure_info(exc),
                ))
                self.pending = None
            except Exception as callback_exc:
                diagnostics.append(f'失败结果回调未保存：{callback_exc}')

        merged = deepcopy(self.original_payload)
        # Only current occupancy updates the retained initial planning input.
        for field in ('lockedStations', 'controlAreas'):
            merged['data'][field] = deepcopy(payload['data'][field])
        key = self._occupancy_key(merged)
        try:
            if self.pending is not None:
                merged, received_at, scope = self.pending
            elif self.candidate_key == key:
                internal = to_internal_active(merged, active_plan_received_at=received_at)
                scope = self.monitor._notify_replan_start(
                    SimpleNamespace(map_data=internal.map_data),
                    [r['id'] for r in internal.robots_data], diagnostics,
                    phase='INITIAL_NO_PATH',
                )
                if scope is not None:
                    self.pending = (deepcopy(merged), received_at, scope)
            elif key != self.last_key:
                self.last_key = deepcopy(key)
                self.candidate_key = None
                internal = to_internal_active(merged, active_plan_received_at=received_at)
                with contextlib.redirect_stdout(io.StringIO()):
                    run_planning_internal(internal, self.task_id, merged)
                self.candidate_key = deepcopy(key)
                decision = 'WAITING_SCOPE_SNAPSHOT'
            if self.pending is not None:
                internal = to_internal_active(merged, active_plan_received_at=received_at,
                                              task_id=scope['task_id'])
                with contextlib.redirect_stdout(io.StringIO()):
                    context = run_planning_internal(internal, scope['task_id'], merged)
                inner = build_results_from_context(merged, context)
                callback_result(task_id=scope['task_id'], active_payload=merged,
                                inner_results=inner, processing_time='0ms', status='success')
                from wireless.rms_execution_timeline import passage_session
                passage_session.accept(context['timeline_engine'], inner)
                _configure_realtime_monitor(scope['task_id'], context, merged)
                self.pending = None
                decision = 'REPLAN_SUCCESS'
        except NoPathError as exc:
            self.candidate_key = None
            diagnostics.append(str(exc))
            report_failure(exc)
        except Exception as exc:
            decision = 'ERROR'
            diagnostics.append(f'{type(exc).__name__}: {exc}')
            report_failure(exc)
            if self.pending is None:
                self.last_key = None
                self.candidate_key = None
        return RealtimeMonitorResult(
            snapshot_seq=self.monitor.snapshot_seq, received_at=float(received_at),
            decision=decision, needs_replan=decision != 'REPLAN_SUCCESS',
            realtime_states={}, conflicts=[], replan_results=[], baseline_paths={},
            execution_paths={}, node_windows={}, edge_windows={},
            diagnostics=diagnostics, payload=deepcopy(payload),
        )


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
