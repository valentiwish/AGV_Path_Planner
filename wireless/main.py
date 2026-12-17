"""Bind wireless execution rules to the shared algorithm."""
from planning.cycle import PlanningMode, group_tasks_by_release_time, solve
from wireless import rms_execution_timeline
from wireless.terminal_occupancy import plan_terminal_passage
from wireless.rds_http_interface_package.planner_settings import NODE_STAY_TIME

from wireless.astar_module import AStarPlanner, NoPathError
from wireless.conflict_module import ConflictDetail, ConflictDetector, ConflictType
from wireless.replaning import AGVReplanner, AGVState
from wireless.timeline_engine import TimelineEngine, parse_replan_semantics
from wireless.output_module import OutputModule
from wireless.algorithm_logging import algorithm_log
from wireless.replan_logging import replan_active_log

MODE = PlanningMode(TimelineEngine, ConflictDetector, AGVReplanner, AGVState, OutputModule,
                    rms_execution_timeline, plan_terminal_passage, algorithm_log, replan_active_log)


def main(max_iters=8, enable_output=True, internal_planning_input=None,
         node_stay_time=NODE_STAY_TIME, planning_source="active", fixed_agv_infos=None):
    scope = None
    if planning_source == "active" and internal_planning_input is not None:
        scope = internal_planning_input.map_data.get("rms_context", {}).get("active_scope")
    return solve(MODE, max_iters, enable_output, internal_planning_input,
                 node_stay_time, planning_source, fixed_agv_infos, active_scope=scope)


def run_planning_internal(internal_planning_input, task_id, original_payload):
    """HTTP-facing in-memory facade for an already validated active request."""
    return main(
        max_iters=100,
        enable_output=False,
        internal_planning_input=internal_planning_input,
    )


if __name__ == "__main__":
    raise SystemExit("Start the HTTP service with start_path_planner.ps1")
