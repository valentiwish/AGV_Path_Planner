# main.py
import sys
from planner_core.planning import group_tasks_by_release_time, plan_routes
from planner_runtime import SolverTiming
from optical import rms_execution_timeline as execution, terminal_occupancy as terminal
from optical.rds_http_interface_package.planner_settings import NODE_STAY_TIME

from optical.astar_module import AStarPlanner, NoPathError
from optical.conflict_module import ConflictDetail, ConflictDetector, ConflictType
from optical.replaning import AGVReplanner, AGVState
from optical.timeline_engine import TimelineEngine, parse_replan_semantics
from optical.output_module import OutputModule
from optical.algorithm_logging import algorithm_log
from optical.replan_logging import replan_active_log


def _review_detector(map_data, candidate):
    return ConflictDetector(map_data, candidate.occupy_ahead, candidate, enable_pair_gate=False)


def main(
        max_iters: int = 8,
        enable_output: bool = True,
        internal_planning_input=None,
        node_stay_time=NODE_STAY_TIME,
        planning_source="active",
        fixed_agv_infos=None,
):
    return plan_routes(sys.modules[__name__], max_iters, enable_output, internal_planning_input,
                       node_stay_time, planning_source, fixed_agv_infos)


def run_planning_internal(internal_planning_input, task_id, original_payload):
    """HTTP-facing in-memory facade for an already validated active request."""
    return main(
        max_iters=100,
        enable_output=False,
        internal_planning_input=internal_planning_input,
    )


if __name__ == "__main__":
    raise SystemExit("Start the HTTP service with start_path_planner.ps1")
