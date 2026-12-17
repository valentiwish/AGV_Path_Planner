"""Mode-specific rollback and release rules for wireless controllers."""
import passage_order
from planning.conflicts import ConflictDetail, ConflictType, conflict_time
from planning.replan import AGVReplanner as BaseReplanner, AGVState, ReplanResult, _ORIGIN_WAIT, _REPEATED_WAIT_AVOIDANCE
from planning.search import NoPathError
from wireless.rds_http_interface_package.planner_settings import NODE_STAY_TIME
from wireless.timeline_engine import TimelineEngine
from wireless import terminal_occupancy


class AGVReplanner(BaseReplanner):
    optical = False
    timeline_type = TimelineEngine
    terminal = terminal_occupancy
    bypass = staticmethod(passage_order.bypass_to_goal)
    boundary_reason = "cross: wait at adjustable boundary before priority reversal"

    def __init__(self, map_data, safety_interval=2.0, node_stay_time=NODE_STAY_TIME,
                 timeline_engine=None, region_index=None):
        super().__init__(map_data, safety_interval, node_stay_time, timeline_engine, region_index)

    def _trim_mutual_wait(self, cuts, engine, avoid, passing, yielding,
                          pass_route, pass_index, yield_route, yield_index,
                          overlap, spans, windows):
        # Only the residual wait from this encounter can be shortened further.
        ahead = pass_route.path[pass_index + 1:pass_index + 1 + engine.occupy_ahead]
        pass_departure = pass_route.leave_times[pass_index]
        if self.resources.contains(ahead, avoid.action_node) and abs(pass_departure - spans[passing][2]) <= 1e-6:
            release = yield_route.unlock_times[yield_index] - overlap
            depart = max(windows[passing][0], release + self.safety_interval)
            if depart < pass_departure - overlap:
                cuts[passing] = (pass_index, depart, pass_departure)
        return cuts

    def _resolve_first(self, first_conflict, conflicts, states):
        # Continue an origin wait only when rechecking the applied timeline confirms
        # the same pair still meets head-on at that start during the wait.
        wait = self._origin_wait
        self._origin_wait = None
        results = []
        if (wait is not None and wait.agv_id in states
                and first_conflict.type in (ConflictType.NODE_OPPOSITE, ConflictType.REGION)
                and set(first_conflict.agv_ids) == set(wait.source_conflict_agv_ids)
                and wait.wait_start_time <= conflict_time(first_conflict) <= wait.wait_end_time):
            blocked = any(c.type == ConflictType.NODE_OPPOSITE
                          and set(c.agv_ids) == set(first_conflict.agv_ids)
                          and self.resources.key(c.time_info["node_index"]) == self.resources.key(wait.action_node)
                          and abs(conflict_time(c) - conflict_time(first_conflict)) <= 1e-6
                          for c in conflicts)
            if blocked:
                self._origin_wait = wait  # Don't repeat a failed wait if no bypass exists.
                bypass = passage_order.bypass_to_goal(self, states[wait.agv_id], wait.priority, 0, NoPathError)
                if bypass is not None:
                    # Replace the original decision, including its unissued trial delay.
                    bypass.source_conflict_id = wait.source_conflict_id
                    bypass.source_conflict_agv_ids = wait.source_conflict_agv_ids
                    bypass.conflict_start = wait.conflict_start
                    results = [bypass]
        if not results:
            results = self.handle_conflict(first_conflict, states)
        return results
