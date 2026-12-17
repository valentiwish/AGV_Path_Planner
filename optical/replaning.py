"""Mode-specific rollback and release rules for optical controllers."""
import passage_order
from planning.conflicts import ConflictDetail, ConflictType, conflict_time
from planning.replan import AGVReplanner as BaseReplanner, AGVState, ReplanResult, _ORIGIN_WAIT, _REPEATED_WAIT_AVOIDANCE
from planning.search import NoPathError
from optical.rds_http_interface_package.planner_settings import NODE_STAY_TIME
from optical.timeline_engine import TimelineEngine
from optical import terminal_occupancy


class AGVReplanner(BaseReplanner):
    optical = True
    timeline_type = TimelineEngine
    terminal = terminal_occupancy
    bypass = staticmethod(passage_order.bypass_visit)
    boundary_reason = "cross: wait at adjustable boundary"

    def __init__(self, map_data, safety_interval=2.0, node_stay_time=NODE_STAY_TIME,
                 timeline_engine=None, region_index=None):
        super().__init__(map_data, safety_interval, node_stay_time, timeline_engine, region_index)

    def _trim_mutual_wait(self, cuts, engine, avoid, passing, yielding,
                          pass_route, pass_index, yield_route, yield_index,
                          overlap, spans, windows):
        # Optical RMS requests only the next station and holds its source until arrival.
        next_station = pass_route.path[pass_index + 1:pass_index + 2]
        if self.resources.contains(next_station, avoid.action_node):
            release = yield_route.arrival_times[yield_index + 1] - overlap
            earliest = engine.departure_after_station_release(
                yielding, yield_index, avoid.action_node, release, self.safety_interval)
            pass_departure = pass_route.leave_times[pass_index]
            if abs(pass_departure - spans[passing][2]) <= 1e-6:
                depart = max(windows[passing][0], earliest)
                if depart >= pass_departure - 1e-6:
                    return {}
                cuts[passing] = (pass_index, depart, pass_departure)
            elif pass_departure - overlap < earliest:
                return {}
        return cuts

    def _resolve_first(self, first_conflict, conflicts, states):
        results = self.handle_conflict(first_conflict, states)
        # Only retry an applied origin wait if ordinary avoidance failed and
        # both next steps still require the other vehicle's boundary lock.
        wait = self._origin_wait
        if (wait is not None and wait.agv_id in states
                and not any(r.status == 'success' and r.strategy != 'keep' for r in results or ())
                and first_conflict.type in (ConflictType.NODE_OPPOSITE, ConflictType.NODE_CROSSING)
                and set(wait.source_conflict_agv_ids) == set(first_conflict.agv_ids)
                and wait.wait_start_time <= conflict_time(first_conflict) <= wait.wait_end_time
                and first_conflict.time_info.get("node_index") is not None
                and self.resources.key(first_conflict.time_info["node_index"]) == self.resources.key(wait.wait_node)):
            other = next(a for a in first_conflict.agv_ids if a != wait.agv_id)
            edges = set(passage_order.locked_steps(self.timeline_engine))
            j = self.timeline_engine.rms_replan_start_indices.get(other, 0)
            if (wait.agv_id, 0, other, j) in edges and (other, j, wait.agv_id, 0) in edges:
                detour = passage_order.bypass_to_goal(self, states[wait.agv_id], wait.priority, 0, NoPathError)
                if detour is not None:
                    detour.source_conflict_id = wait.source_conflict_id
                    detour.source_conflict_agv_ids = wait.source_conflict_agv_ids
                    detour.conflict_start = wait.conflict_start
                    results = [detour]
        return results
