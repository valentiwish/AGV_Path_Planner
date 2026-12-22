from dataclasses import dataclass, field, replace
from wireless.rds_http_interface_package.planner_settings import NODE_STAY_TIME
from collections import deque
from typing import Dict, List, Tuple, Optional
import numpy as np
from planner_runtime import timed_solver_method
import passage_order
from wireless.conflict_module import ConflictDetail, ConflictType
from wireless.timeline_engine import TimelineEngine, AGVStateAtTime
from wireless.astar_module import AStarPlanner, NoPathError
from planner_core.replaning import BaseAGVReplanner, AGVState, ReplanResult, _ORIGIN_WAIT, _REPEATED_WAIT_AVOIDANCE


class AGVReplanner(BaseAGVReplanner):
    """WiFi implementation with communication-specific behavior."""
    def __init__(self, map_data: Dict, safety_interval: float = 2.0, node_stay_time: float = NODE_STAY_TIME,
                 timeline_engine: Optional[TimelineEngine] = None, region_index: Optional[Dict] = None):
        self.map_data = map_data
        self.rows = map_data["rows"]
        self.cols = map_data["cols"]
        self.total = self.rows * self.cols
        self.safety_interval = safety_interval
        self.node_stay_time = node_stay_time
        self.timeline_engine = timeline_engine or TimelineEngine(map_data, occupy_ahead=2)
        self.resources = self.timeline_engine.resources
        self.planner = AStarPlanner(map_data)

        # 只读映射注入（由外部统一构建）
        region_index = region_index or {}
        self.node_to_control_region = region_index.get("node_to_control_region", {})
        self.control_region_to_nodes = region_index.get("control_region_to_nodes", {})
        self.node_to_forbidden_zone = region_index.get("node_to_forbidden_zone", {})
        self.forbidden_zone_to_nodes = region_index.get("forbidden_zone_to_nodes", {})
        self.forbidden_nodes = set(region_index.get("forbidden_nodes", []))
        self.elevator_state_by_agv_id: Dict[int, int] = {}
        self._occurrence_cache: Dict[Tuple[int, ...], Tuple[Tuple[int, int], ...]] = {}
        self._origin_wait = None
        self._local_conflict_history = deque(maxlen=18)
        self._local_oscillating_pairs = set()
        self._active_local_yield_order: Dict[Tuple[int, int], Dict] = {}

    @timed_solver_method("rollback_plan")
    def generate_rollback_avoidance_plan(
            self,
            s: AGVState,
            st_low: AGVStateAtTime,
            priority: str,
            reason: str,
            high_agv: Optional[AGVState] = None,
            conflict: Optional[ConflictDetail] = None
    ) -> ReplanResult:
        """Rollback avoidance after normal local avoidance fails."""
        action_node = self.get_action_node(st_low)
        if action_node is None:
            return self._mk_result(
                agv_id=s.agv_id, priority=priority, strategy="reroute", status="failed",
                feasible=False, requested_strategy="rollback", wait_time=0.0, new_path=s.path[:],
                action_node=None, action_occurrence=None, wait_node=None, yield_node=None,
                yield_occurrence=None, resume_node=None, resume_occurrence=None, resume_action_time=None,
                reason="rollback failed: action_node unavailable"
            )

        action_idx = self._path_index_for_state_action(s.path, st_low, int(action_node))
        if action_idx is None:
            return self._mk_result(
                agv_id=s.agv_id, priority=priority, strategy="reroute", status="failed",
                feasible=False, requested_strategy="rollback", wait_time=0.0, new_path=s.path[:],
                action_node=action_node, action_occurrence=None, wait_node=None, yield_node=None,
                yield_occurrence=None, resume_node=action_node, resume_occurrence=None, resume_action_time=None,
                reason="rollback failed: action occurrence unavailable"
            )

        high_path = high_agv.path if high_agv is not None else []
        high_id = high_agv.agv_id if high_agv is not None else None
        low_ref = self._extract_conflict_path_index(conflict, s.agv_id) if conflict is not None else None
        high_ref = self._extract_conflict_path_index(conflict, high_id) if high_id is not None else None
        if low_ref is None:
            low_ref = action_idx

        overlap_nodes = self._opposite_overlap_segment_nodes(
            low_path=s.path,
            high_path=high_path or [],
            low_ref_idx=low_ref,
            high_ref_idx=high_ref,
            action_node=action_node
        )
        if not overlap_nodes:
            overlap_nodes = {int(action_node)}

        t_conf = float(conflict.time_info.get("conflict_start", 0.0)) if conflict is not None and conflict.time_info else 0.0
        low_ready = self.timeline_engine.low_ready_time_from_state(st_low) if self.timeline_engine is not None else 0.0
        low_action_start = t_conf + float(low_ready)

        wait_before_rollback = int(action_node) not in overlap_nodes and not (
            conflict and conflict.time_info.get("terminal_head_on")
        )
        # With both starts inside the opposing segment, waiting at either start blocks the other.
        if (action_idx == 0 and high_path and action_node in overlap_nodes
                and high_path[0] != action_node and high_path[0] in overlap_nodes
                and not self.timeline_engine.rms_replan_start_indices.get(high_id, 0)
                and self.timeline_engine.timelines[high_id].leave_times[0] > low_action_start):
            from wireless.terminal_occupancy import disjoint_terminal_detour
            entry = s.path.index(high_path[0])
            detour = disjoint_terminal_detour(self, s.agv_id, high_id, {s.agv_id: s}, conflict,
                                              opposing_edge=s.path[entry - 1:entry + 1])
            if detour is not None:
                detour.reason = 'rollback: bypass mutually blocked starts'
                return detour
        retry = action_idx == 0 and self._origin_wait is not None and self._origin_wait.agv_id == s.agv_id
        if (wait_before_rollback or action_idx == 0) and not retry:
            high_clear = self._high_leave_overlap_time(high_agv, overlap_nodes, high_ref)
            if high_clear is None:
                high_clear = t_conf
            wait_start = float(low_action_start)
            wait_end = max(wait_start, float(high_clear) + float(self.safety_interval))
            return self.generate_wait_plan(
                s=s,
                priority=priority,
                action_node=int(action_node),
                start_t=wait_start,
                end_t=wait_end,
                reason=("rollback: action_node outside overlap_segment, wait before rollback"
                        if wait_before_rollback else _ORIGIN_WAIT),
                action_occurrence=self._occurrence_at_index(s.path, action_idx)
            )

        if action_idx <= 0:
            return self._mk_result(
                agv_id=s.agv_id, priority=priority, strategy="reroute", status="failed",
                feasible=False, requested_strategy="rollback", wait_time=0.0, new_path=s.path[:],
                action_node=action_node, action_occurrence=self._occurrence_at_index(s.path, action_idx),
                wait_node=None, yield_node=None, yield_occurrence=None,
                resume_node=action_node, resume_occurrence=None, resume_action_time=None,
                reason="rollback failed: no original-path node before action_node"
            )

        chosen = None
        rejected_reasons = []
        original = [int(x) for x in (getattr(s, "original_path", None) or [])]
        original_entry_idx, rollback_entry_path = self._rollback_original_entry(s, int(action_node), action_idx)
        if original_entry_idx == 0 and action_idx > 0:
            # A temporary maneuver may have a reversible approach before the task start.
            original = s.path
            s = replace(s, original_path=original)
            original_entry_idx, rollback_entry_path = action_idx, [action_node]
        if original and original_entry_idx is not None and original_entry_idx > 0 and rollback_entry_path:
            for original_rollback_idx in range(int(original_entry_idx) - 1, -1, -1):
                to_rollback_path = list(rollback_entry_path) + list(reversed(original[original_rollback_idx:original_entry_idx]))
                if not self._reverse_edges_enabled_for_nodes(to_rollback_path):
                    break
                rollback_node = int(original[original_rollback_idx])
                if rollback_node in overlap_nodes:
                    rollback_go_time = self._path_travel_time(to_rollback_path, st_low.speed)
                    if not np.isfinite(rollback_go_time):
                        rollback_go_time = 0.0
                    yield_node, err = self.find_rollback_yield_neighbor(
                        rollback_node=rollback_node,
                        high_path=high_path,
                        overlap_nodes=overlap_nodes,
                        high_ref_idx=high_ref,
                        rollback_arrival_time=low_action_start + float(rollback_go_time),
                        speed=st_low.speed,
                        low_agv_id=s.agv_id
                    )
                    if yield_node is None:
                        rejected_reasons.append(f"{rollback_node}:{err}")
                        continue
                    chosen = ("yield_original", original_rollback_idx, rollback_node, int(yield_node))
                    break
                # In a crossing only an already committed approach fixes the other vehicle's order.
                if (low_ref < len(s.path) - 1 and high_ref is not None
                        and (conflict.type == ConflictType.NODE_OPPOSITE
                             or high_ref <= self.timeline_engine.rms_replan_start_indices.get(high_id, 0))
                        and self.resources.contains(high_path[high_ref:], rollback_node)):
                    lead = self.timeline_engine.timelines[high_id]
                    start = low_action_start + self._path_travel_time(to_rollback_path, st_low.speed)
                    clear = self._high_leave_overlap_time(high_agv, overlap_nodes, high_ref)
                    end = (t_conf if clear is None else clear) + self.safety_interval
                    if end > start and any(w.path_index >= high_ref and w.start <= end and w.end >= start
                            for w in self.resources.windows_at(lead.node_windows, rollback_node)):
                        if chosen is None:
                            chosen = ("wait_original", original_rollback_idx, rollback_node, None)
                        continue
                chosen = ("wait_original", original_rollback_idx, rollback_node, None)
                break

        if chosen is None:
            bypass = passage_order.bypass_to_goal(self, s, priority, action_idx, NoPathError)
            if bypass is not None:
                return bypass
            detail = "; ".join(rejected_reasons[:6])
            return self._mk_result(
                agv_id=s.agv_id, priority=priority, strategy="reroute", status="failed",
                feasible=False, requested_strategy="rollback", wait_time=0.0, new_path=s.path[:],
                action_node=action_node,
                action_occurrence=self._node_occurrence_in_path(s.path, action_node, prefer_index=action_idx),
                wait_node=None, yield_node=None, yield_occurrence=None,
                resume_node=action_node, resume_occurrence=None, resume_action_time=None,
                reason=f"rollback failed: no valid original-path rollback node/yield node. {detail}"
            )

        mode, rollback_idx, rollback_node, yield_node = chosen
        action_occ = self._node_occurrence_in_path(s.path, action_node, prefer_index=action_idx)

        can_stop_short = (conflict is not None
                          and conflict.type in (ConflictType.NODE_OPPOSITE, ConflictType.NODE_CROSSING)
                          and not conflict.time_info.get("terminal_head_on"))
        if mode == "wait_original":
            # Only an unissued approach can stop short. An opposite edge
            # requiring a spatial maneuver still uses the selected retreat.
            boundary = self.timeline_engine.rms_replan_start_indices.get(s.agv_id, 0)
            idx = next((i for i in range(action_idx-1,boundary-1,-1)
                        if s.path[i] == rollback_node), None)
            if idx is not None:
                start = self.timeline_engine.timelines[s.agv_id].leave_times[idx]
                clear = self._high_leave_overlap_time(high_agv, overlap_nodes, high_ref)
                end = (t_conf if clear is None else clear) + self.safety_interval
                # A vehicle queued behind this issued turnout cannot force its holder out and back.
                engine = self.timeline_engine
                free = self._node_reservation_free_for_yield(rollback_node, start, end, s.agv_id)[0]
                if (not free and high_ref is not None and idx == boundary == action_idx - 1
                        and conflict.time_info.get("terminal_head_on") and not self.resources.contains(high_path, rollback_node)):
                    locks = list(passage_order.locked_steps(engine))
                    queued = {b for b, _, a, j in locks if a == s.agv_id and j == idx}
                    free = (queued and not passage_order.blocked_chain(locks, s.agv_id, idx, high_id, high_ref)
                            and all(w.agv_id in queued or w.agv_id == s.agv_id or w.end < start or w.start > end
                                    for w in self.resources.windows_at(engine.node_occupy, rollback_node)))
                if (end > start and high_ref is not None
                        and free
                        and self._control_region_free_for_yield(rollback_node, start,
                            s.agv_id, start_time=start, end_time=end)[0]):
                    return self.generate_wait_plan(s, priority, rollback_node, start, end,
                        'wait before entering the unissued rollback section',
                        action_occurrence=self._occurrence_at_index(s.path, idx))
        direct = None
        if mode == "yield_original":
            rollback_leg = list(rollback_entry_path) + list(reversed(original[rollback_idx:int(original_entry_idx)]))
            high_clear, release_index = self._high_leave_node_time(high_agv, rollback_node, high_ref, with_visit=True) or (None, None)
            # The proposed rollback may return to an earlier adjustable visit.
            hold = action_idx - len(rollback_leg)
            if (hold >= self.timeline_engine.rms_replan_start_indices.get(s.agv_id, 0)
                    and s.path[hold] == yield_node and release_index is not None
                    and s.path[hold+1:action_idx+1] == rollback_leg[::-1]):
                start = self.timeline_engine.timelines[s.agv_id].leave_times[hold]
                end = high_clear + self.safety_interval
                if (start < end and np.isfinite(end)
                        and self._node_reservation_free_for_yield(yield_node, start, end, s.agv_id)[0]
                        and self._control_region_free_for_yield(yield_node, start, s.agv_id, start, end)[0]):
                    return self.generate_wait_plan(s, priority, yield_node, start, end,
                        'hold before the unissued return', self._occurrence_at_index(s.path, hold))
            if can_stop_short:
                direct = passage_order.direct_rollback_start(
                    self, s, action_idx, rollback_leg, yield_node, high_id, release_index)
            if direct is not None:
                action_idx, action_node = direct, rollback_node
                action_occ = self._occurrence_at_index(s.path, direct)
                low_action_start = self.timeline_engine.timelines[s.agv_id].leave_times[direct]
                high_clear = self.timeline_engine.timelines[high_id].unlock_times[release_index]
                rollback_leg = [rollback_node]
                original_entry_idx, rollback_entry_path = rollback_idx, rollback_leg
            new_path = self.build_rollback_avoidance_path_from_original(
                s, action_idx, int(original_entry_idx), rollback_idx, int(yield_node), rollback_entry_path
            )
            to_wait_path = rollback_leg + [int(yield_node)]
            back_path = [int(yield_node), int(rollback_node)]
            go_time = self._path_travel_time(to_wait_path, st_low.speed)
            back_time = self._path_travel_time(back_path, st_low.speed)
            if not np.isfinite(go_time):
                go_time = 0.0
            if not np.isfinite(back_time):
                back_time = 0.0
            wait_start = low_action_start + float(go_time)
            if high_clear is None:
                high_clear = t_conf
            wait_end = max(wait_start, float(high_clear) + float(self.safety_interval))
            wait_node = int(yield_node)
            resume_action_time = wait_end + float(back_time)
            maneuver_time = float(go_time) + float(back_time)
            reason_text = f"rollback: back to {rollback_node}, yield at {yield_node}, resume at rollback_node"
        else:
            new_path = self.build_rollback_wait_path_from_original(
                s, action_idx, int(original_entry_idx), rollback_idx, rollback_entry_path
            )
            to_wait_path = list(rollback_entry_path) + list(reversed(original[rollback_idx:int(original_entry_idx)]))
            go_time = self._path_travel_time(to_wait_path, st_low.speed)
            if not np.isfinite(go_time):
                go_time = 0.0
            wait_start = low_action_start + float(go_time)
            high_clear, release_index = self._high_leave_overlap_time(high_agv, overlap_nodes, high_ref, with_visit=True) or (None, None)
            if high_clear is None:
                high_clear = t_conf
            wait_end = max(wait_start, float(high_clear) + float(self.safety_interval))
            wait_node = int(rollback_node)
            resume_action_time = wait_end
            maneuver_time = float(go_time)
            yield_node = None
            reason_text = f"rollback: left overlap_segment, wait at {rollback_node}, resume original path"

        yield_idx = None
        resume_idx = None
        if mode == "yield_original":
            for j in range(action_idx + 1, len(new_path)):
                if int(new_path[j]) == int(yield_node):
                    yield_idx = j
                    break
            if yield_idx is not None:
                for j in range(yield_idx + 1, len(new_path)):
                    if int(new_path[j]) == int(rollback_node):
                        resume_idx = j
                        break
        else:
            for j in range(action_idx + 1, len(new_path)):
                if int(new_path[j]) == int(rollback_node):
                    resume_idx = j
                    break

        wait_dur = max(0.0, float(wait_end) - float(wait_start))
        yield_occ = self._occurrence_at_index(new_path, yield_idx) if yield_idx is not None else None
        resume_occ = self._occurrence_at_index(new_path, resume_idx) if resume_idx is not None else None

        result = self._mk_result(
            agv_id=s.agv_id, priority=priority, strategy="reroute", status="success",
            feasible=True, requested_strategy="rollback", wait_time=wait_dur, new_path=new_path,
            action_node=action_node, action_occurrence=action_occ, wait_node=wait_node,
            yield_node=yield_node, yield_occurrence=yield_occ,
            wait_start_time=wait_start, wait_end_time=wait_end,
            yield_maneuver_time=maneuver_time,
            yield_wait_time=wait_dur,
            yield_total_extra_time=maneuver_time + wait_dur,
            resume_node=rollback_node, resume_occurrence=resume_occ, resume_action_time=resume_action_time,
            reason=reason_text
        )
        if direct is not None:
            result.effective_time = low_action_start
            result.reason = f"rollback: yield directly from {rollback_node} at {yield_node}"
        if release_index is not None:
            result.rollback_release = (high_id, tuple(self.timeline_engine.timelines[high_id].path), release_index)
        return result

    @timed_solver_method("local_reroute")
    def generate_local_reroute_plan(
            self,
            s: AGVState,
            st_low: AGVStateAtTime,
            priority: str,
            reason: str,
            high_agv: Optional[AGVState] = None,
            conflict: Optional[ConflictDetail] = None,
            require_high_pass_yield_before_resume: bool = False,
            strict_action_node_pass: bool = False
    ) -> ReplanResult:
        action_node = self.get_action_node(st_low)
        if action_node is None:
            return self._mk_result(
                agv_id=s.agv_id,
                priority=priority,
                strategy="reroute",
                status="failed",
                feasible=False,
                requested_strategy="reroute",
                wait_time=0.0,
                new_path=s.path[:],
                action_node=None,
                action_occurrence=None,
                wait_node=None,
                yield_node=None,
                yield_occurrence=None,
                wait_start_time=None,
                wait_end_time=None,
                yield_maneuver_time=0.0,
                yield_wait_time=0.0,
                yield_total_extra_time=0.0,
                resume_node=None,
                resume_action_time=None,
                reason="无法确定action_node，reroute失败"
            )

        high_path = high_agv.path if high_agv is not None else []
        # A clear action node already yields the passage; try waiting before moving away.
        if (high_agv is not None and conflict is not None and not conflict.time_info.get("terminal_head_on")
                and reason != _REPEATED_WAIT_AVOIDANCE and self._can_actively_yield(s.agv_id)):
            high_ref = self._extract_conflict_path_index(conflict, high_agv.agv_id)
            future_nodes = self._high_priority_future_nodes_by_time(
                high_path, high_agv.agv_id, conflict, high_ref)
            if int(action_node) not in future_nodes:
                timeline = self.timeline_engine.timelines[s.agv_id]
                action_idx = self._path_index_for_state_action(s.path, st_low, int(action_node))
                boundary = self.timeline_engine.rms_replan_start_indices.get(s.agv_id, 0)
                if action_idx is not None and action_idx >= boundary:
                    start, end = self._wait_window_from_conflict(conflict, high_agv.agv_id, st_low)
                    start = max(float(start), float(timeline.leave_times[action_idx]))
                    if end > start + 1e-6:
                        node_free, _ = self._node_reservation_free_for_yield(
                            action_node, start, end, s.agv_id)
                        region_free, _ = self._control_region_free_for_yield(
                            action_node, start, s.agv_id, start_time=start, end_time=end)
                        if node_free and region_free:
                            return self.generate_wait_plan(
                                s, priority, action_node, start, end,
                                reason="local avoidance: wait at clear action node",
                                action_occurrence=self._occurrence_at_index(s.path, action_idx))
        conflict_start = self._conflict_start_time(conflict)
        departure = self.timeline_engine.local_yield_departure(st_low, conflict_start)
        if (reason == _REPEATED_WAIT_AVOIDANCE and st_low.current_position_type == "node"
                and st_low.path_index == 0 and not conflict.time_info.get("deadlock")
                and self.timeline_engine.map_data.get('rms_context', {}).get('realtime_replan')):
            departure = max(departure, conflict_start)
        yield_node, err = self.find_local_yield_neighbor(
            action_node,
            high_path,
            st_low,
            conflict=conflict,
            high_agv_id=(high_agv.agv_id if high_agv is not None else None),
            low_agv_id=s.agv_id,
            low_original_path=getattr(s, "original_path", None),
            action_leave_time=departure
        )
        if yield_node is None:
            # action-node 无可避让点时，不再降级等待，改为后退避让。
            # 若后退也找不到可行节点，则返回 failed 并由上层/调度系统处理。
            return self.generate_rollback_avoidance_plan(
                s=s, st_low=st_low, priority=priority,
                reason=f"避让失败，尝试后退避让: {err}",
                high_agv=high_agv, conflict=conflict
            )

        return self._local_turnout_result(s, st_low, priority, reason, high_agv, conflict,
            require_high_pass_yield_before_resume, strict_action_node_pass, action_node, yield_node, departure)

    def _local_turnout_result(self, s, st_low, priority, reason, high_agv, conflict,
                              require_high_pass_yield_before_resume, strict_action_node_pass,
                              action_node, yield_node, departure, release=None):
        # 构建局部避让后新路径
        new_path = self.build_local_detour_and_return_path(s, st_low, action_node, yield_node)

        # 机动时间：action->yield->action
        go_time = self.timeline_engine.move_time(action_node, yield_node, st_low.speed)
        if not np.isfinite(go_time):
            go_time = 0.0

        if self._edge_enabled(yield_node, action_node):
            back_time = self.timeline_engine.move_time(yield_node, action_node, st_low.speed)
            if not np.isfinite(back_time):
                back_time = go_time
        else:
            back_time = go_time

        maneuver_time = max(0.0, go_time + back_time)

        # 关键：occurrence 必须绑定实际 action/yield 位置，不能只取节点第一次出现。
        # action_node 优先按 st_low 对应的动作位置定位；yield_node 是插入在 action 后的避让点，
        # 若重复出现则优先取 action 之后最近的那个。
        action_prefer_idx = st_low.path_index if st_low.current_position_type == "node" else st_low.path_index + 1
        action_occ = self._node_occurrence_in_path(new_path, action_node, prefer_index=action_prefer_idx)
        if action_occ is None and sum(1 for n in new_path if int(n) == int(action_node)) == 1:
            action_occ = self._node_occurrence_in_path(new_path, action_node)

        yield_occ = None
        try:
            occ_list = self._build_occ_list(new_path)
            action_candidates = [i for i, (n, _) in enumerate(occ_list) if int(n) == int(action_node)]
            # 选择靠近动作位置的 action index，用于确定其后的 yield occurrence
            if action_candidates:
                ai = min(action_candidates, key=lambda i: abs(i - int(action_prefer_idx)))
                for j in range(ai + 1, len(occ_list)):
                    if int(occ_list[j][0]) == int(yield_node):
                        yield_occ = int(occ_list[j][1])
                        break
            if yield_occ is None and sum(1 for n in new_path if int(n) == int(yield_node)) == 1:
                yield_occ = self._node_occurrence_in_path(new_path, yield_node)
        except Exception:
            yield_occ = self._node_occurrence_in_path(new_path, yield_node)

        resume_occ = None
        try:
            occ_list2 = self._build_occ_list(new_path)
            if action_occ is not None:
                seen_action = 0
                for jj, (nn, oo) in enumerate(occ_list2):
                    if int(nn) == int(action_node):
                        seen_action += 1
                        if seen_action > int(action_occ):
                            resume_occ = int(oo)
                            break
            if resume_occ is None:
                for jj, (nn, oo) in enumerate(occ_list2):
                    if jj > int(action_prefer_idx) and int(nn) == int(action_node):
                        resume_occ = int(oo)
                        break
        except Exception:
            resume_occ = None

        res = self._mk_result(
            agv_id=s.agv_id,
            priority=priority,
            strategy="reroute",
            status="success",
            feasible=True,
            requested_strategy="reroute",
            wait_time=0.0,
            new_path=new_path,
            action_node=action_node,
            action_occurrence=action_occ,
            wait_node=yield_node,
            yield_node=yield_node,
            yield_occurrence=yield_occ,
            wait_start_time=None,
            wait_end_time=None,
            yield_maneuver_time=maneuver_time,
            yield_wait_time=0.0,
            yield_total_extra_time=maneuver_time,
            resume_node=action_node,
            resume_occurrence=resume_occ,
            resume_action_time=None,
            reason=reason
        )

        # 若需要“高优先级通过后再恢复”，则补充等待窗口
        if require_high_pass_yield_before_resume and high_agv is not None and conflict is not None:
            ws, we, ra, _, _ = self.timeline_engine.calc_wait_until_high_pass_yield_or_action(
                conflict_time_info=conflict.time_info,
                high_agv_id=high_agv.agv_id,
                action_node=action_node,
                yield_node=yield_node,
                low_speed=st_low.speed,
                safety_interval=self.safety_interval,
                strict_action_node=strict_action_node_pass,
                action_departure=departure
            )
            hold = action_prefer_idx - 1
            rollback = getattr(self.timeline_engine, "rollback_priority_registry", {}).get(s.agv_id)
            if (reason != _REPEATED_WAIT_AVOIDANCE
                    and hold >= self.timeline_engine.rms_replan_start_indices.get(s.agv_id, 0)
                    and hold > 0 and s.path[hold-1:hold+1] == [action_node, yield_node]
                    and ((rollback and rollback["resume_node"] == action_node
                          and rollback["source_conflict_id"] == conflict.conflict_id)
                         or {self.timeline_engine.timelines[a].path[g]
                             for a, b, i, g in passage_order.live(self.timeline_engine)
                             if b == s.agv_id and i == hold} == {action_node})):
                start = self.timeline_engine.timelines[s.agv_id].leave_times[hold]
                if (start < we and self._node_reservation_free_for_yield(yield_node, start, we, s.agv_id)[0]
                        and self._control_region_free_for_yield(yield_node, start, s.agv_id, start, we)[0]):
                    return self.generate_wait_plan(s, priority, yield_node, start, we,
                        'hold before the unissued return', self._occurrence_at_index(s.path, hold))
            if departure < self._conflict_start_time(conflict):
                res.effective_time = departure
            if release is not None:
                we = ra = max(we, release)
            res.wait_start_time = ws
            res.wait_end_time = we
            res.resume_action_time = ra
            res.yield_wait_time = max(0.0, float(we) - float(ws))
            res.yield_total_extra_time = float(res.yield_maneuver_time) + float(res.yield_wait_time)
            res.wait_time = res.yield_wait_time

        return res

    # ===== 单冲突处理 =====
    def handle_head_on_conflict(
            self,
            c: ConflictDetail,
            high_agv: AGVState,
            low_agv: AGVState,
            st_high: AGVStateAtTime,
            st_low: AGVStateAtTime
    ) -> ReplanResult:
        conflict_node = int(c.time_info.get("node_index", -1))
        action = self.get_action_node(st_low)
        boundary = self.timeline_engine.rms_replan_start_indices.get(low_agv.agv_id, 0)
        if action is not None and self._can_actively_yield(low_agv.agv_id):
            index = self._path_index_for_state_action(low_agv.path, st_low, action)
            high_index = st_high.path_index
            if (index is not None and index >= boundary and 0 <= high_index < len(high_agv.path)
                    and not self.resources.contains(high_agv.path[high_index:], action)):
                start, end = self.timeline_engine.wait_window_by_conflict_info(
                    c.time_info, high_agv.agv_id, self.timeline_engine.low_ready_time_from_state(st_low),
                    self.safety_interval)
                if end > start + 1e-6:
                    return self.generate_wait_plan(
                        low_agv, "low", action, start, end,
                        reason="head_on: action outside remaining priority route",
                        action_occurrence=self._occurrence_at_index(low_agv.path, index))
        if c.time_info.get("terminal_head_on"):
            boundary = self.timeline_engine.rms_replan_start_indices.get(low_agv.agv_id, 0)
            if self.resources.contains(low_agv.path[boundary:], high_agv.path[-1]):
                from wireless.terminal_occupancy import disjoint_terminal_detour
                index = self._extract_conflict_path_index(c, low_agv.agv_id)
                # The through vehicle leaves the station along the opposing edge;
                # the destination vehicle enters it along that edge.
                entry = min(index, len(low_agv.path) - 2)
                detour = disjoint_terminal_detour(
                    self, low_agv.agv_id, high_agv.agv_id, {low_agv.agv_id: low_agv}, c,
                    opposing_edge=low_agv.path[entry:entry + 2])
                if detour is not None:
                    return detour
        # Wait before entering the shared route when the issued prefix permits it.
        timeline = self.timeline_engine.timelines.get(low_agv.agv_id)
        if (conflict_node >= 0 and timeline is not None and not c.time_info.get("terminal_head_on")
                and self._can_actively_yield(low_agv.agv_id)):
            boundary = int(self.timeline_engine.rms_replan_start_indices.get(low_agv.agv_id, 0))
            conflict_index = self._extract_conflict_path_index(c, low_agv.agv_id)
            action_index = st_low.path_index + int(st_low.current_position_type == "edge")
            if (0 <= boundary < len(timeline.path) and boundary <= action_index
                    and conflict_index is not None and boundary < conflict_index):
                wait_node = timeline.path[boundary]
                others = [t for aid, t in self.timeline_engine.timelines.items()
                          if aid != low_agv.agv_id]
                # Do not wait in another route, or behind another vehicle's goal.
                if (all(not self.resources.contains(t.path, wait_node) for t in others)
                        and all(not t.path or not self.resources.contains(timeline.path[boundary + 1:], t.path[-1])
                                for t in others)):
                    start = float(timeline.leave_times[boundary])
                    _, end = self.timeline_engine.wait_window_by_conflict_info(
                        c.time_info, high_agv.agv_id, 0.0, self.safety_interval)
                    if end > start + 1e-6:
                        return self.generate_wait_plan(
                            low_agv, "low", wait_node, start, end,
                            reason="head_on: wait at adjustable boundary before shared route",
                            action_occurrence=self._occurrence_at_index(timeline.path, boundary))
        if conflict_node < 0:
            action_node = self.get_action_node(st_low)
            low_ready = self.timeline_engine.low_ready_time_from_state(st_low)
            ws, we = self.timeline_engine.wait_window_by_conflict_info(
                c.time_info, high_agv.agv_id, low_ready, self.safety_interval
            )
            return self.generate_wait_plan(
                s=low_agv, priority="low", action_node=action_node if action_node is not None else 0,
                start_t=ws, end_t=we, reason="head_on缺少node_index，降级等待"
            )

        return self.generate_local_reroute_plan(
            s=low_agv, st_low=st_low, priority="low",
            reason="head_on：低优先级局部避让后回原路径",
            high_agv=high_agv, conflict=c,
            require_high_pass_yield_before_resume=True,
            strict_action_node_pass=False
        )

    def handle_cross_conflict(
            self,
            conflict: ConflictDetail,
            low_id: int,
            high_id: int,
            low_at: AGVStateAtTime,
            high_at: AGVStateAtTime,
            original_states: Dict[int, AGVState]
    ) -> ReplanResult:
        """
        节点交叉冲突处理（修正版）：
        规则调整为：
        1) 只要 action_node == 冲突节点 => 优先执行局部避让（不区分low当前在node还是edge）
        2) 否则执行等待策略
        """
        action_node = self.get_action_node(low_at)
        if action_node is None:
            return self._mk_result(
                agv_id=low_id,
                priority="low",
                strategy="wait",
                status="failed",
                feasible=False,
                requested_strategy="wait",
                new_path=original_states[low_id].path[:],
                reason="cross: 无法确定action_node，等待策略失败"
            )

        # 冲突节点（来自检测模块）
        conflict_node = conflict.time_info.get("node_index", None)
        try:
            conflict_node = int(conflict_node) if conflict_node is not None else None
        except Exception:
            conflict_node = None

        if conflict.time_info.get('terminal_crossing'):
            return self._crossing_wait(conflict, original_states[low_id], high_id, low_at, action_node)

        # 端点交叉仍可能包含连续反向重合段。动作点位于该段内时，
        # 普通等待无法释放通道，复用现有局部避让及rollback链路；
        # 动作点位于该段外时继续沿用交叉冲突等待语义。
        low_state = original_states[low_id]
        high_state = original_states[high_id]
        overlap_nodes = self._opposite_overlap_segment_nodes(
            low_path=low_state.path,
            high_path=high_state.path,
            low_ref_idx=self._extract_conflict_path_index(conflict, low_id),
            high_ref_idx=self._extract_conflict_path_index(conflict, high_id),
            action_node=action_node
        )
        if len({self.resources.key(n) for n in overlap_nodes}) >= 3 and int(action_node) in overlap_nodes:
            timeline = self.timeline_engine.timelines.get(low_id)
            if (timeline is not None
                    and low_id in self.timeline_engine.rms_replan_start_indices
                    and self._can_actively_yield(low_id)):
                boundary = int(self.timeline_engine.rms_replan_start_indices.get(low_id, 0))
                conflict_index = self._extract_conflict_path_index(conflict, low_id)
                action_index = low_at.path_index + int(low_at.current_position_type == "edge")
                if (0 <= boundary < len(timeline.path) and boundary <= action_index
                        and conflict_index is not None and boundary < conflict_index):
                    wait_node = timeline.path[boundary]
                    others = [t for aid, t in self.timeline_engine.timelines.items() if aid != low_id]
                    if (wait_node not in overlap_nodes
                            and all(not self.resources.contains(t.path, wait_node) for t in others)
                            and all(not t.path or not self.resources.contains(timeline.path[boundary + 1:], t.path[-1])
                                    for t in others)):
                        start = float(timeline.leave_times[boundary])
                        _, end = self.timeline_engine.wait_window_by_conflict_info(
                            conflict.time_info, high_id, 0.0, self.safety_interval)
                        if start <= self._conflict_start_time(conflict) + 1e-6 and end > start + 1e-6:
                            return self.generate_wait_plan(
                                low_state, "low", wait_node, start, end,
                                reason="cross: wait at adjustable boundary before reverse overlap",
                                action_occurrence=self._occurrence_at_index(timeline.path, boundary))
            return self.generate_local_reroute_plan(
                s=low_state,
                st_low=low_at,
                priority="low",
                reason="cross: action_node位于反向重合段内，执行局部避让",
                high_agv=high_state,
                conflict=conflict,
                require_high_pass_yield_before_resume=True,
                strict_action_node_pass=False
            )

        # ===== 关键改动：先判“动作点是否冲突节点”，命中则优先避让 =====
        if conflict_node is not None and self.resources.key(action_node) == self.resources.key(conflict_node):
            # A prior unissued turnout is temporarily occupied. Delay its departure
            # at the locked origin instead of inserting the reverse maneuver.
            engine = self.timeline_engine
            route = engine.timelines[low_id]
            i = engine.rms_replan_start_indices.get(low_id, 0)
            j = self._extract_conflict_path_index(conflict, low_id)
            if (j == i + 1 and j + 1 < len(route.path) and route.path[i] == route.path[j+1]
                    and route.path[i] in engine.rms_execution_profiles.get(low_id, {}).get('locks', ())
                    and not self.resources.contains(high_state.path, route.path[i])
                    and any(a == low_id and h == j and b != high_id
                            for b, a, h, g in passage_order.live(engine))):
                _, end = engine.wait_window_by_conflict_info(conflict.time_info, high_id, 0., self.safety_interval)
                if end > route.leave_times[i] and np.isfinite(end):
                    return self.generate_wait_plan(low_state, 'low', route.path[i], route.leave_times[i], end,
                        'cross: wait at adjustable boundary before reverse overlap',
                        action_occurrence=self._occurrence_at_index(route.path, i))
            rr = self.generate_local_reroute_plan(
                s=original_states[low_id],
                st_low=low_at,
                priority="low",
                reason="cross: action_node即冲突节点，执行局部避让",
                high_agv=original_states[high_id],
                conflict=conflict,
                require_high_pass_yield_before_resume=True,
                strict_action_node_pass=False
            )

            # 避让失败后 generate_local_reroute_plan 已尝试后退避让。
            # 后退仍失败时不能降级等待，否则后退策略失去意义；直接返回 failed。
            return rr

        return self._crossing_wait(conflict, original_states[low_id], high_id, low_at, action_node)

    def _reroute_plan_for_opposite_edge(self, conflict: ConflictDetail, low_id: int, high_id: int,
                                        states: Dict[int, AGVState], low_entry_node: int,
                                        low_enter_time: float, high_exit_time: float) -> ReplanResult:
        st_low_entry = self._opposite_edge_entry_state(conflict, low_id)
        if st_low_entry is None:
            return self._mk_result(
                agv_id=low_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute", new_path=states[low_id].path[:],
                reason="edge_opposite: entry is already traversed, dispatched, or cannot be identified")


        res = self.generate_local_reroute_plan(
            s=states[low_id], st_low=st_low_entry, priority="low",
            reason="edge_opposite: 对向边冲突，低优先级局部避让",
            high_agv=states[high_id], conflict=conflict,
            require_high_pass_yield_before_resume=False
        )

        if getattr(res, "requested_strategy", "") in ("rollback", "wait"):
            return res

        if (res.status == "failed") or (not res.new_path) or (res.yield_node is None):
            res.status = "failed"
            res.feasible = False
            if not res.reason:
                res.reason = "edge_opposite: avoidance/rollback failed; no wait fallback"
            return res

        ws = float(low_enter_time) + self.timeline_engine.move_time(low_entry_node, res.yield_node, states[low_id].speed)
        if not np.isfinite(ws):
            ws = float(low_enter_time)
        we = max(ws, float(high_exit_time) + float(self.safety_interval))

        res.wait_start_time = ws
        res.wait_end_time = we
        res.wait_time = max(0.0, we - ws)
        res.yield_wait_time = res.wait_time
        res.yield_total_extra_time = float(res.yield_maneuver_time) + float(res.yield_wait_time)
        res.status = "success"
        res.feasible = True
        res.requested_strategy = "reroute"
        return res

    def _handle_conflict_normal(self, conflict: ConflictDetail, states: Dict[int, AGVState], fixed_high_id=None) -> List[ReplanResult]:
        def _tag_source(rs: List[ReplanResult]) -> List[ReplanResult]:
            passage_order.finish_encounter(self, conflict, rs)
            cid = str(getattr(conflict, "conflict_id", "") or "")
            c_agvs = list(getattr(conflict, "agv_ids", []) or [])

            t0 = None
            try:
                t0 = conflict.time_info.get("conflict_start", None) if conflict.time_info else None
                if t0 is not None:
                    t0 = float(t0)
            except Exception:
                t0 = None

            for rr in rs or []:
                rr.source_conflict_id = cid
                rr.source_conflict_agv_ids = [int(x) for x in c_agvs]
                rr.conflict_start = t0  # 新增这一句

            return rs

        # 1) 禁区：空间硬约束，单AGV处理
        if conflict.type == ConflictType.FORBIDDEN_ZONE:
            res = self.handle_forbidden_zone_conflict(conflict, states)
            out = [res] if res is not None else []
            return _tag_source(out)

        # 2) 管控区域：专用规则
        if conflict.type == ConflictType.REGION:
            out = self.handle_region_conflict(conflict, states, fixed_high_id=fixed_high_id)
            return _tag_source(out)

        # A later action occurrence cannot change an issued earlier occurrence.
        if fixed_high_id is None and conflict.time_info.get("node_index") is not None:
            issued_ids = []
            for agv_id in conflict.agv_ids:
                path_index = self._extract_conflict_path_index(conflict, agv_id)
                boundary = self.timeline_engine.rms_replan_start_indices.get(int(agv_id), 0)
                context = self.timeline_engine.map_data.get("rms_context", {})
                robot = context.get("robot_name_by_agv_id", {}).get(agv_id)
                has_issued = boundary > 0 or bool(context.get("running_task_map", {}).get(robot))
                if agv_id in states and has_issued and path_index is not None and path_index <= boundary:
                    issued_ids.append(int(agv_id))
            if len(issued_ids) == 1:
                fixed_high_id = issued_ids[0]

        t_conf = float(conflict.time_info.get("conflict_start", 0.0))
        if fixed_high_id is None:
            # 3) 其余冲突先按原优先级计算
            high_id, low_id, high_at, low_at = self.determine_priority_at_conflict_time(conflict, states)

            # 4) 区域只在同一区域“一车退出、一车进入”时保护出区车。
            # 电梯约束和正在执行的 rollback 均高于该区域规则。
            t_conf = float(conflict.time_info.get("conflict_start", 0.0))
            a1_id, a2_id = int(conflict.agv_ids[0]), int(conflict.agv_ids[1])
            a1_at = self.timeline_engine.locate_agv_at_time(a1_id, t_conf)
            a2_at = self.timeline_engine.locate_agv_at_time(a2_id, t_conf)
            elevator_locked = self._elevator_priority_override(a1_id, a2_id, a1_at, a2_at) is not None
            rollback_locked = self._rollback_priority_override(t_conf, a1_id, a2_id, a1_at, a2_at) is not None
            region_reversed = False
            if not elevator_locked and not rollback_locked:
                region_priority = self._region_exit_priority_ids(
                    conflict, a1_at, a2_at,
                    normal_high_id=high_id,
                    normal_low_id=low_id
                )
                if region_priority is None:
                    region_priority = self._region_exit_priority_ids(
                        conflict, a1_at, a2_at,
                        normal_high_id=low_id,
                        normal_low_id=high_id
                    )
                if region_priority is not None:
                    state_by_id = {a1_id: a1_at, a2_id: a2_at}
                    high_id, low_id = region_priority
                    high_at, low_at = state_by_id[high_id], state_by_id[low_id]
                    region_reversed = True
            high_id, low_id, high_at, low_at = self._apply_active_yield_constraint(
                high_id, low_id, high_at, low_at
            )
        else:
            high_id = fixed_high_id
            low_id = next(int(a) for a in conflict.agv_ids if int(a) != high_id)
            high_at = self.timeline_engine.locate_agv_at_time(high_id, t_conf)
            low_at = self.timeline_engine.locate_agv_at_time(low_id, t_conf)
        low_at = self._normalize_predictive_action_state(low_at, t_conf)

        passage = None
        if fixed_high_id is None and not (elevator_locked or rollback_locked or region_reversed):
            passage = passage_order.passage_leader(self, conflict, states)
            if passage is not None and self._can_actively_yield(low_id) and self._can_actively_yield(high_id):
                if passage != high_id:
                    high_id, low_id = low_id, high_id
                    high_at, low_at = low_at, self._normalize_predictive_action_state(high_at, t_conf)
            else:
                passage = None

        # For crossing conflicts, prefer an adjustable AGV whose action node
        # is outside the conflict node. Preserve existing protected priorities.
        if (conflict.type == ConflictType.NODE_CROSSING
                and fixed_high_id is None
                and not elevator_locked and not rollback_locked and not region_reversed
                and self._can_actively_yield(high_id)):
            conflict_node = conflict.time_info.get("node_index")
            high_action_at = self._normalize_predictive_action_state(high_at, t_conf)
            high_action_node = self.get_action_node(high_action_at)
            if (conflict_node is not None
                    and self.resources.key(self.get_action_node(low_at)) == self.resources.key(conflict_node)
                    and high_action_node is not None
                    and self.resources.key(high_action_node) != self.resources.key(conflict_node)):
                # Before reversing passage order, keep the yielding AGV at
                # its adjustable boundary when it can safely wait off-route.
                timeline = self.timeline_engine.timelines[low_id]
                boundary = self.timeline_engine.rms_replan_start_indices.get(low_id, 0)
                action_index = low_at.path_index + int(low_at.current_position_type == "edge")
                wait_node = timeline.path[boundary]
                if (boundary < action_index and self._can_actively_yield(low_id)
                        and not self.resources.contains(self.timeline_engine.timelines[high_id].path, wait_node)):
                    start = float(timeline.leave_times[boundary])
                    _, end = self.timeline_engine.wait_window_by_conflict_info(
                        conflict.time_info, high_id, 0.0, self.safety_interval)
                    if start <= t_conf + 1e-6 and end > start + 1e-6:
                        wait = self.generate_wait_plan(
                            states[low_id], "low", wait_node, start, end,
                            "cross: wait at adjustable boundary before priority reversal",
                            action_occurrence=self._occurrence_at_index(timeline.path, boundary))
                        keep = self._mk_result(
                            agv_id=high_id, priority="high", strategy="keep", status="success",
                            new_path=states[high_id].path[:], action_node=high_action_node,
                            reason="高优先级保持原路径")
                        return _tag_source([keep, wait])
                if passage is None:
                    high_id, low_id = low_id, high_id
                    high_at, low_at = low_at, high_action_at

        # A yielding maneuver cannot return to another AGV's final destination.
        # Let the adjustable destination-bound AGV yield before it occupies it.
        if (fixed_high_id is None and passage is None
                and conflict.type in (ConflictType.NODE_CROSSING, ConflictType.NODE_OPPOSITE)
                and not conflict.time_info.get("terminal_head_on")
                and not elevator_locked and not rollback_locked and not region_reversed
                and self._can_actively_yield(high_id)
                and self.resources.key(self.get_action_node(low_at)) == self.resources.key(states[high_id].path[-1])):
            high_id, low_id = low_id, high_id
            high_at, low_at = low_at, self._normalize_predictive_action_state(high_at, t_conf)

        high_res = None
        if fixed_high_id is None:
            high_res = self._mk_result(
                agv_id=high_id,
                priority="high",
                strategy="keep",
                status="success",
                feasible=True,
                requested_strategy="keep",
                new_path=states[high_id].path[:],
                action_node=self.get_action_node(high_at),
                resume_node=self.get_action_node(high_at),
                reason="高优先级保持原路径"
            )

        if conflict.type == ConflictType.NODE_OPPOSITE:
            low_res = self.handle_head_on_conflict(
                c=conflict, high_agv=states[high_id], low_agv=states[low_id], st_high=high_at, st_low=low_at
            )
            if (low_res.status == 'failed' and low_res.requested_strategy == 'rollback'
                    and fixed_high_id is None and passage is None
                    and not (elevator_locked or rollback_locked or region_reversed)
                    and self._can_actively_yield(high_id)
                    and states[high_id].task_priority == states[low_id].task_priority):
                engine = self.timeline_engine
                boundary = engine.rms_replan_start_indices.get(high_id, 0)
                edge = states[high_id].path[boundary:boundary + 2]
                # A turnout returning to the other vehicle's final stop would be trapped.
                if (low_id in getattr(engine, 'terminal_owners', ()) and len(edge) == 2
                        and self.resources.key(edge[0]) == self.resources.key(states[low_id].path[-1])):
                    from wireless.terminal_occupancy import disjoint_terminal_detour
                    detour = disjoint_terminal_detour(self, high_id, low_id, states, conflict, opposing_edge=edge)
                    if detour is not None:
                        return [detour]
                return self._handle_conflict_normal(conflict, states, fixed_high_id=low_id)
        elif conflict.type == ConflictType.NODE_CROSSING:
            low_res = self.handle_cross_conflict(
                conflict=conflict, low_id=low_id, high_id=high_id,
                low_at=low_at, high_at=high_at, original_states=states
            )
            if (low_res.status == 'failed' and low_res.requested_strategy == 'rollback'
                    and fixed_high_id is None and passage is None
                    and not (elevator_locked or rollback_locked or region_reversed)
                    and self._can_actively_yield(high_id)
                    and states[high_id].task_priority == states[low_id].task_priority):
                # Only a vehicle still outside the shared approach can let the other one clear it.
                engine = self.timeline_engine
                route = engine.timelines[high_id]
                boundary = engine.rms_replan_start_indices.get(high_id, 0)
                entry = self._extract_conflict_path_index(conflict, high_id)
                _, end = engine.wait_window_by_conflict_info(conflict.time_info, low_id, 0., self.safety_interval)
                for i in range((entry or 0) - 1, boundary - 1, -1):
                    node, start = route.path[i], route.leave_times[i]
                    if start >= end or self.resources.contains(states[low_id].path, node):
                        continue
                    if (self._node_reservation_free_for_yield(node, start, end, high_id)[0]
                            and self._control_region_free_for_yield(node, start, high_id, start, end)[0]):
                        wait = self.generate_wait_plan(states[high_id], 'low', node, start, end,
                            'cross: wait outside overlap after rollback failure',
                            action_occurrence=self._occurrence_at_index(route.path, i))
                        return _tag_source([wait])
        elif conflict.type == ConflictType.NODE_SAME_DIRECTION:
            high_res = None
            if fixed_high_id is None:
                high_res = self._mk_result(
                    agv_id=high_id,
                    priority="high",
                    strategy="keep",
                    status="success",
                    feasible=True,
                    requested_strategy="keep",
                    new_path=states[high_id].path[:],
                    action_node=self.get_action_node(high_at),
                    resume_node=self.get_action_node(high_at),
                    reason="same_direction: 前车优先保持"
                )

            low_res = self.handle_same_direction_conflict(
                conflict=conflict, low_id=low_id, high_id=high_id,
                low_at=low_at, original_states=states
            )

            out = ([high_res] if high_res is not None else []) + [low_res]
            return _tag_source(out)

        elif conflict.type == ConflictType.EDGE_OCCUPY:
            # Only the vehicle still at an adjustable entry can yield on this edge.
            if (fixed_high_id is None and not (elevator_locked or region_reversed)
                    and not conflict.time_info.get("same_direction", True)
                    and self._opposite_edge_entry_state(conflict, low_id) is None
                    and self._can_actively_yield(high_id)
                    and self._opposite_edge_entry_state(conflict, high_id) is not None):
                high_id, low_id = low_id, high_id
                high_at, low_at = low_at, high_at
            high_res = None
            if fixed_high_id is None:
                high_res = self._mk_result(
                    agv_id=high_id,
                    priority="high",
                    strategy="keep",
                    status="success",
                    feasible=True,
                    requested_strategy="keep",
                    new_path=states[high_id].path[:],
                    action_node=self.get_action_node(high_at),
                    resume_node=self.get_action_node(high_at),
                    reason="edge_occupy: 先进边车辆优先保持"
                )

            low_res = self.handle_edge_occupy_conflict(
                conflict=conflict, high_id=high_id, low_id=low_id, states=states
            )
        else:
            action_node = self.get_action_node(low_at)
            ws, we = self._wait_window_from_conflict(conflict, high_id, low_at)
            low_res = self.generate_wait_plan(
                s=states[low_id],
                priority="low",
                action_node=action_node if action_node is not None else 0,
                start_t=ws,
                end_t=we,
                reason="未知冲突类型，降级等待"
            )
            low_res.status = "success"
            low_res.feasible = True
            low_res.requested_strategy = "wait"

        out = ([high_res] if high_res is not None else []) + [low_res]
        return _tag_source(out)

    def _break_station_deadlock(self, conflict, states):
        engine = self.timeline_engine
        cycle = conflict.agv_ids
        ctx = engine.map_data['rms_context']

        def ready_time(agv):
            i = engine.rms_replan_start_indices.get(agv, 0)
            fixed = engine.rms_execution_profiles.get(agv, {}).get('fixed_waits', {})
            return engine.timelines[agv].arrival_times[i] + fixed.get(i, 0.)

        for k, low in sorted(enumerate(cycle), key=lambda item: ready_time(item[1])):
            if low not in states or not self._can_actively_yield(low):
                continue
            path = states[low].path
            index = engine.rms_replan_start_indices.get(low, 0)
            ready = ready_time(low)
            if engine.get_active_rollback_info(low, ready):
                continue
            high = cycle[k-1]  # Free the lock required by the preceding vehicle.
            blocked = passage_order._other_station_locks(engine, ctx['robot_name_by_agv_id'][low])
            result = passage_order.bypass_to_goal(self, states[low], 'low', index+1, NoPathError)
            if result is None and self.resources.key(path[index]) != self.resources.key(engine.timelines[high].path[-1]):
                state = self._normalize_predictive_action_state(engine.locate_agv_at_time(low, ready), ready)
                result = self.generate_local_reroute_plan(
                    states[low], state, 'low', _REPEATED_WAIT_AVOIDANCE,
                    states.get(high) or AGVState(high, engine.timelines[high].path, engine.timelines[high].speed),
                    conflict, require_high_pass_yield_before_resume=True)
            if (result and result.status == 'success' and result.strategy == 'reroute'
                    and result.new_path[:index+1] == path[:index+1]
                    and len(result.new_path) > index + 1 and result.new_path[index+1] not in blocked
                    and self._topology_valid_replan_path(result, states[low].speed)):
                result.source_conflict_agv_ids = [low, high]
                result.source_conflict_id = conflict.conflict_id
                result.conflict_start = ready
                result.effective_time = ready
                result.reason = 'station deadlock: ' + result.reason
                # Break ties in release order so the same delay is not propagated one pair at a time.
                order = (cycle[k+1:] + cycle[:k])[::-1]
                self._unlock_pairs = deque(zip([low] + order, order))
                return [result]
        raise RuntimeError(f'No feasible exit from locked stations for AGVs {cycle}')

    @timed_solver_method("strategy_dispatch")
    def handle_conflict(self, conflict: ConflictDetail, states: Dict[int, AGVState]) -> List[ReplanResult]:
        """Handle a confirmed lock cycle or dispatch the ordinary pair conflict."""
        if conflict.description == 'STATION_DEADLOCK':
            return self._break_station_deadlock(conflict, states)
        if conflict.type == ConflictType.NODE_TERMINAL_OCCUPANCY:
            from wireless.terminal_occupancy import handle_terminal_wait
            return handle_terminal_wait(self, conflict, states)
        if conflict.description == "IDLE_RESOURCE":
            aid = int(conflict.agv_ids[0])
            timeline = self.timeline_engine.timelines[aid]
            boundary = int(self.timeline_engine.rms_replan_start_indices.get(aid, 0))
            first = int(conflict.time_info['first_path_index'])
            nodes = set(conflict.time_info['resource_nodes'])
            last_safe = first - self.timeline_engine.occupy_ahead - 1
            wait_index = next((i for i in range(last_safe, boundary - 1, -1)
                               if timeline.path[i] not in nodes), boundary)
            if timeline.path[wait_index] in nodes:
                raise RuntimeError('occupied resource has no safe adjustable waiting point')
            duration = (float(conflict.time_info['resource_wait_duration'])
                        if conflict.time_info.get('unknown_release') else
                        max(0.0, float(conflict.time_info['resource_release'])
                            + self.safety_interval - float(conflict.time_info['conflict_start'])))
            start = float(timeline.leave_times[wait_index])
            result = self.generate_wait_plan(
                states[aid], 'low', timeline.path[wait_index], start, start + duration,
                'idle occupied resource: temporary wait chosen by conflict iteration',
                action_occurrence=self._occurrence_at_index(timeline.path, wait_index))
            result.source_conflict_id = conflict.conflict_id
            result.source_conflict_agv_ids = [aid]
            result.conflict_start = float(conflict.time_info['conflict_start'])
            return [result]
        # Only states are planning variables. Other timeline entries are fixed
        # reservations and never enter priority selection or strategy generation.
        fixed_ids = [int(a) for a in conflict.agv_ids if int(a) not in states]
        if fixed_ids:
            moving_ids = [int(a) for a in conflict.agv_ids if int(a) in states]
            if not moving_ids:
                if conflict.type not in (ConflictType.NODE_SAME_DIRECTION, ConflictType.NODE_CROSSING):
                    return []
                # Re-evaluate the constraint on the confirmed snapshot.
                # A fixed queue may only satisfy it without a path or wait change.
                pair = {}
                for aid in fixed_ids:
                    tl = self.timeline_engine.timelines[aid]
                    pair[aid] = AGVState(aid, list(tl.path), tl.speed, list(tl.path))
                evaluated = self._handle_conflict_normal(conflict, pair)
                if any(r.strategy == 'wait' and r.status == 'success'
                       and r.wait_start_time is not None and r.wait_end_time == r.wait_start_time
                       for r in evaluated) and all(r.strategy in ('wait', 'keep') and not r.wait_time
                       and r.new_path == pair[r.agv_id].path for r in evaluated):
                    return evaluated
                return []
                return []
            fixed_id, moving_id = fixed_ids[0], moving_ids[0]
            if not self._can_actively_yield(moving_id):
                return []
            fixed = self.timeline_engine.timelines[fixed_id]
            context = dict(states)
            context[fixed_id] = AGVState(
                agv_id=fixed_id, path=list(fixed.path), speed=fixed.speed,
                original_path=list(fixed.path))
            if conflict.type == ConflictType.NODE_SAME_DIRECTION and self.map_data['rms_context'].get('check_fixed_queue_order'):
                results = self._handle_conflict_normal(conflict, context)
                for result in results:
                    if result.agv_id != fixed_id:
                        continue
                    keeps_queue = (result.status == 'success' and result.new_path == context[fixed_id].path
                                   and (result.strategy == 'keep' or
                                        (result.strategy == 'wait' and result.wait_start_time is not None
                                         and result.wait_start_time == result.wait_end_time and not result.wait_time)))
                    if not keeps_queue:
                        return []
            else:
                results = self._handle_conflict_normal(conflict, context, fixed_high_id=fixed_id)
            self._record_active_local_yield_order(conflict, results)
            return results
        results = self._handle_conflict_normal(conflict, states)
        if (results and results[-1].status == 'failed' and results[-1].requested_strategy == 'rollback'
                and conflict.type in (ConflictType.NODE_CROSSING, ConflictType.NODE_OPPOSITE)):
            pair = self._corridor_turnout(conflict, states, results[-1])
            if pair:
                self._record_active_local_yield_order(conflict, pair)
                return pair
        # This wait deliberately stays outside the shared route; repeated
        # conflicts can extend it without forcing the vehicle into a detour.
        cycle = passage_order.wait_deadlock(self, results)
        if cycle:
            conflict.time_info['deadlock'] = cycle
        if not cycle and any(r.reason in (
                "head_on: wait at adjustable boundary before shared route",
                "cross: wait at adjustable boundary before reverse overlap",
                "local avoidance: wait at clear action node",
                "cross: wait at adjustable boundary before priority reversal",
        ) for r in results):
            self._record_active_local_yield_order(conflict, results)
            return results
        oscillating = self._record_local_conflict(conflict)

        if not cycle and (
                not oscillating
                or conflict.type not in (
                    ConflictType.NODE_OPPOSITE,
                    ConflictType.NODE_CROSSING,
                )
        ):
            self._record_active_local_yield_order(conflict, results)
            return results

        high_result = next(
            (r for r in results if str(getattr(r, "priority", "")) == "high"),
            None
        )
        low_result = next(
            (r for r in results if str(getattr(r, "priority", "")) == "low"),
            None
        )
        if (
                low_result is None
                or str(getattr(low_result, "strategy", "")) != "wait"
        ):
            self._record_active_local_yield_order(conflict, results)
            return results

        low_id = int(low_result.agv_id)
        high_id = next(a for a in conflict.agv_ids if a != low_id)
        if high_id not in states or low_id not in states:
            self._record_active_local_yield_order(conflict, results)
            return results

        ti = conflict.time_info if isinstance(conflict.time_info, dict) else {}
        try:
            conflict_time = float(ti.get("conflict_start", 0.0))
        except Exception:
            conflict_time = 0.0
        low_at = self.timeline_engine.locate_agv_at_time(low_id, conflict_time)
        low_at = self._normalize_predictive_action_state(low_at, conflict_time)
        replacement = self.generate_local_reroute_plan(
            s=states[low_id],
            st_low=low_at,
            priority="low",
            reason=_REPEATED_WAIT_AVOIDANCE,
            high_agv=states[high_id],
            conflict=conflict,
            require_high_pass_yield_before_resume=True,
            strict_action_node_pass=False,
        )
        if (
                str(getattr(replacement, "status", "")) != "success"
                or not self._topology_valid_replan_path(replacement, states[low_id].speed)
        ):
            self._record_active_local_yield_order(conflict, results)
            return results

        replacement.source_conflict_id = str(getattr(conflict, "conflict_id", "") or "")
        replacement.source_conflict_agv_ids = [int(x) for x in conflict.agv_ids]
        replacement.conflict_start = conflict_time
        output = ([high_result] if high_result is not None else []) + [replacement]
        self._record_active_local_yield_order(conflict, output)
        return output

    def mutual_wait_cuts(self, iterations, index):
        """Return each vehicle's removable interval as (path index, start, end)."""
        row = iterations[index]
        avoid = next((r for r in row['replan_results'] or () if getattr(r, 'reason', '') == _REPEATED_WAIT_AVOIDANCE
                      and r.strategy == 'reroute' and r.status == 'success'), None)
        if avoid is None:
            return {}
        pair = set(avoid.source_conflict_agv_ids)
        spans = {}
        for j in range(index - 1, -1, -1):
            previous = iterations[j]
            actions = [r for r in previous['replan_results'] or () if getattr(r, 'strategy', None) != 'keep']
            if previous['release_time'] != row['release_time'] or len(actions) != 1:
                break
            wait = actions[0]
            if (getattr(wait, 'strategy', None) != 'wait' or wait.status != 'success'
                    or set(wait.source_conflict_agv_ids) != pair):
                break
            visit = (wait.action_node, wait.action_occurrence)
            next_visit, next_start, end = spans.get(wait.agv_id, (visit, wait.wait_end_time, wait.wait_end_time))
            if next_visit != visit or abs(next_start - wait.wait_end_time) > 1e-6:
                break
            spans[wait.agv_id] = (visit, wait.wait_start_time, end)
        if len(pair) != 2 or spans.keys() != pair:
            return {}

        engine = self.timeline_engine
        indices, windows = {}, {}
        for agv, (visit, start, end) in spans.items():
            tl = engine.timelines[agv]
            visits = self._build_occ_list(tl.path)
            if visit not in visits:
                return {}
            idx = visits.index(visit)
            if idx < engine.rms_replan_start_indices.get(agv, 0):
                return {}
            fixed = engine.rms_execution_profiles.get(agv, {}).get('fixed_waits', {})
            indices[agv] = idx
            windows[agv] = (max(start, tl.arrival_times[idx] + fixed.get(idx, tl.node_stay_time)),
                            min(end, tl.leave_times[idx]))
        yielding = avoid.agv_id
        passing, = pair - {yielding}
        yield_index, pass_index = indices[yielding], indices[passing]
        yield_route, pass_route = engine.timelines[yielding], engine.timelines[passing]
        if (spans[yielding][0] != (avoid.action_node, avoid.action_occurrence)
                or yield_route.path[yield_index + 1:yield_index + 2] != [avoid.yield_node]):
            return {}
        start = max(w[0] for w in windows.values())
        end = min(w[1] for w in windows.values())
        overlap = end - start
        if overlap <= 1e-6:
            return {}
        cuts = {agv: (idx, start, end) for agv, idx in indices.items()}
        # Only the residual wait from this encounter can be shortened further.
        ahead = pass_route.path[pass_index + 1:pass_index + 1 + engine.occupy_ahead]
        pass_departure = pass_route.leave_times[pass_index]
        if self.resources.contains(ahead, avoid.action_node) and abs(pass_departure - spans[passing][2]) <= 1e-6:
            release = yield_route.unlock_times[yield_index] - overlap
            depart = max(windows[passing][0], release + self.safety_interval)
            if depart < pass_departure - overlap:
                cuts[passing] = (pass_index, depart, pass_departure)
        return cuts

    def replan_all(self, conflicts: List[ConflictDetail], states: Dict[int, AGVState]) -> List[ReplanResult]:
        """
        串行版：每轮只处理系统全局最早的一个冲突。

        不再一轮处理多个互不重叠AGV的冲突。
        """
        if not conflicts:
            return []

        def _time_of(c: ConflictDetail) -> float:
            if c.type == ConflictType.FORBIDDEN_ZONE:
                return float("-inf")
            try:
                t = float(c.time_info.get("conflict_start", 0.0))
            except Exception:
                t = 0.0
            return t if np.isfinite(t) else 0.0

        def _type_rank_same_time(c: ConflictDetail) -> int:
            if c.type == ConflictType.NODE_TERMINAL_OCCUPANCY:
                return 0
            if c.type == ConflictType.REGION:
                return 0
            if c.type == ConflictType.NODE_OPPOSITE:
                return 3
            if c.type == ConflictType.NODE_CROSSING:
                return 2
            if c.type == ConflictType.NODE_SAME_DIRECTION:
                return 1
            if c.type == ConflictType.EDGE_OCCUPY:
                return 4
            return 9

        def _sort_key(c: ConflictDetail):
            is_forbidden_group = 0 if c.type == ConflictType.FORBIDDEN_ZONE else 1
            t = round(_time_of(c), 6)
            return (is_forbidden_group, t, _type_rank_same_time(c))

        # Reuse the detector's incrementally maintained minimum when available.
        first_conflict = getattr(conflicts, "earliest_conflict", None)
        if first_conflict is None:
            first_conflict = min(conflicts, key=_sort_key)

        while getattr(self, '_unlock_pairs', None):
            owner, follower = self._unlock_pairs.popleft()
            pair = next((c for c in conflicts if _sort_key(c) == _sort_key(first_conflict)
                         and set(c.agv_ids) == {owner, follower}), None)
            if pair:
                first_conflict = pair
                break

        # Continue an origin wait only when rechecking the applied timeline confirms
        # the same pair still meets head-on at that start during the wait.
        wait = self._origin_wait
        self._origin_wait = None
        results = []
        if (wait is not None and wait.agv_id in states
                and first_conflict.type in (ConflictType.NODE_OPPOSITE, ConflictType.REGION)
                and set(first_conflict.agv_ids) == set(wait.source_conflict_agv_ids)
                and wait.wait_start_time <= _time_of(first_conflict) <= wait.wait_end_time):
            blocked = any(c.type == ConflictType.NODE_OPPOSITE
                          and set(c.agv_ids) == set(first_conflict.agv_ids)
                          and self.resources.key(c.time_info["node_index"]) == self.resources.key(wait.action_node)
                          and abs(_time_of(c) - _time_of(first_conflict)) <= 1e-6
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
        self._origin_wait = next((r for r in results or () if r.reason == _ORIGIN_WAIT
                                  and r.status == "success" and r.wait_time > 0), None)
        if not results:
            return []

        for result in results:
            strategy = str(getattr(result, "strategy", "")).lower()
            status = str(getattr(result, "status", "")).lower()
            if status != "success" or strategy not in ("wait", "reroute"):
                continue
            agv_id = int(getattr(result, "agv_id"))
            state = states.get(agv_id)
            speed = 1.0 if state is None else float(state.speed)
            if not self._topology_valid_replan_path(result, speed):
                raise RuntimeError(f"replan generated an invalid topology path for AGV{agv_id}")

        if first_conflict.type == ConflictType.FORBIDDEN_ZONE:
            failed_results = [
                r for r in results
                if str(getattr(r, "status", "")).lower() == "failed"
                or getattr(r, "feasible", True) is False
            ]
            if failed_results:
                reason = str(getattr(failed_results[0], "reason", "") or "forbidden-zone reroute failed")
                agv_id = getattr(failed_results[0], "agv_id", None)
                raise RuntimeError(f"forbidden-zone hard constraint failed for AGV{agv_id}: {reason}")

        actions = [r for r in results if str(getattr(r, "strategy", "")).lower() != "keep"]
        if actions and all(str(getattr(r, "status", "")).lower() == "failed" for r in actions):
            raise RuntimeError(actions[0].reason)

        # 同步 states 中的路径，保持原逻辑
        for r in results:
            strategy = str(getattr(r, "strategy", "")).lower()
            status = str(getattr(r, "status", "")).lower()

            if status == "success" and strategy in ("wait", "reroute"):
                if r.agv_id in states and r.new_path:
                    states[r.agv_id].path = r.new_path[:]

        return results
