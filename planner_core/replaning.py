
from dataclasses import dataclass, field, replace
from collections import deque
from typing import Dict, List, Tuple, Optional
import numpy as np
from planner_runtime import timed_solver_method
import passage_order

_ORIGIN_WAIT = "rollback: at path start, wait in place"
_REPEATED_WAIT_AVOIDANCE = "local oscillation: repeated wait upgraded to spatial avoidance"

# -------------------------
# 数据结构
# -------------------------
@dataclass
class AGVState:
    agv_id: int
    path: List[int]
    speed: float
    original_path: List[int] = field(default_factory=list)
    task_priority: int = 1

    def __post_init__(self):
        try:
            value = int(self.task_priority)
        except (TypeError, ValueError):
            value = 1
        self.task_priority = value if value in (1, 2, 3) else 1

@dataclass
class ReplanResult:
    agv_id: int
    priority: str                 # "high" / "low"
    strategy: str                 # keep/wait/reroute（最终动作）
    status: str = "success"       # success/failed（执行结果）
    feasible: bool = True         # 与status一致：success->True, failed->False
    requested_strategy: str = ""  # 初始意图（可选）
    wait_time: Optional[float] = None
    new_path: List[int] = field(default_factory=list)

    action_node: Optional[int] = None
    wait_node: Optional[int] = None
    yield_node: Optional[int] = None
    wait_start_time: Optional[float] = None
    wait_end_time: Optional[float] = None
    yield_maneuver_time: float = 0.0
    yield_wait_time: float = 0.0
    yield_total_extra_time: float = 0.0
    resume_node: Optional[int] = None
    resume_occurrence: Optional[int] = None
    resume_action_time: Optional[float] = None
    reason: str = ""
    source_conflict_id: str = ""
    source_conflict_agv_ids: List[int] = field(default_factory=list)
    action_occurrence: Optional[int] = None
    yield_occurrence: Optional[int] = None
    conflict_start: Optional[float] = None

# -------------------------
# 重规划器
# -------------------------
from planner_core.timeline_engine import AGVStateAtTime
from planner_core.astar_module import AStarPlanner, NoPathError
from planner_core.conflict_module import ConflictType, ConflictDetail

class BaseAGVReplanner:
    def set_elevator_state_by_agv_id(self, values: Optional[Dict[int, int]]):
        """Inject RMS RobotForElevatorFSM state. Only state 0 can actively yield."""
        self.elevator_state_by_agv_id = {
            int(k): int(v)
            for k, v in (values or {}).items()
        }

    def _can_actively_yield(self, agv_id: int) -> bool:
        # PDF rule: only robotForElevatorFSMMap[robotId] == 0 can actively yield.
        # Missing elevator state defaults to the actively yielding state 0.
        timeline = self.timeline_engine.timelines.get(int(agv_id))
        if timeline is not None and len(timeline.path) == 1:
            return False
        return int(self.elevator_state_by_agv_id.get(int(agv_id), 0)) == 0

    def _apply_active_yield_constraint(
            self,
            high_id: int,
            low_id: int,
            st_high: AGVStateAtTime,
            st_low: AGVStateAtTime
    ) -> Tuple[int, int, AGVStateAtTime, AGVStateAtTime]:
        high_can_yield = self._can_actively_yield(high_id)
        low_can_yield = self._can_actively_yield(low_id)
        if (not low_can_yield) and high_can_yield:
            return low_id, high_id, st_low, st_high
        return high_id, low_id, st_high, st_low

    def _elevator_priority_override(
            self,
            a1_id: int,
            a2_id: int,
            s1_at: AGVStateAtTime,
            s2_at: AGVStateAtTime
    ) -> Optional[Tuple[int, int, AGVStateAtTime, AGVStateAtTime]]:
        """Elevator FSM is a prior constraint: only state 0 can actively yield."""
        a1_can = self._can_actively_yield(a1_id)
        a2_can = self._can_actively_yield(a2_id)
        if a1_can and not a2_can:
            return int(a2_id), int(a1_id), s2_at, s1_at
        if a2_can and not a1_can:
            return int(a1_id), int(a2_id), s1_at, s2_at
        return None

    # ===== 基础 =====
    def _build_occ_list(self, path: List[int]) -> List[Tuple[int, int]]:
        cache_key = tuple(int(node) for node in (path or []))
        cached = self._occurrence_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        cnt = {}
        out = []
        for n in cache_key:
            cnt[n] = cnt.get(n, 0) + 1
            out.append((n, cnt[n]))
        self._occurrence_cache[cache_key] = tuple(out)
        return out

    def _determine_node_priority_by_window_start(self, conflict: ConflictDetail,
                                                fixed_order: Optional[Tuple[int, int]] = None) -> Optional[Tuple[int, int]]:
        """
        节点类冲突按时间线占用窗口判优先级：
        window.start 更早的一方视为先占用/先锁定，高优先级保持。
        """
        if conflict.type not in (
            ConflictType.NODE_OPPOSITE,
            ConflictType.NODE_CROSSING,
            ConflictType.NODE_SAME_DIRECTION,
        ):
            return None
        if not isinstance(getattr(conflict, "time_info", None), dict):
            return None

        ti = conflict.time_info
        try:
            a1 = int(ti.get("agv1_id", conflict.agv_ids[0]))
            a2 = int(ti.get("agv2_id", conflict.agv_ids[1] if len(conflict.agv_ids) > 1 else conflict.agv_ids[0]))
            w1 = ti.get("agv1_window", None)
            w2 = ti.get("agv2_window", None)
            s1 = float(w1[0])
            s2 = float(w2[0])
            if not (np.isfinite(s1) and np.isfinite(s2)):
                return None
        except Exception:
            return None

        eps = 1e-6
        if s1 < s2 - eps:
            return a1, a2
        if s2 < s1 - eps:
            return a2, a1

        # Equal reservation starts can mean that one AGV is physically at the
        # node while the other only reserves it through occupy_ahead. Preserve
        # the real occupant; use the fixed order when real arrival is also tied.
        try:
            arr1 = float(ti.get("agv1_arrival_time"))
            arr2 = float(ti.get("agv2_arrival_time"))
            if np.isfinite(arr1) and np.isfinite(arr2):
                if arr1 < arr2 - eps:
                    return a1, a2
                if arr2 < arr1 - eps:
                    return a2, a1
        except Exception:
            pass
        return fixed_order if fixed_order is not None else ((a1, a2) if a1 < a2 else (a2, a1))

    def _node_occurrence_in_path(self, path: List[int], node: int, prefer_index: Optional[int] = None) -> Optional[int]:
        """
        返回 node 在 path 中的 occurrence 序号(从1开始)
        prefer_index 给出时，优先取该索引处节点（更稳）
        """
        if not path:
            return None
        node = int(node)
        occ_list = self._build_occ_list(path)

        if prefer_index is not None:
            i = int(prefer_index)
            if 0 <= i < len(path) and int(path[i]) == node:
                return occ_list[i][1]

        for i, (n, occ) in enumerate(occ_list):
            if n == node:
                return occ
        return None

    def _occurrence_for_action_at_time(self, s: AGVState, action_node: int, t: float) -> Optional[int]:
        """
        根据等待/动作真实发生时间定位 action_node 的 occurrence。

        不能只用节点ID取第一次出现。对于 110->109->109->110 这类路径，
        等待可能绑定在第二个 109；这里优先用 timeline 在 t 时刻的 path_index 定位，
        只有节点唯一出现时才兜底。
        """
        if not s.path:
            return None
        action_node = int(action_node)
        prefer_index = None
        try:
            st = self.timeline_engine.locate_agv_at_time(int(s.agv_id), float(t))
            if st is not None:
                if st.current_position_type == "node":
                    prefer_index = int(st.path_index)
                elif st.current_position_type == "edge":
                    prefer_index = int(st.path_index) + 1
        except Exception:
            prefer_index = None

        occ = self._node_occurrence_in_path(s.path, action_node, prefer_index=prefer_index)
        if occ is not None:
            return occ

        # 只有该节点唯一出现时才允许兜底；重复节点缺失定位则返回None，交给后续严格逻辑拒绝误注入。
        try:
            if sum(1 for n in s.path if int(n) == action_node) == 1:
                return self._node_occurrence_in_path(s.path, action_node)
        except Exception:
            pass
        return None

    def _edge_cost(self, u: int, v: int) -> float:
        return float(self.map_data["distance"][u, v])

    def _edge_enabled(self, u: int, v: int) -> bool:
        return bool(self.map_data["edge_enabled"][u, v])

    def _mk_result(self, **kw) -> ReplanResult:
        for field in ('wait_time', 'wait_start_time', 'wait_end_time',
                      'yield_wait_time', 'yield_total_extra_time', 'resume_action_time'):
            value = kw.get(field)
            if value is not None and not np.isfinite(value):
                raise ValueError('终点持续占用，不能生成等待其释放的无限等待策略')
        return ReplanResult(**kw)

    def _wait_window_from_conflict(self, conflict: ConflictDetail, high_id: int, low_at: AGVStateAtTime):
        low_ready = self.timeline_engine.low_ready_time_from_state(low_at)
        return self.timeline_engine.wait_window_by_conflict_info(
            conflict_time_info=conflict.time_info,
            high_agv_id=high_id,
            low_ready_time=low_ready,
            safety_interval=self.safety_interval
        )
    def _region_flow_role_at_state(self, st: AGVStateAtTime, region_id: int) -> str:
        """Classify the current path state relative to one control region."""
        region_id = int(region_id)
        path = list(st.path or [])
        if not path or region_id <= 0:
            return "OUTSIDE"

        def _rid(node: int) -> int:
            return int(self.node_to_control_region.get(int(node), 0))

        idx = max(0, min(int(st.path_index), len(path) - 1))
        if st.current_position_type == "edge" and st.current_edge is not None:
            u, v = map(int, st.current_edge)
            ru, rv = _rid(u), _rid(v)
            if ru == region_id and rv != region_id:
                return "EXITING"
            if ru != region_id and rv == region_id:
                return "ENTERING"
            if ru == region_id and rv == region_id:
                return "INSIDE"
        elif _rid(path[idx]) == region_id:
            next_region = _rid(path[idx + 1]) if idx + 1 < len(path) else 0
            return "EXITING" if next_region != region_id else "INSIDE"

        if any(_rid(node) == region_id for node in path[idx + 1:]):
            return "ENTERING"
        if any(_rid(node) == region_id for node in path[:idx + 1]):
            return "EXITING"
        return "OUTSIDE"
   #禁区段提取
    def _find_forbidden_segment(self, path: List[int], hit_idx: int, zone_id: int) -> Tuple[int, int]:
        """
        以命中点为中心，向两侧扩展连续同禁区ID区段，返回[s,e]
        """
        s = e = int(hit_idx)
        zid = int(zone_id)

        while s - 1 >= 0 and int(self.node_to_forbidden_zone.get(path[s - 1], 0)) == zid:
            s -= 1
        while e + 1 < len(path) and int(self.node_to_forbidden_zone.get(path[e + 1], 0)) == zid:
            e += 1

        return s, e
   #临时禁用禁区节点
    def _reroute_between_anchors_avoid_forbidden(self, start_node: int, end_node: int, avoid_nodes: set) -> List[int]:
        """
        在锚点间重规划；临时禁用avoid_nodes（起终点除外）
        """
        bak = self.planner.node_enabled.copy()
        try:
            for n in avoid_nodes:
                n = int(n)
                if n in (start_node, end_node):
                    continue
                r, c = divmod(n, self.cols)
                self.planner.node_enabled[r, c] = False

            self.planner.invalidate_enabled_neighbor_cache()
            seg_path, _, _ = self.planner.find_path(int(start_node), int(end_node))
            return seg_path
        finally:
            self.planner.node_enabled[:, :] = bak
            self.planner.invalidate_enabled_neighbor_cache()

    @staticmethod
    def _local_conflict_pair(conflict: ConflictDetail) -> Optional[Tuple[int, int]]:
        if len(getattr(conflict, "agv_ids", []) or []) < 2:
            return None
        return tuple(sorted((int(conflict.agv_ids[0]), int(conflict.agv_ids[1]))))

    def _local_oscillation_active(self, pair: Tuple[int, int]) -> bool:
        if pair not in self._local_oscillating_pairs:
            return False
        if any(item[0] == pair for item in self._local_conflict_history):
            return True
        self._local_oscillating_pairs.discard(pair)
        self._active_local_yield_order.pop(pair, None)
        return False

    def _record_local_conflict(self, conflict: ConflictDetail) -> bool:
        if passage_order.same_direction(conflict):
            return False
        pair = self._local_conflict_pair(conflict)
        if pair is None:
            return False
        ti = conflict.time_info if isinstance(conflict.time_info, dict) else {}
        node = ti.get("node_index", None)
        location = int(node) if node is not None else str(getattr(conflict, "location", ""))
        signature = (pair, str(conflict.type.value), location)
        recent = list(self._local_conflict_history)
        exact_hits = sum(1 for item in recent if item == signature)
        self._local_conflict_history.append(signature)
        if exact_hits >= 2:
            self._local_oscillating_pairs.add(pair)
            return True
        return False

    def _record_active_local_yield_order(
            self,
            conflict: ConflictDetail,
            results: List[ReplanResult]
    ):
        pair = self._local_conflict_pair(conflict)
        if pair is None:
            return
        high = next((r for r in results if str(getattr(r, "priority", "")) == "high"), None)
        low = next((r for r in results if str(getattr(r, "priority", "")) == "low"), None)
        if low is None:
            return
        high_id = high.agv_id if high is not None else next(
            (int(a) for a in conflict.agv_ids if int(a) != int(low.agv_id)), None)
        if high_id is None:
            return
        if str(getattr(low, "strategy", "")) != "reroute" or getattr(low, "yield_node", None) is None:
            return

        ti = conflict.time_info if isinstance(conflict.time_info, dict) else {}
        try:
            start = float(ti.get("conflict_start", 0.0))
        except Exception:
            start = 0.0
        ends = [start]
        for field_name in ("resume_action_time", "wait_end_time"):
            value = getattr(low, field_name, None)
            try:
                if value is not None and np.isfinite(float(value)):
                    ends.append(float(value))
            except Exception:
                pass
        if max(ends) <= start:
            try:
                ends.append(start + max(0.0, float(low.yield_total_extra_time or 0.0)))
            except Exception:
                pass

        self._active_local_yield_order[pair] = {
            "high_id": int(high_id),
            "low_id": int(low.agv_id),
            "start_time": start,
            "end_time": max(ends),
            "low_path": tuple(int(node) for node in (low.new_path or [])),
            "action_node": low.action_node,
            "action_occurrence": low.action_occurrence,
            "yield_node": low.yield_node,
            "yield_occurrence": low.yield_occurrence,
        }

    def _local_oscillation_priority_override(
            self,
            conflict: ConflictDetail,
            states: Dict[int, AGVState],
            t_conf: float,
            state_by_id: Dict[int, AGVStateAtTime]
    ) -> Optional[Tuple[int, int, AGVStateAtTime, AGVStateAtTime]]:
        if passage_order.same_direction(conflict):
            return None
        pair = self._local_conflict_pair(conflict)
        if pair is None or not self._local_oscillation_active(pair):
            return None
        order = self._active_local_yield_order.get(pair)
        if not order:
            return None
        if not (float(order["start_time"]) <= float(t_conf) <= float(order["end_time"])):
            if float(t_conf) > float(order["end_time"]):
                self._active_local_yield_order.pop(pair, None)
            return None

        high_id, low_id = int(order["high_id"]), int(order["low_id"])
        if high_id not in state_by_id or low_id not in state_by_id:
            self._active_local_yield_order.pop(pair, None)
            return None
        current_low_path = tuple(int(node) for node in (states[low_id].path or []))
        if current_low_path != tuple(order["low_path"]):
            self._active_local_yield_order.pop(pair, None)
            return None
        return high_id, low_id, state_by_id[high_id], state_by_id[low_id]

    @timed_solver_method("replan_path_check")
    def _topology_valid_replan_path(self, result: ReplanResult, speed: float) -> bool:
        path = [int(node) for node in (getattr(result, "new_path", None) or [])]
        if not path:
            return False
        # RMS wait self-steps are wire-only.  Normalize any stationary
        # fragments to one physical node before validating an internal path.
        path = self.timeline_engine._normalize_stationary_wait_fragments(
            path
        )
        result.new_path = list(path)
        stationary_ok, _stationary_error = self.timeline_engine._validate_stationary_wait_encoding(
            path
        )
        if not stationary_ok:
            return False
        for u, v in zip(path, path[1:]):
            if int(u) == int(v):
                continue
            if not self._edge_enabled(u, v):
                return False
            if not np.isfinite(self.timeline_engine.move_time(u, v, speed)):
                return False
        return True

    @timed_solver_method("priority")
    def determine_priority_at_conflict_time(
            self,
            conflict: ConflictDetail,
            states: Dict[int, AGVState]
    ) -> Tuple[int, int, AGVStateAtTime, AGVStateAtTime]:
        if len(conflict.agv_ids) < 2:
            raise ValueError("冲突AGV数量不足2")

        a1_id, a2_id = conflict.agv_ids[0], conflict.agv_ids[1]
        s1, s2 = states[a1_id], states[a2_id]
        t_conf = float(conflict.time_info.get("conflict_start", 0.0))

        s1_at = self.timeline_engine.locate_agv_at_time(a1_id, t_conf)
        s2_at = self.timeline_engine.locate_agv_at_time(a2_id, t_conf)

        elevator_override = self._elevator_priority_override(a1_id, a2_id, s1_at, s2_at)
        if elevator_override is not None:
            return elevator_override

        rollback_override = self._rollback_priority_override(t_conf, a1_id, a2_id, s1_at, s2_at)
        if rollback_override is not None:
            return rollback_override


        local_override = self._local_oscillation_priority_override(
            conflict,
            states,
            t_conf,
            {int(a1_id): s1_at, int(a2_id): s2_at}
        )
        if local_override is not None:
            return local_override

        # An opposite-edge maneuver must still be executable at its entry.
        # Special priority overrides above retain their precedence; the edge
        # handler rejects an override whose selected low AGV cannot act.
        opposite_edge = (
            conflict.type == ConflictType.EDGE_OCCUPY
            and not bool(conflict.time_info.get("same_direction", True))
        )
        if opposite_edge:
            can1 = self._opposite_edge_entry_state(conflict, a1_id) is not None
            can2 = self._opposite_edge_entry_state(conflict, a2_id) is not None
            if can1 != can2:
                if can1:
                    return self._apply_active_yield_constraint(a2_id, a1_id, s2_at, s1_at)
                return self._apply_active_yield_constraint(a1_id, a2_id, s1_at, s2_at)

        # A same-direction conflict already has a physical front/rear order.
        # Keep the existing reservation-order rule so a higher-priority rear
        # AGV never makes the leading AGV wait in the shared lane.
        priority1 = int(getattr(s1, "task_priority", 1) or 1)
        priority2 = int(getattr(s2, "task_priority", 1) or 1)
        priority1 = priority1 if priority1 in (1, 2, 3) else 1
        priority2 = priority2 if priority2 in (1, 2, 3) else 1
        if not passage_order.same_direction(conflict):
            if priority1 != priority2:
                if priority1 > priority2:
                    return self._apply_active_yield_constraint(a1_id, a2_id, s1_at, s2_at)
                return self._apply_active_yield_constraint(a2_id, a1_id, s2_at, s1_at)

        # Establish the fixed order before applying the existing conflict rules.
        fixed_order = (a1_id, a2_id) if a1_id < a2_id else (a2_id, a1_id)
        if priority1 == priority2 and self.resources.key(s1.path[-1]) != self.resources.key(s2.path[-1]):
            boundaries = self.timeline_engine.rms_replan_start_indices
            passes1 = self.resources.key(s2.path[-1]) in self.resources.path(s1.path[boundaries.get(a1_id, 0):])
            passes2 = self.resources.key(s1.path[-1]) in self.resources.path(s2.path[boundaries.get(a2_id, 0):])
            if passes1 != passes2:
                fixed_order = (a1_id, a2_id) if passes1 else (a2_id, a1_id)
        fixed_states = (s1_at, s2_at) if fixed_order[0] == a1_id else (s2_at, s1_at)

        if not passage_order.same_direction(conflict):
            return self._apply_active_yield_constraint(*fixed_order, *fixed_states)

        node_window_priority = self._determine_node_priority_by_window_start(conflict, fixed_order)
        if node_window_priority is not None:
            high_id, low_id = node_window_priority
            high_at = s1_at if int(high_id) == int(a1_id) else s2_at
            low_at = s1_at if int(low_id) == int(a1_id) else s2_at
            return self._apply_active_yield_constraint(high_id, low_id, high_at, low_at)

        ti = conflict.time_info if isinstance(conflict.time_info, dict) else {}
        try:
            w1 = ti.get("agv1_window", None)
            w2 = ti.get("agv2_window", None)
            start1 = float(w1[0])
            start2 = float(w2[0])
        except Exception:
            start1 = start2 = float(t_conf)

        eps = 1e-6
        if start1 < start2 - eps:
            return self._apply_active_yield_constraint(a1_id, a2_id, s1_at, s2_at)
        if start2 < start1 - eps:
            return self._apply_active_yield_constraint(a2_id, a1_id, s2_at, s1_at)
        return self._apply_active_yield_constraint(*fixed_order, *fixed_states)

    def _rollback_priority_override(
            self,
            t_conf: float,
            a1_id: int,
            a2_id: int,
            s1_at: AGVStateAtTime,
            s2_at: AGVStateAtTime
    ) -> Optional[Tuple[int, int, AGVStateAtTime, AGVStateAtTime]]:
        if self.timeline_engine is None or not hasattr(self.timeline_engine, "get_active_rollback_info"):
            return None
        info1 = self.timeline_engine.get_active_rollback_info(int(a1_id), float(t_conf))
        info2 = self.timeline_engine.get_active_rollback_info(int(a2_id), float(t_conf))
        if not info1 and not info2:
            return None
        if info1 and not info2:
            return int(a1_id), int(a2_id), s1_at, s2_at
        if info2 and not info1:
            return int(a2_id), int(a1_id), s2_at, s1_at

        def _rank(agv_id: int, info: Dict) -> Tuple[float, int]:
            try:
                start = float(info.get("start_time", 0.0))
            except Exception:
                start = 0.0
            return start, int(agv_id)

        if _rank(a1_id, info1) <= _rank(a2_id, info2):
            return int(a1_id), int(a2_id), s1_at, s2_at
        return int(a2_id), int(a1_id), s2_at, s1_at

    def get_action_node(self, s: AGVStateAtTime) -> Optional[int]:
        if s.current_position_type == "node":
            return s.current_node
        if s.current_position_type == "edge" and s.current_edge is not None:
            return s.current_edge[1]
        return None

    def _normalize_predictive_action_state(self, st: AGVStateAtTime, conflict_time: float) -> AGVStateAtTime:
        boundary = self.timeline_engine.rms_replan_start_indices.get(int(st.agv_id), 0)
        action_index = int(st.path_index) + (1 if st.current_position_type == 'edge' else 0)
        if action_index <= boundary:
            # The controller will finish its issued prefix even during planning.
            timeline = self.timeline_engine.timelines[int(st.agv_id)]
            execution = self.timeline_engine.rms_execution_profiles.get(int(st.agv_id), {})
            ready_at = float(timeline.arrival_times[boundary]) + float(
                execution.get('fixed_waits', {}).get(boundary, 0.0)
            )
            return AGVStateAtTime(
                agv_id=st.agv_id, current_position_type='node', current_node=st.path[boundary],
                current_edge=None, edge_progress=None, path_index=boundary,
                path=list(st.path), speed=st.speed,
                action_ready_delay=max(0.0, ready_at - float(conflict_time)))
        return st

    def _action_occurrence(self, st: AGVStateAtTime) -> Optional[int]:
        action_index = int(st.path_index)
        if st.current_position_type == "edge" and st.current_edge is not None:
            action_index += 1
        return self._occurrence_at_index(
            st.path,
            action_index
        )

    def _region_exit_priority_ids(self, conflict: ConflictDetail,
                                  st1: AGVStateAtTime,
                                  st2: AGVStateAtTime,
                                  normal_high_id: int,
                                  normal_low_id: int) -> Optional[Tuple[int, int]]:
        """Protect a normally-low AGV only while it still occupies its exit region."""
        state_by_id = {int(st1.agv_id): st1, int(st2.agv_id): st2}
        normal_high_id = int(normal_high_id)
        normal_low_id = int(normal_low_id)
        low_state = state_by_id.get(normal_low_id)
        high_state = state_by_id.get(normal_high_id)
        if low_state is None or high_state is None:
            return None

        region_id = 0
        if low_state.current_position_type == "node" and low_state.current_node is not None:
            region_id = int(self.node_to_control_region.get(int(low_state.current_node), 0))
        elif low_state.current_position_type == "edge" and low_state.current_edge is not None:
            edge_start, _ = map(int, low_state.current_edge)
            region_id = int(self.node_to_control_region.get(edge_start, 0))
        if region_id <= 0:
            return None

        high_idx = self._extract_conflict_path_index(conflict, normal_high_id)
        high_path = list(high_state.path or [])
        if high_idx is None or not high_path:
            return None
        high_idx = max(0, min(int(high_idx), len(high_path) - 1))

        def _rid(node: int) -> int:
            return int(self.node_to_control_region.get(int(node), 0))

        for i in range(max(0, high_idx - 1), len(high_path) - 1):
            if _rid(high_path[i]) != region_id and _rid(high_path[i + 1]) == region_id:
                return normal_low_id, normal_high_id
        return None

    def _get_action_neighbors(self, action_node: int) -> List[Tuple[int, float]]:
        neighbors = []
        reachable_indices = np.where(self.map_data["reachable"][action_node, :] == 1)[0]
        for nb in reachable_indices:
            nb = int(nb)
            if nb == action_node:
                continue
            r, c = divmod(nb, self.cols)
            if not bool(self.map_data["node_enabled"][r, c]):
                continue
            if not self._edge_enabled(action_node, nb):
                continue
            d = self._edge_cost(action_node, nb)
            if d < 0:
                continue
            neighbors.append((nb, d))
        return neighbors

    def _extract_conflict_path_index(self, conflict: Optional[ConflictDetail], agv_id: int) -> Optional[int]:
        """从 ConflictDetail.time_info 中提取指定 AGV 在本次冲突里的路径位置。"""
        if conflict is None or not isinstance(conflict.time_info, dict):
            return None
        ti = conflict.time_info
        try:
            agv_id = int(agv_id)
        except Exception:
            return None

        # 节点冲突字段
        for prefix in ("agv1", "agv2"):
            if ti.get(f"{prefix}_id") == agv_id and ti.get(f"{prefix}_path_index") is not None:
                try:
                    return int(ti.get(f"{prefix}_path_index"))
                except Exception:
                    return None

        # 边冲突字段：edge_index 表示边的起点 index；重合段判断时后续会同时考虑 index 和 index+1
        for prefix in ("agv1", "agv2"):
            if ti.get(f"{prefix}_id") == agv_id and ti.get(f"{prefix}_edge_index") is not None:
                try:
                    return int(ti.get(f"{prefix}_edge_index"))
                except Exception:
                    return None
        return None

    def _opposite_overlap_segment_nodes(
            self,
            low_path: List[int],
            high_path: List[int],
            low_ref_idx: Optional[int] = None,
            high_ref_idx: Optional[int] = None,
            action_node: Optional[int] = None
    ) -> set:
        """
        计算两条路径的“相向重合段”节点集合。

        这里不再使用“候选点是否在高/低优先级完整路径中”作为排除条件，
        而是只排除当前冲突对应的相向重合段。

        逻辑：枚举 low_path[i:] 与 high_path[j:] 的反向连续匹配段，即：
            low_path[i + k] == high_path[j - k]
        然后优先选择包含本次冲突 path_index / edge_index 的段；若缺少 index，
        则选择包含 action_node 的最长反向重合段。
        """
        low = self.resources.path(low_path or [])
        high = self.resources.path(high_path or [])
        if not low or not high:
            return set()

        candidates = []  # (low_start, low_end, high_start, high_end, nodes)
        for i in range(len(low)):
            for j in range(len(high)):
                if low[i] != high[j]:
                    continue
                a, b = i, j
                nodes = []
                while a < len(low) and b >= 0 and int(low[a]) == int(high[b]):
                    nodes.append(int(low[a]))
                    a += 1
                    b -= 1
                if nodes:
                    candidates.append((i, a - 1, b + 1, j, set(nodes)))

        if not candidates:
            return set()

        def _contains_low(c):
            ls, le, _, _, _ = c
            if low_ref_idx is None:
                return False
            refs = {int(low_ref_idx)}
            # 边冲突时 edge_index 是起点，边终点也属于重合段参考
            if int(low_ref_idx) + 1 < len(low):
                refs.add(int(low_ref_idx) + 1)
            return any(ls <= r <= le for r in refs)

        def _contains_high(c):
            _, _, hs, he, _ = c
            if high_ref_idx is None:
                return False
            refs = {int(high_ref_idx)}
            if int(high_ref_idx) + 1 < len(high):
                refs.add(int(high_ref_idx) + 1)
            return any(hs <= r <= he for r in refs)

        def _contains_action(c):
            if action_node is None:
                return False
            return self.resources.key(action_node) in c[4]

        # 优先选择同时包含本次低/高 AGV 冲突位置的重合段
        ranked = []
        for c in candidates:
            score = 0
            if _contains_low(c):
                score += 4
            if _contains_high(c):
                score += 4
            if _contains_action(c):
                score += 2
            score += len(c[4]) * 0.01
            ranked.append((score, c))

        ranked.sort(key=lambda x: x[0], reverse=True)
        best_score, best = ranked[0]
        # 如果完全没有参考命中，避免误把整条路径公共点都当作本次重合段。
        if best_score < 2:
            return set()
        return {n for n in low_path if self.resources.key(n) in best[4]}


    def _conflict_start_time(self, conflict: Optional[ConflictDetail]) -> float:
        if conflict is None or not isinstance(getattr(conflict, "time_info", None), dict):
            return 0.0
        ti = conflict.time_info
        for k in ("conflict_start", "start", "time", "t"):
            if ti.get(k) is not None:
                try:
                    return float(ti.get(k))
                except Exception:
                    pass
        # 兼容窗口字段：[start, end]
        for k in ("agv1_window", "agv2_window", "low_window", "high_window"):
            v = ti.get(k)
            if isinstance(v, (list, tuple)) and len(v) >= 1:
                try:
                    return float(v[0])
                except Exception:
                    pass
        return 0.0

    def _high_priority_future_nodes(
            self,
            high_path: List[int],
            high_ref_idx: Optional[int]
    ) -> set:
        """
        高优先级后续路径节点集合。

        普通避让点不能落在高优先级AGV后续将经过的节点上，
        否则低优先级AGV去该点等待仍可能制造新的节点/区域冲突。
        若无法定位 high_ref_idx，则保守使用高优先级完整路径。
        """
        high = [int(x) for x in (high_path or [])]
        if not high:
            return set()
        if high_ref_idx is None:
            return self.resources.expand(high)
        try:
            idx = max(0, min(int(high_ref_idx), len(high) - 1))
        except Exception:
            return self.resources.expand(high)
        return self.resources.expand(high[idx:])

    def _high_priority_future_nodes_by_time(
            self,
            high_path: List[int],
            high_agv_id: Optional[int],
            conflict: Optional[ConflictDetail],
            fallback_ref_idx: Optional[int]
    ) -> set:
        high = [int(x) for x in (high_path or [])]
        if not high:
            return set()
        if self.timeline_engine is None or high_agv_id is None:
            return self._high_priority_future_nodes(high, fallback_ref_idx)
        try:
            t = self._conflict_start_time(conflict)
            st = self.timeline_engine.locate_agv_at_time(int(high_agv_id), float(t))
            idx = int(st.path_index)
            if st.current_position_type == "edge":
                idx += 1
            idx = max(0, min(idx, len(high) - 1))
            return self.resources.expand(high[idx:])
        except Exception:
            return self._high_priority_future_nodes(high, fallback_ref_idx)

    def _low_passed_nodes_for_yield(self, low_agv_state: AGVStateAtTime) -> set:
        path = [int(x) for x in (getattr(low_agv_state, "path", None) or [])]
        if not path:
            return set()
        try:
            idx = int(getattr(low_agv_state, "path_index", 0))
        except Exception:
            idx = 0
        idx = max(0, min(idx, len(path) - 1))
        if getattr(low_agv_state, "current_position_type", "") == "edge":
            end = idx + 1
        else:
            end = idx
        return set(path[:max(0, min(end, len(path)))])

    def _low_passed_original_nodes_for_yield(
            self,
            low_agv_state: AGVStateAtTime,
            action_node: int,
            low_original_path: Optional[List[int]]
    ) -> set:
        original = [int(x) for x in (low_original_path or [])]
        if not original:
            return self._low_passed_nodes_for_yield(low_agv_state)

        path = [int(x) for x in (getattr(low_agv_state, "path", None) or [])]
        try:
            prefer = int(getattr(low_agv_state, "path_index", 0))
        except Exception:
            prefer = 0
        if getattr(low_agv_state, "current_position_type", "") == "edge":
            prefer += 1
        prefer = max(0, min(prefer, len(path) - 1)) if path else 0

        action_node = int(action_node)
        candidates = [i for i, n in enumerate(original) if int(n) == action_node]

        original_idx = None
        if candidates:
            next_node = int(path[prefer + 1]) if path and prefer + 1 < len(path) else None
            if next_node is not None:
                matched = [
                    i for i in candidates
                    if i + 1 < len(original) and int(original[i + 1]) == next_node
                ]
                if matched:
                    original_idx = matched[0]

            if original_idx is None:
                prev_node = int(path[prefer - 1]) if path and prefer - 1 >= 0 else None
                if prev_node is not None:
                    matched = [
                        i for i in candidates
                        if i - 1 >= 0 and int(original[i - 1]) == prev_node
                    ]
                    if matched:
                        original_idx = matched[0]

            if original_idx is None:
                original_idx = candidates[0]
        elif path:
            neighbors = []
            if prefer - 1 >= 0:
                neighbors.append(int(path[prefer - 1]))
            if prefer + 1 < len(path):
                neighbors.append(int(path[prefer + 1]))
            for nb in neighbors:
                if nb in original:
                    original_idx = original.index(nb)
                    break

        if original_idx is None:
            return self._low_passed_nodes_for_yield(low_agv_state)
        return set(original[:max(0, int(original_idx))])

    def _high_current_approach_nodes(
            self,
            high_agv_id: Optional[int],
            conflict: Optional[ConflictDetail],
            action_node: int
    ) -> set:
        """Nodes the low-priority AGV must not use for local side-yield.

        If the high-priority AGV is currently moving from U -> action_node,
        U is the approach node, not a valid side-yield target.
        """
        if self.timeline_engine is None or high_agv_id is None:
            return set()
        try:
            t = self._conflict_start_time(conflict)
            st = self.timeline_engine.locate_agv_at_time(int(high_agv_id), float(t))
        except Exception:
            return set()
        if st is None or st.current_position_type != "edge" or st.current_edge is None:
            return set()
        try:
            u, v = int(st.current_edge[0]), int(st.current_edge[1])
            action_node = int(action_node)
        except Exception:
            return set()
        if self.resources.key(v) == self.resources.key(action_node):
            return self.resources.expand([u])
        return set()

    def _node_free_for_yield(
            self,
            yield_node: int,
            check_time: float,
            low_agv_id: Optional[int]
    ) -> Tuple[bool, str]:
        if self.timeline_engine is None:
            return True, ""
        yield_node = int(yield_node)
        context = self.timeline_engine.map_data.get('rms_context', {})
        parked = context.get('parked_locks', {})
        robot = context.get('robot_name_by_agv_id', {}).get(low_agv_id)
        if parked.get(self.timeline_engine.map_data['node_names'][yield_node]) not in (None, robot):
            return False, "parked station"
        for agv_id in list(getattr(self.timeline_engine, "timelines", {}).keys()):
            try:
                agv_id = int(agv_id)
                if low_agv_id is not None and agv_id == int(low_agv_id):
                    continue
                st = self.timeline_engine.locate_agv_at_time(agv_id, float(check_time))
            except Exception:
                continue
            if st is None:
                continue
            if st.current_position_type == "node" and st.current_node is not None:
                if self.resources.key(st.current_node) == self.resources.key(yield_node):
                    return False, f"node occupied by AGV{agv_id} at {float(check_time):.2f}"
        return True, ""

    def _node_reservation_free_for_yield(
            self,
            yield_node: int,
            start_time: float,
            end_time: float,
            low_agv_id: Optional[int]
    ) -> Tuple[bool, str]:
        if self.timeline_engine is None:
            return True, ""
        try:
            yield_node = int(yield_node)
            start_time = float(start_time)
            end_time = float(end_time)
        except Exception:
            return True, ""
        if not np.isfinite(start_time) or not np.isfinite(end_time):
            return True, ""
        if end_time < start_time:
            start_time, end_time = end_time, start_time

        for node in self.resources.aliases.get(yield_node, (yield_node,)):
            for w in self.timeline_engine.node_occupy.get(node, ()):
                if w.agv_id == low_agv_id:
                    continue
                if max(start_time, w.start) <= min(end_time, w.end):
                    return False, f"node preoccupied by AGV{w.agv_id} at [{w.start:.2f}, {w.end:.2f}]"
        return True, ""

    def _control_region_free_for_yield(
            self,
            yield_node: int,
            check_time: float,
            low_agv_id: Optional[int],
            start_time: Optional[float] = None,
            end_time: Optional[float] = None
    ) -> Tuple[bool, str]:
        region_id = int(self.node_to_control_region.get(int(yield_node), 0))
        if region_id <= 0 or self.timeline_engine is None:
            return True, ""

        if start_time is not None and end_time is not None:
            try:
                start_time = float(start_time)
                end_time = float(end_time)
            except (TypeError, ValueError):
                start_time = end_time = None
            if (
                    start_time is not None
                    and end_time is not None
                    and np.isfinite(start_time)
                    and np.isfinite(end_time)
            ):
                if end_time < start_time:
                    start_time, end_time = end_time, start_time
                region_nodes = {
                    int(node)
                    for node in self.control_region_to_nodes.get(region_id, [])
                }
                for agv_id, tl in list(getattr(self.timeline_engine, "timelines", {}).items()):
                    try:
                        agv_id = int(agv_id)
                        if low_agv_id is not None and agv_id == int(low_agv_id):
                            continue
                    except Exception:
                        continue
                    node_windows = getattr(tl, "node_windows", {})
                    for node in region_nodes:
                        for w in node_windows.get(node, []):
                            try:
                                ws, we = float(w.start), float(w.end)
                            except Exception:
                                continue
                            if max(start_time, ws) <= min(end_time, we):
                                return (
                                    False,
                                    f"control region {region_id} preoccupied by AGV{agv_id} "
                                    f"at node {node} [{ws:.2f}, {we:.2f}]"
                                )

        for agv_id in list(getattr(self.timeline_engine, "timelines", {}).keys()):
            try:
                agv_id = int(agv_id)
                if low_agv_id is not None and agv_id == int(low_agv_id):
                    continue
                st = self.timeline_engine.locate_agv_at_time(agv_id, float(check_time))
            except Exception:
                continue
            if st is None:
                continue

            occupied_region = 0
            if st.current_position_type == "node" and st.current_node is not None:
                occupied_region = int(self.node_to_control_region.get(int(st.current_node), 0))
            elif st.current_position_type == "edge" and st.current_edge is not None:
                _, v = st.current_edge
                occupied_region = int(self.node_to_control_region.get(int(v), 0))

            if occupied_region == region_id:
                return False, f"control region {region_id} occupied by AGV{agv_id} at {float(check_time):.2f}"

        return True, ""

    def find_local_yield_neighbor(
            self,
            action_node: int,
            high_path: List[int],
            low_agv_state: AGVStateAtTime,
            conflict: Optional[ConflictDetail] = None,
            high_agv_id: Optional[int] = None,
            low_agv_id: Optional[int] = None,
            low_original_path: Optional[List[int]] = None,
            action_leave_time: Optional[float] = None
    ) -> Tuple[Optional[int], str]:
        low_path = [int(x) for x in (getattr(low_agv_state, "path", None) or [])]
        if low_agv_id is None:
            low_agv_id = getattr(low_agv_state, "agv_id", None)
        high_ref = self._extract_conflict_path_index(conflict, high_agv_id) if high_agv_id is not None else None
        high_future_nodes = self._high_priority_future_nodes_by_time(high_path or [], high_agv_id, conflict, high_ref)
        high_approach_nodes = self._high_current_approach_nodes(high_agv_id, conflict, action_node)
        low_passed_nodes = self._low_passed_original_nodes_for_yield(
            low_agv_state, int(action_node), low_original_path
        )
        conflict_start = self._conflict_start_time(conflict)
        if action_leave_time is None:
            action_leave_time = self.timeline_engine.local_yield_departure(low_agv_state, conflict_start)
        speed = float(getattr(low_agv_state, "speed", 1.0) or 1.0)

        best_node, best_cost = None, float("inf")
        rejected_reasons = []
        for nb, go_cost in self._get_action_neighbors(action_node):
            nb = int(nb)
            if nb in self.forbidden_nodes:
                rejected_reasons.append(f"{nb}:forbidden")
                continue
            if nb in low_passed_nodes:
                rejected_reasons.append(f"{nb}:in low passed path")
                continue
            if nb in high_future_nodes:
                rejected_reasons.append(f"{nb}:in high future path")
                continue
            if nb in high_approach_nodes:
                rejected_reasons.append(f"{nb}:in high approach edge")
                continue
            if not self._edge_enabled(nb, action_node):
                rejected_reasons.append(f"{nb}:no return edge")
                continue
            back_cost = self._edge_cost(nb, action_node)
            if back_cost < 0:
                rejected_reasons.append(f"{nb}:invalid return cost")
                continue
            go_time = self.timeline_engine.move_time(action_node, nb, speed)
            if not np.isfinite(go_time):
                go_time = float(go_cost) / speed if speed > 0 else float("inf")
            check_time = float(action_leave_time) + max(0.0, float(go_time))
            if self._edge_enabled(nb, action_node):
                back_time = self.timeline_engine.move_time(nb, action_node, speed)
                if not np.isfinite(back_time):
                    back_time = max(0.0, float(back_cost) / speed) if speed > 0 else float("inf")
            else:
                back_time = go_time
            lock_end_time = check_time + max(0.0, float(back_time))
            reservation_ok, reservation_msg = self._node_reservation_free_for_yield(
                nb, action_leave_time, lock_end_time, low_agv_id
            )
            if not reservation_ok:
                rejected_reasons.append(f"{nb}:{reservation_msg}")
                continue
            node_ok, node_msg = self._node_free_for_yield(nb, check_time, low_agv_id)
            if not node_ok:
                rejected_reasons.append(f"{nb}:{node_msg}")
                continue
            region_ok, region_msg = self._control_region_free_for_yield(
                nb, check_time, low_agv_id, action_leave_time, lock_end_time
            )
            if not region_ok:
                rejected_reasons.append(f"{nb}:{region_msg}")
                continue
            rt = float(go_cost) + float(back_cost)
            if rt < best_cost:
                best_cost, best_node = rt, nb

        if best_node is None:
            detail = "; ".join(rejected_reasons[:8])
            if len(rejected_reasons) > 8:
                detail += f"; ... total {len(rejected_reasons)} rejected"
            return None, f"local yield_node unavailable: {detail}"
        return best_node, ""

    def find_rollback_yield_neighbor(
            self,
            rollback_node: int,
            high_path: List[int],
            overlap_nodes: set,
            high_ref_idx: Optional[int] = None,
            rollback_arrival_time: Optional[float] = None,
            speed: float = 1.0,
            low_agv_id: Optional[int] = None
    ) -> Tuple[Optional[int], str]:
        rollback_node = int(rollback_node)
        overlap_nodes = self.resources.expand(overlap_nodes or ())
        high_future_nodes = self._high_priority_future_nodes(high_path or [], high_ref_idx)
        speed = float(speed or 1.0)

        best_node, best_cost = None, float("inf")
        rejected_reasons = []
        engine = self.timeline_engine
        robot = engine.map_data.get('rms_context', {}).get('robot_name_by_agv_id', {}).get(low_agv_id)
        locked = passage_order._other_station_locks(engine, robot) if robot else set()
        for nb, go_cost in self._get_action_neighbors(rollback_node):
            nb = int(nb)
            if nb in locked:
                rejected_reasons.append(f"{nb}:locked by another robot")
                continue
            if nb in overlap_nodes:
                rejected_reasons.append(f"{nb}:in overlap_segment")
                continue
            if nb in high_future_nodes:
                rejected_reasons.append(f"{nb}:in high future path")
                continue
            if nb in self.forbidden_nodes:
                rejected_reasons.append(f"{nb}:forbidden")
                continue
            if not self._edge_enabled(nb, rollback_node):
                rejected_reasons.append(f"{nb}:no return edge")
                continue
            back_cost = self._edge_cost(nb, rollback_node)
            if back_cost < 0:
                rejected_reasons.append(f"{nb}:invalid return cost")
                continue
            go_time = self.timeline_engine.move_time(rollback_node, nb, speed)
            if not np.isfinite(go_time):
                go_time = float(go_cost) / speed if speed > 0 else float("inf")
            check_time = (0.0 if rollback_arrival_time is None else float(rollback_arrival_time)) + max(0.0, float(go_time))
            node_ok, node_msg = self._node_free_for_yield(nb, check_time, low_agv_id)
            if not node_ok:
                rejected_reasons.append(f"{nb}:{node_msg}")
                continue
            region_ok, region_msg = self._control_region_free_for_yield(nb, check_time, low_agv_id)
            if not region_ok:
                rejected_reasons.append(f"{nb}:{region_msg}")
                continue
            rt = float(go_cost) + float(back_cost)
            if rt < best_cost:
                best_cost, best_node = rt, nb

        if best_node is None:
            detail = "; ".join(rejected_reasons[:8])
            if len(rejected_reasons) > 8:
                detail += f"; ... total {len(rejected_reasons)} rejected"
            return None, f"rollback yield_node unavailable: {detail}"
        return best_node, ""

    def _split_prefix_suffix_by_time_state(
            self,
            s: AGVState,
            st: AGVStateAtTime,
            action_node: int
    ) -> Tuple[List[int], List[int]]:
        if not s.path:
            return [], []

        idx = st.path_index if st.current_position_type == "node" else st.path_index + 1
        idx = max(0, min(idx, len(s.path) - 1))

        if s.path[idx] != action_node:
            candidates = [i for i, n in enumerate(s.path) if n == action_node]
            if not candidates:
                return s.path[:], []
            idx = min(candidates, key=lambda i: abs(i - idx))

        return s.path[:idx + 1], s.path[idx + 1:]

    @staticmethod
    def _compact(path: List[int]) -> List[int]:
        # 不再压缩相邻重复节点。
        # 在本系统中，重复节点可能表示同一物理节点的不同 occurrence/等待锚点；
        # 压缩会把 110->109->109[等待]->110 错改成 110->109->110，
        # 从而导致等待注入和后续冲突检测错位。
        return list(path or [])

    def build_local_detour_and_return_path(
            self,
            s: AGVState,
            st_low: AGVStateAtTime,
            action_node: int,
            yield_node: int
    ) -> List[int]:
        prefix, suffix = self._split_prefix_suffix_by_time_state(s, st_low, action_node)
        action_occurrence = self._occurrence_at_index(s.path, len(prefix) - 1)
        for order in self._active_local_yield_order.values():
            if (order["low_id"] == s.agv_id
                    and order["low_path"] == tuple(s.path)
                    and order["action_node"] == action_node
                    and order["action_occurrence"] == action_occurrence
                    and order["yield_node"] == yield_node
                    and suffix[:2] == [yield_node, action_node]):
                # The same maneuver at the same occurrence is already present.
                return s.path[:]
        return self._compact(prefix + [yield_node, action_node] + suffix)

    # ===== 结果构建 =====
    @timed_solver_method("wait_plan")
    def generate_wait_plan(
            self,
            s: AGVState,
            priority: str,
            action_node: int,
            start_t: float,
            end_t: float,
            reason: str,
            action_occurrence: Optional[int] = None
    ) -> ReplanResult:
        wt = max(0.0, float(end_t) - float(start_t))

        return self._mk_result(
            agv_id=s.agv_id,
            priority=priority,
            strategy="wait",
            status="success",
            feasible=True,
            requested_strategy="wait",
            wait_time=wt,
            new_path=s.path[:],
            action_node=action_node,
            action_occurrence=(
                action_occurrence if action_occurrence is not None
                else self._occurrence_for_action_at_time(s, action_node, start_t)
            ),
            wait_node=action_node,
            yield_node=None,
            yield_occurrence=None,
            wait_start_time=start_t,
            wait_end_time=end_t,
            yield_maneuver_time=0.0,
            yield_wait_time=0.0,
            yield_total_extra_time=0.0,
            resume_node=action_node,
            resume_action_time=end_t,
            reason=reason
        )

    def _path_index_for_state_action(self, path: List[int], st: AGVStateAtTime, action_node: int) -> Optional[int]:
        """定位当前策略动作点在路径中的 index；重复节点时优先使用状态 index。"""
        if not path:
            return None
        prefer = st.path_index if st.current_position_type == "node" else st.path_index + 1
        prefer = max(0, min(int(prefer), len(path) - 1))
        if int(path[prefer]) == int(action_node):
            return prefer
        candidates = [i for i, n in enumerate(path) if int(n) == int(action_node)]
        if not candidates:
            return None
        return min(candidates, key=lambda i: abs(i - prefer))

    def _path_travel_time(self, nodes: List[int], speed: float) -> float:
        total = 0.0
        for u, v in zip(nodes, nodes[1:]):
            mt = self.timeline_engine.move_time(int(u), int(v), speed)
            if not np.isfinite(mt):
                return float("inf")
            total += float(mt)
        return total

    def _occurrence_at_index(self, path: List[int], idx: int) -> Optional[int]:
        if not path or idx is None or idx < 0 or idx >= len(path):
            return None
        return self._build_occ_list(path)[idx][1]

    def _original_action_index(self, s: AGVState, action_node: int, action_idx: int) -> Optional[int]:
        """Locate action_node on the unmodified task path for rollback direction only."""
        original = [int(x) for x in (getattr(s, "original_path", None) or [])]
        current = [int(x) for x in (s.path or [])]
        if not original:
            return None
        action_node = int(action_node)
        candidates = [i for i, n in enumerate(original) if int(n) == action_node]
        if not candidates:
            return None

        next_node = None
        if current and 0 <= int(action_idx) + 1 < len(current):
            next_node = int(current[int(action_idx) + 1])
        if next_node is not None:
            forward = [i for i in candidates if i + 1 < len(original) and int(original[i + 1]) == next_node]
            if forward:
                return forward[0]

        prev_node = None
        if current and 0 <= int(action_idx) - 1 < len(current):
            prev_node = int(current[int(action_idx) - 1])
        if prev_node is not None:
            backward = [i for i in candidates if i - 1 >= 0 and int(original[i - 1]) == prev_node]
            if backward:
                return backward[0]

        return candidates[0]

    def _rollback_original_entry(
            self,
            s: AGVState,
            action_node: int,
            action_idx: int
    ) -> Tuple[Optional[int], Optional[List[int]]]:
        """
        Return the original-path entry used by rollback.

        If action_node is on original_path, the entry is action_node itself.
        If action_node is a temporary reroute/rollback node, first step back to
        an adjacent node that belongs to original_path, then continue rollback
        along original_path from that entry.
        """
        original = [int(x) for x in (getattr(s, "original_path", None) or [])]
        current = [int(x) for x in (s.path or [])]
        if not original or not current:
            return None, None

        action_node = int(action_node)
        original_idx = self._original_action_index(s, action_node, action_idx)
        if original_idx is not None:
            return int(original_idx), [action_node]

        # A temporary strategy may have inserted several nodes before the
        # current action point. Walk that already-built prefix backwards until
        # it reconnects to the preserved task path, then use the task path only
        # for choosing the actual rollback direction.
        entry_path = [action_node]
        for j in range(int(action_idx) - 1, -1, -1):
            nb = int(current[j])
            if not self._edge_enabled(entry_path[-1], nb):
                break
            entry_path.append(nb)
            candidates = [i for i, n in enumerate(original) if int(n) == nb]
            if candidates:
                return int(candidates[0]), entry_path

        return None, None

    def _reverse_edges_enabled_for_nodes(self, nodes: List[int]) -> bool:
        if not nodes or len(nodes) < 2:
            return False
        stationary_ok, _stationary_error = self.timeline_engine._validate_stationary_wait_encoding(nodes)
        if not stationary_ok:
            return False
        for u, v in zip(nodes, nodes[1:]):
            if int(u) == int(v):
                continue
            if not self._edge_enabled(int(u), int(v)):
                return False
            mt = self.timeline_engine.move_time(int(u), int(v), 1.0)
            if not np.isfinite(mt):
                return False
        return True

    def build_rollback_avoidance_path_from_original(
            self,
            s: AGVState,
            action_idx: int,
            original_entry_idx: int,
            original_anchor_idx: int,
            yield_node: int,
            entry_path: Optional[List[int]] = None
    ) -> List[int]:
        path = [int(x) for x in (s.path or [])]
        original = [int(x) for x in (getattr(s, "original_path", None) or [])]
        entry_path = [int(x) for x in (entry_path or [path[action_idx]])]
        prefix = path[:action_idx + 1]
        rollback_back = entry_path[1:] + list(reversed(original[original_anchor_idx:original_entry_idx]))
        rollback_node = int(original[original_anchor_idx])
        forward_back_to_entry = original[original_anchor_idx + 1:original_entry_idx + 1]
        # entry_path is action -> ... -> original entry.  After rollback,
        # return over the same temporary segment before resuming its suffix.
        forward_back_to_action = list(reversed(entry_path[:-1]))
        suffix_after_action = path[action_idx + 1:]
        body = (
            prefix + rollback_back + [int(yield_node), rollback_node]
            + forward_back_to_entry + forward_back_to_action
        )
        if body and suffix_after_action and int(body[-1]) == int(suffix_after_action[0]):
            suffix_after_action = suffix_after_action[1:]
        return self._compact(body + suffix_after_action)

    def build_rollback_wait_path_from_original(
            self,
            s: AGVState,
            action_idx: int,
            original_entry_idx: int,
            original_rollback_idx: int,
            entry_path: Optional[List[int]] = None
    ) -> List[int]:
        path = [int(x) for x in (s.path or [])]
        original = [int(x) for x in (getattr(s, "original_path", None) or [])]
        entry_path = [int(x) for x in (entry_path or [path[action_idx]])]
        prefix = path[:action_idx + 1]
        rollback_back = entry_path[1:] + list(reversed(original[original_rollback_idx:original_entry_idx]))
        forward_back_to_entry = original[original_rollback_idx + 1:original_entry_idx + 1]
        forward_back_to_action = list(reversed(entry_path[:-1]))
        suffix_after_action = path[action_idx + 1:]
        body = prefix + rollback_back + forward_back_to_entry + forward_back_to_action
        if body and suffix_after_action and int(body[-1]) == int(suffix_after_action[0]):
            suffix_after_action = suffix_after_action[1:]
        return self._compact(body + suffix_after_action)

    def _high_leave_node_time(self, high_agv: Optional[AGVState], node: int, high_ref_idx: Optional[int], with_visit=False):
        if high_agv is None or self.timeline_engine is None:
            return None
        tl = self.timeline_engine.timelines.get(int(high_agv.agv_id))
        if tl is None:
            return None
        path = [int(x) for x in (tl.path or [])]
        if not path:
            return None
        start = 0 if high_ref_idx is None else max(0, min(int(high_ref_idx), len(path) - 1))
        candidates = [i for i in range(start, len(path)) if self.resources.key(path[i]) == self.resources.key(node)]
        if not candidates:
            candidates = [i for i, n in enumerate(path) if self.resources.key(n) == self.resources.key(node)]
        if not candidates:
            return None
        idx = candidates[0]
        if 0 <= idx < len(tl.leave_times):
            value = float(tl.unlock_times[idx])
            return (value, idx) if with_visit else value
        return None

    def _high_leave_overlap_time(
            self,
            high_agv: Optional[AGVState],
            overlap_nodes: set,
            high_ref_idx: Optional[int], with_visit=False
    ):
        if high_agv is None or self.timeline_engine is None:
            return None
        tl = self.timeline_engine.timelines.get(int(high_agv.agv_id))
        if tl is None:
            return None
        path = [int(x) for x in (tl.path or [])]
        overlap_nodes = self.resources.expand(overlap_nodes or ())
        if not path or not overlap_nodes:
            return None
        start = 0 if high_ref_idx is None else max(0, min(int(high_ref_idx), len(path) - 1))
        # Stop at the first exit. A later return belongs to a different visit.
        times = []
        for i in range(start, min(len(path), len(tl.leave_times))):
            if path[i] in overlap_nodes:
                times.append((float(tl.unlock_times[i]), i))
            elif times and start in (tl.strategy_edge_indices or ()):
                break
        if not times:
            times = [
                (float(tl.unlock_times[i]), i)
                for i in range(0, min(len(path), len(tl.leave_times)))
                if int(path[i]) in overlap_nodes
        ]
        if not times:
            return None
        latest = max(times)
        return latest if with_visit else latest[0]

    def _crossing_wait(self, conflict, low_state, high_id, low_at, action_node):
        low_ready = self.timeline_engine.low_ready_time_from_state(low_at)
        ws, we = self.timeline_engine.wait_window_by_conflict_info(
            conflict_time_info=conflict.time_info,
            high_agv_id=high_id,
            low_ready_time=low_ready,
            safety_interval=self.safety_interval
        )
        occurrence = self._action_occurrence(low_at)
        if (conflict.time_info.get('terminal_crossing')
                and self.resources.key(action_node) == self.resources.key(conflict.time_info['node_index'])):
            # A wait on the goal itself blocks the through vehicle.
            aid = low_state.agv_id
            timeline = self.timeline_engine.timelines[aid]
            boundary = self.timeline_engine.rms_replan_start_indices.get(aid, 0)
            occupied = {self.resources.key(n) for other_id, other in self.timeline_engine.timelines.items()
                        if other_id != aid for n in other.path}
            hold = next((i for i in range(len(timeline.path) - 2, boundary - 1, -1)
                         if self.resources.key(timeline.path[i]) not in occupied
                         and not self.node_to_control_region.get(timeline.path[i], 0)), None)
            if hold is None:
                through = self.resources.path(self.timeline_engine.timelines[high_id].path)
                if (self.resources.key(timeline.path[boundary]) in through
                        or self.node_to_control_region.get(timeline.path[boundary], 0)):
                    return self._mk_result(agv_id=aid, priority='low', strategy='wait', status='failed',
                                           feasible=False, reason='terminal crossing: no adjustable wait before goal')
                hold = boundary
            action_node = timeline.path[hold]
            occurrence = self._occurrence_at_index(timeline.path, hold)
            ws = float(timeline.leave_times[hold])
            _, we = self.timeline_engine.wait_window_by_conflict_info(
                conflict.time_info, high_id, 0.0, self.safety_interval)
        return self.generate_wait_plan(
            s=low_state,
            priority="low",
            action_node=action_node,
            start_t=ws,
            end_t=we,
            reason="cross: action_node非冲突节点，到action_node后等待",
            action_occurrence=occurrence
        )
    #禁区
    def handle_forbidden_zone_conflict(self, conflict: ConflictDetail, states: Dict[int, AGVState]) -> ReplanResult:
        """
        禁区=空间硬约束：
        - 必须绕行，不允许wait解
        - 无解返回failed
        """
        agv_id = int(conflict.agv_ids[0])
        s = states[agv_id]
        path = s.path[:]

        edge_info = conflict.time_info.get("forbidden_edge")
        edge_path_index = conflict.time_info.get("edge_path_index")
        if isinstance(edge_info, (list, tuple)) and len(edge_info) == 2:
            try:
                edge_path_index = int(edge_path_index)
                start_anchor, end_anchor = int(edge_info[0]), int(edge_info[1])
            except (TypeError, ValueError):
                edge_path_index = -1
                start_anchor = end_anchor = -1
            if (
                edge_path_index < 0
                or edge_path_index + 1 >= len(path)
                or int(path[edge_path_index]) != start_anchor
                or int(path[edge_path_index + 1]) != end_anchor
            ):
                return self._mk_result(
                    agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                    feasible=False, requested_strategy="reroute", new_path=path,
                    reason="forbidden edge: 路径occurrence与禁用边不匹配"
                )
            try:
                detour = self._reroute_between_anchors_avoid_forbidden(
                    start_anchor, end_anchor, set()
                )
            except Exception as e:
                return self._mk_result(
                    agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                    feasible=False, requested_strategy="reroute", new_path=path,
                    reason=f"forbidden edge: 绕行失败({e})"
                )
            if not detour or len(detour) < 2 or any(
                int(detour[i]) == start_anchor and int(detour[i + 1]) == end_anchor
                for i in range(len(detour) - 1)
            ):
                return self._mk_result(
                    agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                    feasible=False, requested_strategy="reroute", new_path=path,
                    reason="forbidden edge: 无可行绕行路径"
                )
            new_path = path[:edge_path_index] + list(detour) + path[edge_path_index + 2:]
            return self._mk_result(
                agv_id=agv_id, priority="low", strategy="reroute", status="success",
                feasible=True, requested_strategy="reroute", wait_time=0.0,
                new_path=new_path, action_node=start_anchor, wait_node=None,
                yield_node=None, resume_node=end_anchor, resume_action_time=None,
                reason=f"forbidden edge: 绕行有向边{start_anchor}->{end_anchor}"
            )

        node_index = conflict.time_info.get("node_index", None)
        if node_index is None:
            return self._mk_result(
                agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute",
                new_path=path, reason="forbidden: 缺少node_index"
            )

        node_index = int(node_index)
        if node_index not in path:
            return self._mk_result(
                agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute",
                new_path=path, reason="forbidden: 命中节点不在路径中"
            )

        # 禁区冲突检测已给出具体路径段，优先使用该索引；
        # 不能用path.index(node_index)，否则重复节点时会误取第一次出现。
        seg_info = conflict.time_info.get("forbidden_segment", None) if isinstance(conflict.time_info, dict) else None
        if isinstance(seg_info, (list, tuple)) and len(seg_info) >= 1:
            hit_idx = int(seg_info[0])
        else:
            candidates = [i for i, n in enumerate(path) if int(n) == int(node_index)]
            if len(candidates) != 1:
                return self._mk_result(
                    agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                    feasible=False, requested_strategy="reroute",
                    new_path=path, reason="forbidden: 命中节点重复出现且缺少forbidden_segment，拒绝使用path.index兜底"
                )
            hit_idx = candidates[0]
        zone_id = int(self.node_to_forbidden_zone.get(node_index, 0))
        if zone_id <= 0:
            return self._mk_result(
                agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute",
                new_path=path, reason="forbidden: 命中节点无禁区ID映射"
            )

        seg_s, seg_e = self._find_forbidden_segment(path, hit_idx, zone_id)

        if seg_s - 1 < 0 or seg_e + 1 >= len(path):
            return self._mk_result(
                agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute",
                new_path=path, reason="forbidden: 禁区段位于路径边界，缺少锚点"
            )

        start_anchor = int(path[seg_s - 1])
        end_anchor = int(path[seg_e + 1])

        avoid_nodes = set(self.forbidden_zone_to_nodes.get(zone_id, []))
        try:
            detour = self._reroute_between_anchors_avoid_forbidden(start_anchor, end_anchor, avoid_nodes)
        except Exception as e:
            return self._mk_result(
                agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute",
                new_path=path, reason=f"forbidden: 绕行失败({e})"
            )

        if not detour or len(detour) < 2:
            return self._mk_result(
                agv_id=agv_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute",
                new_path=path, reason="forbidden: 无可行绕行路径"
            )

        new_path = self._compact(path[:seg_s] + detour + path[seg_e + 2:])

        return self._mk_result(
            agv_id=agv_id, priority="low", strategy="reroute", status="success",
            feasible=True, requested_strategy="reroute",
            wait_time=0.0, new_path=new_path,
            action_node=start_anchor, wait_node=None, yield_node=None,
            resume_node=end_anchor, resume_action_time=None,
            reason=f"forbidden: 绕行禁区{zone_id}"
        )

   #管控

    def handle_region_conflict(self, conflict: ConflictDetail, states: Dict[int, AGVState], fixed_high_id=None) -> List[ReplanResult]:
        """先预占区域者优先；等待必须推迟区域预占，且不能改变已下发部分。"""
        if len(conflict.agv_ids) < 2:
            return []

        a1, a2 = map(int, conflict.agv_ids[:2])
        ti = conflict.time_info
        region_id = int(ti["region_id"])
        windows = {
            int(ti["agv1_id"]): ti["agv1_window"],
            int(ti["agv2_id"]): ti["agv2_window"],
        }
        boundaries, can_delay = {}, {}
        for agv in (a1, a2):
            tl = self.timeline_engine.timelines[agv]
            boundary = int(self.timeline_engine.rms_replan_start_indices.get(agv, 0))
            boundaries[agv] = boundary
            # 尚未释放的已下发区域占用不能通过等待推迟。
            issued_region = any(
                self.node_to_control_region.get(node, 0) == region_id
                and tl.unlock_times[i] > tl.start_time
                for i, node in enumerate(tl.path[:boundary + 1])
            )
            can_delay[agv] = self._can_actively_yield(agv) and not issued_region

        if fixed_high_id is None:
            high_id, low_id = sorted((a1, a2), key=lambda agv: (float(windows[agv][0]), agv))
            if not can_delay[low_id] and can_delay[high_id]:
                high_id, low_id = low_id, high_id
        else:
            high_id = int(fixed_high_id)
            low_id = a2 if high_id == a1 else a1

        if not can_delay[low_id]:
            return [self._mk_result(
                agv_id=low_id, priority="low", strategy="wait", status="failed",
                feasible=False, requested_strategy="wait", new_path=states[low_id].path[:],
                reason="region: 区域占用无法在不改变已下发部分或固定车辆的前提下推迟"
            )]

        tl = self.timeline_engine.timelines[low_id]
        boundary = boundaries[low_id]
        first_entry = next((i for i in range(boundary, len(tl.path))
                            if self.node_to_control_region.get(tl.path[i], 0) == region_id), None)
        wait_index = boundary
        if first_entry is not None:
            last_safe = first_entry - self.timeline_engine.occupy_ahead - 1
            wait_index = next((i for i in range(last_safe, boundary - 1, -1)
                               if self.node_to_control_region.get(tl.path[i], 0) == 0), boundary)
        # 用预占窗口开始时间计算延后量，而不是用到达动作点的时间。
        duration = max(0.0, float(windows[high_id][1]) + self.safety_interval
                       - float(windows[low_id][0]))
        ws = float(tl.leave_times[wait_index])
        low_res = self.generate_wait_plan(
            s=states[low_id], priority="low", action_node=tl.path[wait_index],
            start_t=ws, end_t=ws + duration,
            reason="region: 在区域外等待，推迟区域预占至先预占车辆释放后",
            action_occurrence=self._occurrence_at_index(tl.path, wait_index)
        )
        if fixed_high_id is not None:
            return [low_res]
        high_res = self._mk_result(
            agv_id=high_id, priority="high", strategy="keep", status="success",
            feasible=True, requested_strategy="keep", new_path=states[high_id].path[:],
            reason="region: 先预占或不可调整车辆保持原路径"
        )
        return [high_res, low_res]

    def handle_same_direction_conflict(
            self,
            conflict: ConflictDetail,
            low_id: int,
            high_id: int,
            low_at: AGVStateAtTime,
            original_states: Dict[int, AGVState]
    ) -> ReplanResult:
        info = conflict.time_info
        visit = self._extract_conflict_path_index(conflict, low_id)
        action = low_at.path_index + int(low_at.current_position_type == 'edge')
        if visit is not None and action >= visit:
            # A fixed leader can force the earlier reservation to yield. Delay it before it locks this visit.
            key = 'agv1_window' if info['agv1_id'] == low_id else 'agv2_window'
            start = float(info[key][0])
            low_at = self._normalize_predictive_action_state(
                self.timeline_engine.locate_agv_at_time(low_id, start), start)
            if low_at.path_index + int(low_at.current_position_type == 'edge') >= visit:
                return self._mk_result(agv_id=low_id, priority='low', strategy='wait', status='failed',
                                       feasible=False, new_path=original_states[low_id].path[:],
                                       reason='same_direction: no adjustable wait before the reserved visit')
            info = dict(info, conflict_start=start)
        action_node = self.get_action_node(low_at)
        if action_node is None:
            return self._mk_result(
                agv_id=low_id, priority="low", strategy="wait",
                new_path=original_states[low_id].path[:],
                reason="same_direction: 无法确定action_node，降级等待"
            )

        low_ready = self.timeline_engine.low_ready_time_from_state(low_at)
        ws, we = self.timeline_engine.wait_window_by_conflict_info(
            conflict_time_info=info,
            high_agv_id=high_id,
            low_ready_time=low_ready,
            safety_interval=self.safety_interval
        )
        return self.generate_wait_plan(
            s=original_states[low_id], priority="low", action_node=action_node,
            start_t=ws, end_t=we, reason="same_direction: 仅边占用约束，等待后继续原路径",
            action_occurrence=self._action_occurrence(low_at)
        )

    def _parse_edge_conflict_time_info(self, conflict: ConflictDetail):
        ti = conflict.time_info if conflict and conflict.time_info else {}
        return (
            bool(ti.get("same_direction", True)),
            int(ti.get("agv1_id")),
            int(ti.get("agv2_id")),
            ti.get("agv1_window", [0.0, 0.0]),
            ti.get("agv2_window", [0.0, 0.0]),
            str(ti.get("edge_id", "")).strip()
        )

    def _extract_agv_directed_edge_from_expr(self, edge_expr: str, agv_is_first: bool):
        s = edge_expr.replace(" ", "")
        if "vs" in s:
            left, right = s.split("vs", 1)
            part = left if agv_is_first else right
        else:
            part = s
        if "-" not in part:
            return None
        try:
            return tuple(map(int, part.split("-")))
        except Exception:
            return None

    def _wait_plan_by_entry(self, low_state: AGVState, low_entry_node: int, low_enter_time: float,
                            high_exit_time: float, reason: str) -> ReplanResult:
        ws = float(low_enter_time)
        we = max(ws, float(high_exit_time) + float(self.safety_interval))
        return self.generate_wait_plan(
            s=low_state, priority="low", action_node=int(low_entry_node),
            start_t=ws, end_t=we, reason=reason
        )

    def _opposite_edge_entry_state(self, conflict: ConflictDetail, agv_id: int) -> Optional[AGVStateAtTime]:
        """Return the adjustable entry occurrence, never rewind an entered edge."""
        ti = conflict.time_info
        try:
            first = int(ti['agv1_id']) == int(agv_id)
            if not first and int(ti['agv2_id']) != int(agv_id):
                return None
            key = 'agv1' if first else 'agv2'
            index = int(ti[key + '_edge_index'])
            tl = self.timeline_engine.timelines[int(agv_id)]
            edge = self._extract_agv_directed_edge_from_expr(str(ti['edge_id']), first)
            if index < 0 or index + 1 >= len(tl.path) or tuple(self.resources.path(tl.path[index:index + 2])) != edge:
                return None
            enter = float(ti[key + '_window'][0])
            conflict_time = float(ti['conflict_start'])
            if not (np.isfinite(enter) and np.isfinite(conflict_time)):
                return None
            if conflict_time > enter + 1e-6 or abs(enter - tl.leave_times[index]) > 1e-6:
                return None
            profile = self.timeline_engine.rms_execution_profiles.get(int(agv_id), {})
            boundary = max(int(profile.get('boundary', 0)),
                           int(self.timeline_engine.rms_replan_start_indices.get(int(agv_id), 0)))
            if index < boundary:
                return None
            ready = float(tl.arrival_times[index]) + float(profile.get('fixed_waits', {}).get(index, 0.))
            if enter < ready - 1e-6:
                return None
            return AGVStateAtTime(
                agv_id=int(agv_id), current_position_type='node', current_node=tl.path[index],
                current_edge=None, edge_progress=None, path_index=index,
                path=list(tl.path), speed=tl.speed)
        except (KeyError, TypeError, ValueError, IndexError):
            return None

    def handle_edge_occupy_conflict(self, conflict: ConflictDetail, high_id: int, low_id: int,
                                    states: Dict[int, AGVState]) -> ReplanResult:
        same_dir, a1, a2, w1, w2, edge_expr = self._parse_edge_conflict_time_info(conflict)

        if low_id == a1:
            low_w, high_w, low_is_first = w1, w2, True
        elif low_id == a2:
            low_w, high_w, low_is_first = w2, w1, False
        else:
            low_w, high_w, low_is_first = w1, w2, True

        low_enter, high_exit = float(low_w[0]), float(high_w[1])
        index = self._extract_conflict_path_index(conflict, low_id)
        low_edge = self._extract_agv_directed_edge_from_expr(edge_expr, low_is_first)
        if self.resources.aliases:
            path = self.timeline_engine.timelines[low_id].path
            native = path[index:index + 2] if index is not None and index >= 0 else []
            low_edge = tuple(native) if len(native) == 2 and tuple(self.resources.path(native)) == low_edge else None

        if not same_dir and self._opposite_edge_entry_state(conflict, low_id) is None:
            return self._mk_result(
                agv_id=low_id, priority="low", strategy="reroute", status="failed",
                feasible=False, requested_strategy="reroute", new_path=states[low_id].path[:],
                reason="edge_opposite: no adjustable entry for the selected yielding AGV")

        if low_edge is None:
            low_at = self.timeline_engine.locate_agv_at_time(low_id, float(conflict.time_info.get("conflict_start", 0.0)))
            action_node = self.get_action_node(low_at) if low_at else states[low_id].path[0]
            res = self.generate_wait_plan(
                s=states[low_id], priority="low", action_node=action_node,
                start_t=low_enter, end_t=max(low_enter, high_exit + self.safety_interval),
                reason="edge_conflict: edge_id解析失败，降级等待"
            )
            res.status = "success"
            res.feasible = True
            res.requested_strategy = "wait"
            return res

        low_entry_node, _ = low_edge

        if same_dir:
            return self._wait_plan_by_entry(
                low_state=states[low_id], low_entry_node=low_entry_node,
                low_enter_time=low_enter, high_exit_time=high_exit,
                reason="edge_same_direction: 单车入边，低优先级入边前等待"
            )

        return self._reroute_plan_for_opposite_edge(
            conflict=conflict, low_id=low_id, high_id=high_id, states=states,
            low_entry_node=low_entry_node, low_enter_time=low_enter, high_exit_time=high_exit
        )

    def _corridor_turnout(self, conflict, states, failed):
        """后退失败后，只在反向共用路段内尝试侧让，对方在可调整边界补足等待。"""
        engine = self.timeline_engine
        low = failed.agv_id
        high = next(a for a in conflict.agv_ids if a != low)
        if not all(self._can_actively_yield(a) for a in (low, high)):
            return None
        moving, waiting = engine.timelines[low], engine.timelines[high]
        start, hold = (engine.rms_replan_start_indices.get(a, 0) for a in (low, high))
        a, b = (self._extract_conflict_path_index(conflict, k) for k in (low, high))
        if a is None or b is None or a < start or b < hold:
            return None
        left, right = self.resources.path(moving.path), self.resources.path(waiting.path)
        end = a + b - hold
        if left[a:end+1] != right[hold:b+1][::-1]:
            return None
        action = (failed.action_node, failed.action_occurrence)
        visits = engine._build_occ_list(moving.path)
        if action not in visits:
            return None
        ctx = self.map_data['rms_context']
        locked = passage_order._other_station_locks(engine, ctx['robot_name_by_agv_id'][low])
        first = max(start, visits.index(action))
        for i in range(start, end):
            if moving.path[i] in locked or left[i] == right[hold]:
                break
            j = a + b - i
            if i <= first or left[i-1:i+2] != right[j-1:j+2][::-1]:
                continue
            st = AGVStateAtTime(low, 'node', moving.path[i], None, None, i, moving.path, moving.speed)
            departure = moving.leave_times[i]
            side, _ = self.find_local_yield_neighbor(
                moving.path[i], waiting.path, st, conflict, high, low, states[low].original_path, departure)
            if side is None or side in locked or self.resources.contains(waiting.path[hold:], side):
                continue
            trial = engine._build_single_timeline(low, moving.path[:i+1] + [side], moving.speed,
                moving.node_stay_time, start_time=moving.start_time, strategy_edge_indices={i})
            clear = departure + trial.unlock_times[i] - trial.leave_times[i] + self.safety_interval
            delay = max(0., clear - waiting.leave_times[hold])
            detour = self._local_turnout_result(
                states[low], st, 'low', 'reverse overlap: clear corridor via turnout', states[high],
                conflict, True, False, moving.path[i], side, departure, waiting.unlock_times[j] + delay + self.safety_interval)
            release = detour.wait_end_time
            if (detour.strategy != 'reroute' or not np.isfinite(release)
                    or not self._node_reservation_free_for_yield(side, departure, release, low)[0]
                    or not self._control_region_free_for_yield(side, detour.wait_start_time, low, departure, release)[0]):
                continue
            results = [detour]
            if delay > 0:
                results.append(self.generate_wait_plan(
                    states[high], 'high', waiting.path[hold], waiting.leave_times[hold], clear,
                    'hold before reserving opposing corridor', self._occurrence_at_index(waiting.path, hold)))
            for result in results:
                result.source_conflict_id = failed.source_conflict_id
                result.source_conflict_agv_ids = failed.source_conflict_agv_ids
                result.conflict_start = failed.conflict_start
            return results
        return None
