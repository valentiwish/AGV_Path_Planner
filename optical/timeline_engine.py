# timeline_engine.py
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import bisect
import numpy as np

TERMINAL_OCCUPANCY_TIME = 20.0

def parse_replan_semantics(obj):
    """
    严格语义：
    - strategy: keep/wait/reroute
    - status: success/failed
    非法值直接抛异常
    """
    def _get(o, k, d=None):
        if isinstance(o, dict):
            return o.get(k, d)
        return getattr(o, k, d)

    strategy = str(_get(obj, "strategy", "") or "").strip().lower()
    status = str(_get(obj, "status", "") or "").strip().lower()

    if strategy not in ("keep", "wait", "reroute"):
        raise ValueError(f"非法strategy: {strategy}, 仅允许 keep/wait/reroute")

    if status not in ("success", "failed"):
        raise ValueError(f"非法status: {status}, 仅允许 success/failed")

    is_success = (status == "success")
    is_failed = not is_success
    return strategy, status, is_success, is_failed

@dataclass
class TimeWindow:
    agv_id: int
    start: float
    end: float
    # path_index / occurrence are optional metadata used to distinguish
    # repeated visits to the same node/edge in one AGV path.
    path_index: Optional[int] = None
    occurrence: Optional[int] = None


@dataclass
class AGVTimeline:
    agv_id: int
    path: List[int]
    speed: float
    node_stay_time: float
    occupy_ahead: int
    start_time: float
    arrival_times: List[float]
    leave_times: List[float]
    unlock_times: List[float]
    node_windows: Dict[int, List[TimeWindow]]
    edge_windows: Dict[str, List[TimeWindow]]
    # Strategy-segment reservation metadata. These are needed when the
    # timeline is rebuilt during batched task release: ledgers alone preserve
    # waiting duration, but without these index sets build_initial() would
    # re-enable occupy_ahead across an unfinished wait/reroute/rollback segment.
    no_preoccupy_indices: Optional[set] = None
    strategy_barrier_indices: Optional[set] = None
    strategy_edge_indices: Optional[set] = None
    # A realtime suffix can start inside a complete four-occurrence stationary
    # group.  These fields retain its offset in the original full group.
    stationary_prefix_offset: Optional[int] = None
    stationary_prefix_total: Optional[int] = None


@dataclass
class AGVStateAtTime:
    agv_id: int
    current_position_type: str               # "node" / "edge"
    current_node: Optional[int]
    current_edge: Optional[Tuple[int, int]]
    edge_progress: Optional[float]
    path_index: int
    path: List[int]
    speed: float
    # Remaining execution time when the action is moved to an RMS boundary.
    action_ready_delay: Optional[float] = None


class TimelineEngine:
    """
    统一时序引擎（全迁移版）
    - 基础时序 + 策略派生时间 全部收敛
    - 增量更新单AGV，避免全量重算
    """

    def __init__(self, map_data: Dict, occupy_ahead: int = 2):
        from rms_topology import StationResources
        self.resources = StationResources(map_data)
        self.map_data = map_data
        self.rows = int(map_data.get("rows", 20))
        self.cols = int(map_data.get("cols", 10))
        self.total_positions = self.rows * self.cols
        self.occupy_ahead = int(occupy_ahead)

        self.reachable = map_data.get("reachable", np.ones((self.total_positions, self.total_positions), dtype=int))
        self.distance = map_data.get("distance", np.ones((self.total_positions, self.total_positions)))
        self.edge_enabled = map_data.get("edge_enabled", np.ones((self.total_positions, self.total_positions), dtype=bool))
        self.node_enabled = map_data.get("node_enabled", np.ones((self.rows, self.cols), dtype=bool))

        self.timelines: Dict[int, AGVTimeline] = {}
        self.node_occupy: Dict[int, List[TimeWindow]] = defaultdict(list)
        self.edge_occupy: Dict[str, List[TimeWindow]] = defaultdict(list)
        self.node_occupy_chrono: Dict[int, List[TimeWindow]] = defaultdict(list)
        self.edge_occupy_chrono: Dict[str, List[TimeWindow]] = defaultdict(list)
        self.timeline_versions: Dict[int, int] = defaultdict(int)
        self._window_sequence = 0
        self._occurrence_cache: Dict[Tuple[int, ...], Tuple[Tuple[int, int], ...]] = {}
        self.rms_replan_start_indices: Dict[int, int] = {}
        self.rms_execution_profiles: Dict[int, Dict] = {}
        self._agv_extra_stay_acc_occ: Dict[int, Dict[Tuple[int, int], float]] = defaultdict(dict)
        self._agv_abs_leave_acc_occ: Dict[int, Dict[Tuple[int, int], float]] = defaultdict(dict)
        # occurrence级真实等待开始时刻账本，用于wait被reroute截断时精确计算已执行等待
        self._agv_wait_start_acc_occ: Dict[int, Dict[Tuple[int, int], float]] = defaultdict(dict)


    # =============== 基础工具 ===============
    def _index_to_position(self, index: int) -> Tuple[int, int]:
        return index // self.cols, index % self.cols

    def get_active_rollback_info(self, agv_id: int, t: float) -> Optional[Dict[str, Any]]:
        if not hasattr(self, "rollback_priority_registry"):
            self.rollback_priority_registry = {}
        info = self.rollback_priority_registry.get(int(agv_id))
        if not info:
            return None
        try:
            start = float(info.get("start_time", 0.0))
            end = float(info.get("end_time", float("inf")))
            tt = float(t)
        except Exception:
            return None
        if start - 1e-6 <= tt < end - 1e-6:
            return dict(info)
        return None

    def edge_enabled_bool(self, u: int, v: int) -> bool:
        return bool(self.edge_enabled[u, v])

    def edge_cost(self, u: int, v: int) -> float:
        return float(self.distance[u, v])

    @staticmethod
    def _stationary_run_bounds(path: List[int], index: int) -> Tuple[int, int]:
        """Return the inclusive equal-node run containing ``index``."""
        if not path:
            return 0, -1
        i = max(0, min(int(index), len(path) - 1))
        start = i
        end = i
        while start > 0 and int(path[start - 1]) == int(path[i]):
            start -= 1
        while end + 1 < len(path) and int(path[end + 1]) == int(path[i]):
            end += 1
        return start, end

    @classmethod
    def _stationary_role(
            cls,
            path: List[int],
            index: int,
            stationary_prefix_offset: Optional[int] = None,
            stationary_prefix_total: Optional[int] = None,
    ) -> Optional[str]:
        """Decode ``node,node,node,node`` as anchor/wait/lock1/lock2."""
        start, end = cls._stationary_run_bounds(path, index)
        run_length = end - start + 1
        if run_length < 4:
            if start != 0 or stationary_prefix_offset is None or stationary_prefix_total is None:
                return None
            prefix_offset = int(stationary_prefix_offset)
            prefix_total = int(stationary_prefix_total)
            if prefix_total < 4 or prefix_offset <= 0 or prefix_offset + run_length != prefix_total:
                return None
            offset = prefix_offset + int(index)
        else:
            offset = int(index) - start
        if offset == 0:
            return "anchor"
        if offset == 1:
            return "wait"
        return "lock"

    @classmethod
    def _validate_stationary_wait_encoding(
            cls,
            path: List[int],
            stationary_prefix_offset: Optional[int] = None,
            stationary_prefix_total: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Reject wire-level repeated wait points in planner-side paths."""
        i = 0
        while i < len(path):
            _start, end = cls._stationary_run_bounds(path, i)
            run_length = end - i + 1
            if run_length > 1:
                return False, (
                    f"节点{int(path[i])}连续出现{run_length}次；"
                    "重复四点等待仅允许在最终RMS输出中编码，内部路径必须保留单个物理节点"
                )
            i = end + 1
        return True, ""

    @classmethod
    def _normalize_stationary_wait_fragments(
            cls, path: List[int], preserve_leading_fragment: bool = False
    ) -> List[int]:
        """Collapse wire/self-step fragments to one internal physical node."""
        normalized: List[int] = []
        i = 0
        source = [int(node) for node in (path or [])]
        while i < len(source):
            _start, end = cls._stationary_run_bounds(source, i)
            normalized.append(source[i])
            i = end + 1
        return normalized

    def move_time(self, u: int, v: int, speed: float) -> float:
        if speed <= 0:
            return float("inf")
        if u < 0 or u >= self.total_positions or v < 0 or v >= self.total_positions:
            return float("inf")
        # Equal-node transitions are virtual stationary markers.  Their
        # validity (four-occurrence wait encoding) is checked with full path
        # context by _validate_stationary_wait_encoding().
        if int(u) == int(v):
            return 0.0
        if not self.reachable[u, v]:
            return float("inf")
        if not self.edge_enabled_bool(u, v):
            return float("inf")
        d = self.edge_cost(u, v)
        if d < 0:
            return float("inf")
        if d == 0:
            return 0.0
        return d / speed

    # =============== 单车时序构建 ===============
    def _build_single_timeline(
            self,
            agv_id: int,
            path: List[int],
            speed: float,
            node_stay_time: float,
            extra_stay_by_index: Optional[Dict[int, float]] = None,
            start_time: float = 0.0,
            no_preoccupy_indices: Optional[set] = None,
            strategy_barrier_indices: Optional[set] = None,
            strategy_edge_indices: Optional[set] = None,
            current_edge_index: Optional[int] = None,
            current_edge_remaining_time: Optional[float] = None,
            skip_node_occupy_indices: Optional[set] = None,
            stationary_prefix_offset: Optional[int] = None,
            stationary_prefix_total: Optional[int] = None,
    ) -> AGVTimeline:
        if extra_stay_by_index is None:
            extra_stay_by_index = {}
        execution = self.rms_execution_profiles.get(int(agv_id))
        if execution is not None:
            expected = execution['path'][:execution['boundary'] + 1]
            if expected and path[:len(expected)] != expected:
                raise ValueError('replanning changed the dispatched controller prefix')
        no_preoccupy_indices = set(no_preoccupy_indices or set())
        strategy_barrier_indices = set(strategy_barrier_indices or set())
        strategy_edge_indices = set(strategy_edge_indices or set())
        skip_node_occupy_indices = set(skip_node_occupy_indices or set())
        runtime_edge_index = None
        runtime_edge_remaining = None
        if current_edge_index is not None and current_edge_remaining_time is not None:
            try:
                runtime_edge_index = int(current_edge_index)
                runtime_edge_remaining = max(0.0, float(current_edge_remaining_time))
            except (TypeError, ValueError):
                runtime_edge_index = None
                runtime_edge_remaining = None

        if not path:
            return AGVTimeline(
                agv_id=agv_id,
                path=[],
                speed=float(speed),
                node_stay_time=float(node_stay_time),
                occupy_ahead=self.occupy_ahead,
                start_time=float(start_time),
                arrival_times=[],
                leave_times=[],
                unlock_times=[],
                node_windows={},
                edge_windows={},
                no_preoccupy_indices=set(no_preoccupy_indices or set()),
                strategy_barrier_indices=set(strategy_barrier_indices or set()),
                strategy_edge_indices=set(strategy_edge_indices or set()),
                stationary_prefix_offset=stationary_prefix_offset,
                stationary_prefix_total=stationary_prefix_total,
            )
        stationary_ok, stationary_error = self._validate_stationary_wait_encoding(
            path, stationary_prefix_offset, stationary_prefix_total
        )
        if not stationary_ok:
            raise ValueError(f"AGV{agv_id}非法静止路径: {stationary_error}")
        abs_leave_by_index = self._project_acc_abs_leave_to_path_index(agv_id, path)
        arrival_times, leave_times, unlock_times = [], [], []
        t = float(start_time)

        # 起点
        arrival_times.append(t)
        if runtime_edge_index == 0 and runtime_edge_remaining is not None:
            leave_times.append(t)
            skip_node_occupy_indices.add(0)
        else:
            base_stay0 = float(node_stay_time)
            stay0 = base_stay0 + max(0.0, float(extra_stay_by_index.get(0, 0.0)))
            lea0 = t + stay0
            if 0 in abs_leave_by_index:
                lea0 = float(abs_leave_by_index[0])
            leave_times.append(lea0)

        if len(path) > 1:
            mt = self.move_time(path[0], path[1], speed)
            if not np.isfinite(mt):
                raise ValueError(f"非法移动边: AGV{agv_id}, speed={speed}")
            unlock_times.append(leave_times[0] + mt * 0.3)
        else:
            unlock_times.append(max(leave_times[0], t + TERMINAL_OCCUPANCY_TIME))

        # 后续节点
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            mt = self.move_time(u, v, speed)
            if not np.isfinite(mt):
                raise ValueError(f"非法移动边: AGV{agv_id}, {u}->{v}, speed={speed}")

            if runtime_edge_index == i and runtime_edge_remaining is not None:
                arr = leave_times[-1] + runtime_edge_remaining
            else:
                arr = leave_times[-1] + mt
            idx_v = i + 1
            base_stay_v = float(node_stay_time)
            stay_v = base_stay_v + max(0.0, float(extra_stay_by_index.get(idx_v, 0.0)))
            lea = arr + stay_v
            if idx_v in abs_leave_by_index:
                lea = float(abs_leave_by_index[idx_v])

            if i + 1 < len(path) - 1:
                mt2 = self.move_time(path[i + 1], path[i + 2], speed)
                if not np.isfinite(mt2):
                    raise ValueError(
                        f"非法移动边: AGV{agv_id}, "
                        f"{path[i + 1]}->{path[i + 2]}, speed={speed}"
                    )
                unl = lea + mt2 * 0.3
            else:
                unl = max(lea, arr + TERMINAL_OCCUPANCY_TIME)

            arrival_times.append(arr)
            leave_times.append(lea)
            unlock_times.append(unl)

        execution = self.rms_execution_profiles.get(int(agv_id))
        if execution is not None:
            from optical.rms_execution_timeline import apply_execution_timing
            apply_execution_timing(execution, path, speed, float(node_stay_time),
                                   arrival_times, leave_times, unlock_times,
                                   extra_stay_by_index, self.move_time, abs_leave_by_index,
                                   TERMINAL_OCCUPANCY_TIME)

        # Strategy times are execution times, not additional dwell durations.
        for i, departure in abs_leave_by_index.items():
            if departure < arrival_times[i] - 1e-6:
                raise ValueError(f"AGV{agv_id}: strategy departure precedes arrival at index {i}")
        for i, occurrence in enumerate(self._build_occ_list(path)):
            wait_start = self._agv_wait_start_acc_occ.get(agv_id, {}).get(occurrence)
            if wait_start is not None and i in abs_leave_by_index:
                if not arrival_times[i] - 1e-6 <= wait_start <= leave_times[i] + 1e-6:
                    raise ValueError(f"AGV{agv_id}: strategy wait interval is inconsistent at index {i}")
            skip_node_occupy_indices.discard(0)

        # A strategy edge U->V represents an already selected maneuver. Keep U
        # reserved until V is reached, and reserve V from the instant U is
        # left. Normal-path unlock calculations remain unchanged elsewhere.
        strategy_lock_start_by_index: Dict[int, float] = {}
        for edge_idx in strategy_edge_indices:
            if execution is not None:
                continue  # RMS releases at 30%, including avoidance edges.
            try:
                i = int(edge_idx)
            except Exception:
                continue
            if 0 <= i < len(path) - 1:
                unlock_times[i] = max(float(unlock_times[i]), float(arrival_times[i + 1]))
                old_start = strategy_lock_start_by_index.get(i + 1, float("inf"))
                strategy_lock_start_by_index[i + 1] = min(old_start, float(leave_times[i]))

        # Node windows must be occurrence-aware. A path may legally contain
        # repeated nodes, e.g. 100 -> 90 -> 100. Therefore one node id can
        # have multiple independent occupancy windows for the same AGV.
        node_windows: Dict[int, List[TimeWindow]] = defaultdict(list)
        occ_counter: Dict[int, int] = defaultdict(int)
        path_occurrences: List[int] = []
        for n in path:
            nn = int(n)
            occ_counter[nn] += 1
            path_occurrences.append(occ_counter[nn])

        # Reservation barriers:
        # 1) deliberate wait nodes;
        # 2) the end index of a strategy segment.
        #
        # During a wait / local avoidance / rollback strategy, the AGV must not
        # keep reserving the original future path via occupy_ahead.  It only
        # occupies the strategy segment nodes/edges according to their actual
        # arrival/leave windows; after the strategy end index, normal
        # occupy-ahead reservation is restored.
        wait_barrier_indices = set()
        for idx, extra in (extra_stay_by_index or {}).items():
            try:
                i = int(idx)
                if 0 <= i < len(path) and float(extra) > 1e-9:
                    wait_barrier_indices.add(i)
            except Exception:
                continue
        reservation_barrier_indices = set(wait_barrier_indices)
        for idx in strategy_barrier_indices:
            try:
                i = int(idx)
                if 0 <= i < len(path):
                    reservation_barrier_indices.add(i)
            except Exception:
                continue

        def _reservation_start_after_wait_barriers(base_start: float, start_idx_exclusive: int, target_idx: int) -> float:
            """
            Delay occupy-ahead reservation of target_idx until any intervening
            deliberate wait has actually finished.

            start_idx_exclusive is the index whose unlock produced base_start.
            For initial reservations it is -1.  Barriers in
            (start_idx_exclusive, target_idx) postpone the future-node window to
            that barrier node's leave_time.  The target node itself is not a
            barrier for its own occupancy: it should be occupied while waiting.
            """
            st = float(base_start)
            lo = max(0, int(start_idx_exclusive) + 1)
            hi = max(lo, int(target_idx))
            for j in range(lo, hi):
                if j in reservation_barrier_indices and j < len(leave_times):
                    st = max(st, float(leave_times[j]))
            return st

        # Initial occupy-ahead window: the first occupy_ahead+1 nodes are
        # normally reserved from the AGV release/start time, but future nodes
        # behind an already-planned wait barrier start only after that wait.
        for i in range(min(self.occupy_ahead + 1, len(path))):
            if i in skip_node_occupy_indices:
                continue
            n = int(path[i])
            win_start = _reservation_start_after_wait_barriers(float(start_time), -1, i)
            if i in no_preoccupy_indices:
                win_start = max(float(win_start), float(arrival_times[i]))
            if i in strategy_lock_start_by_index:
                win_start = min(float(win_start), strategy_lock_start_by_index[i])
            if win_start <= float(unlock_times[i]):
                node_windows[n].append(TimeWindow(
                    agv_id=agv_id,
                    start=win_start,
                    end=unlock_times[i],
                    path_index=i,
                    occurrence=path_occurrences[i]
                ))

        # Sliding occupy-ahead window. Do NOT skip a node just because the same
        # node id has already appeared; each path index is a separate visit.
        # Also do not let occupy_ahead jump across a deliberate wait barrier.
        already_added_indices = set(range(min(self.occupy_ahead + 1, len(path))))
        for i in range(len(path)):
            new_idx = i + self.occupy_ahead + 1
            if new_idx < len(path) and new_idx not in already_added_indices:
                if new_idx in skip_node_occupy_indices:
                    already_added_indices.add(new_idx)
                    continue
                n = int(path[new_idx])
                win_start = _reservation_start_after_wait_barriers(unlock_times[i], i, new_idx)
                if new_idx in no_preoccupy_indices:
                    win_start = max(float(win_start), float(arrival_times[new_idx]))
                if new_idx in strategy_lock_start_by_index:
                    win_start = min(float(win_start), strategy_lock_start_by_index[new_idx])
                if win_start <= float(unlock_times[new_idx]):
                    node_windows[n].append(TimeWindow(
                        agv_id=agv_id,
                        start=win_start,
                        end=unlock_times[new_idx],
                        path_index=new_idx,
                        occurrence=path_occurrences[new_idx]
                    ))
                already_added_indices.add(new_idx)

        # Four occurrence markers are one continuous physical occupation of
        # the same station.  Keep all four indices in path/arrival/leave data,
        # but expose one merged node window to ConflictDetector; otherwise one
        # physical wait is multiplied into several equivalent conflicts and
        # the replanner can oscillate between those duplicate evidences.
        stationary_runs: List[Tuple[int, int, int]] = []
        scan = 0
        while scan < len(path):
            run_start, run_end = self._stationary_run_bounds(path, scan)
            run_length = run_end - run_start + 1
            complete_group = run_length >= 4
            realtime_fragment = (
                run_start == 0
                and run_length > 1
                and stationary_prefix_offset is not None
                and stationary_prefix_total is not None
                and int(stationary_prefix_offset) > 0
                and int(stationary_prefix_total) >= 4
                and int(stationary_prefix_offset) + run_length == int(stationary_prefix_total)
            )
            if complete_group or realtime_fragment:
                stationary_runs.append((int(path[run_start]), run_start, run_end))
            scan = run_end + 1

        for node, run_start, run_end in stationary_runs:
            windows = list(node_windows.get(node, []))
            group_windows = [
                window for window in windows
                if window.path_index is not None
                and run_start <= int(window.path_index) <= run_end
            ]
            if len(group_windows) <= 1:
                continue
            outside = [window for window in windows if window not in group_windows]
            merged = TimeWindow(
                agv_id=agv_id,
                start=min(float(window.start) for window in group_windows),
                end=max(float(window.end) for window in group_windows),
                # Conflict/replan anchoring stays on the first observable
                # occurrence, matching the pre-expansion single-node path.
                # apply_replan_results() redirects an accepted wait to the
                # dedicated wait occurrence before injecting duration.
                path_index=int(run_start),
                occurrence=int(path_occurrences[run_start]),
            )
            outside.append(merged)
            node_windows[node] = sorted(
                outside, key=lambda window: (float(window.start), float(window.end))
            )

        if execution is not None:
            from optical.rms_execution_timeline import reservation_windows
            node_windows = defaultdict(list)
            for i, (start, end) in reservation_windows(
                    execution, path, arrival_times, leave_times, unlock_times,
                    extra_stay_by_index, self.occupy_ahead).items():
                if end > start:
                    node_windows[int(path[i])].append(TimeWindow(
                        agv_id=agv_id, start=start, end=end, path_index=i,
                        occurrence=path_occurrences[i]))

        edge_windows: Dict[str, List[TimeWindow]] = defaultdict(list)
        edge_occ_counter: Dict[str, int] = defaultdict(int)
        for i in range(len(path) - 1):
            u, v = int(path[i]), int(path[i + 1])
            # Stationary occurrences describe a node wait/lock, not road
            # traversal.  Their occupancy is represented only by node_windows.
            if u == v:
                continue
            edge_id = f"{u}-{v}"
            edge_occ_counter[edge_id] += 1
            edge_windows[edge_id].append(TimeWindow(
                agv_id=agv_id,
                start=leave_times[i],
                end=arrival_times[i + 1],
                path_index=i,
                occurrence=edge_occ_counter[edge_id]
            ))

        return AGVTimeline(
            agv_id=agv_id,
            path=path[:],
            speed=float(speed),
            node_stay_time=float(node_stay_time),
            occupy_ahead=self.occupy_ahead,
            start_time=float(start_time),
            arrival_times=arrival_times,
            leave_times=leave_times,
            unlock_times=unlock_times,
            node_windows=node_windows,
            edge_windows=edge_windows,
            no_preoccupy_indices=set(no_preoccupy_indices or set()),
            strategy_barrier_indices=set(strategy_barrier_indices or set()),
            strategy_edge_indices=set(strategy_edge_indices or set()),
            stationary_prefix_offset=stationary_prefix_offset,
            stationary_prefix_total=stationary_prefix_total,
        )
    # =============== 全局索引维护 ===============
    def _remove_agv_from_global_index(self, agv_id: int):
        agv_id = int(agv_id)
        old_timeline = self.timelines.get(agv_id)
        if old_timeline is None:
            return

        for n in tuple(old_timeline.node_windows):
            nw = [w for w in self.node_occupy.get(n, ()) if int(w.agv_id) != agv_id]
            if nw:
                self.node_occupy[n] = nw
            else:
                self.node_occupy.pop(n, None)

            chronological = [
                w for w in self.node_occupy_chrono.get(n, ())
                if int(w.agv_id) != agv_id
            ]
            if chronological:
                self.node_occupy_chrono[n] = chronological
            else:
                self.node_occupy_chrono.pop(n, None)

        for e in tuple(old_timeline.edge_windows):
            ew = [w for w in self.edge_occupy.get(e, ()) if int(w.agv_id) != agv_id]
            if ew:
                self.edge_occupy[e] = ew
            else:
                self.edge_occupy.pop(e, None)

            chronological = [
                w for w in self.edge_occupy_chrono.get(e, ())
                if int(w.agv_id) != agv_id
            ]
            if chronological:
                self.edge_occupy_chrono[e] = chronological
            else:
                self.edge_occupy_chrono.pop(e, None)

    @staticmethod
    def _window_sort_key(window: TimeWindow) -> Tuple[float, float, int]:
        return (
            float(window.start),
            float(window.end),
            int(getattr(window, "_timeline_sequence", 0)),
        )

    def _add_timeline_to_global_index(self, tl: AGVTimeline):
        for n, wins in tl.node_windows.items():
            self.node_occupy[n].extend(wins)
            chronological = self.node_occupy_chrono[n]
            for window in wins:
                self._window_sequence += 1
                window._timeline_sequence = self._window_sequence
                bisect.insort_right(chronological, window, key=self._window_sort_key)
        for e, wins in tl.edge_windows.items():
            self.edge_occupy[e].extend(wins)
            chronological = self.edge_occupy_chrono[e]
            for window in wins:
                self._window_sequence += 1
                window._timeline_sequence = self._window_sequence
                bisect.insort_right(chronological, window, key=self._window_sort_key)
        self.timeline_versions[int(tl.agv_id)] += 1

    # =============== 对外：初始化/增量 ===============
    def build_initial(
            self,
            agv_infos: List[Dict[str, Any]],
            node_stay_time: float,
            preserve_ledgers: bool = False
    ):
        """
        Rebuild timelines for the supplied AGV set.

        preserve_ledgers=False:
            Full fresh initialization.  All waiting/truncation ledgers and
            strategy-segment metadata are discarded.

        preserve_ledgers=True:
            Batched task release / incremental admission mode.  Existing AGVs
            are rebuilt together with newly released AGVs, but their occurrence
            ledgers and strategy-segment metadata are retained.  This is the
            correct mode when a new task is released while older AGVs have
            already accumulated wait/reroute/rollback effects.
        """
        keep_ids = {int(info["id"]) for info in agv_infos if info.get("id") is not None}
        old_timelines = dict(self.timelines)
        if not hasattr(self, "rollback_priority_registry"):
            self.rollback_priority_registry = {}

        if preserve_ledgers:
            self.rms_replan_start_indices = {
                int(agv): int(v)
                for agv, v in self.rms_replan_start_indices.items()
                if int(agv) in keep_ids
            }
            self.rollback_priority_registry = {
                int(agv): dict(v)
                for agv, v in self.rollback_priority_registry.items()
                if int(agv) in keep_ids
            }
            self._agv_extra_stay_acc_occ = defaultdict(
                dict,
                {int(agv): dict(v) for agv, v in self._agv_extra_stay_acc_occ.items() if int(agv) in keep_ids}
            )
            self._agv_abs_leave_acc_occ = defaultdict(
                dict,
                {int(agv): dict(v) for agv, v in self._agv_abs_leave_acc_occ.items() if int(agv) in keep_ids}
            )
            self._agv_wait_start_acc_occ = defaultdict(
                dict,
                {int(agv): dict(v) for agv, v in self._agv_wait_start_acc_occ.items() if int(agv) in keep_ids}
            )
        else:
            self.rollback_priority_registry.clear()
            self._agv_extra_stay_acc_occ.clear()
            self._agv_abs_leave_acc_occ.clear()
            self._agv_wait_start_acc_occ.clear()
            self.rms_replan_start_indices.clear()

        self.timelines.clear()
        self.node_occupy.clear()
        self.edge_occupy.clear()
        self.node_occupy_chrono.clear()
        self.edge_occupy_chrono.clear()

        for info in agv_infos:
            agv_id = int(info["id"])
            if info.get('rms_execution_profile') is not None:
                self.rms_execution_profiles[agv_id] = info['rms_execution_profile']
            path = info.get("path", [])
            speed = float(info.get("speed", 1.0))
            start_time = float(info.get("release_time", info.get("start_time", 0.0)))

            old_tl = old_timelines.get(agv_id)
            # Prefer explicit metadata if provided; otherwise preserve the old
            # strategy metadata for existing AGVs in incremental rebuild mode.
            no_preoccupy_indices = set(info.get("no_preoccupy_indices", []) or [])
            strategy_barrier_indices = set(info.get("strategy_barrier_indices", []) or [])
            strategy_edge_indices = set(info.get("strategy_edge_indices", []) or [])
            rms_replan_start_index = info.get("rms_replan_start_index", None)
            if rms_replan_start_index is not None:
                try:
                    self.rms_replan_start_indices[agv_id] = int(rms_replan_start_index)
                except (TypeError, ValueError):
                    self.rms_replan_start_indices.pop(agv_id, None)
            elif not preserve_ledgers:
                self.rms_replan_start_indices.pop(agv_id, None)
            if preserve_ledgers and old_tl is not None:
                if not no_preoccupy_indices:
                    no_preoccupy_indices = set(getattr(old_tl, "no_preoccupy_indices", set()) or set())
                if not strategy_barrier_indices:
                    strategy_barrier_indices = set(getattr(old_tl, "strategy_barrier_indices", set()) or set())
                if not strategy_edge_indices:
                    strategy_edge_indices = set(getattr(old_tl, "strategy_edge_indices", set()) or set())

            extra_for_build = self._project_acc_wait_to_path_index(agv_id, path) if preserve_ledgers else {}
            execution = self.rms_execution_profiles.get(agv_id)
            if execution:
                for index, duration in execution['waits'].items():
                    duration -= execution['fixed_waits'].get(index, 0.)
                    if index >= execution['boundary'] and duration > 1e-9 and index < len(path):
                        extra_for_build[index] = max(extra_for_build.get(index, 0.), duration)
                        self._agv_extra_stay_acc_occ[agv_id][self._build_occ_list(path)[index]] = extra_for_build[index]

            tl = self._build_single_timeline(
                agv_id=agv_id,
                path=path,
                speed=speed,
                node_stay_time=node_stay_time,
                extra_stay_by_index=extra_for_build,
                start_time=start_time,
                no_preoccupy_indices=no_preoccupy_indices,
                strategy_barrier_indices=strategy_barrier_indices,
                strategy_edge_indices=strategy_edge_indices,
                current_edge_index=0 if info.get("current_edge_remaining_time", None) is not None else None,
                current_edge_remaining_time=info.get("current_edge_remaining_time", None),
                stationary_prefix_offset=info.get("stationary_prefix_offset", None),
                stationary_prefix_total=info.get("stationary_prefix_total", None),
            )
            self.timelines[agv_id] = tl
            self._add_timeline_to_global_index(tl)

    def update_agv_timeline(
            self,
            agv_id: int,
            new_path: Optional[List[int]] = None,
            new_speed: Optional[float] = None,
            node_stay_time: Optional[float] = None,
            extra_stay_by_index: Optional[Dict[int, float]] = None,
            start_time: Optional[float] = None,
            no_preoccupy_indices: Optional[set] = None,
            strategy_barrier_indices: Optional[set] = None,
            strategy_edge_indices: Optional[set] = None
    ):
        old = self.timelines.get(agv_id)
        if old is None:
            raise ValueError(f"AGV {agv_id} 不存在，不能增量更新")

        path = old.path if new_path is None else new_path
        speed = old.speed if new_speed is None else float(new_speed)
        nst = old.node_stay_time if node_stay_time is None else float(node_stay_time)
        st = old.start_time if start_time is None else float(start_time)

        tl = self._build_single_timeline(
            agv_id=agv_id,
            path=path,
            speed=speed,
            node_stay_time=nst,
            extra_stay_by_index=extra_stay_by_index or {},
            start_time=st,
            no_preoccupy_indices=no_preoccupy_indices or set(),
            strategy_barrier_indices=strategy_barrier_indices or set(),
            strategy_edge_indices=strategy_edge_indices or set(),
            stationary_prefix_offset=getattr(old, "stationary_prefix_offset", None),
            stationary_prefix_total=getattr(old, "stationary_prefix_total", None),
        )
        # A rejected rebuild must leave the existing occupancy index intact.
        self._remove_agv_from_global_index(agv_id)
        self.timelines[agv_id] = tl
        self._add_timeline_to_global_index(tl)

    def without_wait_intervals(self, cuts):
        """Rebuild the affected reservations on a candidate timeline for validation."""
        topology = (self.map_data, self.reachable, self.distance, self.node_enabled, self.edge_enabled)
        candidate = deepcopy(self, {id(value): value for value in topology})
        for agv, (idx, start, end) in cuts.items():
            def advance(t):
                return t - max(0.0, min(t, end) - start)

            old = self.timelines[agv]
            visits = self._build_occ_list(old.path)
            dwell = candidate._agv_extra_stay_acc_occ[agv]
            fixed = self.rms_execution_profiles.get(agv, {}).get('fixed_waits', {}).get(idx, old.node_stay_time)
            dwell[visits[idx]] = max(0.0, advance(old.leave_times[idx]) - old.arrival_times[idx] - fixed)
            for ledger in (candidate._agv_abs_leave_acc_occ[agv], candidate._agv_wait_start_acc_occ[agv]):
                for visit in visits[idx:]:
                    if visit in ledger:
                        ledger[visit] = advance(ledger[visit])
            rollback = getattr(candidate, 'rollback_priority_registry', {}).get(agv)
            if rollback:
                for key in ('start_time', 'end_time'):
                    rollback[key] = advance(rollback[key])
            try:
                candidate.update_agv_timeline(
                    agv, extra_stay_by_index=candidate._project_acc_wait_to_path_index(agv, old.path),
                    no_preoccupy_indices=old.no_preoccupy_indices, strategy_barrier_indices=old.strategy_barrier_indices,
                    strategy_edge_indices=old.strategy_edge_indices)
            except ValueError:
                return None
            new = candidate.timelines[agv]
            for before, after in ((old.arrival_times, new.arrival_times), (old.leave_times, new.leave_times)):
                if any(abs(advance(a) - b) > 1e-6 for a, b in zip(before, after)):
                    return None
        return candidate

    def batch_update(self, updates: Dict[int, Dict[str, Any]]):
        for agv_id, u in updates.items():
            self.update_agv_timeline(
                agv_id=int(agv_id),
                new_path=u.get("path", None),
                new_speed=u.get("speed", None),
                node_stay_time=u.get("node_stay_time", None),
                extra_stay_by_index=u.get("extra_stay_by_index", None),
                start_time=u.get("start_time", None),
                no_preoccupy_indices=u.get("no_preoccupy_indices", None),
                strategy_barrier_indices=u.get("strategy_barrier_indices", None),
                strategy_edge_indices=u.get("strategy_edge_indices", None)
            )

    # =============== 对外：窗口查询 ===============
    def get_node_occupy_windows(self) -> Dict[int, List[TimeWindow]]:
        return dict(self.node_occupy)

    def get_edge_occupy_windows(self) -> Dict[str, List[TimeWindow]]:
        return dict(self.edge_occupy)

    def get_agv_node_windows(self, agv_id: int) -> Dict[int, List[TimeWindow]]:
        tl = self.timelines.get(agv_id)
        return {} if tl is None else tl.node_windows

    def get_agv_edge_windows(self, agv_id: int) -> Dict[str, List[TimeWindow]]:
        tl = self.timelines.get(agv_id)
        return {} if tl is None else tl.edge_windows

    def get_node_chronological_windows(self, node: int) -> List[TimeWindow]:
        return self.node_occupy_chrono.get(int(node), [])

    def get_edge_chronological_windows(self, edge_id: str) -> List[TimeWindow]:
        return self.edge_occupy_chrono.get(str(edge_id), [])

    def get_timeline_version(self, agv_id: int) -> int:
        return int(self.timeline_versions.get(int(agv_id), 0))

    @staticmethod
    def _select_window_for_node(
            windows: List[TimeWindow],
            occurrence: Optional[int] = None,
            at_time: Optional[float] = None,
            prefer: str = "latest_end"
    ) -> Optional[TimeWindow]:
        if not windows:
            return None

        candidates = list(windows)
        if occurrence is not None:
            try:
                occ = int(occurrence)
                occ_candidates = [w for w in candidates if w.occurrence == occ]
                if occ_candidates:
                    candidates = occ_candidates
            except Exception:
                pass

        if at_time is not None:
            try:
                t = float(at_time)
                time_candidates = [w for w in candidates if float(w.start) <= t <= float(w.end)]
                if time_candidates:
                    candidates = time_candidates
            except Exception:
                pass

        if prefer == "earliest_start":
            return min(candidates, key=lambda w: (float(w.start), float(w.end)))
        return max(candidates, key=lambda w: (float(w.end), float(w.start)))

    def get_agv_path(self, agv_id: int) -> List[int]:
        tl = self.timelines.get(agv_id)
        return [] if tl is None else tl.path[:]

    # =============== 对外：时刻回放 ===============
    def locate_agv_at_time(self, agv_id: int, t: float) -> AGVStateAtTime:
        """
        基于已构建时间线( arrival_times / leave_times )回放AGV在时刻t的位置。
        该实现可正确反映 update_agv_timeline / apply_replan_results 注入的额外停留时间。
        """
        tl = self.timelines.get(agv_id)
        if tl is None or not tl.path:
            return AGVStateAtTime(
                agv_id=agv_id,
                current_position_type="node",
                current_node=None,
                current_edge=None,
                edge_progress=None,
                path_index=0,
                path=[],
                speed=0.0
            )

        path = tl.path
        speed = tl.speed
        arr = tl.arrival_times
        lea = tl.leave_times

        # 防御：时间线异常时降级返回起点
        n = len(path)
        if len(arr) != n or len(lea) != n:
            return AGVStateAtTime(
                agv_id=agv_id,
                current_position_type="node",
                current_node=path[0],
                current_edge=None,
                edge_progress=None,
                path_index=0,
                path=path[:],
                speed=speed
            )

        # 若t早于0，视作在起点节点
        if t <= arr[0]:
            return AGVStateAtTime(
                agv_id=agv_id,
                current_position_type="node",
                current_node=path[0],
                current_edge=None,
                edge_progress=None,
                path_index=0,
                path=path[:],
                speed=speed
            )

        # 主循环：逐段检查“节点停留区间 + 边行驶区间”
        i = bisect.bisect_left(lea, t)
        if i < n and arr[i] <= t <= lea[i]:
            return AGVStateAtTime(
                agv_id=agv_id,
                current_position_type="node",
                current_node=path[i],
                current_edge=None,
                edge_progress=None,
                path_index=i,
                path=path[:],
                speed=speed
            )

        if 0 < i < n:
            edge_index = i - 1
            edge_start = lea[edge_index]
            edge_end = arr[i]
            if edge_start < t < edge_end:
                denom = edge_end - edge_start
                if denom <= 1e-12:
                    return AGVStateAtTime(
                        agv_id=agv_id,
                        current_position_type="node",
                        current_node=path[i],
                        current_edge=None,
                        edge_progress=None,
                        path_index=i,
                        path=path[:],
                        speed=speed
                    )
                p = max(0.0, min(1.0, (t - edge_start) / denom))
                return AGVStateAtTime(
                    agv_id=agv_id,
                    current_position_type="edge",
                    current_node=None,
                    current_edge=(path[edge_index], path[i]),
                    edge_progress=p,
                    path_index=edge_index,
                    path=path[:],
                    speed=speed
                )

        # 超过末节点离开时刻：停在终点节点
        return AGVStateAtTime(
            agv_id=agv_id,
            current_position_type="node",
            current_node=path[-1],
            current_edge=None,
            edge_progress=None,
            path_index=n - 1,
            path=path[:],
            speed=speed
        )

    def _build_occ_list(self, path: List[int]) -> List[Tuple[int, int]]:
        """
        为路径每个索引生成 occurrence 键: (node, occ_rank_from_1)
        例: [110,101,110] -> [(110,1),(101,1),(110,2)]
        """
        cache_key = tuple(int(n) for n in (path or []))
        cached = self._occurrence_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        cnt = defaultdict(int)
        out: List[Tuple[int, int]] = []
        for n in (path or []):
            nn = int(n)
            cnt[nn] += 1
            out.append((nn, cnt[nn]))
        self._occurrence_cache[cache_key] = tuple(out)
        return out

    def _accumulate_wait_by_occurrence(self, agv_id: int, path: List[int], extra_by_index: Dict[int, float]):
        """
        把本轮 index->dur 累加到 occurrence 账本:
        self._agv_extra_stay_acc_occ[agv_id][(node,occ)] += dur
        """
        acc = self._agv_extra_stay_acc_occ.setdefault(int(agv_id), {})
        occ_list = self._build_occ_list(path)

        for idx, dur in (extra_by_index or {}).items():
            try:
                i = int(idx)
                d = float(dur)
            except Exception:
                continue
            if d <= 0:
                continue
            if i < 0 or i >= len(occ_list):
                continue

            occ = occ_list[i]  # (node, occ_rank)
            acc[occ] = float(acc.get(occ, 0.0)) + d

    def _project_acc_wait_to_path_index(self, agv_id: int, path: List[int]) -> Dict[int, float]:
        """
        把 occurrence 级累计账本投影到当前路径 index->dur
        """
        acc_occ = self._agv_extra_stay_acc_occ.get(int(agv_id), {})
        if not acc_occ:
            return {}

        occ_list = self._build_occ_list(path)
        occ_to_idx = {occ: i for i, occ in enumerate(occ_list)}  # 同一occ在路径中唯一

        out: Dict[int, float] = {}
        for occ, dur in acc_occ.items():
            try:
                d = float(dur)
            except Exception:
                continue
            if d <= 0:
                continue
            i = occ_to_idx.get(occ, None)
            if i is not None:
                out[i] = out.get(i, 0.0) + d

        return out

    def _project_acc_abs_leave_to_path_index(self, agv_id: int, path: List[int]) -> Dict[int, float]:
        acc_occ = self._agv_abs_leave_acc_occ.get(int(agv_id), {})
        if not acc_occ:
            return {}

        occ_list = self._build_occ_list(path)
        occ_to_idx = {occ: i for i, occ in enumerate(occ_list)}

        out: Dict[int, float] = {}
        for occ, leave_t in acc_occ.items():
            i = occ_to_idx.get(occ, None)
            if i is not None:
                out[i] = float(leave_t)
        return out
    # =============== 策略时序（从replaning迁移） ===============
    @staticmethod
    def windows_overlap(w1: TimeWindow, w2: TimeWindow) -> bool:
        return w1.start < w2.end and w2.start < w1.end

    @staticmethod
    def overlap_duration(w1: TimeWindow, w2: TimeWindow) -> float:
        if not TimelineEngine.windows_overlap(w1, w2):
            return 0.0
        return min(w1.end, w2.end) - max(w1.start, w2.start)

    def low_ready_time_from_state(self, st: AGVStateAtTime) -> float:
        """
        低优先级从冲突时刻到可执行action_node的准备时间
        """
        if st.action_ready_delay is not None:
            return max(0.0, float(st.action_ready_delay))
        if st.current_position_type == "node":
            return 0.0
        if st.current_edge is None:
            return 0.0
        u, v = st.current_edge
        p = 0.0 if st.edge_progress is None else max(0.0, min(1.0, st.edge_progress))
        et = self.move_time(u, v, st.speed)
        if not np.isfinite(et):
            return 0.0
        return max(0.0, et * (1.0 - p))

    def local_yield_departure(self, state: AGVStateAtTime, conflict_time: float) -> float:
        """An unissued wait on this visit can be interrupted at its executable boundary."""
        planned = conflict_time + self.low_ready_time_from_state(state)
        agv = state.agv_id
        index = state.path_index + int(state.current_position_type == "edge")
        if index < self.rms_replan_start_indices.get(agv, 0):
            return planned
        route = self.timelines[agv]
        visit = self._build_occ_list(route.path)[index]
        if self._agv_extra_stay_acc_occ.get(agv, {}).get(visit, 0.0) <= 0.0:
            return planned
        fixed = self.rms_execution_profiles.get(agv, {}).get("fixed_waits", {})
        return route.arrival_times[index] + fixed.get(index, route.node_stay_time)

    def wait_window_by_conflict_info(
        self,
        conflict_time_info: Dict[str, Any],
        high_agv_id: int,
        low_ready_time: float,
        safety_interval: float
    ) -> Tuple[float, float]:
        """
        原 replaning._calc_wait_by_time_info 迁移版
        """
        t0 = float(conflict_time_info.get("conflict_start", 0.0))
        wait_start = t0 + low_ready_time

        a1 = conflict_time_info.get("agv1_id")
        a2 = conflict_time_info.get("agv2_id")
        w1 = conflict_time_info.get("agv1_window")
        w2 = conflict_time_info.get("agv2_window")

        high_clear = None
        if a1 == high_agv_id and isinstance(w1, list) and len(w1) == 2:
            high_clear = float(w1[1])
        elif a2 == high_agv_id and isinstance(w2, list) and len(w2) == 2:
            high_clear = float(w2[1])

        if high_clear is None:
            high_clear = t0

        node = conflict_time_info.get("node_index")
        index = conflict_time_info.get("agv1_path_index" if a1 == high_agv_id else "agv2_path_index")
        earliest = self.departure_after_station_release(high_agv_id, index, node, high_clear, safety_interval)
        return wait_start, max(wait_start, earliest)

    def departure_after_station_release(self, owner, index, node, release, safety_interval):
        """Allow passage after the optical release margin and any pending lock confirmation."""
        earliest = release + safety_interval
        profile = self.rms_execution_profiles.get(owner, {})
        interval = profile.get('frame_interval', 0.)
        if interval > 0 and index in (0, 1) and node in profile['locks'] and np.isfinite(release):
            observed = profile['observed_at']
            if release > observed:
                confirmation = observed + np.ceil((release - observed) / interval) * interval
                earliest = max(earliest, confirmation)
        return earliest

    def estimate_high_pass_action_time(self, conflict_time_info: Dict[str, Any], high_agv_id: int) -> Optional[float]:
        """
        原 replaning._estimate_high_pass_action_time 迁移版
        """
        a1 = conflict_time_info.get("agv1_id")
        a2 = conflict_time_info.get("agv2_id")
        w1 = conflict_time_info.get("agv1_window")
        w2 = conflict_time_info.get("agv2_window")

        if a1 == high_agv_id and isinstance(w1, list) and len(w1) == 2:
            return float(w1[1])
        if a2 == high_agv_id and isinstance(w2, list) and len(w2) == 2:
            return float(w2[1])
        return None

    def estimate_agv_pass_node_time(self, agv_id: int, node: int) -> Optional[float]:
        tl = self.timelines.get(int(agv_id))
        if tl is None:
            return None
        w = self._select_window_for_node(self.resources.windows_at(tl.node_windows, int(node)))
        if w is None:
            return None
        t = float(w.end)
        return t if np.isfinite(t) else None

    def calc_wait_until_high_pass_yield_or_action(
            self,
            conflict_time_info: Dict[str, Any],
            high_agv_id: int,
            action_node: int,
            yield_node: int,
            low_speed: float,
            safety_interval: float,
            strict_action_node: bool = False,
            low_ready_time: float = 0.0,
            action_departure: Optional[float] = None
    ) -> Tuple[float, float, float, float, float]:
        """
        返回:
          wait_start, wait_end, resume_action_time, go_time, back_time

        放行门槛（高优先级通过时刻）：
          1) 优先 high 在 action_node 的 node_windows[action_node].end
          2) 取不到则回退 conflict_time_info 的 high 窗口end
        不做额外兜底（仅保留历史回退能力）。
        """
        t_conf = float(conflict_time_info.get("conflict_start", 0.0))
        try:
            low_ready = max(0.0, float(low_ready_time))
        except Exception:
            low_ready = 0.0

        # low: action -> yield
        go_time = self.move_time(action_node, yield_node, low_speed)
        if not np.isfinite(go_time):
            go_time = 0.0
        departure = t_conf + low_ready if action_departure is None else action_departure
        low_go_yield_end = departure + go_time

        # 1) 优先：high 在 action_node 的占用窗口结束时刻
        high_pass_action_time = None
        tl = self.timelines.get(int(high_agv_id))
        if tl is not None:
            w = self._select_window_for_node(
                self.resources.windows_at(tl.node_windows, int(action_node)),
                at_time=t_conf
            )
            if w is not None:
                t = float(w.end)
                high_pass_action_time = t

        # 2) 回退：conflict_time_info 中 high 对应窗口结束时刻
        if high_pass_action_time is None:
            high_pass_action_time = self.estimate_high_pass_action_time(conflict_time_info, high_agv_id)

        if high_pass_action_time is not None and np.isinf(float(high_pass_action_time)):
            raise ValueError('终点持续占用，局部避让后不能等待其释放再返回')

        # 仍取不到：按旧逻辑最小等待（不是兜底时刻，只是最小等待时长）
        if high_pass_action_time is None or (not np.isfinite(float(high_pass_action_time))):
            wait_time = 1.0
        else:
            if high_pass_action_time < low_go_yield_end:
                wait_time = 1.0
            else:
                wait_time = max(1.0, high_pass_action_time - low_go_yield_end + safety_interval)

        wait_start = low_go_yield_end
        wait_end = wait_start + wait_time

        # low: yield -> action
        if self.edge_enabled_bool(yield_node, action_node):
            back_time = self.move_time(yield_node, action_node, low_speed)
            if not np.isfinite(back_time):
                back_time = go_time
        else:
            back_time = go_time

        resume_action_time = wait_end + back_time
        return wait_start, wait_end, resume_action_time, go_time, back_time


    def compute_yield_maneuver_time(self, action_node: int, yield_node: int, speed: float) -> float:
        go = self.move_time(action_node, yield_node, speed)
        if not np.isfinite(go):
            return 0.0

        if self.edge_enabled_bool(yield_node, action_node):
            back = self.move_time(yield_node, action_node, speed)
            if not np.isfinite(back):
                back = go
        else:
            back = go
        return max(0.0, go + back)
    # =========================
    # Replan 结果语义归一化（历史冻结 + 路径对齐 + action_node强约束）
    # =========================
    @staticmethod
    def _rr_get(obj, key, default=None):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _rr_set(obj, key, value):
        if isinstance(obj, dict):
            obj[key] = value
        else:
            setattr(obj, key, value)

    @staticmethod
    def _rr_compact_path(path: List[int]) -> List[int]:
        # 不压缩相邻重复节点。重复节点用于区分 occurrence / 等待锚点，
        # 压缩会导致等待或重规划拼接错位。
        return [int(n) for n in (path or [])]

    def _choose_anchor_time_for_result(self, r: Any) -> float:
        """
        选择重规划语义锚点时间（用于历史冻结）。

        关键语义：
        - wait 的 wait_start_time 可以作为等待生效锚点。
        - reroute 的 wait_start_time 表示“到达避让点后开始等待”，
          不是“开始执行避让策略”的时间，因此不能作为 effective_time 兜底。
        - reroute 应以 conflict_start 作为策略尝试生效时刻；
          若当时在边上，_freeze_prefix_by_time() 会自动推迟到边终点。
        """
        strategy = str(self._rr_get(r, "strategy", "") or "").strip().lower()

        # 1. 已有 effective_time 时直接使用
        t = self._rr_get(r, "effective_time", None)
        if t is not None:
            try:
                t = float(t)
                if np.isfinite(t):
                    return t
            except Exception:
                pass

        # 2. reroute：只能用 conflict_start 兜底，不能用 wait_start_time
        if strategy == "reroute":
            t = self._rr_get(r, "conflict_start", None)
            if t is not None:
                try:
                    t = float(t)
                    if np.isfinite(t):
                        return t
                except Exception:
                    pass
            return 0.0

        # 3. wait：可以用 wait_start_time
        if strategy == "wait":
            t = self._rr_get(r, "wait_start_time", None)
            if t is not None:
                try:
                    t = float(t)
                    if np.isfinite(t):
                        return t
                except Exception:
                    pass

            t = self._rr_get(r, "conflict_start", None)
            if t is not None:
                try:
                    t = float(t)
                    if np.isfinite(t):
                        return t
                except Exception:
                    pass

            return 0.0

        # 4. 其他策略：保持原有兜底
        t = self._rr_get(r, "conflict_start", None)
        if t is not None:
            try:
                t = float(t)
                if np.isfinite(t):
                    return t
            except Exception:
                pass

        return 0.0

    def _freeze_prefix_by_time(self, agv_id: int, t_anchor: float) -> Tuple[List[int], int, float, Optional[int]]:
        """
        基于锚点时刻冻结已执行历史：
        返回 (frozen_prefix, anchor_node, effective_time, anchor_occurrence)

        规则：
        - 若t_anchor在节点：冻结到该节点（含）
        - 若t_anchor在边u->v：冻结到边终点v（含），effective_time至少为到达v时刻
        """
        tl = self.timelines.get(int(agv_id))
        if tl is None or not tl.path:
            return [], -1, float(t_anchor), None

        old_path = tl.path[:]
        st = self.locate_agv_at_time(int(agv_id), float(t_anchor))

        if st.current_position_type == "node":
            i = int(max(0, min(st.path_index, len(old_path) - 1)))
            prefix = old_path[:i ]
            anchor_node = int(old_path[i])
            effective_time = float(t_anchor)
            anchor_occ = self._build_occ_list(old_path)[i][1]
            return prefix, anchor_node, effective_time, anchor_occ

        # 在边上：冻结到边终点
        i = int(max(0, min(st.path_index, len(old_path) - 2)))
        prefix = old_path[:i + 1]
        anchor_node = int(old_path[i + 1])

        arr_v = None
        if i + 1 < len(tl.arrival_times):
            arr_v = float(tl.arrival_times[i + 1])

        if arr_v is not None and np.isfinite(arr_v):
            effective_time = max(float(t_anchor), arr_v)
        else:
            effective_time = float(t_anchor)

        anchor_occ = self._build_occ_list(old_path)[i + 1][1]
        return prefix, anchor_node, effective_time, anchor_occ

    def _align_new_path_with_frozen_prefix(
            self,
            old_path: List[int],
            new_path: List[int],
            frozen_prefix: List[int],
            anchor_node: int,
            anchor_occurrence: Optional[int] = None
    ) -> Tuple[bool, List[int], str]:
        """
        用anchor_node把new_path与冻结前缀对齐：
        - new_path中必须能找到anchor_node，才能无缝拼接
        - final = frozen_prefix + new_path[anchor_idx+1:]
        """
        if not old_path:
            return False, [], "old_path为空"

        if not new_path:
            return False, old_path[:], "new_path为空"

        if anchor_node not in new_path:
            return False, old_path[:], f"new_path不包含锚点anchor_node={anchor_node}"

        # occurrence-aware anchor alignment. 不能用new_path.index(anchor_node)，
        # 否则new_path中锚点重复出现时会默认取第一次，导致拼接到错误occurrence。
        occ_list = self._build_occ_list(new_path)
        candidates = [i for i, (n, occ) in enumerate(occ_list) if int(n) == int(anchor_node)]
        if not candidates:
            return False, old_path[:], f"new_path不包含锚点anchor_node={anchor_node}"

        j = None
        if anchor_occurrence is not None:
            try:
                ao = int(anchor_occurrence)
                for i in candidates:
                    if int(occ_list[i][1]) == ao:
                        j = i
                        break
            except Exception:
                j = None

        if j is None:
            if len(candidates) == 1:
                j = candidates[0]
            else:
                return False, old_path[:], (
                    f"anchor_node={anchor_node}在new_path中重复出现，且缺少/无法匹配anchor_occurrence={anchor_occurrence}"
                )

        suffix = new_path[j :]
        # ``_freeze_prefix_by_time`` returns a prefix that excludes the
        # anchor, while the RMS two-lock boundary may already include it.
        # Joining both forms identically produced an artificial ``A -> A``
        # movement edge at the realtime splice and made a valid reroute fall
        # back to wait.  Remove only this boundary duplicate; do not compact
        # repeated nodes inside either path because those carry occurrence /
        # waiting semantics.
        joined_with_boundary = list(frozen_prefix or []) + list(suffix)
        if frozen_prefix and suffix and int(frozen_prefix[-1]) == int(suffix[0]):
            # Keep the duplicate only when it belongs to a complete explicit
            # stationary wait run.  A two-node splice duplicate remains an
            # accidental anchor and is removed.
            join_index = len(frozen_prefix) - 1
            run_start, run_end = self._stationary_run_bounds(joined_with_boundary, join_index)
            if run_end - run_start + 1 >= 4:
                joined = joined_with_boundary
            else:
                joined = list(frozen_prefix) + list(suffix[1:])
        else:
            joined = joined_with_boundary
        final_path = self._rr_compact_path(joined)

        if not final_path:
            return False, old_path[:], "拼接后路径为空"

        return True, final_path, ""

    def _apply_rms_replan_boundary(
            self,
            agv_id: int,
            frozen_prefix: List[int],
            anchor_node: int,
            effective_time: float,
            anchor_occurrence: Optional[int]
    ) -> Tuple[List[int], int, float, Optional[int]]:
        tl = self.timelines.get(int(agv_id))
        if tl is None or not tl.path:
            return frozen_prefix, anchor_node, effective_time, anchor_occurrence

        raw_idx = self.rms_replan_start_indices.get(int(agv_id))
        if raw_idx is None:
            return frozen_prefix, anchor_node, effective_time, anchor_occurrence

        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            return frozen_prefix, anchor_node, effective_time, anchor_occurrence

        idx = max(0, min(idx, len(tl.path) - 1))
        if idx < max(0, len(frozen_prefix) - 1):
            return frozen_prefix, anchor_node, effective_time, anchor_occurrence

        prefix = tl.path[:idx + 1]
        anchor = int(tl.path[idx])
        try:
            t_anchor = float(tl.arrival_times[idx])
        except (IndexError, TypeError, ValueError):
            t_anchor = float(effective_time)
        occ = self._build_occ_list(tl.path)[idx][1]
        return prefix, anchor, max(float(effective_time), t_anchor), occ

    def _enforce_action_node_in_path(self, action_node: Optional[int], path: List[int]) -> Tuple[bool, str]:
        """
        强约束：若action_node给出，则最终路径必须包含它
        """
        if action_node is None:
            return True, ""
        try:
            a = int(action_node)
        except Exception:
            return False, f"action_node非法: {action_node}"
        if a not in (path or []):
            return False, f"最终路径不包含action_node={a}"
        return True, ""

    def normalize_replan_results_for_execution(self, replan_results: List[Any], fallback: str = "wait") -> List[Any]:
        """
        归一化重规划结果（在真正apply前）：
        1) 历史冻结（按锚点时刻）
        2) 新路径与冻结前缀对齐
        3) action_node强约束
        4) 失败时降级（fallback='wait'）或标记failed（fallback='failed'）

        注意：
        - 仅处理 status=success 且 strategy in {wait, reroute} 的结果
        - keep / failed 不改
        """
        if not replan_results:
            return []

        if fallback not in ("wait", "failed"):
            fallback = "wait"

        normalized = []

        for r in replan_results:
            # 解析标准语义（非法值会抛异常，沿用你现有严格策略）
            strategy, status, is_success, is_failed = parse_replan_semantics(r)

            # 非success或keep直接透传
            if (not is_success) or strategy == "keep":
                normalized.append(r)
                continue

            agv_id = self._rr_get(r, "agv_id", None)
            if agv_id is None:
                normalized.append(r)
                continue
            agv_id = int(agv_id)

            tl = self.timelines.get(agv_id)
            if tl is None or not tl.path:
                normalized.append(r)
                continue

            old_path = tl.path[:]
            new_path = list(self._rr_get(r, "new_path", old_path) or old_path)

            # 1) 选择锚点时刻并冻结前缀
            # Active planning is predictive: the AGV has not executed up to the
            # future conflict time. Freeze only the prefix before the selected
            # action occurrence. Realtime replanning keeps the position freeze.
            action_node = self._rr_get(r, "action_node", None)
            action_occ = self._rr_get(r, "action_occurrence", None)
            active_action_idx = None
            if action_node is not None:
                try:
                    old_occ = self._build_occ_list(old_path)
                    if action_occ is not None:
                        target_occ = int(action_occ)
                        active_action_idx = next(
                            i for i, (node, occ) in enumerate(old_occ)
                            if int(node) == int(action_node) and int(occ) == target_occ
                        )
                    else:
                        candidates = [i for i, node in enumerate(old_path) if int(node) == int(action_node)]
                        if len(candidates) == 1:
                            active_action_idx = candidates[0]
                    # In realtime mode the RMS boundary is the earliest
                    # adjustable index, not a reason to ignore an explicit
                    # occurrence-aware action node.  A valid action at or
                    # after that boundary preserves the two locked points;
                    # only an action before it must be rejected.
                    rms_boundary = self.rms_replan_start_indices.get(agv_id)
                    if (
                        active_action_idx is not None
                        and rms_boundary is not None
                        and int(active_action_idx) < int(rms_boundary)
                    ):
                        active_action_idx = None
                except Exception:
                    active_action_idx = None

            if active_action_idx is not None:
                frozen_prefix = old_path[:active_action_idx]
                anchor_node = int(old_path[active_action_idx])
                anchor_occurrence = self._build_occ_list(old_path)[active_action_idx][1]
                effective_time = float(tl.arrival_times[active_action_idx])
                conflict_start = self._rr_get(r, "conflict_start", None)
                maneuver_start = self._rr_get(r, "effective_time", None)
                if (maneuver_start is not None and self._rr_get(r, "requested_strategy") in ("reroute", "rollback")
                        and self._rr_get(r, "yield_node") is not None):
                    effective_time = max(effective_time, float(maneuver_start))
                elif conflict_start is not None:
                    try:
                        conflict_time = float(conflict_start)
                        state_at_conflict = self.locate_agv_at_time(agv_id, conflict_time)
                        if state_at_conflict.current_position_type == "edge":
                            edge_end_idx = int(state_at_conflict.path_index) + 1
                            # Apply the endpoint execution time only when the
                            # selected action occurrence is that edge endpoint.
                            # Edge-start semantics keeps its original anchor.
                            if (
                                    active_action_idx == edge_end_idx
                                    and 0 <= edge_end_idx < len(tl.arrival_times)
                            ):
                                effective_time = max(
                                    conflict_time,
                                    float(tl.arrival_times[edge_end_idx])
                                )
                        else:
                            effective_time = conflict_time
                    except (TypeError, ValueError, IndexError):
                        pass
            else:
                t_anchor = self._choose_anchor_time_for_result(r)
                frozen_prefix, anchor_node, effective_time, anchor_occurrence = self._freeze_prefix_by_time(agv_id, t_anchor)
                frozen_prefix, anchor_node, effective_time, anchor_occurrence = self._apply_rms_replan_boundary(
                    agv_id=agv_id,
                    frozen_prefix=frozen_prefix,
                    anchor_node=anchor_node,
                    effective_time=effective_time,
                    anchor_occurrence=anchor_occurrence
                )

            # 2) 对齐路径
            ok_align, final_path, align_msg = self._align_new_path_with_frozen_prefix(
                old_path=old_path,
                new_path=new_path,
                frozen_prefix=frozen_prefix,
                anchor_node=anchor_node,
                anchor_occurrence=anchor_occurrence
            )

            # 3) action_node强约束
            ok_action, action_msg = self._enforce_action_node_in_path(action_node, final_path if ok_align else old_path)

            # The frozen-prefix splice is occurrence-aware, but a repeated node
            # may still make the joined boundary non-adjacent.  Validate the
            # final executable path here (after alignment), not only the local
            # reroute returned by AGVReplanner.
            ok_topology = bool(final_path) if ok_align else False
            topology_msg = ""
            if ok_topology:
                ok_topology, topology_msg = self._validate_stationary_wait_encoding(
                    final_path,
                    getattr(tl, "stationary_prefix_offset", None),
                    getattr(tl, "stationary_prefix_total", None),
                )
            if ok_topology:
                for u, v in zip(final_path, final_path[1:]):
                    if not np.isfinite(self.move_time(int(u), int(v), float(tl.speed))):
                        ok_topology = False
                        topology_msg = f"冻结前缀拼接产生非法移动边 {u}->{v}"
                        break

            # 若对齐失败或action约束失败 -> fallback
            if (not ok_align) or (not ok_action) or (not ok_topology):
                reason_old = str(self._rr_get(r, "reason", "") or "")
                fail_reason = "; ".join(
                    [m for m in [align_msg, action_msg, topology_msg] if m]
                ).strip()
                merged_reason = (reason_old + " | " + fail_reason).strip(" |")

                if fallback == "wait":
                    # 降级为wait，保持old_path，不改历史
                    self._rr_set(r, "strategy", "wait")
                    self._rr_set(r, "status", "success")
                    self._rr_set(r, "feasible", True)
                    self._rr_set(r, "requested_strategy", str(strategy))

                    self._rr_set(r, "new_path", old_path[:])

                    ws = self._rr_get(r, "wait_start_time", None)
                    we = self._rr_get(r, "wait_end_time", None)

                    if ws is None:
                        ws = effective_time
                    else:
                        ws = max(float(ws), float(effective_time))

                    if we is None:
                        # 至少给1秒最小等待，防止空等待
                        we = ws + 1.0
                    else:
                        we = max(float(we), float(ws))

                    self._rr_set(r, "wait_start_time", float(ws))
                    self._rr_set(r, "wait_end_time", float(we))
                    self._rr_set(r, "wait_time", max(0.0, float(we) - float(ws)))
                    self._rr_set(r, "effective_time", float(effective_time))
                    self._rr_set(r, "reason", f"{merged_reason} -> 降级wait")
                else:
                    # 标记失败，不应用
                    self._rr_set(r, "status", "failed")
                    self._rr_set(r, "feasible", False)
                    self._rr_set(r, "reason", f"{merged_reason} -> 标记failed")
                    self._rr_set(r, "effective_time", float(effective_time))

                normalized.append(r)
                continue

            # 4) 对齐成功：写回最终路径，并修正等待起始不早于effective_time
            self._rr_set(r, "new_path", final_path)
            self._rr_set(r, "effective_time", float(effective_time))

            ws = self._rr_get(r, "wait_start_time", None)
            we = self._rr_get(r, "wait_end_time", None)
            if ws is not None:
                ws = max(float(ws), float(effective_time))
                self._rr_set(r, "wait_start_time", float(ws))
                if we is not None and float(we) < float(ws):
                    self._rr_set(r, "wait_end_time", float(ws))
                    self._rr_set(r, "wait_time", 0.0)
                elif we is not None:
                    self._rr_set(r, "wait_time", max(0.0, float(we) - float(ws)))

            normalized.append(r)

        return normalized

    def apply_replan_results(self, replan_results: List[Any], default_node_stay_time: Optional[float] = None):
        """
        将 replan_results 应用到时间线（累计注入 + 策略切换严谨版）：
        - wait: 在 action_node 注入等待（按“目标时长-已累计”补差，避免重复叠加）
        - reroute: 使用 new_path；若由 wait 切到 reroute，则保留已发生等待、取消未发生等待
        - 仅 status=success 才应用
        - 每轮在上一轮已更新时间线基础上叠加
        """
        if not replan_results:
            return

        # 先归一化（保留原逻辑）
        replan_results = self.normalize_replan_results_for_execution(
            replan_results=replan_results,
            fallback="wait"
        )

        updates: Dict[int, Dict[str, Any]] = {}

        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        def _resolve_occurrence(path: List[int], node: int, occ_rank: Optional[int]) -> Tuple[
            Optional[int], Optional[Tuple[int, int]]]:
            """
            在path中定位(node, occurrence)，返回(index, occ_tuple)。

            严格规则：
            - 给了 occurrence：必须匹配该 occurrence；匹配不到直接失败。
            - 没给 occurrence：只有该节点在路径中唯一出现时才允许兜底。
            - 节点重复出现且 occurrence 缺失时，不再退回第一次出现，避免把等待/截断注入到错误位置。
            """
            occ_list = self._build_occ_list(path)
            node = int(node)

            if occ_rank is not None:
                try:
                    rk = int(occ_rank)
                    for i, occ in enumerate(occ_list):
                        if int(occ[0]) == node and int(occ[1]) == rk:
                            return i, occ
                except Exception:
                    return None, None
                return None, None

            candidates = [(i, occ) for i, occ in enumerate(occ_list) if int(occ[0]) == node]
            if len(candidates) == 1:
                return candidates[0]
            return None, None

        def _truncate_occ_wait_to_executed(
                agv_id: int,
                path: List[int],
                node: int,
                occ_rank: Optional[int],
                effective_time: Optional[float],
                wait_start_time: Optional[float]
        ):
            """
            wait->reroute 时：
            将 action occurrence 上累计等待截断为“已发生等待”。
            """
            if effective_time is None or wait_start_time is None:
                return

            idx, occ = _resolve_occurrence(path, int(node), occ_rank)
            if occ is None:
                return

            acc = self._agv_extra_stay_acc_occ.get(int(agv_id), {})
            planned = float(acc.get(occ, 0.0))
            if planned <= 0:
                return

            try:
                te = float(effective_time)
                ws = float(wait_start_time)
            except Exception:
                return

            executed = max(0.0, te - ws)
            kept = min(planned, executed)  # 保留已发生，取消未发生
            acc[occ] = kept

        def _shift_node_occurrence_ledgers(
                agv_id: int, node: int, after_occurrence: int, delta: int
        ) -> None:
            """Keep later visits aligned after stationary occurrences are inserted."""
            for ledger in (
                self._agv_extra_stay_acc_occ,
                self._agv_abs_leave_acc_occ,
                self._agv_wait_start_acc_occ,
            ):
                old_values = dict(ledger.get(int(agv_id), {}) or {})
                if not old_values:
                    continue
                shifted = {}
                for key, value in old_values.items():
                    key_node, key_occ = int(key[0]), int(key[1])
                    if key_node == int(node) and key_occ > int(after_occurrence):
                        key_occ += int(delta)
                    shifted[(key_node, key_occ)] = value
                ledger[int(agv_id)] = shifted

        def _shift_index_set_for_stationary_wait(
                values: set, action_index: int, wait_index: int, delta: int,
                equal_target: str = "wait"
        ) -> set:
            shifted = set()
            for raw_index in values or set():
                index = int(raw_index)
                if index < action_index:
                    shifted.add(index)
                elif index == action_index:
                    shifted.add(wait_index if equal_target == "wait" else action_index + delta)
                else:
                    shifted.add(index + delta)
            return shifted

        for r in replan_results:
            agv_id = _get(r, "agv_id", None)
            if agv_id is None:
                continue
            agv_id = int(agv_id)

            old = self.timelines.get(agv_id)
            if old is None:
                continue

            strategy, status, is_success, is_failed = parse_replan_semantics(r)
            if not is_success:
                continue
            if strategy == "keep":
                continue

            new_path = list(_get(r, "new_path", None) or old.path[:])
            nst = old.node_stay_time if default_node_stay_time is None else float(default_node_stay_time)

            action_node_for_prefix = _get(r, "action_node", None)
            action_occ_for_prefix = _get(r, "action_occurrence", None)
            old_action_idx = None
            if action_node_for_prefix is not None:
                old_action_idx, _ = _resolve_occurrence(
                    old.path,
                    int(action_node_for_prefix),
                    action_occ_for_prefix
                )

            old_no_preoccupy_prefix = set()
            old_strategy_barrier_prefix = set()
            old_strategy_edge_prefix = set()
            if old_action_idx is not None:
                old_no_preoccupy_prefix = {
                    int(i) for i in (getattr(old, "no_preoccupy_indices", set()) or set())
                    if int(i) < int(old_action_idx)
                }
                old_strategy_barrier_prefix = {
                    int(i) for i in (getattr(old, "strategy_barrier_indices", set()) or set())
                    if int(i) < int(old_action_idx)
                }
                old_strategy_edge_prefix = {
                    int(i) for i in (getattr(old, "strategy_edge_indices", set()) or set())
                    if int(i) < int(old_action_idx)
                }

            ws = _get(r, "wait_start_time", None)
            we = _get(r, "wait_end_time", None)
            wait_dur = 0.0
            if ws is not None and we is not None:
                wait_dur = max(0.0, float(we) - float(ws))

            if strategy == "reroute" and new_path == old.path and ws is not None and we is not None:
                yield_node = _get(r, "yield_node", None)
                resume_node = _get(r, "resume_node", None)
                if yield_node is not None and resume_node is not None:
                    yield_idx, yield_occ = _resolve_occurrence(
                        new_path, int(yield_node), _get(r, "yield_occurrence", None))
                    resume_idx, resume_occ = _resolve_occurrence(
                        new_path, int(resume_node), _get(r, "resume_occurrence", None))
                    starts = self._agv_wait_start_acc_occ.get(agv_id, {})
                    departures = self._agv_abs_leave_acc_occ.get(agv_id, {})
                    resume_time = _get(r, "resume_action_time", None)
                    if (old_action_idx is not None and yield_idx is not None and resume_idx is not None
                            and old_action_idx < yield_idx < resume_idx
                            and all(i in (old.strategy_edge_indices or set()) for i in range(old_action_idx, resume_idx))
                            and yield_idx >= self.rms_replan_start_indices.get(agv_id, 0)
                            and yield_occ in starts and yield_occ in departures and resume_occ in departures):
                        # Reuse this exact occurrence maneuver; only extend its wait.
                        original_start = float(starts[yield_occ])
                        original_end = float(old.leave_times[yield_idx])
                        target_end = max(original_end, float(we))
                        delta = target_end - original_end
                        original_resume = float(old.leave_times[resume_idx])
                        reused_times = {
                            "effective_time": float(old.leave_times[old_action_idx]),
                            "wait_start_time": original_start,
                            "wait_end_time": target_end,
                            "resume_action_time": original_resume + delta,
                            "yield_wait_time": target_end - original_start,
                            "wait_time": target_end - original_start,
                            "yield_total_extra_time": float(_get(r, "yield_maneuver_time", 0.0) or 0.0) + target_end - original_start,
                        }
                        for field, value in reused_times.items():
                            if isinstance(r, dict):
                                r[field] = value
                            else:
                                setattr(r, field, value)
                        if delta > 1e-6:
                            self._accumulate_wait_by_occurrence(agv_id, new_path, {yield_idx: delta})
                            occurrences = self._build_occ_list(new_path)
                            for index in range(yield_idx, len(new_path)):
                                occurrence = occurrences[index]
                                if occurrence in departures:
                                    departures[occurrence] += delta
                                if index > yield_idx and occurrence in starts:
                                    starts[occurrence] += delta
                            updates[agv_id] = {
                                "path": list(new_path), "speed": old.speed,
                                "node_stay_time": old.node_stay_time,
                                "extra_stay_by_index": self._project_acc_wait_to_path_index(agv_id, new_path),
                                "no_preoccupy_indices": set(old.no_preoccupy_indices or set()),
                                "strategy_barrier_indices": set(old.strategy_barrier_indices or set()),
                                "strategy_edge_indices": set(old.strategy_edge_indices or set()),
                            }
                        continue

            # 本轮新增注入（先按 index 收集，再累加到账本）
            requested_strategy_for_priority = str(_get(r, "requested_strategy", "") or "").strip().lower()
            if not hasattr(self, "rollback_priority_registry"):
                self.rollback_priority_registry = {}
            if strategy in ("wait", "reroute") and requested_strategy_for_priority != "rollback":
                self.rollback_priority_registry.pop(agv_id, None)
            elif strategy == "reroute" and requested_strategy_for_priority == "rollback":
                start_value = _get(r, "effective_time", None)
                if start_value is None:
                    start_value = _get(r, "conflict_start", None)
                if start_value is None:
                    start_value = ws
                # Rollback priority only protects the outbound escape maneuver.
                # Once the AGV reaches its safe wait point, return movement must
                # compete through the normal reservation priority rules.
                end_value = ws
                if end_value is None:
                    end_value = _get(r, "resume_action_time", None)
                if end_value is None:
                    end_value = we
                try:
                    start_value = float(start_value)
                except Exception:
                    start_value = 0.0
                try:
                    end_value = float(end_value)
                except Exception:
                    end_value = float("inf")
                if end_value < start_value:
                    end_value = start_value
                self.rollback_priority_registry[agv_id] = {
                    "agv_id": agv_id,
                    "start_time": start_value,
                    "end_time": end_value,
                    "source_conflict_id": _get(r, "source_conflict_id", ""),
                    "resume_node": _get(r, "resume_node", None)
                }

            extra_this_round: Dict[int, float] = {}
            # 策略执行段动态占用：策略段内节点只按实际到达/离开占用，
            # 不通过 occupy_ahead 预占；策略结束节点作为 barrier，之后恢复预占。
            if strategy == "wait":
                # wait only extends time at the current execution point.  It
                # must not release an unfinished avoidance/rollback segment,
                # otherwise occupy_ahead can restart before the strategy ends.
                no_preoccupy_this_round = set(getattr(old, "no_preoccupy_indices", set()) or set())
                strategy_barrier_this_round = set(getattr(old, "strategy_barrier_indices", set()) or set())
                strategy_edges_this_round = set(getattr(old, "strategy_edge_indices", set()) or set())
            else:
                no_preoccupy_this_round = set(old_no_preoccupy_prefix)
                strategy_barrier_this_round = set(old_strategy_barrier_prefix)
                strategy_edges_this_round = set(old_strategy_edge_prefix)

            if strategy == "wait":
                action_node = _get(r, "action_node", None)
                action_occ = _get(r, "action_occurrence", None)

                if action_node is not None and we is not None:
                    idx, occ = _resolve_occurrence(new_path, int(action_node), action_occ)
                    if idx is not None and occ is not None:
                        # Waiting remains attached to this one physical node.
                        # The output adapter expands it only for RMS delivery.
                        strategy_barrier_this_round.add(int(idx))
                        # -------- 修复：用绝对 wait_end 与当前 leave_time 做差 --------
                        old_tl = self.timelines.get(agv_id)
                        current_leave = 0.0
                        old_idx = old_action_idx
                        if old_tl and old_idx is not None and old_idx < len(old_tl.leave_times):
                            current_leave = float(old_tl.leave_times[old_idx])
                        elif old_tl and idx < len(old_tl.leave_times):
                            current_leave = float(old_tl.leave_times[idx])

                        target_end = float(we)  # 绝对等待结束时刻
                        inc = max(0.0, target_end - current_leave)
                        print(f"[WAIT-INJECT] AGV{agv_id} node={action_node}(occ={occ}) "
                              f"current_leave={current_leave:.2f} target_end={target_end:.2f} "
                              f"inc={inc:.2f}")
                        # 记录真实等待开始，而不是后续用node_window.start近似。
                        # node_window.start可能来自occupy_ahead提前占用，不等于真实等待开始。
                        try:
                            if ws is not None:
                                ws_abs = float(ws)
                            else:
                                ws_abs = float(current_leave)
                            wait_start_acc = self._agv_wait_start_acc_occ.setdefault(agv_id, {})
                            wait_start_acc[occ] = ws_abs
                        except Exception:
                            pass

                        if inc > 0:
                            extra_this_round[idx] = extra_this_round.get(idx, 0.0) + inc

                        # current_leave may include an absolute constraint which
                        # is absent from the dwell ledger. Preserve the end itself.
                        departures = self._agv_abs_leave_acc_occ.setdefault(agv_id, {})
                        delta = target_end - current_leave
                        for later_occ in self._build_occ_list(new_path)[idx + 1:]:
                            if later_occ in departures:
                                departures[later_occ] += delta
                            starts = self._agv_wait_start_acc_occ.get(agv_id, {})
                            if later_occ in starts:
                                starts[later_occ] += delta
                        departures[occ] = target_end

            elif strategy == "reroute":
                # -------- 关键：wait->reroute 时，保留已发生等待，取消未发生 --------
                action_node = _get(r, "action_node", None)
                action_occ = _get(r, "action_occurrence", None)
                effective_time = _get(r, "effective_time", None)
                if action_node is not None and effective_time is not None:
                    _, occ_abs = _resolve_occurrence(new_path, int(action_node), action_occ)
                    if occ_abs is not None:
                        self._agv_abs_leave_acc_occ.setdefault(agv_id, {})[occ_abs] = float(effective_time)

                old_wait_start_time = None
                if action_node is not None:
                    # 优先使用wait策略记录的真实等待开始；不要用node_window.start作为主依据，
                    # 因为node_window.start可能是occupy_ahead提前占用时刻。
                    _, occ_for_wait = _resolve_occurrence(new_path, int(action_node), action_occ)
                    if occ_for_wait is not None:
                        old_wait_start_time = self._agv_wait_start_acc_occ.get(agv_id, {}).get(occ_for_wait, None)

                    if old_wait_start_time is None:
                        r_ws = _get(r, "wait_start_time", None)
                        if r_ws is not None:
                            try:
                                old_wait_start_time = float(r_ws)
                            except Exception:
                                old_wait_start_time = None

                _truncate_occ_wait_to_executed(
                    agv_id=agv_id,
                    path=new_path,
                    node=int(action_node),
                    occ_rank=action_occ,
                    effective_time=effective_time,
                    wait_start_time=old_wait_start_time
                )

                # 动态占用：reroute/rollback 策略段不预占原任务未来节点。
                # 普通避让：action -> yield -> action，策略结束于后一个 action。
                # 后退避让：action -> ... -> rollback_anchor -> yield -> rollback_anchor，
                # 策略结束于返回后的 rollback_anchor（由 resume_node/resume_occurrence 指定）。
                try:
                    start_idx, _ = _resolve_occurrence(new_path, int(action_node), action_occ)
                    requested_strategy = str(_get(r, "requested_strategy", "") or "").strip().lower()
                    resume_node = _get(r, "resume_node", None)
                    resume_occ = _get(r, "resume_occurrence", None)
                    yield_node = _get(r, "yield_node", None)
                    yield_occ = _get(r, "yield_occurrence", None)
                    end_idx = None
                    if start_idx is not None:
                        # Both local avoidance and rollback finish at their
                        # resume occurrence, not at the intermediate yield node.
                        if resume_node is not None:
                            end_idx, _ = _resolve_occurrence(new_path, int(resume_node), resume_occ)
                        elif yield_node is not None:
                            end_idx, _ = _resolve_occurrence(new_path, int(yield_node), yield_occ)
                        else:
                            # 找 action_node 在 start_idx 之后的下一次出现；找不到则策略段只到 start_idx。
                            for jj in range(start_idx + 1, len(new_path)):
                                if int(new_path[jj]) == int(action_node):
                                    end_idx = jj
                                    break
                            if end_idx is None:
                                end_idx = start_idx
                        if end_idx is not None and end_idx >= start_idx:
                            for jj in range(start_idx + 1, end_idx + 1):
                                no_preoccupy_this_round.add(int(jj))
                            for jj in range(start_idx, end_idx):
                                strategy_edges_this_round.add(int(jj))
                            strategy_barrier_this_round.add(int(end_idx))
                except Exception:
                    pass

                # reroute 自身若有等待窗，优先注入到 yield_node（保持原语义）；
                # rollback 退出重合段后没有 yield_node，此时等待发生在 resume_node/wait_node。
                yield_node = _get(r, "yield_node", None)
                yield_occ = _get(r, "yield_occurrence", None)
                wait_target_node = yield_node
                wait_target_occ = yield_occ

                requested_strategy = str(_get(r, "requested_strategy", "") or "").strip().lower()
                if wait_target_node is None and requested_strategy == "rollback":
                    wait_target_node = _get(r, "wait_node", None)
                    wait_target_occ = _get(r, "resume_occurrence", None)

                if wait_target_node is not None and wait_dur > 0:
                    idx, occ = _resolve_occurrence(new_path, int(wait_target_node), wait_target_occ)
                    if idx is not None:
                        no_preoccupy_this_round.add(int(idx))
                        strategy_barrier_this_round.add(int(idx))
                        inc = max(0.0, wait_dur - nst)
                        extra_this_round[idx] = extra_this_round.get(idx, 0.0) + inc

                # Materialize the maneuver on the strategy's time axis. Ordinary
                # node dwell must not be inserted between its timed actions.
                action_idx, _ = _resolve_occurrence(new_path, int(action_node), action_occ)
                if action_idx is not None:
                    occurrences = self._build_occ_list(new_path)
                    departures = self._agv_abs_leave_acc_occ.setdefault(agv_id, {})
                    starts = self._agv_wait_start_acc_occ.setdefault(agv_id, {})
                    prefix_occurrences = set(occurrences[:action_idx])
                    for ledger in (departures, starts):
                        for key in list(ledger):
                            if key not in prefix_occurrences:
                                del ledger[key]
                    for i in range(action_idx):
                        departures[occurrences[i]] = float(old.leave_times[i])

                    wait_idx = None
                    if wait_target_node is not None and ws is not None and we is not None:
                        wait_idx, _ = _resolve_occurrence(new_path, int(wait_target_node), wait_target_occ)
                    end_idx = action_idx
                    resume_node = _get(r, "resume_node", None)
                    if resume_node is not None:
                        resolved, _ = _resolve_occurrence(new_path, int(resume_node), _get(r, "resume_occurrence", None))
                        if resolved is not None:
                            end_idx = max(end_idx, resolved)
                    if wait_idx is not None:
                        end_idx = max(end_idx, wait_idx)
                        travel = sum(self.move_time(new_path[i], new_path[i + 1], old.speed)
                                     for i in range(action_idx, wait_idx))
                        maneuver_time = float(ws) - travel
                        starts[occurrences[wait_idx]] = float(ws)
                    else:
                        maneuver_time = float(effective_time)
                    for i in range(action_idx, end_idx + 1):
                        if i == wait_idx:
                            maneuver_time = float(we)
                        departures[occurrences[i]] = maneuver_time
                        if i < end_idx:
                            maneuver_time += self.move_time(new_path[i], new_path[i + 1], old.speed)

            # keep: 不注入等待，仅路径/速度沿旧值（这里保持不动）

            # 先把本轮新增注入累加到账本（occurrence级）
            self._accumulate_wait_by_occurrence(
                agv_id=agv_id,
                path=new_path,
                extra_by_index=extra_this_round
            )

            # 再将账本投影到当前路径 index，重建该AGV时间线
            extra_for_build = self._project_acc_wait_to_path_index(
                agv_id=agv_id,
                path=new_path
            )

            updates[agv_id] = {
                "path": list(new_path),
                "speed": old.speed,
                "node_stay_time": nst,
                "extra_stay_by_index": extra_for_build,
                "no_preoccupy_indices": no_preoccupy_this_round,
                "strategy_barrier_indices": strategy_barrier_this_round,
                "strategy_edge_indices": strategy_edges_this_round
            }

        if updates:
            self.batch_update(updates)

    def add_agv_timeline(
            self,
            agv_id: int,
            path: List[int],
            speed: float,
            node_stay_time: float,
            start_time: float = 0.0,
            extra_stay_by_index: Optional[Dict[int, float]] = None
    ):
        if agv_id in self.timelines:
            raise ValueError(f"AGV {agv_id} 已存在，不能重复添加")

        tl = self._build_single_timeline(
            agv_id=agv_id,
            path=path,
            speed=speed,
            node_stay_time=node_stay_time,
            extra_stay_by_index=extra_stay_by_index or {},
            start_time=start_time
        )
        self.timelines[agv_id] = tl
        self._add_timeline_to_global_index(tl)
