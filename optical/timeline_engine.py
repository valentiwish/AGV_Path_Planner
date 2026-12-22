from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import bisect
import numpy as np
from planner_core.timeline_engine import BaseTimelineEngine, TimeWindow, AGVTimeline, AGVStateAtTime, parse_replan_semantics, TERMINAL_OCCUPANCY_TIME


class TimelineEngine(BaseTimelineEngine):
    """Optical implementation with communication-specific behavior."""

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

    @staticmethod
    def overlap_duration(w1: TimeWindow, w2: TimeWindow) -> float:
        if not TimelineEngine.windows_overlap(w1, w2):
            return 0.0
        return min(w1.end, w2.end) - max(w1.start, w2.start)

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
