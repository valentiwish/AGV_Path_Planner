from __future__ import annotations

import math
import os
import time
import json
import traceback
from datetime import datetime
from uuid import uuid4
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from collections import deque
from planning.scope import independent_renewal
from planning.conflicts import ConflictDetail, ConflictType, released_source_for_forbidden_check
from planning.conversion import (InternalPlanningInput, InternalRealtimeInput, PlanningTimeContext,
                                 RMSInputError, split_wait_duration)
from planning.dispatch import execution_queues
from planning.replan import ReplanResult
from planning.timeline import AGVStateAtTime, TimelineEngine, parse_replan_semantics

REPLAN_TRACE_MAX_ITERATIONS = 20
REPLAN_TRACE_MAX_CONFLICTS = 50


EPS = 1e-9


@dataclass
class RealtimeVehicleState:
    """Offline simulation ground truth; never serialized as extra RMS fields."""

    agv_id: int
    robot_name: str
    path: List[int]
    nominal_speed: float
    actual_speed: float
    phase: str = "node"  # node / edge / finished
    path_index: int = 0
    edge_remaining_distance: float = 0.0
    node_stay_remaining: float = 0.0
    pending_wait_by_index: Dict[int, float] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.phase == "finished"


@dataclass
class RealtimeMonitorResult:
    snapshot_seq: int
    received_at: float
    decision: str
    needs_replan: bool
    realtime_states: Dict[int, Dict[str, Any]]
    conflicts: List[Dict[str, Any]]
    replan_results: List[Dict[str, Any]]
    baseline_paths: Dict[int, List[int]]
    execution_paths: Dict[int, List[int]]
    node_windows: Dict[int, Dict[int, List[Dict[str, Any]]]]
    edge_windows: Dict[int, Dict[str, List[Dict[str, Any]]]]
    diagnostics: List[str]
    payload: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _Observation:
    agv_id: int
    received_at: float
    kind: str
    path_index: int
    node: Optional[int] = None
    edge: Optional[Tuple[int, int]] = None
    remaining_distance: Optional[float] = None
    percentage: Optional[float] = None
    status_code: Optional[int] = None
    remaining_wait_time: Optional[float] = None


def _number(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


class RealtimeSpeedEstimator:
    """Estimate speed only from consecutive observable RMS 2.3.3 states."""

    def __init__(self, map_data: Dict[str, Any], nominal_speeds: Mapping[int, float]):
        self.map_data = map_data
        self.distance = np.asarray(map_data["distance"], dtype=float)
        self.nominal_speeds = {int(k): float(v) for k, v in nominal_speeds.items()}
        self.previous: Dict[int, _Observation] = {}
        self.last_valid_speed: Dict[int, float] = dict(self.nominal_speeds)
        self.cursor_by_agv: Dict[int, int] = {}

    @staticmethod
    def _status_code(status: Mapping[str, Any]) -> Optional[int]:
        current = status.get('current_task_status')
        if current is None:  # compatibility for internal/offline snapshots
            current = next(iter(reversed(status.get('task_status_list', []) or [])), {})
        value = current.get('status')
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @staticmethod
    def _find_edge(path: List[int], edge: Tuple[int, int], start: int) -> Optional[int]:
        u, v = map(int, edge)
        lo = max(0, min(int(start), max(0, len(path) - 2)))
        for i in range(lo, len(path) - 1):
            if int(path[i]) == u and int(path[i + 1]) == v:
                return i
        for i in range(0, lo):
            if int(path[i]) == u and int(path[i + 1]) == v:
                return i
        return None

    @staticmethod
    def _find_node(path: List[int], node: int, start: int) -> Optional[int]:
        lo = max(0, min(int(start), max(0, len(path) - 1)))
        for i in range(lo, len(path)):
            if int(path[i]) == int(node):
                return i
        for i in range(0, lo):
            if int(path[i]) == int(node):
                return i
        return None

    def _observation(
        self,
        agv_id: int,
        realtime_input: InternalRealtimeInput,
        received_at: float,
        execution_path: List[int],
    ) -> Optional[_Observation]:
        status = realtime_input.task_status_by_agv_id.get(int(agv_id), {})
        code = self._status_code(status)
        if code is None:
            return None
        source = status.get("source_node")
        target = status.get("target_node")
        previous_cursor = self.cursor_by_agv.get(int(agv_id), 0)

        if code == 2 and source is not None and target is not None and source != target:
            edge = (int(source), int(target))
            index = self._find_edge(execution_path, edge, previous_cursor)
            if index is None:
                return None
            distance = _number(status.get("distance"))
            if distance is None:
                pct = _number(status.get("percentage"))
                edge_length = float(realtime_input.map_data["distance"][edge[0], edge[1]])
                if pct is not None and math.isfinite(edge_length):
                    distance = edge_length * (100.0 - max(0.0, min(100.0, pct))) / 100.0
            self.cursor_by_agv[int(agv_id)] = int(index)
            return _Observation(
                agv_id=int(agv_id), received_at=float(received_at), kind="edge",
                path_index=int(index), edge=edge, remaining_distance=distance,
                percentage=_number(status.get("percentage")), status_code=code,
            )

        node = target if code == 4 and target is not None else (source if source is not None else target)
        runtime_path = realtime_input.runtime_paths_by_agv_id.get(int(agv_id), [])
        if node is None and runtime_path:
            node = runtime_path[0]
        if node is None:
            return None
        index = self._find_node(execution_path, int(node), previous_cursor)
        if index is None:
            return None
        self.cursor_by_agv[int(agv_id)] = int(index)
        return _Observation(
            agv_id=int(agv_id), received_at=float(received_at), kind="node",
            path_index=int(index), node=int(node), status_code=code,
            remaining_wait_time=_number(status.get('remaining_wait_time')),
        )

    def _distance_between(self, old: _Observation, new: _Observation, path: List[int]) -> Optional[float]:
        if new.path_index < old.path_index:
            return None

        if old.kind == "edge" and new.kind == "edge":
            if old.path_index == new.path_index and old.edge == new.edge:
                if old.remaining_distance is None or new.remaining_distance is None:
                    return None
                return max(0.0, float(old.remaining_distance) - float(new.remaining_distance))
            if old.remaining_distance is None or new.remaining_distance is None:
                return None
            travelled = float(old.remaining_distance)
            for i in range(old.path_index + 1, new.path_index):
                travelled += float(self.distance[int(path[i]), int(path[i + 1])])
            u, v = map(int, new.edge or (path[new.path_index], path[new.path_index + 1]))
            travelled += max(0.0, float(self.distance[u, v]) - float(new.remaining_distance))
            return travelled

        if old.kind == "node" and new.kind == "edge":
            travelled = 0.0
            for i in range(old.path_index, new.path_index):
                travelled += float(self.distance[int(path[i]), int(path[i + 1])])
            if new.remaining_distance is None or new.edge is None:
                return None
            u, v = map(int, new.edge)
            travelled += max(0.0, float(self.distance[u, v]) - float(new.remaining_distance))
            return travelled

        target_index = new.path_index
        travelled = 0.0
        if old.kind == "edge":
            if old.remaining_distance is None:
                return None
            travelled += float(old.remaining_distance)
            start_index = old.path_index + 1
        else:
            start_index = old.path_index
        for i in range(start_index, target_index):
            travelled += float(self.distance[int(path[i]), int(path[i + 1])])
        return travelled

    def update(
        self,
        realtime_input: InternalRealtimeInput,
        received_at: float,
        execution_paths_by_agv: Mapping[int, List[int]],
        node_dwell_by_agv_index: Optional[Mapping[int, Mapping[int, float]]] = None,
    ) -> Tuple[Dict[int, float], Dict[int, _Observation], List[str]]:
        speeds: Dict[int, float] = {}
        observations: Dict[int, _Observation] = {}
        diagnostics: List[str] = []

        for agv_id in sorted(realtime_input.map_data.get("rms_context", {}).get("robot_name_by_agv_id", {})):
            path = list(execution_paths_by_agv.get(int(agv_id), []) or [])
            nominal = max(EPS, float(self.nominal_speeds.get(int(agv_id), 1.0)))
            obs = self._observation(int(agv_id), realtime_input, received_at, path)
            if obs is None:
                speeds[int(agv_id)] = float(self.last_valid_speed.get(int(agv_id), nominal))
                diagnostics.append(f"AGV{agv_id}: 无法从本帧定位路径 occurrence，沿用上一有效速度")
                continue
            observations[int(agv_id)] = obs

            previous = self.previous.get(int(agv_id))
            estimate = None
            # A frame at a node may include only part of a wait. Its elapsed
            # stationary time cannot be recovered from the two positions.
            # Keep the last motion estimate until both endpoints are moving.
            if (previous is not None
                    and previous.kind == "edge" and obs.kind == "edge"
                    and previous.status_code == 2 and obs.status_code == 2):
                dt = float(received_at) - float(previous.received_at)
                if dt > EPS:
                    moved = self._distance_between(previous, obs, path)
                    if moved is not None and moved > EPS:
                        moving_dt = dt
                        # When observations cross nodes, remove waits already
                        # scheduled by the active/realtime execution plan.  The
                        # remaining quotient estimates motion speed rather than
                        # diluting it with known stationary time.
                        if obs.kind == "edge":
                            first_dwell = previous.path_index if previous.kind == "node" else previous.path_index + 1
                            last_dwell = obs.path_index
                            dwell_map = (node_dwell_by_agv_index or {}).get(int(agv_id), {})
                            known_dwell = sum(
                                max(0.0, float(dwell_map.get(i, 0.0)))
                                for i in range(first_dwell, last_dwell + 1)
                            )
                            moving_dt = max(EPS, dt - min(dt - EPS, known_dwell))
                        estimate = moved / moving_dt

            if estimate is None or not math.isfinite(estimate) or estimate <= EPS:
                estimate = float(self.last_valid_speed.get(int(agv_id), nominal))
                if previous is None:
                    diagnostics.append(f"AGV{agv_id}: 首帧使用主动规划速度 {estimate:.3f} m/s")
                else:
                    diagnostics.append(f"AGV{agv_id}: 本帧估速不足，沿用 {estimate:.3f} m/s")
            else:
                estimate = max(0.05 * nominal, min(5.0 * nominal, float(estimate)))
                self.last_valid_speed[int(agv_id)] = estimate

            speeds[int(agv_id)] = estimate
            self.previous[int(agv_id)] = obs

        return speeds, observations, diagnostics


class RealtimeMonitor:
    """Event-driven RMS snapshot -> calibration -> conflict -> replan request."""

    def __init__(
        self,
        map_data: Dict[str, Any],
        baseline_paths_by_agv: Mapping[int, List[int]],
        execution_paths_by_agv: Mapping[int, List[int]],
        agv_to_task: Mapping[int, int],
        robots_data: Optional[List[Dict[str, Any]]] = None,
        baseline_timeline: Optional[TimelineEngine] = None,
        node_stay_time: Optional[float] = None,
        safety_interval: float = 2.0,
        occupy_ahead: Optional[int] = None,
        execute_replan: bool = False,
        max_replan_attempts: int = 100,
        verbose: bool = True,
    ):
        self.source_map_data = map_data
        self.baseline_paths_by_agv = deepcopy({int(k): list(v) for k, v in baseline_paths_by_agv.items()})
        self.execution_paths_by_agv = deepcopy({int(k): list(v) for k, v in execution_paths_by_agv.items()})
        # A replan only replaces the paths of the confirmed robots.
        self._execution_node_keys = dict.fromkeys(self.execution_paths_by_agv, map_data["node_keys"])
        self._snapshot_node_names = map_data["node_names"]
        self.agv_to_task = {int(k): int(v) for k, v in agv_to_task.items()}
        self.task_priority_by_agv_id = {
            int(k): int(v) if int(v) in (1, 2, 3) else 1
            for k, v in (
                map_data.get("rms_context", {}).get("task_priority_by_agv_id", {}) or {}
            ).items()
        }
        self.baseline_timeline = baseline_timeline
        self.node_stay_time = float(self.planner.NODE_STAY_TIME if node_stay_time is None else node_stay_time)
        self.safety_interval = float(safety_interval)
        self.occupy_ahead = self.default_ahead if occupy_ahead is None else int(occupy_ahead)
        self.execute_replan = bool(execute_replan)
        self.max_replan_attempts = max(1, int(max_replan_attempts))
        self.verbose = bool(verbose)
        self.snapshot_seq = 0
        # The monitor consults only the last observation. Full traces go to disk.
        self.history = deque(maxlen=1)
        self.timeline_engine: Optional[TimelineEngine] = None
        self.nominal_speed_by_agv = {
            int(r["id"]): max(EPS, float(r.get("speed", 1.0) or 1.0))
            for r in (robots_data or []) if r.get("id") is not None
        }
        for agv_id in self.execution_paths_by_agv:
            self.nominal_speed_by_agv.setdefault(int(agv_id), 1.0)
        self.speed_estimator = RealtimeSpeedEstimator(map_data, self.nominal_speed_by_agv)
        source_context = map_data.get("rms_context", {}).get("planning_time_context")
        self.planning_time_context = deepcopy(source_context) if source_context is not None else PlanningTimeContext(
            plan_id=None,
            task_id=None,
            active_plan_origin_timestamp=0.0,
            active_plan_received_at=0.0,
        )
        if self.planning_time_context.active_plan_origin_timestamp is None:
            # Offline simulation shares TimelineEngine's relative t=0 origin.
            self.planning_time_context.active_plan_origin_timestamp = 0.0
            self.planning_time_context.active_plan_received_at = 0.0
        if baseline_timeline is not None:
            self.planning_time_context.record_original_timelines(
                baseline_timeline.timelines, map_data
            )
        self.scheduled_extra_stay_by_agv_index: Dict[int, Dict[int, float]] = {}
        self.scheduled_no_preoccupy_by_agv: Dict[int, set] = {}
        self.scheduled_barriers_by_agv: Dict[int, set] = {}
        self.scheduled_strategy_edges_by_agv: Dict[int, set] = {}
        for agv_id, path in self.baseline_paths_by_agv.items():
            tl = baseline_timeline.timelines.get(int(agv_id)) if baseline_timeline else None
            extras: Dict[int, float] = {}
            if tl is not None:
                for i in range(min(len(path), len(tl.arrival_times), len(tl.leave_times))):
                    extra = max(0.0, float(tl.leave_times[i]) - float(tl.arrival_times[i]) - self.node_stay_time)
                    if extra > EPS:
                        extras[int(i)] = extra
            self.scheduled_extra_stay_by_agv_index[int(agv_id)] = extras
            self.scheduled_no_preoccupy_by_agv[int(agv_id)] = set(getattr(tl, "no_preoccupy_indices", set()) or set()) if tl else set()
            self.scheduled_barriers_by_agv[int(agv_id)] = set(getattr(tl, "strategy_barrier_indices", set()) or set()) if tl else set()
            self.scheduled_strategy_edges_by_agv[int(agv_id)] = set(getattr(tl, "strategy_edge_indices", set()) or set()) if tl else set()

    @staticmethod
    def _window_dict(window: Any) -> Dict[str, Any]:
        return {
            "start": float(window.start), "end": float(window.end),
            "path_index": window.path_index, "occurrence": window.occurrence,
        }

    def _changed_nav_result_agv_ids(self, agv_infos, timeline: TimelineEngine) -> set[int]:
        """Return AGVs whose final adjustable path/waits differ from RMS nav work."""
        changed: set[int] = set()
        wait_epsilon = 1e-6
        for info in agv_infos:
            agv_id = int(info['id'])
            profile = info.get('rms_execution_profile') or {}
            current_path = [int(node) for node in (profile.get('path') or info.get('path') or [])]
            if not current_path or agv_id not in timeline.timelines:
                continue
            boundary = max(0, min(int(profile.get('boundary', 0) or 0), len(current_path) - 1))
            planned = timeline.timelines[agv_id]
            final_path = [int(node) for node in planned.path]
            if len(final_path) <= boundary:
                changed.add(agv_id)
                continue

            current_suffix = current_path[boundary:]
            final_suffix = final_path[boundary:]
            if current_suffix != final_suffix:
                changed.add(agv_id)
                continue

            current_waits = profile.get('waits', {}) or {}
            fixed_waits = profile.get('fixed_waits', {}) or {}
            for index in range(boundary, len(current_path)):
                current_wait = max(
                    0.0,
                    float(current_waits.get(index, 0.0))
                    - float(fixed_waits.get(index, 0.0)),
                )
                final_wait = max(
                    0.0,
                    float(planned.leave_times[index])
                    - float(planned.arrival_times[index])
                    - float(fixed_waits.get(index, self.node_stay_time)),
                )
                if abs(current_wait - final_wait) > wait_epsilon:
                    changed.add(agv_id)
                    break
        return changed

    def _capture_replan_commit_state(self) -> Dict[str, Any]:
        """Save execution state for rollback if formal planning fails."""
        return {
            "execution_paths_by_agv": deepcopy(self.execution_paths_by_agv),
            "_execution_node_keys": self._execution_node_keys.copy(),
            "scheduled_extra_stay_by_agv_index": deepcopy(
                self.scheduled_extra_stay_by_agv_index
            ),
            "scheduled_no_preoccupy_by_agv": deepcopy(
                self.scheduled_no_preoccupy_by_agv
            ),
            "scheduled_barriers_by_agv": deepcopy(self.scheduled_barriers_by_agv),
            "scheduled_strategy_edges_by_agv": deepcopy(
                self.scheduled_strategy_edges_by_agv
            ),
        }

    def _restore_replan_commit_state(self, state: Mapping[str, Any]) -> None:
        """Restore execution state after a failed planning transaction."""
        for name, value in state.items():
            setattr(self, name, deepcopy(value))

    def _export_windows(self, timeline: TimelineEngine):
        node_windows: Dict[int, Dict[int, List[Dict[str, Any]]]] = {}
        edge_windows: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        for agv_id in sorted(timeline.timelines):
            node_windows[int(agv_id)] = {
                int(node): [self._window_dict(w) for w in windows]
                for node, windows in timeline.get_agv_node_windows(int(agv_id)).items()
            }
            edge_windows[int(agv_id)] = {
                str(edge): [self._window_dict(w) for w in windows]
                for edge, windows in timeline.get_agv_edge_windows(int(agv_id)).items()
            }
        return node_windows, edge_windows

    @staticmethod
    def _planned_state(timeline: Optional[TimelineEngine], agv_id: int, received_at: float) -> Optional[AGVStateAtTime]:
        if timeline is None:
            return None
        return timeline.locate_agv_at_time(int(agv_id), float(received_at))

    def _state_record(
        self,
        realtime_input: InternalRealtimeInput,
        agv_id: int,
        speed: float,
        observation: Optional[_Observation],
        received_at: float,
    ) -> Dict[str, Any]:
        status = realtime_input.task_status_by_agv_id.get(int(agv_id), {})
        path = realtime_input.runtime_paths_by_agv_id.get(int(agv_id), [])
        planned = self._planned_state(self.baseline_timeline, int(agv_id), received_at)
        record = {
            "estimated_speed": float(speed),
            "runtime_remaining_path": list(path),
            "execution_path_index": int(observation.path_index) if observation else int(self.speed_estimator.cursor_by_agv.get(int(agv_id), 0)),
            "source_node": status.get("source_node"),
            "target_node": status.get("target_node"),
            "distance": _number(status.get("distance")),
            "percentage": _number(status.get("percentage")),
            "position_type": observation.kind if observation else "unknown",
            "current_node": observation.node if observation else None,
            "current_edge": observation.edge if observation else None,
            "planned_position_type": getattr(planned, "current_position_type", None),
            "planned_node": getattr(planned, "current_node", None),
            "planned_edge": getattr(planned, "current_edge", None),
            "planned_edge_progress": getattr(planned, "edge_progress", None),
        }
        return record

    def _matches_baseline_position(
        self,
        agv_id: int,
        observation: Optional[_Observation],
        realtime_input: InternalRealtimeInput,
        received_at: float,
    ) -> bool:
        if observation is None or self.baseline_timeline is None:
            return False
        planned = self.baseline_timeline.locate_agv_at_time(int(agv_id), float(received_at))
        if observation.kind == "node":
            if planned.current_position_type == "node":
                return planned.current_node is not None and observation.node is not None and int(planned.current_node) == int(observation.node)
            if planned.current_position_type == "edge" and planned.current_edge and observation.node is not None:
                # A discrete snapshot can land just after the simulator crosses
                # an edge while the continuous baseline is still within its
                # final numerical sliver.  Treat the last 5% as the same
                # physical boundary instead of inferring an artificial slowdown.
                return (
                    int(planned.current_edge[1]) == int(observation.node)
                    and float(planned.edge_progress or 0.0) >= 0.95
                )
            return False
        if planned.current_position_type == "node" and planned.current_node is not None and observation.edge:
            pct = _number(realtime_input.task_status_by_agv_id.get(int(agv_id), {}).get("percentage"))
            return pct is not None and (
                (int(planned.current_node) == int(observation.edge[0]) and pct <= 5.0)
                or (int(planned.current_node) == int(observation.edge[1]) and pct >= 95.0)
            )
        if planned.current_position_type != "edge" or not planned.current_edge or observation.edge != tuple(planned.current_edge):
            return False
        pct = _number(realtime_input.task_status_by_agv_id.get(int(agv_id), {}).get("percentage"))
        planned_pct = 100.0 * float(planned.edge_progress or 0.0)
        return pct is not None and abs(float(pct) - planned_pct) <= 3.0

    def _seed_execution_constraints(
        self,
        timeline: TimelineEngine,
        agv_infos: List[Dict[str, Any]],
        observations: Mapping[int, _Observation],
    ) -> None:
        """Project baseline/latest occurrence constraints onto each remaining path."""
        for info in agv_infos:
            agv_id = int(info["id"])
            path = list(info.get("path", []) or [])
            if info.get('rms_execution_profile') is not None:
                # Wire waits are decoded by the shared snapshot timeline builder.
                # Do not add stale baseline dwell on top of current remaining wait.
                continue
            cursor = int(observations.get(agv_id).path_index) if observations.get(agv_id) else int(self.speed_estimator.cursor_by_agv.get(agv_id, 0))
            execution_start_index = int(info.get("execution_start_index", cursor))
            occurrence_path = timeline._build_occ_list(path)
            for relative_index, occurrence_key in enumerate(occurrence_path):
                absolute_index = execution_start_index + relative_index
                extra = float(self.scheduled_extra_stay_by_agv_index.get(agv_id, {}).get(absolute_index, 0.0))
                observation = observations.get(agv_id)
                if relative_index == 0 and observation is not None and observation.kind == "node" and self.baseline_timeline is not None:
                    baseline_tl = self.baseline_timeline.timelines.get(agv_id)
                    start_time = float(info.get("release_time", info.get("start_time", 0.0)))
                    if (
                        baseline_tl is not None
                        and 0 <= absolute_index < len(baseline_tl.leave_times)
                        and int(baseline_tl.path[absolute_index]) == int(path[0])
                    ):
                        remaining_stay = max(0.0, float(baseline_tl.leave_times[absolute_index]) - start_time)
                        extra = max(0.0, remaining_stay - self.node_stay_time)
                if relative_index == 0 and observation is not None and observation.remaining_wait_time is not None:
                    extra = max(0.0, observation.remaining_wait_time - self.node_stay_time)
                if extra > EPS:
                    timeline._agv_extra_stay_acc_occ[agv_id][occurrence_key] = extra
            info["no_preoccupy_indices"] = {
                i - execution_start_index for i in self.scheduled_no_preoccupy_by_agv.get(agv_id, set())
                if execution_start_index <= i < execution_start_index + len(path)
            }
            info["strategy_barrier_indices"] = {
                i - execution_start_index for i in self.scheduled_barriers_by_agv.get(agv_id, set())
                if execution_start_index <= i < execution_start_index + len(path)
            }
            info["strategy_edge_indices"] = {
                i - execution_start_index for i in self.scheduled_strategy_edges_by_agv.get(agv_id, set())
                if execution_start_index <= i < execution_start_index + max(0, len(path) - 1)
            }


    def _serialize_conflict(self, conflict: ConflictDetail, node_names: List[str]) -> Dict[str, Any]:
        # Conflict windows belong to the completed iteration and are never
        # edited by the report. Only the display name is added here.
        info = dict(conflict.time_info or {})
        node = info.get("node_index")
        if node is not None and 0 <= int(node) < len(node_names):
            info["node_name"] = node_names[int(node)]
        w1, w2 = info.get("agv1_window"), info.get("agv2_window")
        evidence = None
        if isinstance(w1, (list, tuple)) and len(w1) == 2 and isinstance(w2, (list, tuple)) and len(w2) == 2:
            overlap_start = max(float(w1[0]), float(w2[0]))
            overlap_end = min(float(w1[1]), float(w2[1]))
            evidence = {
                "agv1_window": [float(w1[0]), float(w1[1])],
                "agv2_window": [float(w2[0]), float(w2[1])],
                "overlap": [overlap_start, overlap_end],
                "duration": max(0.0, overlap_end - overlap_start),
            }
        return {
            "conflict_id": str(conflict.conflict_id),
            "type": conflict.type.value,
            "agv_ids": [int(x) for x in conflict.agv_ids],
            "location": str(conflict.location),
            "severity": int(conflict.severity),
            "description": str(conflict.description),
            "time_info": info,
            "window_evidence": evidence,
        }

    @staticmethod
    def _successful_motion_result(result: Any) -> bool:
        strategy, _status, is_success, _is_failed = parse_replan_semantics(result)
        return bool(is_success and strategy in ("wait", "reroute"))

    @staticmethod
    def _occurrence_index(path: List[int], node: Any, occurrence: Any) -> Optional[int]:
        if node is None:
            return None
        wanted = int(occurrence) if occurrence is not None else None
        seen = 0
        candidates: List[int] = []
        for index, value in enumerate(path):
            if int(value) != int(node):
                continue
            seen += 1
            candidates.append(index)
            if wanted is not None and seen == wanted:
                return index
        return candidates[0] if wanted is None and len(candidates) == 1 else None

    def _serialize_replan_result(
        self,
        raw: Any,
        execution_start_index: int,
        suffix_path: List[int],
    ) -> Dict[str, Any]:
        if isinstance(raw, ReplanResult):
            data = {key: getattr(raw, key) for key in raw.__dataclass_fields__}
            data['source_conflict_agv_ids'] = list(raw.source_conflict_agv_ids)
        else:
            data = dict(raw)
        data["agv_id"] = int(data["agv_id"])
        data["new_path"] = [int(x) for x in (data.get("new_path") or [])]
        data["execution_start_index"] = int(execution_start_index)
        action_relative_index = self._occurrence_index(
            suffix_path,
            data.get("action_node"),
            data.get("action_occurrence"),
        )
        if action_relative_index is not None:
            data["action_path_index"] = int(execution_start_index + action_relative_index)
        return data

    def _execution_path_on_map(self, agv_id: int, map_data: Dict[str, Any]) -> List[int]:
        """Translate node IDs without changing occurrences or the execution cursor."""
        path = self.execution_paths_by_agv.get(agv_id, [])
        if not path:
            return []
        keys = self._execution_node_keys[agv_id]
        if keys == map_data["node_keys"]:
            return list(path)
        # Only native (group, station) keys identify a node. Lift aliases do not.
        native = map_data["station_topology"].native
        try:
            return [native[keys[node]] for node in path]
        except KeyError as exc:
            raise RMSInputError(f"AGV{agv_id}: execution station missing from snapshot: {exc}") from exc

    def _commit_replanned_timelines(
        self,
        timeline: TimelineEngine,
        execution_start_by_agv: Mapping[int, int],
        agv_ids=None,
    ) -> None:
        """Commit only the adjustable suffix; executed and two-lock prefix stay intact."""
        for agv_id in (timeline.timelines if agv_ids is None else agv_ids):
            suffix_timeline = timeline.timelines[agv_id]
            agv_id = int(agv_id)
            start = int(execution_start_by_agv.get(agv_id, 0))
            old_full = self._execution_path_on_map(agv_id, timeline.map_data)
            suffix = list(suffix_timeline.path)
            if not old_full or not suffix or not (0 <= start < len(old_full)):
                continue
            if int(old_full[start]) != int(suffix[0]):
                # TimelineEngine may return the future path from a later
                # action occurrence. Preserve every node from the second lock
                # through that occurrence and replace only what follows it.
                candidates = [
                    index for index in range(start, len(old_full))
                    if int(old_full[index]) == int(suffix[0])
                ]
                if not candidates:
                    raise ValueError(
                        f"AGV{agv_id} realtime replan anchor mismatch: "
                        f"execution[{start}]={old_full[start]} vs suffix[0]={suffix[0]}"
                    )
                start = int(candidates[0])
            combined = old_full[:start] + suffix
            prefix_run_start = start
            while (
                prefix_run_start > 0
                and int(combined[prefix_run_start - 1]) == int(combined[start])
            ):
                prefix_run_start -= 1
            run_end = start + 1
            while run_end < len(combined) and int(combined[run_end]) == int(combined[start]):
                run_end += 1

            removed_count = 0
            if 1 < run_end - prefix_run_start < 4:
                removed_count = run_end - prefix_run_start - 1
                combined = combined[:prefix_run_start + 1] + combined[run_end:]
            self.execution_paths_by_agv[agv_id] = combined
            self._execution_node_keys[agv_id] = timeline.map_data["node_keys"]

            def committed_index(relative_index: int) -> int:
                absolute_index = start + int(relative_index)
                if removed_count <= 0:
                    return absolute_index
                if absolute_index < run_end:
                    return prefix_run_start
                return absolute_index - removed_count

            extras = self.scheduled_extra_stay_by_agv_index.setdefault(agv_id, {})
            for index in tuple(extras):
                if int(index) >= start:
                    extras.pop(index, None)
            for rel_index in range(min(len(suffix), len(suffix_timeline.arrival_times), len(suffix_timeline.leave_times))):
                execution = timeline.rms_execution_profiles.get(agv_id, {})
                fixed_waits = execution.get('fixed_waits', {})
                base_dwell = fixed_waits.get(rel_index, self.node_stay_time)
                extra = max(
                    0.0,
                    float(suffix_timeline.leave_times[rel_index])
                    - float(suffix_timeline.arrival_times[rel_index])
                    - base_dwell,
                )
                absolute_index = committed_index(rel_index)
                if extra > EPS:
                    extras[absolute_index] = max(float(extras.get(absolute_index, 0.0)), extra)
            self.scheduled_no_preoccupy_by_agv[agv_id] = {
                committed_index(i) for i in (getattr(suffix_timeline, "no_preoccupy_indices", set()) or set())
            }
            self.scheduled_barriers_by_agv[agv_id] = {
                committed_index(i) for i in (getattr(suffix_timeline, "strategy_barrier_indices", set()) or set())
            }
            self.scheduled_strategy_edges_by_agv[agv_id] = {
                committed_index(i) for i in (getattr(suffix_timeline, "strategy_edge_indices", set()) or set())
            }

    def _run_complete_planning(self, realtime_input, agv_infos,
                               execution_start_by_agv, diagnostics, iteration_trace,
                               planning_agv_ids=None, check_fixed_queue_order=False, reuse_routes=False):
        """Run the active solver on this snapshot's remaining tasks, without HTTP."""
        import contextlib
        import io

        # Share this frame's read-only topology, masks and reported facts.
        # Each trial owns its overrides, resource waits and timeline. Local
        # reroutes copy the relevant mask before excluding any edge or node.
        frame = realtime_input.map_data['rms_context']
        context = dict(frame, active_execution_prefixes={}, planning_time_context=None,
                       realtime_replan=True, reuse_routes=reuse_routes,
                       check_fixed_queue_order=check_fixed_queue_order,
                       elevator_state_by_agv_id=dict(realtime_input.elevator_state_by_agv_id),
                       deferred_resource_waits=deepcopy(frame.get('deferred_resource_waits', [])))
        map_data = dict(realtime_input.map_data, rms_context=context)
        robots_by_id = {int(r['id']): r for r in realtime_input.robots_data}
        tasks_by_id = {int(t['id']): t for t in realtime_input.tasks_data}
        robots, tasks, fixed_infos = [], [], []
        available_ids = {int(info['id']) for info in agv_infos}
        replaceable = available_ids.intersection(context['nav_callback_ranges'])
        planning_ids = replaceable if planning_agv_ids is None else set(planning_agv_ids)
        if not planning_ids or not planning_ids <= replaceable:
            raise RMSInputError('no adjustable queue for the requested realtime scope')
        for info in agv_infos:
            agv = int(info['id'])
            if agv not in planning_ids:
                fixed_infos.append(deepcopy(info))
                continue
            robot = dict(robots_by_id[agv])
            task = dict(tasks_by_id[int(robot['current_task_id'])])
            execution = deepcopy(info['rms_execution_profile'])
            boundary = int(execution['boundary'])
            # A stationary optical vehicle can still have the same blocked
            # queue head several reports later. A new suffix cannot start in
            # the past. Keep lock_starts, issued steps and fixed waits intact.
            if not boundary and not execution['current_move'] and execution.get('observed_at') is not None:
                execution['origin'] = max(execution['origin'], execution['observed_at'])
            prefix = list(execution['path'][:boundary + 1])
            robot['speed'] = float(info['speed'])
            robot['current_site'] = prefix[-1]
            task.update(start=prefix[-1], release_time=float(execution['origin']),
                        priority=self.task_priority_by_agv_id.get(agv, 1),
                        rms_execution_profile=execution)
            context['active_execution_prefixes'][agv] = prefix
            robots.append(robot)
            tasks.append(task)
        internal = InternalPlanningInput(robots, tasks, map_data)
        diagnostics.append('complete planning: A* from each issued boundary, then full timeline/conflict iterations')
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.planner.main(max_iters=self.max_replan_attempts,
                           enable_output=False,
                           internal_planning_input=internal,
                            node_stay_time=self.node_stay_time, planning_source='realtime',
                            fixed_agv_infos=fixed_infos)
        expected = available_ids
        if result is None or set(result['timeline_engine'].timelines) != expected:
            raise RMSInputError('complete realtime planning did not produce every remaining task')
        if result['final_conflicts'] and not reuse_routes:
            diagnostics.append('new routes unresolved; retry current queues with identical boundaries')
            return self._run_complete_planning(
                realtime_input, agv_infos, execution_start_by_agv, diagnostics, iteration_trace,
                planning_agv_ids=planning_ids, check_fixed_queue_order=check_fixed_queue_order,
                reuse_routes=True)
        timeline = result['timeline_engine']
        self._calculated_resource_waits = deepcopy(result['map_data']['rms_context'].get('deferred_resource_waits', []))
        names = list(map_data.get('node_names', []))
        for agv, task_id in result['agv_to_task'].items():
            initial = result['path_results'][task_id]['initial_path']
            diagnostics.append(f'complete planning AGV{agv}: initial path=' + ' -> '.join(names[n] for n in initial))
        rows = result['iteration_logs']
        for index, row in enumerate(rows):
            if not row['conflict_count']:
                continue
            if row.get('failure_reason'):
                diagnostics.append(f"complete planning iteration {row['iter']} failed: {row['failure_reason']}")
            iteration_trace.append({
                'phase': 'FULL_PLANNING', 'attempt': row['iter'],
                'conflict_count': row['conflict_count'],
                'conflicts': [self._serialize_conflict(c, names) for c in row['conflicts']],
                'replan_results': [self._serialize_replan_result(
                    r, execution_start_by_agv.get(int(r.agv_id), 0),
                    list(r.new_path or [])) for r in row['replan_results']],
                'remaining_conflict_count': rows[index + 1]['conflict_count'] if index + 1 < len(rows) else len(result['final_conflicts']),
            })
        # Preserve failed solver iterations too; otherwise a 40-round failure
        # is incorrectly logged as a frame with no replanning iterations.
        if result['final_conflicts']:
            raise RMSInputError('complete realtime planning still has unresolved conflicts')
        plans = []
        for agv in sorted(planning_ids):
            tl = timeline.timelines[agv]
            plans.append(ReplanResult(
                agv_id=int(agv), priority='low', strategy='reroute', status='success',
                new_path=list(tl.path), reason='complete realtime planning: fresh initial path and conflict resolution'))
        return timeline, plans, sum(bool(row['conflict_count']) for row in rows)


    def _log_snapshot_summary(
        self,
        result: RealtimeMonitorResult,
        initial_suffix_by_agv: Optional[Mapping[int, List[int]]] = None,
        initial_runtime_paths: Optional[Mapping[int, List[int]]] = None,
    ) -> None:
        """Persist the operational replan summary and mirror it to the console."""
        self._log_replan_detail(result, initial_suffix_by_agv, initial_runtime_paths)
        conflict_agvs = sorted({
            int(agv_id)
            for conflict in result.conflicts
            for agv_id in conflict.get("agv_ids", [])
        })
        changed_agvs = sorted({
            int(agv_id)
            for agv_id in result.metadata.get("planning_agv_ids", [])
        })
        if not changed_agvs:
            changed_agvs = sorted({
                int(item["agv_id"])
                for item in result.replan_results
                if item.get("agv_id") is not None
                and str(item.get("status", "")).lower() == "success"
                and str(item.get("strategy", "")).lower() in ("wait", "reroute")
            })

        self.planner.algorithm_log(
            f"[REALTIME #{result.snapshot_seq}] 冲突涉及AGV: {conflict_agvs}"
        )
        self.planner.algorithm_log(
            f"[REALTIME #{result.snapshot_seq}] 实际重规划AGV: {changed_agvs}"
        )

        for conflict in result.conflicts:
            evidence = conflict.get("window_evidence") or {}
            self.planner.algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 冲突类型={conflict.get('type')} "
                f"位置={conflict.get('location')} AGV={conflict.get('agv_ids', [])}"
            )
            if evidence:
                self.planner.algorithm_log(
                    f"[REALTIME #{result.snapshot_seq}] "
                    f"时间窗1={evidence.get('agv1_window')} "
                    f"时间窗2={evidence.get('agv2_window')} "
                    f"重叠时间窗={evidence.get('overlap')} "
                    f"持续时间={float(evidence.get('duration', 0.0)):.3f}s"
                )

        if result.decision == "REPLAN_SUCCESS":
            self.planner.algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 重规划成功: decision={result.decision}"
            )
        elif result.decision in ("REPLAN_FAILED", "ERROR"):
            self.planner.algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 重规划失败: decision={result.decision}",
                level=40,
            )
        else:
            self.planner.algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 无需执行重规划: decision={result.decision}"
            )
        for item in result.replan_results:
            agv_id = item.get("agv_id")
            self.planner.algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] AGV{agv_id} "
                f"重规划路径: {item.get('new_path', [])} "
                f"strategy={item.get('strategy')} status={item.get('status')}"
            )
        for agv_id in changed_agvs:
            self.planner.algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] AGV{agv_id} "
                f"最终路径: {result.execution_paths.get(int(agv_id), [])}"
            )

    @staticmethod
    def _replan_stamp() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    def _detail_robot_names(self) -> Dict[int, str]:
        for candidate in (
            getattr(self, "source_map_data", None),
            getattr(getattr(self, "timeline_engine", None), "map_data", None),
        ):
            if isinstance(candidate, dict):
                mapping = (candidate.get("rms_context") or {}).get("robot_name_by_agv_id")
                if mapping:
                    try:
                        return {int(key): str(value) for key, value in mapping.items()}
                    except (TypeError, ValueError):
                        continue
        return {}

    @staticmethod
    def _node_label(value: Any, node_names: List[str]) -> str:
        try:
            index = int(value)
        except (TypeError, ValueError):
            return str(value)
        if 0 <= index < len(node_names):
            return f"{index}({node_names[index]})"
        return str(index)

    def _node_label_value(self, value: Any, node_names: List[str]) -> Any:
        if isinstance(value, (list, tuple)):
            return [self._node_label(item, node_names) for item in value]
        return self._node_label(value, node_names)

    def _detail_path(self, path: Any, node_names: List[str]) -> str:
        values: List[str] = []
        for node in (path or []):
            try:
                index = int(node)
            except (TypeError, ValueError):
                values.append(str(node))
                continue
            values.append(node_names[index] if 0 <= index < len(node_names) else str(index))
        return " -> ".join(values) if values else "-"

    def _log_replan_detail(
        self,
        result: RealtimeMonitorResult,
        initial_suffix_by_agv: Optional[Mapping[int, List[int]]] = None,
        initial_runtime_paths: Optional[Mapping[int, List[int]]] = None,
    ) -> None:
        """Write one detailed replan block to the dedicated replan log file.

        Only emitted when the algorithm actually triggered (or failed) a replan,
        so quiet KEEP frames never touch this log.
        """
        metadata = result.metadata or {}
        try:
            attempts = int(metadata.get("replan_attempts") or 0)
        except (TypeError, ValueError):
            attempts = 0
        if not (
            result.conflicts
            or result.replan_results
            or metadata.get("planning_agv_ids")
            or attempts > 0
            or result.decision in ("REPLAN", "REPLAN_SUCCESS", "REPLAN_FAILED", "ERROR")
        ):
            return
        try:
            block = self._render_replan_detail(
                result, metadata, initial_suffix_by_agv, initial_runtime_paths, attempts
            )
        except Exception as exc:  # detail logging must never disturb processing
            block = (
                "=" * 80 + "\n"
                "[实时重规划] 详情渲染失败\n"
                "=" * 80 + "\n"
                f"快照序号: #{result.snapshot_seq}\n"
                f"渲染错误: {type(exc).__name__}: {exc}"
            )
        self.replan_log.replan_realtime_log(block)

    @staticmethod
    def _detail_conflict_start(conflict: Mapping[str, Any]) -> Optional[float]:
        info = conflict.get("time_info")
        info = info if isinstance(info, dict) else {}
        try:
            return float(info.get("conflict_start"))
        except (TypeError, ValueError):
            return None

    def _detail_conflict_window_text(self, conflict: Mapping[str, Any]) -> str:
        evidence = conflict.get("window_evidence") or {}
        window_1 = evidence.get("agv1_window")
        window_2 = evidence.get("agv2_window")
        if not (
            isinstance(window_1, (list, tuple)) and len(window_1) == 2
            and isinstance(window_2, (list, tuple)) and len(window_2) == 2
        ):
            return ""
        start_1, end_1 = float(window_1[0]), float(window_1[1])
        start_2, end_2 = float(window_2[0]), float(window_2[1])
        overlap = evidence.get("overlap")
        if not (isinstance(overlap, (list, tuple)) and len(overlap) == 2):
            overlap = [max(start_1, start_2), min(end_1, end_2)]
        try:
            duration_value = float(evidence.get("duration"))
        except (TypeError, ValueError):
            duration_value = max(0.0, float(overlap[1]) - float(overlap[0]))
        return (
            f"时间窗: AGV1=[{start_1:.2f}, {end_1:.2f}]"
            f"  AGV2=[{start_2:.2f}, {end_2:.2f}]"
            f"  重叠=[{float(overlap[0]):.2f}, {float(overlap[1]):.2f}]"
            f"  持续={duration_value:.3f}s"
        )

    def _detail_conflict_nodes_text(
        self, conflict: Mapping[str, Any], node_names: List[str]
    ) -> str:
        info = conflict.get("time_info")
        info = info if isinstance(info, dict) else {}
        node_facts: Dict[str, Any] = {}
        for key in ("node_index", "enter_node", "exit_node", "forbidden_edge"):
            if info.get(key) is not None:
                node_facts[key] = self._node_label_value(info[key], node_names)
        if info.get("node_name") is not None:
            node_facts["node_name"] = info.get("node_name")
        return json.dumps(node_facts, ensure_ascii=False) if node_facts else ""

    def _detail_conflict_lines(
        self,
        conflict: Mapping[str, Any],
        index: int,
        node_names: List[str],
    ) -> List[str]:
        """与主动侧重规划日志同字段顺序的冲突明细块。"""
        info = conflict.get("time_info")
        info = info if isinstance(info, dict) else {}
        agv_ids = [int(value) for value in (conflict.get("agv_ids") or [])]
        lines = [
            f"[冲突 #{index}]",
            f"  冲突类型: {conflict.get('type')}",
            f"  涉及AGV: {agv_ids}",
            f"  冲突位置: {conflict.get('location')}",
        ]
        if conflict.get("description"):
            lines.append(f"  冲突描述: {conflict.get('description')}")
        start_time = self._detail_conflict_start(conflict)
        if start_time is not None:
            lines.append(f"  冲突时刻: {start_time:.2f}s")
        window_text = self._detail_conflict_window_text(conflict)
        if window_text:
            lines.append(f"  {window_text}")
        nodes_text = self._detail_conflict_nodes_text(conflict, node_names)
        if nodes_text:
            lines.append(f"  冲突节点: {nodes_text}")
        path_facts = {
            key: info[key]
            for key in ("edge_path_index", "forbidden_segment")
            if info.get(key) is not None
        }
        if path_facts:
            lines.append(f"  路径下标: {json.dumps(path_facts, ensure_ascii=False)}")
        return lines

    def _detail_conflict_summary_line(
        self,
        conflict: Mapping[str, Any],
        index: int,
        node_names: List[str],
    ) -> str:
        """迭代内冲突：字段名/顺序与冲突明细块一致，压成一行。"""
        agv_ids = [int(value) for value in (conflict.get("agv_ids") or [])]
        parts = [
            f"[冲突 #{index}]",
            f"冲突类型: {conflict.get('type')}",
            f"涉及AGV: {agv_ids}",
            f"冲突位置: {conflict.get('location')}",
        ]
        start_time = self._detail_conflict_start(conflict)
        if start_time is not None:
            parts.append(f"冲突时刻: {start_time:.2f}s")
        window_text = self._detail_conflict_window_text(conflict)
        if window_text:
            parts.append(window_text)
        nodes_text = self._detail_conflict_nodes_text(conflict, node_names)
        if nodes_text:
            parts.append(f"冲突节点: {nodes_text}")
        return "  ".join(parts)

    def _render_replan_detail(
        self,
        result: RealtimeMonitorResult,
        metadata: Mapping[str, Any],
        initial_suffix_by_agv: Optional[Mapping[int, List[int]]],
        initial_runtime_paths: Optional[Mapping[int, List[int]]],
        attempts: int,
    ) -> str:
        node_names = self._snapshot_node_names
        robot_names = self._detail_robot_names()
        conflict_agvs = sorted({
            int(agv_id)
            for conflict in result.conflicts
            for agv_id in (conflict.get("agv_ids") or [])
        })
        replanned_agvs = sorted({
            int(agv_id) for agv_id in (metadata.get("planning_agv_ids") or [])
        })
        involved = sorted(set(conflict_agvs) | set(replanned_agvs))
        trigger_count = (str(len(result.conflicts)) if metadata.get("trigger_detection_performed", True)
                         else "未检测（ACK后直接正式重规划）")

        lines: List[str] = [
            "=" * 80,
            "实时重规划过程（算法侧，完整迭代）",
            "=" * 80,
            f"时间: {self._replan_stamp()}    快照序号: #{result.snapshot_seq}"
            f"    接收时刻: {float(result.received_at):.3f}s",
            f"决策: {result.decision}    需要重规划: {result.needs_replan}",
            f"触发冲突数: {trigger_count}    重规划结果数: {len(result.replan_results)}"
            f"    迭代次数: {attempts}",
            f"规划车辆: {replanned_agvs}"
            f"    2.3.5 HTTP: {metadata.get('replan_callback_http')}",
            f"错误位置: {metadata.get('error_location')}",
            "=" * 80,
            "",
            "每轮迭代作用域与冲突明细",
            "-" * 80,
            "[触发冲突]",
            f"  冲突涉及AGV: {conflict_agvs}",
            f"  本轮实际重规划AGV: {replanned_agvs}",
            f"  冲突数: {trigger_count}",
        ]

        for index, conflict in enumerate(result.conflicts, start=1):
            lines.extend(self._detail_conflict_lines(conflict, index, node_names))

        iterations = metadata.get("replan_iterations") or []
        if not iterations:
            lines.append("[ITER 1]")
            lines.append("  说明: 本帧未产生迭代重规划")
        for index, item in enumerate(iterations, start=1):
            item_conflicts = item.get("conflicts") or []
            item_results = item.get("replan_results") or []
            item_conflict_agvs = sorted({
                int(agv_id)
                for conflict in item_conflicts
                for agv_id in (conflict.get("agv_ids") or [])
            })
            item_replanned_agvs = sorted({
                int(result_item.get("agv_id"))
                for result_item in item_results
                if result_item.get("agv_id") is not None
            })
            lines.append(f"[ITER {index}]")
            lines.append(f"  阶段: {item.get('phase')}")
            lines.append(f"  冲突涉及AGV: {item_conflict_agvs}")
            lines.append(f"  本轮实际重规划AGV: {item_replanned_agvs}")
            lines.append(f"  冲突数: {item.get('conflict_count')}")
            lines.append(f"  本轮后剩余冲突数: {item.get('remaining_conflict_count')}")
            for conflict_index, conflict in enumerate(item_conflicts, start=1):
                lines.append(
                    "  "
                    + self._detail_conflict_summary_line(
                        conflict, conflict_index, node_names
                    )
                )
            for result_item in item_results:
                lines.append(
                    f"  - 策略: AGV {result_item.get('agv_id')} "
                    f"{result_item.get('strategy')}/{result_item.get('status')}"
                    f"    原因: {result_item.get('reason')}"
                )
                if result_item.get("new_path"):
                    lines.append(
                        f"        新路径: "
                        f"{self._detail_path(result_item.get('new_path'), node_names)}"
                    )

        lines.append("")
        lines.append("AGV 初始路径与结果路径")
        lines.append("-" * 80)
        if not involved:
            lines.append("  (无)")
        for agv_id in involved:
            runtime_path = list((initial_runtime_paths or {}).get(int(agv_id)) or [])
            suffix_path = list((initial_suffix_by_agv or {}).get(int(agv_id)) or [])
            lines.append(f"AGV {agv_id} [{robot_names.get(agv_id, '?')}]")
            lines.append(
                f"  下发运行路径: {self._detail_path(runtime_path, node_names)}"
            )
            lines.append(
                f"  重规划前suffix(修复前): {self._detail_path(suffix_path, node_names)}"
            )
            baseline = (result.baseline_paths or {}).get(int(agv_id))
            if baseline is not None:
                lines.append(
                    f"  baseline路径: {self._detail_path(baseline, self.source_map_data['node_names'])}"
                )
            execution = (result.execution_paths or {}).get(int(agv_id))
            if execution is not None:
                execution_names = [name for _, name in self._execution_node_keys[agv_id]]
                lines.append(
                    f"  当前执行路径: {self._detail_path(execution, execution_names)}"
                )

        lines.append("")
        lines.append("规划迭代过程（原始 diagnostics）")
        lines.append("-" * 80)
        detail_lines = list(result.diagnostics or [])
        for item in detail_lines[:400]:
            lines.append(f"  - {item}")
        if len(detail_lines) > 400:
            lines.append(f"  - ...(+{len(detail_lines) - 400} more diagnostics)")

        if result.replan_results:
            lines.append("")
            lines.append("重规划结果")
            lines.append("-" * 80)
            for item in result.replan_results:
                raw_agv_id = item.get("agv_id")
                try:
                    agv_id = int(raw_agv_id)
                except (TypeError, ValueError):
                    agv_id = None
                lines.append(
                    f"AGV {raw_agv_id} "
                    f"[{robot_names.get(agv_id, '?') if agv_id is not None else '?'}]"
                )
                lines.append(
                    f"  策略: {item.get('strategy')}    状态: {item.get('status')}"
                    f"    等待: {item.get('wait_time')}s"
                )
                if item.get("reason"):
                    lines.append(f"  原因: {item.get('reason')}")
                if item.get("action_node") is not None:
                    lines.append(
                        f"  动作节点: {self._node_label(item.get('action_node'), node_names)}"
                    )
                if item.get("new_path"):
                    lines.append(
                        f"  新路径: {self._detail_path(item.get('new_path'), node_names)}"
                    )

        callbacks = metadata.get("replan_callbacks") or []
        if callbacks:
            lines.append("")
            lines.append("2.3.4 / 2.3.5 握手")
            lines.append("-" * 80)
            for record in callbacks:
                lines.append(
                    f"  阶段: {record.get('phase')}    taskId: {record.get('task_id')}"
                )
                robot_ids = record.get("robot_ids")
                if robot_ids:
                    lines.append(f"  重规划机器人: {robot_ids}")
                else:
                    lines.append(f"  重规划AGV: {record.get('agv_ids')}")
                lines.append(f"  HTTP状态: {record.get('http_status')}")
        post_conflicts = metadata.get("post_replan_conflicts") or []
        lines.append("")
        remaining_count = len(post_conflicts)
        if result.decision == 'ERROR':
            remaining_count = (iterations[-1].get('remaining_conflict_count', '未知')
                               if iterations else '未知')
        lines.append(f"重规划后剩余冲突数: {remaining_count}")
        lines.append("=" * 80)
        return "\n".join(lines)

    def _print_snapshot(self, result: RealtimeMonitorResult, node_names: List[str]) -> None:
        def name(node):
            if node is None:
                return "-"
            return node_names[int(node)] if 0 <= int(node) < len(node_names) else str(node)

        print("\n" + "=" * 60)
        print(f"REALTIME SNAPSHOT #{result.snapshot_seq}")
        print(f"received_at = {result.received_at:.2f} s")
        print("=" * 60)
        for agv_id, state in sorted(result.realtime_states.items()):
            if state.get("position_type") == "edge" and state.get("current_edge"):
                u, v = state["current_edge"]
                realtime_text = f"{name(u)} -> {name(v)}, progress={float(state.get('percentage') or 0.0):.1f}%"
            else:
                realtime_text = name(state.get("current_node") or state.get("source_node"))
            if state.get("planned_position_type") == "edge" and state.get("planned_edge"):
                u, v = state["planned_edge"]
                planned_text = f"{name(u)} -> {name(v)}"
            else:
                planned_text = name(state.get("planned_node"))
            remaining = " -> ".join(name(n) for n in state.get("runtime_remaining_path", []))
            print(f"\nAGV{agv_id}:")
            print(f"planned position : {planned_text}")
            print(f"realtime position: {realtime_text}")
            print(f"planning speed   : {float(state.get('estimated_speed', 0.0)):.3f} m/s")
            print(f"remaining path   : {remaining or '-'}")

        if not result.conflicts:
            print("\n[DECISION]")
            print("NO CONFLICT")
            print("KEEP ORIGINAL EXECUTION PATH")
            return
        print("\n[REALTIME CONFLICT]")
        for conflict in result.conflicts:
            ev = conflict.get("window_evidence")
            info = conflict.get("time_info", {})
            location = info.get("node_name") or conflict.get("location")
            console_location = str(location).replace("\u2194", "<->")
            print(
                f"AGV{conflict['agv_ids']}  type={conflict['type']}  "
                f"location={console_location}"
            )
            if ev:
                print(f"window1 = [{ev['agv1_window'][0]:.2f}, {ev['agv1_window'][1]:.2f}]")
                print(f"window2 = [{ev['agv2_window'][0]:.2f}, {ev['agv2_window'][1]:.2f}]")
                print(f"overlap = [{ev['overlap'][0]:.2f}, {ev['overlap'][1]:.2f}], duration={ev['duration']:.2f}s")
        print("\n[ACTION]")
        if result.decision == "REPLAN_SUCCESS":
            print("REPLAN SUCCESS - EXISTING AGVReplanner EXECUTED")
            print("NEW FUTURE PATH/TIMELINE COMMITTED; POST-REPLAN CONFLICTS = 0")
        elif result.decision == "REPLAN_FAILED":
            remaining = len(result.metadata.get("post_replan_conflicts", []))
            print(f"REPLAN FAILED - REMAINING CONFLICTS = {remaining}")
        else:
            print("REPLAN REQUIRED - WAITING FOR EXTERNAL PLANNER")
            print("NO INTERNAL REPLAN EXECUTED; EXECUTION PATH UNCHANGED")
        for item in result.replan_results:
            partners = ",".join(f"AGV{x}" for x in item.get("conflict_with", [])) or "-"
            print(
                f"AGV{item.get('agv_id')} -> {item.get('strategy')} / "
                f"{item.get('status')} / conflict_with={partners}"
            )

    def _find_forbidden_edge_conflicts(
        self,
        agv_infos: List[Dict[str, Any]],
        map_data: Dict[str, Any],
    ) -> List[ConflictDetail]:
        """Detect disabled directed edges without invoking the replanner."""
        reachable = np.asarray(map_data["reachable"])
        edge_enabled = np.asarray(map_data["edge_enabled"])
        conflicts: List[ConflictDetail] = []
        for info in agv_infos:
            agv_id = int(info["id"])
            path = [int(node) for node in (info.get("path", []) or [])]
            for edge_index in range(len(path) - 1):
                start_node, end_node = int(path[edge_index]), int(path[edge_index + 1])
                if (
                    start_node != end_node
                    and bool(reachable[start_node, end_node])
                    and not bool(edge_enabled[start_node, end_node])
                ):
                    conflicts.append(ConflictDetail(
                        type=ConflictType.FORBIDDEN_ZONE,
                        agv_ids=[agv_id],
                        location=f"directed edge {start_node}->{end_node}",
                        severity=10,
                        time_info={
                            "forbidden_edge": [start_node, end_node],
                            "edge_path_index": edge_index,
                            "conflict_start": float(info.get("release_time", 0.0)),
                        },
                        description="realtime path uses a newly disabled directed edge",
                    ))
        return conflicts

    def _find_forbidden_node_conflicts(
        self,
        agv_infos: List[Dict[str, Any]],
        map_data: Dict[str, Any],
    ) -> List[ConflictDetail]:
        """Detect disabled nodes without invoking the replanner.

        Forbidden nodes are a spatial hard constraint, so this mirrors
        _find_forbidden_edge_conflicts: every AGV whose remaining path contains a node
        with node_enabled == 0 raises one conflict per contiguous disabled
        segment.
        """
        node_enabled = np.asarray(map_data["node_enabled"])
        node_count = int(map_data.get("node_count", node_enabled.shape[-1]))
        conflicts: List[ConflictDetail] = []
        for info in agv_infos:
            agv_id = int(info["id"])
            path = [int(node) for node in (info.get("path", []) or [])]
            released_source = released_source_for_forbidden_check(map_data, agv_id, path)
            hits = [
                index
                for index, node in enumerate(path)
                if 0 <= node < node_count and int(node_enabled[0, node]) != 1
                and not (index == 0 and released_source)
            ]
            if not hits:
                continue
            segments = []
            seg_start = previous = hits[0]
            for position in hits[1:]:
                if position == previous + 1:
                    previous = position
                else:
                    segments.append((seg_start, previous))
                    seg_start = previous = position
            segments.append((seg_start, previous))
            for seg_start, seg_end in segments:
                enter_node = int(path[seg_start])
                conflicts.append(ConflictDetail(
                    type=ConflictType.FORBIDDEN_ZONE,
                    agv_ids=[agv_id],
                    location=f"node {enter_node}",
                    severity=9,
                    time_info={
                        "agv_id": agv_id,
                        "node_index": enter_node,
                        "forbidden_segment": [int(seg_start), int(seg_end)],
                        "enter_node": enter_node,
                        "exit_node": int(path[seg_end]),
                        "conflict_start": float(info.get("release_time", 0.0)),
                    },
                    description="realtime path uses a newly disabled node",
                ))
        return conflicts


    @staticmethod
    def _forbidden_region_index(map_data: Dict[str, Any]) -> Dict[str, Any]:
        """Minimal detector-style region_index for disabled-node rerouting."""
        forbidden_matrix = np.asarray(map_data["forbidden_zone_ids"], dtype=int)
        node_count = int(map_data.get("node_count", forbidden_matrix.shape[-1]))
        node_to_forbidden_zone: Dict[int, int] = {}
        forbidden_zone_to_nodes: Dict[int, List[int]] = {}
        for index in range(node_count):
            zone_id = int(forbidden_matrix[0, index])
            if zone_id <= 0:
                continue
            node_to_forbidden_zone[index] = zone_id
            forbidden_zone_to_nodes.setdefault(zone_id, []).append(index)
        return {
            "node_to_forbidden_zone": node_to_forbidden_zone,
            "forbidden_zone_to_nodes": forbidden_zone_to_nodes,
            "forbidden_nodes": sorted(node_to_forbidden_zone),
        }

    @staticmethod
    def _collapse_adjacent_duplicates(path: Optional[List[int]]) -> List[int]:
        """Drop consecutive repeats introduced by a reroute splice.

        Internal planner paths must keep one physical node per occurrence
        (TimelineEngine._validate_stationary_wait_encoding rejects repeats), but
        the forbidden-node reroute splices "prefix + detour + suffix" so the
        start anchor appears twice at the seam.
        """
        collapsed: List[int] = []
        for raw in (path or []):
            node = int(raw)
            if not collapsed or collapsed[-1] != node:
                collapsed.append(node)
        return collapsed


    def _notify_replan_start(
        self,
        realtime_input,
        affected_agv_ids,
        diagnostics,
        *,
        phase: str,
    ) -> Optional[Dict[str, Any]]:
        """2.3.4 start notification for a realtime-triggered replan handshake.

        The full solver supplies affected_agv_ids. A successful ACK authorizes
        formal planning with the snapshot confirmed before this notification.
        """
        base_url = os.getenv("RDS_BASE_URL", self.config.rds_base_url()).strip()
        if os.getenv("RDS_CALLBACK_DISABLED", "0") == "1" or not base_url:
            diagnostics.append(
                "replan start notify skipped: RDS callback is disabled or unconfigured"
            )
            self.log.trace_step(
                "2.3.4 开始通知跳过",
                ok=False,
                reason="RDS 回调被禁用或未配置",
            )
            return None
        try:
            affected = sorted({int(agv_id) for agv_id in affected_agv_ids})
        except Exception as exc:
            diagnostics.append(f"replan start notify: cannot read affected ids: {exc}")
            self.log.trace_step("2.3.4 开始通知跳过", ok=False, reason=f"无法读取受影响 AGV: {exc}")
            return None
        if not affected:
            return None
        robot_map = (realtime_input.map_data.get("rms_context") or {}).get(
            "robot_name_by_agv_id", {}
        )
        robot_ids = []
        for agv_id in affected:
            robot_id = robot_map.get(int(agv_id))
            if not robot_id:
                diagnostics.append(
                    f"replan start notify skipped: no robot name for AGV{agv_id}"
                )
                self.log.trace_step(
                    "2.3.4 开始通知跳过",
                    ok=False,
                    reason=f"缺少 AGV{agv_id} 的 RMS 机器人名",
                )
                return None
            robot_ids.append(str(robot_id))
        if len(robot_ids) != len(set(robot_ids)):
            diagnostics.append(
                f"replan start notify skipped: duplicate RMS robot names for {affected}"
            )
            self.log.trace_step("2.3.4 开始通知跳过", ok=False, reason="机器人名重复")
            return None
        safe_phase = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(phase)
        )[:16] or "CONFLICT"
        # snapshot_seq is process-local and restarts from zero, so it cannot by
        # itself satisfy the contract's globally-unique passive taskId rule.
        # Keep the readable prefix used by existing diagnostics and append a
        # random identity.  Retries still reuse this exact taskId because it is
        # created once before self.notify.notify_start_planning() enters its retry loop.
        task_id = f"RT_{self.snapshot_seq}_{safe_phase}_{uuid4().hex}"
        try:
            result = self.notify.notify_start_planning(task_id=task_id, robot_ids=robot_ids)
            diagnostics.append(
                f"2.3.4 start notify sent for realtime replan: robots={robot_ids} "
                f"http={result.get('httpStatus')} ack={result.get('ackStatus')}"
            )
            self._frozen_snapshot_scope = {
                "task_id": task_id,
                "agv_ids": affected,
                "robot_ids": robot_ids,
                "phase": phase,
            }
            self._snapshot_not_before = time.time()
            diagnostics.append('robot scope accepted; use the confirmed notification snapshot for formal planning')
            return self._frozen_snapshot_scope
        except Exception as exc:
            diagnostics.append(
                f"replan start notify rejected; skipping recompute/2.3.5 (non-fatal): {exc}"
            )
            return None

    @staticmethod
    def _nav_callback_range(realtime_input, agv_id: int) -> Dict[str, Any]:
        """Return the unsent queue range, independent of the solver's locks."""
        context = realtime_input.map_data.get('rms_context', {})
        result = context.get('nav_callback_ranges', {}).get(int(agv_id))
        if result is None:
            raise RMSInputError(f'AGV{agv_id}: no unsent queue to replace')
        return result

    def _replan_inner_results(
        self,
        realtime_input,
        agv_ids,
        *,
        expected_robot_ids=None,
        frozen_boundaries_by_agv=None,
        return_start_index_by_agv=None,
        output_timeline=None,
    ) -> List[Dict[str, Any]]:
        """Active-style 2.3.5 inner result list for internally replanned robots.

        Replace the complete navTaskQueueMap range. Preserve the unsent
        prefix retained by the solver, while excluding actual sent tasks.

        Extra dwell is encoded as consecutive self steps of at most one second.
        Internal paths and timelines remain unchanged.
        """
        map_data = realtime_input.map_data or {}
        rms_ctx = map_data.get("rms_context") or {}
        robot_by_agv = rms_ctx.get("robot_name_by_agv_id") or {}
        node_keys = list(map_data.get("node_keys") or [])
        node_names = list(map_data.get("node_names") or [])
        distance = map_data.get("distance")
        reachable = map_data.get("reachable")
        edge_enabled = map_data.get("edge_enabled")
        node_enabled = map_data.get("node_enabled")
        expected_agv_ids = sorted({int(a) for a in agv_ids})
        expected_robots = (
            {str(robot) for robot in expected_robot_ids}
            if expected_robot_ids is not None
            else {
                str(robot_by_agv.get(agv_id))
                for agv_id in expected_agv_ids
                if robot_by_agv.get(agv_id)
            }
        )
        frozen_boundaries_by_agv = frozen_boundaries_by_agv or {}

        def name_of(node: int) -> Optional[str]:
            node = int(node)
            if 0 <= node < len(node_keys):
                return str(node_keys[node][1])
            if 0 <= node < len(node_names):
                return str(node_names[node])
            return None

        def edge_length(u: int, v: int) -> float:
            try:
                u = int(u)
                v = int(v)
                if int(reachable[u, v]) != 1 or int(edge_enabled[u, v]) != 1:
                    raise RMSInputError(
                        f"passive result contains unavailable topology edge {u}->{v}"
                    )
                value = float(distance[u, v])
            except RMSInputError:
                raise
            except Exception as exc:
                raise RMSInputError(
                    f"cannot resolve passive result topology edge {u}->{v}"
                ) from exc
            if not math.isfinite(value) or value < 0:
                raise RMSInputError(
                    f"passive result edge {u}->{v} has invalid length {value!r}"
                )
            return value

        results: List[Dict[str, Any]] = []
        for agv_id in expected_agv_ids:
            robot = robot_by_agv.get(int(agv_id))
            planned = None
            if output_timeline is not None:
                planned = output_timeline.timelines.get(int(agv_id))
                if planned is None:
                    raise RMSInputError(f'AGV{agv_id}: missing formal output timeline')
            full_path = list(planned.path if planned is not None else
                             (self.execution_paths_by_agv.get(int(agv_id), []) or []))
            if not robot:
                raise RMSInputError(
                    f"AGV{agv_id}: passive result has no RMS robotName mapping"
                )
            if not full_path:
                raise RMSInputError(
                    f"AGV{agv_id}: success passive result path must not be empty"
                )
            nav_range = self._nav_callback_range(realtime_input, int(agv_id))
            start = int((return_start_index_by_agv or {}).get(int(agv_id), 0) or 0)
            if not 0 <= start < len(full_path):
                raise RMSInputError(f'AGV{agv_id}: invalid unsent queue output index {start}')
            path = full_path[start:]
            rules = map_data.get('station_rules')
            if rules and not rules.permits(path):
                raise RMSInputError(f'AGV{agv_id}: station permissions prohibit passive result')
            frozen = frozen_boundaries_by_agv.get(int(agv_id))
            expected = (nav_range['start_node'], nav_range['end_node'])
            if (frozen is not None and tuple(frozen) != expected) or (
                    not path or (int(path[0]), int(path[-1])) != expected):
                raise RMSInputError(f"AGV{agv_id}: passive result does not cover the unsent queue boundary {expected}")
            if len(path) < 2:
                raise RMSInputError(
                    f"AGV{agv_id}: success passive result path must not be empty"
                )
            for node in path:
                try:
                    enabled = int(node_enabled[0, int(node)])
                except Exception as exc:
                    raise RMSInputError(
                        f"AGV{agv_id}: cannot validate passive result node {node}"
                    ) from exc
                if enabled != 1:
                    raise RMSInputError(
                        f"AGV{agv_id}: passive result enters forbidden node {node}"
                    )
            extras = self.scheduled_extra_stay_by_agv_index.get(int(agv_id), {})
            if planned is not None:
                execution = output_timeline.rms_execution_profiles.get(int(agv_id), {})
                fixed_waits = execution.get('fixed_waits', {})
                extras = {
                    index: max(0.0, float(planned.leave_times[index])
                               - float(planned.arrival_times[index])
                               - float(fixed_waits.get(index, self.node_stay_time)))
                    for index in range(len(full_path))
                }
            steps: List[Dict[str, Any]] = []
            # Match retained work by its ordered motion occurrences, not the
            # first appearance of a station (ABA and waits can repeat names).
            group = rms_ctx['group_by_agv_id'][int(agv_id)]
            prefix_path = [int(nav_range['start_node'])]
            retained = nav_range['retained_steps']
            nodes = map_data['station_topology'].walk(group, retained, RMSInputError, prefix_path[0])
            for step, u, v in zip(retained, nodes, nodes[1:]):
                if prefix_path[-1] != u:
                    raise RMSInputError(f'AGV{agv_id}: retained unsent prefix is not continuous')
                length = float(step['totalCurveLength'])
                if not math.isfinite(length) or length < 0 or (length == 0 and (u == v or edge_length(u, v) != 0)):
                    raise RMSInputError(f'AGV{agv_id}: invalid retained unsent segment length')
                if u != v:
                    edge_length(u, v)
                    prefix_path.append(v)
                    lengths = [length]
                else:
                    lengths = split_wait_duration(length)
                steps.extend({'startPoint': step['startPoint'], 'endPoint': step['endPoint'],
                              'totalCurveLength': float(value)} for value in lengths)
            i = int(nav_range['boundary_index']) - int(nav_range['start_index'])
            if i < 0 or prefix_path != [int(node) for node in path[:i + 1]]:
                raise RMSInputError(f'AGV{agv_id}: retained unsent prefix differs from planned occurrences')
            while i < len(path):
                u = int(path[i])
                j = i
                while j + 1 < len(path) and int(path[j + 1]) == u:
                    j += 1
                run_length = j - i + 1
                station = name_of(u)
                if station is None:
                    steps = []
                    break
                if run_length != 1:
                    raise RMSInputError(f'AGV{agv_id}: repeated internal nodes; wait expansion is output-only')
                dwell = float(extras.get(start + i, 0.0))
                if not math.isfinite(dwell) or dwell < 0:
                    raise RMSInputError(f'AGV{agv_id}: passive result has invalid dwell {dwell!r}')
                if dwell > 1e-9:
                    for length in split_wait_duration(dwell):
                        steps.append({
                            'startPoint': station,
                            'endPoint': station,
                            'totalCurveLength': float(length),
                        })
                if j + 1 < len(path):
                    v = int(path[j + 1])
                    sv = name_of(v)
                    if sv is None:
                        steps = []
                        break
                    steps.append({
                        "startPoint": station,
                        "endPoint": sv,
                        "totalCurveLength": edge_length(u, v),
                    })
                i = j + 1
            if steps:
                if (steps[0]['startPoint'], steps[-1]['endPoint']) != (
                        name_of(expected[0]), name_of(expected[1])) or any(
                            a['endPoint'] != b['startPoint'] for a, b in zip(steps, steps[1:])):
                    raise RMSInputError(f'AGV{agv_id}: callback does not continuously replace the unsent queue')
                results.append({"robotName": str(robot), "pathPlanning": steps})
        actual_robots = [str(item["robotName"]) for item in results]
        if len(actual_robots) != len(set(actual_robots)):
            raise RMSInputError("passive result contains duplicate robotName")
        if set(actual_robots) != expected_robots:
            raise RMSInputError(
                "passive result robot set must equal start.robotIds exactly: "
                f"expected={sorted(expected_robots)}, actual={sorted(actual_robots)}"
            )
        return results

    def _send_internal_replan_callback(
        self,
        realtime_input,
        agv_ids,
        robot_ids,
        frozen_boundaries_by_agv,
        task_id: str,
        processing_time: str,
        diagnostics: List[str],
        return_start_index_by_agv: Optional[Mapping[int, int]] = None,
        status: str = "success",
        info: Optional[str] = None,
        output_timeline=None,
    ) -> Tuple[Optional[int], Optional[str]]:
        """2.3.5 final callback for the acknowledged realtime planning session.

        Only fires when RDS is configured and callbacks are enabled; failures
        are recorded in diagnostics and never break realtime processing.
        """
        base_url = os.getenv("RDS_BASE_URL", self.config.rds_base_url()).strip()
        if os.getenv("RDS_CALLBACK_DISABLED", "0") == "1" or not base_url:
            self.log.trace_step(
                "2.3.5 结果回调跳过",
                ok=False,
                reason="RDS 回调被禁用或未配置",
            )
            return None, None
        try:
            results = []
            if status == "success":
                try:
                    results = self._replan_inner_results(
                        realtime_input,
                        agv_ids,
                        expected_robot_ids=robot_ids,
                        frozen_boundaries_by_agv=frozen_boundaries_by_agv,
                        return_start_index_by_agv=return_start_index_by_agv,
                        output_timeline=output_timeline,
                    )
                except Exception as exc:
                    status = "failed"
                    info = "机器人 " + "、".join(robot_ids) + "：" + self.callback.planning_failure_info(exc)
                if return_start_index_by_agv:
                    diagnostics.append(
                        "2.3.5 回执范围=navTaskQueueMap 完整未发送队列；起点下标: "
                        + ", ".join(
                            f"AGV{int(agv_id)}->{int(index)}"
                            for agv_id, index in sorted(return_start_index_by_agv.items())
                        )
                    )
                if not results:
                    self.log.trace_step(
                        "转换层输出转换失败",
                        ok=False,
                        reason="无可编码的重规划路径",
                    )
                    status = "failed"
                    if info is None:
                        info = "机器人 " + "、".join(robot_ids) + " 无可编码的重规划路径；请检查地图站点及任务起终点配置"
            payload = self.convert.build_callback_payload(
                status=status,
                task_id=task_id,
                processing_time=processing_time,
                inner_results=results,
                info=info,
            )
            self.log.trace_step(
                "转换层输出转换成功",
                ok=True,
                robots=len(results),
                taskId=task_id,
            )
            self.log.trace_step(
                "→ 2.3.5 POST /pathPlanning/getPathPlanningTask",
                ok=None,
                taskId=task_id,
                status=status,
                robots=robot_ids,
            )
            response = self.callback.send_callback_payload(payload, rds_base_url=base_url)
            self.log.trace_step(
                "← 2.3.5 应答",
                ok=True,
                http=response["httpStatus"],
                taskId=task_id,
            )
            diagnostics.append(
                f"2.3.5 replan callback sent: agv={sorted({int(a) for a in agv_ids})} "
                f"http={response['httpStatus']}"
            )
            acknowledged = response['payload']['status']
            if acknowledged == 'success':
                self.execution.passage_session.accept(output_timeline, results, task_id)
                ids = set(agv_ids)
                context = self.source_map_data['rms_context']
                context['deferred_resource_waits'] = (
                    [record for record in context.get('deferred_resource_waits', []) if record['agv'] not in ids]
                    + [record for record in getattr(self, '_calculated_resource_waits', []) if record['agv'] in ids])
            return response["httpStatus"], acknowledged
        except Exception as exc:
            self.log.trace_step(
                "← 2.3.5 应答", ok=False, error=f"{type(exc).__name__}: {exc}"
            )
            diagnostics.append(f"2.3.5 replan callback failed (non-fatal): {exc}")
            return None, None

    def _preview_wait_renewals(self, realtime_input, infos, timeline, starts, diagnostics, iterations):
        """Optical overrides this hook because it has no motion progress field."""
        return {}

    def _replan_key_data(self, payload: dict, agv_ids, robot_map=None) -> Dict[str, Any]:
        """Reconfirm locks and controls on the same run and unsent route boundary."""
        data = payload['data']
        if robot_map is None:
            robot_map = self.source_map_data['rms_context']['robot_name_by_agv_id']
        robot_ids = set()
        for agv_id in agv_ids:
            robot = robot_map.get(int(agv_id), robot_map.get(str(agv_id)))
            if not robot:
                raise RMSInputError(f'AGV{agv_id} has no RMS robot name')
            robot_ids.add(str(robot))

        def stable_records(values):
            return tuple(sorted(
                json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                for value in values
            ))

        forbidden = data['forbiddenArea']
        elevator = data.get('robotForElevatorFSMMap', {})
        # A non-selected robot may release the next controller slot. Only
        # follow the first unissued movement, ignoring mirrored commands.
        next_locks = {}
        for robot in robot_ids:
            _, queue = execution_queues(data, robot, RMSInputError)
            point = next((s['endPoint'] for s in queue if s['startPoint'] != s['endPoint']), None)
            if point is not None:
                next_locks[robot] = (point, data['lockedStations'].get(point))
        # Timer durations and motion progress change on every frame. They
        # are re-read by the solver and do not identify a new assignment.
        agents = tuple(sorted(
            (a['robotName'], a['groupName'], a['startPoint'], a['endPoint'])
            for a in data['agents'] if a['robotName'] in robot_ids
        ))
        return {
            'stream': getattr(payload, 'stream', None),
            'agents': agents,
            'nextLocks': next_locks,
            'controlAreas': stable_records(data['controlAreas']),
            'forbiddenArea': {
                'forbiddenPoints': tuple(sorted(set(forbidden['forbiddenPoints']))),
                'forbiddenPaths': stable_records(forbidden.get('forbiddenPaths', [])),
            },
            'robotForElevatorFSMMap': {
                robot: elevator.get(robot, 0) for robot in sorted(robot_ids)
            },
            'lockedStations': {
                station: owner
                for station, owner in sorted(data['lockedStations'].items())
                if owner in robot_ids
            },
        }

    @staticmethod
    def _can_confirm(candidate, payload, received_at):
        """Pair two current observations from one stream. Never extrapolate a queue."""
        previous = candidate['captured_at']
        stamp = getattr(payload, 'captured_at', received_at)
        return (previous < stamp and received_at < candidate['valid_until']
                and time.time() < getattr(payload, 'valid_until', float('inf')))

    def handle_snapshot(self, payload: dict, received_at: float) -> RealtimeMonitorResult:
        """Process one event immediately; no timer or sleep dependency."""
        pending = getattr(self, '_frozen_snapshot_scope', None)
        if pending is not None:
            payload = deepcopy(pending['payload'])
            received_at = pending['received_at']
        elif float(received_at) <= getattr(self, '_snapshot_not_before', float('-inf')) and self.history:
            return self.history[-1]
        self.snapshot_seq += 1
        diagnostics: List[str] = []
        original_commit_state: Optional[Dict[str, Any]] = None
        formal_started = False
        realtime_input = None
        original_timeline_engine = self.timeline_engine
        # Captured for the dedicated replan-detail log: how the AGVs looked
        # before any forbidden/deadlock repair ran.
        initial_suffix_by_agv: Dict[int, List[int]] = {}
        initial_runtime_paths: Dict[int, List[int]] = {}
        replan_iterations: List[Dict[str, Any]] = []
        try:
            realtime_input = self._snapshot(payload, received_at)
            self._snapshot_node_names = realtime_input.map_data["node_names"]
            diagnostics.extend(realtime_input.map_data.get("rms_context", {}).get("diagnostics", []) or [])
            passages = self.execution.passage_session.observe(payload['data'], received_at, realtime_input.map_data)
            robot_map = realtime_input.map_data['rms_context']['robot_name_by_agv_id']
            replaceable = set(realtime_input.map_data['rms_context']['nav_callback_ranges'])
            candidate = getattr(self, '_replan_scope_candidate', None)
            released_waits = candidate.get('released_waits', {}) if candidate else {}
            confirmed = False
            region_change_before = None
            if pending is None and candidate is not None:
                self._replan_scope_candidate = None
                profiles = realtime_input.map_data['rms_context']['execution_profiles']
                renewal_due = all(
                    owner in profiles and profiles[owner]['edge'] == edge
                    and profiles[owner]['observed_at'] >= release
                    and aid in profiles and profiles[aid]['path'][:2] == waiting_path
                    for aid, (owner, edge, waiting_path, release) in candidate.get('renewals', {}).items()
                )
                eligible = (renewal_due and self._can_confirm(candidate, payload, received_at)
                            and set(candidate['agv_ids']) <= replaceable
                            and all(i in robot_map for i in candidate['agv_ids']))
                current = self._replan_key_data(payload, candidate['agv_ids'], robot_map) if eligible else None
                if current and candidate['key_data']['nextLocks'] != current['nextLocks']:
                    diagnostics.append('next lock changed; queue may advance before the freeze')
                if (eligible and candidate['key_data'] == current
                        and candidate['dependencies'] == passages.dependencies(candidate['agv_ids'], robot_map)
                        and not any(point in payload['data']['lockedStations'] for point in released_waits)):
                    confirmed = True
                else:
                    diagnostics.append('key data changed; recompute robot scope with this snapshot')
                region_change_before = candidate.get('region_change_before')
            context = realtime_input.map_data['rms_context']
            stationary_locks = {
                realtime_input.map_data['node_names'][path[0]]: context['robot_name_by_agv_id'][agv]
                for agv, path in realtime_input.runtime_paths_by_agv_id.items() if len(path) == 1
            }
            stationary_locks.update({
                agent['startPoint']: agent['robotName']
                for agent in payload['data']['agents']
                if agent['startPoint'] == agent['endPoint']
                and not payload['data'].get('runningTaskMap', {}).get(agent['robotName'])
                and not payload['data'].get('navTaskQueueMap', {}).get(agent['robotName'])
                and context['locked_stations'].get(agent['startPoint']) == agent['robotName']
            })
            # A robot leaving agents still occupies its reported locks after completion.
            absent_stationary = lambda robot: (
                robot not in context['agv_id_by_robot_name']
                and not context['running_task_map'].get(robot)
                and not context['nav_task_queue_map'].get(robot)
            )
            stationary_locks.update({
                name: owner for name, owner in context['locked_stations'].items()
                if absent_stationary(owner)
            })
            self.execution.apply_parked_locks(realtime_input.map_data, stationary_locks=stationary_locks)
            # Keep execution-position tracking, but do not estimate motion speed.
            speeds = {}
            observations = {}
            for agv_id in realtime_input.map_data.get("rms_context", {}).get("robot_name_by_agv_id", {}):
                agv_id = int(agv_id)
                speeds[agv_id] = 1.0
                observation = self.speed_estimator._observation(
                    agv_id, realtime_input, float(received_at),
                    self._execution_path_on_map(agv_id, realtime_input.map_data),
                )
                if observation is not None:
                    observations[agv_id] = observation
            diagnostics.append("估速已停用，统一采用基准速度 1.000 m/s")
            diagnostics.extend(
                f"AGV{agv}: runtime status {status} blocks normal execution"
                for agv, status in realtime_input.realtime_blocked_status_by_agv_id.items()
            )

            raw_agv_infos = realtime_input.build_timeline_agv_infos()
            agv_infos = []
            for info in raw_agv_infos:
                if len(info.get("path", []) or []) <= 1:
                    diagnostics.append(
                        f"AGV{int(info['id'])}: no future edge after lock boundary; "
                        "stationary controller lock remains blocked for other robots"
                    )
                    continue
                agv_infos.append(info)
            realtime_replan_boundary_by_agv: Dict[int, int] = {}
            execution_start_by_agv: Dict[int, int] = {}
            for info in agv_infos:
                agv_id = int(info["id"])
                speed = max(EPS, float(speeds.get(agv_id, self.nominal_speed_by_agv.get(agv_id, 1.0))))
                info["speed"] = speed
                replan_boundary = realtime_input.replan_start_index_by_agv_id.get(agv_id, 0)
                profile = info['rms_execution_profile']
                if 'observed_at' not in profile:
                    profile['origin'] = float(received_at)
                info['replan_start_time'] = self.execution.boundary_eta(info['rms_execution_profile'], speed)
                realtime_input.replan_start_time_by_agv_id[agv_id] = info['replan_start_time']
                info["release_time"] = profile["origin"]
                info["rms_replan_start_index"] = replan_boundary
                info["replan_start_index"] = replan_boundary
                info["lock_terminal_index"] = replan_boundary
                info["execution_start_index"] = int(
                    (observations.get(agv_id).path_index if observations.get(agv_id) else 0)
                )
                execution_start_by_agv[agv_id] = int(info["execution_start_index"])
                info["current_edge"] = None
                info["current_edge_remaining_time"] = None
                realtime_replan_boundary_by_agv[agv_id] = replan_boundary
                diagnostics.append(
                    f"AGV{agv_id}: lock_terminal_index={replan_boundary}, "
                    f"snapshot_time_origin={profile['origin']:.3f}s; full issued prefix participates"
                )

            initial_suffix_by_agv = {
                int(info["id"]): list(info.get("path", []) or []) for info in agv_infos
            }
            initial_runtime_paths = {
                int(agv_id): list(path)
                for agv_id, path in (realtime_input.runtime_paths_by_agv_id or {}).items()
            }

            # Before ACK the full solver determines the robot scope only.
            original_commit_state = self._capture_replan_commit_state()
            forbidden_conflicts = [] if pending is not None else self._find_forbidden_edge_conflicts(
                agv_infos, realtime_input.map_data
            ) + self._find_forbidden_node_conflicts(
                agv_infos, realtime_input.map_data
            )
            if forbidden_conflicts:
                # 禁行（空间硬约束）作为第 1 轮迭代留痕。
                replan_iterations.append({
                    "phase": "FORBIDDEN",
                    "attempt": 1,
                    "conflict_count": len(forbidden_conflicts),
                    "conflicts": [
                        self._serialize_conflict(
                            conflict,
                            list(realtime_input.map_data.get("node_names", []) or []),
                        )
                        for conflict in forbidden_conflicts[:REPLAN_TRACE_MAX_CONFLICTS]
                    ],
                    "replan_results": [],
                    "remaining_conflict_count": len(forbidden_conflicts),
                })

            if forbidden_conflicts and not self.execute_replan:
                node_names = list(realtime_input.map_data.get("node_names", []) or [])
                serialized_forbidden = [
                    self._serialize_conflict(conflict, node_names)
                    for conflict in forbidden_conflicts
                ]
                affected_ids = sorted({
                    int(agv_id)
                    for conflict in forbidden_conflicts
                    for agv_id in conflict.agv_ids
                })
                replan_requests = [{
                    "agv_id": agv_id,
                    "strategy": "EXTERNAL_REPLAN" if not self.execute_replan else "REPLAN_START",
                    "status": "required" if not self.execute_replan else "not_authorized",
                    "running_prefix_len": int(
                        realtime_input.running_prefix_len_by_agv_id.get(agv_id, 0)
                    ),
                    "lock_terminal_index": int(
                        realtime_input.lock_terminal_index_by_agv_id.get(agv_id, 0)
                    ),
                    "rms_replan_start_index": realtime_replan_boundary_by_agv.get(agv_id, 0),
                    "conflict_with": [],
                } for agv_id in affected_ids]
                realtime_states = {
                    agv_id: self._state_record(
                        realtime_input,
                        agv_id,
                        speeds.get(agv_id, self.nominal_speed_by_agv.get(agv_id, 1.0)),
                        observations.get(agv_id),
                        float(received_at),
                    )
                    for agv_id in sorted(
                        realtime_input.map_data.get("rms_context", {}).get(
                            "robot_name_by_agv_id", {}
                        )
                    )
                }
                result = RealtimeMonitorResult(
                    snapshot_seq=self.snapshot_seq,
                    received_at=float(received_at),
                    decision="REPLAN_FAILED" if self.execute_replan else "REPLAN",
                    needs_replan=True,
                    realtime_states=realtime_states,
                    conflicts=serialized_forbidden,
                    replan_results=replan_requests,
                    baseline_paths=deepcopy(self.baseline_paths_by_agv),
                    execution_paths=deepcopy(self.execution_paths_by_agv),
                    node_windows={},
                    edge_windows={},
                    diagnostics=diagnostics,
                    payload=deepcopy(payload),
                    metadata={
                        "post_replan_conflicts": serialized_forbidden,
                        "replan_attempts": 0,
                        "replan_callback_http": None,
                        "replan_iterations": replan_iterations,
                    },
                )
                self.history.append(result)
                self._log_snapshot_summary(
                    result, initial_suffix_by_agv, initial_runtime_paths
                )
                if self.verbose:
                    self._print_snapshot(result, node_names)
                return result

            timeline = None
            conflicts = []
            replan_callback_records: List[Dict[str, Any]] = []
            internal_replan_results: List[Dict[str, Any]] = []
            # After ACK the scope is fixed: use the saved notification snapshot
            # for the formal solver, whose conflict checks remain authoritative.
            if pending is None:
                observed_map = realtime_input.map_data
                # Measure the old reported queue on physical edges. A new ban
                # can invalidate an unsent edge without erasing its length.
                # Both solver passes and output validation use the restricted map.
                disabled = [c for c in forbidden_conflicts if 'forbidden_edge' in c.time_info]
                if disabled:
                    for c in disabled:
                        aid = c.agv_ids[0]
                        if c.time_info['edge_path_index'] < realtime_replan_boundary_by_agv[aid]:
                            raise RMSInputError(f'AGV{aid}: forbidden edge already dispatched')
                    observed_map = dict(observed_map, edge_enabled=observed_map['reachable'])
                timeline = self.planner.TimelineEngine(observed_map, occupy_ahead=self.occupy_ahead)
                self._seed_execution_constraints(timeline, agv_infos, observations)
                timeline.build_initial(agv_infos, node_stay_time=self.node_stay_time, preserve_ledgers=True)
                self.timeline_engine = timeline
                detector = self.planner.ConflictDetector(
                    realtime_input.map_data, occupy_ahead=self.occupy_ahead,
                    timeline_engine=timeline, enable_pair_gate=self.execute_replan,
                )
                ids = sorted(timeline.timelines)
                paths = [timeline.get_agv_path(agv_id) for agv_id in ids]
                timeline_speeds = [timeline.timelines[agv_id].speed for agv_id in ids]
                conflicts = detector.detect_conflicts(
                    all_paths=paths, agv_speeds=timeline_speeds, agv_ids=ids,
                    node_stay_time=self.node_stay_time, safety_interval=self.safety_interval,
                    rebuild_timeline=False,
                ) if ids else []
                if forbidden_conflicts:
                    # A usable timeline is still needed to classify immutable work.
                    conflicts = []
                before_terminal_hold = len(conflicts)
                conflicts = self.terminal.retain_safe_terminal_waits(conflicts, timeline)
                if len(conflicts) < before_terminal_hold:
                    diagnostics.append('terminal occupancy: retain ample off-route wait; reevaluate near expiry or after parking')

                baseline_keys = self.source_map_data["node_keys"]
                baseline_aligned = bool(ids) and baseline_keys == realtime_input.map_data["node_keys"] and all(
                    self._execution_node_keys.get(agv_id) == baseline_keys
                    and self.execution_paths_by_agv.get(agv_id) == self.baseline_paths_by_agv.get(agv_id)
                    and self._matches_baseline_position(
                        agv_id, observations.get(agv_id), realtime_input, float(received_at)
                    )
                    for agv_id in ids
                )
                if conflicts and baseline_aligned and not realtime_input.map_data.get('rms_context', {}).get('execution_profiles'):
                    diagnostics.append(
                        f"全部实时位置与无冲突 baseline 对齐；忽略 {len(conflicts)} 个重基准数值边界冲突"
                    )
                    conflicts = []

            resource_triggers = []
            if pending is None and not forbidden_conflicts:
                resource_triggers = self.execution.region_replan_triggers(
                    self, realtime_input, timeline, payload,
                    previous_areas=region_change_before,
                    released_waits=released_waits,
                )
                resource_triggers.extend(passages.triggers(
                    realtime_input, timeline, ConflictDetail, ConflictType,
                    self.execution.remaining_nav_wait_seconds, self.execution.UNKNOWN_REGION_RENEWAL_WAIT))
                conflicts.extend(resource_triggers)
                diagnostics.extend('resource trigger: ' + trigger.description for trigger in resource_triggers)
            detected_conflicts = list(conflicts)
            replan_triggers = forbidden_conflicts + detected_conflicts
            # A new conflict entirely outside the proposed scope needs a fresh full preview.
            # Only freeze a still-needed scope, before running the formal solver.
            if confirmed:
                checked = set(candidate['agv_ids'])
                def covers_conflict(c):
                    if c.type != ConflictType.NODE_SAME_DIRECTION:
                        return not checked.isdisjoint(c.agv_ids)
                    # A visit in the issued prefix cannot be delayed by changing its suffix.
                    return any(c.time_info.get(key + '_id') in checked and
                               c.time_info.get(key + '_path_index', -1) > timeline.rms_replan_start_indices.get(c.time_info[key + '_id'], 0)
                               for key in ('agv1', 'agv2'))
                # A projected wait is only a scope proposal. The next actual
                # observation must still need the same queue held at its origin.
                wait_confirmed = False
                renewals = candidate.get('renewals', {})
                if renewals and not replan_triggers:
                    try:
                        actual, _, _ = self._run_complete_planning(
                            realtime_input, agv_infos, execution_start_by_agv, [], [],
                            planning_agv_ids=checked)
                    except RMSInputError as exc:
                        diagnostics.append(f'cannot verify current wait: {exc}')
                    else:
                        wait_confirmed = all(actual.timelines[i].path == timeline.timelines[i].path
                               and actual.timelines[i].leave_times[0] > timeline.timelines[i].leave_times[0] + EPS
                               for i in checked)
                if (replan_triggers or wait_confirmed) and all(covers_conflict(c) for c in replan_triggers):
                    notify_ids = checked
                    joint_plan = check_fixed_queue_order = False
                    if replaceable - checked and not wait_confirmed:
                        # Fixed queues are normally obstacles. Try the ordinary
                        # precedence rules before escalating to a joint solve.
                        for ordered in (False, True):
                            try:
                                self._run_complete_planning(
                                    realtime_input, agv_infos, execution_start_by_agv, [], [],
                                    planning_agv_ids=checked, check_fixed_queue_order=ordered)
                            except RMSInputError as exc:
                                if str(exc) != 'complete realtime planning still has unresolved conflicts':
                                    raise
                            else:
                                check_fixed_queue_order = ordered
                                break
                        else:
                            preview, _, _ = self._run_complete_planning(
                                realtime_input, agv_infos, execution_start_by_agv, [], [])
                            notify_ids = checked | self._changed_nav_result_agv_ids(agv_infos, preview)
                            joint_plan = True
                    # Save the confirmed frame before RMS freezes the robots.
                    moving = None
                    if notify_ids != checked:
                        # Reuse the two original frames for a scope extension.
                        # A new or changed robot first needs a fresh preview.
                        extra = notify_ids - checked
                        previous = self.history[-1].payload if self.history else None
                        extra_names = {robot_map[i] for i in extra}
                        if (not extra <= candidate['replaceable'] or not previous or
                                self._replan_key_data(previous, extra, robot_map) !=
                                self._replan_key_data(payload, extra, robot_map) or
                                passages.dependencies(extra, robot_map) !=
                                {r for r in candidate['orders'] if r[1] in extra_names and r[0] not in extra_names}):
                            moving = 'additional robots require another scope check'
                    current_check = getattr(payload, 'is_current', None)
                    if ((current_check is not None and not current_check())
                            or time.time() >= getattr(payload, 'valid_until', float('inf'))):
                        moving = 'scope observation expired or was superseded'
                    if moving:
                        diagnostics.append(moving + '; refresh boundary before freezing')
                    else:
                        confirmed_payload = deepcopy(payload)
                        pending = self._notify_replan_start(
                            realtime_input, sorted(notify_ids), diagnostics,
                            phase=candidate['phase'],
                        )
                    if pending is not None:
                        pending['check_fixed_queue_order'] = check_fixed_queue_order
                        pending['joint_plan'] = joint_plan
                        pending['payload'] = confirmed_payload
                        pending['received_at'] = float(received_at)
                        diagnostics.append('key data unchanged; formal planning uses the saved notification snapshot')
            # Each attempt owns its input copy. Keep the observed reservations
            # unchanged for a failed callback, a preview, or a discarded scope.
            pre_replan_timeline = timeline
            replan_attempts = 0
            conflict_replan_results: List[Dict[str, Any]] = []
            if replan_triggers and not replaceable and pending is None:
                conflicts = list(replan_triggers)
                diagnostics.append('only dispatched work remains; retain actual occupancy, no queue to replace')
            elif (conflicts or forbidden_conflicts or pending is not None) and self.execute_replan:
                formal_started = pending is not None
                diagnostics.append('planning phase: ' + ('FORMAL' if formal_started else 'ROBOT_SCOPE'))
                # Repeat the successful solve after acknowledgement. Joint
                # calculation does not grant permission to replace every queue.
                planning_ids = pending['agv_ids'] if pending and not pending.get('joint_plan') else None
                # A renewal and a release affect the waiting queues first.
                # Preserve other reservations unless a joint solve is needed.
                if (pending is None and not forbidden_conflicts and conflicts
                        and (all(c.description == 'WAIT_RESOURCE_RELEASED' for c in conflicts)
                             or independent_renewal(conflicts, timeline))):
                    planning_ids = sorted({aid for c in conflicts for aid in c.agv_ids} & replaceable) or None
                trace_start = len(replan_iterations)
                try:
                    timeline, full_results, replan_attempts = self._run_complete_planning(
                        realtime_input, agv_infos, execution_start_by_agv, diagnostics, replan_iterations,
                        planning_agv_ids=planning_ids,
                        check_fixed_queue_order=bool(pending and pending.get('check_fixed_queue_order')))
                except RMSInputError as exc:
                    if (pending is not None or planning_ids is None or len(planning_ids) >= len(agv_infos)
                            or str(exc) != 'complete realtime planning still has unresolved conflicts'):
                        raise
                    # Only the successful preview may contribute robots to the next snapshot.
                    del replan_iterations[trace_start:]
                    diagnostics.append('resource wait: restricted preview unresolved, retry full scope')
                    timeline, full_results, replan_attempts = self._run_complete_planning(
                        realtime_input, agv_infos, execution_start_by_agv, diagnostics, replan_iterations)
                if pending and self._changed_nav_result_agv_ids(agv_infos, timeline) - set(pending['agv_ids']):
                    raise RMSInputError('planner changed a queue outside the confirmed scope')
                if pending and pending.get('joint_plan'):
                    frozen = set(pending['agv_ids'])
                    for aid in set(timeline.timelines) - frozen:
                        old, new = pre_replan_timeline.timelines[aid], timeline.timelines[aid]
                        if (old.path != new.path or old.arrival_times != new.arrival_times
                                or old.leave_times != new.leave_times or old.unlock_times != new.unlock_times):
                            raise RMSInputError(f'AGV{aid}: unconfirmed reservation changed')
                    full_results = [r for r in full_results if r.agv_id in frozen]
                self.timeline_engine = timeline
                conflicts = []  # The complete solver verifies its final conflict set.
                conflict_replan_results = [self._serialize_replan_result(
                    result, execution_start_by_agv.get(int(result.agv_id), 0),
                    list(result.new_path or [])) for result in full_results]
                internal_replan_results.extend(conflict_replan_results)

            changed_agv_ids = self._changed_nav_result_agv_ids(agv_infos, timeline)
            if changed_agv_ids - replaceable:
                raise RMSInputError('a dispatched-only route was changed by realtime planning')
            if pending is None and changed_agv_ids:
                involved = {r['agv_id'] for row in replan_iterations for r in row['replan_results']
                            if r['strategy'] in ('wait', 'reroute') and r['status'] == 'success'
                            and changed_agv_ids.intersection(r.get('source_conflict_agv_ids') or ())}
                changed_agv_ids.update(involved & replaceable)
            node_names = list(realtime_input.map_data.get("node_names", []) or [])
            serialized_conflicts = [self._serialize_conflict(c, node_names) for c in replan_triggers]
            remaining_conflicts = list(conflicts)
            if not self.execute_replan:
                remaining_conflicts = list(replan_triggers)
            serialized_remaining_conflicts = [
                self._serialize_conflict(c, node_names) for c in remaining_conflicts
            ]
            affected_ids = sorted({
                int(agv_id)
                for conflict in serialized_conflicts
                for agv_id in conflict.get("agv_ids", [])
            })
            replan_requests = [
                {
                    "agv_id": agv_id,
                    "strategy": "EXTERNAL_REPLAN",
                    "status": "required",
                    "running_prefix_len": int(
                        realtime_input.running_prefix_len_by_agv_id.get(agv_id, 0)
                    ),
                    "lock_terminal_index": min(
                        realtime_replan_boundary_by_agv.get(agv_id, 0),
                        int(realtime_input.lock_terminal_index_by_agv_id.get(
                            agv_id, realtime_replan_boundary_by_agv.get(agv_id, 0)
                        )),
                    ),
                    "rms_replan_start_index": realtime_replan_boundary_by_agv.get(agv_id, 0),
                    "conflict_with": sorted({
                        int(other)
                        for conflict in serialized_conflicts
                        if agv_id in [int(value) for value in conflict.get("agv_ids", [])]
                        for other in conflict.get("agv_ids", [])
                        if int(other) != agv_id
                    }),
                }
                for agv_id in affected_ids
            ] if not self.execute_replan else internal_replan_results
            if replan_requests and not self.execute_replan:
                diagnostics.append(
                    "检测到未来时间窗冲突，仅输出外部重规划请求；未调用AGVReplanner，未修改执行路径"
                )
            if not replan_triggers:
                decision = "KEEP"
                needs_replan = False
            elif self.execute_replan and not remaining_conflicts:
                decision = "REPLAN_SUCCESS"
                needs_replan = False
            elif self.execute_replan:
                decision = "REPLAN_FAILED"
                needs_replan = True
            else:
                decision = "REPLAN"
                needs_replan = True

            renewals = {}
            if decision == 'KEEP' and pending is None and self.execute_replan:
                renewals = self._preview_wait_renewals(realtime_input, agv_infos, timeline,
                                                      execution_start_by_agv, diagnostics, replan_iterations)
                if renewals:
                    changed_agv_ids = set(renewals)
                    decision = 'REPLAN_SUCCESS'
            selected_timeline: Optional[TimelineEngine] = pre_replan_timeline
            if pending is not None:
                # ACK fixes the scope; the saved frame supplies the execution boundary.
                decision = 'REPLAN_SUCCESS'
                needs_replan = False
                changed_agv_ids = set(pending['agv_ids'])
                boundaries = {
                    agv: (self._nav_callback_range(realtime_input, agv)['start_node'],
                          self._nav_callback_range(realtime_input, agv)['end_node'])
                    for agv in pending['agv_ids']
                }
                return_indices = {
                    agv: int(self._nav_callback_range(realtime_input, agv)['start_index'])
                    for agv in pending['agv_ids']
                }
                self._commit_replanned_timelines(timeline, execution_start_by_agv, pending['agv_ids'])
                self.timeline_engine = timeline
                selected_timeline = timeline
                callback_http, acknowledged = self._send_internal_replan_callback(
                    realtime_input, pending['agv_ids'], pending['robot_ids'], boundaries,
                    task_id=pending['task_id'],
                    processing_time=f"{int(round((time.time() - float(received_at)) * 1000))}ms",
                    diagnostics=diagnostics, return_start_index_by_agv=return_indices,
                    output_timeline=timeline,
                )
                if callback_http is not None and 200 <= callback_http < 300:
                    self._frozen_snapshot_scope = None
                    self._snapshot_not_before = time.time()
                if acknowledged != 'success':
                    self._restore_replan_commit_state(original_commit_state)
                    self.timeline_engine = original_timeline_engine
                    selected_timeline = None
                    decision = 'REPLAN_FAILED'
                    needs_replan = True
                replan_callback_records.append({
                    "phase": pending['phase'], "task_id": pending['task_id'],
                    "agv_ids": list(pending['agv_ids']), "http_status": callback_http,
                })
            elif decision == 'REPLAN_SUCCESS':
                if not changed_agv_ids:
                    diagnostics.append('trigger resolved without executable path/wait changes; robotIds is empty')
                    decision = 'KEEP'
                    needs_replan = False
                    replan_requests = []
                    self.timeline_engine = pre_replan_timeline
                else:
                    phase = 'FORBIDDEN' if forbidden_conflicts else 'CONFLICT'
                    self._replan_scope_candidate = {
                        'agv_ids': sorted(changed_agv_ids),
                        'replaceable': replaceable,
                        'orders': {(h, l, g) for (h, l, _, g), r in passages.active.items() if not r['released']},
                        'phase': phase,
                        'renewals': renewals,
                        'captured_at': getattr(payload, 'captured_at', received_at),
                        'valid_until': getattr(payload, 'valid_until', float('inf')),
                        'key_data': self._replan_key_data(payload, changed_agv_ids, robot_map),
                        'dependencies': passages.dependencies(changed_agv_ids, robot_map),
                    }
                    self._replan_scope_candidate['released_waits'] = {
                        trigger.time_info['released_point']: trigger.time_info['released_owner']
                        for trigger in resource_triggers
                        if trigger.description == 'WAIT_RESOURCE_RELEASED'
                    }
                    if region_change_before is not None:
                        self._replan_scope_candidate['region_change_before'] = region_change_before
                    elif any(trigger.description == 'REGION_CHANGED' for trigger in resource_triggers):
                        self._replan_scope_candidate['region_change_before'] = (
                            deepcopy(self.history[-1].payload['data']['controlAreas']) if self.history
                            else deepcopy(self.source_map_data['rms_context'].get('control_areas_full', []))
                        )
                    diagnostics.append('robot scope calculated; await the next snapshot to confirm key data')
                    decision = 'WAITING_SCOPE_SNAPSHOT'
                    needs_replan = False
                    replan_requests = []
                    self.timeline_engine = pre_replan_timeline

            replan_callback_http: Optional[int] = (
                replan_callback_records[-1]["http_status"]
                if replan_callback_records else None
            )
            realtime_states = {
                agv_id: self._state_record(
                    realtime_input, agv_id,
                    speeds.get(agv_id, self.nominal_speed_by_agv.get(agv_id, 1.0)),
                    observations.get(agv_id), float(received_at),
                )
                for agv_id in sorted(
                    realtime_input.map_data.get("rms_context", {}).get(
                        "robot_name_by_agv_id", {}
                    )
                )
            }
            if selected_timeline is None:
                node_windows, edge_windows = {}, {}
            else:
                node_windows, edge_windows = self._export_windows(selected_timeline)
            result = RealtimeMonitorResult(
                snapshot_seq=self.snapshot_seq,
                received_at=float(received_at),
                decision=decision,
                needs_replan=needs_replan,
                realtime_states=realtime_states,
                conflicts=serialized_conflicts,
                replan_results=replan_requests,
                baseline_paths=deepcopy(self.baseline_paths_by_agv),
                execution_paths=deepcopy(self.execution_paths_by_agv),
                node_windows=node_windows,
                edge_windows=edge_windows,
                diagnostics=diagnostics,
                payload=deepcopy(payload),
                metadata={
                    "post_replan_conflicts": serialized_remaining_conflicts,
                    "trigger_detection_performed": pending is None,
                    "replan_attempts": int(replan_attempts),
                    "replan_iterations": replan_iterations,
                    "replan_callback_http": replan_callback_http,
                    "replan_callbacks": replan_callback_records,
                    "planning_agv_ids": sorted(changed_agv_ids),
                    "second_locked_node_by_agv": {
                        int(k): int(v)
                        for k, v in realtime_input.second_locked_node_by_agv_id.items()
                    },
                    "replan_start_time_by_agv": {
                        int(info["id"]): float(info.get("replan_start_time", received_at))
                        for info in agv_infos
                    },
                },
            )
            self.history.append(result)
            self._log_snapshot_summary(
                result, initial_suffix_by_agv, initial_runtime_paths
            )
            if self.verbose:
                self._print_snapshot(result, node_names)
            return result
        except (RMSInputError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            if original_commit_state is not None:
                self._restore_replan_commit_state(original_commit_state)
                self.timeline_engine = original_timeline_engine
            diagnostics.append(f"{type(exc).__name__}: {exc}")
            failure_callback_http = None
            if pending is not None:
                formal_started = True
                failure_callback_http, _ = self._send_internal_replan_callback(
                    realtime_input, pending['agv_ids'], pending['robot_ids'], {},
                    task_id=pending['task_id'], processing_time=f"{int(round((time.time() - float(received_at)) * 1000))}ms",
                    diagnostics=diagnostics, status="failed",
                    info="机器人 " + "、".join(pending['robot_ids']) + "：" + self.callback.planning_failure_info(exc),
                )
                if failure_callback_http is not None and 200 <= failure_callback_http < 300:
                    self._frozen_snapshot_scope = None
                    self._snapshot_not_before = time.time()
            frames = traceback.extract_tb(exc.__traceback__)
            error_location = (
                f"{frames[-1].filename}:{frames[-1].lineno} ({frames[-1].name})"
                if frames else "realtime_conflict_monitor.handle_snapshot"
            )
            result = RealtimeMonitorResult(
                snapshot_seq=self.snapshot_seq, received_at=float(received_at),
                decision="REPLAN_FAILED" if formal_started else "ERROR", needs_replan=False, realtime_states={},
                conflicts=[], replan_results=[],
                baseline_paths=deepcopy(self.baseline_paths_by_agv),
                execution_paths=deepcopy(self.execution_paths_by_agv),
                node_windows={}, edge_windows={}, diagnostics=diagnostics,
                payload=deepcopy(payload),
                metadata={"error_location": error_location, "replan_iterations": replan_iterations,
                          "replan_attempts": sum(r.get('phase') == 'FULL_PLANNING' for r in replan_iterations),
                          "replan_callback_http": failure_callback_http},
            )
            self.history.append(result)
            self._log_snapshot_summary(
                result, initial_suffix_by_agv, initial_runtime_paths
            )
            return result
