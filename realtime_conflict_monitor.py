from __future__ import annotations

import math
import os
import random
import time
import json
import traceback
from datetime import datetime
from uuid import uuid4
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from rds_http_interface_package.planner_settings import NODE_STAY_TIME
from rds_http_interface_package.planner_config import rds_base_url as configured_rds_base_url

try:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from animation_module import AnimationModule
    _MATPLOTLIB_IMPORT_ERROR = None
except ModuleNotFoundError as exc:  # Core monitor remains usable in headless/minimal installs.
    plt = None
    FuncAnimation = None
    Line2D = Any
    Circle = None
    _MATPLOTLIB_IMPORT_ERROR = exc

    class AnimationModule:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Realtime animation requires matplotlib; install requirements.txt"
            ) from _MATPLOTLIB_IMPORT_ERROR
from conflict_module import ConflictDetail, ConflictDetector, ConflictType, released_source_for_forbidden_check
from rds_http_interface_package.interface_start_planning_notify import notify_start_planning
from rds_http_interface_package.rms_conversion_layer import (
    InternalPlanningInput,
    InternalRealtimeInput,
    PlanningTimeContext,
    RMSInputError,
    build_callback_payload,
    split_wait_duration,
    to_internal_realtime,
)
from replaning import AGVReplanner, AGVState, ReplanResult
from timeline_engine import AGVStateAtTime, TimelineEngine, parse_replan_semantics
from algorithm_logging import algorithm_log
from replan_logging import replan_realtime_log

try:  # service runs inside the package dir, where interface_logging is top-level
    from interface_logging import trace_step
except ImportError:  # imported as rds_http_interface_package.* from the repo root
    from rds_http_interface_package.interface_logging import trace_step

# Mirror the active-planning default so the realtime closed loop no longer
# silently disables 2.3.4/2.3.5 when RDS_BASE_URL is not exported.
DEFAULT_RDS_BASE_URL = configured_rds_base_url()

# Bounds for the retained replan iteration trace (memory + log size).
REPLAN_TRACE_MAX_ITERATIONS = 20
REPLAN_TRACE_MAX_CONFLICTS = 50


SNAPSHOT_INTERVAL = 4.0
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
                edge_length = float(self.distance[edge[0], edge[1]])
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


class RealtimeSnapshotSimulator:
    """Generate contract-compliant RMS 2.3.3 payloads from physical motion."""

    def __init__(
        self,
        map_data: Dict[str, Any],
        baseline_paths_by_agv: Mapping[int, List[int]],
        execution_paths_by_agv: Mapping[int, List[int]],
        agv_to_task: Mapping[int, int],
        robots_data: Optional[List[Dict[str, Any]]] = None,
        baseline_timeline: Optional[TimelineEngine] = None,
        node_stay_time: float = NODE_STAY_TIME,
        random_seed: int = 42,
        conflict_demo_mode: bool = False,
        enable_speed_perturbation: bool = True,
        speed_factor_bounds: Tuple[float, float] = (0.65, 1.30),
        lock_ahead_points: int = 2,
    ):
        self.map_data = map_data
        self.distance = np.asarray(map_data["distance"], dtype=float)
        self.node_names = list(map_data.get("node_names", []) or [])
        self.baseline_paths_by_agv = deepcopy({int(k): list(v) for k, v in baseline_paths_by_agv.items()})
        self.execution_paths_by_agv = deepcopy({int(k): list(v) for k, v in execution_paths_by_agv.items()})
        self.agv_to_task = {int(k): int(v) for k, v in agv_to_task.items()}
        self.task_priority_by_agv_id = {
            int(k): int(v) if int(v) in (1, 2, 3) else 1
            for k, v in (
                map_data.get("rms_context", {}).get("task_priority_by_agv_id", {}) or {}
            ).items()
        }
        self.node_stay_time = float(node_stay_time)
        self.random = random.Random(int(random_seed))
        self.conflict_demo_mode = bool(conflict_demo_mode)
        self.enable_speed_perturbation = bool(enable_speed_perturbation)
        self.speed_factor_bounds = (float(speed_factor_bounds[0]), float(speed_factor_bounds[1]))
        self.lock_ahead_points = max(0, int(lock_ahead_points))
        self.baseline_timeline = baseline_timeline
        self.rms_context = map_data.get("rms_context", {})
        self.robot_name_by_agv = {
            int(k): str(v) for k, v in self.rms_context.get("robot_name_by_agv_id", {}).items()
        }
        self.group_by_agv = {
            int(k): str(v) for k, v in self.rms_context.get("group_by_agv_id", {}).items()
        }
        self.nominal_speed_by_agv = {
            int(r["id"]): max(EPS, float(r.get("speed", 1.0) or 1.0))
            for r in (robots_data or []) if r.get("id") is not None
        }
        for agv_id in self.execution_paths_by_agv:
            self.nominal_speed_by_agv.setdefault(int(agv_id), 1.0)

        self.states: Dict[int, RealtimeVehicleState] = {}
        for agv_id, path in sorted(self.execution_paths_by_agv.items()):
            if not path:
                continue
            nominal = self.nominal_speed_by_agv[int(agv_id)]
            self.states[int(agv_id)] = RealtimeVehicleState(
                agv_id=int(agv_id),
                robot_name=self.robot_name_by_agv.get(int(agv_id), f"AGV{agv_id}"),
                path=list(path),
                nominal_speed=nominal,
                actual_speed=nominal,
                node_stay_remaining=self._planned_node_stay(int(agv_id), 0),
            )

        self.demo_target = self._choose_conflict_demo_target() if self.conflict_demo_mode else None
        if self.conflict_demo_mode and self.demo_target is None:
            print("当前路径不存在可形成节点时间窗冲突的共享节点")

    def _name(self, node: int) -> str:
        return self.node_names[int(node)] if 0 <= int(node) < len(self.node_names) else str(node)

    def _planned_node_stay(self, agv_id: int, path_index: int) -> float:
        state = self.states.get(int(agv_id)) if hasattr(self, "states") else None
        if state is not None and state.path != self.baseline_paths_by_agv.get(int(agv_id), []):
            return self.node_stay_time
        tl = self.baseline_timeline.timelines.get(int(agv_id)) if self.baseline_timeline else None
        if tl is not None and 0 <= int(path_index) < len(tl.arrival_times):
            return max(0.0, float(tl.leave_times[path_index]) - float(tl.arrival_times[path_index]))
        return self.node_stay_time

    def _choose_conflict_demo_target(self) -> Optional[Dict[str, Any]]:
        """Select a shared future node and a feasible smooth speed bias."""
        candidates = []
        ids = sorted(self.baseline_paths_by_agv)
        for i, a in enumerate(ids):
            path_a = self.baseline_paths_by_agv[a]
            for b in ids[i + 1:]:
                path_b = self.baseline_paths_by_agv[b]
                shared = set(path_a[1:-1]).intersection(path_b[1:-1])
                for node in shared:
                    ia = next((x for x, n in enumerate(path_a) if x > 0 and int(n) == int(node)), None)
                    ib = next((x for x, n in enumerate(path_b) if x > 0 and int(n) == int(node)), None)
                    if ia is None or ib is None:
                        continue
                    ta = self._nominal_arrival(a, path_a, ia)
                    tb = self._nominal_arrival(b, path_b, ib)
                    if abs(ta - tb) < 0.5:
                        continue
                    early, late = (a, b) if ta < tb else (b, a)
                    early_t, late_t = (ta, tb) if ta < tb else (tb, ta)
                    factor = max(self.speed_factor_bounds[0], min(1.0, early_t / max(late_t, EPS)))
                    predicted = early_t / factor
                    candidates.append((abs(predicted - late_t), int(early), float(factor), int(node), int(late)))
        if not candidates:
            return None
        _, agv_id, factor, node, other = min(candidates, key=lambda item: item[0])
        print(
            f"[DEMO] 选择 AGV{agv_id} 平滑减速至约 {factor:.2f}×，"
            f"尝试在共享节点 {self._name(node)} 与 AGV{other} 形成自然时间窗重合"
        )
        return {"agv_id": agv_id, "target_factor": factor, "node": node, "other_agv_id": other}

    def _nominal_arrival(self, agv_id: int, path: List[int], index: int) -> float:
        nominal = self.nominal_speed_by_agv[int(agv_id)]
        total = 0.0
        for i in range(index):
            total += self._planned_node_stay(int(agv_id), i)
            total += float(self.distance[int(path[i]), int(path[i + 1])]) / nominal
        return total

    def _update_speed(self, state: RealtimeVehicleState) -> None:
        nominal = state.nominal_speed
        if not self.enable_speed_perturbation:
            state.actual_speed = nominal
            return
        target_factor = 1.0
        if self.demo_target and int(self.demo_target["agv_id"]) == int(state.agv_id):
            target_factor = float(self.demo_target["target_factor"])
            drift_scale = 0.012
        elif self.demo_target:
            target_factor = 1.0
            drift_scale = 0.0
        else:
            target_factor += self.random.uniform(-0.08, 0.08)
            drift_scale = 0.035
        target = nominal * max(self.speed_factor_bounds[0], min(self.speed_factor_bounds[1], target_factor))
        drift = self.random.uniform(-drift_scale, drift_scale) * nominal
        state.actual_speed += 0.35 * (target - state.actual_speed) + drift
        state.actual_speed = max(
            nominal * self.speed_factor_bounds[0],
            min(nominal * self.speed_factor_bounds[1], state.actual_speed),
        )

    def _edge_length(self, u: int, v: int) -> float:
        if int(u) == int(v):
            return 0.0
        value = float(self.distance[int(u), int(v)])
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"invalid simulation edge length {u}->{v}: {value}")
        return value

    def advance(self, seconds: float) -> None:
        dt_total = max(0.0, float(seconds))
        for state in self.states.values():
            if state.finished:
                continue
            self._update_speed(state)
            remaining_time = dt_total
            guard = 0
            while remaining_time > EPS and not state.finished:
                guard += 1
                if guard > max(20, len(state.path) * 4):
                    raise RuntimeError(f"AGV{state.agv_id}: simulator failed to converge")

                if state.phase == "node":
                    if state.path_index >= len(state.path) - 1:
                        state.phase = "finished"
                        break
                    if state.node_stay_remaining > EPS:
                        consumed = min(remaining_time, state.node_stay_remaining)
                        state.node_stay_remaining -= consumed
                        remaining_time -= consumed
                        if remaining_time <= EPS:
                            break
                    u, v = state.path[state.path_index], state.path[state.path_index + 1]
                    state.phase = "edge"
                    state.edge_remaining_distance = self._edge_length(u, v)
                    if state.edge_remaining_distance <= EPS:
                        state.path_index += 1
                        state.phase = "node"
                        state.node_stay_remaining = self._planned_node_stay(state.agv_id, state.path_index)
                        state.node_stay_remaining += state.pending_wait_by_index.pop(state.path_index, 0.0)
                        continue

                speed = max(EPS, state.actual_speed)
                travel_time = state.edge_remaining_distance / speed
                if travel_time > remaining_time + EPS:
                    state.edge_remaining_distance -= speed * remaining_time
                    remaining_time = 0.0
                else:
                    remaining_time -= travel_time
                    state.edge_remaining_distance = 0.0
                    state.path_index += 1
                    state.phase = "node"
                    state.node_stay_remaining = self._planned_node_stay(state.agv_id, state.path_index)
                    state.node_stay_remaining += state.pending_wait_by_index.pop(state.path_index, 0.0)

    def _step(self, state: RealtimeVehicleState, index: int, dispatched: bool) -> Dict[str, Any]:
        u, v = state.path[index], state.path[index + 1]
        return {
            "taskId": f"{state.robot_name}_{index + 1:04d}",
            "startPoint": self._name(u),
            "endPoint": self._name(v),
            "totalCurveLength": self._edge_length(u, v),
            "dispatched": bool(dispatched),
            "completed": False,
        }

    def build_snapshot(self) -> Dict[str, Any]:
        path_list = [
            {
                "groupName": str(edge.get("group") or "DEFAULT"),
                "startPoint": str(edge.get("from_name") or self._name(int(edge["from"]))),
                "endPoint": str(edge.get("to_name") or self._name(int(edge["to"]))),
                "curveLength": float(edge.get("distance", self._edge_length(edge["from"], edge["to"]))),
            }
            for edge in self.map_data.get("topology_edges", [])
        ]

        agents, running, queued, status_map = [], {}, {}, {}
        locked_stations: Dict[str, str] = {}
        elevator_map: Dict[str, int] = {}
        for agv_id, state in sorted(self.states.items()):
            robot = state.robot_name
            group = self.group_by_agv.get(int(agv_id), "DEFAULT")
            current_node = state.path[min(state.path_index, len(state.path) - 1)]
            agents.append({
                "robotName": robot,
                "groupName": group,
                "startPoint": self._name(current_node),
                "endPoint": self._name(state.path[-1]),
            })
            elevator_map[robot] = 0

            if state.phase == "edge":
                edge_index = state.path_index
                running_end = min(edge_index + self.lock_ahead_points, len(state.path) - 1)
                running[robot] = [
                    self._step(state, i, dispatched=True)
                    for i in range(edge_index, running_end)
                ]
                queued[robot] = [
                    self._step(state, i, dispatched=False)
                    for i in range(running_end, len(state.path) - 1)
                ]
                u, v = state.path[edge_index], state.path[edge_index + 1]
                edge_len = max(EPS, self._edge_length(u, v))
                percentage = 100.0 * (edge_len - state.edge_remaining_distance) / edge_len
                task_id = f"{robot}_{edge_index + 1:04d}"
                status_code = 2
                source_name, target_name = self._name(u), self._name(v)
                distance = max(0.0, float(state.edge_remaining_distance))
            elif state.finished:
                running[robot], queued[robot] = [], []
                task_id = f"{robot}_{max(1, len(state.path) - 1):04d}"
                status_code = 4
                source_name = target_name = self._name(state.path[-1])
                distance, percentage = 0.0, 100.0
            else:
                running_end = min(
                    state.path_index + self.lock_ahead_points, len(state.path) - 1
                )
                running[robot] = [
                    self._step(state, i, dispatched=True)
                    for i in range(state.path_index, running_end)
                ]
                queued[robot] = [
                    self._step(state, i, dispatched=False)
                    for i in range(running_end, len(state.path) - 1)
                ]
                next_index = min(state.path_index + 1, len(state.path) - 1)
                task_id = f"{robot}_{state.path_index + 1:04d}"
                status_code = 1
                source_name = self._name(state.path[state.path_index])
                target_name = self._name(state.path[next_index])
                distance = self._edge_length(state.path[state.path_index], state.path[next_index]) if next_index > state.path_index else 0.0
                percentage = 0.0

            if not state.finished:
                first_locked_index = min(state.path_index + 1, len(state.path))
                last_locked_index = min(
                    len(state.path), first_locked_index + self.lock_ahead_points
                )
                for locked_index in range(first_locked_index, last_locked_index):
                    locked_node = state.path[locked_index]
                    # lockedStations is keyed by physical station and cannot
                    # carry duplicate occurrences.  runningTaskMap preserves
                    # both zero-duration lock occurrences; this map records the
                    # single physical station lock.
                    locked_stations.setdefault(self._name(locked_node), robot)

            status_map[robot] = {
                "create_on": None,
                "ret_code": 0,
                "task_status_package": {
                    "closest_target": target_name,
                    "distance": float(distance),
                    "info": "completed" if status_code == 4 else ("running" if status_code == 2 else "waiting"),
                    "percentage": float(max(0.0, min(100.0, percentage))),
                    "source_name": source_name,
                    "target_name": target_name,
                    "task_status_list": [{"status": status_code, "task_id": task_id, "type": 0}],
                },
            }

        forbidden = deepcopy(self.rms_context.get("forbidden_area") or {})
        forbidden = {
            "forbiddenPoints": list(forbidden.get("forbiddenPoints", []) or []),
            "forbiddenPaths": list(forbidden.get("forbiddenPaths", []) or []),
        }
        return {
            "data": {
                "pathList": path_list,
                "agents": agents,
                "controlAreas": deepcopy(
                    self.rms_context.get("control_areas_full", []) or []
                ),
                "navTaskQueueMap": queued,
                "runningTaskMap": running,
                "taskStatusMap": status_map,
                "lockedStations": locked_stations,
                "forbiddenArea": forbidden,
                "robotForElevatorFSMMap": elevator_map,
            }
        }

    def apply_monitor_result(self, result: RealtimeMonitorResult) -> None:
        for agv_id, new_path in result.execution_paths.items():
            state = self.states.get(int(agv_id))
            if state is None or not new_path or list(new_path) == state.path:
                continue
            cursor = int(result.realtime_states.get(int(agv_id), {}).get("execution_path_index", state.path_index))
            cursor = max(0, min(cursor, len(new_path) - 1))
            if state.phase == "edge" and cursor + 1 < len(new_path):
                old_edge = tuple(state.path[state.path_index:state.path_index + 2])
                new_edge = tuple(new_path[cursor:cursor + 2])
                if old_edge != new_edge:
                    continue
            elif int(new_path[cursor]) != int(state.path[state.path_index]):
                continue
            state.path = list(new_path)
            state.path_index = cursor
            self.execution_paths_by_agv[int(agv_id)] = list(new_path)

        for raw in result.replan_results:
            try:
                strategy = str(raw.get("strategy", "")).lower()
                status = str(raw.get("status", "")).lower()
                agv_id = int(raw["agv_id"])
            except Exception:
                continue
            if strategy != "wait" or status != "success":
                continue
            state = self.states.get(agv_id)
            if state is None:
                continue
            action = raw.get("action_node")
            occurrence = raw.get("action_occurrence")
            candidates = [i for i in range(state.path_index, len(state.path)) if action is not None and int(state.path[i]) == int(action)]
            explicit_index = raw.get("action_path_index")
            if explicit_index is not None:
                selected = int(explicit_index)
            elif occurrence is not None:
                seen = 0
                selected = None
                for i, node in enumerate(state.path):
                    if int(node) == int(action):
                        seen += 1
                        if seen == int(occurrence):
                            selected = i
                            break
            else:
                selected = candidates[0] if len(candidates) == 1 else None
            wait_time = max(0.0, float(raw.get("wait_time") or 0.0))
            if selected is not None and selected >= state.path_index and wait_time > EPS:
                state.pending_wait_by_index[selected] = max(state.pending_wait_by_index.get(selected, 0.0), wait_time)

    def all_finished(self) -> bool:
        return bool(self.states) and all(state.finished for state in self.states.values())


class RealtimeConflictMonitor:
    """Event-driven RMS snapshot -> calibration -> conflict -> replan request."""

    def __init__(
        self,
        map_data: Dict[str, Any],
        baseline_paths_by_agv: Mapping[int, List[int]],
        execution_paths_by_agv: Mapping[int, List[int]],
        agv_to_task: Mapping[int, int],
        robots_data: Optional[List[Dict[str, Any]]] = None,
        baseline_timeline: Optional[TimelineEngine] = None,
        node_stay_time: float = NODE_STAY_TIME,
        safety_interval: float = 2.0,
        occupy_ahead: int = 2,
        execute_replan: bool = False,
        max_replan_attempts: int = 40,
        verbose: bool = True,
    ):
        self.source_map_data = map_data
        self.baseline_paths_by_agv = deepcopy({int(k): list(v) for k, v in baseline_paths_by_agv.items()})
        self.execution_paths_by_agv = deepcopy({int(k): list(v) for k, v in execution_paths_by_agv.items()})
        self.agv_to_task = {int(k): int(v) for k, v in agv_to_task.items()}
        self.task_priority_by_agv_id = {
            int(k): int(v) if int(v) in (1, 2, 3) else 1
            for k, v in (
                map_data.get("rms_context", {}).get("task_priority_by_agv_id", {}) or {}
            ).items()
        }
        self.baseline_timeline = baseline_timeline
        self.node_stay_time = float(node_stay_time)
        self.safety_interval = float(safety_interval)
        self.occupy_ahead = int(occupy_ahead)
        self.execute_replan = bool(execute_replan)
        self.max_replan_attempts = max(1, int(max_replan_attempts))
        self.verbose = bool(verbose)
        self.snapshot_seq = 0
        self.history: List[RealtimeMonitorResult] = []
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
                    - float(self.node_stay_time),
                )
                if abs(current_wait - final_wait) > wait_epsilon:
                    changed.add(agv_id)
                    break
        return changed

    def _capture_replan_commit_state(self) -> Dict[str, Any]:
        """Save execution state for rollback if formal planning fails."""
        return {
            "execution_paths_by_agv": deepcopy(self.execution_paths_by_agv),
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

    def _lock_terminal_time(
        self,
        realtime_input: InternalRealtimeInput,
        agv_id: int,
        observation: Optional[_Observation],
        speed: float,
        received_at: float,
    ) -> Tuple[float, int]:
        """Predict the second-lock arrival on the global active-plan time axis."""
        runtime_path = list(realtime_input.runtime_paths_by_agv_id.get(int(agv_id), []) or [])
        if not runtime_path:
            return float(received_at), 0
        boundary = int(realtime_input.replan_start_index_by_agv_id.get(int(agv_id), 0) or 0)
        boundary = max(0, min(boundary, len(runtime_path) - 1))
        if boundary == 0:
            return float(received_at), boundary

        cursor = int(observation.path_index) if observation is not None else int(
            self.speed_estimator.cursor_by_agv.get(int(agv_id), 0)
        )
        baseline_tl = self.baseline_timeline.timelines.get(int(agv_id)) if self.baseline_timeline else None
        nominal = float(self.nominal_speed_by_agv.get(int(agv_id), speed))
        if (
            observation is not None
            and baseline_tl is not None
            and abs(float(speed) - nominal) <= 1e-6
        ):
            absolute_boundary = cursor + boundary
            if (
                0 <= absolute_boundary < len(baseline_tl.arrival_times)
                and absolute_boundary < len(baseline_tl.path)
                and int(baseline_tl.path[absolute_boundary]) == int(runtime_path[boundary])
            ):
                return max(float(received_at), float(baseline_tl.arrival_times[absolute_boundary])), boundary

        distance_matrix = np.asarray(realtime_input.map_data["distance"], dtype=float)
        t = float(received_at)
        position = 0
        if observation is not None and observation.kind == "edge":
            remaining = observation.remaining_distance
            if remaining is None and observation.edge is not None:
                remaining = float(distance_matrix[observation.edge[0], observation.edge[1]])
            t += max(0.0, float(remaining or 0.0)) / max(EPS, float(speed))
            position = 1

        while position < boundary:
            absolute_index = cursor + position
            extra = float(
                self.scheduled_extra_stay_by_agv_index.get(int(agv_id), {}).get(
                    absolute_index, 0.0
                )
            )
            t += self.node_stay_time + max(0.0, extra)
            u, v = int(runtime_path[position]), int(runtime_path[position + 1])
            edge_length = float(distance_matrix[u, v])
            if not math.isfinite(edge_length) or edge_length < 0:
                raise RMSInputError(f"invalid frozen-path edge distance {u}->{v}")
            t += edge_length / max(EPS, float(speed))
            position += 1
        return t, boundary

    def _serialize_conflict(self, conflict: ConflictDetail, node_names: List[str]) -> Dict[str, Any]:
        info = deepcopy(conflict.time_info if isinstance(conflict.time_info, dict) else {})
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
        data = asdict(raw) if hasattr(raw, "__dataclass_fields__") else dict(raw)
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
            old_full = list(self.execution_paths_by_agv.get(agv_id, []))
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
                               planning_agv_ids=None):
        """Run the active solver on this snapshot's remaining tasks, without HTTP."""
        from main import main as solve
        import contextlib
        import io

        map_data = deepcopy(realtime_input.map_data)
        context = map_data['rms_context']
        context['active_execution_prefixes'] = {}
        context['planning_time_context'] = None
        context['elevator_state_by_agv_id'] = dict(realtime_input.elevator_state_by_agv_id)
        robots_by_id = {int(r['id']): r for r in realtime_input.robots_data}
        tasks_by_id = {int(t['id']): t for t in realtime_input.tasks_data}
        robots, tasks, fixed_infos = [], [], []
        planning_ids = ({int(info['id']) for info in agv_infos}
                        if planning_agv_ids is None else set(planning_agv_ids))
        available_ids = {int(info['id']) for info in agv_infos}
        if not planning_ids.issubset(available_ids):
            raise RMSInputError('notified robots are missing a plannable task in the post-ACK snapshot')
        for info in agv_infos:
            agv = int(info['id'])
            if agv not in planning_ids:
                fixed_infos.append(deepcopy(info))
                continue
            robot = deepcopy(robots_by_id[agv])
            task = deepcopy(tasks_by_id[int(robot['current_task_id'])])
            execution = deepcopy(info['rms_execution_profile'])
            boundary = int(execution['boundary'])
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
            result = solve(max_iters=self.max_replan_attempts,
                           enable_animation=False, enable_output=False,
                           internal_planning_input=internal,
                            node_stay_time=self.node_stay_time, planning_source='realtime',
                            fixed_agv_infos=fixed_infos)
        expected = available_ids
        if result is None or set(result['timeline_engine'].timelines) != expected:
            raise RMSInputError('complete realtime planning did not produce every remaining task')
        timeline = result['timeline_engine']
        self._calculated_resource_waits = deepcopy(result['map_data']['rms_context'].get('deferred_region_waits', []))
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

    def _execute_replan_loop(
        self,
        conflicts: List[ConflictDetail],
        detector: ConflictDetector,
        timeline: TimelineEngine,
        realtime_input: InternalRealtimeInput,
        execution_start_by_agv: Mapping[int, int],
        node_names: List[str],
        diagnostics: List[str],
        iteration_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[ConflictDetail], List[Dict[str, Any]], int]:
        replanner = AGVReplanner(
            realtime_input.map_data,
            safety_interval=self.safety_interval,
            node_stay_time=self.node_stay_time,
            timeline_engine=timeline,
            region_index=detector.export_region_index(),
        )
        replanner.set_elevator_state_by_agv_id(realtime_input.elevator_state_by_agv_id)
        remaining = list(conflicts)
        serialized_results: List[Dict[str, Any]] = []
        attempts = 0
        previous_signature = None
        repeated_signature_count = 0

        while remaining and attempts < self.max_replan_attempts:
            attempts += 1
            attempt_conflicts = list(remaining)
            attempt_results_start = len(serialized_results)
            states = {
                int(agv_id): AGVState(
                    agv_id=int(agv_id),
                    path=list(tl.path),
                    speed=float(tl.speed),
                    original_path=list(tl.path),
                    task_priority=self.task_priority_by_agv_id.get(int(agv_id), 1),
                )
                for agv_id, tl in timeline.timelines.items()
            }
            earliest = getattr(remaining, "earliest_conflict", None) or remaining[0]
            signature = (
                tuple(sorted(int(x) for x in getattr(earliest, "agv_ids", []))),
            )
            if signature == previous_signature:
                repeated_signature_count += 1
            else:
                previous_signature = signature
                repeated_signature_count = 0

            raw_results = None
            node_index = getattr(earliest, "time_info", {}).get("node_index")
            terminal_ids = [
                int(agv_id) for agv_id in getattr(earliest, "agv_ids", [])
                if int(agv_id) in states and len(states[int(agv_id)].path) == 1
            ]
            moving_ids = [
                int(agv_id) for agv_id in getattr(earliest, "agv_ids", [])
                if int(agv_id) in states and len(states[int(agv_id)].path) > 1
            ]
            if node_index is not None and terminal_ids and moving_ids:
                moving_id = moving_ids[0]
                moving_path = list(states[moving_id].path)
                conflict_start = float(earliest.time_info.get("conflict_start", 0.0))
                # Realtime timelines are already suffixes beginning at the
                # second RMS lock.  A reroute must therefore start at suffix
                # index 0; selecting a later conflict-time node would omit the
                # immutable lock anchor and be rejected during normalization.
                action_index = 0
                action_node = int(moving_path[action_index])
                action_occurrence = timeline._build_occ_list(moving_path)[action_index][1]
                try:
                    detour = replanner._reroute_between_anchors_avoid_forbidden(
                        action_node, int(moving_path[-1]), {int(node_index)}
                    )
                except Exception as exc:
                    detour = []
                    diagnostics.append(
                        f"replan attempt {attempts}: terminal detour unavailable: {exc}"
                    )
                if detour:
                    raw_results = [ReplanResult(
                        agv_id=moving_id,
                        priority="low",
                        strategy="reroute",
                        status="success",
                        feasible=True,
                        requested_strategy="reroute",
                        new_path=list(detour),
                        action_node=action_node,
                        action_occurrence=int(action_occurrence),
                        reason=(
                            "realtime terminal occupancy: existing A* detour "
                            f"avoids permanently occupied node {int(node_index)}"
                        ),
                        source_conflict_id=str(getattr(earliest, "conflict_id", "") or ""),
                        source_conflict_agv_ids=[int(x) for x in earliest.agv_ids],
                        conflict_start=conflict_start,
                    )]
                    diagnostics.append(
                        f"replan attempt {attempts}: AGV{moving_id} uses existing A* detour "
                        f"around terminal node {int(node_index)}"
                    )
            if raw_results is None and repeated_signature_count >= 2:
                try:
                    high_id, low_id, high_at, low_at = replanner.determine_priority_at_conflict_time(
                        earliest, states
                    )
                    low_path = list(states[int(low_id)].path)
                    # Every path in this realtime TimelineEngine begins at its
                    # second locked node.  Preserve the two-lock prefix by
                    # routing from that exact absolute-time boundary.
                    low_action_index = 0
                    low_action_node = int(low_path[low_action_index])
                    low_action_occ = timeline._build_occ_list(low_path)[low_action_index][1]
                    avoid_node = earliest.time_info.get("node_index") if isinstance(earliest.time_info, dict) else None
                    detour = []
                    detour_agv_id = int(low_id)
                    if avoid_node is not None and int(avoid_node) != int(low_path[-1]):
                        try:
                            detour = replanner._reroute_between_anchors_avoid_forbidden(
                                low_action_node, int(low_path[-1]), {int(avoid_node)}
                            )
                        except Exception:
                            detour = []
                    if not detour and avoid_node is not None and int(high_id) in states:
                        alternate_path = list(states[int(high_id)].path)
                        if len(alternate_path) > 1 and int(avoid_node) != int(alternate_path[-1]):
                            alternate_index = 0
                            alternate_node = int(alternate_path[alternate_index])
                            alternate_occ = timeline._build_occ_list(alternate_path)[alternate_index][1]
                            try:
                                detour = replanner._reroute_between_anchors_avoid_forbidden(
                                    alternate_node, int(alternate_path[-1]), {int(avoid_node)}
                                )
                            except Exception:
                                detour = []
                            if detour:
                                detour_agv_id = int(high_id)
                                low_action_node = alternate_node
                                low_action_occ = alternate_occ
                    if detour:
                        forced = ReplanResult(
                            agv_id=detour_agv_id, priority="low", strategy="reroute",
                            status="success", feasible=True, requested_strategy="reroute",
                            new_path=list(detour), action_node=low_action_node,
                            action_occurrence=int(low_action_occ),
                            reason=(
                                "realtime repeated wait upgraded to existing A* detour "
                                f"around node {int(avoid_node)}"
                            ),
                        )
                    else:
                        forced = replanner.generate_local_reroute_plan(
                            s=states[int(low_id)],
                            st_low=low_at,
                            priority="low",
                            reason="realtime repeated wait upgraded to existing local reroute",
                            high_agv=states[int(high_id)],
                            conflict=earliest,
                            require_high_pass_yield_before_resume=False,
                            strict_action_node_pass=False,
                        )
                    if (
                        str(getattr(forced, "status", "")).lower() == "success"
                        and str(getattr(forced, "strategy", "")).lower() == "reroute"
                    ):
                        forced.source_conflict_id = str(getattr(earliest, "conflict_id", "") or "")
                        forced.source_conflict_agv_ids = [int(x) for x in earliest.agv_ids]
                        forced.conflict_start = float(earliest.time_info.get("conflict_start", 0.0))
                        raw_results = [forced]
                        diagnostics.append(
                            f"replan attempt {attempts}: repeated wait upgraded to local reroute for AGV{low_id}"
                        )
                except Exception as exc:
                    diagnostics.append(
                        f"replan attempt {attempts}: local reroute upgrade unavailable: {exc}"
                    )
            if raw_results is None:
                raw_results = replanner.replan_all(remaining, states)
            # Terminal/unlock windows can be +inf.  Infinite waits are not
            # executable in a rolling simulation, so cap them to one safety
            # interval before TimelineEngine performs its normal normalization.
            for raw in raw_results or []:
                strategy, _status, is_success, _is_failed = parse_replan_semantics(raw)
                if not is_success or strategy != "wait":
                    continue
                ws = getattr(raw, "wait_start_time", None)
                we = getattr(raw, "wait_end_time", None)
                if ws is not None and we is not None and math.isfinite(float(ws)) and math.isfinite(float(we)):
                    continue
                conflict_start = getattr(raw, "conflict_start", None)
                start = float(conflict_start) if conflict_start is not None and math.isfinite(float(conflict_start)) else 0.0
                setattr(raw, "wait_start_time", start)
                setattr(raw, "wait_end_time", start + self.safety_interval)
                setattr(raw, "wait_time", self.safety_interval)
            successful = [r for r in (raw_results or []) if self._successful_motion_result(r)]
            if not successful:
                try:
                    high_id, low_id, _high_at, low_at = replanner.determine_priority_at_conflict_time(
                        earliest, states
                    )
                    low_path = list(states[int(low_id)].path)
                    action_index = int(low_at.path_index)
                    if low_at.current_position_type == "edge":
                        action_index += 1
                    action_index = max(0, min(action_index, len(low_path) - 1))
                    action_node = int(low_path[action_index])
                    action_occ = timeline._build_occ_list(low_path)[action_index][1]
                    info = earliest.time_info if isinstance(earliest.time_info, dict) else {}
                    high_window = (
                        info.get("agv1_window")
                        if int(info.get("agv1_id", high_id)) == int(high_id)
                        else info.get("agv2_window")
                    )
                    conflict_start = float(info.get("conflict_start", 0.0))
                    high_end = float(high_window[1]) if high_window and len(high_window) == 2 else conflict_start
                    start_t = max(conflict_start, float(timeline.timelines[int(low_id)].arrival_times[action_index]))
                    end_t = max(start_t + self.safety_interval, high_end + self.safety_interval)
                    fallback_wait = replanner.generate_wait_plan(
                        s=states[int(low_id)],
                        priority="low",
                        action_node=action_node,
                        start_t=start_t,
                        end_t=end_t,
                        reason="realtime fallback: existing wait plan after primary strategy failed",
                        action_occurrence=int(action_occ),
                    )
                    fallback_wait.source_conflict_id = str(getattr(earliest, "conflict_id", "") or "")
                    fallback_wait.source_conflict_agv_ids = [int(x) for x in earliest.agv_ids]
                    fallback_wait.conflict_start = conflict_start
                    raw_results = [fallback_wait]
                    successful = [fallback_wait]
                    diagnostics.append(
                        f"replan attempt {attempts}: primary result unavailable; existing wait plan used for AGV{low_id}"
                    )
                except Exception as exc:
                    diagnostics.append(
                        f"replan attempt {attempts}: existing AGVReplanner returned no executable result: {exc}"
                    )
                    break
            try:
                detector.update_pair_gate_by_replan_results(remaining, raw_results)
            except Exception as exc:
                diagnostics.append(f"replan attempt {attempts}: pair gate update warning: {exc}")
            timeline.apply_replan_results(
                raw_results, default_node_stay_time=self.node_stay_time
            )
            for raw in raw_results:
                agv_id = int(getattr(raw, "agv_id", raw.get("agv_id") if isinstance(raw, dict) else -1))
                suffix_path = list(timeline.get_agv_path(agv_id))
                serialized_results.append(
                    self._serialize_replan_result(
                        raw,
                        int(execution_start_by_agv.get(agv_id, 0)),
                        suffix_path,
                    )
                )

            ids = sorted(timeline.timelines)
            remaining = detector.detect_conflicts(
                all_paths=[timeline.get_agv_path(agv_id) for agv_id in ids],
                agv_speeds=[timeline.timelines[agv_id].speed for agv_id in ids],
                agv_ids=ids,
                node_stay_time=self.node_stay_time,
                safety_interval=self.safety_interval,
                rebuild_timeline=False,
            ) if ids else []
            diagnostics.append(
                f"replan attempt {attempts}: post-commit remaining conflicts={len(remaining)}"
            )
            if (
                iteration_trace is not None
                and len(iteration_trace) < REPLAN_TRACE_MAX_ITERATIONS
            ):
                iteration_trace.append({
                    "phase": "CONFLICT",
                    "attempt": attempts,
                    "conflict_count": len(attempt_conflicts),
                    "conflicts": [
                        self._serialize_conflict(conflict, node_names)
                        for conflict in attempt_conflicts[:REPLAN_TRACE_MAX_CONFLICTS]
                    ],
                    "replan_results": list(serialized_results[attempt_results_start:]),
                    "remaining_conflict_count": len(remaining),
                })

        self._commit_replanned_timelines(timeline, execution_start_by_agv)
        return remaining, serialized_results, attempts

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

        algorithm_log(
            f"[REALTIME #{result.snapshot_seq}] 冲突涉及AGV: {conflict_agvs}"
        )
        algorithm_log(
            f"[REALTIME #{result.snapshot_seq}] 实际重规划AGV: {changed_agvs}"
        )

        for conflict in result.conflicts:
            evidence = conflict.get("window_evidence") or {}
            algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 冲突类型={conflict.get('type')} "
                f"位置={conflict.get('location')} AGV={conflict.get('agv_ids', [])}"
            )
            if evidence:
                algorithm_log(
                    f"[REALTIME #{result.snapshot_seq}] "
                    f"时间窗1={evidence.get('agv1_window')} "
                    f"时间窗2={evidence.get('agv2_window')} "
                    f"重叠时间窗={evidence.get('overlap')} "
                    f"持续时间={float(evidence.get('duration', 0.0)):.3f}s"
                )

        if result.decision == "REPLAN_SUCCESS":
            algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 重规划成功: decision={result.decision}"
            )
        elif result.decision in ("REPLAN_FAILED", "ERROR"):
            algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 重规划失败: decision={result.decision}",
                level=40,
            )
        else:
            algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] 无需执行重规划: decision={result.decision}"
            )
        for item in result.replan_results:
            agv_id = item.get("agv_id")
            algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] AGV{agv_id} "
                f"重规划路径: {item.get('new_path', [])} "
                f"strategy={item.get('strategy')} status={item.get('status')}"
            )
        for agv_id in changed_agvs:
            algorithm_log(
                f"[REALTIME #{result.snapshot_seq}] AGV{agv_id} "
                f"最终路径: {result.execution_paths.get(int(agv_id), [])}"
            )

    @staticmethod
    def _replan_stamp() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    def _detail_node_names(self) -> List[str]:
        for candidate in (
            getattr(self, "source_map_data", None),
            getattr(getattr(self, "timeline_engine", None), "map_data", None),
        ):
            if isinstance(candidate, dict):
                names = candidate.get("node_names")
                if names:
                    return list(names)
        return []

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
        replan_realtime_log(block)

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
        node_names = self._detail_node_names()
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
                    f"  baseline路径: {self._detail_path(baseline, node_names)}"
                )
            execution = (result.execution_paths or {}).get(int(agv_id))
            if execution is not None:
                lines.append(
                    f"  当前执行路径: {self._detail_path(execution, node_names)}"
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

    def _repair_forbidden_edges_before_timeline(
        self,
        agv_infos: List[Dict[str, Any]],
        map_data: Dict[str, Any],
        diagnostics: List[str],
    ) -> List[ReplanResult]:
        """Repair disabled directed edges before strict timeline validation."""
        reachable = np.asarray(map_data["reachable"])
        edge_enabled = np.asarray(map_data["edge_enabled"])
        replanner = AGVReplanner(
            map_data,
            safety_interval=self.safety_interval,
            node_stay_time=self.node_stay_time,
        )
        max_repairs = max(16, int(map_data.get("node_count", 0)) * 2)
        repair_count = 0
        results: List[ReplanResult] = []

        for info in agv_infos:
            agv_id = int(info["id"])
            while True:
                path = [int(node) for node in (info.get("path", []) or [])]
                hit = next((
                    (index, int(path[index]), int(path[index + 1]))
                    for index in range(len(path) - 1)
                    if int(path[index]) != int(path[index + 1])
                    and bool(reachable[int(path[index]), int(path[index + 1])])
                    and not bool(edge_enabled[int(path[index]), int(path[index + 1])])
                ), None)
                if hit is None:
                    break
                repair_count += 1
                if repair_count > max_repairs:
                    raise RMSInputError(
                        "forbidden-edge repair exceeded its bounded attempt limit"
                    )
                edge_index, start_node, end_node = hit
                state = AGVState(
                    agv_id=agv_id,
                    path=path,
                    speed=float(info.get("speed", 1.0)),
                    original_path=path[:],
                    task_priority=self.task_priority_by_agv_id.get(agv_id, 1),
                )
                conflict = ConflictDetail(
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
                )
                result = replanner.handle_forbidden_zone_conflict(
                    conflict, {agv_id: state}
                )
                _, _, success, _ = parse_replan_semantics(result)
                if not success or not result.new_path or list(result.new_path) == path:
                    raise RMSInputError(
                        f"AGV{agv_id}: cannot reroute disabled directed edge "
                        f"{start_node}->{end_node}: {result.reason}"
                    )
                info["path"] = list(result.new_path)
                results.append(result)
                diagnostics.append(
                    f"AGV{agv_id}: rerouted disabled directed edge "
                    f"{start_node}->{end_node} before timeline rebuild"
                )
        return results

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

    def _repair_forbidden_nodes_before_timeline(
        self,
        agv_infos: List[Dict[str, Any]],
        map_data: Dict[str, Any],
        diagnostics: List[str],
    ) -> List[ReplanResult]:
        """Reroute paths that cross disabled nodes before strict validation.

        Forbidden nodes are a spatial hard constraint: rerouting is mandatory,
        waiting is never accepted, and an unrepairable path fails the snapshot.
        """
        node_enabled = np.asarray(map_data["node_enabled"])
        node_count = int(map_data.get("node_count", node_enabled.shape[-1]))
        replanner = AGVReplanner(
            map_data,
            safety_interval=self.safety_interval,
            node_stay_time=self.node_stay_time,
            region_index=self._forbidden_region_index(map_data),
        )
        max_repairs = max(16, node_count * 2)
        repair_count = 0
        results: List[ReplanResult] = []

        for info in agv_infos:
            agv_id = int(info["id"])
            while True:
                path = [int(node) for node in (info.get("path", []) or [])]
                hit = next((
                    index
                    for index, node in enumerate(path)
                    if 0 <= node < node_count and int(node_enabled[0, node]) != 1
                ), None)
                if hit is None:
                    break
                repair_count += 1
                if repair_count > max_repairs:
                    raise RMSInputError(
                        "forbidden-node repair exceeded its bounded attempt limit"
                    )
                node_index = int(path[hit])
                state = AGVState(
                    agv_id=agv_id,
                    path=path,
                    speed=float(info.get("speed", 1.0)),
                    original_path=path[:],
                    task_priority=self.task_priority_by_agv_id.get(agv_id, 1),
                )
                conflict = ConflictDetail(
                    type=ConflictType.FORBIDDEN_ZONE,
                    agv_ids=[agv_id],
                    location=f"node {node_index}",
                    severity=9,
                    time_info={
                        "agv_id": agv_id,
                        "node_index": node_index,
                        "forbidden_segment": [int(hit), int(hit)],
                        "conflict_start": float(info.get("release_time", 0.0)),
                    },
                    description="realtime path uses a newly disabled node",
                )
                result = replanner.handle_forbidden_zone_conflict(
                    conflict, {agv_id: state}
                )
                _, _, success, _ = parse_replan_semantics(result)
                repaired = self._collapse_adjacent_duplicates(result.new_path)
                if not success or not repaired or repaired == path:
                    raise RMSInputError(
                        f"AGV{agv_id}: cannot reroute disabled node {node_index}: "
                        f"{result.reason}"
                    )
                encoding_ok, encoding_error = TimelineEngine._validate_stationary_wait_encoding(
                    repaired
                )
                if not encoding_ok:
                    raise RMSInputError(
                        f"AGV{agv_id}: cannot reroute disabled node {node_index}: "
                        f"{encoding_error}"
                    )
                info["path"] = list(repaired)
                result.new_path = list(repaired)
                results.append(result)
                diagnostics.append(
                    f"AGV{agv_id}: rerouted disabled node {node_index} "
                    "before timeline rebuild"
                )
        return results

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
        base_url = os.getenv("RDS_BASE_URL", DEFAULT_RDS_BASE_URL).strip()
        if os.getenv("RDS_CALLBACK_DISABLED", "0") == "1" or not base_url:
            diagnostics.append(
                "replan start notify skipped: RDS callback is disabled or unconfigured"
            )
            trace_step(
                "2.3.4 开始通知跳过",
                ok=False,
                reason="RDS 回调被禁用或未配置",
            )
            return None
        try:
            affected = sorted({int(agv_id) for agv_id in affected_agv_ids})
        except Exception as exc:
            diagnostics.append(f"replan start notify: cannot read affected ids: {exc}")
            trace_step("2.3.4 开始通知跳过", ok=False, reason=f"无法读取受影响 AGV: {exc}")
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
                trace_step(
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
            trace_step("2.3.4 开始通知跳过", ok=False, reason="机器人名重复")
            return None
        safe_phase = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(phase)
        )[:16] or "CONFLICT"
        # snapshot_seq is process-local and restarts from zero, so it cannot by
        # itself satisfy the contract's globally-unique passive taskId rule.
        # Keep the readable prefix used by existing diagnostics and append a
        # random identity.  Retries still reuse this exact taskId because it is
        # created once before notify_start_planning() enters its retry loop.
        task_id = f"RT_{self.snapshot_seq}_{safe_phase}_{uuid4().hex}"
        try:
            result = notify_start_planning(task_id=task_id, robot_ids=robot_ids)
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
    def _replan_boundary_node(realtime_input, agv_id: int) -> Optional[int]:
        """站点锁（重规划边界）节点，即本次可重规划段的第一个节点。"""
        suffix_by_agv = getattr(realtime_input, "replan_path_by_agv_id", None) or {}
        suffix = list(suffix_by_agv.get(int(agv_id), []) or [])
        return int(suffix[0]) if suffix else None

    def _replan_inner_results(
        self,
        realtime_input,
        agv_ids,
        *,
        expected_robot_ids=None,
        frozen_boundaries_by_agv=None,
        return_start_index_by_agv=None,
    ) -> List[Dict[str, Any]]:
        """Active-style 2.3.5 inner result list for internally replanned robots.

        The returned range starts at the site-lock boundary (second lock), not
        at the AGV's execution start: only the suffix after that lock may be
        replanned, while the frozen prefix is already committed/executed.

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
            full_path = list(self.execution_paths_by_agv.get(int(agv_id), []) or [])
            if not robot:
                raise RMSInputError(
                    f"AGV{agv_id}: passive result has no RMS robotName mapping"
                )
            if not full_path:
                raise RMSInputError(
                    f"AGV{agv_id}: success passive result path must not be empty"
                )
            # 只有站点锁（重规划边界）之后的段参与本次重规划，因此回执只覆盖该段：
            # 锁点之前的前缀已冻结/已执行，不能作为重规划结果回给 RMS。
            start = int((return_start_index_by_agv or {}).get(int(agv_id), 0) or 0)
            if not 0 <= start < len(full_path):
                start = 0
            lock_node = self._replan_boundary_node(realtime_input, int(agv_id))
            if lock_node is not None and int(full_path[start]) != int(lock_node):
                candidates = [
                    index for index in range(start, len(full_path))
                    if int(full_path[index]) == int(lock_node)
                ]
                if candidates:
                    start = int(candidates[0])
            path = full_path[start:]
            frozen = frozen_boundaries_by_agv.get(int(agv_id))
            if frozen is not None and (not path or (int(path[0]), int(path[-1])) != tuple(frozen)):
                raise RMSInputError(f"AGV{agv_id}: passive result does not match the post-ACK boundary {frozen}")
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
            steps: List[Dict[str, Any]] = []
            i = 0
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
    ) -> Optional[int]:
        """2.3.5 final callback for the acknowledged realtime planning session.

        Only fires when RDS is configured and callbacks are enabled; failures
        are recorded in diagnostics and never break realtime processing.
        """
        base_url = os.getenv("RDS_BASE_URL", DEFAULT_RDS_BASE_URL).strip()
        if os.getenv("RDS_CALLBACK_DISABLED", "0") == "1" or not base_url:
            trace_step(
                "2.3.5 结果回调跳过",
                ok=False,
                reason="RDS 回调被禁用或未配置",
            )
            return None
        try:
            results = []
            if status == "success":
                results = self._replan_inner_results(
                    realtime_input,
                    agv_ids,
                    expected_robot_ids=robot_ids,
                    frozen_boundaries_by_agv=frozen_boundaries_by_agv,
                    return_start_index_by_agv=return_start_index_by_agv,
                )
                if return_start_index_by_agv:
                    diagnostics.append(
                        "2.3.5 回执范围=站点锁（重规划边界）起的可重规划段；起点下标: "
                        + ", ".join(
                            f"AGV{int(agv_id)}->{int(index)}"
                            for agv_id, index in sorted(return_start_index_by_agv.items())
                        )
                    )
                if not results:
                    diagnostics.append(
                        "2.3.5 replan callback skipped: no encodable replanned path"
                    )
                    trace_step(
                        "转换层输出转换失败",
                        ok=False,
                        reason="无可编码的重规划路径",
                    )
                    return None
            payload = build_callback_payload(
                status=status,
                task_id=task_id,
                processing_time=processing_time,
                inner_results=results,
            )
            trace_step(
                "转换层输出转换成功",
                ok=True,
                robots=len(results),
                taskId=task_id,
            )
            trace_step(
                "→ 2.3.5 POST /pathPlanning/getPathPlanningTask",
                ok=None,
                taskId=task_id,
                status=status,
                robots=robot_ids,
            )
            import httpx
            with httpx.Client(timeout=5.0) as client:
                response = client.post(
                    base_url + "/pathPlanning/getPathPlanningTask", json=payload
                )
            response.raise_for_status()
            if response.json().get('code') != 200:
                raise ValueError('RMS did not acknowledge result persistence with code=200')
            trace_step(
                "← 2.3.5 应答",
                ok=200 <= response.status_code < 300,
                http=response.status_code,
                taskId=task_id,
            )
            diagnostics.append(
                f"2.3.5 replan callback sent: agv={sorted({int(a) for a in agv_ids})} "
                f"http={response.status_code}"
            )
            if status == 'success':
                ids = set(agv_ids)
                context = self.source_map_data['rms_context']
                context['deferred_region_waits'] = (
                    [record for record in context.get('deferred_region_waits', []) if record['agv'] not in ids]
                    + [record for record in getattr(self, '_calculated_resource_waits', []) if record['agv'] in ids])
            return response.status_code
        except Exception as exc:
            trace_step(
                "← 2.3.5 应答", ok=False, error=f"{type(exc).__name__}: {exc}"
            )
            diagnostics.append(f"2.3.5 replan callback failed (non-fatal): {exc}")
            return None

    def _replan_key_data(self, payload: dict, agv_ids) -> Dict[str, Any]:
        """Return the four agreed inputs used to reconfirm calculated robotIds."""
        data = payload['data']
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
        return {
            'controlAreas': stable_records(data['controlAreas']),
            'forbiddenArea': {
                'forbiddenPoints': tuple(sorted(set(forbidden['forbiddenPoints']))),
                'forbiddenPaths': stable_records(forbidden['forbiddenPaths']),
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
        original_timeline_engine = self.timeline_engine
        # Captured for the dedicated replan-detail log: how the AGVs looked
        # before any forbidden/deadlock repair ran.
        initial_suffix_by_agv: Dict[int, List[int]] = {}
        initial_runtime_paths: Dict[int, List[int]] = {}
        replan_iterations: List[Dict[str, Any]] = []
        try:
            realtime_input = to_internal_realtime(
                payload,
                snapshot_received_at=float(received_at),
                planning_time_context=self.planning_time_context,
                node_stay_time=self.node_stay_time,
            )
            diagnostics.extend(realtime_input.map_data.get("rms_context", {}).get("diagnostics", []) or [])
            candidate = getattr(self, '_replan_scope_candidate', None)
            region_change_before = None
            if pending is None and candidate is not None:
                self._replan_scope_candidate = None
                if candidate['key_data'] == self._replan_key_data(payload, candidate['agv_ids']):
                    # Save the confirmed frame before RMS freezes the robots.
                    confirmed_payload = deepcopy(payload)
                    pending = self._notify_replan_start(
                        realtime_input, candidate['agv_ids'], diagnostics,
                        phase=candidate['phase'],
                    )
                    if pending is not None:
                        pending['payload'] = confirmed_payload
                        pending['received_at'] = float(received_at)
                        diagnostics.append('key data unchanged; formal planning uses the saved notification snapshot')
                else:
                    diagnostics.append('key data changed; recompute robot scope with this snapshot')
                    region_change_before = candidate.get('region_change_before')
            from rms_execution_timeline import apply_parked_locks
            context = realtime_input.map_data['rms_context']
            stationary_locks = {
                realtime_input.map_data['node_names'][path[0]]: context['robot_name_by_agv_id'][agv]
                for agv, path in realtime_input.runtime_paths_by_agv_id.items() if len(path) == 1
            }
            stationary_locks.update({
                agent['startPoint']: agent['robotName']
                for agent in payload['data']['agents']
                if agent['startPoint'] == agent['endPoint']
                and not payload['data']['runningTaskMap'].get(agent['robotName'])
                and not payload['data']['navTaskQueueMap'].get(agent['robotName'])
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
            apply_parked_locks(realtime_input.map_data, stationary_locks=stationary_locks)
            # Keep execution-position tracking, but do not estimate motion speed.
            speeds = {}
            observations = {}
            for agv_id in realtime_input.map_data.get("rms_context", {}).get("robot_name_by_agv_id", {}):
                agv_id = int(agv_id)
                speeds[agv_id] = 1.0
                observation = self.speed_estimator._observation(
                    agv_id, realtime_input, float(received_at),
                    list(self.execution_paths_by_agv.get(agv_id, []) or []),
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
                info['rms_execution_profile']['origin'] = float(received_at)
                from rms_execution_timeline import boundary_eta
                info['replan_start_time'] = boundary_eta(info['rms_execution_profile'], speed)
                realtime_input.replan_start_time_by_agv_id[agv_id] = info['replan_start_time']
                info["release_time"] = float(received_at)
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
                    f"snapshot_time_origin={received_at:.3f}s; full issued prefix participates"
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
            if pending is None and not forbidden_conflicts:
                timeline = TimelineEngine(realtime_input.map_data, occupy_ahead=self.occupy_ahead)
                self._seed_execution_constraints(timeline, agv_infos, observations)
                timeline.build_initial(agv_infos, node_stay_time=self.node_stay_time, preserve_ledgers=True)
                self.timeline_engine = timeline
                detector = ConflictDetector(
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

                baseline_aligned = bool(ids) and all(
                    self.execution_paths_by_agv.get(agv_id) == self.baseline_paths_by_agv.get(agv_id)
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
            if pending is None:
                from rms_execution_timeline import region_replan_triggers
                resource_triggers = region_replan_triggers(
                    self, realtime_input, timeline, payload,
                    previous_areas=region_change_before,
                )
                conflicts.extend(resource_triggers)
                diagnostics.extend('resource trigger: ' + trigger.description for trigger in resource_triggers)
            detected_conflicts = list(conflicts)
            replan_triggers = forbidden_conflicts + detected_conflicts
            pre_replan_timeline = deepcopy(timeline)
            replan_attempts = 0
            conflict_replan_results: List[Dict[str, Any]] = []
            if (conflicts or forbidden_conflicts or pending is not None) and self.execute_replan:
                formal_started = pending is not None
                diagnostics.append('planning phase: ' + ('FORMAL' if formal_started else 'ROBOT_SCOPE'))
                timeline, full_results, replan_attempts = self._run_complete_planning(
                    realtime_input, agv_infos, execution_start_by_agv, diagnostics, replan_iterations,
                    planning_agv_ids=pending['agv_ids'] if pending is not None else None)
                self.timeline_engine = timeline
                conflicts = []  # The complete solver verifies its final conflict set.
                conflict_replan_results = [self._serialize_replan_result(
                    result, execution_start_by_agv.get(int(result.agv_id), 0),
                    list(result.new_path or [])) for result in full_results]
                internal_replan_results.extend(conflict_replan_results)

            changed_agv_ids = self._changed_nav_result_agv_ids(agv_infos, timeline)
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

            selected_timeline: Optional[TimelineEngine] = pre_replan_timeline
            if pending is not None:
                # ACK fixes the scope; the saved frame supplies the execution boundary.
                decision = 'REPLAN_SUCCESS'
                needs_replan = False
                changed_agv_ids = set(pending['agv_ids'])
                boundaries = {
                    agv: (int(realtime_input.replan_path_by_agv_id[agv][0]),
                          int(realtime_input.replan_path_by_agv_id[agv][-1]))
                    for agv in pending['agv_ids']
                }
                return_indices = {
                    agv: int(execution_start_by_agv[agv]) + int(realtime_replan_boundary_by_agv[agv])
                    for agv in pending['agv_ids']
                }
                self._commit_replanned_timelines(timeline, execution_start_by_agv, pending['agv_ids'])
                self.timeline_engine = timeline
                selected_timeline = timeline
                callback_http = self._send_internal_replan_callback(
                    realtime_input, pending['agv_ids'], pending['robot_ids'], boundaries,
                    task_id=pending['task_id'],
                    processing_time=f"{int(round((time.time() - float(received_at)) * 1000))}ms",
                    diagnostics=diagnostics, return_start_index_by_agv=return_indices,
                )
                if callback_http is not None and 200 <= callback_http < 300:
                    self._frozen_snapshot_scope = None
                    self._snapshot_not_before = time.time()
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
                        'phase': phase,
                        'key_data': self._replan_key_data(payload, changed_agv_ids),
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
            if formal_started:
                failure_callback_http = self._send_internal_replan_callback(
                    realtime_input, pending['agv_ids'], pending['robot_ids'], {},
                    task_id=pending['task_id'], processing_time=f"{int(round((time.time() - float(received_at)) * 1000))}ms",
                    diagnostics=diagnostics, status="failed",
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


class RealtimeAnimationModule(AnimationModule):
    """AnimationModule-style replay with baseline, execution and realtime truth."""

    def __init__(
        self,
        map_data: Dict[str, Any],
        tasks_data: List[Dict[str, Any]],
        path_results: Dict[int, Dict[str, Any]],
        agv_to_task: Dict[int, int],
        baseline_paths_by_agv: Dict[int, List[int]],
        baseline_timeline: TimelineEngine,
        history: List[RealtimeMonitorResult],
        dt: float = 0.2,
    ):
        super().__init__(
            map_data=map_data, tasks_data=tasks_data, path_results=path_results,
            agv_to_task=agv_to_task, conflicts=[], replan_results=[],
            iteration_logs=[], dt=dt, timeline_engine=baseline_timeline,
        )
        self.baseline_paths_by_agv = deepcopy(baseline_paths_by_agv)
        self.baseline_timeline = baseline_timeline
        self.history = list(history)
        if self.history and self.history[0].received_at > EPS:
            initial_states = {
                int(agv_id): {
                    "estimated_speed": float(baseline_timeline.timelines[int(agv_id)].speed),
                    "runtime_remaining_path": list(path),
                    "execution_path_index": 0,
                    "source_node": int(path[0]),
                    "target_node": int(path[1]) if len(path) > 1 else int(path[0]),
                    "distance": None,
                    "percentage": 0.0,
                    "position_type": "node",
                    "current_node": int(path[0]),
                    "current_edge": None,
                    "planned_position_type": "node",
                    "planned_node": int(path[0]),
                    "planned_edge": None,
                    "planned_edge_progress": None,
                }
                for agv_id, path in self.baseline_paths_by_agv.items() if path
            }
            self.history.insert(0, RealtimeMonitorResult(
                snapshot_seq=0,
                received_at=0.0,
                decision="EXECUTING",
                needs_replan=False,
                realtime_states=initial_states,
                conflicts=[],
                replan_results=[],
                baseline_paths=deepcopy(self.baseline_paths_by_agv),
                execution_paths=deepcopy(self.baseline_paths_by_agv),
                node_windows={}, edge_windows={}, diagnostics=[], payload=None,
                metadata={"case": history[0].metadata.get("case", "-"), "completed_tasks": 0,
                          "total_tasks": len(self.baseline_paths_by_agv), "active_agvs": len(initial_states),
                          "idle_agvs": 0},
            ))
        self.min_time = self.history[0].received_at if self.history else 0.0
        self.max_time = max(
            (item.received_at for item in self.history), default=self.min_time + 1.0
        )
        self.time_points = np.arange(self.min_time, self.max_time + self.dt, self.dt)
        self.realtime_artists: Dict[int, Dict[str, Any]] = {}
        self.execution_lines: Dict[int, Any] = {}
        self.future_execution_lines: Dict[int, Any] = {}
        self.original_future_lines: Dict[int, Any] = {}
        self.conflict_highlights: List[Any] = []
        self.agv_colors: Dict[int, Any] = {}
        self.conflict_info_text = None

    def _snapshot_pair(self, t: float):
        if not self.history:
            return None, None, 0.0
        if t <= self.history[0].received_at:
            return self.history[0], self.history[0], 0.0
        for snapshot in self.history:
            if abs(t - snapshot.received_at) <= EPS:
                return snapshot, snapshot, 0.0
        for left, right in zip(self.history, self.history[1:]):
            if left.received_at < t < right.received_at:
                span = max(EPS, right.received_at - left.received_at)
                return left, right, max(0.0, min(1.0, (t - left.received_at) / span))
        return self.history[-1], self.history[-1], 0.0

    def _xy_from_state(self, state: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        if state.get("position_type") == "edge" and state.get("current_edge"):
            u, v = map(int, state["current_edge"])
            p = max(0.0, min(1.0, float(state.get("percentage") or 0.0) / 100.0))
            x1, y1 = self._position_to_xy(u)
            x2, y2 = self._position_to_xy(v)
            return x1 + (x2 - x1) * p, y1 + (y2 - y1) * p
        node = state.get("current_node")
        if node is None:
            node = state.get("source_node")
        return self._position_to_xy(int(node)) if node is not None else None

    def _route_position(
        self,
        path: List[int],
        state: Dict[str, Any],
    ) -> Optional[Tuple[float, int]]:
        """Convert an observable node/edge state to distance along its topology path."""
        if not path:
            return None
        cursor = max(0, min(int(state.get("execution_path_index", 0)), len(path) - 1))
        cumulative = 0.0
        for index in range(cursor):
            cumulative += max(EPS, self._edge_distance(int(path[index]), int(path[index + 1])))
        if state.get("position_type") == "edge" and state.get("current_edge") and cursor + 1 < len(path):
            u, v = map(int, state["current_edge"])
            if int(path[cursor]) != u or int(path[cursor + 1]) != v:
                candidates = [
                    index for index in range(cursor, len(path) - 1)
                    if int(path[index]) == u and int(path[index + 1]) == v
                ]
                if len(candidates) != 1:
                    return None
                for index in range(cursor, candidates[0]):
                    cumulative += max(EPS, self._edge_distance(int(path[index]), int(path[index + 1])))
                cursor = candidates[0]
            progress = max(0.0, min(1.0, float(state.get("percentage") or 0.0) / 100.0))
            cumulative += progress * max(EPS, self._edge_distance(u, v))
        return cumulative, cursor

    def _xy_at_route_distance(
        self,
        path: List[int],
        route_distance: float,
    ) -> Tuple[Tuple[float, float], int]:
        """Locate a scalar path distance on its exact node-to-node topology polyline."""
        remaining = max(0.0, float(route_distance))
        for index, (u, v) in enumerate(zip(path, path[1:])):
            edge_distance = max(EPS, self._edge_distance(int(u), int(v)))
            if remaining <= edge_distance + EPS:
                progress = max(0.0, min(1.0, remaining / edge_distance))
                x1, y1 = self._position_to_xy(int(u))
                x2, y2 = self._position_to_xy(int(v))
                return (x1 + (x2 - x1) * progress, y1 + (y2 - y1) * progress), index
            remaining -= edge_distance
        return self._position_to_xy(int(path[-1])), len(path) - 1

    def _interpolated_realtime_position(
        self,
        left: RealtimeMonitorResult,
        right: RealtimeMonitorResult,
        alpha: float,
        agv_id: int,
        left_state: Dict[str, Any],
        right_state: Dict[str, Any],
    ) -> Tuple[Optional[Tuple[float, float]], int]:
        """Interpolate between RMS snapshots along topology edges, never by a chord."""
        path = list(left.execution_paths.get(agv_id, self.baseline_paths_by_agv.get(agv_id, [])))
        left_route = self._route_position(path, left_state)
        right_route = self._route_position(path, right_state)
        if not path or left_route is None:
            return self._xy_from_state(left_state), int(left_state.get("execution_path_index", 0))
        if right is left or right_route is None or right_route[0] < left_route[0] - EPS:
            xy, cursor = self._xy_at_route_distance(path, left_route[0])
            return xy, cursor
        distance = left_route[0] + (right_route[0] - left_route[0]) * max(0.0, min(1.0, alpha))
        return self._xy_at_route_distance(path, distance)

    def _draw_path(self, path: List[int], **style):
        points = [self._position_to_xy(int(n)) for n in path]
        if len(points) >= 2:
            xs, ys = zip(*points)
            return self.ax.plot(xs, ys, **style)[0]
        return self.ax.plot([], [], **style)[0]

    def _init_realtime_artists(self):
        for idx, agv_id in enumerate(sorted(self.baseline_paths_by_agv)):
            color = self.task_colors[idx % len(self.task_colors)]
            self.agv_colors[agv_id] = color
            self.execution_lines[agv_id] = self._draw_path(
                [], color=color, linewidth=1.0,
                linestyle="-", alpha=0.80, zorder=3,
            )
            self.future_execution_lines[agv_id] = self._draw_path(
                [], color=color, linewidth=0.8,
                linestyle=":", alpha=0.45, zorder=2,
            )
            self.original_future_lines[agv_id] = self._draw_path(
                [], color="#777", linewidth=0.7,
                linestyle="--", alpha=0.35, zorder=1,
            )
            planned = self.ax.plot(
                [], [], marker="o", markersize=10, linestyle="None",
                markerfacecolor="none", markeredgecolor=color,
                markeredgewidth=1.8, alpha=0.65, zorder=7,
            )[0]
            actual = self.ax.plot([], [], marker="o", markersize=9, color=color,
                                  markeredgecolor="black", markeredgewidth=1.0, zorder=8)[0]
            label = self.ax.text(0, 0, f"AGV{agv_id}", fontsize=8, ha="center", va="bottom",
                                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75), zorder=9)
            self.realtime_artists[agv_id] = {
                "planned": planned,
                "actual": actual,
                "label": label,
            }

        legend = [
            Line2D([0], [0], color="#333", linewidth=1.2, label="Actual Traversed Path"),
            Line2D([0], [0], color="#777", linewidth=0.8, linestyle="--",
                   label="Original Planned Future"),
            Line2D([0], [0], color="#555", linewidth=0.8, linestyle=":",
                   label="Current Execution Future"),
            Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="#555",
                   linestyle="None", label="Original Planned Position"),
            Line2D([0], [0], marker="o", color="#555", linestyle="None", label="Actual Position"),
            Line2D([0], [0], marker="D", markerfacecolor="#FFD54F", markeredgecolor="#9A6B00",
                   linestyle="None", label="Second Locked Node"),
        ]
        self.ax.legend(
            handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1.0),
            fontsize=8, title="Animation Marks", title_fontsize=9, borderaxespad=0.0,
        )
        self.conflict_info_text = self.ax.text(
            1.01, 0.45, "", transform=self.ax.transAxes, ha="left", va="top",
            fontsize=8.2, linespacing=1.35, fontfamily="Microsoft YaHei",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F7F7F7", edgecolor="#888", alpha=0.96),
        )

    def _set_traversed_path(
        self,
        snapshot: RealtimeMonitorResult,
        agv_id: int,
        state: Dict[str, Any],
        actual_xy: Tuple[float, float],
        route_cursor: Optional[int] = None,
    ) -> None:
        """Draw only the immutable path prefix already travelled by this frame."""
        path = list(snapshot.execution_paths.get(agv_id, self.baseline_paths_by_agv.get(agv_id, [])))
        if not path:
            self.execution_lines[agv_id].set_data([], [])
            return
        cursor_value = state.get("execution_path_index", 0) if route_cursor is None else route_cursor
        cursor = max(0, min(int(cursor_value), len(path) - 1))
        points = [self._position_to_xy(int(node)) for node in path[:cursor + 1]]
        if not points or math.hypot(points[-1][0] - actual_xy[0], points[-1][1] - actual_xy[1]) > EPS:
            points.append(actual_xy)
        if len(points) < 2:
            self.execution_lines[agv_id].set_data([], [])
            return
        xs, ys = zip(*points)
        self.execution_lines[agv_id].set_data(xs, ys)

    def _set_future_paths(
        self,
        snapshot: RealtimeMonitorResult,
        agv_id: int,
        state: Dict[str, Any],
        actual_xy: Tuple[float, float],
        route_cursor: int,
    ) -> None:
        """Draw future paths from the exact algorithm/animation shared state."""
        execution = list(snapshot.execution_paths.get(agv_id, []))
        cursor = max(0, min(int(route_cursor), max(0, len(execution) - 1)))
        execution_points = [actual_xy]
        if execution:
            execution_points.extend(
                self._position_to_xy(int(node)) for node in execution[cursor + 1:]
            )
        if len(execution_points) >= 2:
            xs, ys = zip(*execution_points)
            self.future_execution_lines[agv_id].set_data(xs, ys)
        else:
            self.future_execution_lines[agv_id].set_data([], [])

        baseline = list(self.baseline_paths_by_agv.get(agv_id, []))
        if execution == baseline or not baseline:
            self.original_future_lines[agv_id].set_data([], [])
            return
        planned = self.baseline_timeline.locate_agv_at_time(
            int(agv_id), float(snapshot.received_at)
        )
        planned_index = max(0, min(int(planned.path_index), len(baseline) - 1))
        baseline_points = [self._position_to_xy(int(node)) for node in baseline[planned_index:]]
        if len(baseline_points) >= 2:
            xs, ys = zip(*baseline_points)
            self.original_future_lines[agv_id].set_data(xs, ys)
        else:
            self.original_future_lines[agv_id].set_data([], [])

    @staticmethod
    def _conflict_panel(snapshot: RealtimeMonitorResult) -> str:
        if not snapshot.conflicts:
            return (
                f"Case: {snapshot.metadata.get('case', '-')}\n"
                f"Global Time: {snapshot.received_at:.1f}s | Snapshot: {snapshot.snapshot_seq}\n"
                f"Completed: {snapshot.metadata.get('completed_tasks', 0)}/{snapshot.metadata.get('total_tasks', '-')}\n"
                f"Active: {snapshot.metadata.get('active_agvs', '-')} | Idle: {snapshot.metadata.get('idle_agvs', '-')}\n"
                "预测冲突：无\n"
                "决策：KEEP，继续运行"
            )
        lines = [
            f"Case: {snapshot.metadata.get('case', '-')}",
            f"Time: {snapshot.received_at:.1f}s | Snapshot: {snapshot.snapshot_seq}",
            f"Completed: {snapshot.metadata.get('completed_tasks', 0)}/{snapshot.metadata.get('total_tasks', '-')}",
            "CONFLICT DETECTED",
            "冲突类型 | 冲突AGV | 冲突位置 | 预测时间",
        ]
        max_rows = 10
        for conflict in snapshot.conflicts[:max_rows]:
            agv_ids = [int(value) for value in conflict.get("agv_ids", [])]
            pair = " <-> ".join(f"AGV{agv_id}" for agv_id in agv_ids) or "Unknown AGV"
            info = conflict.get("time_info", {})
            location = info.get("node_name") or conflict.get("location") or "unknown location"
            location = str(location).replace("\u2194", "<->").replace("边", "Edge ")
            evidence = conflict.get("window_evidence") or {}
            overlap = evidence.get("overlap", [])
            when = (
                f"t={float(overlap[0]):.2f}~{float(overlap[1]):.2f}s"
                if len(overlap) == 2 else "time unavailable"
            )
            conflict_type = str(conflict.get("type") or "unknown type")
            lines.append(f"- {conflict_type} | {pair} | {location} | {when}")
        if len(snapshot.conflicts) > max_rows:
            lines.append(f"- 另有 {len(snapshot.conflicts) - max_rows} 条冲突未显示")
        if snapshot.decision == "REPLAN_SUCCESS":
            actions = [
                f"AGV{item.get('agv_id')}:{item.get('strategy')}"
                for item in snapshot.replan_results
                if str(item.get("status", "")).lower() == "success"
                and str(item.get("strategy", "")).lower() in ("wait", "reroute")
            ]
            lines.extend([
                "Action: " + (", ".join(actions) or "AGVReplanner"),
                f"Replan attempts: {snapshot.metadata.get('replan_attempts', 0)}",
                "Post verify: 0 conflicts; execution continues",
            ])
        elif snapshot.decision == "REPLAN_FAILED":
            lines.extend([
                "Action: REPLAN FAILED",
                f"Remaining: {len(snapshot.metadata.get('post_replan_conflicts', []))}",
            ])
        else:
            lines.append("Action: external replan required")
        return "\n".join(lines)

    def _clear_conflicts(self):
        for artist in self.conflict_highlights:
            try:
                artist.remove()
            except Exception:
                pass
        self.conflict_highlights = []

    def _draw_conflict_state(self, snapshot: RealtimeMonitorResult):
        self._clear_conflicts()
        grouped = {}
        for conflict in snapshot.conflicts:
            info = conflict.get("time_info", {})
            if info.get("node_index") is not None:
                node = int(info["node_index"])
                key = ("node", node)
                grouped.setdefault(key, []).append(conflict)
                continue
            edge_text = info.get("edge_id")
            if edge_text:
                try:
                    first = str(edge_text).split(" vs ")[0]
                    u, v = map(int, first.split("-"))
                    key = ("edge", min(u, v), max(u, v))
                    grouped.setdefault(key, []).append(conflict)
                except Exception:
                    pass

        for group_index, (location_key, conflicts) in enumerate(grouped.items()):
            pairs = []
            for conflict in conflicts:
                pair = "-".join(str(int(agv_id)) for agv_id in conflict.get("agv_ids", []))
                if pair and pair not in pairs:
                    pairs.append(pair)
            pair_text = "\n".join(f"AGV {pair}" for pair in pairs) or "AGV ?"

            if location_key[0] == "node":
                node = int(location_key[1])
                x, y = self._position_to_xy(node)
                patch = Circle((x, y), radius=0.45, fill=False, edgecolor="red", linewidth=3, zorder=10)
                self.ax.add_patch(patch)
                self.conflict_highlights.append(patch)
                anchor = (x, y)
                label_text = pair_text
            else:
                u, v = int(location_key[1]), int(location_key[2])
                x1, y1 = self._position_to_xy(u)
                x2, y2 = self._position_to_xy(v)
                line = self.ax.plot(
                    [x1, x2], [y1, y2], color="red", linewidth=5,
                    alpha=0.65, zorder=10,
                )[0]
                self.conflict_highlights.append(line)
                anchor = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                label_text = pair_text

            x_offset = (-28, 0, 28)[group_index % 3]
            y_offset = 18 + 18 * (group_index % 2)
            annotation = self.ax.annotate(
                label_text,
                xy=anchor,
                xytext=(x_offset, y_offset),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="darkred",
                fontfamily="Microsoft YaHei",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="red", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="red", linewidth=1.0),
                zorder=12,
            )
            self.conflict_highlights.append(annotation)

        for agv_id, node in snapshot.metadata.get("second_locked_node_by_agv", {}).items():
            try:
                x, y = self._position_to_xy(int(node))
            except Exception:
                continue
            marker = self.ax.plot(
                [x], [y], marker="D", markersize=6, linestyle="None",
                markerfacecolor="#FFD54F", markeredgecolor="#9A6B00",
                alpha=0.75, zorder=6,
            )[0]
            self.conflict_highlights.append(marker)

    def _planned_position_xy(self, agv_id: int, t: float) -> Optional[Tuple[float, float]]:
        """Return the original active-planning position without drawing its route."""
        planned = self.baseline_timeline.locate_agv_at_time(int(agv_id), float(t))
        if planned.current_position_type == "edge" and planned.current_edge:
            u, v = map(int, planned.current_edge)
            x1, y1 = self._position_to_xy(u)
            x2, y2 = self._position_to_xy(v)
            progress = max(0.0, min(1.0, float(planned.edge_progress or 0.0)))
            return x1 + (x2 - x1) * progress, y1 + (y2 - y1) * progress
        if planned.current_node is not None:
            return self._position_to_xy(int(planned.current_node))
        return None

    def _update_realtime_frame(self, frame_index: int):
        t = float(self.time_points[frame_index])
        left, right, alpha = self._snapshot_pair(t)
        if left is None:
            return []
        for agv_id, artists in self.realtime_artists.items():
            planned_xy = self._planned_position_xy(agv_id, t)
            if planned_xy is None:
                artists["planned"].set_data([], [])
            else:
                artists["planned"].set_data([planned_xy[0]], [planned_xy[1]])
            a = left.realtime_states.get(agv_id)
            b = right.realtime_states.get(agv_id) if right else None
            xy, route_cursor = self._interpolated_realtime_position(
                left, right or left, alpha, agv_id, a or {}, b or a or {},
            )
            if xy is None:
                artists["actual"].set_data([], [])
                self.execution_lines[agv_id].set_data([], [])
                self.future_execution_lines[agv_id].set_data([], [])
                self.original_future_lines[agv_id].set_data([], [])
                continue
            artists["actual"].set_data([xy[0]], [xy[1]])
            affected = {
                int(value)
                for conflict in left.conflicts
                for value in conflict.get("agv_ids", [])
            }
            artists["actual"].set_markeredgecolor("red" if agv_id in affected else "black")
            artists["actual"].set_markeredgewidth(2.5 if agv_id in affected else 1.0)
            artists["label"].set_position((xy[0], xy[1] + 0.35))
            self._set_traversed_path(left, agv_id, a or {}, xy, route_cursor=route_cursor)
            self._set_future_paths(left, agv_id, a or {}, xy, route_cursor)
        self._draw_conflict_state(left)
        status = left.decision if left.conflicts else "SAFE"
        if self.conflict_info_text is not None:
            self.conflict_info_text.set_text(self._conflict_panel(left))
            self.conflict_info_text.set_color("darkred" if left.conflicts else "#176B3A")
        self.ax.set_title(
            f"AGV Realtime Digital Twin | t={t:.1f}s | "
            f"Snapshot #{left.snapshot_seq} | Status: {status}",
            fontsize=13, fontweight="bold", color="darkred" if left.conflicts else "#176B3A",
        )
        return []

    def build_animation(self):
        self.fig, self.ax = plt.subplots(figsize=(15, 8))
        self._draw_base_map()
        self._init_realtime_artists()
        self.anim = FuncAnimation(
            self.fig, self._update_realtime_frame, frames=len(self.time_points),
            interval=50, blit=False, repeat=False,
        )
        plt.tight_layout(rect=(0.0, 0.0, 0.76, 1.0))
        return self.anim


def _baseline_paths_from_context(context: Mapping[str, Any]) -> Dict[int, List[int]]:
    timeline = context["timeline_engine"]
    paths = {}
    for agv_id, task_id in context["agv_to_task"].items():
        path = timeline.get_agv_path(int(agv_id))
        if not path:
            path = list(context["path_results"].get(task_id, {}).get("path", []) or [])
        paths[int(agv_id)] = list(path)
    return paths


def run_realtime_demo(
    context: Mapping[str, Any],
    snapshot_interval: float = SNAPSHOT_INTERVAL,
    node_stay_time: float = NODE_STAY_TIME,
    safety_interval: float = 2.0,
    occupy_ahead: int = 2,
    random_seed: int = 42,
    conflict_demo_mode: bool = True,
    wall_clock_sleep: bool = False,
    enable_animation: bool = True,
    enable_speed_perturbation: bool = True,
    max_snapshots: int = 300,
    save_snapshots: bool = False,
    snapshot_dir: Optional[str] = None,
    video_path: Optional[str] = None,
    video_fps: int = 20,
    show_animation: bool = True,
) -> Dict[str, Any]:
    """Run virtual-time 2.3.3 pushes against the event-driven monitor."""
    baseline_paths_by_agv = deepcopy(_baseline_paths_from_context(context))
    execution_paths_by_agv = deepcopy(baseline_paths_by_agv)
    baseline_timeline = deepcopy(context["timeline_engine"])

    simulator = RealtimeSnapshotSimulator(
        map_data=context["map_data"],
        baseline_paths_by_agv=baseline_paths_by_agv,
        execution_paths_by_agv=execution_paths_by_agv,
        agv_to_task=context["agv_to_task"],
        robots_data=context.get("robots_data", []),
        baseline_timeline=baseline_timeline,
        node_stay_time=node_stay_time,
        random_seed=random_seed,
        conflict_demo_mode=conflict_demo_mode,
        enable_speed_perturbation=enable_speed_perturbation,
        lock_ahead_points=occupy_ahead,
    )
    monitor = RealtimeConflictMonitor(
        map_data=context["map_data"],
        baseline_paths_by_agv=baseline_paths_by_agv,
        execution_paths_by_agv=execution_paths_by_agv,
        agv_to_task=context["agv_to_task"],
        robots_data=context.get("robots_data", []),
        baseline_timeline=baseline_timeline,
        node_stay_time=node_stay_time,
        safety_interval=safety_interval,
        occupy_ahead=occupy_ahead,
    )

    virtual_time = float(snapshot_interval)
    last_payload = None
    snapshot_output_dir = None
    if save_snapshots:
        snapshot_output_dir = Path(snapshot_dir or "realtime_snapshots").resolve()
        snapshot_output_dir.mkdir(parents=True, exist_ok=True)
    if wall_clock_sleep:
        time.sleep(float(snapshot_interval))
    simulator.advance(float(snapshot_interval))
    for _ in range(max(1, int(max_snapshots))):
        last_payload = simulator.build_snapshot()
        if snapshot_output_dir is not None:
            suffix = f"{int(round(virtual_time)):03d}" if abs(virtual_time - round(virtual_time)) <= EPS else f"{virtual_time:07.2f}".replace(".", "_")
            snapshot_path = snapshot_output_dir / f"snapshot_t{suffix}.json"
            snapshot_path.write_text(
                json.dumps(last_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        result = monitor.handle_snapshot(last_payload, received_at=virtual_time)
        if result.decision == "ERROR":
            break
        if result.needs_replan:
            print(
                f"[SIMULATION STOPPED] snapshot={result.snapshot_seq}, "
                "future conflict detected; external replanning is required"
            )
            break
        simulator.apply_monitor_result(result)
        if simulator.all_finished():
            break
        if wall_clock_sleep:
            time.sleep(float(snapshot_interval))
        simulator.advance(float(snapshot_interval))
        virtual_time += float(snapshot_interval)
    else:
        print(f"[WARN] realtime demo reached max_snapshots={max_snapshots}")

    if enable_animation and monitor.history:
        animation = RealtimeAnimationModule(
            map_data=context["map_data"], tasks_data=context["tasks_data"],
            path_results=context["path_results"], agv_to_task=context["agv_to_task"],
            baseline_paths_by_agv=baseline_paths_by_agv,
            baseline_timeline=baseline_timeline, history=monitor.history,
        )
        animation.show(
            video_path=video_path,
            fps=video_fps,
            display=show_animation,
        )
    else:
        animation = None

    return {
        "baseline_paths_by_agv": baseline_paths_by_agv,
        "execution_paths_by_agv": deepcopy(monitor.execution_paths_by_agv),
        "history": monitor.history,
        "last_payload": last_payload,
        "monitor": monitor,
        "simulator": simulator,
        "animation": animation,
        "snapshot_dir": str(snapshot_output_dir) if snapshot_output_dir is not None else None,
        "video_path": str(Path(video_path).resolve()) if video_path is not None else None,
    }


def _run_active_planning_and_capture_context(
    max_iters: int = 8,
    rms_request_path: Optional[str] = None,
    enable_output: bool = True,
    quiet: bool = False,
    internal_planning_input: Optional[InternalPlanningInput] = None,
) -> Dict[str, Any]:
    """Run active planning and receive its explicit debugger-safe context."""
    from main import main as active_planning_main
    if quiet:
        import contextlib
        import io
        captured_output = io.StringIO()
        with contextlib.redirect_stdout(captured_output):
            context = active_planning_main(
                max_iters=max_iters,
                enable_animation=False,
                rms_request_path=rms_request_path,
                enable_output=enable_output,
                internal_planning_input=internal_planning_input,
            )
        if context is not None:
            context["active_planning_console_log"] = captured_output.getvalue()
    else:
        context = active_planning_main(
            max_iters=max_iters,
            enable_animation=False,
            rms_request_path=rms_request_path,
            enable_output=enable_output,
            internal_planning_input=internal_planning_input,
        )
    required = {
        "map_data", "tasks_data", "robots_data", "path_results",
        "agv_to_task", "agv_states", "timeline_engine", "iteration_logs",
    }
    missing = sorted(required.difference(context or {}))
    if missing:
        raise RuntimeError(
            "Active planning did not produce the realtime context: " + ", ".join(missing)
        )
    return context


def run_standalone_realtime_demo(
    max_iters: int = 8,
    snapshot_interval: float = SNAPSHOT_INTERVAL,
    node_stay_time: float = NODE_STAY_TIME,
    safety_interval: float = 2.0,
    occupy_ahead: int = 2,
    random_seed: int = 42,
    conflict_demo_mode: bool = True,
    wall_clock_sleep: bool = False,
    enable_animation: bool = True,
    enable_speed_perturbation: bool = True,
    max_snapshots: int = 300,
    save_snapshots: bool = False,
    snapshot_dir: Optional[str] = None,
    video_path: Optional[str] = "simulation_outputs/realtime_simulation.mp4",
    video_fps: int = 20,
    show_animation: bool = True,
) -> Dict[str, Any]:
    """Execute active planning, simulated RMS snapshots and visual replay."""
    print("\n" + "=" * 60)
    print("ACTIVE PLANNING -> REALTIME RMS 2.3.3 ROLLING MONITOR")
    print("=" * 60)
    context = _run_active_planning_and_capture_context(max_iters=max_iters)
    return run_realtime_demo(
        context=context,
        snapshot_interval=snapshot_interval,
        node_stay_time=node_stay_time,
        safety_interval=safety_interval,
        occupy_ahead=occupy_ahead,
        random_seed=random_seed,
        conflict_demo_mode=conflict_demo_mode,
        wall_clock_sleep=wall_clock_sleep,
        enable_animation=enable_animation,
        enable_speed_perturbation=enable_speed_perturbation,
        max_snapshots=max_snapshots,
        save_snapshots=save_snapshots,
        snapshot_dir=snapshot_dir,
        video_path=video_path,
        video_fps=video_fps,
        show_animation=show_animation,
    )


if __name__ == "__main__":
    run_standalone_realtime_demo(
        max_iters=8,
        snapshot_interval=SNAPSHOT_INTERVAL,
        node_stay_time=NODE_STAY_TIME,
        safety_interval=2.0,
        occupy_ahead=2,
        random_seed=42,
        conflict_demo_mode=True,
        wall_clock_sleep=False,
        enable_animation=True,
    )
