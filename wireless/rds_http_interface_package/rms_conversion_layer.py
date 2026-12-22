from __future__ import annotations

import json
import math
import re
import threading
from planner_core.dispatch_rules import select_current_task_status
from collections import defaultdict
from copy import deepcopy
from planner_core.snapshot import copy_snapshot
from planner_core.request_map import distinct_edges
from realtime_input import RealtimeMaps
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from rms_topology import DirectedStations, edge_node_keys, grouped_forbidden_paths, resolve_elevator_edges
from wireless.algorithm_logging import algorithm_log
from wireless.rds_http_interface_package.planner_config import allowed_area_types
try:
    from .planner_settings import NODE_STAY_TIME
except ImportError:  # Standalone HTTP package imports.
    from wireless.rds_http_interface_package.planner_settings import NODE_STAY_TIME


# Shared by active requests and realtime snapshots for this service lifetime.
# Never recycle an ID when a robot disappears from a snapshot: monitor history
# and execution timelines still refer to that ID.
_ROBOT_IDS: Dict[str, int] = {}
_ROBOT_IDS_LOCK = threading.Lock()


def robot_id_for_name(robot_name: str) -> int:
    with _ROBOT_IDS_LOCK:
        if robot_name not in _ROBOT_IDS:
            _ROBOT_IDS[robot_name] = len(_ROBOT_IDS) + 1
        return _ROBOT_IDS[robot_name]


REALTIME_FIELDS: Tuple[str, ...] = (
    "pathList",
    "agents",
    "controlAreas",
    "navTaskQueueMap",
    "runningTaskMap",
    "taskStatusMap",
    "lockedStations",
    "forbiddenArea",
    "robotForElevatorFSMMap",
)
ACTIVE_FIELDS: Tuple[str, ...] = REALTIME_FIELDS + ("robotRunDTOListMap",)
CONTROL_AREA_FIELDS = {
    "areaName", "mapName", "areaCenterPoint", "areaInfo",
    "areaContainPoints", "areaType", "occupiedStatus", "robotId",
}


ALLOWED_AREA_TYPES = allowed_area_types()

STEP_FIELDS = {
    "taskId", "startPoint", "endPoint", "totalCurveLength",
    "dispatched", "completed",
}
ROBOT_RUN_FIELDS = {"stationList", "priority"}
RMS_WAIT_LOCK_EPSILON = 0.001
RMS_WAIT_SLICE_SECONDS = 1.0


def split_wait_duration(duration: float) -> List[float]:
    """Encode a wait as self-loop tasks no longer than one second."""
    value = _finite(duration, "wait duration", nonnegative=True)
    if value <= 1e-9:
        return []
    whole = int(math.floor(value + 1e-9))
    result = [RMS_WAIT_SLICE_SECONDS] * whole
    remainder = value - whole * RMS_WAIT_SLICE_SECONDS
    if remainder > 1e-9:
        result.append(remainder)
    return result


class RMSInputError(ValueError):
    """Raised when an RMS request cannot be converted without guessing."""


@dataclass
class PlanningTimeContext:
    """Wall-clock origin plus the immutable, relative timing of an active plan.

    Wall-clock values are Unix epoch seconds.  Arrival/leave/unlock values stay
    in TimelineEngine's relative-second coordinate system.
    """

    plan_id: Optional[str]
    task_id: Optional[str]
    active_plan_origin_timestamp: Optional[float]
    active_plan_received_at: Optional[float]
    robot_name_by_agv_id: Dict[int, str] = field(default_factory=dict)
    original_path_by_agv_id: Dict[int, List[int]] = field(default_factory=dict)
    original_node_timing_by_agv_id: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    created_at: Optional[float] = None

    def record_original_timelines(self, timelines: Mapping[int, Any], map_data: Mapping[str, Any]):
        """Capture the first TimelineEngine result without importing that module."""
        node_names = list(map_data.get("node_names", []) or [])
        for raw_agv_id, timeline in timelines.items():
            agv_id = int(raw_agv_id)
            path = [int(node) for node in (getattr(timeline, "path", []) or [])]
            arrivals = list(getattr(timeline, "arrival_times", []) or [])
            leaves = list(getattr(timeline, "leave_times", []) or [])
            unlocks = list(getattr(timeline, "unlock_times", []) or [])
            occurrences: Dict[int, int] = defaultdict(int)
            records = []
            for index, node_id in enumerate(path):
                occurrences[node_id] += 1
                station = node_names[node_id] if 0 <= node_id < len(node_names) else None
                records.append({
                    "path_index": index,
                    "node_id": node_id,
                    "station_name": station,
                    "occurrence": occurrences[node_id],
                    "arrival_time": float(arrivals[index]) if index < len(arrivals) else None,
                    "leave_time": float(leaves[index]) if index < len(leaves) else None,
                    "unlock_time": float(unlocks[index]) if index < len(unlocks) else None,
                })
            self.original_path_by_agv_id[agv_id] = path
            self.original_node_timing_by_agv_id[agv_id] = records


@dataclass(frozen=True)
class InternalPlanningInput:
    """Stable input boundary consumed by the existing planning pipeline."""

    robots_data: List[Dict[str, Any]]
    tasks_data: List[Dict[str, Any]]
    map_data: Dict[str, Any]
    planning_time_context: Optional[PlanningTimeContext] = None

    def record_original_timelines(self, timelines: Mapping[int, Any]):
        if self.planning_time_context is None:
            raise RMSInputError("active plan has no PlanningTimeContext")
        self.planning_time_context.record_original_timelines(timelines, self.map_data)

    def print_debug(self):
        context = self.planning_time_context
        print("[ACTIVE_PLAN]")
        print(f"plan_origin_timestamp={getattr(context, 'active_plan_origin_timestamp', None)}")
        for agv_id, robot_name in sorted(
                (getattr(context, "robot_name_by_agv_id", {}) or {}).items()
        ):
            print(f"AGV={agv_id} robot={robot_name}")
            print(f"original path={getattr(context, 'original_path_by_agv_id', {}).get(agv_id, [])}")
            arrivals = [
                (item.get("path_index"), item.get("station_name"), item.get("occurrence"), item.get("arrival_time"))
                for item in getattr(context, "original_node_timing_by_agv_id", {}).get(agv_id, [])
            ]
            print(f"node arrival times={arrivals}")

    def as_planner_tuple(self):
        """Return the three collections consumed by the planning pipeline."""
        return self.robots_data, self.tasks_data, self.map_data


@dataclass(frozen=True)
class InternalRealtimeInput:
    """Runtime snapshot boundary consumed before timeline/replan integration."""

    robots_data: List[Dict[str, Any]]
    tasks_data: List[Dict[str, Any]]
    map_data: Dict[str, Any]
    runtime_paths_by_agv_id: Dict[int, List[int]]
    running_prefix_len_by_agv_id: Dict[int, int]
    task_status_by_agv_id: Dict[int, Dict[str, Any]]
    locked_stations_by_node: Dict[int, str]
    elevator_state_by_agv_id: Dict[int, int]
    realtime_edge_by_agv_id: Dict[int, Tuple[int, int]]
    realtime_edge_remaining_time_by_agv_id: Dict[int, float]
    realtime_blocked_status_by_agv_id: Dict[int, int]
    lock_terminal_index_by_agv_id: Dict[int, int]
    replan_start_index_by_agv_id: Dict[int, int]
    occupied_control_regions: Dict[int, str]
    snapshot_timestamp: Optional[float]
    aligned_snapshot_time: Optional[float]
    time_origin_timestamp: Optional[float]
    time_source_by_agv_id: Dict[int, str]
    second_locked_node_by_agv_id: Dict[int, int]
    second_locked_index_by_agv_id: Dict[int, int]
    replan_start_time_by_agv_id: Dict[int, float]
    original_anchor_time_by_agv_id: Dict[int, float]
    time_drift_by_agv_id: Dict[int, float]
    frozen_prefix_by_agv_id: Dict[int, List[int]]
    replan_path_by_agv_id: Dict[int, List[int]]

    def build_timeline_agv_infos(self, default_speed: float = 1.0) -> List[Dict[str, Any]]:
        """Return TimelineEngine.build_initial-compatible AGV records."""
        robot_names = self.map_data.get("rms_context", {}).get("robot_name_by_agv_id", {})
        infos = []
        for agv_id, runtime_path in sorted(self.runtime_paths_by_agv_id.items()):
            if not runtime_path:
                continue
            execution = self.map_data.get('rms_context', {}).get('execution_profiles', {}).get(agv_id)
            if execution is not None:
                boundary = execution['boundary']
                robot = next((r for r in self.robots_data if int(r.get('id', -1)) == agv_id), {})
                speed = float(robot.get('speed', default_speed))
                infos.append(dict(id=agv_id, path=list(runtime_path), speed=speed,
                                  release_time=execution['origin'], rms_execution_profile=deepcopy(execution),
                                  rms_replan_start_index=boundary, replan_start_index=boundary,
                                  lock_terminal_index=boundary, running_prefix_len=boundary + 1,
                                  frozen_prefix=runtime_path[:boundary + 1]))
                continue
            boundary = int(self.replan_start_index_by_agv_id.get(int(agv_id), 0) or 0)
            boundary = max(0, min(boundary, len(runtime_path) - 1))
            path = list(self.replan_path_by_agv_id.get(int(agv_id), runtime_path[boundary:]))
            if not path:
                continue
            robot = next((r for r in self.robots_data if int(r.get("id", -1)) == int(agv_id)), {})
            speed = float(robot.get("speed", default_speed) or default_speed)
            release_time = float(
                self.replan_start_time_by_agv_id.get(
                    int(agv_id), self.aligned_snapshot_time if self.aligned_snapshot_time is not None else 0.0
                )
            )
            infos.append({
                "id": int(agv_id),
                "path": list(path),
                "speed": speed,
                "release_time": release_time,
                "rms_robot_name": robot_names.get(int(agv_id)),
                "running_prefix_len": 1,
                "lock_terminal_index": 0,
                "replan_start_index": 0,
                "rms_replan_start_index": 0,
                "replan_start_time": release_time,
                "rms_replan_start_time": release_time,
                "original_anchor_time": self.original_anchor_time_by_agv_id.get(int(agv_id)),
                "time_drift": self.time_drift_by_agv_id.get(int(agv_id)),
                "frozen_prefix": list(self.frozen_prefix_by_agv_id.get(int(agv_id), runtime_path[:boundary + 1])),
                "current_edge": self.realtime_edge_by_agv_id.get(int(agv_id)),
                # The suffix starts at the second lock and is already anchored
                # at its ETA.  Reusing the live-edge remainder here would add it
                # twice in TimelineEngine._build_single_timeline().
                "current_edge_remaining_time": None,
                "rms_current_edge_remaining_time": self.realtime_edge_remaining_time_by_agv_id.get(int(agv_id)),
                "rms_runtime_status": self.realtime_blocked_status_by_agv_id.get(int(agv_id)),
            })
        return infos

    def print_debug(self, new_suffix_by_agv_id: Optional[Mapping[int, Sequence[int]]] = None):
        context = self.map_data.get("rms_context", {})
        locked_indices = context.get("locked_path_indices_by_agv_id", {})
        names = context.get("robot_name_by_agv_id", {})
        print("[REALTIME]")
        print(f"snapshot_timestamp={self.snapshot_timestamp}")
        print(f"aligned_snapshot_time={self.aligned_snapshot_time}")
        for agv_id, path in sorted(self.runtime_paths_by_agv_id.items()):
            indices = list(locked_indices.get(agv_id, []))
            first_index = indices[0] if indices else None
            first_node = path[first_index] if first_index is not None else None
            print(
                f"robot={names.get(agv_id)} AGV={agv_id} "
                f"current edge={self.realtime_edge_by_agv_id.get(agv_id)} "
                f"current_edge_remaining_time={self.realtime_edge_remaining_time_by_agv_id.get(agv_id)}"
            )
            print(
                f"locked station indices={indices} first locked node={first_node} "
                f"second locked node={self.second_locked_node_by_agv_id.get(agv_id)} "
                f"replan_start_index={self.replan_start_index_by_agv_id.get(agv_id)}"
            )
            print(
                f"original_anchor_time={self.original_anchor_time_by_agv_id.get(agv_id)} "
                f"replan_start_time={self.replan_start_time_by_agv_id.get(agv_id)} "
                f"time_drift={self.time_drift_by_agv_id.get(agv_id)}"
            )
        print("[REPLAN]")
        for agv_id, frozen_prefix in sorted(self.frozen_prefix_by_agv_id.items()):
            default_suffix = self.replan_path_by_agv_id.get(agv_id, [])
            new_suffix = list((new_suffix_by_agv_id or {}).get(agv_id, default_suffix))
            final_path = list(frozen_prefix[:-1]) + new_suffix if frozen_prefix else new_suffix
            print(
                f"AGV={agv_id} frozen_prefix={frozen_prefix} "
                f"replan_start_node={frozen_prefix[-1] if frozen_prefix else None} "
                f"replan_start_time={self.replan_start_time_by_agv_id.get(agv_id)} "
                f"new suffix={new_suffix} final execution path={final_path}"
            )


class _RMSInternalBuilder:
    """Shared builders for the v2 ten-field and nine-field converters."""

    SOURCE_TYPE = "rms_active_plan"

    def __init__(self, default_speed: float = 1.0):
        self.default_speed = self._finite_number(default_speed, "default_speed")
        if self.default_speed <= 0:
            raise RMSInputError("default_speed must be greater than zero")

    def _normalize_edges(self, values: Sequence[Any], diagnostics=None):
        edges: List[Dict[str, Any]] = []
        node_keys: List[Tuple[str, str]] = []
        seen_nodes = set()

        for index, raw in enumerate(values):
            path = f"data.pathList[{index}]"
            edge = self._object(raw, path)
            start = self._required_string(edge.get("startPoint"), f"{path}.startPoint")
            end = self._required_string(edge.get("endPoint"), f"{path}.endPoint")
            group = edge.get('groupName')
            virtual = group is None or isinstance(group, str) and not group.strip()
            if virtual:
                if not (start.startswith('SM') and end.startswith('SM') and start != end):
                    raise RMSInputError(f'{path}: only distinct SM endpoints may omit groupName')
                group = None
            else:
                group = self._required_string(group, f"{path}.groupName")
            length = self._finite_number(edge.get("curveLength"), f"{path}.curveLength")
            if length < 0:
                raise RMSInputError(f"{path}.curveLength must be non-negative")

            normalized = {
                "groupName": group,
                "startPoint": start,
                "endPoint": end,
                "curveLength": length,
            }
            edges.append(normalized)
            if not virtual:
                for key in ((group, start), (group, end)):
                    if key not in seen_nodes:
                        seen_nodes.add(key)
                        node_keys.append(key)

        return resolve_elevator_edges(edges, node_keys, diagnostics), node_keys

    def _build_map(self, edges, node_keys):
        edges = list(distinct_edges(edges))
        topology = DirectedStations(edges, node_keys)
        node_id_by_key = topology.lookup
        node_count = len(node_keys)
        reachable = np.zeros((node_count, node_count), dtype=int)
        distance = np.zeros((node_count, node_count), dtype=float)
        edge_enabled = np.zeros((node_count, node_count), dtype=int)
        topology_edges = []

        for edge in edges:
            group = edge["groupName"]
            start = edge["startPoint"]
            end = edge["endPoint"]
            length = edge["curveLength"]
            source_key, target_key = edge_node_keys(edge)
            source = node_id_by_key[source_key]
            target = node_id_by_key[target_key]

            # The legacy solver stores one weight per directed pair.  RMS may
            # repeat an edge at another length, so retain distinct lengths while
            # using the shortest duplicate in the solver matrix.
            if reachable[source, target] == 0 or length < distance[source, target]:
                reachable[source, target] = 1
                distance[source, target] = length
                edge_enabled[source, target] = 1

            topology_edges.append({
                "from": source,
                "to": target,
                "from_name": start,
                "to_name": end,
                "distance": length,
                "group": group,
            })

        names = [station for _, station in node_keys]
        node_ids_by_name: Dict[str, List[int]] = {}
        for node_id, (_, station) in enumerate(node_keys):
            node_ids_by_name.setdefault(station, []).append(node_id)
        unambiguous_names = {
            station: ids[0] for station, ids in node_ids_by_name.items() if len(ids) == 1
        }
        positions = self._build_topology_layout(node_count, topology_edges)

        return {
            "rows": 1,
            "cols": node_count,
            "node_count": node_count,
            "directed": True,
            "source_type": self.SOURCE_TYPE,
            "layout_type": "topology_tree",
            "area_source": "rds_controlAreas_and_forbiddenArea",
            "reachable": reachable,
            "distance": distance,
            "region_ids": np.zeros((1, node_count), dtype=int),
            "control_region_ids": np.zeros((1, node_count), dtype=int),
            "forbidden_zone_ids": np.zeros((1, node_count), dtype=int),
            "node_enabled": np.ones((1, node_count), dtype=int),
            "edge_enabled": edge_enabled,
            "node_names": names,
            "node_keys": list(node_keys),
            "station_topology": topology,
            "node_id_by_group_and_name": dict(node_id_by_key),
            "node_ids_by_name": node_ids_by_name,
            # Compatibility for old helpers: only globally unambiguous names
            # are exposed through the historical name-only lookup.
            "node_id_by_name": unambiguous_names,
            "node_types": {
                node_id: self._node_type(station)
                for node_id, (_, station) in enumerate(node_keys)
            },
            "node_positions": positions,
            "topology_edges": topology_edges,
        }


    def _normalize_forbidden_area(self, raw, edges):
        if raw is None:
            return {"forbiddenPoints": [], "forbiddenPaths": []}
        area = self._object(raw, "data.forbiddenArea")
        points_raw = self._array(
            area.get("forbiddenPoints", []), "data.forbiddenArea.forbiddenPoints"
        )
        paths_raw = self._array(
            area.get("forbiddenPaths", []), "data.forbiddenArea.forbiddenPaths"
        )
        points = [
            self._required_string(value, f"data.forbiddenArea.forbiddenPoints[{index}]")
            for index, value in enumerate(points_raw)
        ]
        paths = []
        for index, raw_path in enumerate(paths_raw):
            path = f"data.forbiddenArea.forbiddenPaths[{index}]"
            edge = self._object(raw_path, path)
            length = self._finite_number(edge.get("curveLength"), f"{path}.curveLength")
            if length < 0:
                raise RMSInputError(f"{path}.curveLength must be non-negative")
            paths.append({
                "groupName": (self._required_string(edge["groupName"], f"{path}.groupName")
                              if edge.get("groupName") is not None else None),
                "startPoint": self._required_string(edge.get("startPoint"), f"{path}.startPoint"),
                "endPoint": self._required_string(edge.get("endPoint"), f"{path}.endPoint"),
                "curveLength": length,
            })
        if any(rule["groupName"] is None for rule in paths):
            paths = grouped_forbidden_paths(paths, edges, RMSInputError)
        return {"forbiddenPoints": points, "forbiddenPaths": paths}

    def _apply_forbidden_area(self, map_data, forbidden_area, diagnostics):
        forbidden_zone_id = 1
        for station in forbidden_area["forbiddenPoints"]:
            node_ids = map_data["node_ids_by_name"].get(station, [])
            if not node_ids:
                diagnostics.append(f"forbiddenPoints references unknown station {station!r}")
                continue
            for node_id in node_ids:
                map_data["node_enabled"][0, node_id] = 0
                map_data["forbidden_zone_ids"][0, node_id] = forbidden_zone_id

        topology = map_data["station_topology"]
        for edge in forbidden_area["forbiddenPaths"]:
            source = topology.native.get((edge["groupName"], edge["startPoint"]))
            target = topology.next.get(source, {}).get(edge["endPoint"])
            if source is None or target is None or not map_data["reachable"][source, target]:
                diagnostics.append(
                    "forbiddenPaths references unknown directed edge "
                    f"{edge['groupName']}:{edge['startPoint']}->{edge['endPoint']}"
                )
                continue
            map_data["edge_enabled"][source, target] = 0


    def _build_agents_and_tasks(self, agents, map_data, data):
        robots_data = []
        tasks_data = []
        robot_name_by_agv_id = {}
        agv_id_by_robot_name = {}
        task_id_by_robot_name = {}
        group_by_agv_id = {}
        target_stations_by_robot = {}
        topology = map_data["station_topology"]

        for index, raw in enumerate(agents):
            path = f"data.agents[{index}]"
            agent = self._object(raw, path)
            robot_name = self._required_string(agent.get("robotName"), f"{path}.robotName")
            group = self._required_string(agent.get("groupName"), f"{path}.groupName")
            start = self._required_string(agent.get("startPoint"), f"{path}.startPoint")
            end = self._required_string(agent.get("endPoint"), f"{path}.endPoint")
            if robot_name in agv_id_by_robot_name:
                raise RMSInputError(f"duplicate data.agents robotName {robot_name!r}")

            start_id = topology.boundary(group, start, data.get('runningTaskMap', {}).get(robot_name, []),
                                         data.get('navTaskQueueMap', {}).get(robot_name, []), RMSInputError)
            if start_id is None:
                raise RMSInputError(f"机器人 {robot_name} 的起点站点 {start} 不存在于地图组 {group}；请检查地图站点配置")
            end_id = topology.destination(group, end, start_id, RMSInputError)
            if end_id is None:
                raise RMSInputError(f"机器人 {robot_name} 的目标站点 {end} 不存在于地图组 {group}；请检查地图站点配置")

            agv_id = robot_id_for_name(robot_name)
            task_id = index + 1
            robots_data.append({
                "id": agv_id,
                "model": robot_name,
                "cross_domain": False,
                "current_site": start_id,
                "current_task_id": task_id,
                "speed": self.default_speed,
                "rms_robot_name": robot_name,
                "rms_group_name": group,
            })
            tasks_data.append({
                "id": task_id,
                "start": start_id,
                "goal": end_id,
                "waypoints": [],
                "priority": 1,
                "release_time": 0.0,
                "rms_robot_name": robot_name,
                "rms_group_name": group,
            })
            robot_name_by_agv_id[agv_id] = robot_name
            agv_id_by_robot_name[robot_name] = agv_id
            task_id_by_robot_name[robot_name] = task_id
            group_by_agv_id[agv_id] = group
            target_stations_by_robot[robot_name] = []

        return robots_data, tasks_data, {
            "robot_name_by_agv_id": robot_name_by_agv_id,
            "agv_id_by_robot_name": agv_id_by_robot_name,
            "task_id_by_robot_name": task_id_by_robot_name,
            "group_by_agv_id": group_by_agv_id,
            "target_stations_by_robot": target_stations_by_robot,
        }

    def _build_topology_layout(self, node_count, topology_edges):
        """Create relative display coordinates from the topology itself."""
        if node_count <= 0:
            return {}

        graph = defaultdict(dict)
        for edge in topology_edges:
            u = int(edge["from"])
            v = int(edge["to"])
            d = float(edge["distance"])
            old = graph[u].get(v)
            if old is None or d < old:
                graph[u][v] = d
                graph[v][u] = d

        if not graph:
            return {idx: (0.0, float(idx)) for idx in range(node_count)}

        start = min(graph.keys())
        a, _, _ = self._farthest_node(start, graph)
        b, _, parent = self._farthest_node(a, graph)
        main_path = self._reconstruct_path(a, b, parent)
        if not main_path:
            main_path = [a]

        positions = {}
        x = 0.0
        positions[main_path[0]] = (0.0, 0.0)
        for u, v in zip(main_path, main_path[1:]):
            x += self._display_edge_length(graph[u][v])
            positions[v] = (0.0, x)

        main_set = set(main_path)
        branch_sign = 1
        for root in main_path:
            branch_neighbors = sorted(
                [nb for nb in graph[root] if nb not in main_set],
                key=lambda n: (-len(graph[n]), n)
            )
            for nb in branch_neighbors:
                if nb in positions:
                    continue
                self._layout_branch(
                    node=nb,
                    parent=root,
                    root=root,
                    graph=graph,
                    positions=positions,
                    main_set=main_set,
                    sign=branch_sign,
                    depth=self._display_edge_length(graph[root][nb])
                )
                branch_sign *= -1

        for idx in range(node_count):
            positions.setdefault(idx, (0.0, float(idx)))

        return {idx: (float(pos[0]), float(pos[1])) for idx, pos in positions.items()}

    @staticmethod
    def _display_edge_length(length):
        """Return display-only spacing; algorithm distances stay unchanged."""
        try:
            value = float(length)
        except Exception:
            value = 1.0
        return max(0.85, min(value, 4.5))

    def _layout_branch(self, node, parent, root, graph, positions, main_set, sign, depth):
        root_y, root_x = positions[root]
        positions[node] = (root_y + sign * depth, root_x)

        children = sorted([nb for nb in graph[node] if nb != parent and nb not in main_set])
        lateral_step = 0.35
        offset0 = -lateral_step * (len(children) - 1) / 2.0
        for i, child in enumerate(children):
            if child in positions:
                continue
            child_depth = depth + self._display_edge_length(graph[node][child])
            self._layout_branch(
                node=child,
                parent=node,
                root=root,
                graph=graph,
                positions=positions,
                main_set=main_set,
                sign=sign,
                depth=child_depth
            )
            child_y, child_x = positions[child]
            positions[child] = (child_y, child_x + offset0 + lateral_step * i)

    def _farthest_node(self, start, graph):
        dist = {start: 0.0}
        parent = {start: None}
        stack = [start]

        while stack:
            u = stack.pop()
            for v, w in graph[u].items():
                if v in dist:
                    continue
                dist[v] = dist[u] + float(w)
                parent[v] = u
                stack.append(v)

        farthest = max(dist, key=lambda n: (dist[n], -n))
        return farthest, dist[farthest], parent

    @staticmethod
    def _reconstruct_path(start, end, parent):
        if end not in parent:
            return []
        path = []
        cur = end
        while cur is not None:
            path.append(cur)
            if cur == start:
                break
            cur = parent.get(cur)
        path.reverse()
        return path if path and path[0] == start else []

    @staticmethod
    def _node_type(station):
        prefix = []
        for character in station:
            if not character.isalpha():
                break
            prefix.append(character)
        return "".join(prefix).upper() or "UNKNOWN"

    @staticmethod
    def _object(value, path):
        if not isinstance(value, Mapping):
            raise RMSInputError(f"{path} must be a JSON object")
        return value

    @staticmethod
    def _array(value, path, required=False):
        if value is None:
            if required:
                raise RMSInputError(f"{path} is required and must be an array")
            return []
        if not isinstance(value, list):
            raise RMSInputError(f"{path} must be a JSON array")
        return value

    @staticmethod
    def _required_string(value, path):
        if not isinstance(value, str) or not value.strip():
            raise RMSInputError(f"{path} must be a non-empty string")
        # RMS identifiers are exact-match keys.  Never normalize case,
        # prefixes or surrounding characters in the conversion layer.
        return value

    @staticmethod
    def _finite_number(value, path):
        if isinstance(value, bool):
            raise RMSInputError(f"{path} must be a finite number")
        try:
            result = float(value)
        except (TypeError, ValueError):
            raise RMSInputError(f"{path} must be a finite number") from None
        if not math.isfinite(result):
            raise RMSInputError(f"{path} must be a finite number")
        return result

    @classmethod
    def _optional_timestamp(cls, value, path):
        if value is None:
            return None
        return cls._finite_number(value, path)


class RMSRealtimeSnapshotConverter(_RMSInternalBuilder):
    """Convert an RMS realtime snapshot into algorithm-facing runtime state.

    This targets contract section 2.3.3.  It deliberately does not update the
    TimelineEngine directly; the output is a small, explicit bridge containing
    restored paths and freeze-prefix metadata that can be fed into the existing
    timeline/replan flow later.
    """

    SOURCE_TYPE = "rms_realtime_snapshot"

    def __init__(
            self,
            default_speed: float = 1.0,
            default_node_stay_time: float = NODE_STAY_TIME,
            create_on_timezone: Optional[tzinfo] = None,
            clock_drift_warning_seconds: float = 5.0,
    ):
        super().__init__(default_speed=default_speed)
        self.default_node_stay_time = self._finite_number(
            default_node_stay_time, "default_node_stay_time"
        )
        if self.default_node_stay_time < 0:
            raise RMSInputError("default_node_stay_time must be non-negative")
        self.create_on_timezone = create_on_timezone
        self.clock_drift_warning_seconds = max(
            0.0, self._finite_number(clock_drift_warning_seconds, "clock_drift_warning_seconds")
        )

    def convert(
            self,
            payload: Mapping[str, Any],
            snapshot_received_at: Optional[float] = None,
            planning_time_context: Optional[PlanningTimeContext] = None,
            node_stay_time: Optional[float] = None,
            *, _maps=None,
    ) -> InternalRealtimeInput:
        root = self._object(payload, "request")
        if "data" not in root:
            raise RMSInputError("request.data is required by the RMS contract")
        data = self._object(root["data"], "request.data")

        path_list = self._array(data.get("pathList"), "data.pathList", required=True)
        # agents is one of the nine mandatory realtime fields; it drives the
        # per-robot identity mapping even though no inter-field relationship is
        # imposed during envelope validation.
        agents = self._array(data.get("agents"), "data.agents", required=True)
        control_areas = self._array(data.get("controlAreas", []), "data.controlAreas")
        nav_task_queue_map = self._object(data.get("navTaskQueueMap", {}), "data.navTaskQueueMap")
        running_task_map = self._object(data.get("runningTaskMap", {}), "data.runningTaskMap")
        task_status_map = self._object(data.get("taskStatusMap", {}), "data.taskStatusMap")
        locked_stations = self._object(data.get("lockedStations", {}), "data.lockedStations")
        elevator_map = self._object(
            data.get("robotForElevatorFSMMap", {}), "data.robotForElevatorFSMMap"
        )

        diagnostics: List[str] = []
        if _maps is None:
            normalized_edges, node_keys = self._normalize_edges(path_list, diagnostics)
            map_data = self._build_map(normalized_edges, node_keys)
        else:
            # Validation precedes cache lookup. Clone the static graph before
            # applying this frame's controls, forbidden edges and live state.
            prepared = _maps.for_edges(path_list)
            map_data = prepared.fresh_map(self, diagnostics)
            normalized_edges = prepared.normalize(self)
        forbidden_area = self._normalize_forbidden_area(data.get("forbiddenArea"), normalized_edges)
        stay_time = self.default_node_stay_time if node_stay_time is None else self._finite_number(
            node_stay_time, "node_stay_time"
        )
        if stay_time < 0:
            raise RMSInputError("node_stay_time must be non-negative")

        normalized_control_areas = self._apply_full_control_areas(
            map_data, control_areas, diagnostics
        )
        self._apply_forbidden_area(map_data, forbidden_area, diagnostics)

        robots_data, tasks_data, identity = self._build_agents_and_tasks(
            agents=agents, map_data=map_data, data=data
        )

        runtime_paths_by_agv_id: Dict[int, List[int]] = {}
        running_prefix_len_by_agv_id: Dict[int, int] = {}
        task_status_by_agv_id: Dict[int, Dict[str, Any]] = {}
        elevator_state_by_agv_id: Dict[int, int] = {}
        realtime_edge_by_agv_id: Dict[int, Tuple[int, int]] = {}
        realtime_edge_index_by_agv_id: Dict[int, int] = {}
        realtime_edge_remaining_time_by_agv_id: Dict[int, float] = {}
        realtime_blocked_status_by_agv_id: Dict[int, int] = {}

        for robot_name, agv_id in identity["agv_id_by_robot_name"].items():
            group = identity["group_by_agv_id"][agv_id]
            running_steps = self._array(
                running_task_map.get(robot_name, []), f"data.runningTaskMap[{robot_name!r}]"
            )
            nav_steps = self._array(
                nav_task_queue_map.get(robot_name, []), f"data.navTaskQueueMap[{robot_name!r}]"
            )
            running_steps, nav_steps = self._align_runtime_step_mirrors(
                running_steps, nav_steps, robot_name, diagnostics
            )

            running_path = self._steps_to_node_path(
                running_steps, group, map_data, f"data.runningTaskMap[{robot_name!r}]", diagnostics, following=nav_steps
            )
            nav_path = self._steps_to_node_path(
                nav_steps, group, map_data, f"data.navTaskQueueMap[{robot_name!r}]", diagnostics,
                start_node=running_path[-1] if running_path else None,
            )
            combined_path = self._join_runtime_paths(running_path, nav_path, robot_name, diagnostics)

            if combined_path:
                runtime_paths_by_agv_id[int(agv_id)] = combined_path
                running_prefix_len_by_agv_id[int(agv_id)] = len(running_path)

            if robot_name in task_status_map:
                task_status_by_agv_id[int(agv_id)] = self._normalize_task_status(
                    task_status_map[robot_name],
                    group,
                    map_data,
                    f"data.taskStatusMap[{robot_name!r}]",
                    diagnostics, combined_path,
                )
                normalized_status = task_status_by_agv_id[int(agv_id)]
                latest = select_current_task_status(normalized_status, running_steps) or {}
                normalized_status['current_task_status'] = deepcopy(latest)
                if not latest and running_steps:
                    diagnostics.append(f'AGV{agv_id}: taskStatus cannot be matched to current running task')
                current_step = next((s for s in running_steps if s.get('taskId') == latest.get('task_id')), None)
                if (current_step is not None and latest.get('status') in (1, 2, 3)
                        and current_step['startPoint'] == current_step['endPoint']):
                    pct = normalized_status.get('percentage')
                    if isinstance(pct, (int, float)) and not isinstance(pct, bool) and math.isfinite(pct) and 0 <= pct <= 100:
                        normalized_status['remaining_wait_time'] = float(current_step['totalCurveLength']) * (1.0 - pct / 100.)
                calibration = self._runtime_timing_calibration(
                    agv_id=int(agv_id),
                    runtime_path=combined_path,
                    task_status=task_status_by_agv_id[int(agv_id)],
                    map_data=map_data,
                    speed=next(
                        (
                            float(r.get("speed", self.default_speed) or self.default_speed)
                            for r in robots_data
                            if int(r.get("id", -1)) == int(agv_id)
                        ),
                        self.default_speed,
                    ),
                    diagnostics=diagnostics,
                )
                if calibration.get("current_edge") is not None:
                    realtime_edge_by_agv_id[int(agv_id)] = calibration["current_edge"]
                if calibration.get("current_edge_index") is not None:
                    realtime_edge_index_by_agv_id[int(agv_id)] = calibration["current_edge_index"]
                if calibration.get("current_edge_remaining_time") is not None:
                    realtime_edge_remaining_time_by_agv_id[int(agv_id)] = calibration[
                        "current_edge_remaining_time"
                    ]
                if calibration.get("blocked_status") is not None:
                    realtime_blocked_status_by_agv_id[int(agv_id)] = calibration["blocked_status"]

            if robot_name in elevator_map:
                state = self._int_value(
                    elevator_map[robot_name],
                    f"data.robotForElevatorFSMMap[{robot_name!r}]"
                )
                if state < 0 or state > 9:
                    raise RMSInputError(
                        f"data.robotForElevatorFSMMap[{robot_name!r}] must be in 0..9"
                    )
                elevator_state_by_agv_id[int(agv_id)] = state
            else:
                elevator_state_by_agv_id[int(agv_id)] = 0
                diagnostics.append(
                    f"{robot_name}: robotForElevatorFSMMap state missing; defaulting to 0 (active avoidance enabled)"
                )

        locked_stations_by_node = self._normalize_locked_stations(
            locked_stations, map_data, diagnostics
        )
        current_target_index_by_agv_id = self._current_target_indices(
            runtime_paths_by_agv_id, task_status_by_agv_id, realtime_edge_index_by_agv_id
        )
        lock_analysis = self._lock_boundary_analysis(
            runtime_paths_by_agv_id=runtime_paths_by_agv_id,
            locked_stations_by_node=locked_stations_by_node,
            identity=identity,
            current_target_index_by_agv_id=current_target_index_by_agv_id,
            running_prefix_len_by_agv_id=running_prefix_len_by_agv_id,
            diagnostics=diagnostics,
        )
        lock_terminal_index_by_agv_id = dict(lock_analysis["boundary_index"])
        replan_start_index_by_agv_id = dict(lock_analysis["boundary_index"])

        timestamp_info = self._resolve_snapshot_time(
            snapshot_received_at=snapshot_received_at,
            planning_time_context=planning_time_context,
            task_status_by_agv_id=task_status_by_agv_id,
            diagnostics=diagnostics,
        )
        snapshot_timestamp = timestamp_info["snapshot_timestamp"]
        aligned_snapshot_time = timestamp_info["aligned_snapshot_time"]
        time_origin_timestamp = timestamp_info["time_origin_timestamp"]
        time_source_by_agv_id = timestamp_info["time_source_by_agv_id"]
        for agv_id in runtime_paths_by_agv_id:
            if agv_id not in time_source_by_agv_id and timestamp_info.get("global_time_source"):
                time_source_by_agv_id[agv_id] = timestamp_info["global_time_source"]

        replan_start_time_by_agv_id: Dict[int, float] = {}
        original_anchor_time_by_agv_id: Dict[int, float] = {}
        time_drift_by_agv_id: Dict[int, float] = {}
        frozen_prefix_by_agv_id: Dict[int, List[int]] = {}
        replan_path_by_agv_id: Dict[int, List[int]] = {}
        for agv_id, runtime_path in runtime_paths_by_agv_id.items():
            if not runtime_path:
                continue
            boundary = int(replan_start_index_by_agv_id.get(agv_id, 0))
            boundary = max(0, min(boundary, len(runtime_path) - 1))
            frozen_prefix_by_agv_id[agv_id] = list(runtime_path[:boundary + 1])
            replan_path_by_agv_id[agv_id] = list(runtime_path[boundary:])
            if aligned_snapshot_time is None:
                diagnostics.append(
                    f"AGV{agv_id}: replan_start_time unavailable because the snapshot has no aligned time"
                )
                continue
            speed = next(
                (float(r.get("speed", self.default_speed) or self.default_speed)
                 for r in robots_data if int(r.get("id", -1)) == int(agv_id)),
                self.default_speed,
            )
            anchor_time = self._estimate_replan_start_time(
                aligned_snapshot_time=float(aligned_snapshot_time),
                path=runtime_path,
                boundary_index=boundary,
                current_edge_index=realtime_edge_index_by_agv_id.get(agv_id),
                current_edge_remaining_time=realtime_edge_remaining_time_by_agv_id.get(agv_id),
                current_target_index=current_target_index_by_agv_id.get(agv_id, 0),
                map_data=map_data,
                speed=speed,
                node_stay_time=stay_time,
            )
            replan_start_time_by_agv_id[agv_id] = anchor_time
            original = self._find_original_anchor_time(
                planning_time_context, agv_id, runtime_path, boundary, map_data
            )
            if original is not None:
                original_anchor_time_by_agv_id[agv_id] = original
                time_drift_by_agv_id[agv_id] = anchor_time - original

        map_data["rms_context"] = {
            "contract": "RDS x Path Planner v2.0 / realtime snapshot 2.3.3",
            "robot_name_by_agv_id": identity["robot_name_by_agv_id"],
            "agv_id_by_robot_name": identity["agv_id_by_robot_name"],
            "task_id_by_robot_name": identity["task_id_by_robot_name"],
            "group_by_agv_id": identity["group_by_agv_id"],
            "control_areas": normalized_control_areas,
            "occupied_control_regions": {
                int(area["region_id"]): str(area.get("occupiedRobot") or "")
                for area in normalized_control_areas
                if int(area.get("occupiedStatus") or 0) == 1
            },
            "forbidden_area": forbidden_area,
            "locked_stations": dict(locked_stations),
            "nav_task_queue_map": deepcopy(dict(nav_task_queue_map)),
            "running_task_map": deepcopy(dict(running_task_map)),
            "task_status_map": deepcopy(dict(task_status_map)),
            "robot_for_elevator_fsm_map": deepcopy(dict(elevator_map)),
            "active_avoidance_eligible_by_agv_id": {
                int(agv_id): int(elevator_state_by_agv_id.get(int(agv_id), 0)) == 0
                for agv_id in identity["robot_name_by_agv_id"]
            },
            "snapshot_timestamp": snapshot_timestamp,
            "aligned_snapshot_time": aligned_snapshot_time,
            "time_origin_timestamp": time_origin_timestamp,
            "time_source_by_agv_id": dict(time_source_by_agv_id),
            "locked_path_indices_by_agv_id": deepcopy(lock_analysis["locked_indices"]),
            "diagnostics": diagnostics,
        }

        return InternalRealtimeInput(
            robots_data=robots_data,
            tasks_data=tasks_data,
            map_data=map_data,
            runtime_paths_by_agv_id=runtime_paths_by_agv_id,
            running_prefix_len_by_agv_id=running_prefix_len_by_agv_id,
            task_status_by_agv_id=task_status_by_agv_id,
            locked_stations_by_node=locked_stations_by_node,
            elevator_state_by_agv_id=elevator_state_by_agv_id,
            realtime_edge_by_agv_id=realtime_edge_by_agv_id,
            realtime_edge_remaining_time_by_agv_id=realtime_edge_remaining_time_by_agv_id,
            realtime_blocked_status_by_agv_id=realtime_blocked_status_by_agv_id,
            lock_terminal_index_by_agv_id=lock_terminal_index_by_agv_id,
            replan_start_index_by_agv_id=replan_start_index_by_agv_id,
            occupied_control_regions={
                int(area["region_id"]): str(area.get("occupiedRobot") or "")
                for area in normalized_control_areas
                if int(area.get("occupiedStatus") or 0) == 1
            },
            snapshot_timestamp=snapshot_timestamp,
            aligned_snapshot_time=aligned_snapshot_time,
            time_origin_timestamp=time_origin_timestamp,
            time_source_by_agv_id=time_source_by_agv_id,
            second_locked_node_by_agv_id=lock_analysis["second_node"],
            second_locked_index_by_agv_id=lock_analysis["second_index"],
            replan_start_time_by_agv_id=replan_start_time_by_agv_id,
            original_anchor_time_by_agv_id=original_anchor_time_by_agv_id,
            time_drift_by_agv_id=time_drift_by_agv_id,
            frozen_prefix_by_agv_id=frozen_prefix_by_agv_id,
            replan_path_by_agv_id=replan_path_by_agv_id,
        )

    def _apply_full_control_areas(self, map_data, control_areas, diagnostics):
        normalized = []
        for area_index, raw in enumerate(control_areas):
            path = f"data.controlAreas[{area_index}]"
            area = self._object(raw, path)
            contain_text = area.get("areaContainPoints", "[]")
            if contain_text is None:
                points = []
            elif isinstance(contain_text, str):
                try:
                    points = json.loads(contain_text)
                except json.JSONDecodeError:
                    diagnostics.append(f"{path}.areaContainPoints is not valid JSON text")
                    points = []
            else:
                raise RMSInputError(f"{path}.areaContainPoints must be JSON text or null")

            if not isinstance(points, list):
                raise RMSInputError(f"{path}.areaContainPoints JSON must decode to an array")

            area_info_raw = area.get("areaInfo")
            area_info_parsed = None
            if area_info_raw is not None:
                if not isinstance(area_info_raw, str):
                    raise RMSInputError(f"{path}.areaInfo must be JSON text or null")
                try:
                    area_info_parsed = json.loads(area_info_raw)
                except json.JSONDecodeError:
                    diagnostics.append(f"{path}.areaInfo is not valid JSON text; original value retained")

            robot_id = area.get("robotId")

            region_id = area_index + 1
            point_names = []
            for point_index, raw_point in enumerate(points):
                point = self._required_string(raw_point, f"{path}.areaContainPoints[{point_index}]")
                point_names.append(point)
                node_ids = map_data["node_ids_by_name"].get(point, [])
                if not node_ids:
                    diagnostics.append(f"{path} references unknown station {point!r}")
                    continue
                for node_id in node_ids:
                    current = int(map_data["control_region_ids"][0, node_id])
                    if current not in (0, region_id):
                        diagnostics.append(
                            f"station {point!r} appears in multiple controlAreas; first area retained"
                        )
                        continue
                    map_data["control_region_ids"][0, node_id] = region_id

            normalized.append({
                "region_id": region_id,
                "areaName": area.get("areaName"),
                "mapName": area.get("mapName"),
                "areaCenterPoint": area.get("areaCenterPoint"),
                "areaInfo": area_info_raw,
                "areaInfoParsed": area_info_parsed,
                "areaType": area.get("areaType"),
                "occupiedStatus": area.get("occupiedStatus"),
                "robotId": robot_id,
                "occupiedRobot": robot_id,
                "areaContainPoints": point_names,
            })
        return normalized

    def _align_runtime_step_mirrors(self, running_steps, nav_steps, robot_name, diagnostics):
        """Remove the overlap between the dispatched and remaining RMS mirrors."""
        active_running = []
        running_by_task_id = {}
        for index, raw in enumerate(running_steps):
            step = self._object(raw, f"data.runningTaskMap[{robot_name!r}][{index}]")
            if bool(step.get("completed", False)):
                continue
            active_running.append(step)
            task_id = step.get("taskId")
            if task_id is not None and str(task_id):
                running_by_task_id[str(task_id)] = step

        expected_start = active_running[-1].get("endPoint") if active_running else None
        aligned_nav = []
        running_endpoint_pairs = {
            (step.get("startPoint"), step.get("endPoint")) for step in active_running
        }
        for index, raw in enumerate(nav_steps):
            path = f"data.navTaskQueueMap[{robot_name!r}][{index}]"
            step = self._object(raw, path)
            if bool(step.get("completed", False)):
                continue

            task_id = step.get("taskId")
            running_step = (
                running_by_task_id.get(str(task_id))
                if task_id is not None and str(task_id)
                else None
            )
            if running_step is not None:
                same_endpoints = (
                    running_step.get("startPoint") == step.get("startPoint")
                    and running_step.get("endPoint") == step.get("endPoint")
                )
                if not same_endpoints:
                    diagnostics.append(
                        f"{robot_name}: taskId {task_id!r} has inconsistent endpoints in "
                        "runningTaskMap and navTaskQueueMap; dispatched mirror retained"
                    )
                continue

            endpoint_pair = (step.get("startPoint"), step.get("endPoint"))
            if task_id in (None, "") and endpoint_pair in running_endpoint_pairs:
                diagnostics.append(
                    f"{robot_name}: navTaskQueueMap step without taskId duplicates a dispatched endpoint pair; ignored"
                )
                continue

            if expected_start is not None and step.get("startPoint") != expected_start:
                diagnostics.append(
                    f"{robot_name}: navTaskQueueMap becomes discontinuous at taskId "
                    f"{task_id!r}; unreliable queue tail ignored"
                )
                break

            aligned_nav.append(step)
            expected_start = step.get("endPoint")

        return active_running, aligned_nav

    def _steps_to_node_path(self, steps, group, map_data, path, diagnostics, start_node=None, following=()):
        active = []
        for index, raw in enumerate(steps):
            step_path = f"{path}[{index}]"
            step = self._object(raw, step_path)
            if step.get("completed", False):
                continue
            a = self._required_string(step.get("startPoint"), f"{step_path}.startPoint")
            b = self._required_string(step.get("endPoint"), f"{step_path}.endPoint")
            if active and active[-1]["endPoint"] != a:
                diagnostics.append(f"{step_path} is discontinuous; unreliable tail ignored")
                break
            if a == b:
                if self._finite_number(step.get("totalCurveLength", 0.0), f"{step_path}.totalCurveLength") < 0:
                    raise RMSInputError(f"{step_path} stationary wait duration must be non-negative")
                diagnostics.append(f"{step_path} decoded from RMS wait wire encoding; the internal path keeps one physical node")
            active.append(step)
        suffix = [step for step in following if not step.get('completed')]
        if active and suffix and active[-1]['endPoint'] == suffix[0]['startPoint']:
            nodes = map_data["station_topology"].walk(group, active + suffix, RMSInputError, start_node)[:len(active) + 1]
        else:
            nodes = map_data["station_topology"].walk(group, active, RMSInputError, start_node)
        return [node for i, node in enumerate(nodes) if not i or node != nodes[i - 1]]

    @staticmethod
    def _join_runtime_paths(running_path, nav_path, robot_name, diagnostics):
        if not running_path:
            return list(nav_path or [])
        if not nav_path:
            return list(running_path or [])
        if int(running_path[-1]) == int(nav_path[0]):
            return list(running_path) + list(nav_path[1:])
        diagnostics.append(
            f"{robot_name}: runningTaskMap tail {running_path[-1]} does not match navTaskQueueMap head {nav_path[0]}"
        )
        return list(running_path) + list(nav_path)

    def _normalize_task_status(self, raw, group, map_data, path, diagnostics, runtime_path=()):
        status = self._object(raw, path)
        package = status.get("task_status_package") or {}
        package = self._object(package, f"{path}.task_status_package")
        source_name = package.get("source_name")
        target_name = package.get("target_name")
        create_on_raw = status.get("create_on")
        create_on_timestamp = self._parse_create_on(create_on_raw, path, diagnostics)

        out = {
            "raw": deepcopy(status),
            "create_on_raw": create_on_raw,
            "create_on_timestamp": create_on_timestamp,
            "ret_code": status.get("ret_code"),
            "source_node": None,
            "target_node": None,
            "source_name": source_name,
            "target_name": target_name,
            "percentage": package.get("percentage"),
            "distance": package.get("distance"),
            "closest_target": package.get("closest_target"),
            "info": package.get("info"),
            "task_status_list": package.get("task_status_list", []) or [],
        }

        lookup = map_data["node_id_by_group_and_name"]
        if source_name is not None:
            out["source_node"] = lookup.get((group, str(source_name)))
            if out["source_node"] is None:
                diagnostics.append(f"{path}.source_name {source_name!r} is not in group {group!r} pathList")
        if target_name is not None:
            out["target_node"] = lookup.get((group, str(target_name)))
            if out["target_node"] is None:
                diagnostics.append(f"{path}.target_name {target_name!r} is not in group {group!r} pathList")
        if source_name is not None and source_name == target_name:
            node = map_data['station_topology'].station_on_path(group, source_name, runtime_path)
            out['source_node'] = out['target_node'] = node
            return out
        names = map_data['node_names']
        for u, v in zip(runtime_path, runtime_path[1:]):
            if (names[u], names[v]) == (source_name, target_name):
                out["source_node"], out["target_node"] = u, v
                break
        return out

    def _parse_create_on(self, raw, path, diagnostics):
        if raw is None:
            return None
        if not isinstance(raw, str):
            diagnostics.append(f"{path}.create_on is not a string; raw value retained")
            return None
        text = raw.strip()
        if not text:
            diagnostics.append(f"{path}.create_on is empty; raw value retained")
            return None
        parsed = None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
                try:
                    parsed = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
        if parsed is None:
            diagnostics.append(f"{path}.create_on is not a recognized timestamp; raw value retained")
            return None
        if parsed.tzinfo is None:
            if self.create_on_timezone is None:
                diagnostics.append(
                    f"{path}.create_on has no timezone; timestamp not used without explicit create_on_timezone"
                )
                return None
            parsed = parsed.replace(tzinfo=self.create_on_timezone)
        return float(parsed.timestamp())

    def _runtime_timing_calibration(self, agv_id, runtime_path, task_status, map_data, speed, diagnostics):
        result = {
            "current_edge": None,
            "current_edge_index": None,
            "current_edge_remaining_time": None,
            "blocked_status": None,
        }
        current = task_status.get('current_task_status')
        if current is None:  # legacy internal callers without normalized identity
            current = next(iter(reversed(task_status.get('task_status_list', []) or [])), {})
        status_code = current.get('status')
        if status_code in (5, 6, 7):
            result['blocked_status'] = status_code
            return result

        if status_code != 2:
            return result

        source = task_status.get("source_node")
        target = task_status.get("target_node")
        if source is None or target is None:
            return result

        path = list(runtime_path or [])
        edge_index = None
        for i in range(len(path) - 1):
            if int(path[i]) == int(source) and int(path[i + 1]) == int(target):
                edge_index = i
                break
        if edge_index is None:
            diagnostics.append(
                f"AGV{agv_id}: taskStatus source/target is not consecutive in restored runtime path"
            )
            return result
        result["current_edge"] = (int(source), int(target))
        result["current_edge_index"] = int(edge_index)

        try:
            speed = float(speed or self.default_speed)
        except Exception:
            speed = self.default_speed
        if speed <= 0:
            return result

        remaining = None
        distance = task_status.get("distance")
        try:
            if distance is not None:
                d = float(distance)
                if d >= 0 and math.isfinite(d):
                    remaining = d / speed
        except (TypeError, ValueError):
            remaining = None

        if remaining is None:
            try:
                percentage = task_status.get("percentage")
                if percentage is not None:
                    pct = max(0.0, min(100.0, float(percentage)))
                    edge_len = float(map_data["distance"][int(source), int(target)])
                    if edge_len >= 0 and math.isfinite(edge_len):
                        remaining = edge_len * (100.0 - pct) / 100.0 / speed
            except (TypeError, ValueError, KeyError, IndexError):
                remaining = None

        if remaining is not None and math.isfinite(float(remaining)):
            result["current_edge_remaining_time"] = max(0.0, float(remaining))
        return result

    def _normalize_locked_stations(self, locked_stations, map_data, diagnostics):
        result: Dict[int, str] = {}
        for station, robot_name in locked_stations.items():
            station_name = self._required_string(station, "data.lockedStations key")
            robot = self._required_string(robot_name, f"data.lockedStations[{station_name!r}]")
            node_ids = map_data["node_ids_by_name"].get(station_name, [])
            if not node_ids:
                diagnostics.append(f"lockedStations references unknown station {station_name!r}")
                continue
            for node_id in node_ids:
                result[int(node_id)] = robot
        return result

    @staticmethod
    def _current_target_indices(runtime_paths, task_statuses, edge_indices):
        result: Dict[int, int] = {}
        for agv_id, path in runtime_paths.items():
            if not path:
                continue
            if int(agv_id) in edge_indices:
                result[int(agv_id)] = min(len(path) - 1, int(edge_indices[int(agv_id)]) + 1)
                continue
            target = task_statuses.get(int(agv_id), {}).get("target_node")
            if target is not None:
                matches = [i for i, node in enumerate(path) if int(node) == int(target)]
                if matches:
                    result[int(agv_id)] = int(matches[0])
                    continue
            result[int(agv_id)] = 0
        return result

    @staticmethod
    def _lock_boundary_analysis(
            runtime_paths_by_agv_id,
            locked_stations_by_node,
            identity,
            current_target_index_by_agv_id,
            running_prefix_len_by_agv_id,
            diagnostics,
    ):
        """Locate held resources, including the current edge's source station."""
        agv_id_by_robot = identity.get("agv_id_by_robot_name", {})
        nodes_by_agv: Dict[int, List[int]] = defaultdict(list)
        for node_id, robot_name in locked_stations_by_node.items():
            agv_id = agv_id_by_robot.get(robot_name)
            if agv_id is not None:
                nodes_by_agv[int(agv_id)].append(int(node_id))

        boundary_index: Dict[int, int] = {}
        second_index: Dict[int, int] = {}
        second_node: Dict[int, int] = {}
        locked_indices: Dict[int, List[int]] = {}
        for agv_id, path in runtime_paths_by_agv_id.items():
            if not path:
                continue
            current_target = max(0, min(
                len(path) - 1, int(current_target_index_by_agv_id.get(int(agv_id), 0))
            ))
            candidates = []
            # One lockedStations entry represents one station resource.  A
            # repeated station therefore maps to one occurrence: its first
            # occurrence at/after the live target, never path.index(...).
            for node_id in nodes_by_agv.get(int(agv_id), []):
                match = next(
                    (i for i in range(max(0, current_target - 1), len(path)) if int(path[i]) == int(node_id)),
                    None,
                )
                if match is None:
                    diagnostics.append(
                        f"AGV{agv_id}: locked station node {node_id} has no occurrence after current target"
                    )
                else:
                    candidates.append(int(match))
            candidates = sorted(set(candidates))
            locked_indices[int(agv_id)] = candidates
            prefix_terminal = min(
                len(path) - 1,
                max(0, int(running_prefix_len_by_agv_id.get(int(agv_id), 0) or 0) - 1),
            )
            if len(candidates) >= 2:
                # A repeated station can make the second distinct lock occur
                # inside the dispatched prefix. Never replace controller work.
                boundary = max(candidates[1], prefix_terminal, current_target)
                second_index[int(agv_id)] = boundary
                second_node[int(agv_id)] = int(path[boundary])
            else:
                last_lock = candidates[-1] if candidates else 0
                boundary = max(prefix_terminal, current_target, last_lock)
                diagnostics.append(
                    f"AGV{agv_id}: insufficient_locked_points; found {len(candidates)}, "
                    f"conservative replan boundary index={boundary}"
                )
            boundary_index[int(agv_id)] = min(len(path) - 1, int(boundary))
        return {
            "boundary_index": boundary_index,
            "second_index": second_index,
            "second_node": second_node,
            "locked_indices": locked_indices,
        }

    def _resolve_snapshot_time(
            self,
            snapshot_received_at,
            planning_time_context,
            task_status_by_agv_id,
            diagnostics,
    ):
        received = self._optional_timestamp(snapshot_received_at, "snapshot_received_at")
        origin = (
            planning_time_context.active_plan_origin_timestamp
            if planning_time_context is not None else None
        )
        time_source_by_agv_id: Dict[int, str] = {}
        create_times = {
            agv_id: status.get("create_on_timestamp")
            for agv_id, status in task_status_by_agv_id.items()
            if status.get("create_on_timestamp") is not None
        }
        if received is not None:
            snapshot = float(received)
            for agv_id in task_status_by_agv_id:
                time_source_by_agv_id[int(agv_id)] = "snapshot_received_at"
            for agv_id, create_time in create_times.items():
                drift = float(create_time) - snapshot
                if abs(drift) > self.clock_drift_warning_seconds:
                    diagnostics.append(
                        f"AGV{agv_id}: create_on differs from snapshot_received_at by {drift:.3f}s"
                    )
        elif create_times:
            # Maps have no ordering semantics.  A single common time is safe
            # only when all valid controller timestamps agree closely.
            values = list(create_times.values())
            if max(values) - min(values) <= self.clock_drift_warning_seconds:
                snapshot = max(values)
                for agv_id in task_status_by_agv_id:
                    time_source_by_agv_id[int(agv_id)] = "taskStatusMap.create_on"
                diagnostics.append("snapshot_received_at missing; validated taskStatusMap.create_on used")
            else:
                snapshot = None
                diagnostics.append("taskStatusMap.create_on values are not in one validated clock instant")
        else:
            snapshot = None
            diagnostics.append("snapshot_received_at missing and no usable create_on timestamp is available")

        if origin is None:
            aligned = None
            diagnostics.append("active plan time origin missing; realtime snapshot cannot be aligned")
        elif snapshot is None:
            aligned = None
        else:
            aligned = float(snapshot) - float(origin)
        return {
            "snapshot_timestamp": snapshot,
            "aligned_snapshot_time": aligned,
            "time_origin_timestamp": float(origin) if origin is not None else None,
            "time_source_by_agv_id": time_source_by_agv_id,
            "global_time_source": (
                "snapshot_received_at" if received is not None
                else "taskStatusMap.create_on" if snapshot is not None else None
            ),
        }

    @staticmethod
    def _estimate_replan_start_time(
            aligned_snapshot_time,
            path,
            boundary_index,
            current_edge_index,
            current_edge_remaining_time,
            current_target_index,
            map_data,
            speed,
            node_stay_time,
    ):
        t = float(aligned_snapshot_time)
        boundary = max(0, min(int(boundary_index), len(path) - 1))
        speed = float(speed)
        if speed <= 0:
            raise RMSInputError("robot speed must be greater than zero")

        if current_edge_index is not None:
            edge_index = max(0, min(int(current_edge_index), len(path) - 2))
            target_index = edge_index + 1
            if boundary <= edge_index:
                return t
            if current_edge_remaining_time is not None:
                t += max(0.0, float(current_edge_remaining_time))
            else:
                t += float(map_data["distance"][path[edge_index], path[target_index]]) / speed
            position = target_index
        else:
            position = max(0, min(int(current_target_index), len(path) - 1))

        first_position = position
        while position < boundary:
            if position > first_position:
                t += float(node_stay_time)
            u, v = int(path[position]), int(path[position + 1])
            edge_length = float(map_data["distance"][u, v])
            if not math.isfinite(edge_length) or edge_length < 0:
                raise RMSInputError(f"invalid frozen-path edge distance {u}->{v}")
            t += edge_length / speed
            position += 1
        return t

    @staticmethod
    def _find_original_anchor_time(context, agv_id, runtime_path, boundary_index, map_data):
        if context is None:
            return None
        node_id = int(runtime_path[boundary_index])
        station_names = list(map_data.get("node_names", []) or [])
        station = station_names[node_id] if 0 <= node_id < len(station_names) else None
        occurrence = sum(1 for node in runtime_path[:boundary_index + 1] if int(node) == node_id)
        records = context.original_node_timing_by_agv_id.get(int(agv_id), [])
        for record in records:
            same_occurrence = int(record.get("occurrence", -1)) == int(occurrence)
            same_station = station is not None and record.get("station_name") == station
            same_node = int(record.get("node_id", -1)) == node_id
            if same_occurrence and (same_station or same_node):
                value = record.get("arrival_time")
                return float(value) if value is not None else None
        return None

    @staticmethod
    def _int_value(value, path):
        if isinstance(value, bool):
            raise RMSInputError(f"{path} must be an integer")
        try:
            return int(value)
        except (TypeError, ValueError):
            raise RMSInputError(f"{path} must be an integer")


class ContractError(ValueError):
    """Wire-format or semantic contract violation."""


class OutputSemanticError(ContractError):
    """Algorithm result cannot be represented safely by the frozen callback contract."""


def _obj(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{path} must be a JSON object")
    return value


def _arr(value: Any, path: str) -> List[Any]:
    if not isinstance(value, list):
        raise ContractError(f"{path} must be a JSON array")
    return value


def _str(value: Any, path: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{path} must be a string")
    if not allow_empty and not value.strip():
        raise ContractError(f"{path} must be non-empty")
    return value


def _finite(value: Any, path: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise ContractError(f"{path} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ContractError(f"{path} must be a finite number") from None
    if not math.isfinite(number):
        raise ContractError(f"{path} must be finite")
    if nonnegative and number < 0:
        raise ContractError(f"{path} must be >= 0")
    return number


def _exact_keys(value: Mapping[str, Any], expected: Sequence[str], path: str) -> None:
    actual = set(value.keys())
    wanted = set(expected)
    missing = sorted(wanted - actual)
    extra = sorted(actual - wanted)
    if missing or extra:
        parts = []
        if missing:
            parts.append("missing=" + ",".join(missing))
        if extra:
            parts.append("extra=" + ",".join(extra))
        raise ContractError(f"{path} fields mismatch: {'; '.join(parts)}")


def _parse_json_text(value: Any, path: str, expected_type: type) -> Any:
    if value is None:
        return None
    text = _str(value, path, allow_empty=True)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{path} must contain valid JSON text: {exc.msg}") from None
    if not isinstance(parsed, expected_type):
        raise ContractError(f"{path} decoded value must be {expected_type.__name__}")
    return parsed


def _validate_path_list(path_list: Any) -> None:
    edges = _arr(path_list, "data.pathList")
    for i, raw in enumerate(edges):
        edge = _obj(raw, f"data.pathList[{i}]")
        start = _str(edge.get("startPoint"), f"data.pathList[{i}].startPoint")
        end = _str(edge.get("endPoint"), f"data.pathList[{i}].endPoint")
        group = edge.get('groupName')
        virtual = group is None or isinstance(group, str) and not group.strip()
        if virtual and start.startswith('SM') and end.startswith('SM') and start != end:
            expected = ("startPoint", "endPoint", "curveLength") + (("groupName",) if 'groupName' in edge else ())
            _exact_keys(edge, expected, f"data.pathList[{i}]")
        else:
            _exact_keys(edge, ("groupName", "startPoint", "endPoint", "curveLength"), f"data.pathList[{i}]")
            _str(group, f"data.pathList[{i}].groupName")
        _finite(edge.get("curveLength"), f"data.pathList[{i}].curveLength", nonnegative=True)


def _validate_agents(agents_raw: Any) -> Dict[str, Dict[str, Any]]:
    agents = _arr(agents_raw, "data.agents")
    by_robot: Dict[str, Dict[str, Any]] = {}
    for i, raw in enumerate(agents):
        agent = _obj(raw, f"data.agents[{i}]")
        _exact_keys(agent, ("robotName", "groupName", "startPoint", "endPoint"), f"data.agents[{i}]")
        robot = _str(agent.get("robotName"), f"data.agents[{i}].robotName")
        _str(agent.get("groupName"), f"data.agents[{i}].groupName")
        _str(agent.get("startPoint"), f"data.agents[{i}].startPoint")
        _str(agent.get("endPoint"), f"data.agents[{i}].endPoint")
        if robot in by_robot:
            raise ContractError(f"duplicate robotName in data.agents: {robot}")
        by_robot[robot] = dict(agent)
    return by_robot


def _validate_control_areas(raw: Any) -> None:
    for i, value in enumerate(_arr(raw, "data.controlAreas")):
        path = f"data.controlAreas[{i}]"
        area = _obj(value, path)
        # Contract v2.1 fixes controlAreas at exactly eight fields.  robotId may
        # be null/blank while idle, but the key itself must remain present.
        extra = sorted(set(area) - set(CONTROL_AREA_FIELDS))
        missing = sorted(set(CONTROL_AREA_FIELDS) - set(area))
        if missing or extra:
            parts = []
            if missing:
                parts.append("missing=" + ",".join(missing))
            if extra:
                parts.append("extra=" + ",".join(extra))
            raise ContractError(f"{path} fields mismatch: {'; '.join(parts)}")
        for name in ("areaName", "mapName", "areaCenterPoint", "robotId"):
            if area.get(name) is not None and not isinstance(area.get(name), str):
                raise ContractError(f"{path}.{name} must be string or null")
        _parse_json_text(area.get("areaInfo"), f"{path}.areaInfo", dict)
        points = _parse_json_text(area.get("areaContainPoints"), f"{path}.areaContainPoints", list)
        if points is not None:
            for j, point in enumerate(points):
                _str(point, f"{path}.areaContainPoints[{j}]")
        for name in ("areaType", "occupiedStatus"):
            value2 = area.get(name)
            if value2 is not None and (isinstance(value2, bool) or not isinstance(value2, int)):
                raise ContractError(f"{path}.{name} must be integer or null")
        if area.get("areaType") is not None and area["areaType"] not in ALLOWED_AREA_TYPES:
            allowed = ", ".join(map(str, sorted(ALLOWED_AREA_TYPES)))
            requirement = f"{allowed} or null" if allowed else "null"
            raise ContractError(f"{path}.areaType must be {requirement}")
        if area.get("occupiedStatus") is not None and area["occupiedStatus"] not in (0, 1):
            raise ContractError(f"{path}.occupiedStatus must be 0, 1 or null")
        if area.get("occupiedStatus") == 1:
            robot_id = area.get("robotId")
            if not isinstance(robot_id, str) or not robot_id.strip():
                raise ContractError(
                    f"{path}.robotId is required and must be a non-empty string when occupiedStatus=1"
                )


def _validate_step_map(raw: Any, path: str) -> None:
    mapping = _obj(raw, path)
    for robot, steps_raw in mapping.items():
        _str(robot, f"{path}.key")
        steps = _arr(steps_raw, f"{path}[{robot!r}]")
        for i, value in enumerate(steps):
            step = _obj(value, f"{path}[{robot!r}][{i}]")
            _exact_keys(step, STEP_FIELDS, f"{path}[{robot!r}][{i}]")
            _str(step.get("taskId"), f"{path}[{robot!r}][{i}].taskId")
            _str(step.get("startPoint"), f"{path}[{robot!r}][{i}].startPoint")
            _str(step.get("endPoint"), f"{path}[{robot!r}][{i}].endPoint")
            _finite(step.get("totalCurveLength"), f"{path}[{robot!r}][{i}].totalCurveLength", nonnegative=True)
            for field in ("dispatched", "completed"):
                if not isinstance(step.get(field), bool):
                    raise ContractError(f"{path}[{robot!r}][{i}].{field} must be boolean")


def _validate_task_status_map(raw: Any) -> None:
    mapping = _obj(raw, "data.taskStatusMap")
    for robot, value in mapping.items():
        _str(robot, "data.taskStatusMap.key")
        status = _obj(value, f"data.taskStatusMap[{robot!r}]")
        # Current DTO may omit null properties; accept only known names but do not force null keys.
        unknown = set(status) - {"create_on", "ret_code", "task_status_package"}
        if unknown:
            raise ContractError(f"data.taskStatusMap[{robot!r}] has unexpected fields: {sorted(unknown)}")
        if status.get("create_on") is not None and not isinstance(status.get("create_on"), str):
            raise ContractError(f"data.taskStatusMap[{robot!r}].create_on must be string or null")
        if status.get("ret_code") is not None and (isinstance(status.get("ret_code"), bool) or not isinstance(status.get("ret_code"), int)):
            raise ContractError(f"data.taskStatusMap[{robot!r}].ret_code must be integer or null")
        package = status.get("task_status_package")
        if package is None:
            continue
        package = _obj(package, f"data.taskStatusMap[{robot!r}].task_status_package")
        allowed = {
            "closest_target", "distance", "info", "percentage",
            "source_name", "target_name", "task_status_list",
        }
        unknown = set(package) - allowed
        if unknown:
            raise ContractError(
                f"data.taskStatusMap[{robot!r}].task_status_package has unexpected fields: {sorted(unknown)}"
            )
        for name in ("closest_target", "info", "source_name", "target_name"):
            if package.get(name) is not None and not isinstance(package.get(name), str):
                raise ContractError(f"...task_status_package.{name} must be string or null")
        for name in ("distance", "percentage"):
            if package.get(name) is not None:
                _finite(package.get(name), f"data.taskStatusMap[{robot!r}].task_status_package.{name}")
        history = package.get("task_status_list", []) or []
        history = _arr(history, f"data.taskStatusMap[{robot!r}].task_status_package.task_status_list")
        if len(history) > 2:
            raise ContractError(f"{robot}: task_status_list must contain at most two items")
        for i, item_raw in enumerate(history):
            item = _obj(item_raw, f"...task_status_list[{i}]")
            unknown = set(item) - {"status", "task_id", "type"}
            if unknown:
                raise ContractError(f"{robot}: task_status_list[{i}] unexpected fields: {sorted(unknown)}")
            if item.get("status") is not None and (
                isinstance(item.get("status"), bool) or not isinstance(item.get("status"), int)
            ):
                raise ContractError(f"{robot}: task_status_list[{i}].status must be integer or null")
            if item.get("task_id") is not None and not isinstance(item.get("task_id"), str):
                raise ContractError(f"{robot}: task_status_list[{i}].task_id must be string or null")
            if item.get("type") is not None and (
                isinstance(item.get("type"), bool) or not isinstance(item.get("type"), int)
            ):
                raise ContractError(f"{robot}: task_status_list[{i}].type must be integer or null")


def _validate_locked_stations(raw: Any) -> None:
    mapping = _obj(raw, "data.lockedStations")
    for station, robot in mapping.items():
        _str(station, "data.lockedStations.key")
        _str(robot, f"data.lockedStations[{station!r}]")


def _validate_forbidden_area(raw: Any) -> None:
    area = _obj(raw, "data.forbiddenArea")
    _exact_keys(area, ("forbiddenPoints", "forbiddenPaths"), "data.forbiddenArea")
    for i, point in enumerate(_arr(area.get("forbiddenPoints"), "data.forbiddenArea.forbiddenPoints")):
        _str(point, f"data.forbiddenArea.forbiddenPoints[{i}]")
    for i, value in enumerate(_arr(area.get("forbiddenPaths"), "data.forbiddenArea.forbiddenPaths")):
        edge = _obj(value, f"data.forbiddenArea.forbiddenPaths[{i}]")
        path = f"data.forbiddenArea.forbiddenPaths[{i}]"
        allowed = {"groupName", "startPoint", "endPoint", "curveLength"}
        missing = {"startPoint", "endPoint", "curveLength"} - set(edge)
        extra = set(edge) - allowed
        if missing or extra:
            parts = []
            if missing:
                parts.append("missing=" + ",".join(sorted(missing)))
            if extra:
                parts.append("extra=" + ",".join(sorted(extra)))
            raise ContractError(f"{path} fields mismatch: {'; '.join(parts)}")
        if edge.get("groupName") is not None:
            _str(edge.get("groupName"), f"{path}.groupName")
        _str(edge.get("startPoint"), f"{path}.startPoint")
        _str(edge.get("endPoint"), f"{path}.endPoint")
        _finite(edge.get("curveLength"), f"{path}.curveLength", nonnegative=True)


def _normalize_forbidden_paths_for_processing(payload: Mapping[str, Any], *, edges=None) -> Dict[str, Any]:
    """Prepare an internal copy with group-specific forbidden paths."""
    if edges is None:
        value = copy_snapshot(payload)
    else:
        # Normalization mutates only dynamic fields. The graph is already built.
        value = deepcopy(payload, {id(payload["data"]["pathList"]): edges})
    # The target DTO permits nullable control-area text fields, while the
    # existing core parser expects areaContainPoints to decode as an array.
    # Normalize only the internal copy; rms_context retains the original wire data.
    for area in value["data"]["controlAreas"]:
        if area.get("areaContainPoints") is None:
            area["areaContainPoints"] = "[]"
    area = value["data"]["forbiddenArea"]
    rules = area.setdefault("forbiddenPaths", [])
    if rules:
        if edges is None:
            edges, _ = _RMSInternalBuilder()._normalize_edges(value["data"]["pathList"])
        area["forbiddenPaths"] = grouped_forbidden_paths(rules, edges, ContractError)
    return value


def _validate_elevator_map(raw: Any) -> None:
    mapping = _obj(raw, "data.robotForElevatorFSMMap")
    for robot, state in mapping.items():
        _str(robot, "data.robotForElevatorFSMMap.key")
        if isinstance(state, bool) or not isinstance(state, int) or not 0 <= state <= 9:
            raise ContractError(f"data.robotForElevatorFSMMap[{robot!r}] must be integer 0..9")


def _validate_robot_runs(raw: Any) -> None:
    mapping = _obj(raw, "data.robotRunDTOListMap")
    for robot, value in mapping.items():
        run = _obj(value, f"data.robotRunDTOListMap[{robot!r}]")
        _exact_keys(run, ROBOT_RUN_FIELDS, f"data.robotRunDTOListMap[{robot!r}]")
        stations = _arr(run.get("stationList"), f"data.robotRunDTOListMap[{robot!r}].stationList")
        for i, station in enumerate(stations):
            _str(station, f"data.robotRunDTOListMap[{robot!r}].stationList[{i}]")
        priority = run.get("priority")
        if isinstance(priority, bool) or not isinstance(priority, int) or priority not in (1, 2, 3):
            raise ContractError(f"data.robotRunDTOListMap[{robot!r}].priority must be 1, 2 or 3")


def _validate_common(payload: Mapping[str, Any], expected_fields: Sequence[str]) -> None:
    """Validate the envelope without imposing relations between the fields.

    Only two things are checked here:
      1. the request carries exactly the declared field set (10 active / 9 realtime);
      2. each field is well-formed on its own (shape only).
    No check makes one field's content depend on another field (no robot must be
    in agents, no station/edge must exist in pathList, etc.).
    """
    root = _obj(payload, "request")
    _exact_keys(root, ("data",), "request")
    data = _obj(root.get("data"), "request.data")
    _validate_common_data(data, expected_fields)


def _validate_common_data(data, expected_fields):
    data = dict(data)
    data.setdefault("robotForElevatorFSMMap", {})
    _exact_keys(data, expected_fields, "request.data")
    _validate_path_list(data.get("pathList"))
    _validate_agents(data.get("agents"))
    _validate_control_areas(data.get("controlAreas"))
    _validate_step_map(data.get("navTaskQueueMap"), "data.navTaskQueueMap")
    _validate_step_map(data.get("runningTaskMap"), "data.runningTaskMap")
    _validate_task_status_map(data.get("taskStatusMap"))
    _validate_locked_stations(data.get("lockedStations"))
    _validate_forbidden_area(data.get("forbiddenArea"))
    _validate_elevator_map(data.get("robotForElevatorFSMMap", {}))


def validate_active_envelope(payload: Mapping[str, Any]) -> None:
    # Active planning: exactly the ten fields must be present.  No relationship
    # is imposed between any two fields - each field is only shape-checked.
    root = _obj(payload, "request")
    _exact_keys(root, ("data",), "request")
    data = _obj(root.get("data"), "request.data")
    validate_active_data(data)


def validate_active_data(data):
    _validate_common_data(data, ACTIVE_FIELDS)
    _validate_robot_runs(data.get("robotRunDTOListMap"))
    disabled = set(data["forbiddenArea"]["forbiddenPoints"])
    errors = [f"{a['robotName']} 的目标站 {a['endPoint']} 已被禁用"
              for a in data["agents"] if a["endPoint"] in disabled]
    if errors:
        raise ContractError("；".join(errors))


def validate_realtime_envelope(payload: Mapping[str, Any]) -> None:
    # Realtime snapshots: exactly the nine fields must be present.  No
    # relationship is imposed between any two fields.
    _validate_common(payload, REALTIME_FIELDS)


def _active_start_delay(data, robot, start, speed):
    """ETA to the requested start, relative to this request (nominal speed).

    Runtime segments are used only to estimate ETA, never as reservations in
    the new active timeline. RMS queues are ordered and non-overlapping.
    """
    if speed <= 0:
        raise RMSInputError(f'{robot}: invalid nominal speed')
    from wireless.rms_execution_timeline import execution_profile
    station_names={
        str(value)
        for field in ('runningTaskMap','navTaskQueueMap')
        for step in data.get(field,{}).get(robot,[]) or []
        for value in (step.get('startPoint'),step.get('endPoint'))
        if value is not None
    }
    lookup={('__runtime__',name):name for name in station_names}
    profile=execution_profile(
        data,robot,lookup,'__runtime__',select_current_task_status,RMSInputError,
        allow_unreported_stationary_task=True,
    )
    path=list(profile['path'])
    if not path:
        return 0.0, []
    delay = 0.0
    for index,node in enumerate(path):
        if node==start:
            return delay,path[:index+1]
        delay+=float(profile['waits'].get(index,0.0))
        if index<len(path)-1:
            delay+=float(profile['moves'].get(index,0.0))/speed
    raise RMSInputError(f'{robot}: requested active start is unreachable in remaining runtime queue')


def _protect_elevator_exit(data, robot, profile, names):
    """Keep the current ride through its queued exit, in traversal order."""
    boundary = profile['boundary']
    if int(data.get('robotForElevatorFSMMap', {}).get(robot, 0)) < 3:
        return
    path = profile['path']
    # The controller may finish the exit one snapshot before the lift FSM resets.
    # In that case the next SM -> WL/TL in the queue belongs to a later ride.
    package = data.get('taskStatusMap', {}).get(robot, {}).get('task_status_package') or {}
    history = package.get('task_status_list') or []
    exit_point = package.get('target_name') or ''
    if ((package.get('source_name') or '').startswith('SM') and exit_point.startswith(('WL', 'TL'))
            and (not path or names[path[0]] == exit_point) and history):
        running = data.get('runningTaskMap', {}).get(robot, [])
        current = select_current_task_status(package, running) if running else history[-1]
        if current and current.get('status') == 4:
            return
    if not path:
        raise RMSInputError(f'{robot}: committed elevator ride has no remaining queue')
    profile['committed_ride'] = True
    for i in range(1, len(path)):
        if names[path[i-1]].startswith('SM') and names[path[i]].startswith(('WL', 'TL')):
            profile['boundary'] = max(boundary, i)
            break
    else:
        # With no identifiable exit, never invent an onward path from a car.
        if names[path[-1]].startswith('SM'):
            raise RMSInputError(f'{robot}: committed elevator exit missing from remaining queue')
        profile['boundary'] = len(path)-1
    for i in range(boundary, profile['boundary']):
        if i in profile['waits']:
            profile['fixed_waits'][i] = profile['waits'][i]
            profile['fixed_slots'][i] = profile['slots'][i]


def _check_active_starts(data, tasks, names):
    """Only immediate starts need the station now. Later visits use the timeline."""
    from wireless.rms_execution_timeline import _reported_motion_fraction

    owners = defaultdict(set)
    for point, robot in data['lockedStations'].items():
        owners[point].add(robot)
    for robot, steps in data['runningTaskMap'].items():
        if not steps:
            continue
        package = data['taskStatusMap'].get(robot, {}).get('task_status_package') or {}
        current = select_current_task_status(package, steps)
        if current:
            index = next(i for i, step in enumerate(steps) if step['taskId'] == current['task_id'])
            steps = steps[index + int(current['status'] == 4):]
        if not steps:
            continue
        # A released source no longer blocks another robot. Explicit locks still apply.
        if (_reported_motion_fraction(package, current, steps[0]) or 0.0) < 0.3:
            owners[steps[0]['startPoint']].add(robot)
        for step in steps:
            owners[step['endPoint']].add(robot)

    for task in tasks:
        if task['rms_execution_profile']['boundary'] > 0:
            continue
        robot = task['rms_robot_name']
        start = names[task['start']]
        others = owners.get(start, set()) - {robot}
        if others:
            raise RMSInputError(f"{robot} 起点 {start} 已被 {', '.join(sorted(others))} 锁定或预占")


def to_internal_active(
    payload: Mapping[str, Any],
    *,
    active_plan_received_at: Optional[float] = None,
    task_id: Optional[str] = None,
    default_speed: float = 1.0,
    validated: bool = False,
    stage_times=None,
    _prepared=None,
):
    """Standalone callers still validate. HTTP planning owns a single validated input."""
    if _prepared is not None:
        if payload is not _prepared.payload:
            raise ValueError("Mismatched request snapshot")
    elif not validated:
        validate_active_envelope(payload)
        if stage_times is not None:
            stage_times.part("contract_validation")
    converter = RMSRealtimeSnapshotConverter(default_speed=default_speed)
    diagnostics: List[str] = []
    if _prepared is not None:
        edges = _prepared.normalize(converter)
        if stage_times is not None:
            stage_times.part("normalize_edges")
        wire_data = _prepared.copy_data()
        data = _normalize_realtime_for_current_converter(payload, edges=edges)["data"]
        if stage_times is not None:
            stage_times.part("copy_normalize_input")
        map_data = _prepared.fresh_map(converter, diagnostics)
    else:
        wire_data = copy_snapshot(payload["data"])
        data = _normalize_realtime_for_current_converter(payload)["data"]
        if stage_times is not None:
            stage_times.part("copy_normalize_input")
        edges, nodes = converter._normalize_edges(data["pathList"], diagnostics)
        if stage_times is not None:
            stage_times.part("normalize_edges")
        map_data = converter._build_map(edges, nodes)
    if diagnostics:
        algorithm_log("[TOPOLOGY] " + " | ".join(diagnostics))
    if stage_times is not None:
        stage_times.part("build_map")
    normalized_control_areas = converter._apply_full_control_areas(
        map_data, data["controlAreas"], diagnostics
    )
    converter._apply_forbidden_area(map_data, data["forbiddenArea"], diagnostics)
    if stage_times is not None:
        stage_times.part("apply_area_rules")
    robots_data, tasks_data, identity = converter._build_agents_and_tasks(
        agents=data["agents"], map_data=map_data, data=data
    )

    if stage_times is not None:
        stage_times.part("build_agents")
    lookup = map_data["node_id_by_group_and_name"]
    priorities: Dict[str, int] = {}
    target_stations: Dict[str, List[str]] = {}
    execution_prefixes = {}
    for task in tasks_data:
        robot = task.get("rms_robot_name")
        group = task.get("rms_group_name")
        run = data["robotRunDTOListMap"].get(robot)
        station_names = list(run["stationList"]) if run is not None else []
        task["waypoints"] = []
        priority = int(run["priority"]) if run is not None else 1
        task["priority"] = priority
        agent = next(a for a in data['agents'] if a['robotName'] == robot)
        from wireless.rms_execution_timeline import execution_profile
        profile = execution_profile(data, robot, lookup, group, select_current_task_status, RMSInputError,
                                    topology=map_data["station_topology"])
        if data['runningTaskMap'].get(robot):
            _active_start_delay(data, robot, agent['startPoint'], default_speed)
        wire_boundary = profile['boundary']
        _protect_elevator_exit(data, robot, profile, map_data['node_names'])
        if profile['boundary'] > wire_boundary:
            if profile['path'][wire_boundary] != task['start']:
                raise RMSInputError(f'{robot}: cannot align committed ride with active start')
            task['start'] = profile['path'][profile['boundary']]
            expected = profile['path'][wire_boundary:profile['boundary']+1]
            sent = {s['taskId'] for s in data['runningTaskMap'].get(robot, [])}
            retained = []
            position = 0
            for step in data['navTaskQueueMap'].get(robot, []):
                if step['taskId'] in sent:
                    continue
                if step['startPoint'] != map_data['node_names'][expected[position]]:
                    raise RMSInputError(f'{robot}: discontinuous committed elevator queue')
                retained.append({k: step[k] for k in ('startPoint','endPoint','totalCurveLength')})
                if step['endPoint'] != step['startPoint']:
                    position += 1
                    if step['endPoint'] != map_data['node_names'][expected[position]]:
                        raise RMSInputError(f'{robot}: inconsistent committed elevator queue')
                    if position == len(expected)-1:
                        break
            if position != len(expected)-1:
                raise RMSInputError(f'{robot}: incomplete committed elevator queue')
            profile['committed_steps'] = retained
        task['release_time'] = 0.0
        task['rms_execution_profile'] = profile
        execution_prefixes[identity['agv_id_by_robot_name'][robot]] = profile['path'][:profile['boundary'] + 1] if data['runningTaskMap'].get(robot) or profile.get('committed_steps') else []
        diagnostics.append(f"{robot}: snapshot origin=0; immutable boundary index={profile['boundary']}; inferred source locks={sorted(profile['inferred_locks'])}")
        priorities[str(robot)] = priority
        target_stations[str(robot)] = station_names

    _check_active_starts(data, tasks_data, map_data['node_names'])
    if stage_times is not None:
        stage_times.part("execution_profiles")
    received_at = converter._optional_timestamp(
        active_plan_received_at, "active_plan_received_at"
    )
    if received_at is None:
        diagnostics.append(
            "active_plan_received_at was not supplied; wall-clock alignment is unavailable"
        )
    context = PlanningTimeContext(
        plan_id=str(payload.get("planId")) if payload.get("planId") is not None else None,
        task_id=str(task_id) if task_id is not None else None,
        active_plan_origin_timestamp=received_at,
        active_plan_received_at=received_at,
        robot_name_by_agv_id=dict(identity["robot_name_by_agv_id"]),
        created_at=received_at,
    )

    map_data["rms_context"] = {
        "contract": "RDS x Path Planner v2.0 / active request 2.3.2",
        "wire_active_data": wire_data,
        "robot_name_by_agv_id": identity["robot_name_by_agv_id"],
        "agv_id_by_robot_name": identity["agv_id_by_robot_name"],
        "task_id_by_robot_name": identity["task_id_by_robot_name"],
        "group_by_agv_id": identity["group_by_agv_id"],
        "target_stations_by_robot": target_stations,
        "control_areas": normalized_control_areas,
        "control_areas_full": deepcopy(wire_data["controlAreas"]),
        "nav_task_queue_map": deepcopy(wire_data["navTaskQueueMap"]),
        "running_task_map": deepcopy(wire_data["runningTaskMap"]),
        "task_status_map": deepcopy(wire_data["taskStatusMap"]),
        "locked_stations": deepcopy(wire_data["lockedStations"]),
        "forbidden_area": deepcopy(wire_data["forbiddenArea"]),
        "elevator_map": deepcopy(wire_data.get("robotForElevatorFSMMap", {})),
        "robot_run_dto_list_map": deepcopy(wire_data["robotRunDTOListMap"]),
        "task_priority_by_robot": priorities,
        "planning_time_context": context,
        "active_execution_prefixes": execution_prefixes,
        "diagnostics": diagnostics,
    }
    from wireless.rms_execution_timeline import business_roles
    map_data['rms_context']['business_roles'] = business_roles(wire_data)
    if stage_times is not None:
        stage_times.part("build_context")
    return InternalPlanningInput(robots_data, tasks_data, map_data, context)


def _normalize_realtime_for_current_converter(payload: Mapping[str, Any], *, edges=None) -> Dict[str, Any]:
    """Keep wire semantics while normalizing nullable package values for current parser."""
    value = _normalize_forbidden_paths_for_processing(payload, edges=edges)
    for robot, status in value["data"]["taskStatusMap"].items():
        if status.get("task_status_package") is None:
            status["task_status_package"] = {}
    return value


def normalize_realtime_for_processing(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a wire snapshot and return the core-compatible semantic equivalent."""
    validate_realtime_envelope(payload)
    return _normalize_realtime_for_current_converter(payload)


_REALTIME_MAPS = RealtimeMaps()


def to_internal_realtime(
    payload: Mapping[str, Any],
    *,
    snapshot_received_at: Optional[float],
    planning_time_context: Any = None,
    node_stay_time: float = NODE_STAY_TIME,
    default_speed: float = 1.0,
):
    normalized = normalize_realtime_for_processing(payload)
    result = RMSRealtimeSnapshotConverter(
        default_speed=default_speed,
        default_node_stay_time=node_stay_time,
    ).convert(
        normalized,
        snapshot_received_at=snapshot_received_at,
        _maps=_REALTIME_MAPS,
        planning_time_context=planning_time_context,
        node_stay_time=node_stay_time,
    )
    from wireless.rms_execution_timeline import execution_profile, boundary_eta, _legacy_wait_padding_indices
    data = normalized['data']
    context = result.map_data['rms_context']
    profiles = {}
    nav_callback_ranges = {}
    for agv, robot in context['robot_name_by_agv_id'].items():
        group = context['group_by_agv_id'][agv]
        converted_path = list(result.runtime_paths_by_agv_id.get(agv, []) or [])
        converted_boundary = int(result.replan_start_index_by_agv_id.get(agv, 0) or 0)
        profile = execution_profile(data, robot, result.map_data['node_id_by_group_and_name'], group,
                                    select_current_task_status, RMSInputError,
                                    allow_unreported_stationary_task=True, topology=result.map_data["station_topology"])
        if not profile['path']:
            continue
        # Capture the actual queue split before station reservations advance
        # the internal solver boundary. A reserved station is not a sent task.
        nav_start_index = int(profile['boundary'])
        _protect_elevator_exit(data, robot, profile, result.map_data['node_names'])
        # The converter has already combined the dispatched prefix with the
        # station-lock boundary.  Carry that boundary into the timing profile
        # instead of letting taskStatusMap reduce it to the current edge.
        if converted_path:
            converted_boundary = max(0, min(converted_boundary, len(converted_path) - 1))
            boundary_node = int(converted_path[converted_boundary])
            candidates = [
                index for index in range(int(profile['boundary']), len(profile['path']))
                if int(profile['path'][index]) == boundary_node
            ]
            if candidates:
                profile['boundary'] = max(int(profile['boundary']), int(candidates[0]))
        nav = list(data['navTaskQueueMap'].get(robot, []) or [])
        if nav:
            nodes = result.map_data['station_topology'].walk(group, nav, RMSInputError,
                                                             profile['path'][nav_start_index])
            nav_path = [node for i, node in enumerate(nodes) if not i or nodes[i - 1] != node]
            if list(profile['path'][nav_start_index:]) != nav_path:
                raise RMSInputError(f'{robot}: cannot align unsent queue with execution task order')
            running = list(data['runningTaskMap'].get(robot, []) or [])
            padding = _legacy_wait_padding_indices(running + nav)
            retained = []
            position = nav_start_index
            for index, step in enumerate(nav):
                if position >= int(profile['boundary']):
                    break
                if len(running) + index not in padding:
                    retained.append(deepcopy(step))
                if step['startPoint'] != step['endPoint']:
                    position += 1
            # These unsent waits are returned unchanged with the retained
            # prefix, so their duration must also remain in its time windows.
            for index in range(nav_start_index, int(profile['boundary'])):
                if index in profile['waits']:
                    profile['fixed_waits'][index] = profile['waits'][index]
                    profile['fixed_slots'][index] = profile['slots'].get(index, 0)
            nav_callback_ranges[agv] = {
                'start_index': nav_start_index,
                'boundary_index': int(profile['boundary']),
                'start_node': int(nav_path[0]),
                'end_node': int(nav_path[-1]),
                'retained_steps': retained,
            }
        profile['origin'] = float(result.aligned_snapshot_time or 0.)
        profiles[agv] = profile
        result.runtime_paths_by_agv_id[agv] = list(profile['path'])
        result.running_prefix_len_by_agv_id[agv] = profile['boundary'] + 1
        result.replan_start_index_by_agv_id[agv] = profile['boundary']
        result.lock_terminal_index_by_agv_id[agv] = profile['boundary']
        result.frozen_prefix_by_agv_id[agv] = profile['path'][:profile['boundary'] + 1]
        result.replan_path_by_agv_id[agv] = profile['path'][profile['boundary']:]
        result.replan_start_time_by_agv_id[agv] = boundary_eta(profile, default_speed)
        if agv in result.task_status_by_agv_id and profile['fixed_waits'].get(0) is not None:
            result.task_status_by_agv_id[agv]['remaining_wait_time'] = profile['fixed_waits'][0]
        context['diagnostics'].append(f'{robot}: inferred source locks={sorted(profile["inferred_locks"])}')
    context['execution_profiles'] = profiles
    context['nav_callback_ranges'] = nav_callback_ranges
    from wireless.rms_execution_timeline import business_roles
    context['business_roles'] = business_roles(realtime_data=data)
    return result


def _topology_tables(active_payload: Mapping[str, Any], prepared=None):
    if prepared is None:
        validate_active_envelope(active_payload)
        edges, nodes = _RMSInternalBuilder()._normalize_edges(active_payload["data"]["pathList"])
        topology = DirectedStations(edges, nodes)
    else:
        topology, edges = prepared.tables(active_payload)
    data = active_payload["data"]
    area = data['forbiddenArea']
    rules = grouped_forbidden_paths(area.get('forbiddenPaths', []), edges, ContractError)
    forbidden = {(r['groupName'], r['startPoint'], r['endPoint']) for r in rules}
    return topology, set(area['forbiddenPoints']), forbidden


def _wait_encoding_indices(
    robot: str,
    group: str,
    steps: Sequence[Mapping[str, Any]],
) -> set[int]:
    """Recognize consecutive one-second (or final fractional) wait slices."""
    indices: set[int] = set()
    i = 0
    while i < len(steps):
        step = steps[i]
        start = step.get("startPoint")
        end = step.get("endPoint")
        if start != end:
            i += 1
            continue
        j = i + 1
        while (
            j < len(steps)
            and steps[j].get("startPoint") == start
            and steps[j].get("endPoint") == end
        ):
            j += 1
        run = list(steps[i:j])
        lengths = [
            _finite(item.get("totalCurveLength"), f"result[{robot!r}].pathPlanning[{i+k}].totalCurveLength", nonnegative=True)
            for k, item in enumerate(run)
        ]
        if not lengths or any(value <= 0 or value > RMS_WAIT_SLICE_SECONDS + 1e-9
                              for value in lengths):
            raise OutputSemanticError(
                f"{robot}: stationary waits at {start} must be positive slices <= 1 second"
            )
        indices.update(range(i, j))
        i = j
    return indices


def validate_algorithm_results(active_payload: Mapping[str, Any], results: Sequence[Mapping[str, Any]], expected_robot_ids=None, *, _prepared=None) -> None:
    """Enforce PDF section 5.5 before any success callback is sent."""
    data = active_payload["data"]
    agents = list(data["agents"])
    agents_by_robot = {str(a["robotName"]): a for a in agents}
    by_robot = {str(item.get("robotName")): item for item in results}
    if len(by_robot) != len(results):
        raise ContractError("result contains duplicate robotName")
    expected = set(agents_by_robot) if expected_robot_ids is None else set(expected_robot_ids)
    if not expected or not expected <= set(agents_by_robot) or set(by_robot) != expected:
        raise ContractError("result robot set must equal selected robotIds")
    topology, forbidden_points, forbidden_edges = _topology_tables(active_payload, _prepared)

    for robot in expected:
        agent = agents_by_robot[robot]
        item = _obj(by_robot[robot], f"result[{robot!r}]")
        _exact_keys(item, ("robotName", "pathPlanning"), f"result[{robot!r}]")
        steps = _arr(item.get("pathPlanning"), f"result[{robot!r}].pathPlanning")
        if not steps:
            raise ContractError(f"{robot}: success pathPlanning must not be empty")
        group = str(agent["groupName"])
        for i, raw in enumerate(steps):
            step = _obj(raw, f"result[{robot!r}].pathPlanning[{i}]")
            _exact_keys(step, ("startPoint", "endPoint", "totalCurveLength"), f"result[{robot!r}].pathPlanning[{i}]")
            for field in ("startPoint", "endPoint"):
                _str(step.get(field), f"result[{robot!r}].pathPlanning[{i}].{field}")
            _finite(step.get("totalCurveLength"), f"result[{robot!r}].pathPlanning[{i}].totalCurveLength", nonnegative=True)
        if steps[0]['startPoint'] != agent['startPoint'] or steps[-1]['endPoint'] != agent['endPoint']:
            raise ContractError(f"{robot}: result endpoints do not match input Agent")
        if any(left['endPoint'] != right['startPoint'] for left, right in zip(steps, steps[1:])):
            raise ContractError(f"{robot}: pathPlanning is discontinuous")
        _wait_encoding_indices(robot, group, steps)
        start_node = topology.boundary(group, agent['startPoint'], data.get('runningTaskMap', {}).get(robot, []),
                                       data.get('navTaskQueueMap', {}).get(robot, []), OutputSemanticError)
        if start_node is None:
            raise OutputSemanticError(f"{robot}: cannot identify the map of the first station")
        nodes = topology.walk(group, steps, OutputSemanticError, start_node)
        if nodes[-1] != topology.destination(group, agent['endPoint'], start_node, OutputSemanticError):
            raise OutputSemanticError(f"{robot}: path terminates on a different map")
        for u, v in zip(nodes, nodes[1:]):
            source_group, start = topology.keys[u]
            end = topology.keys[v][1]
            if start in forbidden_points or end in forbidden_points or (
                u != v and (source_group, start, end) in forbidden_edges
            ):
                raise ContractError(f"{robot}: result enters forbidden point/edge {source_group}:{start}->{end}")


def build_results_from_context(active_payload: Mapping[str, Any], context: Mapping[str, Any], robot_ids=None, *, _prepared=None) -> List[Dict[str, Any]]:
    """Convert ``main()``-style context into section 2.3.5 inner result list.

    Internal waits use the agreed four-occurrence wire representation; unknown
    region waits reserve the last five seconds as the renewal trigger segment.
    """
    if context.get("final_conflicts"):
        raise RMSInputError("active planning still has unresolved conflicts")
    if _prepared is None:
        validate_active_envelope(active_payload)
    elif _prepared.payload is not active_payload:
        raise ValueError("Mismatched result snapshot")
    data = active_payload["data"]
    map_data = context.get("map_data", {}) or {}
    rms_ctx = map_data.get("rms_context", {}) or {}
    agv_by_robot = rms_ctx.get("agv_id_by_robot_name", {}) or {}
    node_keys = list(map_data.get("node_keys", []) or [])
    node_names = list(map_data.get("node_names", []) or [])
    timeline = context.get("timeline_engine")
    agv_to_task = context.get("agv_to_task", {}) or {}
    path_results = context.get("path_results", {}) or {}
    topology = map_data.get('station_topology') or _topology_tables(active_payload)[0]

    def station(node: int, fallback_group: str) -> Tuple[str, str]:
        n = int(node)
        if 0 <= n < len(node_keys):
            group, name = node_keys[n]
            if group != fallback_group:
                raise OutputSemanticError(f"站点 {name} 属于分组 {group}，机器人分组为 {fallback_group}")
            return str(group), str(name)
        if 0 <= n < len(node_names):
            return fallback_group, str(node_names[n])
        raise OutputSemanticError(f"unknown internal node id {n}")

    results: List[Dict[str, Any]] = []
    for agent in data["agents"]:
        robot = str(agent["robotName"])
        if robot_ids is not None and robot not in robot_ids:
            continue
        group = str(agent["groupName"])
        agv_id = agv_by_robot.get(robot)
        if agv_id is None:
            # Fallback for contexts whose mapping has not been enriched yet.
            for candidate, task_id in agv_to_task.items():
                task = next((t for t in context.get("tasks_data", []) if t.get("id") == task_id), None)
                if task and task.get("rms_robot_name") == robot:
                    agv_id = int(candidate)
                    break
        if agv_id is None:
            raise OutputSemanticError(f"cannot resolve internal AGV id for {robot}")
        path: List[int] = []
        if timeline is not None and hasattr(timeline, "get_agv_path"):
            path = list(timeline.get_agv_path(int(agv_id)) or [])
        if not path:
            task_id = agv_to_task.get(int(agv_id))
            path = list((path_results.get(task_id, {}) or {}).get("path", []) or [])
        if not path:
            raise OutputSemanticError(f"{robot}: final internal path is empty")

        timeline_record = None
        if timeline is not None:
            timeline_record = getattr(timeline, "timelines", {}).get(int(agv_id))

        def wait_duration(index: int) -> float:
            if timeline_record is None:
                return 0.0
            arrivals = list(getattr(timeline_record, "arrival_times", []) or [])
            leaves = list(getattr(timeline_record, "leave_times", []) or [])
            if not (0 <= index < len(arrivals) and index < len(leaves)):
                return 0.0
            dwell = max(0.0, float(leaves[index]) - float(arrivals[index]))
            base = max(0.0, float(getattr(timeline_record, "node_stay_time", 0.0) or 0.0))
            execution = getattr(timeline, 'rms_execution_profiles', {}).get(int(agv_id), {})
            fixed_waits = execution.get('fixed_waits', {})
            if index in fixed_waits:
                base = float(fixed_waits[index])
            extra = max(0.0, dwell - base)
            return extra

        steps: List[Dict[str, Any]] = []
        prefix = rms_ctx.get('active_execution_prefixes', {}).get(int(agv_id), [])
        index = max(0, len(prefix) - 1)
        if prefix and path[:len(prefix)] != prefix:
            raise OutputSemanticError(f'{robot}: dispatched prefix changed')
        execution = getattr(timeline, 'rms_execution_profiles', {}).get(int(agv_id), {})
        steps.extend(execution.get('committed_steps', ()))
        while index < len(path):
            run_end = index
            while run_end + 1 < len(path) and int(path[run_end + 1]) == int(path[index]):
                run_end += 1
            run_length = run_end - index + 1
            if run_length != 1:
                raise OutputSemanticError(
                    f"{robot}: node {path[index]} occurs {run_length} consecutive times; "
                    "planner-side paths must contain one physical node; wait expansion is output-only"
                )

            gu, start = station(int(path[index]), group)
            wait_seconds = wait_duration(index)
            if wait_seconds > 1e-9:
                for length in split_wait_duration(wait_seconds):
                    steps.append({
                        "startPoint": start,
                        "endPoint": start,
                        "totalCurveLength": float(length),
                    })

            next_index = run_end + 1
            if next_index >= len(path):
                break
            gv, end = station(int(path[next_index]), group)
            source, target = topology.native.get((gu, start)), topology.native.get((gv, end))
            lengths = topology.lengths.get((source, target))
            if not lengths:
                raise OutputSemanticError(f"{robot}: {gu}:{start}->{gv}:{end} is not an input topology edge")
            steps.append({
                "startPoint": start,
                "endPoint": end,
                # Existing solver matrix keeps the shortest duplicate directed edge.
                "totalCurveLength": float(min(lengths)),
            })
            index = next_index
        if len(path) == 1 and not steps:
            _, name = station(int(path[0]), group)
            steps = [{"startPoint": name, "endPoint": name,
                      "totalCurveLength": RMS_WAIT_LOCK_EPSILON} for _ in range(3)]
        results.append({"robotName": robot, "pathPlanning": steps})

    validate_algorithm_results(active_payload, results, expected_robot_ids=robot_ids, _prepared=_prepared)
    return results


def build_callback_payload(
    *,
    status: str,
    task_id: str,
    processing_time: str,
    inner_results: Sequence[Mapping[str, Any]],
    info: Optional[str] = None,
) -> Dict[str, Any]:
    _str(status, "callback.status")
    _str(task_id, "callback.taskId")
    _str(processing_time, "callback.processingTime")
    payload = {
        "status": status,
        "taskId": task_id,
        "processingTime": processing_time,
        "result": json.dumps(list(inner_results), ensure_ascii=False, separators=(",", ":")),
    }
    if info is not None:
        payload["info"] = info
    return payload


def build_failure_callback(*, task_id: str, processing_time: str = "0ms",
                           info: Optional[str] = None) -> Dict[str, Any]:
    return build_callback_payload(
        status="failed",
        task_id=task_id,
        processing_time=processing_time,
        inner_results=[],
        info=info,
    )
