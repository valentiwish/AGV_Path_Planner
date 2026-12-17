from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rms_topology import DirectedStations, edge_node_keys, grouped_forbidden_paths, resolve_elevator_edges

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
        seen_edges = set()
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

            # RMS can supply one identical topology for every agent. Validate every
            # entry, then collapse only equal group, direction AND length records.
            key = (group, start, end, length)
            if key in seen_edges:
                continue
            seen_edges.add(key)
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
        from planning.search import DirectedNeighbors
        topology = DirectedStations(edges, node_keys)
        node_id_by_key = topology.lookup
        node_count = len(node_keys)
        reachable = np.zeros((node_count, node_count), dtype=np.uint8)
        distance = np.zeros((node_count, node_count), dtype=float)
        edge_enabled = np.zeros((node_count, node_count), dtype=np.uint8)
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
            # repeat an edge, so retain distinct parallel lengths while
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
        from planning.permissions import for_map
        rules = for_map(node_keys)
        enabled = np.ones((1, node_count), dtype=int)
        if rules:
            for node in rules.disabled:
                enabled[0, node] = 0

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
            "node_enabled": enabled,
            "station_rules": rules,
            "edge_enabled": edge_enabled,
            "node_names": names,
            "node_keys": list(node_keys),
            "station_topology": topology,
            "directed_neighbors": DirectedNeighbors(topology),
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

            agv_id = self.robot_id(robot_name)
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
        if type(value) is not dict and not isinstance(value, Mapping):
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
            default_node_stay_time: Optional[float] = None,
            create_on_timezone: Optional[tzinfo] = None,
            clock_drift_warning_seconds: float = 5.0,
    ):
        super().__init__(default_speed=default_speed)
        if default_node_stay_time is None:
            default_node_stay_time = self.default_dwell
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
        normalized_edges, node_keys = self._normalize_edges(path_list, diagnostics)
        map_data = self._build_map(normalized_edges, node_keys)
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
    if type(value) is not dict and not isinstance(value, Mapping):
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
    if len(value) == len(expected) and value.keys() == set(expected):
        return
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


def _validate_locked_stations(raw: Any) -> None:
    mapping = _obj(raw, "data.lockedStations")
    for station, robot in mapping.items():
        _str(station, "data.lockedStations.key")
        _str(robot, f"data.lockedStations[{station!r}]")


def _validate_elevator_map(raw: Any) -> None:
    mapping = _obj(raw, "data.robotForElevatorFSMMap")
    for robot, state in mapping.items():
        _str(robot, "data.robotForElevatorFSMMap.key")
        if isinstance(state, bool) or not isinstance(state, int) or not 0 <= state <= 9:
            raise ContractError(f"data.robotForElevatorFSMMap[{robot!r}] must be integer 0..9")


def select_current_task_status(package, running):
    """Resolve controller status against task identity and reported endpoints.

    Keep history intact; later entries win only among matching task reports.
    An unmatched historical failure must not classify a different running task.
    """
    history = package.get('task_status_list', []) or []
    by_id = {s.get('taskId'): s for s in running}
    for item in reversed(history):
        step = by_id.get(item.get('task_id'))
        if step is not None and (
                step.get('startPoint'), step.get('endPoint')) == (
                package.get('source_name'), package.get('target_name')):
            return item
    if not running:
        return next((s for s in reversed(history) if s.get('status') in (4, 5, 6, 7)), None)
    return None


def processing_copy(payload):
    """Copy only containers changed by normalization. The path list is read-only."""
    data = dict(payload["data"])
    data["controlAreas"] = [dict(area) for area in data["controlAreas"]]
    data["forbiddenArea"] = dict(data["forbiddenArea"])
    if "taskStatusMap" in data:
        data["taskStatusMap"] = {k: dict(s) for k, s in data["taskStatusMap"].items()}
    return dict(payload, data=data)
