"""Optical active request DTOs, topology and constraint conversion (contract v2.1)."""
from __future__ import annotations

import json
import math
import threading
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

_ROBOT_IDS: Dict[str, int] = {}
_ROBOT_IDS_LOCK = threading.Lock()


def robot_id_for_name(robot_name: str) -> int:
    with _ROBOT_IDS_LOCK:
        if robot_name not in _ROBOT_IDS:
            _ROBOT_IDS[robot_name] = len(_ROBOT_IDS) + 1
        return _ROBOT_IDS[robot_name]


ACTIVE_FIELDS = ("pathList", "agents", "controlAreas", "navTaskQueueMap",
                 "runningTaskMap", "taskStatusMap", "lockedStations", "forbiddenArea",
                 "robotForElevatorFSMMap", "robotRunDTOListMap")
CONTROL_AREA_FIELDS = {"areaName", "mapName", "areaCenterPoint", "areaInfo",
                       "areaContainPoints", "areaType", "occupiedStatus", "robotId"}
ALLOWED_AREA_TYPES = {2, 3, 4}
STEP_FIELDS = {"taskId", "startPoint", "endPoint", "totalCurveLength", "dispatched", "completed"}
ROBOT_RUN_FIELDS = {"stationList", "priority"}

class RMSInputError(ValueError):
    """Raised when an RMS request cannot be converted without guessing."""


@dataclass
class InternalPlanningInput:
    robots_data: list
    tasks_data: list
    map_data: dict

    def as_planner_tuple(self):
        return self.robots_data, self.tasks_data, self.map_data

def _edge_node_keys(edge):
    """Virtual connections keep the native group of each endpoint."""
    return ((edge.get('_from_group', edge['groupName']), edge['startPoint']),
            (edge.get('_to_group', edge['groupName']), edge['endPoint']))


def _elevator_group_access(edges):
    """Group aliases are available only through explicitly supplied virtual edges."""
    links = {}
    for edge in edges:
        source, target = _edge_node_keys(edge)
        links.setdefault(source[0], set())
        links.setdefault(target[0], set())
        if edge['groupName'] is None:
            links[source[0]].add(target[0])
    access = {}
    for group in links:
        reached, pending = {group}, [group]
        while pending:
            for target in links[pending.pop()]:
                if target not in reached:
                    reached.add(target)
                    pending.append(target)
        access[group] = reached
    return access


class _RMSInternalBuilder:
    """Build the grouped, directed optical planning map."""

    SOURCE_TYPE = "rms_active_plan"

    def __init__(self, default_speed: float = 1.0):
        self.default_speed = self._finite_number(default_speed, "default_speed")
        if self.default_speed <= 0:
            raise RMSInputError("default_speed must be greater than zero")

    def _normalize_edges(self, values: Sequence[Any]):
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

        groups_by_name = defaultdict(set)
        for group, station in node_keys:
            groups_by_name[station].add(group)
        for edge in edges:
            if edge['groupName'] is None:
                for field, group_field in (('startPoint', '_from_group'), ('endPoint', '_to_group')):
                    groups = groups_by_name[edge[field]]
                    if len(groups) != 1:
                        raise RMSInputError(f"elevator endpoint {edge[field]} must identify one existing grouped station")
                    edge[group_field] = next(iter(groups))

        return edges, node_keys

    def _build_map(self, edges, node_keys):
        node_id_by_key = {key: index for index, key in enumerate(node_keys)}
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
            source_key, target_key = _edge_node_keys(edge)
            source = node_id_by_key[source_key]
            target = node_id_by_key[target_key]

            # The legacy solver stores one weight per directed pair.  RMS may
            # repeat an edge, so retain every wire edge in topology_edges while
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
        if any(edge['groupName'] is None for edge in edges):
            # Aliases point to existing node IDs, never to duplicated nodes.
            # The directed adjacency matrix still requires an actual edge.
            for group, accessible in _elevator_group_access(edges).items():
                for native_group, station in node_keys:
                    if native_group in accessible:
                        node_id_by_key.setdefault((group, station), node_id_by_key[(native_group, station)])
        if any(len(ids) > 1 for ids in node_ids_by_name.values()):
            raise RMSInputError("station identifiers must be globally unique across participating maps")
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

        lookup = map_data["node_id_by_group_and_name"]
        for edge in forbidden_area["forbiddenPaths"]:
            source = lookup.get((edge["groupName"], edge["startPoint"]))
            target = lookup.get((edge["groupName"], edge["endPoint"]))
            if source is None or target is None or not map_data["reachable"][source, target]:
                diagnostics.append(
                    "forbiddenPaths references unknown directed edge "
                    f"{edge['groupName']}:{edge['startPoint']}->{edge['endPoint']}"
                )
                continue
            map_data["edge_enabled"][source, target] = 0


    def _build_agents_and_tasks(self, agents, map_data):
        robots_data = []
        tasks_data = []
        robot_name_by_agv_id = {}
        agv_id_by_robot_name = {}
        task_id_by_robot_name = {}
        group_by_agv_id = {}
        target_stations_by_robot = {}
        lookup = map_data["node_id_by_group_and_name"]

        for index, raw in enumerate(agents):
            path = f"data.agents[{index}]"
            agent = self._object(raw, path)
            robot_name = self._required_string(agent.get("robotName"), f"{path}.robotName")
            group = self._required_string(agent.get("groupName"), f"{path}.groupName")
            start = self._required_string(agent.get("startPoint"), f"{path}.startPoint")
            end = self._required_string(agent.get("endPoint"), f"{path}.endPoint")
            if robot_name in agv_id_by_robot_name:
                raise RMSInputError(f"duplicate data.agents robotName {robot_name!r}")

            start_id = lookup.get((group, start))
            end_id = lookup.get((group, end))
            if start_id is None:
                raise RMSInputError(f"机器人 {robot_name} 的起点站点 {start} 不存在于地图组 {group}；请检查地图站点配置")
            if end_id is None:
                raise RMSInputError(f"机器人 {robot_name} 的目标站点 {end} 不存在于地图组 {group}；请检查地图站点配置")

            agv_id = robot_id_for_name(robot_name)
            task_id = index + 1
            robots_data.append({
                "id": agv_id,
                "model": robot_name,
                "cross_domain": False,
                "current_site": None,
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
                # The active solver uses distances/times relative to this boundary.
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

class ContractError(ValueError):
    """Wire-format or semantic contract violation."""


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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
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


def _validate_path_list(path_list: Any) -> Dict[Tuple[str, str, str], List[float]]:
    edges = _arr(path_list, "data.pathList")
    topology: Dict[Tuple[str, str, str], List[float]] = {}
    for i, raw in enumerate(edges):
        edge = _obj(raw, f"data.pathList[{i}]")
        start = _str(edge.get("startPoint"), f"data.pathList[{i}].startPoint")
        end = _str(edge.get("endPoint"), f"data.pathList[{i}].endPoint")
        group = edge.get('groupName')
        virtual = group is None or isinstance(group, str) and not group.strip()
        if virtual and start.startswith('SM') and end.startswith('SM') and start != end:
            expected = ("startPoint", "endPoint", "curveLength") + (("groupName",) if 'groupName' in edge else ())
            _exact_keys(edge, expected, f"data.pathList[{i}]")
            group = None
        else:
            _exact_keys(edge, ("groupName", "startPoint", "endPoint", "curveLength"), f"data.pathList[{i}]")
            group = _str(group, f"data.pathList[{i}].groupName")
        length = _finite(edge.get("curveLength"), f"data.pathList[{i}].curveLength", nonnegative=True)
        topology.setdefault((group, start, end), []).append(length)
    station_groups: Dict[str, set[str]] = {}
    for group, start, end in topology:
        if group is None:
            continue
        station_groups.setdefault(start, set()).add(group)
        station_groups.setdefault(end, set()).add(group)
    resolved = {}
    for (group, start, end), lengths in topology.items():
        if group is None:
            for station in (start, end):
                if len(station_groups.get(station, set())) != 1:
                    raise ContractError(f'elevator endpoint {station} must identify one existing grouped station')
            group = next(iter(station_groups[start]))
        resolved.setdefault((group, start, end), []).extend(lengths)
    return resolved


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


def _resolve_forbidden_group(
    edge: Mapping[str, Any],
    topology: Mapping[Tuple[str, str, str], List[float]],
    path: str,
) -> str:
    """Resolve the optional forbidden-edge group from matching topology edges."""
    start = _str(edge.get("startPoint"), f"{path}.startPoint")
    end = _str(edge.get("endPoint"), f"{path}.endPoint")
    raw_group = edge.get("groupName")
    if raw_group is not None and str(raw_group).strip():
        group = _str(raw_group, f"{path}.groupName")
        if (group, start, end) not in topology:
            raise ContractError(f"forbidden path is not an input topology edge: {group}:{start}->{end}")
        return group

    candidates = sorted({
        group for group, source, target in topology
        if source == start and target == end
    })
    if not candidates:
        raise ContractError(f"forbidden path is not an input topology edge: {start}->{end}")
    if len(candidates) > 1:
        raise ContractError(
            f"{path}.groupName is required because {start}->{end} exists in multiple groups: {candidates}"
        )
    return candidates[0]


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


def _normalize_forbidden_paths_for_processing(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Add an unambiguous groupName for the current core converter.

    Contract v2.0 examples permit forbidden paths with an omitted/null groupName.
    The existing matrix converter is group-aware and requires it internally.
    """
    value = deepcopy(payload)
    # The target DTO permits nullable control-area text fields, while the
    # existing core parser expects areaContainPoints to decode as an array.
    # Normalize only the internal copy; rms_context retains the original wire data.
    for area in value["data"]["controlAreas"]:
        if area.get("areaContainPoints") is None:
            area["areaContainPoints"] = "[]"
    topology = _validate_path_list(value["data"]["pathList"])
    for i, edge in enumerate(value["data"]["forbiddenArea"]["forbiddenPaths"]):
        edge["groupName"] = _resolve_forbidden_group(
            edge,
            topology,
            f"data.forbiddenArea.forbiddenPaths[{i}]",
        )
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
      1. the request carries exactly the declared field set (10 active);
      2. each field is well-formed on its own (shape only).
    No check makes one field's content depend on another field (no robot must be
    in agents, no station/edge must exist in pathList, etc.).
    """
    root = _obj(payload, "request")
    _exact_keys(root, ("data",), "request")
    data = _obj(root.get("data"), "request.data")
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
    _validate_common(payload, ACTIVE_FIELDS)
    _validate_robot_runs(payload["data"].get("robotRunDTOListMap"))

def _topology_tables(active_payload: Mapping[str, Any]):
    validate_active_envelope(active_payload)
    data = active_payload["data"]
    native_lengths = _validate_path_list(data['pathList'])
    edges, _ = _RMSInternalBuilder()._normalize_edges(data['pathList'])
    access = _elevator_group_access(edges)
    edge_lengths: Dict[Tuple[str, str, str], List[float]] = {}
    for (native_group, start, end), lengths in native_lengths.items():
        for group, accessible in access.items():
            if native_group in accessible:
                edge_lengths[(group, start, end)] = list(lengths)
    forbidden_points = set(map(str, data["forbiddenArea"]["forbiddenPoints"]))
    forbidden_edges = set()
    for i, edge in enumerate(data['forbiddenArea']['forbiddenPaths']):
        native_group = _resolve_forbidden_group(edge, native_lengths,
            f'data.forbiddenArea.forbiddenPaths[{i}]')
        for group, accessible in access.items():
            if native_group in accessible:
                forbidden_edges.add((group, edge['startPoint'], edge['endPoint']))
    return edge_lengths, forbidden_points, forbidden_edges

