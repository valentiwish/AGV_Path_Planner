from __future__ import annotations

import json
import math
import re
import threading
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, tzinfo
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


from planning.conversion import (
    ContractError, OutputSemanticError, PlanningTimeContext, InternalPlanningInput, InternalRealtimeInput,
    RMSInputError, RMSRealtimeSnapshotConverter as BaseConverter, _RMSInternalBuilder,
    RMS_WAIT_SLICE_SECONDS, RMS_WAIT_LOCK_EPSILON, STEP_FIELDS, ROBOT_RUN_FIELDS, split_wait_duration,
    _obj, _arr, _str, _finite, _exact_keys, _validate_path_list, _validate_agents, _validate_step_map,
    _validate_locked_stations, _validate_elevator_map, select_current_task_status, processing_copy,
)
from planning.results import build_results, validate_results


class RMSRealtimeSnapshotConverter(BaseConverter):
    robot_id = staticmethod(robot_id_for_name)
    default_dwell = NODE_STAY_TIME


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
    """Prepare an internal copy with group-specific forbidden paths."""
    value = processing_copy(payload)
    # The target DTO permits nullable control-area text fields, while the
    # existing core parser expects areaContainPoints to decode as an array.
    # Normalize only the internal copy; rms_context retains the original wire data.
    for area in value["data"]["controlAreas"]:
        if area.get("areaContainPoints") is None:
            area["areaContainPoints"] = "[]"
    area = value["data"]["forbiddenArea"]
    rules = area.setdefault("forbiddenPaths", [])
    if rules:
        edges, _ = _RMSInternalBuilder()._normalize_edges(value["data"]["pathList"])
        area["forbiddenPaths"] = grouped_forbidden_paths(rules, edges, ContractError)
    return value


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
    commit_roles: bool = True,
):
    """Build planning input from this request. The HTTP adapter validates once."""
    if not validated:
        validate_active_envelope(payload)
        if stage_times is not None:
            stage_times.part("contract_validation")
    wire_data = payload["data"]
    data = _normalize_realtime_for_current_converter(payload)["data"]
    if stage_times is not None:
        stage_times.part("copy_normalize_input")
    converter = RMSRealtimeSnapshotConverter(default_speed=default_speed)
    diagnostics: List[str] = []
    normalized_edges, node_keys = converter._normalize_edges(data["pathList"], diagnostics)
    if diagnostics:
        algorithm_log("[TOPOLOGY] " + " | ".join(diagnostics))
    if stage_times is not None:
        stage_times.part("normalize_edges")
    map_data = converter._build_map(normalized_edges, node_keys)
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
        if data['runningTaskMap'].get(robot) and profile['path'] and not any(
                map_data['node_names'][idx] == agent['startPoint'] for idx in profile['path']):
            raise RMSInputError(f'{robot}: requested active start is unreachable in remaining runtime queue')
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
        "forbidden_edges": {(r['groupName'], r['startPoint'], r['endPoint'])
                            for r in data['forbiddenArea']['forbiddenPaths']},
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
    map_data['rms_context']['business_roles'] = business_roles(wire_data, commit=commit_roles)
    if stage_times is not None:
        stage_times.part("build_context")
    return InternalPlanningInput(robots_data, tasks_data, map_data, context)


def _normalize_realtime_for_current_converter(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep wire semantics while normalizing nullable package values for current parser."""
    value = _normalize_forbidden_paths_for_processing(payload)
    for robot, status in value["data"]["taskStatusMap"].items():
        if status.get("task_status_package") is None:
            status["task_status_package"] = {}
    return value


def normalize_realtime_for_processing(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a wire snapshot and return the core-compatible semantic equivalent."""
    validate_realtime_envelope(payload)
    return _normalize_realtime_for_current_converter(payload)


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
        planning_time_context=planning_time_context,
        node_stay_time=node_stay_time,
    )
    from wireless.rms_execution_timeline import execution_profile, boundary_eta
    from planning.occupancy import callback_range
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
        pending = callback_range(data, robot, group, result.map_data['station_topology'],
                                 profile, nav_start_index, RMSInputError)
        if pending is not None:
            nav_callback_ranges[agv] = pending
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


def validate_algorithm_results(active_payload, results, expected_robot_ids=None):
    validate_active_envelope(active_payload)
    validate_results(active_payload, results, expected_robot_ids)


def build_results_from_context(active_payload, context, robot_ids=None, *, validated=False):
    if not validated:
        validate_active_envelope(active_payload)
    return build_results(active_payload, context, robot_ids, validated=validated)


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
