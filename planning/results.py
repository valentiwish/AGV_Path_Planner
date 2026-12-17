"""Build executable commands and verify identity, endpoints, topology and timing."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Tuple
import math
from copy import deepcopy

from rms_topology import DirectedStations, grouped_forbidden_paths
from planning.conversion import (
    ContractError, OutputSemanticError, RMSInputError, RMS_WAIT_LOCK_EPSILON, RMS_WAIT_SLICE_SECONDS,
    _RMSInternalBuilder, _obj, _exact_keys, _arr, _finite, _str, split_wait_duration,
)


def _topology_tables(active_payload: Mapping[str, Any]):
    data = active_payload["data"]
    edges, nodes = _RMSInternalBuilder()._normalize_edges(data['pathList'])
    area = data['forbiddenArea']
    rules = grouped_forbidden_paths(area.get('forbiddenPaths', []), edges, ContractError)
    forbidden = {(r['groupName'], r['startPoint'], r['endPoint']) for r in rules}
    return DirectedStations(edges, nodes), set(area['forbiddenPoints']), forbidden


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


def validate_results(active_payload: Mapping[str, Any], results: Sequence[Mapping[str, Any]],
                     expected_robot_ids=None, *, tables=None) -> None:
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
    topology, forbidden_points, forbidden_edges = tables or _topology_tables(active_payload)
    from planning.permissions import for_map
    rules = for_map(topology.keys)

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
        if rules and not rules.permits(nodes):
            raise OutputSemanticError(f"{robot}: station permissions prohibit result")
        if nodes[-1] != topology.destination(group, agent['endPoint'], start_node, OutputSemanticError):
            raise OutputSemanticError(f"{robot}: path terminates on a different map")
        for step, u, v in zip(steps, nodes, nodes[1:]):
            source_group, start = topology.keys[u]
            end = topology.keys[v][1]
            if u != v and step['totalCurveLength'] == 0 and 0 not in topology.lengths[u, v]:
                raise ContractError(f"{robot}: zero length is not configured for {source_group}:{start}->{end}")
            if start in forbidden_points or end in forbidden_points or (
                u != v and (source_group, start, end) in forbidden_edges
            ):
                raise ContractError(f"{robot}: result enters forbidden point/edge {source_group}:{start}->{end}")


def build_results(active_payload: Mapping[str, Any], context: Mapping[str, Any],
                  robot_ids=None, *, validated=False) -> List[Dict[str, Any]]:
    """Convert ``main()``-style context into section 2.3.5 inner result list.

    Encode stationary waits in positive slices of at most one second.
    """
    if context.get("final_conflicts"):
        raise RMSInputError("active planning still has unresolved conflicts")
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

        arrivals = getattr(timeline_record, "arrival_times", ()) or ()
        leaves = getattr(timeline_record, "leave_times", ()) or ()
        execution = getattr(timeline, 'rms_execution_profiles', {}).get(int(agv_id), {})
        fixed_waits = execution.get('fixed_waits', {})

        def wait_duration(index: int) -> float:
            if not (0 <= index < len(arrivals) and index < len(leaves)):
                return 0.0
            dwell = max(0.0, float(leaves[index]) - float(arrivals[index]))
            base = max(0.0, float(getattr(timeline_record, "node_stay_time", 0.0) or 0.0))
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

    # The service owns a validated input until ACK and builds the map from that
    # same input. External callers may supply a different payload, so recheck it.
    tables = None
    if validated and 'forbidden_edges' in rms_ctx:
        tables = (topology, set(data['forbiddenArea']['forbiddenPoints']), rms_ctx['forbidden_edges'])
    validate_results(active_payload, results, expected_robot_ids=robot_ids, tables=tables)
    return results
