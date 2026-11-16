"""Active optical planning. A requested boundary is not a position report."""
from station_planner import plan_stations
from .active_contract import (
    ContractError, InternalPlanningInput, _RMSInternalBuilder,
    _normalize_forbidden_paths_for_processing, _topology_tables,
    validate_active_envelope,
)


def convert(payload):
    validate_active_envelope(payload)
    data = _normalize_forbidden_paths_for_processing(payload)["data"]
    builder = _RMSInternalBuilder()
    edges, nodes = builder._normalize_edges(data["pathList"])
    graph = builder._build_map(edges, nodes)
    diagnostics = []
    areas = builder._apply_full_control_areas(graph, data["controlAreas"], diagnostics)
    builder._apply_forbidden_area(graph, data["forbiddenArea"], diagnostics)
    robots, tasks, identity = builder._build_agents_and_tasks(data["agents"], graph)
    by_name = graph["node_id_by_group_and_name"]
    if set(data["robotRunDTOListMap"]) - set(identity["agv_id_by_robot_name"]):
        raise ContractError("business targets reference a robot outside agents")
    for task in tasks:
        name, group = task["rms_robot_name"], task["rms_group_name"]
        business = data["robotRunDTOListMap"].get(name, {})
        stations = business.get("stationList", [])
        identity["target_stations_by_robot"][name] = stations
        try:
            task["waypoints"] = [by_name[group, point] for point in stations]
        except KeyError as exc:
            raise ContractError(f"{name}: unknown business station {exc}") from exc
        task["priority"] = business.get("priority", 1)
    # The wire provides planning boundaries and real station locks, not
    # transit progress or the trigger ID of a multi-agent request.
    locks = data["lockedStations"]
    if len(robots) == 1:
        robot, task = robots[0], tasks[0]
        name = robot["rms_robot_name"]
        start = graph["node_names"][task["start"]]
        if locks.get(start, name) == name and all(owner != name or point == start
                                                  for point, owner in locks.items()):
            robot["current_site"] = task["start"]
    graph["rms_context"] = dict(identity, locked_stations=locks, control_areas=areas,
                                elevator_map=data["robotForElevatorFSMMap"])
    return InternalPlanningInput(robots, tasks, graph)


def plan(payload, task_id, maneuvers=None):
    internal = convert(payload)
    # Publish updated yield intentions only after the whole result validates.
    updated = dict(maneuvers or {})
    plans = plan_stations(internal, updated)
    graph = internal.map_data
    table, forbidden_points, forbidden_edges = _topology_tables(payload)
    results = []
    identity = graph["rms_context"]
    for agent in payload["data"]["agents"]:
        name, group = agent["robotName"], agent["groupName"]
        nodes, wait = plans[name]
        path = [graph["node_names"][n] for n in nodes]
        if not path or path[0] != agent["startPoint"]:
            raise ContractError(f"{name}: result does not match frozen start")
        steps = []
        if wait:
            # One execution item and two zero-execution RDS padding records.
            steps.extend(dict(startPoint=path[0], endPoint=path[0], totalCurveLength=value)
                         for value in (5., .001, .001))
            if len(path) == 1:
                # No traversal, including when a new ban covers the boundary.
                # The original destination and business stations stay pending.
                results.append(dict(robotName=name, pathPlanning=steps))
                continue
        if path[-1] != agent["endPoint"]:
            raise ContractError(f"{name}: result does not match frozen boundaries")
        if set(path) & forbidden_points:
            raise ContractError(f"{name}: path enters a forbidden station")
        cursor = 0
        for station in identity["target_stations_by_robot"][name]:
            try:
                cursor = path.index(station, cursor)
            except ValueError as exc:
                raise ContractError(f"{name}: business station order changed") from exc
        for start, end in zip(path, path[1:]):
            key = group, start, end
            if key not in table or key in forbidden_edges or {start, end} & forbidden_points:
                raise ContractError(f"{name}: invalid directed segment {start}->{end}")
            steps.append(dict(startPoint=start, endPoint=end, totalCurveLength=min(table[key])))
        if not steps:
            steps = [dict(startPoint=path[0], endPoint=path[0], totalCurveLength=.001)
                     for _ in range(3)]
        results.append(dict(robotName=name, pathPlanning=steps))
    if maneuvers is not None:
        maneuvers.clear()
        maneuvers.update(updated)
    return results
