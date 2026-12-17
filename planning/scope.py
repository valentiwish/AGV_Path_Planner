"""Identify active tasks that cannot keep their current executable queue."""
from __future__ import annotations


def independent_renewal(conflicts, timeline):
    """A queue renewal must not depend on an unrelated moving boundary."""
    if not all(c.description == 'STATION_WAIT_RENEWAL' for c in conflicts):
        return False
    waiting = {aid for c in conflicts for aid in c.agv_ids}
    areas = timeline.map_data['control_region_ids'].flat
    stations, regions = set(), set()
    for aid in waiting:
        for node in timeline.timelines[aid].path:
            stations.add(timeline.resources.key(node))
            if areas[node]:
                regions.add(areas[node])
    return all(timeline.resources.key(n) not in stations and areas[n] not in regions
               for aid, route in timeline.timelines.items() if aid not in waiting for n in route.path)


def request_robots(data):
    """An issued final move remains occupied and has no queue to replace."""
    running = data.get('runningTaskMap', {})
    queued = data.get('navTaskQueueMap', {})
    names = []
    for agent in data['agents']:
        name = agent['robotName']
        if agent['startPoint'] == agent['endPoint'] and running.get(name):
            sent = {s['taskId'] for s in running[name]}
            if not any(not step['completed'] and step['taskId'] not in sent
                       for step in queued.get(name, ())):
                continue
        names.append(name)
    return names


def released_holds(internal, profiles=None):
    """Re-evaluate pending holds after a release or an actual departure request."""
    from planning.alternatives import LONG_WAIT

    graph = internal.map_data
    context = graph['rms_context']
    names, areas = graph['node_names'], graph['control_region_ids'].flat
    ids = context['agv_id_by_robot_name']
    locks = context['locked_stations']
    if profiles is None:
        profiles = {ids[t['rms_robot_name']]: t.get('rms_execution_profile') for t in internal.tasks_data}
    paths = {k: v['path'] for k, v in profiles.items() if v}
    # An occupied goal is no longer a stationary obstacle when its owner
    # receives a new leg. Its exit must be planned jointly with the queue.
    leaving = {t['start'] for t in internal.tasks_data
               if t['start'] != t['goal']
               and locks.get(names[t['start']]) == t['rms_robot_name']
               and not context.get('running_task_map', {}).get(t['rms_robot_name'])
               and not context.get('nav_task_queue_map', {}).get(t['rms_robot_name'])}
    released = set()
    for task in internal.tasks_data:
        robot = task['rms_robot_name']
        aid = ids[robot]
        profile = profiles.get(aid)
        if (not profile or profile.get('committed_ride') or task['start'] == task['goal']
                or profile['boundary'] or profile.get('current_move')):
            continue
        pending = profile['waits'].get(0, 0.) - profile['fixed_waits'].get(0, 0.)
        if pending > 0. and task['goal'] in leaving:
            released.add(robot)
        if pending < LONG_WAIT:
            continue
        points = {names[n] for n in paths[aid]}
        regions = {areas[n] for n in paths[aid] if areas[n]}
        if (locks.get(names[task['start']]) == robot
                and all(locks.get(n) in (None, robot) for n in points)
                and all(names[n] not in points and areas[n] not in regions
                        for k, path in paths.items() if k != aid for n in path)):
            released.add(robot)
    return released


def must_plan(internal):
    """Include new, changed and invalid routes. Do not infer a new task from an expired clock."""
    graph = internal.map_data
    result = released_holds(internal)
    for task in internal.tasks_data:
        profile = task['rms_execution_profile']
        route = profile['path'][profile['boundary']:]
        via = iter(route)
        if (not route or route[0] != task['start'] or route[-1] != task['goal']
                or (graph.get('station_rules') and not graph['station_rules'].permits(route))
                or not all(point in via for point in task.get('waypoints', ()))
                or any(not graph['node_enabled'].flat[b] or not graph['edge_enabled'][a,b]
                       for a,b in zip(route,route[1:]))):
            result.add(task['rms_robot_name'])
    return result


def preview_fleet(internal, mode, node_stay_time, available):
    """The same fleet solver as after ACK, without invoking the formal plan runner."""
    from planning.cycle import solve

    return solve(mode, max_iters=100, enable_output=False, internal_planning_input=internal,
                 node_stay_time=node_stay_time, active_scope=frozenset(available))


def affected(internal, mode, node_stay_time, available):
    result = preview_fleet(internal, mode, node_stay_time, available)
    if result["final_conflicts"]:
        return available
    return freeze_names(internal, result["timeline_engine"], available)


def parking_dependencies(timeline):
    """A final arrival has no known departure beyond the forecast window."""
    context = timeline.map_data['rms_context']
    roles = context['business_roles']
    names = context['robot_name_by_agv_id']
    resource = timeline.resources.key
    parking = {}
    for aid, route in timeline.timelines.items():
        if roles.get(names[aid], {}).get('role') != 'intermediate':
            parking.setdefault(resource(route.path[-1]), []).append((aid, route.arrival_times[-1]))
    blocked = set()
    for aid, route in timeline.timelines.items():
        start = timeline.rms_replan_start_indices.get(aid, 0)
        for i in range(start, len(route.path) - 1):
            for owner, arrival in parking.get(resource(route.path[i]), ()):
                if owner != aid and route.unlock_times[i] > arrival + 1e-6:
                    blocked.add((names[owner], names[aid]))
    return blocked


def longest_dwell(timeline):
    return max((leave - arrival for route in timeline.timelines.values()
                for arrival, leave in zip(route.arrival_times, route.leave_times)), default=0.)


def fleet_cost(timeline):
    """Compare scope candidates on the same clock, including all fixed queues."""
    ends = [route.leave_times[-1] for route in timeline.timelines.values()]
    total = sum(ends)
    finish = total + max(ends, default=0.)
    dwell = longest_dwell(timeline)
    # Replacing a round trip by an equal-time hold does not postpone a release.
    # Preserve the bound on ordinary stops. Even a folded hold must be paid
    # for by the net fleet saving after accounting for a later finish.
    before = timeline.dwell_before_folding
    ordinary = dwell if before is None else min(dwell, before)
    return total, finish, ordinary, finish + dwell


def select_queues(available, preview):
    """Solve the full request first. A smaller scope needs its own feasibility proof."""
    available = list(available)
    internal, joint = preview(available)
    best = None if joint["final_conflicts"] else joint["timeline_engine"]
    changed = freeze_names(internal, best, available) if best else available
    active = must_plan(internal)
    # Start at invalid/new queues. A second scope may also move an existing
    # hold and resolve the actual conflicts seen with the other queues fixed.
    for minimal in (True, False):
        if not active or len(active) >= len(changed):
            break
        primary = [name for name in available if name in active]
        check, limited = preview(primary)
        issues = limited["final_conflicts"]
        blocked = set()
        if not issues:
            proposal = limited["timeline_engine"]
            blocked = parking_dependencies(proposal)
            if best is not None:
                blocked -= parking_dependencies(best)
            if not blocked and (best is None or all(
                    a <= b + 1e-6 for a, b in zip(fleet_cost(proposal), fleet_cost(best)))):
                return freeze_names(check, proposal, primary), (tuple(primary), False)
        if not minimal:
            break
        robots = check.map_data['rms_context']['robot_name_by_agv_id']
        affected = {robots[k] for issue in issues for k in issue.agv_ids if k in robots}
        affected.update(owner for owner, _ in blocked)
        for task in internal.tasks_data:
            profile = task['rms_execution_profile']
            if any(t > profile['fixed_waits'].get(i, 0.) + 1e-6 for i, t in profile['waits'].items()):
                affected.add(task['rms_robot_name'])
        active.update(affected.intersection(changed))
        if len(active) == len(primary):
            break
    if best is not None:
        return changed, (tuple(available), False)
    # Re-evaluate valid scheduled paths when route search and local resolution
    # could not produce a conflict-free fleet. No old queue is accepted unchecked.
    checked, retry = preview(available, reuse=True)
    if not retry["final_conflicts"]:
        return freeze_names(checked, retry["timeline_engine"], available), (tuple(available), True)
    return available, (tuple(available), False)


def freeze_names(internal, timeline, available):
    """Preserve request order. RMS requires a non-empty list even for an unchanged plan."""
    changed = set(changed_routes(internal, timeline))
    if not changed.issubset(available):
        raise ValueError("a dispatched-only vehicle changed during preview")
    return [name for name in available if name in changed] or available[:1]


def changed_routes(internal, timeline):
    selected = []
    for task in internal.tasks_data:
        robot = task["rms_robot_name"]
        profile = task["rms_execution_profile"]
        agv = internal.map_data["rms_context"]["agv_id_by_robot_name"][robot]
        planned = timeline.timelines.get(agv)
        if not profile["path"] or planned is None or list(planned.path) != profile["path"]:
            selected.append(robot)
            continue
        boundary = int(profile["boundary"])
        base_stay = float(planned.node_stay_time)
        for index in range(boundary, len(planned.path)):
            dwell = 0. if index in profile["fixed_waits"] else base_stay
            expected = dwell + float(profile["waits"].get(index, 0.))
            actual = float(planned.leave_times[index] - planned.arrival_times[index])
            if abs(actual - expected) > 1e-6:
                selected.append(robot)
                break
    return selected
