"""Track one continuous stop per vehicle. Only an accepted callback changes its forecast."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Stop:
    point: str
    goal: str
    first: float
    forecast: float = None
    constraints: tuple = ()


def request_time(context):
    active = context.get('planning_time_context')
    return context.get('snapshot_timestamp') if active is None else active.active_plan_received_at


def observed_stops(previous, data, now, context):
    stops = {}
    for agent in data['agents']:
        robot = agent['robotName']
        running = data['runningTaskMap'].get(robot, ())
        queue = data['navTaskQueueMap'].get(robot, ())
        if not (running or queue):
            continue
        head = (running or queue)[0]
        point, goal = head['startPoint'], agent['endPoint']
        if head['endPoint'] != point or data['lockedStations'].get(point) != robot:
            continue
        profile = context['execution_profiles'].get(context['agv_id_by_robot_name'].get(robot))
        if not profile or profile['boundary'] or profile['current_move']:
            continue
        last = previous.get(robot)
        if last and (last.point, last.goal) == (point, goal):
            stops[robot] = last
        else:
            remaining = profile['waits'].get(0, 0.)
            stops[robot] = Stop(point, goal, now, now + remaining if remaining else None)
    return stops


def ongoing(stops, engine, aid):
    """Only the same, still locked visit may carry time across requests."""
    context = engine.map_data['rms_context']
    name = context['robot_name_by_agv_id'][aid]
    stop = stops.get(name)
    if not stop or engine.rms_replan_start_indices.get(aid, 0):
        return None
    names, path = engine.map_data['node_names'], engine.timelines[aid].path
    now = request_time(context)
    if (now is None or now < stop.first or (names[path[0]], names[path[-1]]) != (stop.point, stop.goal)
            or context['locked_stations'].get(stop.point) != name):
        return None
    return stop, now


def remaining_hold(stops, engine, aid, owner, resource, renewal):
    current = ongoing(stops, engine, aid)
    if not current:
        return
    stop, now = current
    if stop.forecast is None or ('occupied', owner, resource) not in stop.constraints:
        return
    profile = engine.map_data['rms_context'].get('execution_profiles', {}).get(aid, {})
    remaining = profile.get('waits', {}).get(0, 0.) - profile.get('fixed_waits', {}).get(0, 0.)
    remaining = min(remaining, stop.forecast - now)
    if remaining > renewal:
        return remaining


def constraints(engine, iterations, orders):
    """Keep the reason and release window of the current visit, not all iterations."""
    context = engine.map_data['rms_context']
    names = engine.map_data['node_names']
    vehicles = context['robot_name_by_agv_id']
    reasons = {}
    for row in iterations:
        for r in row.get('replan_results') or ():
            route = engine.timelines.get(r.agv_id)
            if (route and r.status == 'success' and r.wait_node == route.path[0]
                    and (r.yield_occurrence or r.action_occurrence or 1) == 1):
                others = tuple(vehicles[k] for k in r.source_conflict_agv_ids if k != r.agv_id)
                reasons.setdefault(r.agv_id, set()).add((r.reason or r.strategy, *others))
    for item in context.get('deferred_resource_waits', ()):
        aid = item['agv']
        if aid in engine.timelines and names[engine.timelines[aid].path[0]] == item['node']:
            reasons.setdefault(aid, set()).add(('occupied', item.get('owner'), item.get('point') or item.get('region')))
    for high, low, hold, gate in orders:
        if hold == 0:
            leader = engine.timelines[high]
            left = leader.unlock_times[gate] - leader.start_time
            if isfinite(left):
                reasons.setdefault(low, set()).add(('yield', vehicles[high], names[leader.path[gate]], round(left, 3)))
    return {aid: tuple(sorted(values, key=str)) for aid, values in reasons.items()}


def commit(stops, engine, queues, task_id):
    context = engine.map_data['rms_context']
    now = request_time(context)
    if now is None:
        return
    names = engine.map_data['node_names']
    for robot in queues:
        aid = context['agv_id_by_robot_name'][robot]
        route = engine.timelines[aid]
        previous = stops.pop(robot, None)
        if engine.rms_replan_start_indices.get(aid, 0) or len(route.path) < 2:
            continue
        point, goal = names[route.path[0]], names[route.path[-1]]
        if previous and (previous.point, previous.goal) != (point, goal):
            previous = None
        left = route.leave_times[0] - route.start_time
        if left <= 0 and previous is None:
            continue
        first = previous.first if previous else now
        due = round(now + left, 3)
        causes = engine.wait_constraints.get(aid, ()) if left > 0 else ()
        if left > 0:
            stops[robot] = Stop(point, goal, first, due, causes)
        old_due = previous.forecast if previous else None
        engine.wait_log(f"[WAIT COMMIT] task={task_id} robot={robot} at={point} first={first:.3f} "
                        f"elapsed={max(0., now-first):.3f} previous={old_due} due={due} next={names[route.path[1]]} "
                        f"change={round(due-old_due, 3) if old_due is not None else None} "
                        f"prior={previous.constraints if previous else ()} current={causes}")
