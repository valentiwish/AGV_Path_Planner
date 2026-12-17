"""Physical station and area occupancy shared by both controller modes."""
import json
import math
from copy import deepcopy

from planning.conversion import select_current_task_status, RMS_WAIT_LOCK_EPSILON
from planning.search import AStarPlanner, NoPathError
from planning.conflicts import ConflictDetail, ConflictType

UNKNOWN_REGION_WAIT = 30.0
UNKNOWN_REGION_RENEWAL_WAIT = 5.0
UNKNOWN_BUSINESS_STOP_WAIT = 18.0
REGION_REPLAN_LEAD = 8.0
WAIT_LOCK_EPSILON = RMS_WAIT_LOCK_EPSILON
_EPS = 1e-9


def idle_owner(context, robot):
    return bool(robot
                and (robot not in context.get('agv_id_by_robot_name', {})
                     or robot in context.get('parked_locks', {}).values())
                and not context.get('running_task_map', {}).get(robot)
                and not context.get('nav_task_queue_map', {}).get(robot))


def area_nodes(md, a):
    points = a['areaContainPoints']
    index = md.get('node_ids_by_name')
    if index is None:  # Older converted maps only contain the grouped lookup.
        return {node for (_, name), node in md['node_id_by_group_and_name'].items()
                if name in points}
    return {node for point in points for node in index.get(point, ())}


def find_path_avoiding_idle_regions(map_data, task, planner):
    """Prefer a detour around reported idle occupancy; retain facts for waiting."""
    context = map_data.get('rms_context', {})
    blocked = set()
    for area in context.get('control_areas', []):
        owners = {context.get('locked_stations', {}).get(point)
                  for point in area['areaContainPoints']}
        if area.get('occupiedStatus') == 1:
            owners.add(area.get('robotId'))
        if any(owner != task.get('rms_robot_name') and idle_owner(context, owner) for owner in owners):
            blocked.update(area_nodes(map_data, area))
    occupied_nodes = {node for name, owner in context.get('parked_locks', {}).items()
                      if owner not in (None, task.get('rms_robot_name'))
                      for node in map_data['node_ids_by_name'].get(name, ())}
    # Avoid queuing behind a later assignment to the same parking station
    # when there is a free approach. A parked car may need a new order to
    # leave. Treat this as a preference, never as a topology change.
    roles = context.get('business_roles', {})
    role = roles.get(task.get('rms_robot_name'), {})
    if role.get('role') == 'final' and not task.get('waypoints'):
        for other, info in roles.items():
            if (info.get('role') != 'final' or info['end'] != role['end']
                    or info.get('since', 0) <= role.get('since', 0)):
                continue
            queue = context['nav_task_queue_map'].get(other)
            if not queue or queue[0]['startPoint'] != queue[0]['endPoint']:
                continue
            point = queue[0]['startPoint']
            if context['locked_stations'].get(point) == other:
                blocked.update(n for n in map_data['node_ids_by_name'].get(point, ()) if n != task['start'])
    # A parked goal still needs a wait. Do not let it defeat the search
    # around other parked stations on the way to that goal.
    occupied_nodes.discard(task['goal'])
    exclusions = [blocked | occupied_nodes] if blocked else []
    if occupied_nodes and occupied_nodes not in exclusions:
        exclusions.append(occupied_nodes)
    for excluded in exclusions:
        search_map = dict(map_data, node_enabled=map_data['node_enabled'].copy())
        for node in excluded:
            search_map['node_enabled'].flat[node] = 0
        try:
            return AStarPlanner(search_map).find_path_for_task(task)
        except NoPathError:
            continue
    # Unknown release is not a forbidden area; the conflict iteration adds wait.
    return planner.find_path_for_task(task)


def _legacy_wait_padding_indices(steps):
    """Recognize old wait lock markers without consuming new fractional slices."""
    padding = set()
    i = 0
    while i < len(steps):
        step = steps[i]
        if step.get('startPoint') != step.get('endPoint'):
            i += 1
            continue
        node = step.get('startPoint')
        j = i
        while (j < len(steps)
               and steps[j].get('startPoint') == steps[j].get('endPoint') == node):
            j += 1
        lengths = []
        for item in steps[i:j]:
            try:
                lengths.append(float(item.get('totalCurveLength', 0.0)))
            except (TypeError, ValueError):
                lengths.append(float('nan'))
        cursor = i
        while cursor + 2 < j:
            # Old normal wait: real duration / lock1 / lock2.  Preserve the
            # first duration even when it is itself exactly 0.001 second.
            if all(abs(lengths[index - i] - WAIT_LOCK_EPSILON) <= _EPS
                   for index in (cursor + 1, cursor + 2)):
                padding.update((cursor + 1, cursor + 2))
                cursor += 3
            else:
                cursor += 1
        # Old unknown-region renewal suffix: 5 / 0.001.
        if (j - i >= 2
                and abs(lengths[-2] - UNKNOWN_REGION_RENEWAL_WAIT) <= _EPS
                and abs(lengths[-1] - WAIT_LOCK_EPSILON) <= _EPS):
            padding.add(j - 1)
        if j - i == 2 and all(
                abs(value - WAIT_LOCK_EPSILON) <= _EPS for value in lengths):
            # The real wait may already have completed while its two old lock
            # markers remain at the head of the controller queue.
            padding.update(range(i, j))
        i = j
    return padding


def callback_range(data, robot, group, topology, profile, start, error_type):
    """Identify the unsent movement and retain any protected queue prefix."""
    nav = data['navTaskQueueMap'].get(robot, [])
    if not nav:
        return None
    nodes = topology.walk(group, nav, error_type, profile['path'][start])
    path = [n for i, n in enumerate(nodes) if not i or nodes[i-1] != n]
    if profile['path'][start:] != path:
        raise error_type(f'{robot}: cannot align unsent queue with execution task order')
    # There is no motion to replace when all that remains is waiting at
    # the endpoint. Keep it on the existing timeline, never send an empty plan.
    if len(path) == 1:
        return None
    boundary = profile['boundary']
    retained = []
    if boundary > start:
        running = data['runningTaskMap'].get(robot, [])
        padding = _legacy_wait_padding_indices(running + nav)
        position = start
        for index, step in enumerate(nav):
            if position >= boundary:
                break
            if len(running) + index not in padding:
                retained.append(deepcopy(step))
            position += step['startPoint'] != step['endPoint']
        for index in range(start, boundary):
            if index in profile['waits']:
                profile['fixed_waits'][index] = profile['waits'][index]
                profile['fixed_slots'][index] = profile['slots'].get(index, 0)
    return dict(start_index=start, boundary_index=boundary, start_node=path[0], end_node=path[-1],
                retained_steps=retained)


def remaining_nav_wait_seconds(data, robot, node=None):
    """Sum not-yet-dispatched self-loop work and decode legacy markers."""
    running = list(data.get('runningTaskMap', {}).get(robot, []) or [])
    queued = list(data.get('navTaskQueueMap', {}).get(robot, []) or [])
    combined = running + queued
    padding = _legacy_wait_padding_indices(combined)
    offset = len(running)
    total = 0.0
    for index, step in enumerate(queued):
        if offset + index in padding:
            continue
        if step.get('startPoint') != step.get('endPoint'):
            continue
        if node is not None and step.get('startPoint') != node:
            continue
        try:
            length = float(step.get('totalCurveLength', 0.0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(length) and length > 0:
            total += length
    return total


def boundary_eta(profile, speed):
    boundary = profile['boundary']
    return (float(profile['origin'])
            + sum(value / speed for i, value in profile['moves'].items() if i < boundary)
            + sum(value for i, value in profile['fixed_waits'].items() if i < boundary))


def known_region_release(context, area, owner, origin, unlock_fraction):
    """Estimate area release for a reported route outside the local timeline."""
    running = context['running_task_map'].get(owner, [])
    steps = running + context['nav_task_queue_map'].get(owner, [])
    inside = set(area['areaContainPoints'])
    if not steps or steps[-1]['endPoint'] in inside:
        return None
    package = context['task_status_map'].get(owner, {}).get('task_status_package') or {}
    current = select_current_task_status(package, running) if running else None
    if running and (current is None or current['status'] not in (2, 4)):
        return None
    index = next((i for i, step in enumerate(steps)
                  if current and step['taskId'] == current['task_id']), 0)
    progress = float(package.get('percentage', 0)) / 100 if running else 0.
    if current and current['status'] == 4:
        index += 1
        progress = 0.
    if index >= len(steps):
        return None
    elapsed = end = 0.
    for i, step in enumerate(steps[index:]):
        start, goal = step['startPoint'], step['endPoint']
        length = step['totalCurveLength']
        if start == goal and length <= WAIT_LOCK_EPSILON + _EPS:
            length = 0.
        fraction = progress if i == 0 else 0.
        if start in inside:
            release = 1. if goal in inside else unlock_fraction
            end = max(end, elapsed + length * max(0., release - fraction))
        elapsed += length * max(0., 1. - fraction)
        if goal in inside:
            end = max(end, elapsed)
    return origin + end


def region_blockers(md, tl):
    context = md['rms_context']
    origin = min((t.start_time for t in tl.timelines.values()), default=0)
    blocked = []
    for area in context['control_areas']:
        locks = context['locked_stations']
        owners = {locks[p] for p in area['areaContainPoints'] if p in locks}
        if area.get('occupiedStatus') == 1 and area.get('robotId'):
            owners.add(area['robotId'])
        for owner in owners:
            if idle_owner(context, owner):
                # There are no running or queued steps from which to predict an exit.
                blocked.append((area, area_nodes(md, area), owner, origin + UNKNOWN_REGION_WAIT, True))
    return blocked


def record_resource_waits(map_data, handled, conflicts, results):
    '''Track the wait that really covers this occupied station or area.'''
    names = map_data['node_names']
    for conflict in conflicts:
        if conflict.description != 'IDLE_RESOURCE':
            continue
        wait = next((r for r in results if r.source_conflict_id == conflict.conflict_id
                     and r.status == 'success' and r.wait_node is not None), None)
        if wait is None:
            continue
        info = conflict.time_info
        key = (wait.agv_id, conflict.type, conflict.location, info['resource_owner'])
        handled[key] = wait.wait_node, info['resource_wait_duration']
        if not info['unknown_release']:
            continue
        if conflict.type is ConflictType.REGION:
            tag, resource = 'region', conflict.location
        else:
            tag, resource = 'point', names[info['node_index']]
        records = map_data['rms_context'].setdefault('deferred_resource_waits', [])
        records[:] = [r for r in records if r['agv'] != wait.agv_id or r.get(tag) != resource]
        records.append({'agv': wait.agv_id, tag: resource, 'node': names[wait.wait_node],
                        'owner': info['resource_owner']})


def idle_resource_conflicts(tl, states, md, handled=()):
    """Report occupied resources after route search, for the normal iteration."""
    context = md.get('rms_context')
    if not context:
        return []
    origin = min((t.start_time for t in tl.timelines.values()), default=0)
    conflicts = []
    areas = region_blockers(md, tl)
    covered = set().union(*(nodes for _, nodes, _, _, _ in areas)) if areas else set()
    resources = [(ConflictType.REGION, area['areaName'], nodes, owner, release, unknown,
                   {'region_id': area['region_id']})
                 for area, nodes, owner, release, unknown in areas]
    for point, owner in context.get('parked_locks', {}).items():
        if context['running_task_map'].get(owner) or context['nav_task_queue_map'].get(owner):
            continue
        nodes = set(md['node_ids_by_name'].get(point, ())) - covered
        if nodes:
            node = min(nodes)
            resources.append((ConflictType.NODE_CROSSING, str(node), nodes, owner,
                              origin + UNKNOWN_BUSINESS_STOP_WAIT, True, {'node_index': node}))
    for kind, location, nodes, owner, release, unknown, info in resources:
        for aid, timeline in tl.timelines.items():
            if aid not in states or context['robot_name_by_agv_id'][aid] == owner:
                continue
            key = (aid, kind, location, owner)
            boundary = tl.rms_replan_start_indices.get(aid, 0)
            windows = [window for node in nodes for window in timeline.node_windows.get(node, [])
                       if window.path_index >= boundary and (unknown or window.start < release + 2 - _EPS)]
            if not windows:
                continue
            first = min(windows, key=lambda window: window.start)
            if unknown and key in handled:
                # A reroute that keeps the original pause before entry has not
                # consumed it. A removed or shortened pause must be replanned.
                node, duration = handled[key]
                if any(timeline.path[i] == node and timeline.leave_times[i] <= first.start + _EPS
                       and timeline.leave_times[i] - timeline.arrival_times[i] >= duration - _EPS
                       for i in range(boundary, first.path_index)):
                    continue
            details = dict(info, resource_release=release, unknown_release=unknown,
                           resource_wait_duration=release-origin if unknown else None,
                           resource_owner=owner, resource_nodes=tuple(nodes),
                           first_path_index=first.path_index, conflict_start=first.start)
            conflicts.append(ConflictDetail(kind, [aid], location, 1, details, 'IDLE_RESOURCE'))
    return conflicts


def _area_triggers(md, timeline, initial, previous, current, origin, renewal_due, unlock_fraction):
    context = md['rms_context']
    before = {area['areaName']: area for area in previous}
    after = {area['areaName']: area for area in current}
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    old = {area['areaName']: area for area in initial.get('control_areas', ())}
    areas = list(context['control_areas'])
    active = {area['areaName'] for area in areas}
    # Include routes that touched a removed area or the old shape of a changed one.
    for index, raw in enumerate(previous):
        name = raw['areaName']
        if name not in changed:
            continue
        if name not in old:
            old[name] = dict(raw, areaContainPoints=json.loads(raw['areaContainPoints']), region_id=index+1)
        if name not in active:
            areas.append(old[name])

    locks = context['locked_stations']
    for area in areas:
        name = area['areaName']
        nodes = area_nodes(md, area)
        if name in changed and name in old:
            nodes.update(area_nodes(md, old[name]))
        locked = {locks[p] for p in area['areaContainPoints'] if p in locks}
        occupied = name in active and (area.get('occupiedStatus') == 1 or locked)
        if not occupied and name not in changed:
            continue
        prior, latest = before.get(name, {}), after.get(name, {})
        for aid, route in timeline.timelines.items():
            robot = context['robot_name_by_agv_id'][aid]
            released_to_self = (prior.get('occupiedStatus') == 1
                                and prior.get('robotId') not in (None, '', robot)
                                and (latest.get('occupiedStatus') != 1 or latest.get('robotId') == robot)
                                and not (locked - {robot}))
            if (area.get('robotId') == robot or locked == {robot}) and not released_to_self:
                continue
            entry = min((w.start for node in nodes for w in route.node_windows.get(node, ())
                         if w.end > origin), default=None)
            if entry is None:
                continue
            if name in changed:
                reason = 'REGION_CHANGED'
            else:
                owner = area.get('robotId') or next(iter(locked - {robot}), None)
                other = timeline.timelines.get(context['agv_id_by_robot_name'].get(owner))
                release = known_region_release(context, area, owner, origin, unlock_fraction)
                if (release is None and idle_owner(context, owner)
                        and (not other or all(n in nodes for n in other.path))
                        and renewal_due(aid, 'region', name) is not False):
                    reason = 'OCCUPIED_ENTRY_DEADLINE'
                elif (not other and release is not None and max(origin, entry) < release
                      and entry - origin <= REGION_REPLAN_LEAD):
                    reason = 'KNOWN_REGION_WINDOW_OVERLAP'
                else:
                    continue
            info = dict(region_id=area['region_id'], conflict_start=max(entry, origin))
            yield ConflictDetail(ConflictType.REGION, [aid], name, 1, info, reason)


def _wait_releases(monitor, md, timeline, station_locks, prior, carried, origin):
    # Look only at the first foreign lock beyond the first adjustable wait.
    released = dict(carried or {})
    released.update({p: owner for p, owner in prior.items() if p not in station_locks})
    if not released:
        return
    context = md['rms_context']
    for aid, route in timeline.timelines.items():
        robot = context['robot_name_by_agv_id'][aid]
        execution = context['execution_profiles'][aid]
        boundary = timeline.rms_replan_start_indices.get(aid, 0)
        planned = monitor.execution_paths_by_agv.get(aid, ())
        extras = monitor.scheduled_extra_stay_by_agv_index.get(aid, {})
        held = {monitor._execution_node_keys[aid][node] for i, node in enumerate(planned)
                if extras.get(i, 0) > _EPS}
        start = min((i for i, seconds in execution['waits'].items()
                     if i >= boundary and seconds - execution['fixed_waits'].get(i, 0) > _EPS
                     and md['node_keys'][route.path[i]] in held), default=None)
        if start is None:
            continue
        for node in route.path[start+1:]:
            point = md['node_names'][node]
            owner = station_locks.get(point, prior.get(point, released.get(point)))
            if owner is None or owner == robot:
                continue
            if released.get(point) == owner and point not in station_locks:
                info = dict(node_index=node, conflict_start=origin, released_point=point, released_owner=owner)
                yield ConflictDetail(ConflictType.NODE_CROSSING, [aid], str(node), 1, info, 'WAIT_RESOURCE_RELEASED')
            break


def region_replan_triggers(self, ri, tl, payload, previous_areas=None, released_waits=None):
    if tl is None:
        return []
    md = ri.map_data
    context = md['rms_context']
    initial = self.source_map_data['rms_context']
    records = initial.get('deferred_resource_waits', ())
    data = payload['data']
    previous = self.history[-1].payload['data'] if self.history else None
    origin = min((t.start_time for t in tl.timelines.values()), default=0)

    def renewal_due(aid, kind, resource):
        nodes = {r['node'] for r in records if r['agv'] == aid and r.get(kind) == resource}
        if not nodes:
            return None
        robot = context['robot_name_by_agv_id'][aid]
        remaining = sum(remaining_nav_wait_seconds(data, robot, node) for node in nodes)
        return remaining <= UNKNOWN_REGION_RENEWAL_WAIT + _EPS

    if previous_areas is None:
        previous_areas = previous['controlAreas'] if previous else initial.get('control_areas_full', ())
    triggers = list(_area_triggers(md, tl, initial, previous_areas, data['controlAreas'],
                                   origin, renewal_due, self.execution.UNLOCK_FRACTION))

    prior = previous['lockedStations'] if previous is not None else initial.get('locked_stations', {})
    parked_locks = context.get('parked_locks', {})
    station_locks = {**context.get('locked_stations', {}), **parked_locks}
    watched = {p: owner for p, owner in initial.get('parked_locks', {}).items() if idle_owner(context, owner)}
    if previous is not None:
        watched.update({p: owner for p, owner in prior.items() if idle_owner(context, owner)
                        and not previous.get('runningTaskMap', {}).get(owner)
                        and not previous.get('navTaskQueueMap', {}).get(owner)})
    for point, owner in watched.items():
        if prior.get(point) != owner or point in station_locks:
            continue
        for node in md['node_ids_by_name'].get(point, ()):
            for aid, route in tl.timelines.items():
                if any(w.end > origin for w in route.node_windows.get(node, ())):
                    info = dict(node_index=node, conflict_start=origin)
                    triggers.append(ConflictDetail(ConflictType.NODE_CROSSING, [aid], str(node), 1,
                                                   info, 'STATION_RELEASED'))
    triggers.extend(_wait_releases(self, md, tl, station_locks, prior, released_waits, origin))

    roles = context.get('business_roles', {})
    constraints_changed = previous and previous['forbiddenArea'] != data['forbiddenArea']
    for point, owner in station_locks.items():
        role = roles.get(owner, {})
        known_stop = role.get('role') in ('intermediate', 'final') and role['end'] == point
        parked = parked_locks.get(point) == owner and idle_owner(context, owner)
        if not known_stop and not parked:
            continue
        owner_id = self.convert.robot_id_for_name(owner)
        other = tl.timelines.get(owner_id)
        if other and md['node_names'][other.path[-1]] != point:
            continue
        was_moving = previous and (previous.get('runningTaskMap', {}).get(owner)
                                   or previous.get('navTaskQueueMap', {}).get(owner))
        parked_now = parked and was_moving and self.terminal.reported_parked(context, owner, point)
        for aid, route in tl.timelines.items():
            if aid == owner_id:
                continue
            hits = ((w, node) for node in md['node_ids_by_name'].get(point, ())
                    for w in route.node_windows.get(node, ()) if w.end > origin)
            visit, node = min(hits, key=lambda item: item[0].start, default=(None, None))
            if visit is None:
                continue
            # A newly occupied station without a recorded wait must still be
            # visible in the confirmation frame, even if entry is not imminent.
            due = parked and renewal_due(aid, 'point', point)
            if due is not False or visit.start-origin <= REGION_REPLAN_LEAD or parked_now or (parked and constraints_changed):
                ids = [aid] if parked or not other else [owner_id, aid]
                reason = 'STATION_WAIT_RENEWAL' if parked else 'temporary stop renewal'
                info = dict(node_index=node, conflict_start=max(origin, visit.start))
                triggers.append(ConflictDetail(ConflictType.NODE_CROSSING, ids, str(node), 1, info, reason))
    return triggers
