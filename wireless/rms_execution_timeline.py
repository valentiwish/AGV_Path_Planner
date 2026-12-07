"""Request-local controller execution facts; no additional RMS wire fields."""
import json
import math
from threading import RLock

from passage_order import PassageSession


UNKNOWN_REGION_WAIT = 30.0
UNKNOWN_REGION_RENEWAL_WAIT = 5.0
UNKNOWN_BUSINESS_STOP_WAIT = 18.0
REGION_REPLAN_LEAD = 8.0
WAIT_LOCK_EPSILON = 0.001
_EPS = 1e-9
_business_state = {}
_business_lock = RLock()

passage_session = PassageSession()


def business_roles(data=None, realtime_data=None):
    """Retain active-only ordered business metadata for segmented/RT requests."""
    with _business_lock:
        if data is not None:
            for agent in data['agents']:
                robot = agent['robotName']
                start, end = agent['startPoint'], agent['endPoint']
                old = _business_state.get(robot)
                run = data['robotRunDTOListMap'].get(robot)
                if run is None and old and old['end'] == end:
                    continue
                if run is None:
                    seq = old['seq'] if (old and old['end'] == start and old['cursor'] < len(old['seq'])
                                        and old['seq'][old['cursor']] == end) else []
                else:
                    seq = list(run['stationList'])
                if old and old['seq'] == seq and old['end'] == end:
                    # Replanning/duplicate requests do not advance a business stage.
                    continue
                cursor = old['cursor'] if old and old['seq'] == seq else 0
                if cursor == len(seq) and seq and start == seq[0]:
                    cursor = 0
                if cursor < len(seq) and seq[cursor] == start:
                    cursor += 1
                hit = next((i for i in range(cursor, len(seq)) if seq[i] == end), None)
                role = ('intermediate' if hit is not None and hit + 1 < len(seq)
                        else 'final' if hit is not None else 'unknown')
                _business_state[robot] = {'seq': seq, 'cursor': hit + 1 if hit is not None else cursor,
                                          'end': end, 'role': role}
                if old and old['end'] != end:
                    _business_state[robot]['previous'] = {'role': old['role'], 'end': old['end']}
        roles = {robot: {'role': value['role'], 'end': value['end'],
                         'next': value['seq'][value['cursor']] if value['role'] == 'intermediate' else None}
                 for robot, value in _business_state.items()}
        if realtime_data is not None:
            ends = {a['robotName']: a['endPoint'] for a in realtime_data['agents']}
            locks = realtime_data['lockedStations']
            for robot, value in _business_state.items():
                previous = value.get('previous')
                if previous and (ends.get(robot) == previous['end'] or (
                        robot not in ends and locks.get(previous['end']) == robot
                        and locks.get(value['end']) != robot)):
                    # A queued/transition frame can still describe the preceding
                    # stage. Interpret its endpoint; do not advance cached state.
                    roles[robot] = dict(previous)
        return roles


def is_intermediate(map_data, agv_id):
    from wireless.rds_http_interface_package.rms_conversion_layer import robot_id_for_name
    return any(robot_id_for_name(robot) == agv_id and role['role'] == 'intermediate'
                for robot, role in map_data.get('rms_context', {}).get('business_roles', {}).items())


def find_path_avoiding_idle_regions(map_data, task, planner):
    """Prefer a detour around reported idle occupancy; retain facts for waiting."""
    from wireless.astar_module import AStarPlanner, NoPathError
    context = map_data.get('rms_context', {})
    blocked = set()
    for area in context.get('control_areas', []):
        owners = {context.get('locked_stations', {}).get(point)
                  for point in area['areaContainPoints']}
        if area.get('occupiedStatus') == 1:
            owners.add(area.get('robotId'))
        idle = {owner for owner in owners if owner and owner != task.get('rms_robot_name')
                and (owner not in context.get('agv_id_by_robot_name', {})
                     or owner in context.get('parked_locks', {}).values())
                and not context.get('running_task_map', {}).get(owner)
                and not context.get('nav_task_queue_map', {}).get(owner)}
        if idle:
            blocked.update(area_nodes(map_data, area))
    occupied_nodes = {node for (_, name), node in map_data['node_id_by_group_and_name'].items()
                      if context.get('parked_locks', {}).get(name) not in (None, task.get('rms_robot_name'))}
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


def apply_parked_locks(map_data, departing_robots=(), stationary_locks=None):
    """Retain factual parked occupancy for detours and renewable waits."""
    departing = set(departing_robots)
    stationary_locks = stationary_locks or {}
    parked = {name: owner for name, owner in stationary_locks.items()
              if owner not in departing}
    from wireless.terminal_occupancy import reported_parked
    context = map_data.get('rms_context', {})
    parked = {point: owner for point, owner in parked.items()
              if owner not in context.get('agv_id_by_robot_name', {})
              or reported_parked(context, owner, point)}
    map_data.setdefault('rms_context', {})['parked_locks'] = parked
    return parked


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


def _reported_motion_fraction(package, current, step):
    if not current or current.get('status') not in (1, 2, 3):
        return None
    try:
        length = float(step.get('totalCurveLength'))
    except (TypeError, ValueError):
        return None
    distance = package.get('distance')
    if not isinstance(distance, bool) and isinstance(distance, (int, float)):
        distance = float(distance)
        if math.isfinite(distance) and distance >= 0 and length > _EPS:
            return max(0.0, min(1.0, 1.0 - distance / length))
    percentage = package.get('percentage')
    if (not isinstance(percentage, bool) and isinstance(percentage, (int, float))
            and math.isfinite(float(percentage)) and 0 <= float(percentage) <= 100):
        return float(percentage) / 100.0
    return None


def execution_profile(data, robot, lookup, group, select_status, error_type,
                      allow_unreported_stationary_task=False, topology=None):
    """Build timing from status while preserving every dispatched motion.

    ``runningTaskMap`` is the immutable controller prefix.  ``taskStatusMap``
    only refines the remaining duration of its current motion; it must never
    shorten that prefix or move the replanning boundary ahead of already
    dispatched work.  ``navTaskQueueMap`` supplies the not-yet-dispatched tail.
    """
    del allow_unreported_stationary_task  # public-call compatibility
    running = list(data.get('runningTaskMap', {}).get(robot, []) or [])
    queued = list(data.get('navTaskQueueMap', {}).get(robot, []) or [])
    if len({s.get('taskId') for s in queued}) != len(queued):
        raise error_type(f'{robot}: nav queue contains duplicate taskIds')
    if any(a.get('endPoint') != b.get('startPoint') for a, b in zip(queued, queued[1:])):
        raise error_type(f'{robot}: nav queue is not continuous')

    package = data.get('taskStatusMap', {}).get(robot, {}).get('task_status_package') or {}
    current = select_status(package, running) if running else None
    current_step = next(
        (step for step in running if current and step.get('taskId') == current.get('task_id')),
        None,
    )
    current_index = next(
        (index for index, step in enumerate(running) if step is current_step),
        None,
    )
    fraction = None
    completed_node = None
    if current_step is not None and current.get('status') == 4:
        completed_node = lookup.get((group, current_step.get('endPoint')))
        current_step = None
    elif current_step is not None and current_step.get('startPoint') != current_step.get('endPoint'):
        fraction = _reported_motion_fraction(package, current, current_step)
        if fraction is None:
            current_step = None
    else:
        # Waiting never depends on controller progress or runningTaskMap time.
        current_step = None

    # Container membership establishes dispatched work. Status only removes a
    # confirmed completed prefix or refines the current motion's remaining time.
    start_index = int(current_index or 0)
    if current is not None and current_index is not None and current.get('status') == 4:
        start_index += 1
    dispatched = list(running[start_index:])
    # RDS self-loop timers alone are not robot-controller motion. Preserve the
    # existing convention: their remaining duration comes from the nav queue.
    if not any(s['startPoint'] != s['endPoint'] for s in dispatched):
        dispatched = []
    if dispatched:
        dispatched_ids = {
            step.get('taskId') for step in dispatched
            if step.get('taskId') not in (None, '')
        }
        queued = [step for step in queued if step.get('taskId') not in dispatched_ids]
        if (any(a.get('endPoint') != b.get('startPoint')
                for a, b in zip(dispatched, dispatched[1:]))
                or (queued and dispatched[-1].get('endPoint') != queued[0].get('startPoint'))):
            # The maps are not atomic. Prefer the remaining queue over guessing
            # how a stale controller report should join it.
            current_step = None
            current_index = None
            dispatched = []
            fraction = None

    if current_step is None and not queued and running:
        completed_node = lookup.get((group, running[-1].get('endPoint')))

    raw_steps = running + list(data.get('navTaskQueueMap', {}).get(robot, []) or [])
    padding_task_ids = {
        raw_steps[index].get('taskId') for index in _legacy_wait_padding_indices(raw_steps)
    }
    steps = dispatched + queued
    dispatched_count = len(dispatched)
    if any(a.get('endPoint') != b.get('startPoint') for a, b in zip(steps, steps[1:])):
        raise error_type(f'{robot}: remaining runtime queue is not continuous')

    path, moves, waits, slots, fixed_waits, fixed_slots = [], {}, {}, {}, {}, {}
    boundary = 0
    nodes = topology.queue_walk(group, steps, running, error_type) if topology is not None else None
    for i, s in enumerate(steps):
        if nodes is None:
            a, b = lookup[(group, s['startPoint'])], lookup[(group, s['endPoint'])]
        else:
            a, b = nodes[i], nodes[i + 1]
        if not path:
            path.append(a)
        pos = len(path) - 1
        length = float(s['totalCurveLength'])
        if not math.isfinite(length) or length < 0:
            raise error_type(f'{robot}: invalid controller segment length')
        if a == b:
            duration = 0.0 if s.get('taskId') in padding_task_ids else length
            waits[pos] = waits.get(pos, 0.0) + duration
            slots[pos] = slots.get(pos, 0) + 1
        else:
            moves[pos] = length * (1.0 - fraction if i == 0 and current_step is not None else 1.0)
            path.append(b)
        if i < dispatched_count:
            boundary = len(path) - 1
    if not path and completed_node is not None:
        path = [topology.walk(group, running[:start_index] or running, error_type)[-1] if topology is not None and running
                else completed_node]
    current_move = current_step is not None
    lock_nodes = {name: (topology.station_on_path(group, name, path) if topology is not None
                         else lookup.get((group, name))) for name, owner in data['lockedStations'].items() if owner == robot}
    locks = {node for node in lock_nodes.values() if node is not None}
    inferred = set()
    if current_move and float(fraction or 0.0) < .3 and path[0] not in locks:
        inferred.add(path[0])
    return dict(path=path, boundary=boundary, moves=moves, waits=waits, slots=slots,
                fixed_waits=fixed_waits, fixed_slots=fixed_slots, current_move=current_move,
                fraction=float(fraction or 0.0),
                locks=locks, inferred_locks=inferred, origin=0.0)


def boundary_eta(profile, speed):
    boundary = profile['boundary']
    return (float(profile['origin'])
            + sum(value / speed for i, value in profile['moves'].items() if i < boundary)
            + sum(value for i, value in profile['fixed_waits'].items() if i < boundary))


def apply_execution_timing(profile, path, speed, base_stay, arrivals, leaves, unlocks,
                           extras, move_time, strategy_departures=None,
                           terminal_occupancy_time=20.0):
    """Rebuild the immutable prefix and forecast suffix on one snapshot axis."""
    boundary = profile['boundary']
    expected = profile['path'][:boundary + 1]
    if expected and path[:boundary + 1] != expected:
        raise ValueError('replanning changed the dispatched controller prefix')
    t = float(profile['origin'])
    for i in range(len(path)):
        previous_extra = max(0., leaves[i] - arrivals[i] - base_stay)
        arrivals[i] = t
        if i < boundary:
            dwell = profile['fixed_waits'].get(i, 0.)
        else:
            base = 0. if i == boundary and i in profile['fixed_waits'] else base_stay
            dwell = base + max(float(extras.get(i, 0.)), previous_extra)
            if i == boundary:
                dwell += profile['fixed_waits'].get(i, 0.)
        if i == 0 and profile['current_move']:
            dwell = 0.
        leaves[i] = t + dwell
        if i >= boundary and i in (strategy_departures or {}):
            leaves[i] = float(strategy_departures[i])
            if leaves[i] < t + profile['fixed_waits'].get(i, 0.) - 1e-6:
                raise ValueError('strategy departure precedes controller execution completion')
        if i < len(path) - 1:
            full_move = move_time(path[i], path[i + 1], speed)
            duration = profile['moves'][i] / speed if i < boundary else full_move
            unlock_delay = duration * .3
            if i == 0 and profile['current_move']:
                # Remaining time to the original edge's 30% point, not 30%
                # of the remaining edge. At/after 30% the source is released.
                fraction = profile['fraction']
                unlock_delay = max(0., .3 - fraction) * (duration / (1 - fraction) if fraction < 1 else 0.)
            unlocks[i] = leaves[i] + unlock_delay
            t = leaves[i] + duration
        else:
            unlocks[i] = max(leaves[i], arrivals[i] + terminal_occupancy_time)


def reservation_windows(profile, path, arrivals, leaves, unlocks, extras, ahead):
    """Roll the original three-occurrence window, including wait lock markers."""
    raw_indices, raw_unlocks = [], []
    boundary = profile['boundary']
    for i in range(len(path)):
        count = profile['slots'].get(i, 0) if i <= boundary else 0
        if float(extras.get(i, 0.)) > 1e-9:
            count = max(count, profile.get('fixed_slots', {}).get(i, 0) + 3)
        raw_indices.extend([i] * (count + 1))
        raw_unlocks.extend([leaves[i]] * count + [unlocks[i]])
    merged = {}
    origin = float(profile['origin'])
    for raw, i in enumerate(raw_indices):
        start = origin if raw <= ahead else raw_unlocks[raw - ahead - 1]
        if i == 0 and profile['current_move'] and profile['fraction'] >= .3 and path[i] not in profile['locks']:
            continue
        if i in merged:
            merged[i] = (min(merged[i][0], start), max(merged[i][1], unlocks[i]))
        else:
            merged[i] = (start, unlocks[i])
    # Actual locks override forecast lock starts, including a still-held source.
    for node in profile['locks'] | profile['inferred_locks']:
        i = next((i for i, value in enumerate(path) if value == node), None)
        if i is not None:
            merged[i] = (origin, max(origin, unlocks[i]))
    return merged



def area_nodes(md,a):
    return {node for (_,name),node in md['node_id_by_group_and_name'].items() if name in a['areaContainPoints']}

def known_region_release(c,a,owner,origin):
    running=c['running_task_map'].get(owner,[]);queue=c['nav_task_queue_map'].get(owner,[])
    steps=running+queue
    if not steps or steps[-1]['endPoint'] in a['areaContainPoints']:return None
    pkg=c['task_status_map'].get(owner,{}).get('task_status_package') or {}
    from wireless.rds_http_interface_package.rms_conversion_layer import select_current_task_status
    current=select_current_task_status(pkg,running) if running else None
    if running and (current is None or current['status'] not in (2,4)):return None
    idx=next((i for i,t in enumerate(steps) if current and t['taskId']==current['task_id']),0)
    pct=float(pkg.get('percentage',0))/100 if running else 0
    if current and current['status']==4:idx+=1;pct=0
    if idx>=len(steps):return None
    elapsed=0;end=0;inside=set(a['areaContainPoints'])
    for i,t in enumerate(steps[idx:]):
        length=t['totalCurveLength'];length=0 if t['startPoint']==t['endPoint'] and length<=.00100001 else length
        fraction=pct if i==0 and running else 0
        if t['startPoint'] in inside:
            release_fraction=1 if t['endPoint'] in inside or t['startPoint']==t['endPoint'] else .3
            end=max(end,elapsed+length*max(0,release_fraction-fraction))
        if t['endPoint'] in inside:end=max(end,elapsed+length*max(0,1-fraction))
        elapsed+=length*max(0,1-fraction)
    return origin+end


def region_blockers(md,tl):
    c=md['rms_context'];origin=min((t.start_time for t in tl.timelines.values()),default=0)
    output=[]
    for a in c['control_areas']:
        nodes=area_nodes(md,a);owners={c['locked_stations'][name] for name in a['areaContainPoints'] if name in c['locked_stations']}
        if a.get('occupiedStatus')==1 and a.get('robotId'):owners.add(a['robotId'])
        for owner in owners:
            if ((owner in c['agv_id_by_robot_name']
                 and owner not in c.get('parked_locks', {}).values())
                    or c['running_task_map'].get(owner)
                    or c['nav_task_queue_map'].get(owner)):
                continue
            release=known_region_release(c,a,owner,origin)
            output.append((a,nodes,owner,release if release is not None else origin+UNKNOWN_REGION_WAIT,
                           release is None))
    return output

def idle_resource_conflicts(tl, states, md, handled=()):
    """Report occupied resources after route search, for the normal iteration."""
    from wireless.conflict_module import ConflictDetail, ConflictType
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
            if (aid, kind, location, owner) in handled:
                continue
            boundary = tl.rms_replan_start_indices.get(aid, 0)
            windows = [window for node in nodes for window in timeline.node_windows.get(node, [])
                       if window.path_index >= boundary and (unknown or window.start < release + 2)]
            if not windows:
                continue
            first = min(windows, key=lambda window: window.start)
            details = dict(info, resource_release=release, unknown_release=unknown,
                           resource_wait_duration=release-origin if unknown else None,
                           resource_owner=owner, resource_nodes=tuple(nodes),
                           first_path_index=first.path_index, conflict_start=first.start)
            conflicts.append(ConflictDetail(kind, [aid], location, 1, details, 'IDLE_RESOURCE'))
    return conflicts

def region_replan_triggers(self,ri,tl,payload,previous_areas=None,released_waits=None):
    from wireless.conflict_module import ConflictDetail, ConflictType
    from wireless.rds_http_interface_package.rms_conversion_layer import robot_id_for_name
    if tl is None:return []
    md=ri.map_data;c=md['rms_context'];roles=c.get('business_roles',{});origin=min((t.start_time for t in tl.timelines.values()),default=0);triggers=[]
    def idle_owner(owner):
        return (bool(owner) and (owner not in c['agv_id_by_robot_name']
                                 or owner in c.get('parked_locks', {}).values())
                and not c['running_task_map'].get(owner)
                and not c['nav_task_queue_map'].get(owner))
    initial=self.source_map_data['rms_context'];records=initial.get('deferred_region_waits',[])
    previous_data=self.history[-1].payload['data'] if self.history else None
    previous=(previous_areas if previous_areas is not None else
              self.history[-1].payload['data']['controlAreas'] if self.history
              else initial.get('control_areas_full',[]))
    before={a['areaName']:a for a in previous}
    after={a['areaName']:a for a in payload['data']['controlAreas']}
    changed={name for name in before.keys()|after.keys() if before.get(name)!=after.get(name)}
    current_names={a['areaName'] for a in c['control_areas']}
    # Keep the previous geometry for a removed area so its affected routes can
    # be selected even though the current frame no longer contains the area.
    old_areas={a['areaName']:a for a in initial.get('control_areas', [])}
    areas=list(c['control_areas'])
    for index, raw in enumerate(previous):
        if raw['areaName'] not in changed:continue
        old=old_areas.get(raw['areaName'])
        if old is None:
            old=dict(raw,areaContainPoints=json.loads(raw['areaContainPoints']),region_id=index+1)
        old_areas[raw['areaName']]=old
        if raw['areaName'] not in current_names:areas.append(old)
    for a in areas:
        nodes=area_nodes(ri.map_data,a)
        if a['areaName'] in changed and a['areaName'] in old_areas:
            nodes.update(area_nodes(ri.map_data,old_areas[a['areaName']]))
        locked={c['locked_stations'][name] for name in a['areaContainPoints'] if name in c['locked_stations']}
        occupied=a['areaName'] in current_names and (a.get('occupiedStatus')==1 or bool(locked))
        for aid,t in tl.timelines.items():
            name=c['robot_name_by_agv_id'][aid]
            previous_area=before.get(a['areaName']) or {}
            current_area=after.get(a['areaName']) or {}
            released_to_self=(previous_area.get('occupiedStatus')==1
                              and previous_area.get('robotId') not in (None,'',name)
                              and (current_area.get('occupiedStatus')!=1
                                   or current_area.get('robotId')==name)
                              and not (locked-{name}))
            if (a.get('robotId')==name or locked=={name}) and not released_to_self:continue
            hits=[w for n in nodes for w in t.node_windows.get(n,[]) if w.end>origin]
            if not hits:continue
            remembered=[r for r in records if r['agv']==aid and r['region']==a['areaName'] and r.get('unknown',True)]
            entry=min(w.start for w in hits)
            reason=None
            if a['areaName'] in changed:reason='REGION_CHANGED'
            elif occupied:
                renewal_due=False
                if previous_data is not None and remembered:
                    wait_nodes={r['node'] for r in remembered}
                    previous_wait=sum(remaining_nav_wait_seconds(previous_data,name,node)
                                      for node in wait_nodes)
                    current_wait=sum(remaining_nav_wait_seconds(payload['data'],name,node)
                                     for node in wait_nodes)
                    # Fire once when the un-dispatched protection crosses five
                    # seconds. The zero crossing also drains an old 5/.001
                    # renewal suffix without repeated notifications.
                    renewal_due=(
                        previous_wait>UNKNOWN_REGION_RENEWAL_WAIT+_EPS
                        and current_wait<=UNKNOWN_REGION_RENEWAL_WAIT+_EPS
                    ) or (
                        _EPS<previous_wait<=UNKNOWN_REGION_RENEWAL_WAIT+_EPS
                        and current_wait<=_EPS
                    )
                impending=entry-origin<=REGION_REPLAN_LEAD
                owner=a.get('robotId') or next(iter(locked - {name}),None)
                owner_id=c['agv_id_by_robot_name'].get(owner);owner_tl=tl.timelines.get(owner_id)
                release=known_region_release(c,a,owner,origin)
                wire_exits=release is not None
                unknown=(not owner_tl or not any(n not in nodes for n in owner_tl.path)) and not wire_exits
                if idle_owner(owner) and unknown and (renewal_due if remembered else True):reason='OCCUPIED_ENTRY_DEADLINE'
                elif not owner_tl and wire_exits:
                    if release is not None and origin<release and impending and any(w.start<release and w.end>origin for w in hits):reason='KNOWN_REGION_WINDOW_OVERLAP'
            if reason:
                self._unknown_region_dependencies=getattr(self,'_unknown_region_dependencies',set())|set(a['areaContainPoints'])|{w['startPoint'] for w in payload['data']['runningTaskMap'].get(name,[])+payload['data']['navTaskQueueMap'].get(name,[])}|{w['endPoint'] for w in payload['data']['runningTaskMap'].get(name,[])+payload['data']['navTaskQueueMap'].get(name,[])}
                triggers.append(ConflictDetail(ConflictType.REGION,[aid],a['areaName'],1,{'region_id':a['region_id'],'conflict_start':max(entry,origin)},reason))
    previous_locks=(previous_data['lockedStations'] if previous_data is not None
                    else initial.get('locked_stations',{}))
    station_locks=dict(c.get('locked_stations',{}))
    station_locks.update(c.get('parked_locks',{}))
    watched={point:owner for point,owner in initial.get('parked_locks',{}).items()
             if idle_owner(owner)}
    if previous_data is not None:
        watched.update({point:owner for point,owner in previous_locks.items()
                        if idle_owner(owner)
                        and not previous_data['runningTaskMap'].get(owner)
                        and not previous_data['navTaskQueueMap'].get(owner)})
    for point,owner in watched.items():
        if previous_locks.get(point)==owner and point not in station_locks:
            for node in md['node_ids_by_name'].get(point, ()):
                for aid, t in tl.timelines.items():
                    if any(w.end > origin for w in t.node_windows.get(node, ())):
                        triggers.append(ConflictDetail(ConflictType.NODE_CROSSING,[aid],str(node),1,
                                                       {'node_index':node,'conflict_start':origin},'STATION_RELEASED'))
    # A moving owner can release a resource while an old avoidance wait still
    # makes the remaining timelines conflict-free. Reconsider that wait too.
    releases=dict(released_waits or {})
    releases.update({point:owner for point,owner in previous_locks.items()
                     if point not in station_locks})
    for aid,t in tl.timelines.items():
        robot=c['robot_name_by_agv_id'][aid]
        execution=c['execution_profiles'][aid]
        boundary=int(tl.rms_replan_start_indices.get(aid,0))
        planned=self.execution_paths_by_agv.get(aid,[])
        extras=self.scheduled_extra_stay_by_agv_index.get(aid,{})
        wait_nodes={self.source_map_data['node_keys'][node]
                    for index,node in enumerate(planned) if extras.get(index,0)>_EPS}
        waits=[index for index,seconds in execution['waits'].items()
               if index>=boundary and seconds-execution['fixed_waits'].get(index,0)>_EPS
               and md['node_keys'][t.path[index]] in wait_nodes]
        if not waits or not releases:continue
        # Only the first foreign lock after the first adjustable wait matters
        # for this optional release-triggered reevaluation. Reuse prior locks
        # and the existing carried release during scope confirmation.
        for index in range(min(waits)+1,len(t.path)):
            node=t.path[index]
            point=md['node_names'][node]
            owner=station_locks.get(point,previous_locks.get(point,releases.get(point)))
            if owner is None or owner==robot:continue
            if releases.get(point)==owner and point not in station_locks:
                triggers.append(ConflictDetail(ConflictType.NODE_CROSSING,[aid],str(node),1,
                    {'node_index':node,'conflict_start':origin,
                     'released_point':point,'released_owner':owner},'WAIT_RESOURCE_RELEASED'))
            break
    for point,owner in station_locks.items():
        known_stop=(roles.get(owner,{}).get('role') in ('intermediate','final')
                    and roles[owner]['end']==point)
        parked=(c.get('parked_locks',{}).get(point)==owner and idle_owner(owner))
        if not known_stop and not parked:continue
        owner_id = robot_id_for_name(owner)
        ot = tl.timelines.get(owner_id)
        if ot and md['node_names'][ot.path[-1]] != point:
            continue
        for aid, t in tl.timelines.items():
            if aid == owner_id:
                continue
            hits = ((w, node) for node in md['node_ids_by_name'].get(point, ())
                    for w in t.node_windows.get(node, ()) if w.end > origin)
            w, node = min(hits, key=lambda visit: visit[0].start, default=(None, None))
            was_moving = bool(previous_data and (
                previous_data['runningTaskMap'].get(owner)
                or previous_data['navTaskQueueMap'].get(owner)))
            from wireless.terminal_occupancy import reported_parked
            parked_now = parked and was_moving and reported_parked(c, owner, point)
            constraints_changed = bool(previous_data and
                previous_data['forbiddenArea'] != payload['data']['forbiddenArea'])
            if w and (w.start-origin<=REGION_REPLAN_LEAD or parked_now
                      or (parked and constraints_changed)):
                ids=[aid] if parked or owner_id not in tl.timelines else [owner_id,aid]
                triggers.append(ConflictDetail(ConflictType.NODE_CROSSING,ids,str(node),1,
                                               {'node_index':node,'conflict_start':max(origin,w.start)},
                                               'STATION_WAIT_RENEWAL' if parked else 'temporary stop renewal'))

    return triggers
