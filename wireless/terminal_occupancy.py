"""Handle real task-end occupancy using safe detours or renewable off-route waits."""
from copy import copy
import math


def reported_parked(context, robot, goal):
    """Arrival is a completed navigation report, not a frozen goal boundary."""
    if context.get('running_task_map', {}).get(robot) or context.get('nav_task_queue_map', {}).get(robot):
        return False
    package = (context.get('task_status_map', {}).get(robot, {}).get('task_status_package') or {})
    statuses = package.get('task_status_list', [])
    return (context.get('locked_stations', {}).get(goal) == robot
            and package.get('closest_target') == goal and package.get('distance') == 0
            and bool(statuses) and statuses[-1].get('status') == 4)


def _sole_exit(replanner, agv_id):
    engine = replanner.timeline_engine
    source = engine.timelines[agv_id].path[0]
    ctx = engine.map_data['rms_context']
    if ctx['locked_stations'].get(engine.map_data['node_names'][source]) != ctx['robot_name_by_agv_id'][agv_id]:
        return None
    key = replanner.resources.key
    exits = {key(n) for n, _ in replanner.planner.get_neighbors(source) if key(n) != key(source)}
    return next(iter(exits)) if len(exits) == 1 else None


def disjoint_terminal_detour(replanner, passer, owner, states, conflict, *, opposing_edge=None):
    """Find a terminal detour from the adjustable boundary using the existing A*."""
    from wireless.astar_module import AStarPlanner, NoPathError
    engine = replanner.timeline_engine
    timeline = engine.timelines[passer]
    boundary = engine.rms_replan_start_indices.get(passer, 0)
    spec = getattr(replanner, 'task_specs', {}).get(passer)
    if spec is None:
        return None
    context = engine.map_data['rms_context']
    owner_name = context['robot_name_by_agv_id'][owner]
    if opposing_edge is None:
        blocked = replanner.resources.expand(engine.timelines[owner].path)
        for name, locked_owner in context['locked_stations'].items():
            if locked_owner == owner_name:
                blocked.update(engine.map_data['node_ids_by_name'].get(name, ()))
        if timeline.path[boundary] in blocked or states[passer].path[-1] in blocked:
            return None
        search_map = dict(engine.map_data, node_enabled=engine.map_data['node_enabled'].copy())
        for node in blocked:
            search_map['node_enabled'].flat[node] = 0
    else:
        # Permit transit through an unclaimed goal when it is the only exit.
        edges = engine.map_data['edge_enabled'].copy()
        destination = engine.timelines[owner].path[-1]
        if (replanner.resources.key(destination) != _sole_exit(replanner, passer)
                or context['locked_stations'].get(engine.map_data['node_names'][destination]) == owner_name):
            for goal in replanner.resources.expand([destination]):
                edges[:, goal] = 0
        start, end = opposing_edge
        for u in replanner.resources.expand([start]):
            for v in replanner.resources.expand([end]):
                edges[u, v] = 0
        search_map = dict(engine.map_data, edge_enabled=edges)
    try:
        path, _, _ = AStarPlanner(search_map).find_path_for_task(dict(spec, start=timeline.path[boundary]))
    except NoPathError:
        return None
    result = replanner._mk_result(
        agv_id=passer, priority='low', strategy='reroute', status='success', feasible=True,
        requested_strategy='reroute', new_path=timeline.path[:boundary] + path,
        action_node=timeline.path[boundary],
        action_occurrence=replanner._occurrence_at_index(timeline.path, boundary),
        reason='terminal: bypass opposing edge' if opposing_edge else 'terminal: direct detour disjoint from owner route and locks')
    result.source_conflict_id = conflict.conflict_id
    result.source_conflict_agv_ids = list(conflict.agv_ids)
    result.conflict_start = conflict.time_info['conflict_start']
    result.effective_time = float(timeline.leave_times[boundary])
    return result


def retain_safe_terminal_waits(conflicts, engine):
    """Keep an already executing safe wait while its wire duration is ample."""
    from wireless.conflict_module import ConflictType
    from wireless.rms_execution_timeline import REGION_REPLAN_LEAD
    context = engine.map_data['rms_context']
    resources = engine.resources
    deferred = set()
    for conflict in conflicts:
        if conflict.type != ConflictType.NODE_TERMINAL_OCCUPANCY:
            continue
        node = conflict.time_info['node_index']
        owners = [aid for aid in conflict.agv_ids if resources.key(engine.timelines[aid].path[-1]) == resources.key(node)]
        if len(owners) != 1:
            continue
        owner = owners[0]
        name = context['robot_name_by_agv_id'][owner]
        point_name = engine.map_data['node_names'][node]
        if reported_parked(context, name, point_name):
            continue
        passer = next(aid for aid in conflict.agv_ids if aid != owner)
        boundary = engine.rms_replan_start_indices.get(passer, 0)
        profile = engine.rms_execution_profiles.get(passer, {})
        wait = profile.get('waits', {}).get(boundary, 0.)
        point = engine.timelines[passer].path[boundary]
        if wait > REGION_REPLAN_LEAD and resources.key(point) not in resources.path(engine.timelines[owner].path):
            deferred.add((passer, owner, boundary))
    retained = []
    traffic = (ConflictType.NODE_OPPOSITE, ConflictType.NODE_CROSSING,
               ConflictType.NODE_SAME_DIRECTION, ConflictType.NODE_TERMINAL_OCCUPANCY,
               ConflictType.EDGE_OCCUPY)
    for conflict in conflicts:
        hold = False
        for passer, owner, boundary in deferred:
            if set(conflict.agv_ids) != {passer, owner} or conflict.type not in traffic:
                continue
            info = conflict.time_info
            prefix = 'agv1' if info.get('agv1_id') == passer else 'agv2'
            index = info.get(prefix + '_path_index', info.get(prefix + '_edge_index'))
            if index is not None and index > boundary:
                hold = True
        if not hold:
            retained.append(conflict)
    return retained


def terminal_owner(engine, w1, w2, node, paths):
    for owner, path, through in ((w1, paths[0], paths[1]), (w2, paths[1], paths[0])):
        if not path or path[-1] != node or not through or through[-1] == node:
            continue
        if owner.path_index is not None and owner.path_index != len(path) - 1:
            continue
        # The detector has already established overlap of the physical station
        # reservations. The destination is reserved before physical arrival.
        context = engine.map_data.get('rms_context', {})
        name = context.get('robot_name_by_agv_id', {}).get(owner.agv_id)
        if context.get('business_roles', {}).get(name, {}).get('role') != 'intermediate':
            return owner.agv_id
    return None


def handle_terminal_wait(replanner, conflict, states):
    from wireless.conflict_module import ConflictType
    node = int(conflict.time_info['node_index'])
    engine = replanner.timeline_engine
    resources = replanner.resources
    owners = [aid for aid in conflict.agv_ids if resources.key(engine.timelines[aid].path[-1]) == resources.key(node)]
    if len(owners) != 1:
        raise RuntimeError('terminal occupancy requires one destination owner')
    owner = owners[0]
    passer = next(aid for aid in conflict.agv_ids if aid != owner)
    timeline = engine.timelines[passer]
    owned = engine.timelines[owner]
    context = engine.map_data['rms_context']
    goal_name = engine.map_data['node_names'][node]
    owner_name = context['robot_name_by_agv_id'][owner]
    owner_can_yield = (owner in states and replanner._can_actively_yield(owner)
                       and context['locked_stations'].get(goal_name) != owner_name)
    # At the owner's final visit the only opposing edge is its incoming edge
    # traversed in reverse by the through vehicle as it leaves the station.
    visit = replanner._extract_conflict_path_index(conflict, passer)
    head_on = (len(owned.path) > 1 and visit is not None and visit + 1 < len(timeline.path)
               and resources.key(owned.path[-2]) == resources.key(timeline.path[visit + 1]))
    following = (len(owned.path) > 1 and visit is not None and visit > 0
                 and resources.key(owned.path[-2]) == resources.key(timeline.path[visit - 1]))
    movement = copy(conflict)
    sole_exit = head_on and owner_can_yield and visit == 1 and _sole_exit(replanner, passer) == resources.key(node)
    if head_on:
        movement.type = ConflictType.NODE_OPPOSITE
        movement.time_info = dict(conflict.time_info, terminal_head_on=True)
        if not sole_exit:
            adjustable = {aid: states[aid] for aid in conflict.agv_ids if aid in states
                          and replanner._can_actively_yield(aid) and (aid != owner or owner_can_yield)}
            return replanner.handle_conflict(movement, adjustable)
        # If simply staying here blocks the other vehicle's onward route,
        # separate the opposed edges first; the crossing rule times the goal.
        boundary = engine.rms_replan_start_indices.get(owner, 0)
        if resources.contains(timeline.path[visit + 1:], owned.path[boundary]):
            if (passer in states and replanner._can_actively_yield(passer)
                    and visit >= engine.rms_replan_start_indices.get(passer, 0)):
                detour = disjoint_terminal_detour(replanner, passer, owner, states, conflict,
                                                  opposing_edge=timeline.path[visit:visit + 2])
                if detour is not None:
                    return [detour]
            return replanner.handle_conflict(movement, {owner: states[owner]})

    release = engine.estimate_high_pass_action_time(conflict.time_info, passer)
    if owner_can_yield and release is not None and math.isfinite(release):
        if not (following or sole_exit):
            movement.type = ConflictType.NODE_CROSSING
            movement.time_info = dict(conflict.time_info, terminal_crossing=True)
            return replanner.handle_conflict(movement, {owner: states[owner]})
        locks = context['locked_stations']
        goal = resources.key(node)
        boundary = engine.rms_replan_start_indices.get(owner, 0)
        route = timeline.path[engine.rms_replan_start_indices.get(passer, 0):]
        shared = resources.path(route)
        # Wait outside the shared approach until the through vehicle releases it.
        entry = len(owned.path) - 1
        while entry > boundary and resources.key(owned.path[entry-1]) in shared:
            entry -= 1
        others = set().union(*(resources.path(t.path) for aid,t in engine.timelines.items() if aid != owner))
        hold = next((i for i in reversed(range(boundary, entry))
                     if resources.key(owned.path[i]) not in others
                     and locks.get(engine.map_data['node_names'][owned.path[i]]) in (None, owner_name)
                     and not replanner.node_to_control_region.get(owned.path[i], 0)), None)
        if hold is not None and goal in shared:
            common = resources.path(owned.path[entry:])
            clear = max(w.end for n, windows in timeline.node_windows.items()
                        if resources.key(n) in common for w in windows)
            start = float(owned.leave_times[hold])
            end = clear + replanner.safety_interval
            if math.isfinite(end) and end > start:
                wait = replanner.generate_wait_plan(states[owner], 'low', owned.path[hold], start, end,
                    'terminal: defer reservation until sole exit clears' if sole_exit else
                    'terminal: wait before shared approach until through vehicle releases it',
                    action_occurrence=replanner._occurrence_at_index(owned.path, hold))
                wait.source_conflict_id = conflict.conflict_id
                wait.source_conflict_agv_ids = list(conflict.agv_ids)
                wait.conflict_start = conflict.time_info['conflict_start']
                return [wait]
    if passer not in states or not replanner._can_actively_yield(passer):
        return []
    detour = disjoint_terminal_detour(replanner, passer, owner, states, conflict)
    if detour is not None:
        return [detour]
    boundary = engine.rms_replan_start_indices.get(passer, 0)
    conflict_index = replanner._extract_conflict_path_index(conflict, passer)
    others = [tl for aid, tl in engine.timelines.items() if aid != passer]
    safe = [i for i in range(boundary, conflict_index or 0)
            if all(resources.key(timeline.path[i]) not in resources.path(other.path) for other in others)]
    if not safe:
        # The destination is unavailable and there is no off-route hold.
        return []
    index = safe[-1]
    start = float(timeline.leave_times[index])
    # This finite wire wait is periodically checked, not a departure promise.
    end = max(start, float(engine.timelines[owner].arrival_times[-1]) + 2.) + 18.
    result = replanner.generate_wait_plan(
        states[passer], 'low', timeline.path[index], start, end,
        'terminal occupancy: hold off-route until destination owner parks',
        action_occurrence=replanner._occurrence_at_index(timeline.path, index))
    result.source_conflict_id = conflict.conflict_id
    result.source_conflict_agv_ids = list(conflict.agv_ids)
    result.conflict_start = conflict.time_info['conflict_start']
    return [result]


def plan_terminal_passage(replanner, states, infos, boundaries, node_stay_time):
    """Allow through traffic before an unavoidable destination becomes occupied."""
    from wireless.astar_module import AStarPlanner, NoPathError
    from heapq import heappop, heappush
    from itertools import permutations

    engine = replanner.timeline_engine
    moving = [aid for aid in states if len(engine.timelines[aid].path) > 1]
    context = engine.map_data.get('rms_context', {})
    names = engine.map_data['node_names']
    for owner, passer in permutations(moving, 2):
        owned = engine.timelines[owner]
        through = engine.timelines[passer]
        boundary = boundaries.get(owner, 0)
        start = owned.path[boundary]
        goal = owned.path[-1]
        route = through.path[boundaries.get(passer, 0):]
        owner_name = context.get('robot_name_by_agv_id', {}).get(owner)
        locks = context.get('locked_stations', {})
        resources = replanner.resources
        if (resources.key(goal) not in resources.path(route[:-1]) or start == goal
                or not replanner._can_actively_yield(owner)
                or context.get('business_roles', {}).get(owner_name, {}).get('role') == 'intermediate'
                or (owner_name and locks.get(names[goal]) == owner_name)):
            continue
        # The first overlap can be on the approach, before the goal windows overlap.
        # Keep the owner at its adjustable station while the pocket vehicle exits.
        if (len(route) >= 3 and len(owned.path) >= 2 and boundaries.get(passer, 0) == 0
                and resources.key(route[1]) == resources.key(goal)
                and resources.key(route[2]) == resources.key(owned.path[-2])
                and resources.key(start) not in resources.path(route)
                and _sole_exit(replanner, passer) == resources.key(goal)
                and not replanner.node_to_control_region.get(start, 0)):
            approach = owned.path[-2]
            outgoing = through.node_windows.get(route[2], ())
            incoming = owned.node_windows.get(approach, ())
            if any(a.start < b.end and b.start < a.end for a in incoming for b in outgoing):
                clear = max(b.end for b in outgoing)
                departure = owned.leave_times[boundary]
                if math.isfinite(clear) and departure < clear + replanner.safety_interval:
                    wait = replanner.generate_wait_plan(states[owner], 'low', start, departure,
                        clear + replanner.safety_interval, 'terminal: defer reservation until sole exit clears',
                        action_occurrence=replanner._occurrence_at_index(owned.path, boundary))
                    engine.apply_replan_results([wait], default_node_stay_time=node_stay_time)
                    states[owner].path = list(engine.timelines[owner].path)
                    continue
        if (states[owner].task_priority != states[passer].task_priority
                or resources.key(route[-1]) in resources.path(owned.path[boundary:])):
            continue
        # The destination blocks this common approach. Opposing approaches
        # already have their own terminal detour and conflict strategies.
        if not any(resources.key(a) == resources.key(owned.path[-2]) and resources.key(b) == resources.key(goal) for a,b in zip(route,route[1:])):
            continue
        clear = max(through.unlock_times[i] for i,n in enumerate(through.path) if resources.key(n) == resources.key(goal))
        if owned.arrival_times[-1] >= clear + replanner.safety_interval:
            continue
        # A feasible bypass leaves the decision to the normal conflict strategies.
        md = dict(engine.map_data, node_enabled=engine.map_data['node_enabled'].copy())
        for alias in resources.aliases.get(goal, (goal,)):
            md['node_enabled'].flat[alias] = 0
        try:
            AStarPlanner(md).find_path_for_task(dict(replanner.task_specs[passer], start=route[0]))
            continue
        except NoPathError:
            pass
        shared = resources.expand(through.path)
        # Search reversible edges up to the first available off-route station.
        # Exclude other vehicles' locks and the through vehicle's committed path.
        protected = resources.expand([*through.path[:boundaries.get(passer, 0) + 1], goal])
        queue = [(0., start)]
        parent = {start: None}
        costs = {start: 0.}
        while queue:
            cost, node = heappop(queue)
            if cost != costs[node]:
                continue
            if node not in shared and not replanner.node_to_control_region.get(node, 0):
                break
            for nxt, length in replanner.planner.get_neighbors(node):
                if (nxt in protected or locks.get(names[nxt]) not in (None, owner_name)
                        or not replanner.planner.is_edge_enabled(nxt, node)
                        or replanner.node_to_control_region.get(nxt, 0)):
                    continue
                total = cost + length
                if total < costs.get(nxt, float('inf')):
                    costs[nxt] = total
                    parent[nxt] = node
                    heappush(queue, (total, nxt))
        else:
            continue
        turnout = []
        while node != start:
            turnout.append(node)
            node = parent[node]
        outward = list(reversed(turnout))
        hold_index = boundary + len(outward)
        if outward:
            detour = owned.path[:boundary+1] + outward + turnout[1:] + owned.path[boundary:]
            info = next(item for item in infos if item['id'] == owner)
            info['path'] = detour
            states[owner].path = detour
            engine.build_initial(infos, node_stay_time=node_stay_time, preserve_ledgers=True)
            owned = engine.timelines[owner]
        hold = owned.path[hold_index]
        departure = owned.leave_times[hold_index]
        wait = replanner.generate_wait_plan(states[owner], 'low', hold, departure,
            max(departure, clear + replanner.safety_interval),
            'terminal occupancy: yield at available station before parking',
            action_occurrence=replanner._occurrence_at_index(owned.path, hold_index))
        engine.apply_replan_results([wait], default_node_stay_time=node_stay_time)
        states[owner].path = list(engine.timelines[owner].path)
