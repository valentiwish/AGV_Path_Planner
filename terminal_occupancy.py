"""Handle real task-end occupancy using safe detours or renewable off-route waits."""
from copy import copy


def reported_parked(context, robot, goal):
    """Arrival is a completed navigation report, not a frozen goal boundary."""
    if context.get('running_task_map', {}).get(robot) or context.get('nav_task_queue_map', {}).get(robot):
        return False
    package = (context.get('task_status_map', {}).get(robot, {}).get('task_status_package') or {})
    statuses = package.get('task_status_list', [])
    return (context.get('locked_stations', {}).get(goal) == robot
            and package.get('closest_target') == goal and package.get('distance') == 0
            and bool(statuses) and statuses[-1].get('status') == 4)


def disjoint_terminal_detour(replanner, passer, owner, states):
    """Reuse A*: exclude the moving owner's remaining route and actual locks."""
    from astar_module import AStarPlanner, NoPathError
    engine = replanner.timeline_engine
    timeline = engine.timelines[passer]
    boundary = engine.rms_replan_start_indices.get(passer, 0)
    spec = getattr(replanner, 'task_specs', {}).get(passer)
    if spec is None:
        return None
    context = engine.map_data['rms_context']
    owner_name = context['robot_name_by_agv_id'][owner]
    blocked = set(engine.timelines[owner].path)
    owner_group = context['group_by_agv_id'][owner]
    blocked.update(engine.map_data['node_id_by_group_and_name'][(owner_group, name)]
                   for name, locked_owner in context['locked_stations'].items()
                   if locked_owner == owner_name)
    if timeline.path[boundary] in blocked or states[passer].path[-1] in blocked:
        return None
    search_map = dict(engine.map_data, node_enabled=engine.map_data['node_enabled'].copy())
    for node in blocked:
        search_map['node_enabled'].flat[node] = 0
    try:
        path, _, _ = AStarPlanner(search_map).find_path_for_task(dict(spec, start=timeline.path[boundary]))
    except NoPathError:
        return None
    result = replanner._mk_result(
        agv_id=passer, priority='low', strategy='reroute', status='success', feasible=True,
        requested_strategy='reroute', new_path=timeline.path[:boundary] + path,
        action_node=timeline.path[boundary],
        action_occurrence=replanner._occurrence_at_index(timeline.path, boundary),
        reason='terminal: direct detour disjoint from owner route and locks')
    result.effective_time = float(timeline.leave_times[boundary])
    return result


def retain_safe_terminal_waits(conflicts, engine):
    """Keep an already executing safe wait while its wire duration is ample."""
    from conflict_module import ConflictType
    from rms_execution_timeline import REGION_REPLAN_LEAD
    context = engine.map_data['rms_context']
    deferred = set()
    for conflict in conflicts:
        if conflict.type != ConflictType.NODE_TERMINAL_OCCUPANCY:
            continue
        node = conflict.time_info['node_index']
        owners = [aid for aid in conflict.agv_ids if engine.timelines[aid].path[-1] == node]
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
        if wait > REGION_REPLAN_LEAD and point not in engine.timelines[owner].path:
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
    for owner, other, path in ((w1, w2, paths[0]), (w2, w1, paths[1])):
        if not path or path[-1] != node or paths[1 if owner is w1 else 0][-1] == node:
            continue
        timeline = engine.timelines[owner.agv_id]
        context = engine.map_data.get('rms_context', {})
        name = context.get('robot_name_by_agv_id', {}).get(owner.agv_id)
        role = context.get('business_roles', {}).get(name, {})
        if role.get('role') == 'intermediate':
            continue
        point = engine.map_data['node_names'][node]
        already_locked = context.get('locked_stations', {}).get(point) == name
        stop_start = timeline.start_time if already_locked else timeline.arrival_times[-1]
        if other.end > stop_start + 1e-9:
            return owner.agv_id
    return None


def handle_terminal_wait(replanner, conflict, states):
    from conflict_module import ConflictType
    node = int(conflict.time_info['node_index'])
    engine = replanner.timeline_engine
    owners = [aid for aid in conflict.agv_ids if engine.timelines[aid].path[-1] == node]
    if len(owners) != 1:
        raise RuntimeError('terminal occupancy requires one destination owner')
    owner = owners[0]
    passer = next(aid for aid in conflict.agv_ids if aid != owner)
    if passer not in states:
        return []
    timeline = engine.timelines[passer]
    detour = disjoint_terminal_detour(replanner, passer, owner, states)
    if detour is not None:
        detour.source_conflict_id = conflict.conflict_id
        detour.source_conflict_agv_ids = list(conflict.agv_ids)
        detour.conflict_start = conflict.time_info['conflict_start']
        return [detour]
    boundary = engine.rms_replan_start_indices.get(passer, 0)
    conflict_index = replanner._extract_conflict_path_index(conflict, passer)
    others = [tl for aid, tl in engine.timelines.items() if aid != passer]
    safe = [i for i in range(boundary, conflict_index or 0)
            if all(timeline.path[i] not in other.path for other in others)]
    if not safe:
        # Existing traffic rules must first get the robot out of the shared lane.
        original = copy(conflict)
        original.type = ConflictType.NODE_OPPOSITE
        return replanner.handle_conflict(original, states)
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
