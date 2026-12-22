def _sole_exit(replanner, agv_id):
    engine = replanner.timeline_engine
    source = engine.timelines[agv_id].path[0]
    ctx = engine.map_data['rms_context']
    if ctx['locked_stations'].get(engine.map_data['node_names'][source]) != ctx['robot_name_by_agv_id'][agv_id]:
        return None
    key = replanner.resources.key
    exits = {key(n) for n, _ in replanner.planner.get_neighbors(source) if key(n) != key(source)}
    return next(iter(exits)) if len(exits) == 1 else None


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
