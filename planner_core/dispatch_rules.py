def _selected_robot_ids(internal, context):
    """Select robots whose executable path or wait changes under the normal solver."""
    timeline = context["timeline_engine"]
    if context.get("final_conflicts"):
        return [task["rms_robot_name"] for task in internal.tasks_data]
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
            expected = (float(profile["fixed_waits"].get(index, 0))
                        if index == boundary and index in profile["fixed_waits"]
                        else base_stay + float(profile["waits"].get(index, 0)))
            actual = float(planned.leave_times[index] - planned.arrival_times[index])
            if abs(actual - expected) > 1e-6:
                selected.append(robot)
                break
    return selected


def select_current_task_status(package, running):
    """Resolve controller status against task identity and reported endpoints.

    Keep history intact; later entries win only among matching task reports.
    An unmatched historical failure must not classify a different running task.
    """
    history = package.get('task_status_list', []) or []
    by_id = {s.get('taskId'): s for s in running}
    for item in reversed(history):
        step = by_id.get(item.get('task_id'))
        if step is not None and (
                step.get('startPoint'), step.get('endPoint')) == (
                package.get('source_name'), package.get('target_name')):
            return item
    if not running:
        return next((s for s in reversed(history) if s.get('status') in (4, 5, 6, 7)), None)
    return None
