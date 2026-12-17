"""Bind confirmed parking to the mode-specific controller evidence."""
from planning.terminal import (
    _sole_exit, disjoint_terminal_detour, terminal_owner, handle_terminal_wait,
    plan_terminal_passage, retain_safe_terminal_waits as _retain_waits,
)


def reported_parked(context, robot, goal):
    """Arrival is a completed navigation report, not a frozen goal boundary."""
    if context.get('running_task_map', {}).get(robot) or context.get('nav_task_queue_map', {}).get(robot):
        return False
    package = (context.get('task_status_map', {}).get(robot, {}).get('task_status_package') or {})
    statuses = package.get('task_status_list', [])
    return (context.get('locked_stations', {}).get(goal) == robot
            and package.get('closest_target') == goal and package.get('distance') == 0
            and bool(statuses) and statuses[-1].get('status') == 4)


def retain_safe_terminal_waits(conflicts, engine):
    return _retain_waits(conflicts, engine, reported_parked)
