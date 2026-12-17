"""Bind confirmed parking to the mode-specific controller evidence."""
from planning.terminal import (
    _sole_exit, disjoint_terminal_detour, terminal_owner, handle_terminal_wait,
    plan_terminal_passage, retain_safe_terminal_waits as _retain_waits,
)


def reported_parked(context, robot, goal):
    """A parked optical robot holds only its goal and has no outstanding work."""
    if context.get('running_task_map', {}).get(robot) or context.get('nav_task_queue_map', {}).get(robot):
        return False
    return {point for point, owner in context['locked_stations'].items() if owner == robot} == {goal}


def retain_safe_terminal_waits(conflicts, engine):
    return _retain_waits(conflicts, engine, reported_parked)
