import math


WAIT_LOCK_EPSILON = 0.001
UNKNOWN_REGION_RENEWAL_WAIT = 5.0
_EPS = 1e-9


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
