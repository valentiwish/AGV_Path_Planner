"""Request-local controller execution facts; no additional RMS wire fields."""
import math
from threading import RLock

from passage_order import PassageSession
from planning.roles import classify_endpoints
from planning.occupancy import (
    _EPS, UNKNOWN_REGION_RENEWAL_WAIT, REGION_REPLAN_LEAD, _legacy_wait_padding_indices,
    area_nodes, region_blockers, known_region_release as _known_region_release,
    remaining_nav_wait_seconds, boundary_eta, region_replan_triggers,
    idle_resource_conflicts, find_path_avoiding_idle_regions,
)


UNLOCK_FRACTION = 0.3
_business_state = {}
_business_lock = RLock()

passage_session = PassageSession()


def known_region_release(c, a, owner, origin):
    return _known_region_release(c, a, owner, origin, UNLOCK_FRACTION)


def business_roles(data=None, realtime_data=None, *, commit=True):
    """Retain active-only ordered business metadata for segmented/RT requests."""
    with _business_lock:
        state = _business_state if commit else _business_state.copy()
        return classify_endpoints(state, data, realtime_data)


def is_intermediate(map_data, agv_id):
    from wireless.rds_http_interface_package.rms_conversion_layer import robot_id_for_name
    return any(robot_id_for_name(robot) == agv_id and role['role'] == 'intermediate'
                for robot, role in map_data.get('rms_context', {}).get('business_roles', {}).items())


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
    from planning.dispatch import execution_queues, remaining_issued
    running, queued = execution_queues(data, robot, error_type)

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
    dispatched = remaining_issued(running, queued, start_index, robot, error_type)

    if current_step is None and not queued and running:
        completed_node = lookup.get((group, running[-1].get('endPoint')))

    raw_steps = running + queued
    padding_task_ids = {
        raw_steps[index].get('taskId') for index in _legacy_wait_padding_indices(raw_steps)
    }
    steps = dispatched + queued
    dispatched_count = len(dispatched)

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
            # A wait queued on the vehicle behind a move cannot already have
            # elapsed. It occupies this visit but must never be sent again.
            if i < dispatched_count:
                fixed_waits[pos] = fixed_waits.get(pos, 0.0) + duration
                fixed_slots[pos] = fixed_slots.get(pos, 0) + 1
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
    # A previous step may already be complete while its source lock still
    # appears in the same packet. Keep the lock for current ownership checks.
    # It cannot tell us when an unissued return visit will start.
    completed_ids = {s.get('task_id') for s in package.get('task_status_list') or ()
                     if s.get('status') == 4}
    departed = {lock_nodes[s['startPoint']] for s in running[:start_index]
                if s.get('taskId') in completed_ids and s['startPoint'] != s['endPoint']
                and s['startPoint'] in lock_nodes}
    inferred = set()
    if current_move and float(fraction or 0.0) < UNLOCK_FRACTION and path[0] not in locks:
        inferred.add(path[0])
    return dict(path=path, boundary=boundary, moves=moves, waits=waits, slots=slots,
                fixed_waits=fixed_waits, fixed_slots=fixed_slots, current_move=current_move,
                fraction=float(fraction or 0.0),
                locks=locks, inferred_locks=inferred, departed=departed, origin=0.0)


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
            unlock_delay = duration * UNLOCK_FRACTION
            if i == 0 and profile['current_move']:
                # Remaining time to the original edge's 30% point, not 30%
                # of the remaining edge. At/after 30% the source is released.
                fraction = profile['fraction']
                unlock_delay = max(0., UNLOCK_FRACTION - fraction) * (duration / (1 - fraction) if fraction < 1 else 0.)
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
        if float(extras.get(i, 0.)) > 1e-9 or (i == boundary and profile['fixed_waits'].get(i, 0.) > 1e-9):
            count = max(count, profile.get('fixed_slots', {}).get(i, 0) + 3)
        raw_indices.extend([i] * (count + 1))
        raw_unlocks.extend([leaves[i]] * count + [unlocks[i]])
    merged = {}
    origin = float(profile['origin'])
    for raw, i in enumerate(raw_indices):
        start = origin if raw <= ahead else raw_unlocks[raw - ahead - 1]
        if i == 0 and profile['current_move'] and profile['fraction'] >= UNLOCK_FRACTION and path[i] not in profile['locks']:
            continue
        if i in merged:
            merged[i] = (min(merged[i][0], start), max(merged[i][1], unlocks[i]))
        else:
            merged[i] = (start, unlocks[i])
    # Actual locks override forecast lock starts, including a still-held source.
    for node in profile['locks'] | profile['inferred_locks']:
        i = next((i for i, value in enumerate(path) if value == node), None)
        if i is None or (i > boundary and node in profile.get('departed', ())):
            continue
        merged[i] = (origin, max(origin, unlocks[i]))
    return merged
