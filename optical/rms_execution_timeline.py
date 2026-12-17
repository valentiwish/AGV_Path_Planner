"""Request-local controller execution facts; no additional RMS wire fields."""
import math
from threading import RLock

from passage_order import PassageSession
from planning.roles import classify_endpoints
from planning.occupancy import (
    UNKNOWN_REGION_RENEWAL_WAIT, REGION_REPLAN_LEAD, _legacy_wait_padding_indices,
    area_nodes, region_blockers, known_region_release as _known_region_release,
    remaining_nav_wait_seconds, boundary_eta, region_replan_triggers,
    idle_resource_conflicts, find_path_avoiding_idle_regions,
)


UNLOCK_FRACTION = 1.0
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
    from optical.rds_http_interface_package.rms_conversion_layer import robot_id_for_name
    return any(robot_id_for_name(robot) == agv_id and role['role'] == 'intermediate'
                for robot, role in map_data.get('rms_context', {}).get('business_roles', {}).items())


def apply_parked_locks(map_data, departing_robots=(), stationary_locks=None):
    """Retain factual parked occupancy for detours and renewable waits."""
    departing = set(departing_robots)
    stationary_locks = stationary_locks or {}
    parked = {name: owner for name, owner in stationary_locks.items()
              if owner not in departing}
    from optical.terminal_occupancy import reported_parked
    context = map_data.get('rms_context', {})
    parked = {point: owner for point, owner in parked.items()
              if owner not in context.get('agv_id_by_robot_name', {})
              or reported_parked(context, owner, point)}
    map_data.setdefault('rms_context', {})['parked_locks'] = parked
    return parked


def execution_profile(data, robot, lookup, group, error_type, *,
                      observed_at=None, previous=None, speed=1., plan_epoch=0., topology=None):
    """Build the optical execution prefix and its timing from this snapshot."""
    from planning.dispatch import execution_queues, remaining_issued
    running, queued = execution_queues(data, robot, error_type)

    held = {name for name, owner in data['lockedStations'].items() if owner == robot}
    dispatched = remaining_issued(running, queued, 0, robot, error_type)

    # The locks can advance before the controller removes completed tasks.
    # Match only the issued prefix or its immediate successor, in route order.
    if dispatched:
        for index, step in enumerate(dispatched + queued[:1]):
            source, target = step['startPoint'], step['endPoint']
            if source != target and held == {source, target}:
                dispatched = dispatched[index:]
                break
            if source != target and held == {target}:
                dispatched = dispatched[index + 1:]
                break

    raw_steps = running + queued
    padding_task_ids = {
        raw_steps[index].get('taskId') for index in _legacy_wait_padding_indices(raw_steps)
    }
    steps = dispatched + queued
    dispatched_count = len(dispatched)

    path, moves, waits, slots, fixed_waits, fixed_slots = [], {}, {}, {}, {}, {}
    boundary = 0
    wait_steps = []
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
            if pos == 0:
                wait_steps.append((s['taskId'], length))
        else:
            moves[pos] = length
            path.append(b)
        if i < dispatched_count:
            boundary = len(path) - 1
    if not path and running and running[-1]['endPoint'] in held:
        path = [topology.walk(group, running, error_type)[-1] if topology is not None
                else lookup[(group, running[-1]['endPoint'])]]
    lock_nodes = {name: (topology.station_on_path(group, name, path) if topology is not None
                         else lookup.get((group, name))) for name, owner in data['lockedStations'].items() if owner == robot}
    locks = {node for node in lock_nodes.values() if node is not None}
    edge = None
    if len(path) >= 2 and locks == set(path[:2]):
        first_move = next(s for s in steps if s['startPoint'] != s['endPoint'])
        edge = (first_move['startPoint'], first_move['endPoint'])

    # Keep an absolute ETA for an unchanged edge or a naturally draining wait.
    # At a transition the two real observations bound the new lock time.
    now = float(observed_at or 0.)
    old = previous or {}
    offset = plan_epoch if old and old.get('observed_at') is None else 0.
    last = old.get('observed_at')
    lower = min(now, last) if last is not None else now
    origins = {station: old['held_since'][station] + offset
               if station in old.get('held_since', {}) else lower for station in held}
    origin = now
    uncertainty = now - lower if not wait_steps else 0.
    if edge and edge == old.get('edge'):
        arrival = offset + old['origin'] + old['moves'][0] / speed
        if now < arrival:
            moves[0] = (arrival - now) * speed
            uncertainty = old['lock_uncertainty']
        # Still holding both ends at/after ETA: the new estimate uses the
        # full length already in moves[0], measured from this observation.
    elif (wait_steps and held == set(old.get('held_since', {}))
          and old.get('wait_steps', [])[-len(wait_steps):] == wait_steps):
        departure = offset + old['origin'] + old['waits'].get(0, 0.)
        origin = min(now, departure)
        waits[0] = departure - origin
    elif (not edge and not wait_steps and old and not old.get('edge') and not old.get('wait_steps')
          and held and held == set(old['held_since']) and steps
          and steps[0]['taskId'] == old.get('head_task')):
        origin = offset + old['origin']
        # Re-estimate an overdue issued move, keeping the observed lock starts.
        if boundary >= 2 and locks == set(path[:3]) and now >= origin + moves[0] / speed:
            origin = now
        uncertainty = old['lock_uncertainty']
    return dict(path=path, boundary=boundary, moves=moves, waits=waits, slots=slots,
                fixed_waits=fixed_waits, fixed_slots=fixed_slots, current_move=edge is not None,
                edge=edge, locks=locks, inferred_locks=set(), origin=origin, observed_at=observed_at,
                edge_since=(old.get('edge_since', lower) + offset if edge and edge == old.get('edge')
                            and old.get('head_task') == steps[0]['taskId'] else lower),
                frame_interval=now - lower, edge_length=float(first_move['totalCurveLength']) if edge else None,
                wait_steps=wait_steps, head_task=steps[0]['taskId'] if steps else None,
                held_since=origins, lock_starts={lock_nodes[n]: t for n, t in origins.items()
                                                 if lock_nodes.get(n) is not None}, lock_uncertainty=uncertainty)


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
            t = leaves[i] + duration
            unlocks[i] = t
        else:
            unlocks[i] = max(leaves[i], arrivals[i] + terminal_occupancy_time)


def reservation_windows(profile, path, arrivals, leaves, unlocks, extras, ahead):
    """Reserve the destination on departure and release the source on arrival."""
    windows = {}
    for i, node in enumerate(path):
        start = profile['origin'] if i == 0 else leaves[i - 1]
        end = unlocks[i]
        if i < 2 and node in profile['locks']:
            start = profile['lock_starts'][node]
            observed = profile['observed_at']
            if observed is not None and end <= observed:
                end = math.inf
        else:
            start -= profile['lock_uncertainty']
        windows[i] = (start, end)
    return windows
