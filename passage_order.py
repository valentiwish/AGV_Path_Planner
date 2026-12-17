"""Track accepted, unfinished yields by robot name and exact path visit."""
from copy import deepcopy
from math import isfinite
from threading import RLock

from planning import waits


def release_visit(planner, result, leader, remaining):
    release = getattr(result, 'rollback_release', None)
    if release:
        return release[2]
    target = result.wait_end_time - planner.safety_interval
    return next((i for i, n in enumerate(leader.path) if n in remaining
                 and abs(leader.unlock_times[i] - target) < 0.001), None)


def record(planner, results):
    engine = planner.timeline_engine
    for r in results:
        if r.status != 'success' or r.wait_node is None or r.priority != 'low':
            continue
        others = set(r.source_conflict_agv_ids or ()) - {r.agv_id}
        if len(others) != 1:
            continue
        high, low = others.pop(), r.agv_id
        leader, follower = engine.timelines[high], engine.timelines[low]
        visits = engine._build_occ_list(follower.path)
        occurrence = r.yield_occurrence if r.yield_node is not None else r.action_occurrence
        if r.requested_strategy == 'rollback' and r.strategy == 'reroute' and r.yield_node is None:
            occurrence = r.resume_occurrence
        if (r.wait_node, occurrence) not in visits:
            continue
        hold = visits.index((r.wait_node, occurrence))
        if r.strategy == 'reroute' and (r.action_node, r.action_occurrence) in visits:
            origin = visits.index((r.action_node, r.action_occurrence))
            if origin < hold:
                engine.maneuvers.append((low, tuple(follower.path[:hold+1]), origin))
        if not r.wait_end_time or not isfinite(r.wait_end_time):
            continue
        gate = release_visit(planner, r, leader, follower.path[hold+1:])
        if gate is not None:
            remember(engine, high, low, hold, gate)


def remember(engine, high, low, hold, gate):
    lead, follow = engine.timelines[high], engine.timelines[low]
    engine.orders[high, low, follow.path[hold], lead.path[gate]] = (
        tuple(follow.path[:hold+1]), lead.path[gate+1:].count(lead.path[gate]), tuple(lead.path[:gate+1]))


def live(engine, *, pending=False):
    for (a, b, h, g), (prefix, later, approach) in engine.orders.items():
        high, low = engine.timelines[a], engine.timelines[b]
        if tuple(low.path[:len(prefix)]) != prefix or g not in low.path[len(prefix):]:
            continue
        # A later detour can revisit the gate without changing the original approach.
        if pending and tuple(high.path[:len(approach)]) == approach:
            j = len(approach) - 1
        else:
            gates = [i for i, n in enumerate(high.path) if n == g]
            if len(gates) <= later:
                continue
            j = gates[-1-later]
        if h in high.path[:j+1] or j == len(high.path)-1:
            continue
        yield a, b, len(prefix)-1, j


def _can_pass_first(lead, gate, follow, hold, safety_interval, proposal=None):
    node = lead.path[gate]
    lock_start = min((w.start for w in lead.node_windows.get(node, ()) if w.path_index == gate),
                     default=None)
    if lock_start is None:
        return False
    # A proposed wait can shift a future reservation, never an existing lock.
    if proposal and lead.agv_id == proposal[0] and gate > proposal[1] and lock_start > lead.start_time:
        lock_start += proposal[2]
    visit = follow.path.index(node, hold + 1)
    return follow.unlock_times[visit] + safety_interval <= lock_start


def waiting_for_unlock(engine, high, low, hold, gate):
    """A multi-step return could be issued before its destination is released."""
    delivery = engine.timelines[low].path
    node = engine.timelines[high].path[gate]
    station = engine.resources.key
    if station(delivery[-1]) != station(node) or station(delivery[hold+1]) == station(node):
        return False
    context = engine.map_data['rms_context']
    owner = context['robot_name_by_agv_id'][high]
    return context['locked_stations'].get(engine.map_data['node_names'][node]) == owner


def obsolete_waits(planner, iterations):
    engine = planner.timeline_engine
    earlier, required = set(), set()
    for high, low, hold, gate in live(engine):
        if hold != engine.rms_replan_start_indices.get(low, 0):
            continue
        if _can_pass_first(engine.timelines[high], gate, engine.timelines[low], hold, planner.safety_interval):
            earlier.add(low)
        else:
            required.add(low)
    for agv in sorted(earlier - required):
        tl = engine.timelines[agv]
        idx = engine.rms_replan_start_indices.get(agv, 0)
        visit = engine._build_occ_list(tl.path)[idx]
        fixed = engine.rms_execution_profiles.get(agv, {}).get('fixed_waits', {})
        start = tl.leave_times[idx]
        for row in reversed(iterations):
            for r in row['replan_results'] or ():
                if (r.agv_id == agv and r.strategy == 'wait' and r.status == 'success'
                        and (r.action_node, r.action_occurrence) == visit and r.wait_end_time
                        and abs(r.wait_end_time - start) < 0.001):
                    start = r.wait_start_time
        start = max(start, tl.arrival_times[idx] + fixed.get(idx, tl.node_stay_time))
        if start < tl.leave_times[idx] - 1e-6:
            yield {agv: (idx, start, tl.leave_times[idx])}


def pending_orders(planner, at, proposal=None):
    engine = planner.timeline_engine
    for high, low, hold, gate in live(engine, pending=True):
        lead, follow = engine.timelines[high], engine.timelines[low]
        # Only a hold still pending at the proposed action can block this move.
        if proposal and follow.leave_times[hold] < at:
            continue
        release = lead.unlock_times[gate]
        if proposal and high == proposal[0] and gate >= proposal[1]:
            release += proposal[2]
        if release + planner.safety_interval <= max(at, follow.arrival_times[hold]):
            continue
        if not _can_pass_first(lead, gate, follow, hold, planner.safety_interval, proposal):
            yield low, hold, high, gate


def locked_steps(engine):
    """RMS can finish the issued prefix. Only its last lock needs another move."""
    md = engine.map_data
    ctx = md['rms_context']
    names = md['node_names']
    locks = ctx['locked_stations']
    ids = ctx['agv_id_by_robot_name']
    for low, route in engine.timelines.items():
        i = engine.rms_replan_start_indices.get(low, 0)
        if i + 1 >= len(route.path):
            continue
        point = names[route.path[i+1]]
        high = ids.get(locks.get(point))
        if high == low or high not in engine.timelines:
            continue
        lead = engine.timelines[high]
        j = engine.rms_replan_start_indices.get(high, 0)
        if j + 1 < len(lead.path) and names[lead.path[j]] == point:
            yield low, i, high, j


def station_deadlock(engine, ConflictDetail, ConflictType, orders=()):
    # Issued movement can still free its prefix. Let the ordinary conflict
    # solver handle that prediction until the robots reach their holds.
    edges = [(a, i, b, j) for a, i, b, j in (*locked_steps(engine), *orders)
             if not engine.rms_replan_start_indices.get(a, 0)]
    for edge in edges:
        cycle = blocked_chain(edges, *edge)
        if cycle:
            low, i, high, j = edge
            node = engine.timelines[low].path[i]
            return ConflictDetail(ConflictType.NODE_CROSSING, list(cycle), engine.map_data['node_names'][node],
                                  1, dict(node_index=node, deadlock=cycle,
                                          conflict_start=engine.timelines[low].start_time), 'STATION_DEADLOCK')


def isolates_approach(graph, endpoint, approach, closing, parked):
    """Would parking remove the last directed connection to the approach?"""
    if endpoint in closing or endpoint in parked or approach in closing:
        return False
    # Continue through the gated nodes only if there was no open bypass.
    # No future business leg is constructed or searched.
    agenda, gates, seen = [endpoint], [], set(parked)
    for through_gate in (False, True):
        while agenda:
            node = agenda.pop()
            if node == approach:
                return through_gate
            if node in seen:
                continue
            seen.add(node)
            for nxt, _ in graph.get_neighbors(node):
                if nxt not in seen and (nxt == approach or nxt not in graph.no_transit):
                    (gates if not through_gate and nxt in closing else agenda).append(nxt)
        agenda = gates
    return False


def protect_work_exit(planner, states, boundaries, dwell):
    """Do not shorten a terminal yield into the last open passage during work."""
    from planning.occupancy import UNKNOWN_BUSINESS_STOP_WAIT

    engine = planner.timeline_engine
    md = engine.map_data
    ctx = md['rms_context']
    names = md['node_names']
    robots = ctx['robot_name_by_agv_id']
    roles = ctx.get('business_roles', {})

    def kind(aid, tl):
        role = roles.get(robots[aid], {})
        if role.get('end') == names[tl.path[-1]]:
            return role.get('role')

    engine.work_exits = {}
    work = [(tl.path[-1], tl.arrival_times[-1])
            for aid, tl in engine.timelines.items()
            if kind(aid, tl) == 'intermediate' and len(tl.path) > 1]
    # A completed leg can disappear from agents before the next request.
    # Its work station is still occupied. Test connectivity *from* that
    # station without inventing a destination or unlocking the station.
    parked = set()
    for point, robot in ctx.get('parked_locks', {}).items():
        nodes = md['node_ids_by_name'].get(point, ())
        parked.update(nodes)
        role = roles.get(robot, {})
        if role.get('role') == 'intermediate' and role.get('end') == point:
            work.extend((node, None) for node in nodes)
    if not work:
        return
    for owner, state in states.items():
        tl = engine.timelines[owner]
        i = boundaries.get(owner, 0)
        goal, hold = tl.path[-1], tl.path[i]
        if (i >= len(tl.path) - 1 or kind(owner, tl) != 'final'
                or not planner._can_actively_yield(owner)
                # A different robot's rolling lock can clear before work is
                # finished. Only this owner's issued entry is irreversible.
                or ctx['locked_stations'].get(names[goal]) == robots[owner]
                or ctx['locked_stations'].get(names[hold]) != robots[owner]
                or planner.node_to_control_region.get(hold)
                or (planner.station_rules and hold in planner.station_rules.no_yield)):
            continue
        start = tl.leave_times[i]
        if any(planner.resources.contains(other.path[boundaries.get(aid, 0):], hold)
               for aid, other in engine.timelines.items() if aid != owner):
            continue
        closing = planner.resources.expand([goal])
        release = -float('inf')
        for endpoint, arrival in work:
            until = (tl.start_time if arrival is None else arrival) + UNKNOWN_BUSINESS_STOP_WAIT
            if not isfinite(until) or until <= release:
                continue
            occupied = parked if arrival is not None else parked - planner.resources.expand([endpoint])
            if isolates_approach(planner.planner, endpoint, hold, closing, occupied):
                release = until
        if isfinite(release):
            engine.work_exits[owner] = i, release
        if release > start:
            delay = planner.generate_wait_plan(state, 'low', hold, start, release,
                'terminal: maintain exit through a pending work stop',
                action_occurrence=planner._occurrence_at_index(tl.path, i))
            engine.apply_replan_results([delay], default_node_stay_time=dwell)


def sequence_final_approaches(planner, states, boundaries, dwell):
    """Prefer the earlier accepted job at an uncommitted merge to one final station.

    Once a vehicle has taken the shared approach, do not force an overtake.
    Never assume a later assignment will make a parked robot move.
    """
    engine = planner.timeline_engine
    ctx = engine.map_data['rms_context']
    roles = ctx.get('business_roles', {})
    robots = ctx['robot_name_by_agv_id']
    names = engine.map_data['node_names']
    groups = {}
    for aid, state in states.items():
        tl = engine.timelines[aid]
        role = roles.get(robots[aid], {})
        if (len(tl.path) > 1 and role.get('role') == 'final' and role.get('since')
                and role.get('end') == names[tl.path[-1]]
                and role['end'] not in ctx['locked_stations']):
            groups.setdefault((tl.path[-1], state.task_priority), []).append((role['since'], aid))
    for arrivals in groups.values():
        arrivals.sort()
        for (first, leader), (second, follower) in zip(arrivals, arrivals[1:]):
            if first == second or not planner._can_actively_yield(follower):
                continue
            # Don't reset an accepted queue's position when a new job joins.
            queued = ctx.get('nav_task_queue_map', {})
            joining = queued.get(robots[leader]) and not queued.get(robots[follower])
            if not joining and roles[robots[leader]]['assigned'] <= roles[robots[follower]]['assigned']:
                continue
            high, low = engine.timelines[leader], engine.timelines[follower]
            i, j = len(high.path)-1, len(low.path)-1
            while i and j and high.path[i-1] == low.path[j-1]:
                i -= 1
                j -= 1
            if i <= boundaries.get(leader, 0) or j <= boundaries.get(follower, 0):
                continue
            # Enforce order before entry, without booking an entire future job.
            if low.arrival_times[-1] >= high.arrival_times[-1]:
                continue
            protected = planner.resources.expand(
                n for k, tl in engine.timelines.items() if k != follower for n in tl.path)
            hold = next((h for h in range(j-1, boundaries.get(follower, 0)-1, -1)
                         if low.path[h] not in protected and not planner.node_to_control_region.get(low.path[h])
                         and (not planner.station_rules or low.path[h] not in planner.station_rules.no_yield)), None)
            if hold is None:
                continue
            if blocked_chain([*locked_steps(engine), *pending_orders(planner, low.start_time)],
                             follower, hold, leader, i):
                continue
            release = high.unlock_times[i] + planner.safety_interval
            depart = low.leave_times[hold]
            if release <= depart or not isfinite(release):
                continue
            delay = planner.generate_wait_plan(states[follower], 'low', low.path[hold], depart, release,
                'terminal: earlier accepted assignment clears the merge first',
                action_occurrence=planner._occurrence_at_index(low.path, hold))
            engine.apply_replan_results([delay], default_node_stay_time=dwell)
            remember(engine, leader, follower, hold, i)


def turnout_approaches(planner, states, cycle):
    """Make room for a cycle member when the siding is booked by its follower.

    The follower's own next hop is physically held by the yielding car. It
    cannot take the reserved siding until that car has left the junction.
    Both participants must have an adjustable approach at their current hold.
    """
    engine = planner.timeline_engine
    ctx = engine.map_data['rms_context']
    names = engine.map_data['node_names']
    for follower, i, owner, j in locked_steps(engine):
        if (owner not in cycle or follower in cycle or follower not in states
                or owner not in states or i or j or not planner._can_actively_yield(follower)
                or not planner._can_actively_yield(owner)):
            continue
        wait = engine.timelines[follower]
        if len(wait.path) < 3:
            continue
        start, junction, side = wait.path[:3]
        if (ctx['locked_stations'].get(names[start]) != ctx['robot_name_by_agv_id'][follower]
                or names[side] in ctx['locked_stations'] or side == start
                or side in planner.forbidden_nodes or planner.node_to_control_region.get(side)
                or not planner._edge_enabled(side, junction)
                or not any(n == side for n, _ in planner._get_action_neighbors(junction))):
            continue
        other = cycle[cycle.index(owner) - 1]
        passing = engine.timelines[other]
        if side in passing.path or junction not in passing.path:
            continue
        yield follower, owner, other, junction, side


def clear_turnout_approach(planner, states, cycle):
    engine = planner.timeline_engine
    for follower, owner, other, junction, side in turnout_approaches(planner, states, cycle):
        wait, passing = engine.timelines[follower], engine.timelines[other]
        start = wait.path[0]
        speed = engine.timelines[owner].speed
        travel = engine.move_time(junction, side, speed) + engine.move_time(side, junction, speed)
        clear = passing.unlock_times[passing.path.index(junction)] + travel + planner.safety_interval
        if not isfinite(clear) or clear <= wait.leave_times[0] + 1e-6:
            continue
        return planner.generate_wait_plan(
            states[follower], 'low', start, wait.leave_times[0], clear,
            'station deadlock: hold the blocked approach until the siding clears',
            action_occurrence=planner._occurrence_at_index(wait.path, 0))


def blocked_chain(edges, first, hold, other, gate):
    """Can 'other' release gate without 'first' leaving hold? Track visits, not just IDs."""
    by_robot = {}
    for low, i, high, j in edges:
        by_robot.setdefault(low, []).append((i, high, j))
    pending = [(other, gate)]
    parent = {(other, gate): None}
    while pending:
        node, visit = pending.pop()
        for i, a, j in by_robot.get(node, ()):
            if i > visit:
                continue
            if a == first and hold <= j:
                chain = []
                step = (node, visit)
                while step is not None:
                    chain.append(step[0])
                    step = parent[step]
                return (first, *reversed(chain))
            if (a, j) not in parent:
                parent[a, j] = (node, visit)
                pending.append((a, j))
    return ()


def precedes(planner, first, other, hold, gate, at):
    return bool(blocked_chain(pending_orders(planner, at), first, hold, other, gate))


def wait_deadlock(planner, results):
    wait = next((r for r in results if r.strategy in ('wait', 'reroute') and r.status == 'success'
                 and r.wait_time and r.wait_time > 0 and r.wait_node is not None), None)
    if wait is None:
        return ()
    engine = planner.timeline_engine
    low = wait.agv_id
    others = set(wait.source_conflict_agv_ids) - {low}
    if len(others) != 1:
        return ()
    high = others.pop()
    follow, lead = engine.timelines[low], engine.timelines[high]
    visits = engine._build_occ_list(follow.path)
    action = (wait.action_node, wait.action_occurrence)
    if action not in visits:
        return ()
    hold = visits.index(action)
    gate = release_visit(planner, wait, lead, wait.new_path[hold+1:])
    if gate is None or gate == len(lead.path)-1:
        return ()
    # The new delay may let another vehicle clear a later gate before this car reserves it.
    delay = max(0., wait.wait_end_time - follow.leave_times[hold])
    edges = [*pending_orders(planner, follow.arrival_times[hold], (low, hold, delay)), *locked_steps(engine)]
    return blocked_chain(edges, low, hold, high, gate)


def same_direction(conflict):
    return (conflict.type.name == 'NODE_SAME_DIRECTION' or
            (conflict.type.name == 'EDGE_OCCUPY' and conflict.time_info.get('same_direction', True)))


def _waiting_merge(planner, conflict, a, b):
    """Keep an older queue at a merge from being repeatedly overtaken.

    Only compare different approaches before either has entered the lane.
    Fixed steps, safety orders and the physical leader retain priority.
    """
    engine = planner.timeline_engine
    if not planner.stops or not same_direction(conflict):
        return None
    i = planner._extract_conflict_path_index(conflict, a)
    j = planner._extract_conflict_path_index(conflict, b)
    left, right = engine.timelines[a].path, engine.timelines[b].path
    if (i is None or j is None or i >= len(left) or j >= len(right)
            or left[i] != right[j] or left[-1] == right[-1]):
        return None
    while i and j and left[i-1] == right[j-1]:
        i, j = i-1, j-1
    bounds = engine.rms_replan_start_indices
    if (i <= bounds.get(a, 0) or j <= bounds.get(b, 0) or
            i == len(left)-1 or j == len(right)-1 or min(i, j) != 1):
        return None
    name = engine.map_data['node_names'][left[i]]
    context = engine.map_data['rms_context']
    owner = context['locked_stations'].get(name)
    if owner and context['agv_id_by_robot_name'].get(owner) in (a, b):
        return None
    from planning.alternatives import LONG_WAIT
    ready = []
    for aid, k in ((a, i), (b, j)):
        if k == 1 and (observed := waits.ongoing(planner.stops, engine, aid)):
            stop, now = observed
            # The horizon is the remaining *accepted* queue, not each
            # speculative extension made in the current solver iteration.
            profile = engine.rms_execution_profiles.get(aid, {})
            remaining = profile.get('waits', {}).get(0, 0.) - profile.get('fixed_waits', {}).get(0, 0.)
            queued = min(max(0., remaining), max(0., (stop.forecast or now) - now))
            if now > stop.first and now - stop.first + queued >= LONG_WAIT:
                ready.append((stop.first, aid))
    if not ready or (len(ready) == 2 and ready[0][0] == ready[1][0]):
        return None
    return min(ready)[1]


def passage_leader(planner, conflict, states):
    a, b = conflict.agv_ids
    if states[a].task_priority != states[b].task_priority:
        return None
    at = conflict.time_info['conflict_start']
    engine = planner.timeline_engine
    node = conflict.time_info.get('node_index')
    path_a, path_b = engine.timelines[a].path, engine.timelines[b].path
    if node is not None and path_a[-1] == path_b[-1] and (node == path_a[-1] or same_direction(conflict)):
        context = engine.map_data['rms_context']
        roles = context.get('business_roles', {})
        robots = context['robot_name_by_agv_id']
        ra, rb = (roles.get(robots[k], {}).get('role') for k in (a, b))
        if {ra, rb} == {'intermediate', 'final'}:
            leader = a if ra == 'intermediate' else b
            if node == path_a[-1]:
                return leader
            # Set the order at the merge, while both approaches are still adjustable.
            i = planner._extract_conflict_path_index(conflict, a)
            j = planner._extract_conflict_path_index(conflict, b)
            boundary = engine.rms_replan_start_indices
            # The first overlapping lock window can occur downstream of the merge.
            while i and j and path_a[i-1] == path_b[j-1]:
                i, j = i-1, j-1
            if (i is not None and j is not None and i > boundary.get(a, 0) and j > boundary.get(b, 0)
                    and path_a[i-1] != path_b[j-1] and path_a[i:] == path_b[j:]):
                return leader
    choices = []
    for first, other in ((a, b), (b, a)):
        gate = planner._extract_conflict_path_index(conflict, other)
        state = engine.locate_agv_at_time(first, at)
        hold = state.path_index + int(state.current_position_type == 'edge')
        if same_direction(conflict) and gate is not None:
            yielding = engine.locate_agv_at_time(other, at)
            action = yielding.path_index + int(yielding.current_position_type == 'edge')
            if max(action, engine.rms_replan_start_indices.get(other, 0)) >= gate:
                continue
        if gate is not None and precedes(planner, first, other, hold, gate, at):
            choices.append(first)
    if choices:
        return choices[0] if len(choices) == 1 else None
    return _waiting_merge(planner, conflict, a, b)


class PassageSession:
    def __init__(self):
        self.active = {}
        self.stops = {}
        self.retreats = {}
        self._lock = RLock()

    def snapshot(self, context):
        with self._lock:
            plan = PassagePlan()
            plan.active = deepcopy(self.active)
            plan.stops = self.stops.copy()
            plan.retreats = self.retreats.copy()
            plan.locks = context.get('locked_stations', {})
            return plan

    def accept(self, engine, wire, task_id):
        if not wire or engine is None:
            return
        context = engine.map_data['rms_context']
        names = engine.map_data['node_names']
        robots = context['robot_name_by_agv_id']
        queues = {r['robotName']: r['pathPlanning'] for r in wire}
        with self._lock:
            waits.commit(self.stops, engine, queues, task_id)
            for key in list(self.active):
                a, b, h, g = key
                if b in queues or (a in queues and not any(x['endPoint'] == g for x in queues[a])
                                   and context['locked_stations'].get(g) != a):
                    del self.active[key]
            for a, b, i, j in live(engine):
                high, low = engine.timelines[a], engine.timelines[b]
                h, g = names[low.path[i]], names[high.path[j]]
                if robots[b] not in queues or not low.arrival_times[i] < high.unlock_times[j] <= low.leave_times[i]+0.001:
                    continue
                if h != names[low.path[engine.rms_replan_start_indices.get(b, 0)]] and not any(
                        k == b and len(prefix) == i+1 for k, prefix, _ in engine.maneuvers):
                    continue
                if not any(s['startPoint'] == s['endPoint'] == h for s in queues[robots[b]]):
                    continue
                key = robots[a], robots[b], h, g
                self.active[key] = dict(goals=(names[high.path[-1]], names[low.path[-1]]),
                                        later=high.path[j+1:].count(high.path[j]), seen=False, released=False)
            for robot in queues:
                aid = context['agv_id_by_robot_name'].get(robot)
                if aid not in engine.timelines:
                    continue
                path = engine.timelines[aid].path
                route = tuple(names[n] for n in path)
                legs = []
                for old, stop, origin in self.retreats.get(robot, ()):
                    pos = len(old) - len(route)
                    if 0 <= pos < stop and old[pos:] == route:
                        legs.append((route, stop-pos, origin-pos))
                for low, prefix, origin in engine.maneuvers:
                    if low == aid and tuple(path[:len(prefix)]) == prefix:
                        legs.append((route, len(prefix)-1, origin))
                self.retreats[robot] = tuple(sorted(set(legs), key=lambda leg: -leg[1]))

    def observe(self, data, now, map_data):
        goals = {r['robotName']: r['endPoint'] for r in data['agents']}
        with self._lock:
            self.stops = waits.observed_stops(self.stops, data, now, map_data['rms_context'])
            for key, rec in list(self.active.items()):
                a, b, h, g = key
                if any(n in goals and goals[n] != goal for n, goal in zip((a, b), rec['goals'])):
                    del self.active[key]
                    continue
                running = data['runningTaskMap'].get(a, [])
                queue = data['navTaskQueueMap'].get(a, [])
                left = sum(s['endPoint'] == g and s['startPoint'] != g for s in running + queue)
                if left == rec['later']:
                    status = data.get('taskStatusMap', {}).get(a, {}).get('task_status_package', {})
                    if status.get('source_name') == g or rec.get('approaching') or any(s['startPoint'] == g for s in running):
                        rec['seen'] = True
                    if rec['seen'] and data['lockedStations'].get(g) != a:
                        rec['released'] = True
                elif left > rec['later']:
                    rec['approaching'] = sum(s['endPoint'] == g and s['startPoint'] != g for s in running) >= left-rec['later']
            plan = self.snapshot(map_data['rms_context'])
            plan.data, plan.now = data, now
            return plan


class PassagePlan:
    def dependencies(self, ids, robot_map):
        selected = {robot_map[i] for i in ids}
        return {
            (high, low, gate)
            for (high, low, _, gate), rel in self.active.items()
            if low in selected and high not in selected and not rel['released']
        }

    def triggers(self, ri, timeline, ConflictDetail, ConflictType, remaining, renewal):
        if timeline is None:
            return
        names = ri.map_data['node_names']
        robots = ri.map_data['rms_context']['robot_name_by_agv_id']
        waiting = (edge for edge in self.applicable(timeline, timeline.timelines, timeline.rms_replan_start_indices)
                   if edge[3] >= timeline.rms_replan_start_indices.get(edge[2], 0)
                   and remaining(self.data, robots[edge[0]], names[timeline.timelines[edge[0]].path[edge[1]]]) > 0)
        deadlock = station_deadlock(timeline, ConflictDetail, ConflictType, waiting)
        if deadlock:
            yield deadlock
        ids = ri.map_data['rms_context']['agv_id_by_robot_name']
        for (a, b, h, g), rec in self.active.items():
            if b not in ids or self.locks.get(h) != b:
                continue
            left = remaining(self.data, b, h)
            if rec['released']:
                if left <= 0:
                    continue
                reason = 'PASSAGE_RELEASED'
            else:
                follower = timeline.timelines.get(ids[b])
                idx = timeline.rms_replan_start_indices.get(ids[b], 0)
                if not follower or ri.map_data['node_names'][follower.path[idx]] != h or left > renewal:
                    continue
                reason = 'PASSAGE_RENEWAL'
            point = ri.map_data['node_ids_by_name'][h][0]
            yield ConflictDetail(ConflictType.NODE_CROSSING, [ids[b]], h, 1,
                                 dict(node_index=point, conflict_start=self.now), reason)

    def applicable(self, engine, states, boundaries):
        ids = engine.map_data['rms_context']['agv_id_by_robot_name']
        names = engine.map_data['node_names']
        for (a, b, h, g), rel in self.active.items():
            high, low = ids.get(a), ids.get(b)
            if rel['released'] or high not in engine.timelines or low not in states:
                continue
            lead, follow = engine.timelines[high], engine.timelines[low]
            if (names[lead.path[-1]], names[follow.path[-1]]) != rel['goals']:
                continue
            i = boundaries.get(low, 0)
            gates = [k for k, n in enumerate(lead.path) if names[n] == g]
            if len(gates) <= rel['later'] or names[follow.path[i]] != h or self.locks.get(h) != b:
                continue
            j = gates[-1-rel['later']]
            gate = lead.path[j]
            if gate not in follow.path[i+1:] or follow.path[i] in lead.path[:j+1] or j == len(lead.path)-1:
                continue
            yield low, i, high, j

    def prepare(self, planner, states, infos, boundaries, dwell, terminal, renewal):
        engine = planner.timeline_engine
        engine.orders, engine.maneuvers = {}, []
        locks = list(locked_steps(engine))
        names = engine.map_data['node_names']
        robots = engine.map_data['rms_context']['robot_name_by_agv_id']
        for low, i, high, j in self.applicable(engine, states, boundaries):
            lead, follow = engine.timelines[high], engine.timelines[low]
            leg = self.executing(robots[low], engine.rms_execution_profiles.get(low), names)
            if _can_pass_first(lead, j, follow, i, planner.safety_interval) and not (i and leg and leg[-1] == follow.path[i]):
                continue
            # A physical lock already enforces the lead's first visit. If a
            # blocked exit goes through the waiting position, retry with a
            # movable hold while preserving the lock and all issued work.
            ctx = engine.map_data['rms_context']
            if (ctx.get('reuse_routes') and not i and not j and not leg
                    and self.locks.get(names[lead.path[0]]) == robots[high]
                    and planner._can_actively_yield(low)
                    and any(owner == high and other != low and not start
                            and follow.path[0] in engine.timelines[other].path[2:]
                            for other, start, owner, _ in locks)):
                continue
            clear = lead.unlock_times[j]
            # RMS already withholds a step into a locked station. A longer
            # return from a turnout can start before the terminal is unlocked.
            # Keep a renewal window for confirmation, trimmed on real release.
            physical = waiting_for_unlock(engine, high, low, i, j)
            if physical:
                clear = max(clear, follow.start_time + renewal)
            until = clear + planner.safety_interval
            start = follow.leave_times[i]
            if ctx.get('reuse_routes') and start < until and not (physical or leg):
                # A retained queue can already yield en route. Protect the
                # accepted visit without duplicating that hold at the origin.
                point = lead.path[j]
                visit = follow.path.index(point, i + 1)
                first = min((w.start for w in follow.node_windows.get(point, ())
                             if w.path_index == visit), default=None)
                if first is not None and first >= until:
                    remember(engine, high, low, i, j)
                    continue
            if until > start and not blocked_chain([*pending_orders(planner, start), *locks], low, i, high, j):
                wait = planner.generate_wait_plan(states[low], 'low', follow.path[i], start, until,
                    'continue an accepted yield', action_occurrence=planner._occurrence_at_index(follow.path, i))
                engine.apply_replan_results([wait], default_node_stay_time=dwell)
                remember(engine, high, low, i, j)
        terminal(planner, states, infos, boundaries, dwell)
        sequence_final_approaches(planner, states, boundaries, dwell)
        protect_work_exit(planner, states, boundaries, dwell)

    def executing(self, robot, profile, names):
        if not profile or robot not in self.retreats:
            return ()
        path = profile['path']
        boundary = profile['boundary']
        for route, stop, origin in self.retreats[robot]:
            pos = len(route) - len(path)
            if 0 <= pos < stop and pos + boundary > origin and route[pos:] == tuple(names[n] for n in path):
                return path[boundary : max(boundary, stop - pos) + 1]
        return ()


def initial_route(state, map_data, task, planner, search):
    # Preserve only the issued rollback's outstanding leg, then resume ordinary A*.
    robot = task.get('rms_robot_name')
    leg = state.executing(robot, task.get('rms_execution_profile'), map_data['node_names'])
    if (
        len(leg) < 2
        or leg[0] != task['start']
        or not all(
            planner.is_edge_enabled(u, v) and planner.is_node_enabled_by_index(v) for u, v in zip(leg, leg[1:])
        )
    ):
        return search(map_data, task, planner)
    via = list(task.get('waypoints', []))
    for n in leg:
        if via and via[0] == n:
            via.pop(0)
    tail, cost, explored = search(map_data, dict(task, start=leg[-1], waypoints=via), planner)
    return (
        list(leg[:-1]) + list(tail),
        cost + sum(map_data['distance'][u, v] for u, v in zip(leg, leg[1:])),
        explored,
    )


def _other_station_locks(engine, robot):
    ctx = engine.map_data['rms_context']
    return engine.resources.expand(
        [
            i
            for station, owner in {**ctx.get('parked_locks', {}), **ctx['locked_stations']}.items()
            if owner != robot
            for i in engine.map_data['node_ids_by_name'].get(station, ())
        ]
    )


def direct_rollback_start(planner, state, action, leg, turnout, leader, release):
    """Skip an unissued out-and-back only when the original turnout is available earlier."""
    engine = planner.timeline_engine
    aid = state.agv_id
    start = action + 1 - len(leg)
    # Any still-unissued approach can turn directly into a free refuge.
    # A committed move, an intervening hold or a protected exit must survive.
    if start < engine.rms_replan_start_indices.get(aid, 0) or release is None:
        return None
    if state.path[start:action + 1] != leg[::-1]:
        return None
    route = engine.timelines[aid]
    if (any(i in (route.strategy_edge_indices or ()) for i in range(start, action))
            or any(route.leave_times[i] > route.arrival_times[i] + 1e-6
                   for i in range(start+1, action+1))
            or any((a == aid and gate > start) or (b == aid and hold > start)
                   for a, b, hold, gate in live(engine))):
        return None
    departure = route.leave_times[start]
    arrival = departure + engine.move_time(leg[-1], turnout, state.speed)
    clear = engine.timelines[leader].unlock_times[release]
    resume = max(arrival, clear + planner.safety_interval) + engine.move_time(turnout, leg[-1], state.speed)
    if not isfinite(resume) or not planner._node_free_for_yield(turnout, arrival, aid)[0]:
        return None
    if not planner._node_reservation_free_for_yield(turnout, departure, resume, aid)[0]:
        return None
    if not planner._control_region_free_for_yield(turnout, arrival, aid, departure, resume)[0]:
        return None
    return start


def bypass_visit(planner, s, priority, action_idx, NoPathError):
    # Neither a local turnout nor retreat is feasible. Replace only the unissued
    # conflict visit between its immediate neighbours and run the ordinary next round.
    action_node = s.path[action_idx]
    engine = planner.timeline_engine
    boundary = engine.rms_replan_start_indices.get(s.agv_id, 0)
    spec = planner.task_specs.get(s.agv_id, {})
    if (
        boundary < action_idx < len(s.path) - 1
        and action_node not in (spec.get('waypoints') or [])
        and s.path[action_idx - 1] != s.path[action_idx + 1]
    ):
        context = engine.map_data['rms_context']
        excluded = planner.resources.expand([action_node])
        excluded.update(_other_station_locks(engine, context['robot_name_by_agv_id'][s.agv_id]))
        try:
            part = planner._reroute_between_anchors_avoid_forbidden(
                s.path[action_idx - 1], s.path[action_idx + 1], excluded
            )
        except NoPathError:
            part = None
        if part and not excluded.intersection(part):
            return planner._mk_result(
                agv_id=s.agv_id,
                priority=priority,
                strategy="reroute",
                status="success",
                feasible=True,
                requested_strategy="reroute",
                new_path=s.path[: action_idx - 1] + list(part) + s.path[action_idx + 2 :],
                action_node=s.path[action_idx - 1],
                action_occurrence=planner._occurrence_at_index(s.path, action_idx - 1),
                reason="rollback unavailable: bypass the blocked visit",
            )
    return None


def bypass_to_goal(planner, s, priority, action_idx, NoPathError, *, break_cycle=False):
    # Keep all issued moves. Replan the remaining task, including its waypoints.
    engine = planner.timeline_engine
    boundary = engine.rms_replan_start_indices.get(s.agv_id, 0)
    spec = getattr(planner, 'task_specs', {}).get(s.agv_id)
    if not spec or not boundary <= action_idx < len(s.path) - 1:
        return None
    start = s.path[boundary]
    robot = engine.map_data['rms_context']['robot_name_by_agv_id'][s.agv_id]
    excluded = _other_station_locks(engine, robot)
    # When a complete lock cycle prevents all motion, only the first
    # dispatch has to be free now. A distant transit lock can be reached
    # after its holder has left. Keep parked and destination locks hard.
    transient = {}
    if break_cycle:
        names = engine.map_data['node_names']
        context = engine.map_data['rms_context']
        for aid, route in engine.timelines.items():
            if aid == s.agv_id:
                continue
            if planner.resources.key(route.path[-1]) != planner.resources.key(start):
                excluded.update(planner.resources.expand([route.path[-1]]))
            for i, n in enumerate(route.path[:-1]):
                if (n in excluded and n != route.path[-1]
                        and context['locked_stations'].get(names[n]) == context['robot_name_by_agv_id'][aid]
                        and names[n] not in context.get('parked_locks', {})):
                    transient.setdefault(n, route.unlock_times[i])
        excluded.difference_update(transient)
    if action_idx > boundary:
        excluded.update(planner.resources.expand([s.path[action_idx]]))
    if start in excluded or spec['goal'] in excluded or excluded.intersection(spec.get('waypoints') or []):
        return None
    search_map = dict(engine.map_data, node_enabled=engine.map_data['node_enabled'].copy())
    for node in excluded:
        search_map['node_enabled'].flat[node] = 0
    try:
        while True:
            part, _, _ = type(planner.planner)(search_map).find_path_for_task(dict(spec, start=start))
            encounters = transient.keys() & set(part)
            if not encounters:
                break
            trial = engine._build_single_timeline(s.agv_id, s.path[:boundary] + part, s.speed,
                                                   0., start_time=engine.timelines[s.agv_id].start_time)
            early = {n for n in encounters if part.index(n) <= engine.occupy_ahead
                     or transient[n] + planner.safety_interval > min(w.start for w in trial.node_windows[n])}
            if not early:
                break
            if early & excluded:
                return None
            excluded.update(early)
            for n in early:
                search_map['node_enabled'].flat[n] = 0
    except NoPathError:
        return None
    if not part or part == s.path[boundary:] or excluded.intersection(part):
        return None
    return planner._mk_result(
        agv_id=s.agv_id, priority=priority, strategy="reroute", status="success", feasible=True,
        requested_strategy="reroute", new_path=s.path[:boundary] + part,
        action_node=start, action_occurrence=planner._occurrence_at_index(s.path, boundary),
        reason="rollback unavailable: bypass the blocked visit",
    )


def issued_clearance(engine, participants):
    """Release estimates only for one-way visits before an issued boundary."""
    md = engine.map_data
    ctx = md['rms_context']
    names = md['node_names']
    released = {}
    for aid, route in engine.timelines.items():
        end = engine.rms_replan_start_indices.get(aid, 0)
        if not end or aid in participants:
            continue
        robot = ctx['robot_name_by_agv_id'][aid]
        for i, node in enumerate(route.path[:end]):
            name = names[node]
            if (ctx['locked_stations'].get(name) == robot
                    and name not in ctx.get('parked_locks', {})
                    and not engine.resources.contains(route.path[i+1:], node)
                    and isfinite(route.unlock_times[i])):
                released.update(dict.fromkeys(engine.resources.expand([node]), route.unlock_times[i]))
    return released


def _clear_first_leg(planner, states, owner, passer, boundary, hold, dwell):
    """Time an exit and the arriving vehicle's turnout before timing its return."""
    engine = planner.timeline_engine
    if passer not in states or not planner._can_actively_yield(passer):
        return
    owned, through = engine.timelines[owner], engine.timelines[passer]
    start = engine.rms_replan_start_indices.get(passer, 0)
    if planner.resources.key(through.path[start]) != planner.resources.key(owned.path[-1]):
        return
    # A vehicle leaving its station can only enter the approach after the
    # incoming vehicle clears it towards the turnout. Both use the same clock.
    approach = planner.resources.path(through.path[start+1:])
    release = max((owned.unlock_times[i] for i in range(boundary, hold)
                   if planner.resources.key(owned.path[i]) in approach), default=None)
    if release is None or not isfinite(release):
        return
    depart = through.leave_times[start]
    if depart < release + planner.safety_interval:
        point = through.path[start]
        wait = planner.generate_wait_plan(states[passer], 'high', point, depart,
            release + planner.safety_interval, 'terminal: allow incoming vehicle to clear the approach',
            action_occurrence=planner._occurrence_at_index(through.path, start))
        engine.apply_replan_results([wait], default_node_stay_time=dwell)


def plan_terminal_passage(replanner, states, infos, boundaries, node_stay_time, AStarPlanner, NoPathError, _sole_exit):
    """Allow through traffic before an unavoidable destination becomes occupied."""
    from heapq import heappop, heappush
    from itertools import permutations

    engine = replanner.timeline_engine
    moving = [aid for aid, tl in engine.timelines.items() if len(tl.path) > 1]
    context = engine.map_data.get('rms_context', {})
    names = engine.map_data['node_names']
    roles = context.get('business_roles', {})
    robots = context['robot_name_by_agv_id']
    engine.terminal_owners = {
        a for a in moving if a in states and replanner._can_actively_yield(a)
        and boundaries.get(a, 0) < len(engine.timelines[a].path) - 1
        # Treat a through route as pending until it clears the destination.
        # Only an explicitly intermediate endpoint has a later departure.
        and roles.get(robots[a], {}).get('role') != 'intermediate'
    }

    for owner, passer in permutations(moving, 2):
        if owner not in states:
            continue
        owned = engine.timelines[owner]
        through = engine.timelines[passer]
        boundary = boundaries.get(owner, 0)
        start = owned.path[boundary]
        goal = owned.path[-1]
        route = through.path[boundaries.get(passer, 0):]
        owner_name = context.get('robot_name_by_agv_id', {}).get(owner)
        locks = context.get('locked_stations', {})
        resources = replanner.resources
        # If the same endpoint is temporary for one task but final for
        # another, the parking vehicle must leave the approach available.
        # No future leg is inferred. Actual departure remains lock-driven.
        temporary_first = ((context.get('fresh_routes') or context.get('reuse_routes'))
                           and resources.key(route[-1]) == resources.key(goal)
                           and roles.get(owner_name, {}).get('role') == 'final'
                           and roles.get(robots[passer], {}).get('role') == 'intermediate')
        if ((not temporary_first and not resources.contains(route[:-1], goal)) or start == goal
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
                if isfinite(clear) and departure < clear + replanner.safety_interval:
                    wait = replanner.generate_wait_plan(states[owner], 'low', start, departure,
                        clear + replanner.safety_interval, 'terminal: defer reservation until sole exit clears',
                        action_occurrence=replanner._occurrence_at_index(owned.path, boundary))
                    engine.apply_replan_results([wait], default_node_stay_time=node_stay_time)
                    states[owner].path = list(engine.timelines[owner].path)
                    continue
        reciprocal = not temporary_first and resources.contains(owned.path[boundary:], route[-1])
        if passer in states and states[owner].task_priority != states[passer].task_priority:
            continue
        clear = max(
            through.unlock_times[i] for i,n in enumerate(through.path) if resources.key(n) == resources.key(goal))
        if (min(w.start for w in owned.node_windows[goal] if w.path_index == len(owned.path)-1) >= clear + replanner.safety_interval
                and not (reciprocal and any(a.start < b.end and b.start < a.end
                    for n in set(route).intersection(owned.path[boundary:])
                    for a in owned.node_windows[n] for b in through.node_windows[n]))):
            continue
        excluded = resources.expand([goal])
        # A bypass must not introduce another destination as a new bottleneck.
        for other, tl in engine.timelines.items():
            if other != passer and not resources.contains(route, tl.path[-1]):
                excluded.update(resources.expand([tl.path[-1]]))
        locked = _other_station_locks(engine, robots[passer])
        temporary = {}
        if reciprocal:
            # A moving robot can release a transit point, a parked one cannot.
            for n in locked:
                aid = context['agv_id_by_robot_name'].get(locks.get(names[n]))
                if aid in moving and names[n] not in context.get('parked_locks', {}):
                    holder = engine.timelines[aid]
                    if n in holder.path[:-1] and n != holder.path[-1]:
                        temporary[n] = holder.unlock_times[holder.path.index(n)]
        excluded.update(locked.difference(temporary))
        md = dict(engine.map_data, node_enabled=engine.map_data['node_enabled'].copy())
        for node in excluded:
            md['node_enabled'].flat[node] = 0
        bypass = None
        if not temporary_first and passer in states and replanner._can_actively_yield(passer):
            try:
                bypass, _, _ = AStarPlanner(md).find_path_for_task(dict(replanner.task_specs[passer], start=route[0]))
                if temporary and locked.intersection(bypass[:engine.occupy_ahead+1]):
                    for n in locked.intersection(bypass[:engine.occupy_ahead+1]):
                        md['node_enabled'].flat[n] = 0
                    bypass, _, _ = AStarPlanner(md).find_path_for_task(dict(replanner.task_specs[passer], start=route[0]))
                if temporary and locked.intersection(bypass):
                    trial = engine._build_single_timeline(passer, through.path[:boundaries.get(passer, 0)] + bypass,
                                                          through.speed, node_stay_time, start_time=through.start_time)
                    if any(bypass.index(n) <= engine.occupy_ahead or
                           temporary[n] + replanner.safety_interval > min(w.start for w in trial.node_windows[n])
                           for n in temporary.keys() & set(bypass)):
                        bypass = None
            except NoPathError:
                pass
        if bypass and not excluded.intersection(bypass):
            # Do not move a parking vehicle ahead of another robot's intermediate visit.
            if any(other != passer and resources.key(tl.path[-1]) == resources.key(route[-1])
                   and context.get('business_roles', {}).get(context['robot_name_by_agv_id'][other], {}).get('role') == 'intermediate'
                   for other, tl in engine.timelines.items()):
                continue
            reverse = set(zip(owned.path[boundary+1:], owned.path[boundary:]))
            if reverse.intersection(set(zip(bypass, bypass[1:])) - set(zip(route, route[1:]))):
                bypass = None
        if bypass and not excluded.intersection(bypass):
            path = through.path[:boundaries.get(passer, 0)] + bypass
            next(info for info in infos if info['id'] == passer)['path'] = path
            states[passer].path = path
            states[passer].original_path = path[:]
            engine.build_initial(infos, node_stay_time=node_stay_time, preserve_ledgers=True)
            continue
        if reciprocal:
            continue
        shared = resources.expand(n for aid, tl in engine.timelines.items() if aid != owner for n in tl.path)
        # Search reversible edges up to the first available off-route station.
        # Exclude other vehicles' locks and the through vehicle's committed path.
        protected = resources.expand([*through.path[:boundaries.get(passer, 0) + 1], goal])
        # Keep the ordinary unoccupied route first. A pair blocking
        # each other's exit can also wait for an issued third car to
        # clear a transit station. The dispatcher still owns every lock.
        releasing = {}
        if (not boundary and not boundaries.get(passer, 0)
                and locks.get(names[start]) == owner_name
                and locks.get(names[goal]) == robots[passer]
                and resources.key(route[0]) == resources.key(goal)
                and resources.contains(route[1:], start)
                and not replanner.node_to_control_region.get(start, 0)):
            releasing = issued_clearance(engine, {owner, passer})
        protected.update(_other_station_locks(engine, owner_name) - releasing.keys())
        queue = [((0., 0.), start)]
        parent = {start: None}
        costs = {start: (0., 0.)}
        while queue:
            cost, node = heappop(queue)
            if cost != costs[node]:
                continue
            rules = engine.map_data.get('station_rules')
            if (node not in shared and not replanner.node_to_control_region.get(node, 0)
                    and (not rules or node not in rules.no_yield)):
                break
            if node != start and node in replanner.planner.no_transit:
                continue
            for nxt, length in replanner.planner.get_neighbors(node):
                if (nxt in protected
                        or not replanner.planner.is_edge_enabled(nxt, node)
                        or replanner.node_to_control_region.get(nxt, 0)):
                    continue
                total = (max(cost[0], releasing.get(nxt, 0.)), cost[1] + length)
                if nxt not in costs or total < costs[nxt]:
                    costs[nxt] = total
                    parent[nxt] = node
                    heappush(queue, (total, nxt))
        else:
            node = None
        # Prefer an unshared waiting point. If none is reachable, a car
        # already holding its issued boundary may stay there, provided
        # the other visits are still adjustable and no cycle is created.
        reversal = boundary > 0 and node is not None and node != start
        turnout = []
        while node is not None and node != start:
            turnout.append(node)
            node = parent[node]
        outward = list(reversed(turnout))
        if node is None or (reversal and outward[0] == owned.path[boundary - 1]):
            can_stay = (boundary > 0 and locks.get(names[start]) == owner_name and start not in protected
                        and not replanner.node_to_control_region.get(start, 0)
                        and not resources.contains(through.path, start))
            if can_stay:
                orders = list(pending_orders(replanner, owned.arrival_times[boundary]))
                waiting = {low for low, i, high, j in orders if high == owner and j == boundary
                           and i == boundaries.get(low, 0)}
                can_stay = (all(a == owner or a in waiting or not resources.contains(t.path, start)
                                or (a in states and replanner._can_actively_yield(a)
                                    and not resources.contains(t.path[:boundaries.get(a, 0)+1], start))
                                for a, t in engine.timelines.items()) and
                            not blocked_chain([*orders, *locked_steps(engine)], owner, boundary, passer, len(through.path)-1))
            if can_stay and (node is None or waiting):
                outward = []
            elif node is None:
                continue
        hold_index = boundary + len(outward)
        if outward:
            # Return to the last station shared with the original approach.
            common = 0
            while (
                common < len(outward)
                and boundary + common + 1 < len(owned.path)
                and outward[common] == owned.path[boundary + common + 1]
            ):
                common += 1
            back = [start] + outward
            tail = owned.path[boundary + common + 1 :]
            retreat = list(reversed(back[common:-1]))
            if tail and retreat and any(n == tail[0] for n, _ in replanner.planner.get_neighbors(outward[-1])):
                retreat = []
            # A siding that forces a return through a neighbour's destination
            # cannot unlock a closed chain. Leave the through-bay for a vehicle
            # which can rejoin beyond its own starting lock.
            if start in retreat and any(other != owner and tl.path[-1] == start
                                        for other, tl in engine.timelines.items()):
                locks_ahead = list(locked_steps(engine))
                if any(edge[0] == owner and blocked_chain(locks_ahead, *edge) for edge in locks_ahead):
                    continue
            detour = owned.path[: boundary + 1] + outward + retreat + tail
            info = next(item for item in infos if item['id'] == owner)
            info['path'] = detour
            states[owner].path = detour
            engine.build_initial(infos, node_stay_time=node_stay_time, preserve_ledgers=True)
            release = costs[outward[-1]][0]
            if release:
                until = release + replanner.safety_interval
                depart = engine.timelines[owner].leave_times[boundary]
                if depart < until:
                    wait = replanner.generate_wait_plan(
                        states[owner], 'low', start, depart, until, 'terminal: wait for issued transit',
                        action_occurrence=replanner._occurrence_at_index(detour, boundary))
                    engine.apply_replan_results([wait], default_node_stay_time=node_stay_time)
            _clear_first_leg(replanner, states, owner, passer, boundary, hold_index, node_stay_time)
            owned = engine.timelines[owner]
            through = engine.timelines[passer]
        hold = owned.path[hold_index]
        returning = resources.path(owned.path[hold_index+1:])
        gate = max(i for i, n in enumerate(through.path) if resources.key(n) in returning)
        clear = through.unlock_times[gate]
        departure = owned.leave_times[hold_index]
        wait = replanner.generate_wait_plan(states[owner], 'low', hold, departure,
            max(departure, clear + replanner.safety_interval),
            'terminal occupancy: yield at available station before parking',
            action_occurrence=replanner._occurrence_at_index(owned.path, hold_index))
        engine.apply_replan_results([wait], default_node_stay_time=node_stay_time)
        states[owner].path = list(engine.timelines[owner].path)
        remember(engine, passer, owner, hold_index, gate)


def finish_encounter(planner, conflict, results):
    for wait in results:
        if wait.priority != 'low' or wait.status != 'success' or wait.strategy != 'wait' or wait.wait_node is None:
            continue
        ids = [i for i in conflict.agv_ids if i != wait.agv_id]
        if len(ids) != 1:
            continue
        lead = ids[0]
        high = planner.timeline_engine.timelines[lead]
        low = planner.timeline_engine.timelines[wait.agv_id]
        h = planner._extract_conflict_path_index(conflict, lead)
        l = planner._extract_conflict_path_index(conflict, wait.agv_id)
        if h is None or l is None:
            continue
        hp, lp = planner.resources.path(high.path), planner.resources.path(low.path)
        if conflict.type.name == 'EDGE_OCCUPY' and not conflict.time_info.get('same_direction', True):
            l += 1
        if h >= len(hp) or l >= len(lp) or hp[h] != lp[l]:
            continue
        begin, end = h, h
        while begin > 0 and l + h - begin + 1 < len(lp) and hp[begin - 1] == lp[l + h - begin + 1]:
            begin -= 1
        while end + 1 < len(hp) and l + h - end > 0 and hp[end + 1] == lp[l + h - end - 1]:
            end += 1
        if end == begin:
            continue
        hold = planner.resources.key(wait.wait_node)
        if hold in hp[begin : end + 1]:
            continue  # A car already inside the corridor uses the original conflict strategy.
        release = max((w.end for w in high.node_windows[high.path[end]] if w.path_index == end), default=None)
        if release is None or not isfinite(release):
            continue
        target = release + planner.safety_interval
        if target + 1e-6 < wait.wait_end_time:
            continue  # Keep a later original action/return constraint.
        wait.passage_indices = (begin, end)
        wait.wait_end_time = target
        wait.wait_time = target - wait.wait_start_time
        wait.resume_action_time = target


