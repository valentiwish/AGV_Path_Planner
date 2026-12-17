"""Compare a long stop with earlier, conflict-free arrivals from the same visit."""
from collections import Counter, defaultdict
from copy import copy
from heapq import heappop, heappush
from math import inf
from passage_order import _can_pass_first, live, waiting_for_unlock
from planning.waits import ongoing

# Evaluation threshold used by the prior full-fleet detour study.
LONG_WAIT = 60.
EPS = 1e-6


def travel_costs(planner, goal, speed):
    """Reverse shortest travel on the current directed map, with dynamic masks."""
    distances, queue = {goal: 0.}, [(0., goal)]
    while queue:
        cost, node = heappop(queue)
        if cost != distances[node]:
            continue
        if node != goal and node in planner.no_transit:
            continue
        for prev in planner._reverse_static_neighbors[node]:
            if not planner.is_node_enabled_by_index(prev) or not planner.is_edge_enabled(prev, node):
                continue
            value = cost + planner.get_edge_distance(prev, node) / speed
            if value < distances.get(prev, inf):
                distances[prev] = value
                heappush(queue, (value, prev))
    return distances


def _resources(engine, vehicle, base):
    blocked = defaultdict(list)
    names = engine.map_data['node_names']
    robots = engine.map_data['rms_context']['robot_name_by_agv_id']
    station = engine.resources.key
    for other, route in engine.timelines.items():
        if other == vehicle:
            continue
        owner = robots[other]
        for n, windows in route.node_windows.items():
            blocked[station(n)].extend((w.start-base, w.end-base, owner, names[n]) for w in windows)
        for edge, windows in route.edge_windows.items():
            a, b = map(int, edge.split('-'))
            blocked[station(b), station(a)].extend(
                (w.start-base, w.end-base, owner, names[a]+'->'+names[b]) for w in windows)
    return blocked


def _departure(earliest, intervals):
    cause = None
    for left, right, witness in sorted(intervals):
        if left >= earliest:
            break
        if earliest < right:
            earliest, cause = right + EPS, witness
    return earliest, cause


def _search(engine, planner, vehicle, index, margin, log):
    """Bounded A* on simple tails. One optional hold before departure.

    A reservation [s,e) translated by delay d intersects [x,y) exactly
    when x-e < d < y-s. Recheck all earlier windows whenever d increases.
    This only generates proposals. Actual acceptance uses the full detector.
    """
    route = engine.timelines[vehicle]
    profile = engine.rms_execution_profiles[vehicle]
    source, goal = route.path[index], route.path[-1]
    if source == goal:
        # Reaching the destination before a scheduled evacuation does not
        # make the remaining out-and-back movement optional.
        log['reason'] = 'must vacate and return to destination'
        return
    base = route.arrival_times[index] + profile['fixed_waits'].get(index, 0.)
    deadline = route.arrival_times[-1] - base
    latest = route.leave_times[index] - base
    graph = engine.map_data
    names, station = graph['node_names'], engine.resources.key
    parked = graph['rms_context'].get('parked_locks', {})
    log.update(original_eta=round(deadline, 3), next=names[route.path[index+1]])
    exits = log['exits'] = {names[n]: 'disabled' for n, _ in planner._static_neighbors[source]}
    evidence = log['blocking_windows'] = {}
    def witness(first, window):
        if first not in evidence:
            x, y, owner, resource = window
            evidence[first] = (owner, resource, round(x, 3), round(y, 3))
    ahead = engine.occupy_ahead
    distance = travel_costs(planner, goal, route.speed) if names[goal] not in parked else {}
    if source not in distance:
        log['reason'] = 'held destination' if names[goal] in parked else 'unreachable'
        exits.update(dict.fromkeys(exits, log['reason']))
        log['owner'] = parked.get(names[goal])
        return
    # Search each directed approach with its actual reservation horizon.
    fixed = _resources(engine, vehicle, base)
    queue = [(distance[source], 0., 0., (source,), (), (), latest)]
    visited = set()
    while queue:
        estimate, elapsed, delay, path, releases, blocks, cap = heappop(queue)
        if estimate >= deadline - EPS:
            break
        key = path[-(ahead+1):]
        if key in visited:
            first = names[path[1]]
            if exits[first] == 'searching':
                exits[first] = 'same approach examined at earlier ETA'
            continue
        visited.add(key)
        a = path[-1]
        if a == goal:
            first = names[path[1]]
            exits[first] = 'candidate'
            yield list(path), delay
            exits[first] = 'rejected by full checks'
            continue
        if a != source and a in planner.no_transit:
            continue
        for b, length in planner.get_neighbors(a):
            first = names[b if len(path)==1 else path[1]]
            if b in path or b not in distance or names[b] in parked:
                if len(path)==1:
                    exits[first] = 'held by ' + str(parked[names[b]]) if names[b] in parked else 'unreachable'
                elif names[b] in parked:
                    log.setdefault('blocked_stations', {}).setdefault(first, {})[names[b]] = parked[names[b]]
                continue
            travel = length / route.speed
            end, release = elapsed + travel, elapsed + engine.unlock_fraction * travel
            if end + delay + distance[b] >= deadline - EPS:
                if len(path) == 1 or exits[first] == 'searching':
                    exits[first] = 'no earlier arrival'
                continue
            bound, extra = cap, []
            if a == source:
                if index and b == route.path[index-1]:
                    exits[first] = 'backtrack'
                    continue
                for w in fixed[station(a)]:
                    if w[1] > 0 and w[0] - margin - release < bound:
                        bound = w[0] - margin - release
                        witness(first, w)
            else:
                start = releases[-ahead-1] if len(releases)>ahead else 0.
                extra.extend((w[0]-release-margin, w[1]-start+margin, w) for w in fixed[station(a)])
            extra.extend((w[0]-end-margin, w[1]-elapsed+margin, w) for w in fixed[station(a),station(b)])
            if b == goal:
                start = releases[-ahead] if len(releases)>=ahead else 0.
                extra.extend((-inf, w[1]-start+margin, w) for w in fixed[station(b)])
            intervals = blocks + tuple(extra)
            departure = delay
            if any(x < delay < y for x, y, _ in extra):
                departure, cause = _departure(delay, intervals)
                if cause:
                    witness(first, cause)
            lb = departure + end + distance[b]
            if departure >= bound - EPS or lb >= deadline - EPS:
                if exits[first] not in ('candidate', 'rejected by full checks'):
                    exits[first] = 'reservation prevents earlier departure' if departure >= bound-EPS else 'no ETA gain after reservation'
                continue
            if len(path)==1:
                exits[first] = 'searching'
            heappush(queue, (lb, end, departure, path+(b,), releases[-ahead:]+(release,), intervals, bound))
    log['visited'] = len(visited)


def _replace(engine, vehicle, index, tail, delay, *, waits=None):
    """Share unchanged routes. Copy every mutable index written by update_agv_timeline."""
    alt = copy(engine)
    before = engine.timelines[vehicle]
    path = before.path[:index] + tail
    for name in ('timelines', 'timeline_versions', '_occurrence_cache', 'rms_execution_profiles',
                 'rollback_priority_registry', '_agv_extra_stay_acc_occ', '_agv_abs_leave_acc_occ',
                 '_agv_wait_start_acc_occ'):
        if hasattr(engine, name):
            setattr(alt, name, getattr(engine, name).copy())
    for kind, keys in (('node', set(path)), ('edge', {f'{u}-{v}' for u,v in zip(path,path[1:])})):
        for suffix in ('_occupy', '_occupy_chrono'):
            attr = kind + suffix
            table = getattr(engine, attr).copy()
            for key in keys.intersection(table):
                table[key] = table[key].copy()
            setattr(alt, attr, table)
    for ledger in (alt._agv_extra_stay_acc_occ, alt._agv_abs_leave_acc_occ, alt._agv_wait_start_acc_occ):
        ledger[vehicle] = {}
    getattr(alt,'rollback_priority_registry',{}).pop(vehicle, None)
    p = engine.rms_execution_profiles[vehicle]
    boundary = p['boundary']
    alt.rms_execution_profiles[vehicle] = dict(p, path=path, waits=dict(p['fixed_waits']),
        slots=dict(p['fixed_slots']), moves={n:v for n,v in p['moves'].items() if n<boundary})
    if waits is None:
        waits = {i: before.leave_times[i] - before.arrival_times[i] - p['fixed_waits'].get(i,0.)
                 for i in range(boundary, index)}
        waits[index] = delay
    waits = {i:w for i,w in waits.items() if w>EPS}
    alt._accumulate_wait_by_occurrence(vehicle, path, waits)
    alt.update_agv_timeline(vehicle, new_path=path, extra_stay_by_index=waits)
    return alt


def _review_passage(before, candidate, high, low, hold, gate):
    """Retire only a future visit eliminated by the new route.

    Orders refer to visits, not just node names. Never infer a physical
    unlock or match a different visit on a loop. The candidate still has
    to pass the complete reservation check before it can be committed.
    """
    route = before.timelines[high]
    point = route.path[gate]
    station = before.resources.key
    key = station(point)
    data = before.map_data
    ctx = data['rms_context']
    owner = ctx['robot_name_by_agv_id'][high]
    if gate <= before.rms_replan_start_indices.get(high, 0):
        return False
    if any(ctx['locked_stations'].get(data['node_names'][n]) == owner
           for n in route.path if station(n) == key):
        return False
    if any(station(n) == key for n in candidate.timelines[high].path):
        return False
    if candidate.orders is before.orders:
        candidate.orders = before.orders.copy()
    del candidate.orders[high, low, before.timelines[low].path[hold], point]
    return True


def _respects_yields(before, candidate, aid, margin, review=False):
    """Leaving earlier is allowed only if each outstanding dependency still holds."""
    path = candidate.timelines[aid]
    exit_hold = before.work_exits.get(aid)
    if exit_hold:
        index, until = exit_hold
        if path.leave_times[index] < until - EPS:
            return False
    for high, low, hold, gate in live(before):
        if aid not in (high, low):
            continue
        leader = before.timelines[high]
        point = leader.path[gate]
        if aid == high:
            if path.path[:gate+1] != leader.path[:gate+1]:
                if review and _review_passage(before, candidate, high, low, hold, gate):
                    continue
                return False
            if path.unlock_times[gate] > leader.unlock_times[gate] + EPS:
                return False
        elif waiting_for_unlock(before, high, low, hold, gate):
            # A predicted earlier arrival cannot consume the time reserved
            # for confirmation of the physical sliding unlock.
            previous = before.timelines[low]
            if (path.path[:hold+1] != previous.path[:hold+1] or
                    path.leave_times[hold] < previous.leave_times[hold] - EPS):
                return False
        if aid == low and point in path.path[hold+1:]:
            visit = path.path.index(point, hold+1)
            assigned = next((w for w in path.node_windows.get(point, ()) if w.path_index == visit), None)
            if not assigned:
                return False
            if (assigned.start + EPS < leader.unlock_times[gate] + margin and
                    not _can_pass_first(leader, gate, path, hold, margin)):
                return False
    return True


def _clear_junction(engine, aid, validate, margin):
    """Advance an already planned turnout without advancing its return.

    Renewing a wait before a turnout can indefinitely prevent the vehicle
    from clearing the very junction it agreed to vacate.
    """
    route = engine.timelines[aid]
    profile = engine.rms_execution_profiles[aid]
    i = profile['boundary']
    path = route.path
    if i+2 >= len(path) or path[i+2] != path[i] or route.leave_times[i+1] <= route.arrival_times[i+1]:
        return
    if not any(r['agv'] == aid for r in engine.map_data['rms_context'].get('deferred_resource_waits', ())):
        return
    waits = {k: route.leave_times[k]-route.arrival_times[k]-profile['fixed_waits'].get(k, 0.)
             for k in range(i, len(path)-1)}
    if waits[i] <= EPS or not any(eng.agv_id != aid and path[i] in eng.path for eng in engine.timelines.values()):
        return
    waits[i+1] += waits.pop(i)
    trial = _replace(engine, aid, i, path[i:], 0., waits=waits)
    new = trial.timelines[aid]
    if (new.leave_times[i] >= route.leave_times[i] - EPS or
            any(abs(x-y) > EPS for x,y in zip(new.leave_times[i+1:], route.leave_times[i+1:])) or
            not _respects_yields(engine, trial, aid, margin) or validate(trial, None)):
        return
    return trial


def _clear_occupied_approach(engine, planner, replanner, aid, validate, log):
    """A vehicle can leave a shared approach before its destination is released.

    Use the already verified through vehicle's reservations unchanged. Walk
    back along the shared approach only as far as a free, reversible turnout.
    """
    from passage_order import _other_station_locks, remember
    names = engine.map_data['node_names']
    ctx = engine.map_data['rms_context']
    robot = ctx['robot_name_by_agv_id'][aid]
    route = engine.timelines[aid]
    point = route.path[0]
    records = [r for r in ctx.get('deferred_resource_waits', ()) if r['agv'] == aid
               and r['node'] == names[point] and r.get('point') == names[route.path[-1]]]
    if not records or ctx['locked_stations'].get(names[point]) != robot:
        return
    locked = _other_station_locks(engine, robot)
    avoid = {n for path in engine.timelines.values() for n in path.path}
    avoid.update(n for n, region in replanner.node_to_control_region.items() if region)
    profile = engine.rms_execution_profiles[aid]
    depart = route.arrival_times[0] + profile['fixed_waits'].get(0, 0.)
    delay = route.leave_times[0] - depart
    for leader, other, hold, gate in live(engine):
        if leader != aid or gate != 0:
            continue
        through = engine.timelines[other]
        if point not in through.path[hold+1:-1]:
            continue
        crossing = through.path.index(point, hold+1)
        release = through.unlock_times[crossing] + replanner.safety_interval
        leg, arrival = [point], depart
        for index in range(crossing, hold, -1):
            node = leg[-1]
            side, reason = replanner.find_rollback_yield_neighbor(
                node, through.path, avoid, hold, arrival, route.speed, aid)
            if side is not None:
                reach = arrival + engine.move_time(node, side, route.speed)
                wait = max(delay, release - reach)
                path = leg + [side] + leg[::-1] + route.path[1:]
                extra = {i + 2*len(leg): route.leave_times[i] - route.arrival_times[i]
                         for i in range(1, len(route.path)-1)}
                extra[len(leg)] = wait
                trial = _replace(engine, aid, 0, path, 0., waits=extra)
                if _respects_yields(engine, trial, aid, replanner.safety_interval):
                    trial.orders = engine.orders.copy()
                    # The release of this first visit has moved forward. The
                    # returning visit must now wait for the through vehicle.
                    remember(trial, aid, other, hold, 0)
                    remember(trial, other, aid, len(leg), crossing)
                    trial.maneuvers = [*engine.maneuvers, (aid, tuple(leg + [side]), 0)]
                    conflicts = validate(trial, aid, (point, side))
                    if not conflicts:
                        for record in records:
                            record['node'] = names[side]
                        log.update(reason='clear occupied approach', through=ctx['robot_name_by_agv_id'][other],
                                   via=names[side], route=[names[n] for n in path], wait=round(wait, 3))
                        return trial
                    reason = [c.description for c in conflicts[:3]]
                else:
                    reason = 'outstanding yield'
            log['rejected'].append([names[node], reason])
            prev = through.path[index-1]
            if (prev in locked or prev in leg or prev in replanner.forbidden_nodes
                    or replanner.node_to_control_region.get(prev)
                    or not planner.is_node_enabled_by_index(prev)
                    or not planner.is_reachable(node, prev)
                    or not planner.is_edge_enabled(node, prev) or not planner.is_edge_enabled(prev, node)):
                break
            leg.append(prev)
            arrival += engine.move_time(node, prev, route.speed)


def _empty_retreat(engine, aid, start):
    """Find an unissued return whose wait has moved back from the bay to its origin."""
    route = engine.timelines[aid]
    path = route.path
    for vehicle, prefix, origin in engine.maneuvers:
        if vehicle != aid or origin != start or tuple(path[:len(prefix)]) != prefix:
            continue
        turn = len(prefix)-1
        end = 2*turn-start
        if (turn <= start or end >= len(path)-1 or path[start:turn] != path[end:turn:-1]
                or route.leave_times[end] <= route.arrival_times[end]+EPS):
            continue
        if all(route.leave_times[j] <= route.arrival_times[j]+EPS for j in range(start+1,end)):
            return end


def _retreat_releases(engine, aid, start, end, after, orders, margin):
    """Keep every release promised to a follower, without moving its wait."""
    before = engine.timelines[aid]
    revisions = []
    for high, low, hold, gate in orders:
        if low == aid and start < hold < end:
            # The yield may disappear only with the visit that required it.
            if engine.timelines[high].path[gate] in after.path[start+1:]:
                return None
        if high != aid or not start <= gate < end:
            continue
        node = before.path[gate]
        release = next((j for j in range(start,-1,-1) if after.path[j] == node), None)
        if release is None or (gate != start and node in after.path[start+1:]):
            return None
        limit = engine.timelines[low].leave_times[hold] - margin
        if after.unlock_times[release] > max(before.unlock_times[gate], limit) + EPS:
            return None
        revisions.append((high,low,hold,release))
    return revisions


def _prior_yield_superseded(engine, aid, index, orders, margin):
    """A reciprocal yield is obsolete only if this route can already clear first."""
    related = [(high, gate) for high, low, hold, gate in orders
               if low == aid and hold == index]
    route = engine.timelines[aid]
    for high, gate in related:
        leader = engine.timelines[high]
        if (waiting_for_unlock(engine, high, aid, index, gate)
                or not _can_pass_first(leader, gate, route, index, margin)
                or not any(a == aid and b == high and j > index
                           and leader.leave_times[h] > leader.arrival_times[h] + EPS
                           for a, b, h, j in orders)):
            return False
    return bool(related)


def _approach_to_bay(route, first, turn):
    """Match a retraced approach ending just before the booked waiting bay."""
    path = route.path
    for end in range(turn + 1, len(path) - 2):
        start = 2 * turn - end
        if start < first or path[start] != path[end]:
            break
        if any(route.leave_times[k] > route.arrival_times[k] + EPS for k in (start+1, end)):
            break
        if route.leave_times[end+1] > route.arrival_times[end+1] + EPS:
            if path[end] == path[end+2]:
                return start, end, end+1
            break


def _return_candidates(route, first, retreat):
    """Keep established bay and release rules ahead of general cycle removal."""
    path = route.path
    if retreat:
        yield first, retreat
    for i in range(first, len(path)-3):
        if path[i] == path[i+2]:
            yield i, None

    edges = list(zip(path[first:], path[first+1:]))
    counts = Counter(edges)
    if len(counts) == len(edges):
        return
    # A timed turn reserves a siding. Its symmetric approach and departure
    # must stay paired. Repeated visits to that very same bay can share
    # one continuous hold with its original entry and exit.
    reserved, bays = set(), {}
    for k in range(first+1, len(path)-1):
        if (path[k-1] != path[k+1] or
                route.leave_times[k] <= route.arrival_times[k]+EPS):
            continue
        left, right = k-1, k+1
        while left > first and right+1 < len(path) and path[left-1] == path[right+1]:
            left -= 1
            right += 1
        reserved.update(range(left, right))
        bays[k] = (path[k], path[k-1])
    visits = defaultdict(list)
    for k in range(first, len(path)-1):
        visits[path[k]].append(k)
    for i in range(first, len(path)-3):
        for end in visits[path[i]]:
            if end <= i+1 or (i == first and end == retreat):
                continue
            if not any(counts[edges[k-first]] > 1 for k in range(i, end)):
                continue
            if any(k in reserved for k in range(i, end)):
                turns = {bays[k] for k in range(i, end+1) if k in bays}
                if (not i or path[i-1] != path[end+1]
                        or turns != {(path[i], path[i-1])}):
                    continue
            yield i, end


def _trim_approach(engine, aid, first, validate, replanner, audit, deferred=()):
    """Compare a pending out-and-back with holding the same time on its approach."""
    from passage_order import remember
    route = engine.timelines[aid]
    path, arrive, leave = route.path, route.arrival_times, route.leave_times
    ctx, names = engine.map_data['rms_context'], engine.map_data['node_names']
    robot = ctx['robot_name_by_agv_id'][aid]
    profile = engine.rms_execution_profiles[aid]
    rules = replanner.station_rules
    if first + 3 >= len(path):
        return
    orders = list(live(engine, pending=True))
    # A single destination hold can either be moved to the occupied origin
    # or kept at its own later visit. Never drop the resource reservation.
    resource = None
    if deferred:
        if len(deferred) != 1 or deferred[0].get('point') != names[path[-1]]:
            return
        holds = [k for k, node in enumerate(path)
                 if names[node] == deferred[0]['node'] and leave[k] > arrive[k]+EPS]
        if len(holds) != 1:
            return
        resource = holds[0]
    at_lock = (first == profile['boundary'] and
               ctx['locked_stations'].get(names[path[first]]) == robot)
    retreat = _empty_retreat(engine, aid, first) if at_lock and not deferred else None
    # A sequence of returns can be redundant even when each individual
    # turnout originally had a purpose. Keep the final departure clock.
    for i, fold in _return_candidates(route, first, retreat):
        if fold and i == first and not at_lock:
            continue
        move, obsolete = None, None
        start, end = i, fold or i+2
        if resource is not None:
            if fold and (resource <= i or resource > end):
                move = path[resource], path[resource]
            elif fold:
                continue
            elif i == first and at_lock and resource == i+1:
                if any(aid in (high, low) for high, low, _, _ in orders):
                    continue
                # While the vehicle is approaching the held boundary, also
                # preserve any overlapping through route beyond this horizon.
                if i and any(engine.resources.windows_at(t.node_windows, path[i])
                             for other, t in engine.timelines.items() if other != aid):
                    continue
                move = path[resource], path[i]
            elif resource > i+2 and i == first and at_lock:
                move = path[resource], path[resource]
            else:
                continue
        # Revisit before retreat. The later waiting bay and all its release
        # times remain unchanged, including when the destination is blocked.
        if fold or resource == i+1:
            stop = end
        elif leave[i+1] > arrive[i+1]+EPS:
            # Once the first retreat edge is issued it cannot be recalled.
            # Compare the entire unissued return to the held boundary.
            start, end = first, i+2+(i-first)
            if (not at_lock or resource is not None or end >= len(path)-1
                    or path[start:i+1] != path[end:i+1:-1]
                    or not _prior_yield_superseded(engine, aid, i+1, orders, replanner.safety_interval)):
                continue
            obsolete, stop = i+1, end
        elif leave[i+2] > arrive[i+2]+EPS and path[i+1] == path[i+3]:
            stop = i+2
        elif approach := _approach_to_bay(route, first, i+1):
            start, end, stop = approach
            if resource is not None and start != i:
                continue
        elif (i == first and at_lock and i and path[i-1] == path[i+3] and
              any(low == aid and hold > i+2 and leave[hold] > arrive[hold]+EPS
                  for _, low, hold, _ in orders)):
            stop = i+2
        else:
            continue
        removed = end - start
        point = path[stop]
        if (replanner.node_to_control_region.get(point) or (rules and point in rules.no_yield)
                or ctx['locked_stations'].get(names[point]) not in (None, robot)):
            continue
        # For an ordinary return, only the last visit is interchangeable.
        # A complete, now empty retreat must also prove each earlier release.
        gate_on_return = (start == first and at_lock and end == stop
                          and any(high == aid and gate == end for high, _, _, gate in orders))
        if not fold and any((high == aid and start <= gate <= stop and not (gate_on_return and gate == end))
               or (low == aid and start < hold < stop and hold != obsolete and leave[hold] > arrive[hold]+EPS)
               for high, low, hold, gate in orders):
            continue
        stays = {j if j <= start else j-removed: leave[j] - arrive[j] - profile['fixed_waits'].get(j, 0.)
                 for j in range(profile['boundary'], len(path)-1) if not start < j <= end}
        stays[stop-removed] += leave[end] - leave[start]
        trial = _replace(engine, aid, start, path[end:], 0., waits=stays)
        after = trial.timelines[aid]
        releases = []
        if fold:
            releases = _retreat_releases(engine, aid, start, end, after, orders, replanner.safety_interval)
            if releases is None:
                continue
        before = leave[:stop-removed] + leave[stop:]
        if (len(before) != len(after.leave_times)
                or any(abs(x-y) > EPS for x,y in zip(before, after.leave_times))
                or (gate_on_return and abs(after.unlock_times[start]-route.unlock_times[end]) > EPS)
                or (validate(trial, aid, move) if move else validate(trial, aid))):
            continue
        if move and move[0] != move[1]:
            deferred[0]['node'] = names[point]
        trial.orders = engine.orders.copy()
        for order in releases:
            remember(trial, *order)
        for high, low, hold, gate in orders:
            if (low == aid and hold >= stop) or (high == aid and gate >= stop):
                remember(trial, high, low, hold-removed if low == aid else hold,
                         gate-removed if high == aid else gate)
        trial.maneuvers = list(engine.maneuvers)
        for vehicle, prefix, origin in engine.maneuvers:
            if vehicle == aid and len(prefix) > stop+1 and tuple(path[:len(prefix)]) == prefix:
                origin = origin-removed if origin >= end else min(start, origin)
                trial.maneuvers.append((aid, tuple(after.path[:len(prefix)-removed]), origin))
        if stop > removed:
            trial.maneuvers.append((aid, tuple(after.path[:stop-removed+1]), stop-removed-1))
        audit.append(dict(id=aid, point=names[point], via=names[path[i+1]],
                          reason='continuous hold instead of repeated approach'))
        return trial


def _consolidate_turns(engine, replanner, states, validate, passages, audit):
    ctx = engine.map_data['rms_context']
    deferred = defaultdict(list)
    for record in ctx.get('deferred_resource_waits', ()):
        deferred[record['agv']].append(record)
    # A later car may clear the only conflict that prevented an earlier
    # return from being folded. Every accepted trial removes at least two edges.
    previous = None
    while previous is not engine:
        previous = engine
        for aid, state in states.items():
            profile = engine.rms_execution_profiles.get(aid)
            route = engine.timelines[aid]
            if (not profile or profile.get('committed_ride') or aid in engine.work_exits
                    or route.node_stay_time or not replanner._can_actively_yield(aid)
                    or replanner.task_specs[aid].get('waypoints') or len(route.path) == len(set(route.path))):
                continue
            robot = ctx['robot_name_by_agv_id'][aid]
            executing = passages.executing(robot, profile, engine.map_data['node_names'])
            first = profile['boundary'] + max(0, len(executing)-1)
            held = deferred.get(aid)
            while trial := _trim_approach(engine, aid, first, validate, replanner, audit, held):
                state.path = list(trial.timelines[aid].path)
                engine = replanner.timeline_engine = trial
    return engine


def improve(engine, planner, replanner, states, validate, passages):
    """Compare an earlier departure or directed detour against the verified solution.

    Keep all other reservations fixed, require a real arrival gain and re-run the
    full conflict checks without any iteration gates. A long stop is a reason to
    look for a solution, never a reason to move.
    """
    audit, pending = [], []
    names = engine.map_data['node_names']
    for aid in states:
        profile = engine.rms_execution_profiles.get(aid)
        route = engine.timelines[aid]
        if (not profile or route.node_stay_time or not replanner._can_actively_yield(aid)
                or profile.get('committed_ride')):
            continue
        clear = _clear_junction(engine, aid, validate, replanner.safety_interval)
        if clear is not None:
            index = profile['boundary']
            engine = replanner.timeline_engine = clear
            gained = route.leave_times[index] - clear.timelines[aid].leave_times[index]
            audit.append(dict(id=aid, point=names[route.path[index]], reason='clear junction before turnout wait',
                              via=names[route.path[index+1]], advanced=round(gained, 3)))
            route = engine.timelines[aid]
        observed = ongoing(passages.stops, engine, aid)
        for i in range(profile['boundary'], len(route.path)-1):
            delay = route.leave_times[i]-route.arrival_times[i]-profile['fixed_waits'].get(i,0.)
            elapsed = observed[1] - observed[0].first if i == 0 and observed else 0.
            if delay > replanner.safety_interval and elapsed + delay >= LONG_WAIT:
                pending.append((-delay, aid, i, elapsed))
    changed = set()
    for negative, aid, index, elapsed in sorted(pending):
        if aid in changed:
            continue
        route = engine.timelines[aid]
        log = dict(id=aid, point=names[route.path[index]], before=round(-negative,3), elapsed=round(elapsed,3),
                   reason='no improvement', rejected=[])
        audit.append(log)
        robot = engine.map_data['rms_context']['robot_name_by_agv_id'][aid]
        executing = passages.executing(robot, engine.rms_execution_profiles[aid], names)
        if executing and index < engine.rms_replan_start_indices[aid] + len(executing)-1:
            log['reason'] = 'committed maneuver'
            continue
        margin = replanner.safety_interval
        for tail, wait in _search(engine, planner, aid, index, margin, log):
            remaining = iter((route.path[:index]+tail)[engine.rms_replan_start_indices.get(aid,0):])
            if not all(n in remaining for n in replanner.task_specs[aid].get('waypoints',())):
                log['rejected'].append('mandatory point')
                continue
            alt = _replace(engine, aid, index, tail, wait)
            after = alt.timelines[aid]
            gain = route.arrival_times[-1] - after.arrival_times[-1]
            if (gain <= margin or after.leave_times[index] >= route.leave_times[index]-EPS or
                    any(abs(a-b)>EPS for a,b in zip(route.arrival_times[:index+1]+route.leave_times[:index],
                                                      after.arrival_times[:index+1]+after.leave_times[:index]))):
                log['rejected'].append('prefix or arrival')
                continue
            if not _respects_yields(engine, alt, aid, margin, review=True):
                log['rejected'].append('outstanding yield')
                continue
            conflicts = validate(alt, aid)
            if conflicts:
                log['rejected'].append([c.description for c in conflicts[:3]])
                continue
            if after.path != route.path:
                # Once execution reaches the alternative branch, do not reset
                # it to a conflicting shortcut at the next snapshot.
                fork = next((i-1 for i,(x,y) in enumerate(zip(after.path, route.path)) if x != y), index)
                join = len(after.path)-1
                for j in range(1, min(len(route.path),len(after.path))):
                    if after.path[-j-1] != route.path[-j-1]:
                        break
                    join -= 1
                if join > fork:
                    alt.maneuvers = [*engine.maneuvers, (aid, tuple(after.path[:join+1]), fork)]
            engine = replanner.timeline_engine = alt
            states[aid].path = list(after.path)
            log.update(reason='accepted', after=round(wait,3), saved=round(gain,3), via=names[tail[1]],
                       eta=round(log['original_eta']-gain, 3))
            log['exits'][names[tail[1]]] = 'selected'
            changed.add(aid)
            break
        if index == 0 and log['reason'] == 'held destination':
            trial = _clear_occupied_approach(engine, planner, replanner, aid, validate, log)
            if trial is not None:
                engine = replanner.timeline_engine = trial
                states[aid].path = list(engine.timelines[aid].path)
                changed.add(aid)
        for via, reason in log.get('exits', {}).items():
            if reason == 'searching':
                log['exits'][via] = 'selected candidate reached first' if aid in changed else 'no lower ETA in search'
    from planning.scope import longest_dwell
    result = _consolidate_turns(engine, replanner, states, validate, passages, audit)
    if result is not engine:
        result.dwell_before_folding = longest_dwell(engine)
    return result, audit
