"""Resolve wait cycles using confirmed station and resource locks."""
from dataclasses import dataclass


@dataclass(frozen=True)
class YieldManeuver:
    # Keep stable wire names. Node indices can change when pathList is reordered.
    passer: str
    tasks: tuple
    outward: tuple
    approach: frozenset
    beyond: frozenset
    clearance: frozenset
    members: tuple


def _wait_groups(blockers):
    """Find mutually reachable waiters; a vehicle waiting behind a ring is outside it."""
    reverse = {n: set() for n in blockers}
    for name, owners in blockers.items():
        for owner in owners:
            if owner in reverse:
                reverse[owner].add(name)

    def reachable(start, links, remaining):
        seen = {start}
        pending = [start]
        while pending:
            for nxt in links[pending.pop()]:
                if nxt in remaining and nxt not in seen:
                    seen.add(nxt)
                    pending.append(nxt)
        return seen

    remaining = set(blockers)
    for name in blockers:
        if name in remaining:
            group = reachable(name, blockers, remaining) & reachable(name, reverse, remaining)
            remaining.difference_update(group)
            if len(group) > 1:
                yield [n for n in blockers if n in group]


def mutual_yield_actions(records, normal, order, base, tasks, routes, through, ready,
                         held, graph, claims, areas):
    names = graph["node_names"]
    ids = graph["node_id_by_name"]
    elevator = graph["rms_context"]["elevator_map"]
    signatures = {n: (t["rms_group_name"], names[t["goal"]]) for n, t in tasks.items()}
    actions = {}
    involved = set()

    def apply(yielder, record):
        passer = record.passer
        # A confirmed move beyond the last return junction (or shared region)
        # implies both entry AND release. An empty lock set proves neither.
        area_still_held = any(passer in holders and any(names[p] in record.clearance for p in nodes)
                              for nodes, holders in areas)
        if held[passer] and held[passer] <= record.beyond and not area_still_held:
            return False
        if yielder not in tasks or passer not in tasks:
            if yielder in tasks and signatures[yielder] == record.tasks[0] and base[yielder]:
                actions[yielder] = base[yielder], True
                return True
            return yielder not in tasks and passer in tasks and bool(held[yielder])
        if record.tasks != (signatures[yielder], signatures[passer]):
            return False
        start = tasks[yielder]["start"]
        here = names[start]
        if here not in record.outward:
            return False
        if not base[yielder]:
            # A new ban can temporarily remove the route to the goal. Keep
            # the passage obligation when that route becomes available again.
            return True
        if (len(held[passer]) == 1 and not held[passer].intersection(record.approach)
                and not area_still_held and not held[passer].intersection(record.clearance)
                and base[passer] and not any(names[p] in record.clearance for p in base[passer])):
            # New topology or a new business waypoint took the passer off
            # the entire crossing. Do not wait for a station it no longer uses.
            return False
        if held[yielder] == {record.outward[-1]}:
            actions[yielder] = base[yielder], True
            return True
        remaining = record.outward[record.outward.index(here):]
        if any(p not in ids for p in remaining):
            return False
        outward = [ids[p] for p in remaining]
        if any(not routes.is_node_enabled_by_index(p) for p in outward) or any(
                not routes.is_edge_enabled(a,b) or not routes.is_edge_enabled(b,a)
                for a,b in zip(outward, outward[1:])):
            return False
        # Clearing the main track requires an actual arrival in the refuge.
        if base[passer]:
            actions[passer] = base[passer], True
        if elevator.get(yielder, 0) or len(outward) == 1:
            actions[yielder] = base[yielder], True
        else:
            actions[yielder] = outward + outward[-2::-1] + base[yielder][1:], False
        return True

    for yielder, record in list(records.items()):
        if apply(yielder, record):
            involved.update(record.members)
        else:
            del records[yielder]

    # Use only actual owners, not tentative first-segment decisions. A
    # competition for an empty node, following, or a parked car is not a pair
    # of mutually blocked, adjustable vehicles.
    blockers = {}
    for name in order:
        path, waiting = normal[name]
        if not waiting or name not in ready or len(path)<2:
            continue
        owners = set(claims[path[1]])
        for nodes, holders in areas:
            if path[1] in nodes:
                owners.update(holders)
        if owners - {name}:
            blockers[name] = owners - {name}

    for group in _wait_groups(blockers):
        if involved.intersection(group):
            continue
        ring = len(group) > 2
        if not ring and any(through.get(n) for n in group):
            continue
        # Only choose a retreat that opens an actual next step. Other members
        # keep their ordinary plans; no permission is issued for the whole ring.
        options = ((y,p) for y in reversed(group) for p in group
                   if y in blockers[p] and (not ring or blockers[p] == {y}))
        for yielder, passer in options:
            if elevator.get(yielder, 0):
                continue
            passage = base[passer]
            corridor = set(passage)
            if ring:
                for n in group:
                    if n != yielder:
                        corridor.update(base[n])
            shared_route = corridor.copy()
            unavailable = {p for p,owners in claims.items() if owners - {yielder}}
            for nodes, holders in areas:
                if holders - {yielder}:
                    unavailable.update(nodes)
                if nodes.intersection(shared_route):
                    corridor.update(nodes)
            # Prefer a side station at the current node, then search farther
            # along reversible edges for a refuge. No route-specific stations.
            start = tasks[yielder]["start"]
            exits = [(cost + routes.get_edge_distance(n,start), n)
                     for n,cost in routes.get_neighbors(start)
                     if n not in corridor and n not in unavailable and routes.is_edge_enabled(n,start)]
            outward = [start,min(exits)[1]] if exits else routes.pullout(start,corridor,unavailable,set())
            if not outward or len(outward)<2:
                continue
            clearance = set(outward[:-1])
            for nodes, _ in areas:
                if nodes.intersection(outward[:-1]):
                    clearance.update(nodes)
            if ring:
                # A robot finishing on the return junction, or in its exclusive
                # area, would strand the yielder in the bay. Also check that its
                # remaining task is reachable around the other terminal holds.
                goals = {tasks[n]["goal"] for n in group if n != yielder}
                terminal = goals.copy()
                for nodes, _ in areas:
                    if nodes & goals:
                        terminal.update(nodes)
                if terminal.intersection(clearance) or not routes.route(tasks[yielder], terminal):
                    continue
            crossings = [i for i,p in enumerate(passage) if p in clearance]
            if not crossings:
                continue
            last = crossings[-1]
            beyond = set(passage[last+1:]) - set(passage[:last+1])
            if not beyond:
                continue
            record = YieldManeuver(
                passer=passer, tasks=(signatures[yielder], signatures[passer]),
                outward=tuple(names[p] for p in outward),
                approach=frozenset(names[p] for p in passage[:last+1]),
                beyond=frozenset(names[p] for p in beyond),
                clearance=frozenset(names[p] for p in clearance), members=tuple(group))
            if apply(yielder, record):
                records[yielder] = record
                involved.update(group)
                break
    return actions
