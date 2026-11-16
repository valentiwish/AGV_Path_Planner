"""Plan one optical station event; only the first segment is actionable."""
from collections import defaultdict
from heapq import heappop, heappush

from astar_module import AStarPlanner, NoPathError
from station_yield import mutual_yield_actions


class StationRoutes(AStarPlanner):
    """Reuse directed A* with a request-local mask for temporary obstructions."""

    def __init__(self, graph):
        super().__init__(graph)
        self.blocked = frozenset()

    def get_neighbors(self, node):
        return [(n, cost) for n, cost in super().get_neighbors(node) if n not in self.blocked]

    def route(self, task, blocked=()):
        self.blocked = frozenset(blocked)
        try:
            return self.find_path_for_task(task)[0]
        except NoPathError:
            return None
        finally:
            self.blocked = frozenset()

    def pullout(self, start, shared, unavailable, regions):
        """Reach a point off the through route by usable, reversible edges."""
        queue = [(0., start)]
        costs = {start: 0.}
        parent = {}
        while queue:
            cost, node = heappop(queue)
            if cost != costs[node]:
                continue
            if node not in shared and node not in regions:
                path = [node]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                return list(reversed(path))
            for nxt, length in self.get_neighbors(node):
                if nxt in unavailable or not self.is_edge_enabled(nxt, node):
                    continue
                if cost + length < costs.get(nxt, float("inf")):
                    costs[nxt] = cost + length
                    parent[nxt] = node
                    heappush(queue, (cost + length, nxt))
        return None


def plan_stations(internal, maneuvers=None):
    graph = internal.map_data
    ctx = graph["rms_context"]
    routes = StationRoutes(graph)
    ids = graph["node_id_by_name"]
    tasks = {t["rms_robot_name"]: t for t in internal.tasks_data}
    base = {}
    for name, task in tasks.items():
        path = routes.route(task)
        base[name] = path if path and all(routes.is_node_enabled_by_index(p) for p in path) else []

    # Members are kept for every area, including overlapping door/area locks.
    claims = defaultdict(set)
    held_stations = defaultdict(set)
    for station, owner in ctx["locked_stations"].items():
        held_stations[owner].add(station)
        if station in ids:
            claims[ids[station]].add(owner)
    areas = []
    region_nodes = set()
    for area in ctx["control_areas"]:
        nodes = {ids[p] for p in area["areaContainPoints"] if p in ids}
        holders = {area["robotId"]} if area["occupiedStatus"] == 1 else set()
        for node in nodes:
            holders.update(claims[node])
        areas.append((nodes, holders))
        region_nodes.update(nodes)

    # One lock at the planning boundary confirms release of the previous
    # travel segment. Both endpoints remain real claims while in transit.
    starts = {n: graph["node_names"][t["start"]] for n, t in tasks.items()}
    ready = {n for n in tasks if held_stations[n] == {starts[n]}}

    through = defaultdict(set)
    for owner, task in tasks.items():
        if len(base[owner]) <= 1 or ctx["elevator_map"].get(owner, 0):
            continue
        for passer, other in tasks.items():
            goal = task["goal"]
            if (owner == passer or task["priority"] != other["priority"] or
                    goal == other["goal"] or goal not in base[passer][:-1]):
                continue
            if goal == other["start"] or routes.route(other, {goal}) is None:
                through[owner].add(passer)

    order = sorted(ready, key=lambda n: (not bool(ctx["elevator_map"].get(n, 0)),
                                         -tasks[n]["priority"], bool(through.get(n)),
                                         ctx["agv_id_by_robot_name"][n]))
    order.extend(n for n in tasks if n not in ready)
    normal = _first_segments(order, base, tasks, routes, through, ready, held_stations,
                             starts, ctx, claims, areas, region_nodes, {})
    records = maneuvers if maneuvers is not None else {}
    actions = mutual_yield_actions(records, normal,
                                   order, base, tasks, routes, through, ready, held_stations,
                                   graph, claims, areas)
    if not actions:
        return normal
    retreating = {name for name, (_, hold) in actions.items()
                  if not hold and name in records and len(records[name].members) > 2}
    return _first_segments(order, base, tasks, routes, through, ready, held_stations,
                           starts, ctx, claims, areas, region_nodes, actions, retreating)


def _first_segments(order, base, tasks, routes, through, ready, held_stations,
                    starts, ctx, actual_claims, actual_areas, region_nodes, actions, retreating=()):
    claims = defaultdict(set, {node: owners.copy() for node, owners in actual_claims.items()})
    areas = [(nodes, holders.copy()) for nodes, holders in actual_areas]
    result = {}
    for name in order:
        task, original = tasks[name], base[name]
        if not original:
            # Its source and area remain claimed. Retry from this boundary
            # after the wait, without promising a route through a closed point.
            result[name] = [task["start"]], True
            continue
        unavailable = {n for n, holders in claims.items() if holders - {name}}
        for nodes, holders in areas:
            if holders - {name}:
                unavailable.update(nodes)
        can_yield = not ctx["elevator_map"].get(name, 0)
        path = original
        if can_yield and unavailable.intersection(original[1:]):
            detour = routes.route(task, unavailable)
            if detour is None and original[1] in unavailable:
                # A second, unavoidable lock farther along the route need
                # not prevent a detour around the obstruction at this station.
                near = {n for n, _ in routes.get_neighbors(original[0]) if n in unavailable}
                for nodes, holders in areas:
                    if holders - {name} and nodes.intersection(near):
                        near.update(nodes)
                detour = routes.route(task, near)
            path = detour or original
        # Unconfirmed or inconsistent snapshots cannot authorize movement.
        # A known in-flight vehicle receives a suffix to recheck on arrival.
        wait = name not in ready and not (len(held_stations[name]) == 2 and starts[name] in held_stations[name])
        if len(path) > 1 and through.get(name) and name not in retreating:
            # The passer's remaining route shrinks at each station. Once it
            # is ahead, the owner can follow it as soon as the entry is free.
            shared = {p for other in through[name] for p in base[other]}
            if path[0] in shared:
                escape = routes.pullout(path[0], shared, unavailable, region_nodes)
                if escape:
                    path = escape + list(reversed(escape[:-1])) + original[1:]
                else:
                    wait = True
            elif path[1] in shared:
                wait = True
        if name in actions:
            maneuver, hold = actions[name]
            if name in retreating or not through.get(name) or (not wait and path == original):
                path = maneuver
            wait |= hold
        if len(path) > 1:
            wait |= path[1] in unavailable or bool(claims[path[0]] - {name})
            if not wait and name in ready:
                claims[path[1]].add(name)
                for nodes, holders in areas:
                    if path[1] in nodes:
                        holders.add(name)
        result[name] = path, wait
    return result
