"""Directed RMS topology rules shared by the wireless and optical converters."""
from collections import defaultdict
from math import isclose


def resolve_elevator_edges(edges, node_keys, diagnostics=None):
    groups = defaultdict(set)
    for group, station in node_keys:
        groups[station].add(group)

    usable = []
    for edge in edges:
        if edge['groupName'] is None:
            start, end = edge['startPoint'], edge['endPoint']
            sources, targets = groups[start], groups[end]
            if len(sources) != 1 or len(targets) != 1:
                if diagnostics is not None:
                    diagnostics.append(f"跳过电梯边 {start}->{end}，端点须各归属一个组，"
                                       f"{start}={sorted(sources)}, {end}={sorted(targets)}")
                continue
            edge['_from_group'], = sources
            edge['_to_group'], = targets
        usable.append(edge)
    return usable


def edge_node_keys(edge):
    group = edge['groupName']
    return ((edge.get('_from_group', group), edge['startPoint']),
            (edge.get('_to_group', group), edge['endPoint']))


class DirectedStations:
    """Resolve station names by walking native directed edges through each lift."""

    def __init__(self, edges, node_keys):
        self.keys = node_keys
        self.native = {key: index for index, key in enumerate(node_keys)}
        self.ids = defaultdict(list)
        self.next = defaultdict(dict)
        self.lengths = defaultdict(set)
        links = defaultdict(set)
        for index, (_, name) in enumerate(node_keys):
            self.ids[name].append(index)
        for edge in edges:
            a, b = edge_node_keys(edge)
            u, v = self.native[a], self.native[b]
            self.next[u][b[1]] = v
            self.lengths[u, v].add(edge['curveLength'])
            if a[0] != b[0]:
                links[a[0]].add(b[0])

        self.lookup = self.native.copy()
        self.linked = {}
        for group in links:
            reached, pending = {group}, [group]
            while pending:
                new = links.get(pending.pop(), set()) - reached
                reached.update(new)
                pending.extend(new)
            self.linked[group] = reached
            for name, ids in self.ids.items():
                visible = [i for i in ids if self.keys[i][0] in reached]
                if len(visible) == 1:
                    self.lookup.setdefault((group, name), visible[0])

    def destination(self, group, name, source, error_type):
        # RDS prefers its reported group. Outside it only one physical destination
        # may be inferred. Temporary prohibitions must not change that identity.
        resolved = self.lookup.get((group, name))
        if resolved is not None:
            return resolved
        candidates = self.ids.get(name, ())
        if len(candidates) <= 1:
            return next(iter(candidates), None)
        seen, pending = {source}, [source]
        while pending:
            neighbors = set(self.next.get(pending.pop(), {}).values()) - seen
            seen.update(neighbors)
            pending.extend(neighbors)
        reachable = seen.intersection(candidates)
        if len(reachable) == 1:
            return reachable.pop()
        if not reachable:
            raise error_type(f'目标站点 {name} 在多个地图组存在，从当前起点无可达路径')
        raise error_type(f'目标站点 {name} 在多个可达地图组中重名，归属不明确')

    def _matching_paths(self, group, steps, start):
        matches = []
        candidates = [start] if start is not None else self.ids.get(steps[0]['startPoint'], ())
        for u in candidates:
            path = [u]
            for step in steps:
                a, b = step['startPoint'], step['endPoint']
                if a != self.keys[u][1]:
                    break
                if a != b:
                    u = self.next.get(u, {}).get(b)
                    if u is None:
                        break
                path.append(u)
            else:
                origin = self.keys[path[0]][0]
                # Incoming controller work can straddle a change of reported map.
                if (start is not None or origin == group or origin in self.linked.get(group, ())
                        or any(self.keys[n][0] == group for n in path)):
                    matches.append(path)
        return matches

    def walk(self, group, steps, error_type, start=None, prefix=()):
        """Decode continuous wire steps, keeping one occurrence per boundary or wait."""
        if not steps:
            return []
        offset = 0
        matches = []
        if prefix:
            joined = list(prefix) + steps
            matches = self._matching_paths(group, joined, start)
            if matches:
                offset, steps = len(prefix), joined
        if not matches:
            matches = self._matching_paths(group, steps, start)
        if len(matches) > 1:
            # Reported lengths can distinguish identical names on different floors.
            exact = [path for path in matches if all(
                u == v or any(isclose(step['totalCurveLength'], length, rel_tol=1e-5, abs_tol=1e-6)
                              for length in self.lengths[u, v])
                for u, v, step in zip(path, path[1:], steps))]
            matches = exact or matches
            preferred = self.native.get((group, steps[0]['startPoint']))
            for path in matches:
                if path[0] == preferred:
                    return path[offset:]
        if len(matches) == 1:
            return matches[0][offset:]
        name = steps[0]['startPoint']
        if matches:
            raise error_type(f'路径首站 {name} 在多个地图组中重名，归属不明确')
        raise error_type(f'{group}: {name}->{steps[-1]["endPoint"]} 没有连续的有向拓扑边')

    def queue_walk(self, group, steps, running, error_type):
        """An issued prefix can locate a later occurrence of a same-named station."""
        prefix = ()
        if steps and running and len(self.ids.get(steps[0]['startPoint'], ())) > 1:
            head = steps[0]
            index = next((i for i, step in enumerate(running) if step == head), len(running))
            if index and running[index - 1]['endPoint'] == head['startPoint']:
                prefix = running[:index]
        return self.walk(group, steps, error_type, prefix=prefix)

    def boundary(self, group, name, running, queued, error_type):
        node = self.lookup.get((group, name))
        if len(self.ids.get(name, ())) > 1:
            if queued and queued[0]['startPoint'] == name:
                return self.queue_walk(group, queued, running, error_type)[0]
            if running and running[-1]['endPoint'] == name:
                return self.walk(group, running, error_type)[-1]
        return node

    def station_on_path(self, group, name, path):
        return next((n for n in path if self.keys[n][1] == name), self.lookup.get((group, name)))


def grouped_forbidden_paths(rules, edges, error_type):
    """Expand unscoped rules against real directed edges, including usable elevators."""
    by_pair = defaultdict(set)
    for edge in edges:
        by_pair[edge['startPoint'], edge['endPoint']].add(edge.get('_from_group', edge['groupName']))
    result = []
    for rule in rules:
        start, end = rule['startPoint'], rule['endPoint']
        groups = by_pair.get((start, end), ())
        group = rule.get('groupName')
        if group is None:
            result.extend(dict(rule, groupName=match) for match in sorted(groups))
        elif group in groups:
            result.append(rule)
        else:
            raise error_type(f"forbidden path is not an input topology edge: {group}:{start}->{end}")
    return result



class StationResources:
    """Physical occupancy uses station names. Motion always uses native map IDs."""

    def __init__(self, map_data):
        self.representatives = {}
        self.aliases = {}
        for ids in map_data.get('node_ids_by_name', {}).values():
            if len(ids) > 1:
                nodes = tuple(sorted(set(ids)))
                for node in nodes:
                    self.representatives[node] = nodes[0]
                    self.aliases[node] = nodes

    def key(self, node):
        return self.representatives.get(node, node)

    def path(self, path):
        return [self.key(node) for node in path] if self.aliases else path

    def expand(self, nodes):
        return {alias for node in nodes for alias in self.aliases.get(node, (node,))}

    def windows_at(self, windows, node):
        if node not in self.aliases:
            return windows.get(node, ())
        return [w for alias in self.aliases[node] for w in windows.get(alias, ())]

    def contains(self, path, node):
        if node not in self.aliases:
            return node in path
        return any(candidate in self.aliases[node] for candidate in path)

    def edge(self, edge):
        u, v = map(int, edge.split('-'))
        return f'{self.key(u)}-{self.key(v)}'

    def merge_windows(self, windows, key):
        merged = defaultdict(list)
        for resource, visits in windows.items():
            merged[key(resource)].extend(visits)
        return merged

