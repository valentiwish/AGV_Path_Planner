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
            # A virtual edge may connect floors, never grant access to another group.
            if sources != targets:
                if diagnostics is not None:
                    diagnostics.append(f"跳过跨组电梯边 {start}->{end}，"
                                       f"{start}={sorted(sources)}, {end}={sorted(targets)}")
                continue
            edge['_from_group'] = edge['_to_group'] = next(iter(sources))
        usable.append(edge)
    return usable


def edge_node_keys(edge):
    group = edge['groupName']
    source = edge.get('_from_group', group)
    target = edge.get('_to_group', group)
    if source is None or source != target or (group is not None and source != group):
        raise ValueError("An edge must belong to exactly one robot group")
    return ((source, edge['startPoint']), (source, edge['endPoint']))


class DirectedStations:
    """Resolve station names by walking native directed edges through each lift."""

    def __init__(self, edges, node_keys):
        self.keys = node_keys
        self.native = {key: index for index, key in enumerate(node_keys)}
        self.ids = defaultdict(list)
        self.next = defaultdict(dict)
        self.lengths = defaultdict(set)
        for index, (_, name) in enumerate(node_keys):
            self.ids[name].append(index)
        for edge in edges:
            a, b = edge_node_keys(edge)
            u, v = self.native[a], self.native[b]
            self.next[u][b[1]] = v
            self.lengths[u, v].add(edge['curveLength'])
        self.lookup = self.native.copy()

    def destination(self, group, name, source, error_type):
        if source is not None and self.keys[source][0] != group:
            raise error_type(f'起点不属于机器人分组 {group}')
        return self.native.get((group, name))

    def walk(self, group, steps, error_type, start=None, prefix=()):
        """Decode only native directed steps. A wait keeps the same native node."""
        if not steps:
            return []
        node = self.native.get((group, steps[0]['startPoint']))
        if node is None or (start is not None and node != start):
            raise error_type(f"{group}: 路径首站 {steps[0]['startPoint']} 不属于当前分组或冻结边界")
        path = [node]
        for step in steps:
            a, b = step['startPoint'], step['endPoint']
            if self.keys[node] != (group, a):
                raise error_type(f'{group}: 路径在 {a} 处不连续')
            if a != b:
                node = self.next.get(node, {}).get(b)
                if node is None or self.keys[node] != (group, b):
                    raise error_type(f'{group}: {a}->{b} 没有连续的有向拓扑边')
            path.append(node)
        return path

    def queue_walk(self, group, steps, running, error_type):
        # A controller prefix cannot change the group of the remaining queue.
        return self.walk(group, steps, error_type)

    def boundary(self, group, name, running, queued, error_type):
        node = self.lookup.get((group, name))
        if len(self.ids.get(name, ())) > 1:
            if queued and queued[0]['startPoint'] == name:
                return self.queue_walk(group, queued, running, error_type)[0]
            if running and running[-1]['endPoint'] == name:
                return self.walk(group, running, error_type)[-1]
        return node

    def station_on_path(self, group, name, path):
        return self.native.get((group, name))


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

