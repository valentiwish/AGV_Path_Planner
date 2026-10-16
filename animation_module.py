import math
import random
import shutil
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button, Slider, TextBox
from matplotlib.lines import Line2D

from timeline_engine import  parse_replan_semantics


_TOPOLOGY_PALETTE = [
    '#2676A6', '#3B8C6E', '#C17A35', '#7D65A6', '#2C9298', '#B3546B', '#728344'
]


class AnimationModule:
    def __init__(self, map_data, tasks_data, path_results, agv_to_task=None,
                 conflicts=None, replan_results=None, iteration_logs=None,
                dt=0.2, timeline_engine=None):
        self.map_data = map_data
        self.tasks_data = tasks_data
        self.path_results = path_results
        self.agv_to_task = agv_to_task or {}
        self.conflicts = conflicts or []
        self.replan_results = replan_results or []
        self.iteration_logs = iteration_logs or []
        self.dt = float(dt)

        self.rows = int(map_data.get("rows", 20))
        self.cols = int(map_data.get("cols", 10))
        self.distance = np.asarray(map_data.get("distance", np.ones((self.rows * self.cols, self.rows * self.cols))))
        self.node_enabled = np.asarray(map_data.get("node_enabled", np.ones((self.rows, self.cols), dtype=bool)))
        self.control_region_ids = np.asarray(map_data.get("control_region_ids", np.zeros((self.rows, self.cols), dtype=int)))
        self.forbidden_zone_ids = np.asarray(map_data.get("forbidden_zone_ids", np.zeros((self.rows, self.cols), dtype=int)))
        self.node_positions = {
            int(k): tuple(v) for k, v in (map_data.get("node_positions") or {}).items()
        }
        self.node_names = list(map_data.get("node_names", []) or [])
        self.topology_edges = list(map_data.get("topology_edges", []) or [])
        self._build_professional_topology_layout()

        if timeline_engine is None:
            raise ValueError("AnimationModule 必须传入真实的 timeline_engine，禁止内部自行重建时间线。")
        self.timeline = timeline_engine

        self.task_colors = ['#FF0000', '#00AA00', '#0000FF', '#AA00FF', '#00AAAA',
                            '#FF8800', '#8800FF', '#00CC88', '#CC0000', '#0066CC']

        self.agv_ids = sorted(self.agv_to_task.keys()) if self.agv_to_task else sorted(self.path_results.keys())
        self.agv_paths = {}
        self.agv_speeds = {}
        self._prepare_paths()
        self._build_replan_index()
        self._build_strategy_events()
        self._build_explanation_events()

        self.max_time = self._estimate_max_time()
        self.time_points = np.arange(0.0, self.max_time + self.dt, self.dt)

        self.fig = None
        self.ax = None
        self.status_ax = None
        self.event_ax = None
        self.local_ax = None
        self.slider = None
        self.agv_selector = None
        self.pause_button = None
        self.speed_button = None
        self.previous_event_button = None
        self.next_event_button = None
        self.mode_button = None
        self.anim = None
        self._slider_updating = False
        self._paused = False
        self._speed_index = 1
        self._playback_intervals = [100, 50, 25]
        self._trail_seconds = 8.0
        self._focus_agv = None
        self._timeline_cursor = None
        self._time_text = None
        self._event_index = 0
        self._view_modes = ['Overview', 'Event', 'AGV']
        self._view_mode_index = 1
        self._artist_to_agv = {}

        self.agv_artists = {}
        self.strategy_artists = []
        self.mark_artists = []
        self.conflict_patches = []

    def _build_professional_topology_layout(self):
        """Create display-only coordinates from regions and topology links."""
        node_count = len(self.node_names)
        if node_count <= 0 or not self.topology_edges:
            return

        authored = self._build_authored_manufacturing_layout()
        if authored is not None:
            self.node_positions = {
                node: (float(point[1]), float(point[0])) for node, point in authored.items()
            }
            return

        graph = {node: set() for node in range(node_count)}
        for edge in self.topology_edges:
            try:
                source = int(edge["from"])
                target = int(edge["to"])
            except (KeyError, TypeError, ValueError):
                continue
            if source in graph and target in graph and source != target:
                graph[source].add(target)
                graph[target].add(source)

        regions = {}
        connector_nodes = []
        for node, name in enumerate(self.node_names):
            region = self._manufacturing_region(name)
            if region is None:
                connector_nodes.append(node)
            else:
                regions.setdefault(region, []).append(node)

        if len(regions) < 2:
            layout = self._layout_topology_component(set(range(node_count)), graph)
            self.node_positions = {node: (point[1], point[0]) for node, point in layout.items()}
            return

        region_links = self._region_links(regions, connector_nodes, graph)
        centers = self._layout_region_centers(sorted(regions), region_links)
        positions = {}
        for order, region in enumerate(sorted(regions)):
            local = self._layout_topology_component(set(regions[region]), graph)
            values = np.asarray(list(local.values()), dtype=float)
            width = max(float(np.ptp(values[:, 0])), 1.0)
            height = max(float(np.ptp(values[:, 1])), 1.0)
            scale = min(10.0 / width, 7.0 / height, 1.35)
            angle = math.radians(((order * 37) % 25) - 12)
            cosine, sine = math.cos(angle), math.sin(angle)
            center_x, center_y = centers[region]
            for node, (x, y) in local.items():
                x *= scale
                y *= scale
                positions[node] = (
                    center_x + x * cosine - y * sine,
                    center_y + x * sine + y * cosine,
                )

        unresolved = set(connector_nodes)
        if unresolved:
            fallback_x = sum(point[0] for point in positions.values()) / max(len(positions), 1)
            fallback_y = sum(point[1] for point in positions.values()) / max(len(positions), 1)
            for node in unresolved:
                known = [positions[n] for n in graph[node] if n in positions]
                positions[node] = (
                    sum(p[0] for p in known) / len(known) if known else fallback_x,
                    sum(p[1] for p in known) / len(known) if known else fallback_y,
                )
            for _ in range(240):
                updated = {}
                for node in connector_nodes:
                    neighbors = [positions[n] for n in graph[node] if n in positions]
                    if neighbors:
                        updated[node] = (
                            sum(p[0] for p in neighbors) / len(neighbors),
                            sum(p[1] for p in neighbors) / len(neighbors),
                        )
                positions.update(updated)

        values = np.asarray(list(positions.values()), dtype=float)
        if len(values) > 1:
            width = float(np.ptp(values[:, 0]))
            height = float(np.ptp(values[:, 1]))
            if height > width:
                positions = {node: (-point[1], point[0]) for node, point in positions.items()}

        # Animation coordinates are stored as (row, column).
        self.node_positions = {
            node: (float(point[1]), float(point[0])) for node, point in positions.items()
        }

    def _build_authored_manufacturing_layout(self):
        """Reproduce the bundled manufacturing layout without external imports."""
        region_sizes = [42, 58, 47, 36, 55, 70, 44, 39, 62, 68, 51, 46, 64, 50]
        if len(self.node_names) != 800:
            return None

        expected_prefixes = [f"M{region:02d}_" for region in range(1, 15)]
        if not all(any(name.startswith(prefix) for name in self.node_names) for prefix in expected_prefixes):
            return None

        rng = random.Random(20260825)
        positions = {}
        generated_names = {}
        region_nodes = []
        centers = [
            (15, 54), (30, 55), (16, 41), (32, 40),
            (59, 54), (75, 52), (66, 40),
            (15, 21), (30, 23), (43, 12), (20, 8),
            (59, 23), (76, 24), (69, 8),
        ]
        angles = [-8, 7, 12, -6, -9, 6, 11, -7, 8, -5, 10, 7, -8, 5]

        def rotate(point, center, angle):
            radians = math.radians(angle)
            x, y = point
            return (
                center[0] + x * math.cos(radians) - y * math.sin(radians),
                center[1] + x * math.sin(radians) + y * math.cos(radians),
            )

        def build_region(region_id, node_count, center, angle):
            spine_count = max(13, round(node_count * rng.uniform(0.33, 0.42)))
            spine_length = 8.5 + node_count * 0.105
            local = []
            wave = rng.choice((1.0, 1.5, 2.0))
            for index in range(spine_count):
                ratio = index / (spine_count - 1)
                local.append(((ratio - 0.5) * spine_length, 0.45 * math.sin(ratio * math.pi * wave)))

            branch_count = min(rng.randint(5, 8), spine_count - 4)
            roots = sorted(rng.sample(range(2, spine_count - 2), branch_count))
            remaining = node_count - spine_count
            sizes = [2] * branch_count
            for _ in range(remaining - sum(sizes)):
                sizes[rng.randrange(branch_count)] += 1

            branches = []
            for order, (root, size) in enumerate(zip(roots, sizes)):
                side = 1 if (order + region_id) % 2 else -1
                root_x, root_y = local[root]
                drift = rng.uniform(-0.28, 0.28)
                branch = []
                for step in range(1, size + 1):
                    local.append((root_x + drift * step, root_y + side * rng.uniform(0.7, 0.95) * step))
                    branch.append(len(local) - 1)
                branches.append((root, branch))

            nodes = []
            endpoints = {branch[-1] for _, branch in branches}
            for local_id, point in enumerate(local):
                node = len(positions)
                positions[node] = rotate(point, center, angle)
                kind = 'AP' if local_id in endpoints else 'LM'
                generated_names[node] = f"M{region_id:02d}_{kind}{local_id + 1:02d}"
                nodes.append(node)

            # Preserve the generator's random-number sequence used for edge lengths.
            for _ in range(spine_count - 1):
                rng.uniform(1.0, 3.8)
            for _, branch in branches:
                for _ in branch:
                    rng.uniform(1.0, 3.5)
            for index in range(len(branches) - 1):
                if rng.random() < 0.48:
                    first, second = branches[index][1], branches[index + 1][1]
                    depth = min(len(first), len(second)) - 1
                    math.dist(positions[nodes[first[depth]]], positions[nodes[second[depth]]])
            return nodes

        for region_id, (size, center, angle) in enumerate(
                zip(region_sizes, centers, angles), start=1):
            region_nodes.append(build_region(region_id, size, center, angle))

        def nearest(nodes, target_center):
            return min(nodes, key=lambda node: math.dist(positions[node], target_center))

        def connect_regions(source_region, target_region, intermediate_count, bend_sign):
            source = nearest(region_nodes[source_region - 1], centers[target_region - 1])
            target = nearest(region_nodes[target_region - 1], centers[source_region - 1])
            sx, sy = positions[source]
            tx, ty = positions[target]
            dx, dy = tx - sx, ty - sy
            distance = max(math.hypot(dx, dy), 1e-9)
            normal_x, normal_y = -dy / distance, dx / distance
            bend = min(2.0, distance * 0.06) * bend_sign
            control = ((sx + tx) / 2 + normal_x * bend, (sy + ty) / 2 + normal_y * bend)
            for step in range(1, intermediate_count + 1):
                ratio = step / (intermediate_count + 1)
                inverse = 1.0 - ratio
                node = len(positions)
                positions[node] = (
                    inverse * inverse * sx + 2 * inverse * ratio * control[0] + ratio * ratio * tx,
                    inverse * inverse * sy + 2 * inverse * ratio * control[1] + ratio * ratio * ty,
                )
                generated_names[node] = f"CN{node + 1:03d}"

        local_links = [
            (1, 2), (1, 3), (2, 4), (3, 4),
            (5, 6), (5, 7), (6, 7),
            (8, 9), (9, 10), (8, 11), (10, 11),
            (12, 13), (12, 14), (13, 14),
        ]
        long_links = [(2, 5), (4, 9), (7, 12), (10, 14)]
        for index, (source, target) in enumerate(local_links):
            connect_regions(source, target, 3, 1 if index % 2 else -1)
        for index, (source, target) in enumerate(long_links):
            connect_regions(source, target, 7 if index < 2 else 6, 1 if index % 2 else -1)

        ordered_names = [generated_names[index] for index in range(len(generated_names))]
        return positions if ordered_names == self.node_names else None

    def _region_links(self, regions, connector_nodes, graph):
        node_region = {node: region for region, nodes in regions.items() for node in nodes}
        links = set()
        for source, neighbors in graph.items():
            for target in neighbors:
                a, b = node_region.get(source), node_region.get(target)
                if a is not None and b is not None and a != b:
                    links.add(tuple(sorted((a, b))))

        remaining = set(connector_nodes)
        while remaining:
            root = min(remaining)
            component = {root}
            queue = [root]
            adjacent_regions = set()
            for node in queue:
                for neighbor in graph[node]:
                    region = node_region.get(neighbor)
                    if region is not None:
                        adjacent_regions.add(region)
                    elif neighbor in remaining and neighbor not in component:
                        component.add(neighbor)
                        queue.append(neighbor)
            remaining.difference_update(component)
            ordered = sorted(adjacent_regions)
            for index, first in enumerate(ordered):
                for second in ordered[index + 1:]:
                    links.add((first, second))
        return links

    @staticmethod
    def _layout_region_centers(region_ids, links):
        count = len(region_ids)
        columns = max(2, math.ceil(math.sqrt(count * 1.5)))
        points = {}
        for index, region in enumerate(region_ids):
            row, column = divmod(index, columns)
            points[region] = np.array([
                column * 16.0 + 1.8 * math.sin(index * 1.7),
                row * 13.0 + 1.5 * math.cos(index * 1.3),
            ], dtype=float)

        linked = {tuple(sorted(link)) for link in links}
        for iteration in range(180):
            forces = {region: np.zeros(2, dtype=float) for region in region_ids}
            for i, first in enumerate(region_ids):
                for second in region_ids[i + 1:]:
                    delta = points[first] - points[second]
                    distance = max(float(np.linalg.norm(delta)), 0.5)
                    force = delta / distance * (34.0 / (distance * distance))
                    forces[first] += force
                    forces[second] -= force
            for first, second in linked:
                delta = points[second] - points[first]
                distance = max(float(np.linalg.norm(delta)), 0.5)
                force = delta / distance * (distance - 18.0) * 0.035
                forces[first] += force
                forces[second] -= force
            step = 0.42 * (1.0 - iteration / 220.0)
            for region in region_ids:
                points[region] += np.clip(forces[region], -2.0, 2.0) * step
        return {region: tuple(point) for region, point in points.items()}

    @staticmethod
    def _layout_topology_component(nodes, graph):
        if not nodes:
            return {}

        def farthest(start):
            parent = {start: None}
            distance = {start: 0}
            queue = [start]
            for node in queue:
                for neighbor in sorted(graph[node] & nodes):
                    if neighbor not in distance:
                        parent[neighbor] = node
                        distance[neighbor] = distance[node] + 1
                        queue.append(neighbor)
            end = max(distance, key=lambda node: (distance[node], -node))
            return end, parent

        start, _ = farthest(min(nodes))
        end, parent = farthest(start)
        backbone = []
        cursor = end
        while cursor is not None:
            backbone.append(cursor)
            cursor = parent[cursor]
        backbone.reverse()

        positions = {node: (float(index), 0.0) for index, node in enumerate(backbone)}
        owner = {node: node for node in backbone}
        depth = {node: 0 for node in backbone}
        queue = list(backbone)
        branch_order = {}
        for node in queue:
            children = [n for n in sorted(graph[node] & nodes) if n not in owner]
            for child in children:
                owner[child] = owner[node]
                depth[child] = depth[node] + 1
                branch_order.setdefault(owner[node], []).append(child)
                queue.append(child)

        backbone_index = {node: index for index, node in enumerate(backbone)}
        for root, branch_nodes in branch_order.items():
            for order, node in enumerate(branch_nodes):
                sign = 1.0 if order % 2 == 0 else -1.0
                lane = 1.0 + order // 2
                positions[node] = (
                    backbone_index[root] + 0.16 * depth[node],
                    sign * (depth[node] + 0.42 * lane),
                )
        missing = sorted(nodes - set(positions))
        if missing:
            base_x = max((point[0] for point in positions.values()), default=0.0) + 2.0
            for index, node in enumerate(missing):
                positions[node] = (base_x + index % 8, 2.0 + index // 8)
        return positions

    @staticmethod
    def _manufacturing_region(name):
        if not isinstance(name, str) or not name.startswith('M'):
            return None
        prefix = name.split('_', 1)[0]
        try:
            return int(prefix[1:])
        except ValueError:
            return None

    def _index_to_position(self, index):
        if int(index) in self.node_positions:
            pos = self.node_positions[int(index)]
            return float(pos[0]), float(pos[1])
        return index // self.cols, index % self.cols

    def _position_to_xy(self, index):
        r, c = self._index_to_position(index)
        return c, r

    def _prepare_paths(self):
        for agv_id in self.agv_ids:
            task_id = self.agv_to_task.get(agv_id, agv_id)
            info = self.path_results.get(task_id, {})
            self.agv_paths[agv_id] = list(info.get("path", []) or [])
            self.agv_speeds[agv_id] = 1.0

    def _build_replan_index(self):
        self.replan_index = {}
        for r in self.replan_results or []:
            try:
                agv_id = int(r.get("agv_id") if isinstance(r, dict) else getattr(r, "agv_id"))
            except Exception:
                continue
            strategy, status, is_success, is_failed = parse_replan_semantics(r)
            if not is_success:
                continue

            t0 = None
            for k in ("effective_time", "wait_start_time", "conflict_start"):
                v = r.get(k) if isinstance(r, dict) else getattr(r, k, None)
                if v is not None:
                    try:
                        t0 = float(v)
                        break
                    except Exception:
                        pass
            if t0 is None:
                t0 = 0.0

            self.replan_index.setdefault(agv_id, []).append((t0, r))

        for agv_id in self.replan_index:
            self.replan_index[agv_id].sort(key=lambda x: x[0])

    def _build_strategy_events(self):
        """
        为每个AGV构建动画策略事件表。

        注意：
        1) 动画层不重新计算策略生效时间。
        2) reroute / wait 的真实时间语义以 TimelineEngine.normalize_replan_results_for_execution()
           写入的 effective_time、wait_start_time、wait_end_time 为准。
        3) 后续 reroute 会截断同一AGV此前 wait 中尚未实际执行的部分。
        """
        self.strategy_events = {}

        raw_results = []

        # 优先使用完整迭代日志
        if self.iteration_logs:
            for it in self.iteration_logs:
                rr = it.get("replan_results", [])
                if isinstance(rr, dict):
                    raw_results.extend(list(rr.values()))
                elif isinstance(rr, list):
                    raw_results.extend(rr)
        else:
            raw_results.extend(self.replan_results or [])

        # 关键：让 TimelineEngine 归一化策略时间语义
        # 不在 AnimationModule 内重新推导 effective_time
        try:
            normalized_results = self.timeline.normalize_replan_results_for_execution(
                raw_results,
                fallback="wait"
            )
        except Exception:
            normalized_results = raw_results

        for r in normalized_results:
            try:
                agv_id = int(r.get("agv_id") if isinstance(r, dict) else getattr(r, "agv_id"))
            except Exception:
                continue

            try:
                strategy, status, is_success, is_failed = parse_replan_semantics(r)
            except Exception:
                continue

            if not is_success:
                continue

            def _get(obj, key, default=None):
                if isinstance(obj, dict):
                    return obj.get(key, default)
                return getattr(obj, key, default)

            event = {
                "strategy": strategy,
                "action_node": _get(r, "action_node", None),
                "wait_node": _get(r, "wait_node", None),
                "yield_node": _get(r, "yield_node", None),
                "wait_start_time": _get(r, "wait_start_time", None),
                "wait_end_time": _get(r, "wait_end_time", None),
                "resume_action_time": _get(r, "resume_action_time", None),
                "effective_time": _get(r, "effective_time", None),
                "new_path": _get(r, "new_path", None),
            }

            # 统一转 float
            for k in ("wait_start_time", "wait_end_time", "resume_action_time", "effective_time"):
                v = event.get(k)
                if v is not None:
                    try:
                        event[k] = float(v)
                    except Exception:
                        event[k] = None

            self.strategy_events.setdefault(agv_id, []).append(event)

        # 每个AGV内按时序排序，并裁剪被后续reroute覆盖的旧wait
        for agv_id in self.strategy_events:
            def _sort_key(e):
                # 动画层统一使用时序引擎给出的 effective_time
                v = e.get("effective_time", None)
                if v is not None:
                    return float(v)

                for k in ("wait_start_time", "resume_action_time"):
                    v = e.get(k)
                    if v is not None:
                        return float(v)

                return 0.0

            events = self.strategy_events[agv_id]
            events.sort(key=_sort_key)

            # 后续 reroute 会覆盖此前 wait 的未执行部分
            for i, e in enumerate(events):
                if e.get("strategy") != "reroute":
                    continue

                rt = e.get("effective_time", None)
                if rt is None:
                    continue

                try:
                    rt = float(rt)
                except Exception:
                    continue

                for j in range(i):
                    prev = events[j]
                    if prev.get("strategy") != "wait":
                        continue

                    ws = prev.get("wait_start_time", None)
                    we = prev.get("wait_end_time", None)

                    if ws is None or we is None:
                        continue

                    try:
                        ws = float(ws)
                        we = float(we)
                    except Exception:
                        continue

                    # wait 尚未执行完时被 reroute 覆盖：截断到 reroute effective_time
                    if ws < rt < we:
                        prev["wait_end_time"] = rt
                        prev["resume_action_time"] = rt

                    # wait 尚未开始就被 reroute 覆盖：使其成为零时长事件
                    elif rt <= ws:
                        prev["wait_end_time"] = ws
                        prev["resume_action_time"] = ws

    def _estimate_max_time(self):
        mx = 0.0
        for tl in self.timeline.timelines.values():
            if tl.leave_times:
                mx = max(mx, float(tl.leave_times[-1]))
        for c in self.conflicts:
            ti = c.time_info if isinstance(c.time_info, dict) else {}
            if "conflict_start" in ti:
                mx = max(mx, float(ti["conflict_start"]) + 5.0)
        return max(mx, 1.0)

    @staticmethod
    def _event_value(obj, key, default=None):
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    def _node_display_name(self, node):
        try:
            index = int(node)
        except (TypeError, ValueError):
            return '-'
        if 0 <= index < len(self.node_names):
            return str(self.node_names[index])
        return str(index)

    def _build_explanation_events(self):
        """Build display-only planning decisions from the existing iteration log."""
        events = []
        seen = set()
        for iteration in self.iteration_logs or []:
            conflict_by_id = {}
            for conflict in iteration.get('conflicts', []) or []:
                conflict_id = str(getattr(conflict, 'conflict_id', '') or '')
                if conflict_id:
                    conflict_by_id[conflict_id] = conflict

            for result in iteration.get('replan_results', []) or []:
                try:
                    strategy, _, is_success, _ = parse_replan_semantics(result)
                except Exception:
                    continue
                if not is_success or strategy not in ('wait', 'reroute'):
                    continue

                agv_id = self._event_value(result, 'agv_id')
                if agv_id is None:
                    continue
                conflict_id = str(self._event_value(result, 'source_conflict_id', '') or '')
                conflict = conflict_by_id.get(conflict_id)
                conflict_start = self._event_value(result, 'conflict_start', 0.0)
                effective_time = self._event_value(result, 'effective_time', conflict_start)
                try:
                    event_time = float(effective_time if effective_time is not None else conflict_start)
                except (TypeError, ValueError):
                    continue

                action_node = self._event_value(result, 'action_node')
                yield_node = self._event_value(result, 'yield_node')
                wait_start = self._event_value(result, 'wait_start_time')
                wait_end = self._event_value(result, 'wait_end_time')
                related = list(self._event_value(result, 'source_conflict_agv_ids', []) or [])
                conflict_enum = getattr(conflict, 'type', None)
                conflict_type = str(getattr(conflict_enum, 'name', 'PREDICTED_CONFLICT')).replace('_', ' ')
                location = str(getattr(conflict, 'location', conflict_id or '-'))
                key = (
                    int(agv_id), strategy, round(event_time, 6), action_node,
                    yield_node, conflict_id
                )
                if key in seen:
                    continue
                seen.add(key)
                events.append({
                    'time': event_time,
                    'iteration': int(iteration.get('iter', 0)),
                    'agv_id': int(agv_id),
                    'related_agvs': [int(value) for value in related],
                    'strategy': strategy,
                    'conflict_type': conflict_type,
                    'location': location,
                    'action_node': action_node,
                    'yield_node': yield_node,
                    'wait_start': wait_start,
                    'wait_end': wait_end,
                    'reason': str(self._event_value(result, 'reason', '') or ''),
                })

        events.sort(key=lambda item: (item['time'], item['iteration'], item['agv_id']))
        self.explanation_events = events

    def _event_at_time(self, t):
        if not self.explanation_events:
            return None
        if float(t) + 1e-9 < self.explanation_events[0]['time']:
            return None
        if abs(self.explanation_events[self._event_index]['time'] - float(t)) <= 1e-9:
            return self.explanation_events[self._event_index]
        while (
            self._event_index + 1 < len(self.explanation_events)
            and self.explanation_events[self._event_index + 1]['time'] <= float(t) + 1e-9
        ):
            self._event_index += 1
        while self._event_index > 0 and self.explanation_events[self._event_index]['time'] > float(t) + 1e-9:
            self._event_index -= 1
        return self.explanation_events[self._event_index]

    def _draw_base_map(self):
        ax = self.ax
        if self.topology_edges and self.node_positions:
            xs = [float(pos[1]) for pos in self.node_positions.values()]
            ys = [float(pos[0]) for pos in self.node_positions.values()]
            pad_x = max(0.3, (max(xs) - min(xs)) * 0.01) if xs else 0.3
            pad_y = max(0.3, (max(ys) - min(ys)) * 0.01) if ys else 0.3

            ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
            ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
            # Fill the wider main panel. This affects display coordinates only;
            # topology distances and timeline calculations remain unchanged.
            ax.set_aspect('auto')

            segments = []
            for edge in self.topology_edges:
                u = int(edge["from"])
                v = int(edge["to"])
                if u not in self.node_positions or v not in self.node_positions:
                    continue
                x1, y1 = self._position_to_xy(u)
                x2, y2 = self._position_to_xy(v)
                segments.append([(x1, y1), (x2, y2)])

            ax.add_collection(LineCollection(segments, colors='#8B9AAF', linewidths=1.25, alpha=0.78))

            for idx, pos in self.node_positions.items():
                x, y = self._position_to_xy(idx)
                name = self.node_names[idx] if 0 <= idx < len(self.node_names) else str(idx)
                upper_name = str(name).upper()
                ntype = "AP" if "_AP" in upper_name else ("PP" if "_PP" in upper_name else "")
                region_id = self._manufacturing_region(name)
                if ntype == "AP":
                    marker, color, size = 's', '#D1495B', 4.5
                elif ntype == "PP":
                    marker, color, size = '^', '#2AB07F', 4.5
                elif region_id is not None:
                    marker, color, size = 'o', _TOPOLOGY_PALETTE[(region_id - 1) % len(_TOPOLOGY_PALETTE)], 2.8
                else:
                    marker, color, size = 'o', '#3B444D', 3.4
                ax.plot(x, y, marker=marker, color=color, markersize=size, mec='white', mew=0.8, zorder=3)
                if len(self.node_positions) <= 200:
                    ax.text(x, y - 0.28, name, fontsize=7, ha='center', va='top', color='#657386')

            ax.set_title("")
            if len(self.node_positions) > 200:
                ax.axis('off')
            else:
                ax.set_xlabel("Topology X")
                ax.set_ylabel("Topology Y")
                ax.grid(True, alpha=0.12)
            legend_items = [
                Line2D([0], [0], marker='o', color='none', markerfacecolor='#1677B8',
                       markeredgecolor='white', markersize=7, label='Moving AGV'),
                Line2D([0], [0], marker='o', color='none', markerfacecolor='#D9363E',
                       markeredgecolor='white', markersize=7, label='Waiting AGV'),
                Line2D([0], [0], marker='s', color='none', markerfacecolor='#71808C',
                       markersize=5, label='Task start'),
                Line2D([0], [0], marker='D', color='none', markerfacecolor='#71808C',
                       markersize=5, label='Task goal'),
            ]
            self.fig.legend(
                handles=legend_items,
                loc='upper center',
                bbox_to_anchor=(0.39, 0.982),
                ncol=4,
                frameon=False,
                fontsize=7.5,
                handletextpad=0.35,
                columnspacing=0.9,
            )
            return

        ax.set_xlim(-0.5, self.cols - 0.5)
        ax.set_ylim(-0.5, self.rows - 0.5)
        ax.invert_yaxis()
        ax.set_aspect('equal')

        for i in range(self.rows + 1):
            ax.axhline(i, color='gray', linewidth=0.5, alpha=0.3)
        for j in range(self.cols + 1):
            ax.axvline(j, color='gray', linewidth=0.5, alpha=0.3)

        for r in range(self.rows):
            for c in range(self.cols):
                rid = int(self.control_region_ids[r, c])
                fid = int(self.forbidden_zone_ids[r, c])
                if rid > 0:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor='#FFF2CC', edgecolor='none', alpha=0.45))
                if fid > 0:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor='#FFCCCC', edgecolor='none', alpha=0.65))

                nid = r * self.cols + c
                if not bool(self.node_enabled[r, c]):
                    ax.plot(c, r, 'x', color='red', markersize=9, mew=2)
                else:
                    ax.plot(c, r, 'o', color='black', markersize=3, alpha=0.45)
                ax.text(c, r, str(nid), fontsize=7, ha='center', va='center', alpha=0.7)

        ax.set_title("AGV Dynamic Planning Animation", fontsize=16, fontweight='bold')
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")

    def _init_artists(self):
        for idx, agv_id in enumerate(self.agv_ids):
            color = self.task_colors[idx % len(self.task_colors)]
            self.agv_artists[agv_id] = {
                "trail": LineCollection([], colors=[color], linewidths=3, alpha=0.85),
                "marker": self.ax.plot([], [], 'o', color=color, markersize=7.2,
                                       mec='white', mew=0.8, zorder=6)[0],
                "wait_marker": self.ax.plot([], [], 'o', color='none', markersize=9.2,
                                            mec='#D9363E', mew=1.4, alpha=0.0, zorder=5)[0],
                "start_marker": None,
                "goal_marker": None,
                "label": self.ax.text(
                    0, 0, "",
                    fontsize=6.0, ha='center', va='center',
                    color='white', fontweight='bold', zorder=8
                ),
                "color": color,
                "path": self._active_path_for_agv(agv_id, 0.0)
            }
            self.agv_artists[agv_id]["label"].set_path_effects([
                path_effects.withStroke(linewidth=1.0, foreground='#26323B')
            ])
            self.agv_artists[agv_id]["marker"].set_picker(6)
            self._artist_to_agv[self.agv_artists[agv_id]["marker"]] = int(agv_id)
            self.ax.add_collection(self.agv_artists[agv_id]["trail"])

            path = self.agv_artists[agv_id]["path"]
            if path:
                sx, sy = self._position_to_xy(path[0])
                gx, gy = self._position_to_xy(path[-1])
                start_marker = self.ax.plot(
                    sx, sy, marker='s', linestyle='None', color=color,
                    markersize=3.0, markeredgecolor='white', markeredgewidth=0.45,
                    alpha=0.24, zorder=4
                )[0]
                goal_marker = self.ax.plot(
                    gx, gy, marker='D', linestyle='None', color=color,
                    markersize=3.0, markeredgecolor='white', markeredgewidth=0.45,
                    alpha=0.24, zorder=4
                )[0]
                self.agv_artists[agv_id]["start_marker"] = start_marker
                self.agv_artists[agv_id]["goal_marker"] = goal_marker

    def _active_path_for_agv(self, agv_id, t):
        """
        返回时刻t下AGV当前应展示的路径：
        - 默认是初始路径
        - wait策略不切路径
        - reroute策略从 TimelineEngine 归一化后的 effective_time 起切换到 new_path
        """
        tl = self.timeline.timelines.get(agv_id)
        if tl is not None and tl.path:
            return list(tl.path)
        return list(self.agv_paths.get(agv_id, []))

    def _strategy_state(self, agv_id, t):
        """
        根据策略事件表返回时刻 t 下的动画策略状态。

        注意：
        - wait 的区间可能已经在 _build_strategy_events() 中被后续 reroute 裁剪。
        - reroute 的生效时刻只使用时序引擎归一化后的 effective_time。
        - reroute 内部的等待区间仍然使用 wait_start_time / wait_end_time，
          通常表示到达 yield_node 后的等待。
        """
        state = {"strategy": "keep", "wait_node": None, "yield_node": None}

        # Position replay uses the final timeline. Waiting must use the same
        # path occurrence, otherwise later replans can leave stale labels.
        tl = self.timeline.timelines.get(agv_id)
        if tl is not None and tl.path:
            try:
                current = self.timeline.locate_agv_at_time(agv_id, float(t))
                idx = int(current.path_index)
            except Exception:
                current = None
                idx = -1

            if (
                current is not None
                and current.current_position_type == "node"
                and 0 <= idx < len(tl.arrival_times)
                and idx < len(tl.leave_times)
            ):
                arrival = float(tl.arrival_times[idx])
                leave = float(tl.leave_times[idx])
                normal_stay = max(0.0, float(tl.node_stay_time))
                if leave - arrival > normal_stay + 1e-9 and arrival <= t < leave:
                    return {
                        "strategy": "wait",
                        "wait_node": int(tl.path[idx]),
                        "yield_node": None
                    }

        events = self.strategy_events.get(agv_id, [])
        if not events:
            return state

        active_reroute = None

        for e in events:
            strategy = e.get("strategy")

            ws = e.get("wait_start_time", None)
            we = e.get("wait_end_time", None)
            action_node = e.get("action_node", None)
            yield_node = e.get("yield_node", None)

            if strategy == "wait":
                # Actual waiting was already derived from the final timeline.
                continue
                # wait 只在裁剪后的真实有效等待区间内生效
                if ws is not None and we is not None:
                    try:
                        ws_f = float(ws)
                        we_f = float(we)
                    except Exception:
                        continue

                    # 使用 < we，避免零时长 wait 在边界帧被显示出来
                    if ws_f <= t < we_f:
                        return {
                            "strategy": "wait",
                            "wait_node": action_node,
                            "yield_node": None
                        }

            elif strategy == "reroute":
                start_t = e.get("effective_time", None)

                if start_t is None:
                    continue

                try:
                    start_t_f = float(start_t)
                except Exception:
                    continue

                if t >= start_t_f:
                    active_reroute = {
                        "strategy": "reroute",
                        "wait_node": None,
                        "yield_node": yield_node
                    }
                    # Actual waiting was already derived from the final timeline.
                    continue

                    # reroute 内部等待，例如到达避让点 yield_node 后等待
                    if ws is not None and we is not None:
                        try:
                            ws_f = float(ws)
                            we_f = float(we)
                        except Exception:
                            continue

                        if ws_f <= t < we_f:
                            return {
                                "strategy": "wait",
                                "wait_node": yield_node if yield_node is not None else action_node,
                                "yield_node": yield_node
                            }

        if active_reroute is not None:
            return active_reroute

        return state

    def _interp_position(self, agv_id, t):
        """
        严格按真实时间线回放AGV位置：
        - 位置完全以 timeline.locate_agv_at_time() 为准
        - 不再自行根据 active_path + arrival/leave 做二次推断
        """
        tl = self.timeline.timelines.get(agv_id)
        if tl is None or not tl.path:
            return None, None, None

        try:
            st = self.timeline.locate_agv_at_time(agv_id, float(t))
        except Exception:
            return None, None, None

        if st is None or not st.path:
            return None, None, None

        # 在节点上
        if st.current_position_type == "node":
            node = st.current_node
            if node is None:
                return None, None, None

            meta_state = "node"
            strategy_state = self._strategy_state(agv_id, t)
            if strategy_state["strategy"] == "wait":
                meta_state = "wait"

            return int(node), self._position_to_xy(int(node)), {
                "state": meta_state,
                "edge": None
            }

        # 在边上
        if st.current_position_type == "edge":
            edge = st.current_edge
            if edge is None or len(edge) != 2:
                return None, None, None

            u, v = int(edge[0]), int(edge[1])
            p = 0.0 if st.edge_progress is None else max(0.0, min(1.0, float(st.edge_progress)))

            x1, y1 = self._position_to_xy(u)
            x2, y2 = self._position_to_xy(v)
            x = x1 + (x2 - x1) * p
            y = y1 + (y2 - y1) * p

            return u, (x, y), {
                "state": "edge",
                "edge": (u, v)
            }

        return None, None, None

    def _edge_distance(self, u, v):
        return float(self.distance[u, v])

    def _build_trail_segments(self, agv_id, t, current_meta=None, current_pos=None):
        """
        严格基于真实时间线构造已走过轨迹：
        - 已完整走完的边：整段加入
        - 当前正在走的边：加入部分线段
        """
        tl = self.timeline.timelines.get(agv_id)
        if tl is None or not tl.path or len(tl.path) < 2:
            return []

        path = tl.path
        arr = tl.arrival_times
        lea = tl.leave_times

        segs = []
        trail_start = max(0.0, float(t) - float(self._trail_seconds))

        # 先加入所有已完整通过的边
        for i in range(len(path) - 1):
            if i >= len(lea) or i + 1 >= len(arr):
                break

            u, v = int(path[i]), int(path[i + 1])
            x1, y1 = self._position_to_xy(u)
            x2, y2 = self._position_to_xy(v)

            if arr[i + 1] < trail_start:
                continue
            if arr[i + 1] <= t:
                segs.append([(x1, y1), (x2, y2)])
            else:
                break

        # 若当前在边上，则补一段“部分边”
        if current_meta is not None and current_meta.get("state") == "edge" and current_meta.get("edge") is not None:
            u, v = current_meta["edge"]
            u, v = int(u), int(v)

            x1, y1 = self._position_to_xy(u)
            if current_pos is not None:
                xm, ym = current_pos
                segs.append([(x1, y1), (xm, ym)])

        return segs

    def _draw_conflicts(self, t):
        for p in self.conflict_patches:
            try:
                p.remove()
            except Exception:
                pass
        self.conflict_patches = []

        for c in self.conflicts:
            ti = c.time_info if isinstance(c.time_info, dict) else {}
            ct = ti.get("conflict_start", None)
            if ct is None:
                continue
            if abs(float(ct) - float(t)) <= self.dt * 1.5:
                if "node_index" in ti:
                    node = int(ti["node_index"])
                    r, col = self._index_to_position(node)
                    patch = Rectangle((col - 0.5, r - 0.5), 1, 1,
                                      facecolor='yellow', alpha=0.45,
                                      edgecolor='red', linewidth=2)
                    self.ax.add_patch(patch)
                    self.conflict_patches.append(patch)

    def _draw_strategy_effects(self, t):
        for p in self.strategy_artists:
            try:
                p.remove()
            except Exception:
                pass
        self.strategy_artists = []

        for agv_id in self.agv_ids:
            st = self._strategy_state(agv_id, t)

            if st["strategy"] == "wait":
                node = st.get("wait_node", None)

                # 优先使用策略节点；如果没有，则使用真实时间线当前位置
                if node is None:
                    real_state = self.timeline.locate_agv_at_time(agv_id, float(t))
                    node = real_state.current_node if real_state.current_position_type == "node" else None

                if node is not None:
                    node = int(node)
                    r, c = self._index_to_position(node)
                    patch = Rectangle((c - 0.45, r - 0.45), 0.9, 0.9,
                                      facecolor='gold',
                                      alpha=0.35 + 0.25 * (1 + np.sin(t * 6)),
                                      edgecolor='orange',
                                      linewidth=2)
                    self.ax.add_patch(patch)
                    self.strategy_artists.append(patch)

        if self._view_modes[self._view_mode_index] == 'Event':
            event = self._event_at_time(t)
            if event is not None:
                for node, color, style in (
                    (event.get('action_node'), '#D9363E', '-'),
                    (event.get('yield_node'), '#159A9C', '--'),
                ):
                    if node is None:
                        continue
                    x, y = self._position_to_xy(int(node))
                    patch = Rectangle(
                        (x - 0.38, y - 0.38), 0.76, 0.76,
                        fill=False, edgecolor=color, linewidth=2.0,
                        linestyle=style, zorder=7
                    )
                    self.ax.add_patch(patch)
                    self.strategy_artists.append(patch)



    def _draw_strategy_marks(self, t):
        for p in self.mark_artists:
            try:
                p.remove()
            except Exception:
                pass
        self.mark_artists = []

        for agv_id in self.agv_ids:
            st = self._strategy_state(agv_id, t)

            if st["strategy"] == "wait":
                node = st.get("wait_node", None)

                # 优先使用策略事件中的等待节点；
                # 若为空，则回退到真实时间线当前位置。
                # 注意：这里只用于画等待标记，不用于决定AGV真实位置。
                if node is None:
                    try:
                        real_state = self.timeline.locate_agv_at_time(agv_id, float(t))
                        if real_state.current_position_type == "node":
                            node = real_state.current_node
                    except Exception:
                        node = None

                if node is not None:
                    node = int(node)
                    r, c = self._index_to_position(node)
                    patch = Rectangle(
                        (c - 0.45, r - 0.45),
                        0.9,
                        0.9,
                        fill=False,
                        edgecolor='orange',
                        linewidth=3,
                        linestyle='--'
                    )
                    self.ax.add_patch(patch)
                    self.mark_artists.append(patch)



    def _update_frame(self, frame_idx):
        t = self.time_points[frame_idx]
        self.ax.set_title("")
        if self._time_text is not None:
            self._time_text.set_text(f'{t:06.2f} s')

        self._draw_strategy_effects(t)
        event = self._event_at_time(t)
        mode = self._view_modes[self._view_mode_index]
        emphasized = set()
        if mode == 'Event' and event is not None:
            emphasized.update(event['related_agvs'])
            emphasized.add(event['agv_id'])
        elif mode == 'AGV' and self._focus_agv is not None:
            emphasized.add(int(self._focus_agv))

        for agv_id, art in self.agv_artists.items():
            path = self._active_path_for_agv(agv_id, t)
            if not path:
                art["label"].set_text("")
                art["wait_marker"].set_alpha(0.0)
                continue

            _, pos, meta = self._interp_position(agv_id, t)
            if pos is None:
                art["label"].set_text("")
                art["wait_marker"].set_alpha(0.0)
                continue

            x, y = pos
            st = self._strategy_state(agv_id, t)
            tl = self.timeline.timelines.get(agv_id)
            if tl is None:
                art["label"].set_text("")
                art["wait_marker"].set_alpha(0.0)
                continue

            if st["strategy"] == "wait":
                art["marker"].set_data([x], [y])
                art["wait_marker"].set_data([x], [y])
                art["wait_marker"].set_alpha(0.9)
            else:
                art["marker"].set_data([x], [y])
                art["wait_marker"].set_alpha(0.0)

            if emphasized:
                is_emphasized = int(agv_id) in emphasized
                art["marker"].set_alpha(1.0 if is_emphasized else 0.22)
                art["trail"].set_alpha(0.9 if is_emphasized else 0.10)
                if st["strategy"] == "wait" and not is_emphasized:
                    art["wait_marker"].set_alpha(0.15)
                endpoint_alpha = 0.95 if is_emphasized else 0.04
            else:
                art["marker"].set_alpha(1.0)
                art["trail"].set_alpha(0.75)
                endpoint_alpha = 0.24
            for endpoint_key in ("start_marker", "goal_marker"):
                endpoint_artist = art.get(endpoint_key)
                if endpoint_artist is not None:
                    endpoint_artist.set_alpha(endpoint_alpha)

            trail_segments = self._build_trail_segments(
                agv_id=agv_id,
                t=t,
                current_meta=meta,
                current_pos=pos
            )
            art["trail"].set_segments(trail_segments)

            if meta["state"] == "edge" and meta["edge"] is not None:
                u, v = meta["edge"]
                d = self._edge_distance(u, v)
                label = f"AGV{agv_id} v={tl.speed:.1f} d={d:.1f}"
            elif st["strategy"] == "wait":
                label = f"AGV{agv_id} v={tl.speed:.1f} waiting"
            else:
                label = f"AGV{agv_id} v={tl.speed:.1f}"

            art["label"].set_position((x, y))
            art["label"].set_text(str(agv_id) if not emphasized or int(agv_id) in emphasized else '')

        self._update_dashboard(t)

        if self._timeline_cursor is not None:
            self._timeline_cursor.set_xdata([t, t])
        if self.slider is not None and not self._slider_updating:
            self._slider_updating = True
            try:
                self.slider.set_val(float(t))
            finally:
                self._slider_updating = False

        self._draw_conflicts(t)
        self._draw_strategy_marks(t)
        return []

    def _active_strategy_agvs(self, t):
        waiting, rerouting = [], []
        for agv_id in self.agv_ids:
            state = self._strategy_state(agv_id, t)
            if state["strategy"] == "wait":
                waiting.append(agv_id)
                continue
            timeline = self.timeline.timelines.get(agv_id)
            if timeline is None or not timeline.strategy_edge_indices:
                continue
            try:
                current = self.timeline.locate_agv_at_time(agv_id, float(t))
                index = int(current.path_index)
            except Exception:
                continue
            if index in timeline.strategy_edge_indices:
                rerouting.append(agv_id)
        return waiting, rerouting

    def _update_dashboard(self, t):
        waiting, rerouting = self._active_strategy_agvs(t)
        active = waiting or rerouting
        event = self._event_at_time(t)
        view_mode = self._view_modes[self._view_mode_index]
        if view_mode == 'Event' and event is not None:
            self._focus_agv = int(event['agv_id'])
        elif view_mode != 'AGV' and active:
            self._focus_agv = int(active[0])

        if self.status_ax is not None:
            ax = self.status_ax
            ax.clear()
            ax.set_facecolor('white')
            ax.axis('off')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.text(0.04, 0.91, 'FLEET STATUS', fontsize=9.5, fontweight='bold', color='#68747E')
            ax.text(0.04, 0.63, str(len(self.agv_ids)), fontsize=28, fontweight='bold', color='#1F2933')
            ax.text(0.27, 0.67, 'AGVs online', fontsize=9.5, color='#68747E')
            ax.plot([0.04, 0.96], [0.50, 0.50], color='#DFE4E8', linewidth=1)

            metrics = [
                ('Moving', len(self.agv_ids) - len(waiting), '#1677B8'),
                ('Waiting', len(waiting), '#D9363E'),
                ('Rerouting', len(rerouting), '#D17B20'),
                ('Final conflicts', len(self.conflicts), '#26845B'),
            ]
            for x, (name, value, color) in zip((0.08, 0.32, 0.57, 0.82), metrics):
                ax.scatter([x], [0.34], s=36, color=color)
                ax.text(x, 0.19, str(value), ha='center', fontsize=11,
                        fontweight='bold', color='#1F2933')
                ax.text(x, 0.07, name.replace('Final ', ''), ha='center', fontsize=7.2, color='#68747E')

        self._update_event_panel(event)
        self._update_local_view(t)

    def _update_event_panel(self, event):
        if self.event_ax is None:
            return
        ax = self.event_ax
        ax.clear()
        ax.set_facecolor('white')
        ax.axis('off')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.text(0.04, 0.93, 'CURRENT DECISION', fontsize=9.5, fontweight='bold', color='#68747E')
        if event is None:
            ax.text(0.04, 0.70, 'No planning event at this time', fontsize=9, color='#68747E')
            return

        if event['strategy'] == 'wait':
            strategy_name, strategy_color = 'WAIT', '#B4232B'
        elif 'rollback' in event['reason'].lower():
            strategy_name, strategy_color = 'ROLLBACK', '#B54708'
        else:
            strategy_name, strategy_color = 'LOCAL AVOID', '#087E8B'

        related = ' / '.join(f"AGV{value}" for value in event['related_agvs']) or f"AGV{event['agv_id']}"
        action_name = self._compact_panel_text(self._node_display_name(event['action_node']), 17)
        yield_name = self._compact_panel_text(self._node_display_name(event['yield_node']), 17)
        conflict_name = self._compact_panel_text(event['conflict_type'].title(), 27)
        ax.text(0.04, 0.80, strategy_name, fontsize=13, fontweight='bold', color=strategy_color)
        ax.text(0.96, 0.81, f"{self._event_index + 1} / {len(self.explanation_events)}",
                ha='right', fontsize=8.5, color='#68747E')
        ax.text(0.04, 0.68, related, fontsize=9.5, fontweight='bold', color='#1F2933')
        ax.text(0.04, 0.57, conflict_name, fontsize=8.2, color='#46535E')
        ax.plot([0.04, 0.96], [0.50, 0.50], color='#E4E8EB', linewidth=1)
        ax.text(0.04, 0.40, 'Action', fontsize=7.5, color='#7A858E')
        ax.text(0.28, 0.40, action_name, fontsize=8.5,
                fontweight='bold', color='#1F2933')
        ax.text(0.04, 0.29, 'Yield', fontsize=7.5, color='#7A858E')
        ax.text(0.28, 0.29, yield_name, fontsize=8.5,
                fontweight='bold', color='#1F2933')
        wait_text = '-'
        if event['wait_start'] is not None and event['wait_end'] is not None:
            try:
                wait_text = f"{float(event['wait_start']):.2f} - {float(event['wait_end']):.2f} s"
            except (TypeError, ValueError):
                pass
        ax.text(0.04, 0.18, 'Window', fontsize=7.5, color='#7A858E')
        ax.text(0.28, 0.18, wait_text, fontsize=8.6, color='#1F2933')
        ax.text(0.04, 0.07, f"Iter {event['iteration']}  |  effective {event['time']:.2f} s",
                fontsize=7.5, color='#68747E')

    @staticmethod
    def _compact_panel_text(value, max_chars):
        text = '-' if value is None else str(value)
        if len(text) <= max_chars:
            return text
        return text[:max(1, max_chars - 3)] + '...'

    def _update_local_view(self, t):
        if self.local_ax is None:
            return
        ax = self.local_ax
        ax.clear()
        ax.set_facecolor('white')
        agv_id = self._focus_agv
        ax.set_title(
            f'Local focus  /  AGV {agv_id}' if agv_id is not None else 'Local focus',
            loc='left', fontsize=9.5, fontweight='bold', color='#1F2933'
        )
        if agv_id is None:
            ax.text(0.5, 0.5, 'No active strategy', transform=ax.transAxes,
                    ha='center', va='center', fontsize=9, color='#68747E')
            ax.set_xticks([])
            ax.set_yticks([])
            return

        focus_node, focus_pos, focus_meta = self._interp_position(agv_id, t)
        if focus_pos is None:
            return
        fx, fy = focus_pos
        if focus_meta and focus_meta.get('state') == 'edge' and focus_meta.get('edge'):
            u, v = focus_meta['edge']
            position_text = f"On edge {self._node_display_name(u)} -> {self._node_display_name(v)}"
        else:
            position_text = f"At {self._node_display_name(focus_node)}"
        ax.text(0.99, 0.96, position_text, transform=ax.transAxes, ha='right', va='top',
                fontsize=7.2, color='#68747E')
        radius = 5.0
        local_segments = []
        for edge in self.topology_edges:
            u, v = int(edge['from']), int(edge['to'])
            x1, y1 = self._position_to_xy(u)
            x2, y2 = self._position_to_xy(v)
            if max(x1, x2) < fx - radius or min(x1, x2) > fx + radius:
                continue
            if max(y1, y2) < fy - radius or min(y1, y2) > fy + radius:
                continue
            local_segments.append([(x1, y1), (x2, y2)])
        ax.add_collection(LineCollection(local_segments, colors='#D5DBE0', linewidths=0.8))

        for other_id in self.agv_ids:
            _, pos, _ = self._interp_position(other_id, t)
            if pos is None:
                continue
            x, y = pos
            if abs(x - fx) > radius or abs(y - fy) > radius:
                continue
            is_focus = int(other_id) == int(agv_id)
            ax.scatter([x], [y], s=75, color='#D9363E' if is_focus else '#1677B8',
                       edgecolors='white', linewidths=1, zorder=4)
            ax.text(x, y + 0.35, str(other_id), fontsize=7, ha='center', color='#1F2933')

        ax.set_xlim(fx - radius, fx + radius)
        ax.set_ylim(fy - radius, fy + radius)
        ax.set_aspect('equal')
        ax.grid(alpha=0.12)
        ax.set_xticks([])
        ax.set_yticks([])

    def build_animation(self):
        self.fig = plt.figure(figsize=(16, 9), facecolor='#F4F6F8')
        grid = self.fig.add_gridspec(
            12, 16, left=0.008, right=0.985, top=0.94, bottom=0.13,
            wspace=0.5, hspace=0.45
        )
        self.ax = self.fig.add_subplot(grid[:, :12])
        self.status_ax = self.fig.add_subplot(grid[:3, 12:])
        self.event_ax = self.fig.add_subplot(grid[3:8, 12:])
        self.local_ax = self.fig.add_subplot(grid[8:, 12:])
        self.fig.text(0.035, 0.965, 'AGV PATH PLANNER', fontsize=11,
                      fontweight='bold', color='#44515C')
        self.fig.text(0.975, 0.965, 'EXECUTION MONITOR', fontsize=9,
                      ha='right', color='#68747E')
        self._time_text = self.fig.text(0.70, 0.965, '000.00 s', fontsize=10,
                                        ha='right', color='#53606B')

        # 固定窗口位置：左上角 (100, 50)
        try:
            mgr = plt.get_current_fig_manager()
            # TkAgg
            if hasattr(mgr, "window") and hasattr(mgr.window, "wm_geometry"):
                mgr.window.wm_geometry("+100+50")
            # QtAgg
            elif hasattr(mgr, "window") and hasattr(mgr.window, "setGeometry"):
                mgr.window.setGeometry(100, 50, 900, 1000)
        except Exception:
            pass

        self._draw_base_map()
        self._init_artists()
        self._update_dashboard(0.0)

        slider_ax = self.fig.add_axes([0.055, 0.075, 0.45, 0.025], facecolor='#E7EBEE')
        self.slider = Slider(
            slider_ax, 'Time', 0.0, float(self.max_time),
            valinit=0.0, valstep=self.dt, color='#1677B8'
        )
        self.slider.on_changed(self._on_slider_changed)

        selector_ax = self.fig.add_axes([0.565, 0.06, 0.08, 0.05])
        previous_ax = self.fig.add_axes([0.655, 0.06, 0.05, 0.05])
        next_ax = self.fig.add_axes([0.715, 0.06, 0.05, 0.05])
        mode_ax = self.fig.add_axes([0.775, 0.06, 0.065, 0.05])
        pause_ax = self.fig.add_axes([0.85, 0.06, 0.055, 0.05])
        speed_ax = self.fig.add_axes([0.915, 0.06, 0.055, 0.05])
        self.agv_selector = TextBox(
            selector_ax, 'AGV', initial='', color='white', hovercolor='#E7F0F6'
        )
        self.previous_event_button = Button(previous_ax, 'Prev', color='white', hovercolor='#E7F0F6')
        self.next_event_button = Button(next_ax, 'Next', color='white', hovercolor='#E7F0F6')
        self.mode_button = Button(mode_ax, 'Event', color='white', hovercolor='#E7F0F6')
        self.pause_button = Button(pause_ax, 'Pause', color='white', hovercolor='#E7F0F6')
        self.speed_button = Button(speed_ax, '1x', color='white', hovercolor='#E7F0F6')
        self.previous_event_button.on_clicked(lambda event: self._step_event(-1))
        self.next_event_button.on_clicked(lambda event: self._step_event(1))
        self.agv_selector.on_submit(self._select_agv_by_text)
        self.mode_button.on_clicked(self._cycle_view_mode)
        self.pause_button.on_clicked(self._toggle_pause)
        self.speed_button.on_clicked(self._cycle_speed)
        self.fig.canvas.mpl_connect('pick_event', self._on_agv_pick)

        self.anim = FuncAnimation(
            self.fig,
            self._update_frame,
            frames=len(self.time_points),
            interval=self._playback_intervals[self._speed_index],
            blit=False,
            repeat=False
        )
        return self.anim

    @staticmethod
    def _configure_ffmpeg():
        """Configure Matplotlib to use a system or imageio-provided FFmpeg."""
        executable = shutil.which('ffmpeg')
        if executable is None:
            try:
                import imageio_ffmpeg
                executable = imageio_ffmpeg.get_ffmpeg_exe()
            except (ImportError, RuntimeError) as exc:
                raise RuntimeError(
                    'MP4 export requires FFmpeg. Install project dependencies with '
                    '`pip install -r requirements.txt`, or install FFmpeg on PATH.'
                ) from exc
        mpl.rcParams['animation.ffmpeg_path'] = executable
        return executable

    def save_video(self, output_path, fps=20, dpi=100):
        """Render the current animation to an H.264 MP4 file."""
        if self.anim is None:
            self.build_animation()
        output_path = Path(output_path).expanduser().resolve()
        if output_path.suffix.lower() != '.mp4':
            raise ValueError('Animation video output must use the .mp4 extension')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._configure_ffmpeg()
        writer = FFMpegWriter(
            fps=max(1, int(fps)),
            codec='libx264',
            metadata={'title': 'AGV Path Planner Simulation'},
            extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart'],
        )
        print(f'[ANIMATION] Rendering MP4 video: {output_path}')
        self.anim.save(str(output_path), writer=writer, dpi=max(1, int(dpi)))
        print(f'[ANIMATION] Video saved: {output_path}')
        return output_path

    def _on_slider_changed(self, value):
        if self._slider_updating or not len(self.time_points):
            return
        frame = int(round(float(value) / self.dt))
        frame = max(0, min(frame, len(self.time_points) - 1))
        self._update_frame(frame)
        if self.fig is not None:
            self.fig.canvas.draw_idle()

    def _toggle_pause(self, _event):
        if self.anim is None:
            return
        self._paused = not self._paused
        if self._paused:
            self.anim.event_source.stop()
            self.pause_button.label.set_text('Play')
        else:
            self.anim.event_source.start()
            self.pause_button.label.set_text('Pause')

    def _cycle_speed(self, _event):
        if self.anim is None:
            return
        self._speed_index = (self._speed_index + 1) % len(self._playback_intervals)
        interval = self._playback_intervals[self._speed_index]
        self.anim.event_source.interval = interval
        labels = ['0.5x', '1x', '2x']
        self.speed_button.label.set_text(labels[self._speed_index])

    def _step_event(self, direction):
        if not self.explanation_events:
            return
        self._event_index = max(
            0, min(self._event_index + int(direction), len(self.explanation_events) - 1)
        )
        event = self.explanation_events[self._event_index]
        self._focus_agv = int(event['agv_id'])
        self._view_mode_index = 1
        self.mode_button.label.set_text('Event')
        if self.slider is not None:
            self.slider.set_val(float(event['time']))

    def _cycle_view_mode(self, _event):
        self._view_mode_index = (self._view_mode_index + 1) % len(self._view_modes)
        self.mode_button.label.set_text(self._view_modes[self._view_mode_index])
        if self.fig is not None:
            self.fig.canvas.draw_idle()

    def _on_agv_pick(self, event):
        agv_id = self._artist_to_agv.get(getattr(event, 'artist', None))
        if agv_id is None:
            return
        self._activate_agv_focus(int(agv_id))

    def _select_agv_by_text(self, value):
        text = str(value or '').strip().upper()
        if text.startswith('AGV'):
            text = text[3:].strip()
        try:
            agv_id = int(text)
        except (TypeError, ValueError):
            agv_id = None

        if agv_id not in self.agv_ids:
            if self.agv_selector is not None:
                self.agv_selector.ax.set_facecolor('#FDECEC')
                self.agv_selector.text_disp.set_color('#B4232B')
            if self.fig is not None:
                self.fig.canvas.draw_idle()
            return

        if self.agv_selector is not None:
            self.agv_selector.ax.set_facecolor('white')
            self.agv_selector.text_disp.set_color('#1F2933')
        self._activate_agv_focus(agv_id)

    def _activate_agv_focus(self, agv_id):
        self._focus_agv = int(agv_id)
        self._view_mode_index = 2
        if self.mode_button is not None:
            self.mode_button.label.set_text('AGV')
        if self.slider is not None and len(self.time_points):
            frame = int(round(float(self.slider.val) / self.dt))
            frame = max(0, min(frame, len(self.time_points) - 1))
            self._update_frame(frame)
        if self.fig is not None:
            self.fig.canvas.draw_idle()

    def show(self, video_path=None, fps=20, dpi=100, display=True):
        """Build the animation, optionally save it as MP4, and optionally display it."""
        self.build_animation()
        saved_path = None
        if video_path is not None:
            saved_path = self.save_video(video_path, fps=fps, dpi=dpi)
        if display:
            plt.show()
        elif self.fig is not None:
            plt.close(self.fig)
        return saved_path
