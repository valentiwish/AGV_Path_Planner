import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np







class InputHandler:
    """读取算法本地配置文件并构造内部矩阵数据。"""

    def __init__(
            self,
            config_dir=None,
    ):
        # 仅作为默认值（当map_info缺失时使用）
        self.grid_rows = 20
        self.grid_cols = 10
        self.config_dir = os.path.abspath(
            config_dir or os.path.join(os.path.dirname(__file__), "configs")
        )

    def get_input(self):
        """读取本地配置并返回算法内部三元组。"""
        # 1. 读取地图配置
        with open(os.path.join(self.config_dir, "map_config.json"), 'r', encoding='utf-8') as f:
            map_config = json.load(f)

        # 2. 读取机器人配置
        with open(os.path.join(self.config_dir, "robots_config.json"), 'r', encoding='utf-8') as f:
            robots_config = json.load(f)

        # 3. 读取任务配置
        with open(os.path.join(self.config_dir, "tasks_config.json"), 'r', encoding='utf-8') as f:
            tasks_config = json.load(f)

        # 4. 提取地图参数（可扩展：由配置驱动）
        map_info = map_config.get("map_info", {})
        robots_data = robots_config.get("robots", [])
        tasks_data = tasks_config.get("tasks", [])

        topology_path = map_config.get("topology_json") or map_info.get("topology_json")
        if topology_path:
            map_data = self._build_topology_map(self._resolve_config_path(topology_path), map_info)
            self._normalize_named_sites(robots_data, tasks_data, map_data)
            return robots_data, tasks_data, map_data

        data_files = map_config.get("data_files", {})

        rows = int(map_info.get("rows", self.grid_rows))
        cols = int(map_info.get("cols", self.grid_cols))
        total_positions = rows * cols

        # 5. 读取可达矩阵（N×N）
        reachable_path = self._resolve_config_path(data_files.get("reachable_matrix"))
        reachable = self._read_matrix_file(reachable_path, total_positions, total_positions, int)

        # 6. 读取距离矩阵（N×N）
        distance_path = self._resolve_config_path(data_files.get("distance_matrix"))
        distance = self._read_matrix_file(distance_path, total_positions, total_positions, float)

        # 7. 读取区域ID矩阵（rows×cols）
        region_ids_path = self._resolve_config_path(data_files.get("region_ids"))
        region_ids = self._read_grid_file(region_ids_path, rows, cols, int)

        # 8. 读取管控区域ID矩阵（rows×cols）
        control_region_ids_path = self._resolve_config_path(data_files.get("control_region_ids"))
        control_region_ids = self._read_grid_file(control_region_ids_path, rows, cols, int)

        # 9. 读取禁区ID矩阵（rows×cols）
        forbidden_zone_ids_path = self._resolve_config_path(data_files.get("forbidden_zone_ids"))
        forbidden_zone_ids = self._read_grid_file(forbidden_zone_ids_path, rows, cols, int)

        # 10. 读取节点启用状态（rows×cols）
        node_enabled_path = self._resolve_config_path(data_files.get("node_enabled"))
        node_enabled = self._read_grid_file(node_enabled_path, rows, cols, int)

        # 11. 读取边启用状态（N×N）
        edge_enabled_path = self._resolve_config_path(data_files.get("edge_enabled"))
        edge_enabled = self._read_matrix_file(edge_enabled_path, total_positions, total_positions, int)

        map_data = {
            'rows': rows,
            'cols': cols,
            'node_count': total_positions,
            'directed': map_info.get("directed", True),
            'source_type': 'matrix_files',

            # 图结构基础数据
            'reachable': reachable,
            'distance': distance,

            # 区域类矩阵（保持矩阵形态，不在输入模块做映射）
            'region_ids': region_ids,
            'control_region_ids': control_region_ids,
            'forbidden_zone_ids': forbidden_zone_ids,

            # 可用性矩阵
            'node_enabled': node_enabled,
            'edge_enabled': edge_enabled
        }

        return robots_data, tasks_data, map_data

    def _resolve_config_path(self, filepath):
        """Resolve legacy file references relative to their config directory."""
        if filepath is None or os.path.isabs(filepath):
            return filepath
        return os.path.normpath(os.path.join(self.config_dir, filepath))

    def _build_topology_map(self, topology_path, map_info):
        """Convert the real topology JSON into the matrix map shape used now."""
        topology_path = self._resolve_path(topology_path)
        with open(topology_path, 'r', encoding='utf-8') as f:
            edges_raw = json.load(f)

        if not isinstance(edges_raw, list):
            raise ValueError("topology_json must contain a list of edge objects")

        node_names = []
        seen_nodes = set()
        normalized_edges = []

        for i, edge in enumerate(edges_raw):
            if not isinstance(edge, dict):
                raise ValueError(f"Invalid topology edge at index {i}: expected object")

            start = str(edge.get("startPoint", "")).strip()
            end = str(edge.get("endPoint", "")).strip()
            if not start or not end:
                raise ValueError(f"Invalid topology edge at index {i}: missing startPoint/endPoint")

            try:
                length = float(edge.get("curveLength"))
            except (TypeError, ValueError):
                raise ValueError(f"Invalid topology edge {start}->{end}: curveLength is not numeric")

            if length <= 0:
                raise ValueError(f"Invalid topology edge {start}->{end}: curveLength must be positive")

            group = str(edge.get("groupName", "")).strip()
            normalized_edges.append({
                "start": start,
                "end": end,
                "distance": length,
                "group": group
            })

            for name in (start, end):
                if name not in seen_nodes:
                    seen_nodes.add(name)
                    node_names.append(name)

        node_names = sorted(node_names, key=self._natural_sort_key)
        node_id_by_name = {name: idx for idx, name in enumerate(node_names)}
        node_count = len(node_names)

        rows, cols = 1, node_count

        reachable = np.zeros((node_count, node_count), dtype=int)
        distance = np.zeros((node_count, node_count), dtype=float)
        edge_enabled = np.zeros((node_count, node_count), dtype=int)
        topology_edges = []

        for edge in normalized_edges:
            u = node_id_by_name[edge["start"]]
            v = node_id_by_name[edge["end"]]
            d = float(edge["distance"])

            if reachable[u, v] == 0 or d < distance[u, v]:
                reachable[u, v] = 1
                distance[u, v] = d
                edge_enabled[u, v] = 1

            topology_edges.append({
                "from": u,
                "to": v,
                "from_name": edge["start"],
                "to_name": edge["end"],
                "distance": d,
                "group": edge["group"]
            })

        node_positions = self._build_topology_layout(node_count, topology_edges)

        return {
            'rows': rows,
            'cols': cols,
            'node_count': node_count,
            'directed': map_info.get("directed", True),
            'source_type': 'topology_json',
            'source_path': topology_path,
            'layout_type': 'topology_tree',
            'area_source': 'topology_json_default_none',
            'reachable': reachable,
            'distance': distance,
            'region_ids': np.zeros((rows, cols), dtype=int),
            'control_region_ids': np.zeros((rows, cols), dtype=int),
            'forbidden_zone_ids': np.zeros((rows, cols), dtype=int),
            'node_enabled': np.ones((rows, cols), dtype=int),
            'edge_enabled': edge_enabled,
            'node_names': node_names,
            'node_id_by_name': node_id_by_name,
            'node_types': {idx: self._infer_node_type(name) for idx, name in enumerate(node_names)},
            'node_positions': node_positions,
            'topology_edges': topology_edges
        }

    def _normalize_named_sites(self, robots_data, tasks_data, map_data):
        """Allow configs to use station names while algorithms keep numeric ids."""
        node_id_by_name = map_data.get("node_id_by_name", {})

        def convert(value, field_name):
            if isinstance(value, str):
                name = value.strip()
                if name not in node_id_by_name:
                    raise ValueError(f"Unknown site name in {field_name}: {name}")
                return int(node_id_by_name[name])
            return value

        for robot in robots_data:
            if "current_site" in robot:
                robot["current_site"] = convert(robot.get("current_site"), "robots.current_site")

        for task in tasks_data:
            if "start" in task:
                task["start"] = convert(task.get("start"), "tasks.start")
            if "goal" in task:
                task["goal"] = convert(task.get("goal"), "tasks.goal")
            if "waypoints" in task:
                task["waypoints"] = [
                    convert(wp, "tasks.waypoints") for wp in (task.get("waypoints") or [])
                ]

    def _build_topology_layout(self, node_count, topology_edges):
        """Create relative display coordinates from the topology itself."""
        if node_count <= 0:
            return {}

        graph = defaultdict(dict)
        for edge in topology_edges:
            u = int(edge["from"])
            v = int(edge["to"])
            d = float(edge["distance"])
            old = graph[u].get(v)
            if old is None or d < old:
                graph[u][v] = d
                graph[v][u] = d

        if not graph:
            return {idx: (0.0, float(idx)) for idx in range(node_count)}

        start = min(graph.keys())
        a, _, _ = self._farthest_node(start, graph)
        b, _, parent = self._farthest_node(a, graph)
        main_path = self._reconstruct_path(a, b, parent)
        if not main_path:
            main_path = [a]

        positions = {}
        x = 0.0
        positions[main_path[0]] = (0.0, 0.0)
        for u, v in zip(main_path, main_path[1:]):
            x += self._display_edge_length(graph[u][v])
            positions[v] = (0.0, x)

        main_set = set(main_path)
        branch_sign = 1
        for root in main_path:
            branch_neighbors = sorted(
                [nb for nb in graph[root] if nb not in main_set],
                key=lambda n: (-len(graph[n]), n)
            )
            for nb in branch_neighbors:
                if nb in positions:
                    continue
                self._layout_branch(
                    node=nb,
                    parent=root,
                    root=root,
                    graph=graph,
                    positions=positions,
                    main_set=main_set,
                    sign=branch_sign,
                    depth=self._display_edge_length(graph[root][nb])
                )
                branch_sign *= -1

        for idx in range(node_count):
            positions.setdefault(idx, (0.0, float(idx)))

        return {idx: (float(pos[0]), float(pos[1])) for idx, pos in positions.items()}

    @staticmethod
    def _display_edge_length(length):
        """Return display-only spacing; algorithm distances stay unchanged."""
        try:
            value = float(length)
        except Exception:
            value = 1.0
        return max(0.85, min(value, 4.5))

    def _layout_branch(self, node, parent, root, graph, positions, main_set, sign, depth):
        root_y, root_x = positions[root]
        positions[node] = (root_y + sign * depth, root_x)

        children = sorted([nb for nb in graph[node] if nb != parent and nb not in main_set])
        lateral_step = 0.35
        offset0 = -lateral_step * (len(children) - 1) / 2.0
        for i, child in enumerate(children):
            if child in positions:
                continue
            child_depth = depth + self._display_edge_length(graph[node][child])
            self._layout_branch(
                node=child,
                parent=node,
                root=root,
                graph=graph,
                positions=positions,
                main_set=main_set,
                sign=sign,
                depth=child_depth
            )
            child_y, child_x = positions[child]
            positions[child] = (child_y, child_x + offset0 + lateral_step * i)

    def _farthest_node(self, start, graph):
        dist = {start: 0.0}
        parent = {start: None}
        stack = [start]

        while stack:
            u = stack.pop()
            for v, w in graph[u].items():
                if v in dist:
                    continue
                dist[v] = dist[u] + float(w)
                parent[v] = u
                stack.append(v)

        farthest = max(dist, key=lambda n: (dist[n], -n))
        return farthest, dist[farthest], parent

    @staticmethod
    def _reconstruct_path(start, end, parent):
        if end not in parent:
            return []
        path = []
        cur = end
        while cur is not None:
            path.append(cur)
            if cur == start:
                break
            cur = parent.get(cur)
        path.reverse()
        return path if path and path[0] == start else []

    @staticmethod
    def _infer_node_type(node_name):
        match = re.match(r"^([A-Za-z]+)", str(node_name))
        return match.group(1).upper() if match else "UNKNOWN"

    @staticmethod
    def _natural_sort_key(value):
        parts = re.split(r"(\d+)", str(value))
        return [int(p) if p.isdigit() else p.upper() for p in parts]

    @staticmethod
    def _resolve_path(filepath):
        if os.path.isabs(filepath):
            return filepath
        return os.path.normpath(os.path.join(os.getcwd(), filepath))

    def _read_matrix_file(self, filepath, rows, _cols, dtype):
        """读取 rows×cols 矩阵文件（按空白符分隔）"""
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        matrix = []
        for i, line in enumerate(lines):
            if i >= rows:
                break
            values = list(map(dtype, line.strip().split()))
            matrix.append(values)

        return np.array(matrix, dtype=dtype)

    def _read_grid_file(self, filepath, rows, _cols, dtype):
        """读取 rows×cols 网格文件（按空白符分隔）"""
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        matrix = []
        for i, line in enumerate(lines):
            if i >= rows:
                break
            values = list(map(dtype, line.strip().split()))
            matrix.append(values)

        return np.array(matrix, dtype=dtype)






