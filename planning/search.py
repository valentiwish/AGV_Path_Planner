import numpy as np
import heapq
from typing import List, Tuple, Dict


class NoPathError(ValueError):
    """No executable route under the current map constraints."""


class DirectedNeighbors:
    """Immutable edge data for one parsed topology. Dynamic masks remain per search."""

    __slots__ = ("forward", "reverse", "minimum")

    def __init__(self, topology):
        forward = [[] for _ in topology.keys]
        reverse = [[] for _ in topology.keys]
        minimum = float("inf")
        for (u, v), lengths in sorted(topology.lengths.items()):
            if u == v:
                continue
            cost = float(min(lengths))
            forward[u].append((v, cost))
            reverse[v].append(u)
            minimum = min(minimum, cost)
        self.forward = tuple(map(tuple, forward))
        self.reverse = tuple(map(tuple, reverse))
        # Zero-cost virtual edges make a positive per-hop bound inadmissible.
        self.minimum = minimum if np.isfinite(minimum) else 0.0

    def __deepcopy__(self, memo):
        return self


class AStarPlanner:
    """
    优化版 A* 路径规划器（保持原接口不变）
    主要优化点：
    1) 预构建静态邻接表，避免搜索过程中反复 np.where 扫描整行
    2) 预计算 index -> (row, col)，减少频繁整除/取模
    3) 启发函数缩放：曼哈顿距离 * 全局最小正边权（更贴合非单位边权）
    4) A* 弹出节点时增加“过期堆项”过滤，减少无效扩展
    """

    def __init__(self, map_data: Dict):
        """初始化路径规划器"""
        self.rows, self.cols = map_data['rows'], map_data['cols']
        self.total_positions = self.rows * self.cols
        self.reachable, self.distance = map_data['reachable'], map_data['distance']
        self.region_ids = map_data['region_ids']
        self.control_region_ids = map_data['control_region_ids']
        self.node_enabled = map_data['node_enabled']
        self.edge_enabled = map_data['edge_enabled']
        rules = map_data.get('station_rules')
        self.no_transit = rules.no_transit if rules else frozenset()
        graph = map_data.get('directed_neighbors')
        if graph is None:
            self._heuristic_scale = self._compute_min_positive_edge_cost()
            self._static_neighbors = self._build_static_neighbors()
            self._reverse_static_neighbors = self._build_reverse_static_neighbors()
        else:
            self._heuristic_scale = graph.minimum
            self._static_neighbors = graph.forward
            self._reverse_static_neighbors = graph.reverse
        self._hop_heuristic_cache = {}
        self._enabled_neighbor_cache: Dict[int, List[Tuple[int, float]]] = {}

    def _compute_min_positive_edge_cost(self) -> float:
        """计算全图最小正边权，用于缩放启发函数"""
        # 仅在可达边中寻找正权
        mask = (self.reachable == 1) & (self.distance > 0)
        if not np.any(mask):
            return 1.0
        min_cost = float(np.min(self.distance[mask]))
        # 防御性处理
        if min_cost <= 0 or not np.isfinite(min_cost):
            return 1.0
        return min_cost

    def _build_static_neighbors(self) -> List[List[Tuple[int, float]]]:
        """
        预构建静态邻接表：
        每个节点只保留 reachable==1 且 distance>=0 的候选邻居
        """
        neighbors = [[] for _ in range(self.total_positions)]

        for from_idx in range(self.total_positions):
            # 找到可达节点（有向）
            reachable_indices = np.where(self.reachable[from_idx, :] == 1)[0]
            arr = []
            for to_idx in reachable_indices:
                if to_idx == from_idx:
                    continue
                d = float(self.distance[from_idx, to_idx])
                if d < 0:
                    continue
                arr.append((int(to_idx), d))
            neighbors[from_idx] = arr

        return neighbors

    def _build_reverse_static_neighbors(self) -> List[List[int]]:
        """Build reverse adjacency for directed hop-count lower bounds."""
        reverse_neighbors = [[] for _ in range(self.total_positions)]
        for from_idx, neighbors in enumerate(self._static_neighbors):
            for to_idx, _ in neighbors:
                reverse_neighbors[int(to_idx)].append(int(from_idx))
        return reverse_neighbors

    def position_to_index(self, row: int, col: int) -> int:
        """将行列坐标转换为位置索引"""
        return row * self.cols + col

    def index_to_position(self, index: int) -> Tuple[int, int]:
        """将位置索引转换为行列坐标"""
        return divmod(index, self.cols)

    def manhattan_distance(self, index1: int, index2: int) -> float:
        """
        可采纳拓扑启发函数：
        到目标的最少有向边数 * 全图最小正边权。
        该值来自真实拓扑边，且不会超过真实最短路径代价。
        """
        if index1 == index2:
            return 0.0

        hops_to_goal = self._hop_heuristic_cache.get(index2)
        if hops_to_goal is None:
            hops_to_goal = self._compute_min_hops_to_goal(index2)
            self._hop_heuristic_cache[index2] = hops_to_goal

        hops = hops_to_goal.get(index1)
        if hops is None:
            return 0.0
        return float(hops) * float(self._heuristic_scale)

    def _compute_min_hops_to_goal(self, goal_index: int) -> Dict[int, int]:
        dist = {int(goal_index): 0}
        queue = [int(goal_index)]
        head = 0

        while head < len(queue):
            current = queue[head]
            head += 1
            for pred in self._reverse_static_neighbors[current]:
                if pred in dist:
                    continue
                dist[pred] = dist[current] + 1
                queue.append(pred)

        return dist

    def is_position_valid(self, row: int, col: int) -> bool:
        """检查坐标是否在有效范围内"""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_node_enabled_by_index(self, index: int) -> bool:
        """通过索引检查节点是否启用"""
        row, col = divmod(index, self.cols)
        return bool(self.node_enabled[row, col])

    def is_edge_enabled(self, from_index: int, to_index: int) -> bool:
        """检查从from_index到to_index的边是否启用（有向）"""
        return bool(self.edge_enabled[from_index, to_index])

    def is_reachable(self, from_index: int, to_index: int) -> bool:
        """检查从from_index到to_index是否可达（有向）"""
        return bool(self.reachable[from_index, to_index])

    def get_edge_distance(self, from_index: int, to_index: int) -> float:
        """获取从from_index到to_index的距离（有向）"""
        return float(self.distance[from_index, to_index])

    def get_neighbors(self, current_index: int) -> List[Tuple[int, float]]:
        """
        获取当前节点的有效邻居节点
        优化：基于静态邻接表，仅做动态过滤（node_enabled / edge_enabled）
        """
        cached = self._enabled_neighbor_cache.get(current_index)
        if cached is not None:
            return cached

        neighbors = []
        for target_index, move_cost in self._static_neighbors[current_index]:
            # 检查目标节点是否启用
            if not self.is_node_enabled_by_index(target_index):
                continue

            # 检查有向边是否启用
            if not self.is_edge_enabled(current_index, target_index):
                continue

            neighbors.append((target_index, move_cost))

        self._enabled_neighbor_cache[current_index] = neighbors
        return neighbors

    def invalidate_enabled_neighbor_cache(self):
        """Invalidate neighbors after a direct dynamic-map update."""
        self._enabled_neighbor_cache.clear()

    def find_path(self, start_index: int, goal_index: int) -> Tuple[List[int], float, int]:
        """使用A*算法寻找从起点到目标点的最短路径"""

        # 检查起点和目标点是否启用
        if not self.is_node_enabled_by_index(start_index):
            start_row, start_col = self.index_to_position(start_index)
            raise NoPathError(f"起点位置({start_row},{start_col})被禁用")

        if not self.is_node_enabled_by_index(goal_index):
            goal_row, goal_col = self.index_to_position(goal_index)
            raise NoPathError(f"目标位置({goal_row},{goal_col})被禁用")

        # Even a zero-distance request must have an enabled endpoint.
        if start_index == goal_index:
            return [start_index], 0.0, 0

        # 开放列表： (f_score, index, g_score)
        open_set = []
        closed_set = set()

        g_scores = {start_index: 0.0}
        f_start = self.manhattan_distance(start_index, goal_index)
        heapq.heappush(open_set, (f_start, start_index, 0.0))

        came_from = {}
        explored_count = 0

        while open_set:
            current_f, current_index, current_g = heapq.heappop(open_set)

            # 过滤“过期堆项”
            # 若该堆项的g比当前最佳g大，则说明已被更优路径更新，跳过
            best_g = g_scores.get(current_index, float('inf'))
            if current_g > best_g:
                continue

            if current_index in closed_set:
                continue

            closed_set.add(current_index)
            explored_count += 1

            # 到达目标
            if current_index == goal_index:
                path = []
                node = current_index
                while node != start_index:
                    path.append(node)
                    node = came_from[node]
                path.append(start_index)
                path.reverse()
                return path, g_scores[current_index], explored_count

            if current_index != start_index and current_index in self.no_transit:
                continue
            # 扩展邻居
            for neighbor_index, move_cost in self.get_neighbors(current_index):
                if neighbor_index in closed_set:
                    continue

                tentative_g = g_scores[current_index] + move_cost

                if tentative_g < g_scores.get(neighbor_index, float('inf')):
                    came_from[neighbor_index] = current_index
                    g_scores[neighbor_index] = tentative_g
                    f_score = tentative_g + self.manhattan_distance(neighbor_index, goal_index)
                    heapq.heappush(open_set, (f_score, neighbor_index, tentative_g))

        # 无路径
        start_row, start_col = self.index_to_position(start_index)
        goal_row, goal_col = self.index_to_position(goal_index)
        raise NoPathError(f"未找到从起点({start_row},{start_col})到目标({goal_row},{goal_col})的路径")

    def find_path_with_waypoints(self, start_index: int, goal_index: int,
                                 waypoint_indices: List[int]) -> Tuple[List[int], float, int]:
        """规划经过多个路径点的路径"""

        all_points = [start_index] + waypoint_indices + [goal_index]

        if len(all_points) == 2:
            return self.find_path(start_index, goal_index)

        full_path = []
        total_cost = 0.0
        total_explored = 0

        for i in range(len(all_points) - 1):
            segment_start = all_points[i]
            segment_goal = all_points[i + 1]

            try:
                segment_path, segment_cost, segment_explored = self.find_path(segment_start, segment_goal)

                if i == 0:
                    full_path.extend(segment_path)
                else:
                    full_path.extend(segment_path[1:])  # 去重连接点

                total_cost += segment_cost
                total_explored += segment_explored

            except NoPathError as e:
                raise NoPathError(f"第{i + 1}段路径规划失败: {e}")

        return full_path, total_cost, total_explored

    def find_path_for_task(self, task: Dict) -> Tuple[List[int], float, int]:
        start_index = task['start']
        goal_index = task['goal']
        waypoint_indices = task.get('waypoints', [])

        return self.find_path_with_waypoints(start_index, goal_index, waypoint_indices)

    def get_path_coordinates(self, path_indices: List[int]) -> List[List[int]]:
        """将路径索引转换为坐标列表"""
        path_coords = []
        for index in path_indices:
            row, col = self.index_to_position(index)
            path_coords.append([row, col])
        return path_coords

    def get_path_distance(self, path_indices: List[int]) -> float:
        """计算路径的总距离"""
        if len(path_indices) < 2:
            return 0.0

        total_distance = 0.0
        for i in range(len(path_indices) - 1):
            from_index = path_indices[i]
            to_index = path_indices[i + 1]
            total_distance += self.get_edge_distance(from_index, to_index)

        return total_distance

    def update_node_enabled(self, row: int, col: int, enabled: bool):
        """更新节点启用状态"""
        self.node_enabled[row, col] = enabled
        self.invalidate_enabled_neighbor_cache()

    def update_edge_enabled(self, from_row: int, from_col: int, to_row: int, to_col: int, enabled: bool):
        """更新边启用状态"""
        from_index = self.position_to_index(from_row, from_col)
        to_index = self.position_to_index(to_row, to_col)
        self.edge_enabled[from_index, to_index] = enabled
        self.invalidate_enabled_neighbor_cache()

    def update_node_enabled_by_index(self, index: int, enabled: bool):
        """通过索引更新节点启用状态"""
        row, col = self.index_to_position(index)
        self.update_node_enabled(row, col, enabled)

    def update_edge_enabled_by_index(self, from_index: int, to_index: int, enabled: bool):
        """通过索引更新边启用状态"""
        self.edge_enabled[from_index, to_index] = enabled
        self.invalidate_enabled_neighbor_cache()

    def get_reachable_neighbors(self, index: int) -> List[int]:
        """获取从指定节点出发的可达邻居节点索引列表（仅调试用）"""
        # 保持原语义：仅依据reachable，不考虑enabled与distance
        return [idx for idx in np.where(self.reachable[index, :] == 1)[0] if idx != index]

    def get_edge_info(self, from_index: int, to_index: int) -> Dict:
        """获取边的详细信息（用于调试）"""
        return {
            'from_position': self.index_to_position(from_index),
            'to_position': self.index_to_position(to_index),
            'reachable': bool(self.reachable[from_index, to_index]),
            'node_enabled_from': self.is_node_enabled_by_index(from_index),
            'node_enabled_to': self.is_node_enabled_by_index(to_index),
            'edge_enabled': bool(self.edge_enabled[from_index, to_index]),
            'distance': float(self.distance[from_index, to_index])
        }

    def validate_path(self, path_indices: List[int]) -> bool:
        """验证路径是否有效"""
        if len(path_indices) < 2:
            return True

        for i in range(len(path_indices) - 1):
            from_index = path_indices[i]
            to_index = path_indices[i + 1]

            if not self.is_node_enabled_by_index(from_index):
                return False
            if not self.is_node_enabled_by_index(to_index):
                return False

            if not self.is_reachable(from_index, to_index):
                return False

            if not self.is_edge_enabled(from_index, to_index):
                return False

            if self.get_edge_distance(from_index, to_index) < 0:
                return False

        return True
