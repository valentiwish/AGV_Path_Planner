import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, ArrowStyle
from timeline_engine import parse_replan_semantics
from algorithm_logging import algorithm_log

def _wait_slices(duration: float) -> List[float]:
    whole = int(np.floor(float(duration) + 1e-9))
    result = [1.0] * whole
    remainder = float(duration) - whole
    if remainder > 1e-9:
        result.append(remainder)
    return result

class OutputModule:
    """输出模块，显示所有AGV路径和每个AGV的详细路径"""

    def __init__(self, map_data: Dict, tasks_data: List[Dict], path_results: Dict, agv_to_task: Dict = None):
        """
        初始化输出模块
        """
        self.map_data = map_data
        self.tasks_data = tasks_data
        self.path_results = path_results
        self.replan_results = {}
        self.iteration_logs = []
        self.conflicts = []
        self.replan_results_raw = None
        self.agv_to_task = agv_to_task or {}
        self.task_to_agv = {task_id: agv_id for agv_id, task_id in self.agv_to_task.items()}

        # 地图信息
        self.rows = map_data.get('rows', 20)
        self.cols = map_data.get('cols', 10)

        # 获取距离矩阵
        self.distance_matrix = map_data.get('distance', np.zeros((200, 200)))

        # 获取管控区域信息
        self.control_region_ids = map_data.get('control_region_ids', np.zeros((20, 10)))
        self.node_positions = {
            int(k): tuple(v) for k, v in (map_data.get("node_positions") or {}).items()
        }
        self.node_names = list(map_data.get("node_names", []) or [])

        # 增强的颜色设置
        self.task_colors = [
            '#FF0000', '#00FF00', '#0000FF', '#FF00FF', '#00FFFF',
            '#FF9900', '#9900FF', '#00CC99', '#FF6600', '#6600FF',
            '#CC0000', '#00CC00', '#0000CC', '#CC00CC', '#00CCCC',
            '#FFCC00', '#CC00FF', '#00FFCC', '#FF0066', '#66FF00'
        ]

        # 管控区域颜色
        self.control_region_colors = {
            1: '#FFCCCC', 2: '#CCFFCC', 3: '#CCCCFF', 4: '#FFFFCC', 5: '#FFCCFF',
            6: '#E0E0E0', 7: '#CCFFFF', 8: '#FFE5CC', 9: '#E5CCFF', 10: '#CCFFE5'
        }

    def position_to_index(self, row: int, col: int) -> int:
        """将行列坐标转换为位置索引"""
        return row * self.cols + col

    def get_edge_distance(self, from_index: int, to_index: int) -> float:
        """获取从from_index到to_index的实际距离"""
        return float(self.distance_matrix[from_index, to_index])

    def is_symmetric_edge(self, from_index: int, to_index: int, tolerance: float = 1e-6) -> bool:
        """检查边是否对称（从i到j的距离等于从j到i的距离）"""
        forward = self.distance_matrix[from_index, to_index]
        backward = self.distance_matrix[to_index, from_index]
        return abs(forward - backward) < tolerance

    def build_rms_execution_paths(self, timeline_engine) -> Dict:
        """Build RMS next-two-step execution paths without mutating planner state.

        RMS locks the next two path steps.  Strategy edges therefore repeat
        their destination once, while a node with extra waiting time is emitted
        once per remaining second so RMS queue length exposes wait progress.
        """
        context = self.map_data.get("rms_context", {}) or {}
        robot_names = context.get("robot_name_by_agv_id", {}) or {}
        groups = context.get("group_by_agv_id", {}) or {}
        node_keys = list(self.map_data.get("node_keys", []) or [])
        result = []

        def node_identity(node_id, fallback_group):
            node_id = int(node_id)
            if 0 <= node_id < len(node_keys):
                group_name, station_name = node_keys[node_id]
                return str(group_name), str(station_name)
            if 0 <= node_id < len(self.node_names):
                return str(fallback_group or ""), str(self.node_names[node_id])
            return str(fallback_group or ""), str(node_id)

        for agv_id, timeline in sorted(timeline_engine.timelines.items()):
            path = list(timeline.path)
            if not path:
                continue

            fallback_group = groups.get(int(agv_id), "")
            strategy_edges = {
                int(index) for index in (timeline.strategy_edge_indices or set())
                if 0 <= int(index) < len(path) - 1
            }
            waits = {}
            for index in range(len(path)):
                wait_duration = max(
                    0.0,
                    float(timeline.leave_times[index])
                    - float(timeline.arrival_times[index])
                    - float(timeline.node_stay_time),
                )
                if wait_duration > 1e-9:
                    waits[index] = wait_duration

            output_nodes = [int(path[0])]
            output_lengths = []
            index = 0
            while index < len(path):
                node = int(path[index])
                run_end = index
                while run_end + 1 < len(path) and int(path[run_end + 1]) == node:
                    run_end += 1
                run_length = run_end - index + 1
                wait_duration = max(
                    (float(waits.get(run_index, 0.0)) for run_index in range(index, run_end + 1)),
                    default=0.0,
                )
                if run_length != 1:
                    raise ValueError(
                        f"AGV{agv_id} internal path contains {run_length} repeated occurrences at node {node}"
                    )
                if wait_duration > 1e-9:
                    # A previous strategy-edge marker at this same destination
                    # is the wait anchor, not an additional fifth occurrence.
                    if (
                        len(output_nodes) >= 2
                        and output_nodes[-1] == node
                        and output_nodes[-2] == node
                        and output_lengths
                        and abs(float(output_lengths[-1])) <= 1e-12
                    ):
                        output_nodes.pop()
                        output_lengths.pop()
                    slices = _wait_slices(wait_duration)
                    output_nodes.extend([node] * len(slices))
                    output_lengths.extend(slices)

                next_index = run_end + 1
                if next_index >= len(path):
                    break
                next_node = int(path[next_index])
                output_nodes.append(next_node)
                output_lengths.append(self.get_edge_distance(node, next_node))
                if run_end in strategy_edges:
                    output_nodes.append(next_node)
                    output_lengths.append(0.0)
                index = next_index

            edges = []
            station_path = []
            for node in output_nodes:
                _, station = node_identity(node, fallback_group)
                station_path.append(station)
            for index, length in enumerate(output_lengths):
                edge_group, start_station = node_identity(output_nodes[index], fallback_group)
                _, end_station = node_identity(output_nodes[index + 1], edge_group)
                edges.append({
                    "groupName": edge_group,
                    "startPoint": start_station,
                    "endPoint": end_station,
                    "curveLength": float(length),
                })

            result.append({
                "agvId": int(agv_id),
                "robotName": robot_names.get(int(agv_id), f"AGV{agv_id}"),
                "groupName": str(fallback_group),
                "stationPath": station_path,
                "pathList": edges,
            })

        return {"data": result}

    def visualize(self):
        """生成可视化：一张总图 + 每个AGV的详细路径图"""
        # 第一张图：所有AGV路径网格图
        fig1 = plt.figure(figsize=(20, 16))
        ax1 = plt.gca()
        self._visualize_all_paths(ax1)
        plt.tight_layout()
        plt.show()

        # 第二组图：为每个AGV单独绘制详细路径图
        self._visualize_individual_agv_paths()

    def _visualize_all_paths(self, ax):
        """可视化所有AGV的路径"""
        ax.set_title("All AGV Paths on Grid Map",
                     fontsize=20, fontweight='bold')

        # 设置坐标轴范围
        ax.set_xlim(-0.5, self.cols - 0.5)
        ax.set_ylim(-0.5, self.rows - 0.5)
        ax.invert_yaxis()  # 使(0,0)在左上角

        # 绘制网格线
        for i in range(self.rows + 1):
            ax.axhline(i, color='gray', linewidth=0.8, alpha=0.4)
        for j in range(self.cols + 1):
            ax.axvline(j, color='gray', linewidth=0.8, alpha=0.4)

        # 绘制管控区域背景
        for i in range(self.rows):
            for j in range(self.cols):
                region_id = int(self.control_region_ids[i, j])
                if region_id != 0 and region_id in self.control_region_colors:
                    rect = patches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                             facecolor=self.control_region_colors[region_id],
                                             edgecolor='gray', linewidth=1, alpha=0.6)
                    ax.add_patch(rect)

                    ax.text(j, i, f'C{region_id}',
                            ha='center', va='center',
                            fontsize=9, fontweight='bold', color='black')

        # 绘制每个节点
        for i in range(self.rows):
            for j in range(self.cols):
                node_enabled = self.map_data.get('node_enabled', np.ones((20, 10)))[i, j]

                if node_enabled == 0:
                    ax.plot(j, i, 'x', markersize=15, color='red',
                            markeredgewidth=3, alpha=0.8)
                else:
                    ax.plot(j, i, 'o', markersize=10,
                            color='#1E90FF', markeredgecolor='black',
                            markeredgewidth=1, alpha=0.9)

        # 绘制所有AGV的路径
        for task in self.tasks_data:
            task_id = task.get('id')
            if task_id in self.path_results:
                path_info = self.path_results[task_id]
                path = path_info.get('path', [])

                if len(path) > 1:
                    # 选择颜色
                    color_idx = (task_id - 1) % len(self.task_colors)
                    color = self.task_colors[color_idx]

                    # 转换为坐标
                    path_coords = []
                    for index in path:
                        row, col = self.index_to_position(index)
                        path_coords.append([row, col])

                    rows = [coord[0] for coord in path_coords]
                    cols = [coord[1] for coord in path_coords]

                    # 绘制路径线
                    ax.plot(cols, rows, '-', linewidth=4,
                            color=color, alpha=0.9, label=f'AGV {task_id}')

                    # 在有向边上添加箭头
                    if len(cols) > 1:
                        for i in range(0, len(cols) - 1):
                            start_col, start_row = cols[i], rows[i]
                            end_col, end_row = cols[i + 1], rows[i + 1]

                            # 绘制箭头
                            arrow = FancyArrowPatch(
                                (start_col, start_row), (end_col, end_row),
                                arrowstyle=ArrowStyle('-|>', head_length=0.2, head_width=0.15),
                                color=color, linewidth=3, alpha=0.9
                            )
                            ax.add_patch(arrow)

                    # 标记起点
                    if len(path_coords) > 0:
                        start_row, start_col = path_coords[0]
                        ax.plot(start_col, start_row, 's', markersize=20,
                                color=color, markeredgecolor='black', markeredgewidth=2)
                        ax.text(start_col, start_row, f'S{task_id}',
                                ha='center', va='center',
                                fontsize=12, fontweight='bold', color='white')

                    # 标记终点
                    if len(path_coords) > 1:
                        end_row, end_col = path_coords[-1]
                        ax.plot(end_col, end_row, 'D', markersize=20,
                                color=color, markeredgecolor='black', markeredgewidth=2)
                        ax.text(end_col, end_row, f'G{task_id}',
                                ha='center', va='center',
                                fontsize=12, fontweight='bold', color='white')

        # 添加图例
        if self.path_results:
            ax.legend(loc='upper right', fontsize=12, title="AGV Paths",
                      title_fontsize=13, framealpha=0.9)

        ax.set_xlabel("Column", fontsize=14)
        ax.set_ylabel("Row", fontsize=14)
        ax.grid(True, which='both', alpha=0.2, linestyle='-', linewidth=0.5)

        # 添加图例说明
        legend_text = "Legend:\n"
        legend_text += "S#: AGV Start\n"
        legend_text += "G#: AGV Goal\n"
        legend_text += "C#: Control Region\n"
        legend_text += "X: Disabled Node"

        ax.text(0.02, 0.02, legend_text,
                transform=ax.transAxes, fontsize=9,
                verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))

    def _visualize_individual_agv_paths(self):
        """为每个AGV单独绘制详细路径图"""
        for task in self.tasks_data:
            task_id = task.get('id')

            if task_id not in self.path_results:
                continue

            path_info = self.path_results[task_id]
            path = path_info.get('path', [])

            if len(path) < 2:
                continue

            # 创建新的图形窗口
            fig = plt.figure(figsize=(16, 12))
            ax = plt.gca()

            # 设置标题
            ax.set_title(f"AGV {task_id} Detailed Path with Distances",
                         fontsize=20, fontweight='bold')

            # 设置坐标轴范围
            ax.set_xlim(-0.5, self.cols - 0.5)
            ax.set_ylim(-0.5, self.rows - 0.5)
            ax.invert_yaxis()

            # 绘制网格线
            for i in range(self.rows + 1):
                ax.axhline(i, color='gray', linewidth=0.6, alpha=0.4)
            for j in range(self.cols + 1):
                ax.axvline(j, color='gray', linewidth=0.6, alpha=0.4)

            # 绘制管控区域背景
            for i in range(self.rows):
                for j in range(self.cols):
                    region_id = int(self.control_region_ids[i, j])
                    if region_id != 0 and region_id in self.control_region_colors:
                        rect = patches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                                 facecolor=self.control_region_colors[region_id],
                                                 edgecolor='gray', linewidth=1, alpha=0.6)
                        ax.add_patch(rect)

                        ax.text(j, i, f'C{region_id}',
                                ha='center', va='center',
                                fontsize=8, fontweight='bold', color='black')

            # 选择颜色
            color_idx = (task_id - 1) % len(self.task_colors)
            color = self.task_colors[color_idx]

            # 绘制路径节点
            for index in path:
                row, col = self.index_to_position(index)
                node_enabled = self.map_data.get('node_enabled', np.ones((20, 10)))[row, col]

                if node_enabled == 0:
                    ax.plot(col, row, 'x', markersize=20, color='red',
                            markeredgewidth=3, alpha=0.8)
                else:
                    ax.plot(col, row, 'o', markersize=12,
                            color='#87CEEB', markeredgecolor='black',
                            markeredgewidth=1, alpha=0.9)

                # 标注节点信息
                ax.text(col, row, f'{index}\n({row},{col})',
                        ha='center', va='center',
                        fontsize=9, fontweight='bold', color='black',
                        bbox=dict(boxstyle='round,pad=0.3',
                                  facecolor='white',
                                  edgecolor='lightgray',
                                  alpha=0.7))

            # 绘制有向路径和标注距离
            total_distance = 0.0
            for i in range(len(path) - 1):
                from_node = path[i]
                to_node = path[i + 1]

                from_row, from_col = self.index_to_position(from_node)
                to_row, to_col = self.index_to_position(to_node)

                # 获取距离
                forward_distance = self.get_edge_distance(from_node, to_node)
                total_distance += forward_distance

                # 绘制有向边
                arrow = FancyArrowPatch(
                    (from_col, from_row), (to_col, to_row),
                    arrowstyle=ArrowStyle('-|>', head_length=0.3, head_width=0.2),
                    color=color, linewidth=5, alpha=0.9
                )
                ax.add_patch(arrow)

                # 计算中点位置
                mid_x = (from_col + to_col) / 2
                mid_y = (from_row + to_row) / 2

                # 在边上标注距离
                ax.text(mid_x, mid_y, f'{forward_distance:.1f}',
                        ha='center', va='center',
                        fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3',
                                  facecolor='white',
                                  edgecolor=color,
                                  linewidth=2,
                                  alpha=0.9))

                # 在边上标注步骤序号
                step_x = (from_col + mid_x) / 2
                step_y = (from_row + mid_y) / 2

                # 计算垂直偏移
                dx = to_col - from_col
                dy = to_row - from_row
                norm = np.sqrt(dx * dx + dy * dy)  # 修复这里的语法错误

                if norm > 0:
                    offset_x = -dy / norm * 0.2
                    offset_y = dx / norm * 0.2

                    ax.text(step_x + offset_x, step_y + offset_y, f'{i + 1}',
                            ha='center', va='center',
                            fontsize=8, fontstyle='italic', color='darkblue',
                            bbox=dict(boxstyle='round,pad=0.2',
                                      facecolor='lightyellow',
                                      edgecolor='darkblue',
                                      alpha=0.7))

            # 标记起点
            start_row, start_col = self.index_to_position(path[0])
            ax.plot(start_col, start_row, 's', markersize=25,
                    color=color, markeredgecolor='black', markeredgewidth=3)

            # 标记终点
            end_row, end_col = self.index_to_position(path[-1])
            ax.plot(end_col, end_row, 'D', markersize=25,
                    color=color, markeredgecolor='black', markeredgewidth=3)

            # 标记途经点
            waypoints = task.get('waypoints', [])
            for wp_idx, wp in enumerate(waypoints, 1):
                if len(wp) == 2:
                    wp_row, wp_col = wp[0], wp[1]
                    ax.plot(wp_col, wp_row, 'o', markersize=20,
                            color=color, markeredgecolor='black', markeredgewidth=2)

            # 添加路径信息框
            info_text = (f"AGV {task_id} Path Information:\n"
                         f"Total distance: {total_distance:.2f}\n"
                         f"Number of steps: {len(path) - 1}\n"
                         f"Start: Node {path[0]} ({start_row},{start_col})\n"
                         f"Goal: Node {path[-1]} ({end_row},{end_col})\n"
                         f"Waypoints: {len(waypoints)}")

            if waypoints:
                info_text += "\nWaypoints:"
                for i, wp_node in enumerate(waypoints, 1):
                    wp_row, wp_col = self.index_to_position(wp_node)
                    info_text += f"\n  WP{i}: Node {wp_node} ({wp_row},{wp_col})"

            # 绘制信息框
            ax.text(0.02, 0.98, info_text,
                    transform=ax.transAxes, fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

            # 添加图例
            legend_elements = [
                patches.Patch(facecolor=color, alpha=0.5, label=f'AGV {task_id} Path'),
                patches.Patch(facecolor='white', edgecolor='black', label='Distance on edge'),
                patches.Patch(facecolor='white', edgecolor='darkblue', label='Step number'),
                patches.Patch(facecolor='white', edgecolor='black', label='Node: index (row,col)')
            ]

            ax.legend(handles=legend_elements, loc='lower right', fontsize=10, framealpha=0.9)

            ax.set_xlabel("Column", fontsize=14)
            ax.set_ylabel("Row", fontsize=14)
            ax.grid(True, which='both', alpha=0.2, linestyle='-', linewidth=0.5)

            plt.tight_layout()
            plt.show()

    def print_task_info(self):
        """打印任务信息（带实际距离）"""
        print("\n" + "=" * 80)
        print("TASK PATH PLANNING RESULTS")
        print("=" * 80)

        for task in self.tasks_data:
            task_id = task.get('id')
            agv_id = self.task_to_agv.get(task_id, "N/A")
            start = task.get('start', 0)
            goal = task.get('goal', 0)
            waypoints = task.get('waypoints', [])
            priority = task.get('priority', 0)
            release_time = float(task.get('release_time', 0.0))
            start_row, start_col = self.index_to_position(start)
            goal_row, goal_col = self.index_to_position(goal)
            print(f"\nTASK {task_id}:")
            print(f"  AGV: {agv_id}")
            print(f"  Release time: {release_time:.2f}s")
            print(f"  Start: Node {start} ({start_row},{start_col})")
            print(f"  Goal: Node {goal} ({goal_row},{goal_col})")
            print(f"  Waypoints: {waypoints}")
            print(f"  Priority: {priority}")

            if task_id in self.path_results:
                path_info = self.path_results[task_id]
                path = path_info.get('initial_path', path_info.get('path', []))
                cost = path_info.get('cost', 0)
                explored = path_info.get('explored', 0)

                print(f"  ✓ PATH PLANNING SUCCESSFUL!")
                print(f"    Total cost: {cost:.2f}")
                print(f"    Path length: {len(path)} steps")
                print(f"    Explored nodes: {explored}")
                print(f"    Path details (node indices with distances):")

                # 打印每一步的详细信息
                total_distance = 0.0
                for i in range(len(path)):
                    node_idx = path[i]
                    row, col = self.index_to_position(node_idx)

                    if i < len(path) - 1:
                        next_idx = path[i + 1]
                        distance = self.get_edge_distance(node_idx, next_idx)
                        total_distance += distance

                        # 检查边是否对称
                        is_symmetric = self.is_symmetric_edge(node_idx, next_idx)
                        symmetric_text = " (symmetric)" if is_symmetric else " (asymmetric)"

                        print(
                            f"    Step {i + 1:2d}: Node {node_idx:3d} ({row},{col}) → Distance: {distance:.1f}{symmetric_text}")
                    else:
                        print(f"    Step {i + 1:2d}: Node {node_idx:3d} ({row},{col}) (Destination)")

                print(f"    Total forward distance: {total_distance:.2f}")

                # 路径摘要
                print(f"\n    Path summary (node indices):")
                for i in range(0, len(path), 5):
                    line_nodes = path[i:i + 5]
                    node_strs = [f"{node_idx}" for node_idx in line_nodes]
                    print(f"    {' → '.join(node_strs)}")
            else:
                print(f"  ✗ PATH PLANNING FAILED")

    def print_simple_summary(self):
        """打印简单系统概览"""
        print("=" * 60)
        print("ROBOT PATH PLANNING SYSTEM")
        print("=" * 60)
        print(f"Map: {self.rows} rows × {self.cols} columns")
        print(f"Total nodes: {self.rows * self.cols}")
        print(f"Total tasks: {len(self.tasks_data)}")
        print(f"Successful planning: {len(self.path_results)}/{len(self.tasks_data)}")

        # 新增：任务发布时间统计
        release_times = [float(t.get("release_time", 0.0)) for t in self.tasks_data if t.get("id") is not None]
        if release_times:
            print(f"Task release time range: {min(release_times):.2f}s ~ {max(release_times):.2f}s")

        # 统计管控区域
        unique_regions = np.unique(self.control_region_ids)
        control_regions = [int(r) for r in unique_regions if r != 0]

        if control_regions:
            print(f"Control regions: {len(control_regions)} ({sorted(control_regions)})")
        else:
            print("Control regions: None")

    def print_task_release_schedule(self):
        """打印任务分批下发顺序"""
        print("\n" + "=" * 80)
        print("任务分批下发时序")
        print("=" * 80)

        tasks = sorted(
            [t for t in self.tasks_data if t.get("id") is not None],
            key=lambda x: float(x.get("release_time", 0.0))
        )

        if not tasks:
            print("无任务信息。")
            return

        for t in tasks:
            task_id = t.get("id")
            release_time = float(t.get("release_time", 0.0))
            agv_id = self.task_to_agv.get(task_id, "N/A")
            start = t.get("start", "N/A")
            goal = t.get("goal", "N/A")
            print(f"Task {task_id} -> AGV {agv_id}, release_time = {release_time:.2f}s, start={start}, goal={goal}")

    def set_conflicts(self, conflicts):
        """设置冲突信息"""
        self.conflicts = conflicts

    def print_conflicts_report(self):
        """打印冲突检测报告（中文输出）"""
        if not self.conflicts:
            print("\n" + "=" * 80)
            print("冲突检测报告")
            print("=" * 80)
            print("✓ 未检测到冲突！")

            # 仅在无冲突时输出所有AGV最终路径
            print("\n" + "=" * 80)
            print("无冲突场景：所有AGV最终路径")
            print("=" * 80)

            if not self.agv_to_task:
                print("无AGV映射信息。")
            else:
                for agv_id in sorted(self.agv_to_task.keys()):
                    task_id = self.agv_to_task.get(agv_id)
                    path = []
                    if task_id in self.path_results and isinstance(self.path_results[task_id], dict):
                        path = self.path_results[task_id].get("path", []) or []

                    wait_segments_by_agv = self._collect_effective_wait_segments()
                    wait_segments = wait_segments_by_agv.get(int(agv_id), [])
                    path_str = self._format_path_with_wait_segments(path, wait_segments)
                    print(f"AGV {agv_id} (Task {task_id}): {path_str}")

            return

        print("\n" + "=" * 80)
        print("冲突检测报告")
        print("=" * 80)
        print(f"检测到的冲突总数: {len(self.conflicts)}")
        print("=" * 80)

        # 按冲突类型分组统计
        conflict_counts = {}
        for conflict in self.conflicts:
            conflict_type = conflict.type.value
            conflict_counts[conflict_type] = conflict_counts.get(conflict_type, 0) + 1

        print("\n冲突类型统计:")
        for conflict_type, count in sorted(conflict_counts.items()):
            print(f"  {conflict_type}: {count}个")

        print("\n" + "=" * 80)
        print("详细的冲突信息（按时间先后排序）")
        print("=" * 80)

        # 排序：禁区（空间冲突，无时间）优先展示
        def _sort_key(c):
            t = self._get_conflict_start_time(c)
            return -1.0 if t is None else float(t)

        sorted_conflicts = sorted(self.conflicts, key=_sort_key)

        for i, conflict in enumerate(sorted_conflicts, 1):
            print(f"\n[冲突 #{i}]")
            algorithm_log(f"冲突类型: {conflict.type.value}")
            algorithm_log(f"冲突涉及AGV: {', '.join(map(str, conflict.agv_ids))}")

            if conflict.description:
                print(f"  冲突描述: {conflict.description}")

            # 输出冲突位置
            location = conflict.location
            algorithm_log(f"冲突位置: {location}")

            # 解析位置信息，尝试显示坐标
            if "节点" in location:
                import re
                match = re.search(r'节点(\d+)', location)
                if match:
                    node_index = int(match.group(1))
                    row, col = self.index_to_position(node_index)
                    print(f"            节点坐标: [{row},{col}]")
            elif "边" in location:
                import re
                match = re.search(r'边(\d+-\d+)', location)
                if match:
                    edge_str = match.group(1)
                    from_node, to_node = map(int, edge_str.split('-'))
                    from_row, from_col = self.index_to_position(from_node)
                    to_row, to_col = self.index_to_position(to_node)
                    print(f"            从节点 {from_node} (坐标[{from_row},{from_col}])")
                    print(f"            到节点 {to_node} (坐标[{to_row},{to_col}])")
            elif "管控区域" in location:
                print(f"            管控区域冲突")

            # 时间/空间信息
            print(f"\n  时间窗信息:")
            print(f"  " + "-" * 50)

            time_info = conflict.time_info if isinstance(conflict.time_info, dict) else {}

            conflict_start = self._get_conflict_start_time(conflict)
            if conflict_start is None:
                print("    冲突开始时间: 不适用（空间冲突）")
            else:
                print(f"    冲突开始时间: {conflict_start:.2f}")

            # 非禁区冲突才展示重叠时间
            if (not self._is_forbidden_conflict(conflict)) and ("overlap_duration" in time_info):
                algorithm_log(f"冲突持续时间: {time_info['overlap_duration']:.2f}秒")

            # ===== 禁区冲突：空间信息特判 =====
            if self._is_forbidden_conflict(conflict):
                agv_id = time_info.get('agv_id', conflict.agv_ids[0] if len(conflict.agv_ids) > 0 else "N/A")
                node_index = time_info.get('node_index', "N/A")
                print(f"\n    AGV{agv_id} 命中禁区节点: {node_index}")

                seg = time_info.get("forbidden_segment", None)
                if isinstance(seg, list) and len(seg) == 2:
                    print(f"    禁区路径段索引: [{seg[0]}, {seg[1]}]")

                if "enter_node" in time_info:
                    print(f"    禁区段入口节点: {time_info['enter_node']}")
                if "exit_node" in time_info:
                    print(f"    禁区段出口节点: {time_info['exit_node']}")

            # ===== 其余冲突：维持原时间窗展示 =====
            elif "agv1_window" in time_info and "agv2_window" in time_info:
                agv1_id = time_info.get('agv1_id', conflict.agv_ids[0] if len(conflict.agv_ids) > 0 else "N/A")
                agv2_id = time_info.get('agv2_id', conflict.agv_ids[1] if len(conflict.agv_ids) > 1 else "N/A")

                algorithm_log(
                    f"\n    AGV{agv1_id} 时间窗: [{time_info['agv1_window'][0]:.2f}, {time_info['agv1_window'][1]:.2f}]")
                algorithm_log(
                    f"\n    AGV{agv2_id} 时间窗: [{time_info['agv2_window'][0]:.2f}, {time_info['agv2_window'][1]:.2f}]")

                if "edge_id" in time_info:
                    print(f"\n    涉及边: {time_info['edge_id']}")
                if "region_id" in time_info:
                    print(f"\n    管控区域ID: {time_info['region_id']}")

            elif "agv_window" in time_info:
                # 兼容旧版单AGV时间窗冲突
                agv_id = time_info.get('agv_id', conflict.agv_ids[0] if len(conflict.agv_ids) > 0 else "N/A")
                algorithm_log(f"AGV{agv_id} 时间窗: [{time_info['agv_window'][0]:.2f}, {time_info['agv_window'][1]:.2f}]")

            if i < len(sorted_conflicts):
                print("\n" + "-" * 80)

        # 报告摘要
        print("\n" + "=" * 80)
        print("冲突报告摘要")
        print("=" * 80)
        print(f"总冲突数: {len(self.conflicts)}")

        all_agv_ids = set()
        for conflict in self.conflicts:
            all_agv_ids.update(conflict.agv_ids)
        print(f"涉及AGV数量: {len(all_agv_ids)}")

        if any(self._is_forbidden_conflict(c) for c in self.conflicts):
            print("注：禁区冲突按空间约束检测，不含时间判定。")

    def _is_forbidden_conflict(self, conflict) -> bool:
        """判断是否为禁区冲突（兼容未引入ConflictType枚举的场景）"""
        try:
            return getattr(conflict.type, "value", "") == "禁区冲突"
        except Exception:
            return False

    def _get_conflict_start_time(self, conflict):
        # 禁区冲突是空间约束，不返回时间
        if self._is_forbidden_conflict(conflict):
            return None

        time_info = conflict.time_info

        # 如果有明确的冲突开始时间
        if "conflict_start" in time_info:
            return time_info["conflict_start"]

        # 对于两个AGV的冲突
        if "agv1_window" in time_info and "agv2_window" in time_info:
            agv1_start, _ = time_info["agv1_window"]
            agv2_start, _ = time_info["agv2_window"]
            return max(agv1_start, agv2_start)

        # 对于单个AGV的冲突（如旧版禁区冲突）
        elif "agv_window" in time_info:
            agv_start, _ = time_info["agv_window"]
            return agv_start

        elif conflict.agv_ids and len(conflict.agv_ids) >= 2:
            if "agv1_window" in time_info:
                agv1_start, _ = time_info["agv1_window"]
                return agv1_start
            elif "agv2_window" in time_info:
                agv2_start, _ = time_info["agv2_window"]
                return agv2_start

        return 0.0

    def set_replan_results(self, replan_results):
        """设置重规划结果（保留原始数据 + 标准化）"""
        self.replan_results_raw = replan_results
        self.replan_results = self._normalize_replan_results(replan_results)

    def _normalize_replan_results(self, raw_results):
        normalized = {}
        if not raw_results:
            return normalized

        fallback_path_map = {}
        for task_id, info in self.path_results.items():
            if isinstance(info, dict):
                fallback_path_map[task_id] = info.get("path", [])

        if isinstance(raw_results, dict):
            items = list(raw_results.items())
        elif isinstance(raw_results, list):
            items = []
            for idx, item in enumerate(raw_results, 1):
                if isinstance(item, dict):
                    agv_id = item.get("agv_id", item.get("id", f"Unknown-{idx}"))
                else:
                    agv_id = getattr(item, "agv_id", getattr(item, "id", f"Unknown-{idx}"))
                items.append((agv_id, item))
        else:
            return normalized

        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        for agv_id, result in items:
            strategy_std, status_std, is_success, is_failed = parse_replan_semantics(result)

            reason = _get(result, "reason", _get(result, "message", ""))

            original_path = (
                    _get(result, "original_path", None)
                    or _get(result, "old_path", None)
                    or _get(result, "path_before", None)
            )
            new_path = (
                    _get(result, "new_path", None)
                    or _get(result, "replanned_path", None)
                    or _get(result, "path_after", None)
                    or _get(result, "path", None)
            )

            wait_time = None
            for k in ["wait_time", "delay", "added_wait_time", "insert_wait", "wait_seconds"]:
                v = _get(result, k, None)
                if v is not None:
                    wait_time = float(v)
                    break

            if wait_time is None:
                ws = _get(result, "wait_start_time", None)
                we = _get(result, "wait_end_time", None)
                if ws is not None and we is not None:
                    wait_time = max(0.0, float(we) - float(ws))

            wait_start_time = _get(result, "wait_start_time", None)
            wait_end_time = _get(result, "wait_end_time", None)
            resume_action_time = _get(result, "resume_action_time", None)

            yield_maneuver_time = float(_get(result, "yield_maneuver_time", 0.0) or 0.0)
            yield_wait_time = float(_get(result, "yield_wait_time", 0.0) or 0.0)
            yield_total_extra_time = float(
                _get(result, "yield_total_extra_time", yield_maneuver_time + yield_wait_time) or 0.0
            )

            requested_strategy = str(_get(result, "requested_strategy", "") or "").strip().lower()
            feasible = _get(result, "feasible", None)
            feasible_norm = (not is_failed) if feasible is None else bool(feasible)

            if not original_path:
                original_path = fallback_path_map.get(agv_id, [])
            if not new_path:
                new_path = original_path

            normalized[agv_id] = {
                "strategy": strategy_std,  # keep/wait/reroute
                "status": status_std,  # success/failed
                "failed": is_failed,
                "feasible": feasible_norm,
                "requested_strategy": requested_strategy,

                "reason": reason,
                "original_path": original_path if original_path else [],
                "new_path": new_path if new_path else [],
                "wait_time": wait_time if wait_time is not None else 0.0,

                "wait_start_time": wait_start_time,
                "wait_end_time": wait_end_time,
                "resume_action_time": resume_action_time,

                "yield_maneuver_time": yield_maneuver_time,
                "yield_wait_time": yield_wait_time,
                "yield_total_extra_time": yield_total_extra_time,
            }

        return normalized

    def print_replan_report(self):
        print("\n" + "=" * 80)
        print("重规划结果报告")
        print("=" * 80)

        if not getattr(self, "conflicts", []):
            print("当前无冲突，重规划结果不展示。")
            return

        if not self.replan_results:
            print("无重规划结果。")
            return

        total_planned_agv = len(self.path_results)

        conflict_agvs = set()
        for c in getattr(self, "conflicts", []) or []:
            for a in c.agv_ids:
                conflict_agvs.add(a)

        replanned_agv_count = len(self.replan_results)

        print(f"总AGV(已规划路径): {total_planned_agv}")
        print(f"冲突涉及AGV数: {len(conflict_agvs)}")
        print(f"返回重规划结果AGV数: {replanned_agv_count}")
        print("-" * 80)

        for agv_id, result in sorted(self.replan_results.items(), key=lambda x: str(x[0])):
            task_id = self.agv_to_task.get(agv_id, "N/A")

            strategy = str(result.get("strategy", "keep")).lower()
            status = str(result.get("status", "failed")).lower()
            failed = bool(result.get("failed", status == "failed"))

            requested_strategy = str(result.get("requested_strategy", "") or "").lower()
            reason = result.get("reason", "")

            original_path = result.get("original_path", [])
            new_path = result.get("new_path", [])
            wait_time = result.get("wait_time", 0.0)

            wait_start_time = result.get("wait_start_time", None)
            wait_end_time = result.get("wait_end_time", None)
            resume_action_time = result.get("resume_action_time", None)

            yield_maneuver_time = float(result.get("yield_maneuver_time", 0.0) or 0.0)
            yield_wait_time = float(result.get("yield_wait_time", 0.0) or 0.0)
            yield_total_extra_time = float(result.get("yield_total_extra_time", 0.0) or 0.0)

            print(f"AGV {agv_id} (Task {task_id}):")
            algorithm_log(f"AGV{agv_id} 重规划策略: {strategy}")
            algorithm_log(f"AGV{agv_id} 重规划结果: {status}")
            if requested_strategy:
                print(f"  初始意图(requested_strategy): {requested_strategy}")

            if reason:
                print(f"  原因: {reason}")

            print(f"  原路径长度: {len(original_path)}")
            print(f"  新路径长度: {len(new_path)}")

            if failed:
                print("  执行失败：不应用该策略到时间线/路径。")
            else:
                if strategy == "reroute":
                    print(f"  避让机动时间(yield_maneuver_time): {yield_maneuver_time:.2f}s")
                    print(f"  避让等待时间(yield_wait_time): {yield_wait_time:.2f}s")
                    print(f"  避让总附加时间(yield_total_extra_time): {yield_total_extra_time:.2f}s")
                    if wait_start_time is not None and wait_end_time is not None:
                        print(f"  避让等待区间: [{wait_start_time:.2f}, {wait_end_time:.2f}]")
                    if resume_action_time is not None:
                        print(f"  恢复动作时间: {resume_action_time:.2f}s")

                elif strategy == "wait":
                    print(f"  等待时间: {float(wait_time):.2f}s")
                    if wait_start_time is not None and wait_end_time is not None:
                        print(f"  等待区间: [{wait_start_time:.2f}, {wait_end_time:.2f}]")
                    if resume_action_time is not None:
                        print(f"  恢复动作时间: {resume_action_time:.2f}s")
                else:
                    print("  keep策略：保持原路径。")

            if new_path:
                algorithm_log(f"AGV{agv_id} 重规划路径: {' → '.join(map(str, new_path))}")
            else:
                algorithm_log(f"AGV{agv_id} 重规划路径: []")

            print("-" * 80)
    def set_iteration_logs(self, iteration_logs):
        """设置每轮迭代日志"""
        self.iteration_logs = iteration_logs or []

    def _collect_effective_wait_segments(self):
        """
        从迭代日志中提取实际生效的等待段。

        输出:
        wait_segments[agv_id] = [
            {
                "node": 等待节点,
                "occurrence": 该节点在路径中的第几次出现，可为空,
                "wait_start": 等待开始时间,
                "wait_end": 等待结束时间,
                "wait_time": 等待时长,
                "source_strategy": "wait" / "reroute"
            },
            ...
        ]

        说明：
        1) 使用 _build_effective_iteration_actions()，因此会继承已有的 wait 被后续 reroute 裁剪逻辑。
        2) strategy=wait 时，等待点优先取 wait_node/action_node。
        3) strategy=reroute 时，如果存在 yield_wait_time 或 wait_start/wait_end，则等待点优先取 yield_node/wait_node。
        """
        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        def _to_float(v):
            if v is None:
                return None
            try:
                return float(v)
            except Exception:
                return None

        wait_segments = {}

        effective_actions = self._build_effective_iteration_actions()

        for agv_id, actions in effective_actions.items():
            for item in actions:
                r = item.get("result")
                if r is None:
                    continue

                try:
                    strategy, status, is_success, is_failed = parse_replan_semantics(r)
                except Exception:
                    continue

                if not is_success:
                    continue

                wait_start = _to_float(_get(r, "wait_start_time", None))
                wait_end = _to_float(_get(r, "wait_end_time", None))

                wait_time = _to_float(_get(r, "wait_time", None))
                if wait_time is None and wait_start is not None and wait_end is not None:
                    wait_time = max(0.0, wait_end - wait_start)

                if wait_time is None:
                    wait_time = 0.0

                # 无实际等待时长则不输出 A-A
                if wait_time <= 1e-9:
                    continue

                wait_node = None
                occurrence = None

                if strategy == "wait":
                    wait_node = (
                        _get(r, "wait_node", None)
                        if _get(r, "wait_node", None) is not None
                        else _get(r, "action_node", None)
                    )
                    occurrence = _get(r, "action_occurrence", None)

                elif strategy == "reroute":
                    # reroute 内部等待通常发生在 yield_node；no-yield rollback
                    # 的等待点是 wait_node/resume_node，需要用 resume_occurrence 定位。
                    yield_node = _get(r, "yield_node", None)
                    if yield_node is not None:
                        wait_node = yield_node
                        occurrence = _get(r, "yield_occurrence", None)
                    else:
                        wait_node = _get(r, "wait_node", None)
                        occurrence = _get(r, "resume_occurrence", None)

                else:
                    continue

                if wait_node is None:
                    continue

                try:
                    wait_node = int(wait_node)
                except Exception:
                    continue

                try:
                    occurrence = int(occurrence) if occurrence is not None else None
                except Exception:
                    occurrence = None

                wait_segments.setdefault(int(agv_id), []).append({
                    "node": wait_node,
                    "occurrence": occurrence,
                    "wait_start": wait_start,
                    "wait_end": wait_end,
                    "wait_time": float(wait_time),
                    "source_strategy": strategy
                })

        # 排序，保证同一AGV的等待段按时间输出
        for agv_id in wait_segments:
            wait_segments[agv_id].sort(
                key=lambda x: (
                    float("inf") if x.get("wait_start") is None else float(x.get("wait_start")),
                    x.get("node", -1)
                )
            )

        return wait_segments

    def _format_path_with_wait_segments(self, path, wait_segments):
        """
        将普通路径渲染为含等待段的展示路径。

        示例:
            path = [10, 11, 12, 13]
            wait_segments = [
                {"node": 12, "occurrence": 1, "wait_time": 3.5}
            ]

        输出:
            10 → 11 → 12 → 12[等待3.50s] → 13
        """
        if not path:
            return "[]"

        wait_segments = wait_segments or []

        node_occ_counter = {}
        tokens = []
        used_wait_indices = set()

        for node in path:
            node = int(node)
            node_occ_counter[node] = node_occ_counter.get(node, 0) + 1
            occ = node_occ_counter[node]

            # 先输出原路径节点
            tokens.append(str(node))

            # 查找应该插入在当前 node 后面的等待段
            matched_waits = []
            for idx, seg in enumerate(wait_segments):
                if idx in used_wait_indices:
                    continue

                seg_node = int(seg.get("node"))
                seg_occ = seg.get("occurrence", None)

                if seg_node != node:
                    continue

                if seg_occ is not None and int(seg_occ) != occ:
                    continue

                matched_waits.append((idx, seg))

                # occurrence 缺失时，只匹配一次，避免同一节点多处误插
                if seg_occ is None:
                    break

            if matched_waits:
                total_wait = 0.0

                for idx, seg in matched_waits:
                    used_wait_indices.add(idx)
                    total_wait += float(seg.get("wait_time", 0.0) or 0.0)

                # 等待策略体现为重复节点: A → A[等待x.xx秒]
                tokens.append(f"{node}[等待{total_wait:.2f}s]")

        # 如果有等待段没有匹配到最终路径，也用同样格式追加，避免信息丢失
        for idx, seg in enumerate(wait_segments):
            if idx in used_wait_indices:
                continue

            node = seg.get("node")
            wt = float(seg.get("wait_time", 0.0) or 0.0)
            tokens.append(f"{node}[等待{wt:.2f}s; 未匹配最终路径位置]")

        return " → ".join(tokens)

    def _build_effective_iteration_actions(self):
        """
        构建“实际生效后的迭代策略记录”。

        作用：
        1) 保留每轮策略记录，方便日志说明策略来源。
        2) 用后续 reroute 的 effective_time 裁剪同一 AGV 之前 wait 的未执行部分。
        3) 日志展示的是实际有效等待区间，而不是原始规划时的 wait_end。
        """
        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        def _set(obj, key, value):
            if isinstance(obj, dict):
                obj[key] = value
            else:
                setattr(obj, key, value)

        def _to_float(v):
            if v is None:
                return None
            try:
                return float(v)
            except Exception:
                return None

        agv_actions = {}

        for it in self.iteration_logs or []:
            iter_no = it.get("iter", "N/A")
            rr = it.get("replan_results", [])
            iter_conflicts = it.get("conflicts", []) or []

            released_task_ids = it.get("released_task_ids", None)
            released_task_id = it.get("released_task_id", None)
            release_time = it.get("release_time", None)
            task_release_time = it.get("task_release_time", None)

            if isinstance(rr, dict):
                rr_items = list(rr.values())
            else:
                rr_items = rr or []

            for r in rr_items:
                agv_id = _get(r, "agv_id", None)
                if agv_id is None:
                    continue

                try:
                    agv_id = int(agv_id)
                except Exception:
                    continue

                try:
                    strategy, status, is_success, is_failed = parse_replan_semantics(r)
                except Exception:
                    continue

                if not is_success:
                    continue

                item = {
                    "iter": iter_no,
                    "result": r,
                    "conflicts": iter_conflicts,
                    "released_task_ids": released_task_ids,
                    "released_task_id": released_task_id,
                    "release_time": release_time,
                    "task_release_time": task_release_time,
                }

                agv_actions.setdefault(agv_id, []).append(item)

        for agv_id, actions in agv_actions.items():
            def _sort_key(item):
                r = item.get("result")

                t = _to_float(_get(r, "effective_time", None))
                if t is not None:
                    return t

                t = _to_float(_get(r, "wait_start_time", None))
                if t is not None:
                    return t

                try:
                    return float(item.get("iter", 10 ** 9))
                except Exception:
                    return 10 ** 9

            actions.sort(key=_sort_key)

            # 后续 reroute 裁剪此前 wait
            for i, item in enumerate(actions):
                r = item["result"]

                try:
                    strategy, status, is_success, is_failed = parse_replan_semantics(r)
                except Exception:
                    continue

                if strategy != "reroute" or not is_success:
                    continue

                rt = _to_float(_get(r, "effective_time", None))
                if rt is None:
                    continue

                for j in range(i):
                    prev = actions[j]["result"]

                    try:
                        p_strategy, p_status, p_success, _ = parse_replan_semantics(prev)
                    except Exception:
                        continue

                    if p_strategy != "wait" or not p_success:
                        continue

                    ws = _to_float(_get(prev, "wait_start_time", None))
                    we = _to_float(_get(prev, "wait_end_time", None))

                    if ws is None or we is None:
                        continue

                    # 只裁剪尚未执行完的 wait
                    if ws < rt < we:
                        _set(prev, "wait_end_time", rt)
                        _set(prev, "resume_action_time", rt)
                        _set(prev, "wait_time", max(0.0, rt - ws))

                        old_reason = str(_get(prev, "reason", "") or "")
                        if "后续reroute截断" not in old_reason:
                            _set(prev, "reason", old_reason + "；后续reroute截断未执行等待部分")

                    # wait 尚未开始就被 reroute 覆盖
                    elif rt <= ws:
                        _set(prev, "wait_end_time", ws)
                        _set(prev, "resume_action_time", ws)
                        _set(prev, "wait_time", 0.0)

                        old_reason = str(_get(prev, "reason", "") or "")
                        if "后续reroute覆盖" not in old_reason:
                            _set(prev, "reason", old_reason + "；后续reroute覆盖该等待")

        return agv_actions

    def print_agv_final_paths_with_iteration_details(self):
        """
        按AGV输出：
        1) 最终完整新路径
        2) 各次迭代的策略详情（不去重，保留同轮多条）
        3) 每条策略优先读取 result.source_conflict_agv_ids 作为“冲突对象”（精准）
           若缺失则回退到本轮并集（兼容旧日志）
        """
        print("\n" + "=" * 100)
        print("AGV最终完整路径 + 迭代策略详情（含冲突对象）")
        print("=" * 100)

        if not self.agv_to_task:
            print("无AGV映射信息。")
            return

        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        def _extract_conflict_agv_ids(conflict_obj):
            if conflict_obj is None:
                return []
            if isinstance(conflict_obj, dict):
                ids = conflict_obj.get("agv_ids", []) or []
            else:
                ids = getattr(conflict_obj, "agv_ids", []) or []
            out = []
            for x in ids:
                try:
                    out.append(int(x))
                except Exception:
                    pass
            return out

        # agv_iter_actions[agv_id] = [{iter, result, opponent_text}, ...]
        # 先构建“实际生效后的策略记录”
        effective_actions = self._build_effective_iteration_actions()

        agv_iter_actions = {}

        for agv_id, actions in effective_actions.items():
            for item in actions:
                r = item["result"]
                iter_no = item.get("iter", "N/A")
                iter_conflicts = item.get("conflicts", []) or []

                # 1) 优先使用结果自带 source_conflict_agv_ids
                src_ids = _get(r, "source_conflict_agv_ids", []) or []
                try:
                    src_ids = [int(x) for x in src_ids]
                except Exception:
                    src_ids = []

                opponents = [x for x in src_ids if x != agv_id]

                # 2) 若没有 source 信息，则回退到本轮冲突并集
                if not opponents:
                    opp_set = set()
                    for c in iter_conflicts:
                        c_ids = _extract_conflict_agv_ids(c)
                        if agv_id in c_ids:
                            for x in c_ids:
                                if x != agv_id:
                                    opp_set.add(x)
                    opponents = sorted(list(opp_set))
                else:
                    opponents = sorted(set(opponents))

                if opponents:
                    opponent_text = "、".join([f"AGV{x}" for x in opponents])
                else:
                    opponent_text = "无明确对手(如禁区冲突/单AGV冲突)"

                released_task_ids = item.get("released_task_ids", None)
                released_task_id = item.get("released_task_id", "N/A")

                if released_task_ids:
                    released_text = "、".join([f"Task {x}" for x in released_task_ids])
                else:
                    released_text = f"Task {released_task_id}"

                release_time = item.get("release_time", None)
                if release_time is None:
                    release_time = item.get("task_release_time", None)

                agv_iter_actions.setdefault(agv_id, []).append({
                    "iter": iter_no,
                    "result": r,
                    "opponent_text": opponent_text,
                    "released_text": released_text,
                    "release_time": release_time
                })
        wait_segments_by_agv = self._collect_effective_wait_segments()
        # 按AGV输出
        for agv_id in sorted(self.agv_to_task.keys()):
            task_id = self.agv_to_task.get(agv_id)

            final_path = []
            if task_id in self.path_results and isinstance(self.path_results[task_id], dict):
                final_path = self.path_results[task_id].get("path", []) or []

            wait_segments = wait_segments_by_agv.get(int(agv_id), [])
            path_str = self._format_path_with_wait_segments(final_path, wait_segments)

            print("\n" + "-" * 100)
            print(f"AGV {agv_id} (Task {task_id})")
            algorithm_log(f"AGV{agv_id} 最终路径（含等待策略）: {path_str}")

            actions = agv_iter_actions.get(agv_id, [])
            if not actions:
                print("迭代记录：无（该AGV在迭代中未触发重规划或未返回策略）")
                continue

            # 按迭代序排序（同轮内保持原顺序）
            def _iter_key(x):
                v = x.get("iter", "N/A")
                try:
                    return int(v)
                except Exception:
                    return 10 ** 9

            actions.sort(key=_iter_key)

            print("迭代情况：")
            for item in actions:
                iter_no = item["iter"]
                r = item["result"]
                opponent_text = item["opponent_text"]
                released_text = item.get("released_text", "Task N/A")
                task_release_time = item.get("release_time", None)

                strategy = str(_get(r, "strategy", "unknown"))
                status = str(_get(r, "status", "unknown"))
                reason = _get(r, "reason", "")

                action_node = _get(r, "action_node", None)
                wait_node = _get(r, "wait_node", None)
                yield_node = _get(r, "yield_node", None)

                wait_start = _get(r, "wait_start_time", None)
                wait_end = _get(r, "wait_end_time", None)
                resume_t = _get(r, "resume_action_time", None)
                wait_time = _get(r, "wait_time", None)

                # 位置文本
                loc_parts = []
                if action_node is not None:
                    rr0, cc0 = self.index_to_position(int(action_node))
                    loc_parts.append(f"动作点={action_node}({rr0},{cc0})")
                if wait_node is not None:
                    rr1, cc1 = self.index_to_position(int(wait_node))
                    loc_parts.append(f"等待点={wait_node}({rr1},{cc1})")
                if yield_node is not None:
                    rr2, cc2 = self.index_to_position(int(yield_node))
                    loc_parts.append(f"避让点={yield_node}({rr2},{cc2})")
                loc_text = "，".join(loc_parts) if loc_parts else "位置信息=N/A"

            # 时间文本
                t_parts = []
                if wait_start is not None:
                   t_parts.append(f"wait_start={float(wait_start):.2f}")
                if wait_end is not None:
                   t_parts.append(f"wait_end={float(wait_end):.2f}")
                if resume_t is not None:
                   t_parts.append(f"resume={float(resume_t):.2f}")
                if wait_time is not None:
                   t_parts.append(f"wait_time={float(wait_time):.2f}s")
                t_text = "，".join(t_parts) if t_parts else "时间信息=N/A"

                trigger_text = f"规划范围={released_text}"

                print(
                    f"  第{iter_no}次迭代：{trigger_text}，策略={strategy}，状态={status}，"
                    f"冲突对象={opponent_text}，{loc_text}，{t_text}"
                )
                if reason:
                    print(f"               原因：{reason}")

        print("\n" + "=" * 100)

    def print_agv_scope_by_iteration(self):
        print("\n" + "=" * 80)
        print("每轮AGV作用域日志")
        print("=" * 80)

        if not self.iteration_logs:
            print("无迭代日志。")
            return

        for it in self.iteration_logs:
            iter_no = it.get("iter", "N/A")

            active_agv_ids = it.get("active_agv_ids", [])
            conflict_agv_ids = it.get("conflict_agv_ids", [])
            actual_replan_agv_ids = it.get("actual_replan_agv_ids", [])

            print(f"\n[ITER {iter_no}]")
            print(f"当前活动AGV: {active_agv_ids}")
            algorithm_log(f"[ITER {iter_no}] 冲突涉及AGV: {conflict_agv_ids}")
            algorithm_log(f"[ITER {iter_no}] 实际重规划AGV: {actual_replan_agv_ids}")

    # ------------------------------------------------------------------
    # 算法侧：主动规划请求触发重规划的完整过程日志
    # ------------------------------------------------------------------
    @staticmethod
    def _conflict_field(conflict, key, default=None):
        if isinstance(conflict, dict):
            return conflict.get(key, default)
        return getattr(conflict, key, default)

    def _conflict_type_text(self, conflict) -> str:
        value = self._conflict_field(conflict, "type", "")
        return str(getattr(value, "value", value))

    def _render_conflict_detail_lines(self, conflict, index: int) -> List[str]:
        """单个冲突的完整明细（类型/涉及AGV/位置/时间窗/节点）。"""
        agv_ids = [int(x) for x in (self._conflict_field(conflict, "agv_ids", []) or [])]
        info = self._conflict_field(conflict, "time_info", {}) or {}
        info = info if isinstance(info, dict) else {}
        lines = [
            f"[冲突 #{index}]",
            f"  冲突类型: {self._conflict_type_text(conflict)}",
            f"  涉及AGV: {agv_ids}",
            f"  冲突位置: {self._conflict_field(conflict, 'location', 'N/A')}",
        ]
        description = self._conflict_field(conflict, "description", "")
        if description:
            lines.append(f"  冲突描述: {description}")
        start_time = self._get_conflict_start_time(conflict)
        if start_time is not None:
            lines.append(f"  冲突时刻: {float(start_time):.2f}s")
        window_1 = info.get("agv1_window")
        window_2 = info.get("agv2_window")
        if (
            isinstance(window_1, (list, tuple)) and len(window_1) == 2
            and isinstance(window_2, (list, tuple)) and len(window_2) == 2
        ):
            overlap_start = max(float(window_1[0]), float(window_2[0]))
            overlap_end = min(float(window_1[1]), float(window_2[1]))
            lines.append(
                f"  时间窗: AGV1=[{float(window_1[0]):.2f}, {float(window_1[1]):.2f}]"
                f"  AGV2=[{float(window_2[0]):.2f}, {float(window_2[1]):.2f}]"
                f"  重叠=[{overlap_start:.2f}, {overlap_end:.2f}]"
                f"  持续={max(0.0, overlap_end - overlap_start):.3f}s"
            )
        node_index = info.get("node_index")
        if node_index is not None:
            try:
                row, col = self.index_to_position(int(node_index))
                lines.append(f"  冲突节点: {int(node_index)} (坐标[{row},{col}])")
            except Exception:
                lines.append(f"  冲突节点: {node_index}")
        if info.get("forbidden_edge"):
            lines.append(f"  禁用边: {info.get('forbidden_edge')}")
        if info.get("forbidden_segment"):
            lines.append(f"  禁区路径段: {info.get('forbidden_segment')}")
        return lines

    def render_replan_process_log(self) -> str:
        """主动规划请求触发重规划的完整过程（算法侧日志文本）。

        返回可直接落盘的文本块；若本次主动规划从未触发重规划则返回 ""。
        内容 = 每轮迭代的作用域与冲突明细 + 输出模块既有报告原文
        （重规划结果报告 / 每轮AGV作用域 / AGV最终路径与迭代策略详情），
        保证日志形式与屏幕报告一致。
        """
        iteration_logs = list(self.iteration_logs or [])
        triggered = any(int(item.get("conflict_count") or 0) > 0 for item in iteration_logs)
        if not triggered and not self.replan_results:
            return ""

        lines: List[str] = [
            "=" * 80,
            "主动规划重规划过程（算法侧，完整迭代）",
            "=" * 80,
            f"AGV数: {len(self.agv_to_task or {})}    任务数: {len(self.tasks_data or [])}"
            f"    迭代轮次: {len(iteration_logs)}",
            "=" * 80,
            "",
            "每轮迭代作用域与冲突明细",
            "-" * 80,
        ]
        for item in iteration_logs:
            iter_no = item.get("iter", "N/A")
            lines.append(f"[ITER {iter_no}]")
            released_ids = item.get("released_task_ids") or []
            if released_ids:
                lines.append("  规划范围: " + "、".join(f"Task {x}" for x in released_ids))
            elif item.get("released_task_id") is not None:
                lines.append(f"  规划范围: Task {item.get('released_task_id')}")
            release_time = item.get("release_time")
            if release_time is not None:
                lines.append(f"  释放时间: {float(release_time):.2f}s")
            lines.append(f"  当前活动AGV: {item.get('active_agv_ids', [])}")
            lines.append(f"  冲突涉及AGV: {item.get('conflict_agv_ids', [])}")
            lines.append(f"  本轮实际重规划AGV: {item.get('actual_replan_agv_ids', [])}")
            lines.append(f"  冲突数: {item.get('conflict_count', 0)}")
            for index, conflict in enumerate(item.get("conflicts") or [], start=1):
                lines.extend(self._render_conflict_detail_lines(conflict, index))

        lines.extend(["", "输出模块报告（原文）", "-" * 80])
        try:
            import contextlib
            import io

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.print_replan_report()
                if hasattr(self, "print_agv_scope_by_iteration"):
                    self.print_agv_scope_by_iteration()
                if hasattr(self, "print_agv_final_paths_with_iteration_details"):
                    self.print_agv_final_paths_with_iteration_details()
            captured = buffer.getvalue().strip("\n")
        except Exception as exc:  # 日志渲染失败不影响规划主流程
            captured = f"(输出模块报告渲染失败: {type(exc).__name__}: {exc})"
        if captured:
            lines.append(captured)
        return "\n".join(lines)

    # 确保OutputModule类中有index_to_position方法
    def index_to_position(self, index: int):
        """将索引转换为坐标位置"""
        if int(index) in self.node_positions:
            pos = self.node_positions[int(index)]
            return float(pos[0]), float(pos[1])

        rows = int(self.rows)
        cols = int(self.cols)
        if index < 0 or index >= rows * cols:
            return 0, 0
        row = index // cols
        col = index % cols
        return row, col




