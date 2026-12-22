import numpy as np
from typing import List, Dict
from planner_core.timeline_engine import parse_replan_semantics

class BaseOutputModule:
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
