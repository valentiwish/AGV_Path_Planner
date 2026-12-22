import numpy as np
from typing import List, Dict
from optical.algorithm_logging import algorithm_log
from planner_core.output_module import BaseOutputModule


def _wait_slices(duration: float) -> List[float]:
    whole = int(np.floor(float(duration) + 1e-9))
    result = [1.0] * whole
    remainder = float(duration) - whole
    if remainder > 1e-9:
        result.append(remainder)
    return result

class OutputModule(BaseOutputModule):
    """Optical implementation with communication-specific behavior."""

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
