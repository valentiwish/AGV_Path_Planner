import numpy as np
from planner_runtime import timed_solver_method
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, replace
from enum import Enum
from collections import defaultdict




def released_source_for_forbidden_check(map_data, agv_id, path):
    """Exclude only the released source occurrence of the current moving edge."""
    profile = map_data.get('rms_context', {}).get('execution_profiles', {}).get(int(agv_id), {})
    current_path = profile.get('path', [])
    return bool(
        len(path) >= 2 and len(current_path) >= 2
        and list(path[:2]) == list(current_path[:2])
        and path[0] != path[1]
        and profile.get('current_move', False)
        and profile.get('fraction', 0.0) >= .3
        and 'locks' in profile and path[0] not in profile['locks']
    )


class ConflictType(Enum):
    FORBIDDEN_ZONE = "禁区冲突"
    REGION = "管控区域冲突"
    NODE_OPPOSITE = "节点对向冲突"
    NODE_TERMINAL_OCCUPANCY = "终点占用冲突"
    NODE_CROSSING = "节点交叉冲突"
    NODE_SAME_DIRECTION = "节点同向冲突"
    EDGE_OCCUPY = "边占用冲突"


@dataclass
class ConflictDetail:
    type: ConflictType
    agv_ids: List[int]
    location: str
    severity: int
    time_info: Dict
    description: str = ""
    conflict_id: str = ""

    def __post_init__(self):
        if not self.conflict_id:
            agv_ids_sorted = sorted(self.agv_ids)
            self.conflict_id = f"{self.type.value}_{agv_ids_sorted}_{self.location}"


class ConflictList(list):
    """List-compatible conflict result with an incrementally maintained minimum."""

    def __init__(self, conflicts=(), earliest_conflict=None):
        super().__init__(conflicts)
        self.earliest_conflict = earliest_conflict
from planner_core.timeline_engine import TimeWindow, parse_replan_semantics

class BaseConflictDetector:
    """
    冲突检测模块（pair gate版本，不兼容旧AGV gate）
    关键点：
    1) 支持不重建时间线（依赖 TimelineEngine 当前状态）
    2) 检测门槛改为“AGV对级 pair gate”
    3) gate 在“冲突生成前”参与判定（不是事后过滤）
    """

    def get_suppressed_conflicts(self) -> List[Dict]:
        return list(self._suppressed_conflicts)

    @staticmethod
    def _family_from_conflict_type(ctype: ConflictType) -> str:
        if ctype == ConflictType.REGION:
            return "region"
        if ctype in (ConflictType.NODE_OPPOSITE, ConflictType.NODE_CROSSING, ConflictType.NODE_SAME_DIRECTION):
            return "node"
        if ctype == ConflictType.EDGE_OCCUPY:
            return "edge"
        return "other"

    # =========================
    # pair gate 相关接口
    # =========================
    @staticmethod
    def _pair_key(a: int, b: int) -> Tuple[int, int]:
        a = int(a)
        b = int(b)
        return (a, b) if a < b else (b, a)

    @staticmethod
    def _strict_gate_number(value):
        try:
            return round(float(value), 9)
        except (TypeError, ValueError):
            return value

    def _strict_gate_bucket(self, conflict: ConflictDetail) -> Tuple:
        cached = getattr(conflict, "_strict_gate_bucket", None)
        if cached is not None:
            return cached
        info = conflict.time_info if isinstance(conflict.time_info, dict) else {}
        agv_ids = tuple(sorted(int(value) for value in (conflict.agv_ids or [])))
        if info.get("node_index") is not None:
            resource = ("node", int(info["node_index"]))
        elif info.get("edge_id") is not None:
            resource = ("edge", str(info["edge_id"]))
        elif info.get("region_id") is not None:
            resource = ("region", int(info["region_id"]))
        else:
            resource = ("location", str(conflict.location))
        cached = (str(conflict.type), agv_ids, resource)
        conflict._strict_gate_bucket = cached
        return cached

    def _strict_gate_key(self, conflict: ConflictDetail) -> Tuple:
        cached = getattr(conflict, "_strict_gate_key", None)
        if cached is not None:
            return cached
        info = conflict.time_info if isinstance(conflict.time_info, dict) else {}
        number = self._strict_gate_number
        cached = self._strict_gate_bucket(conflict) + (
            number(info.get("agv1_id")),
            number(info.get("agv2_id")),
            tuple(number(value) for value in (info.get("agv1_window", []) or [])),
            tuple(number(value) for value in (info.get("agv2_window", []) or [])),
            number(info.get("agv1_path_index")),
            number(info.get("agv2_path_index")),
            number(info.get("agv1_occurrence")),
            number(info.get("agv2_occurrence")),
            number(info.get("agv1_edge_index")),
            number(info.get("agv2_edge_index")),
            number(info.get("agv1_edge_occurrence")),
            number(info.get("agv2_edge_occurrence")),
            number(info.get("conflict_start")),
            number(info.get("overlap_duration")),
        )
        conflict._strict_gate_key = cached
        return cached

    def _strict_gate_suppresses(self, conflict: ConflictDetail) -> bool:
        if not self.enable_pair_gate:
            return False
        bucket = self._strict_gate_bucket(conflict)
        handled = self._handled_conflicts_by_bucket.get(bucket)
        return bool(handled) and self._strict_gate_key(conflict) in handled

    def _location_key_from_conflict(self, c: ConflictDetail) -> str:
        """
        从冲突对象提取稳定位置键，用于细粒度gate。
        优先用time_info里的结构化字段，缺失时回退location文本。
        """
        ti = c.time_info if isinstance(c.time_info, dict) else {}
        if c.type in (ConflictType.NODE_OPPOSITE, ConflictType.NODE_CROSSING, ConflictType.NODE_SAME_DIRECTION):
            n = ti.get("node_index", None)
            if n is not None:
                a1 = ti.get("agv1_id", None)
                a2 = ti.get("agv2_id", None)
                if a1 is not None and a2 is not None:
                    parts = sorted([
                        (int(a1), ti.get("agv1_path_index"), ti.get("agv1_occurrence")),
                        (int(a2), ti.get("agv2_path_index"), ti.get("agv2_occurrence")),
                    ], key=lambda x: x[0])
                    return (
                        f"node:{int(n)}|"
                        f"a{parts[0][0]}:idx{parts[0][1]}:occ{parts[0][2]}|"
                        f"a{parts[1][0]}:idx{parts[1][1]}:occ{parts[1][2]}"
                    )
                return f"node:{int(n)}"
            return f"node_loc:{c.location}"
        if c.type == ConflictType.REGION:
            rid = ti.get("region_id", None)
            if rid is not None:
                return f"region:{int(rid)}"
            return f"region_loc:{c.location}"
        if c.type == ConflictType.EDGE_OCCUPY:
            # 同向时 edge_id 形如 "u-v"
            # 对向时 edge_id 形如 "u-v vs v-u"
            edge_id = str(ti.get("edge_id", "") or "").replace(" ", "")
            if "vs" in edge_id:
                parts = edge_id.split("vs")
                if len(parts) == 2 and "-" in parts[0] and "-" in parts[1]:
                    try:
                        u1, v1 = map(int, parts[0].split("-"))
                        u2, v2 = map(int, parts[1].split("-"))
                        und = tuple(sorted((u1, v1, u2, v2)))
                        return f"edge_op:{und[0]}-{und[1]}-{und[2]}-{und[3]}"
                    except Exception:
                        return f"edge_loc:{c.location}"
                return f"edge_loc:{c.location}"
            else:
                if "-" in edge_id:
                    try:
                        u, v = map(int, edge_id.split("-"))
                        return f"edge:{u}-{v}"
                    except Exception:
                        return f"edge_loc:{c.location}"
                return f"edge_loc:{c.location}"
        return f"loc:{c.location}"


    def _node_occ_location_key(self, node_index: int, w1: TimeWindow, w2: TimeWindow) -> str:
        if not self.enable_pair_gate and not getattr(
                self.timeline_engine, "rms_replan_start_indices", None):
            return ""
        parts = sorted([
            (int(w1.agv_id), w1.path_index, w1.occurrence),
            (int(w2.agv_id), w2.path_index, w2.occurrence),
        ], key=lambda x: x[0])
        return (
            f"node:{int(node_index)}|"
            f"a{parts[0][0]}:idx{parts[0][1]}:occ{parts[0][2]}|"
            f"a{parts[1][0]}:idx{parts[1][1]}:occ{parts[1][2]}"
        )

    def _edge_occ_location_key(self, edge_key: str, w1: TimeWindow, w2: TimeWindow) -> str:
        if not self.enable_pair_gate and not getattr(
                self.timeline_engine, "rms_replan_start_indices", None):
            return ""
        parts = sorted([
            (int(w1.agv_id), w1.path_index, w1.occurrence),
            (int(w2.agv_id), w2.path_index, w2.occurrence),
        ], key=lambda x: x[0])
        return (
            f"{edge_key}|"
            f"a{parts[0][0]}:idx{parts[0][1]}:occ{parts[0][2]}|"
            f"a{parts[1][0]}:idx{parts[1][1]}:occ{parts[1][2]}"
        )

    def get_pair_detect_gates(self) -> Dict[Tuple[int, int], float]:
        """获取当前pair gate快照"""
        return dict(self._pair_detect_gate)

    def reset_pair_detect_gates(self):
        """重置所有pair gate（调试/全局重启时可用）"""
        self._pair_detect_gate.clear()
        self._handled_conflicts_by_bucket.clear()

    def set_pair_detect_gate(self, agv_id_1: int, agv_id_2: int, gate_time: float):
        """手动设置某AGV对检测门槛（单调不减）"""
        if not self.enable_pair_gate:
            return
        k = self._pair_key(agv_id_1, agv_id_2)
        gt = float(gate_time)
        self._pair_detect_gate[k] = max(float(self._pair_detect_gate.get(k, 0.0)), gt)

    def _pair_overlap_after_gate(
            self,
            w1: TimeWindow,
            w2: TimeWindow,
            family: str = "other",
            location_key: str = ""
    ) -> Tuple[bool, float, float]:
        """
        判断两个窗口在pair+family+location gate之后是否仍有有效重叠
        返回: (valid, overlap_start_clamped, overlap_end)
        """
        if not self._windows_overlap(w1, w2):
            return False, 0.0, 0.0
        # Complete conflict instances are filtered after detection. Pair-wide
        # time clamping would also suppress different conflicts at this place.
        return True, max(w1.start, w2.start), min(w1.end, w2.end)

        overlap_start = max(w1.start, w2.start)
        overlap_end = min(w1.end, w2.end)

        k_pair = self._pair_key(w1.agv_id, w2.agv_id)
        k = (k_pair[0], k_pair[1], str(family), str(location_key))
        gate_t = float(self._pair_detect_gate.get(k, 0.0))

        if overlap_end <= gate_t:
            return False, 0.0, 0.0

        overlap_start_clamped = max(overlap_start, gate_t)
        if overlap_end <= overlap_start_clamped:
            return False, 0.0, 0.0

        return True, overlap_start_clamped, overlap_end

    def update_pair_gate_by_replan_results(self, conflicts: List[ConflictDetail], replan_results):
        """
        根据“本轮冲突 + 重规划结果”推进pair gate（单调不减）：
        - 仅处理双AGV冲突
        - 仅当该对中至少一方 success 且 strategy in {wait, reroute} 才推进
        - 候选时间规则（与“策略执行期占用语义”一致）：
          * wait:    wait_end_time > wait_start_time > effective_time > resume_action_time > conflict_start
          * reroute: wait_end_time > resume_action_time > effective_time > wait_start_time > conflict_start
            （注意：reroute改为保守推进，避免过早从wait_start重新检测）
        """
        if (not self.enable_pair_gate) or (not conflicts) or (not replan_results):
            return

        # 规整 replan_results 为 agv_id -> result
        successful_conflict_ids = set()
        for result in replan_results:
            try:
                strategy, _, is_success, _ = parse_replan_semantics(result)
            except Exception:
                continue
            if not is_success or strategy not in ("wait", "reroute"):
                continue
            conflict_id = (
                result.get("source_conflict_id", "")
                if isinstance(result, dict)
                else getattr(result, "source_conflict_id", "")
            )
            if conflict_id:
                successful_conflict_ids.add(str(conflict_id))

        for conflict in conflicts:
            if str(conflict.conflict_id) not in successful_conflict_ids:
                continue
            bucket = self._strict_gate_bucket(conflict)
            self._handled_conflicts_by_bucket[bucket].add(
                self._strict_gate_key(conflict)
            )
        return

        rr_map = {}
        if isinstance(replan_results, dict):
            for k, v in replan_results.items():
                rr_map[int(k)] = v
        elif isinstance(replan_results, list):
            for r in replan_results:
                if isinstance(r, dict):
                    agv_id = r.get("agv_id", None)
                else:
                    agv_id = getattr(r, "agv_id", None)
                if agv_id is None:
                    continue
                rr_map[int(agv_id)] = r
        else:
            return

        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        def _to_float(x):
            try:
                v = float(x)
                return v if np.isfinite(v) else None
            except Exception:
                return None

        for c in conflicts:
            # 只推进双AGV冲突的pair gate
            if not c.agv_ids or len(c.agv_ids) < 2:
                continue

            a, b = int(c.agv_ids[0]), int(c.agv_ids[1])
            ra = rr_map.get(a, None)
            rb = rr_map.get(b, None)

            cand_list = []

            for r in (ra, rb):
                if r is None:
                    continue

                try:
                    strategy, status, is_success, _ = parse_replan_semantics(r)
                except Exception:
                    # 非法语义结果忽略
                    continue

                if (not is_success) or strategy not in ("wait", "reroute"):
                    continue

                wait_start_t = _to_float(_get(r, "wait_start_time", None))
                wait_end_t = _to_float(_get(r, "wait_end_time", None))
                effective_t = _to_float(_get(r, "effective_time", None))
                resume_t = _to_float(_get(r, "resume_action_time", None))
                conflict_start_t = _to_float(c.time_info.get("conflict_start", None)) if isinstance(c.time_info,
                                                                                                    dict) else None

                cand = None
                if strategy == "wait":
                    # wait：等待结束最能代表“该次冲突处理完成”
                    for t in (wait_end_t, wait_start_t, effective_t, resume_t, conflict_start_t):
                        if t is not None:
                            cand = t
                            break
                else:  # reroute（保守）
                    # reroute：优先动作稳定结束（wait_end/resume），避免wait_start过早放开检测
                    for t in (wait_end_t, resume_t, effective_t, wait_start_t, conflict_start_t):
                        if t is not None:
                            cand = t
                            break

                if cand is not None:
                    cand_list.append(float(cand))

            if not cand_list:
                continue

            family = self._family_from_conflict_type(c.type)
            location_key = self._location_key_from_conflict(c)

            k_pair = self._pair_key(a, b)
            k = (k_pair[0], k_pair[1], family, location_key)

            self._pair_detect_gate[k] = max(
                float(self._pair_detect_gate.get(k, 0.0)),
                max(cand_list)
            )



    def _build_region_zone_maps(self):
        """统一构建：管控区域 + 禁区 的节点映射（由20x10矩阵生成）"""
        crm = np.asarray(self.control_region_matrix, dtype=int)
        fzm = np.asarray(self.forbidden_zone_matrix, dtype=int)

        if crm.shape != (self.rows, self.cols):
            raise ValueError(f"control_region_ids 维度错误: {crm.shape}, 期望 {(self.rows, self.cols)}")
        if fzm.shape != (self.rows, self.cols):
            raise ValueError(f"forbidden_zone_ids 维度错误: {fzm.shape}, 期望 {(self.rows, self.cols)}")

        self._control_region_to_nodes.clear()
        self._node_to_control_region.clear()
        self._forbidden_zone_to_nodes.clear()
        self._node_to_forbidden_zone.clear()
        self.forbidden_nodes.clear()

        for r in range(self.rows):
            for c in range(self.cols):
                idx = r * self.cols + c

                cr = int(crm[r, c])
                if cr < 0:
                    raise ValueError(f"control_region_ids 出现负值: ({r},{c})={cr}")
                if cr > 0:
                    self._control_region_to_nodes.setdefault(cr, []).append(idx)
                    self._node_to_control_region[idx] = cr

                fz = int(fzm[r, c])
                if fz < 0:
                    raise ValueError(f"forbidden_zone_ids 出现负值: ({r},{c})={fz}")
                if fz > 0:
                    self._forbidden_zone_to_nodes.setdefault(fz, []).append(idx)
                    self._node_to_forbidden_zone[idx] = fz
                    self.forbidden_nodes.add(idx)

        self.control_region_id_list = sorted(self._control_region_to_nodes.keys())
        self.forbidden_zone_id_list = sorted(self._forbidden_zone_to_nodes.keys())

    def _timeline_signatures(self, agv_infos: List[Dict]) -> Dict[int, Tuple]:
        signatures = {}
        for info in agv_infos:
            agv_id = int(info["id"])
            timeline = self.timeline_engine.timelines.get(agv_id)
            signatures[agv_id] = (
                timeline,
                self.timeline_engine.get_timeline_version(agv_id),
                float(info.get("speed", 1.0)),
            )
        return signatures

    @staticmethod
    def _timeline_signature_changed(previous: Optional[Tuple], current: Tuple) -> bool:
        if previous is None:
            return True
        return previous[0] is not current[0] or previous[1:] != current[1:]

    def _detection_context(
            self,
            agv_infos: List[Dict],
            forbidden_zones: List[int],
            control_region_ids: List[int],
            node_stay_time: float,
            safety_interval: float,
    ) -> Tuple:
        pair_gates = tuple(sorted(
            (tuple(key) if isinstance(key, tuple) else key, float(value))
            for key, value in self._pair_detect_gate.items()
        ))
        rms_boundaries = tuple(sorted(
            (int(agv_id), int(index))
            for agv_id, index in (getattr(self.timeline_engine, "rms_replan_start_indices", {}) or {}).items()
        ))
        return (
            tuple(int(info["id"]) for info in agv_infos),
            tuple(sorted(int(node) for node in forbidden_zones)),
            tuple(sorted(int(region) for region in control_region_ids)),
            float(node_stay_time),
            float(safety_interval),
            bool(self.enable_pair_gate),
            pair_gates,
            rms_boundaries,
        )

    @staticmethod
    def _conflict_sort_key(conflict: ConflictDetail) -> Tuple[int, float, int]:
        type_rank = {
            ConflictType.REGION: 0,
            ConflictType.NODE_TERMINAL_OCCUPANCY: 0,
            ConflictType.NODE_OPPOSITE: 3,
            ConflictType.NODE_CROSSING: 2,
            ConflictType.NODE_SAME_DIRECTION: 1,
            ConflictType.EDGE_OCCUPY: 4,
        }.get(conflict.type, 9)
        if conflict.type == ConflictType.FORBIDDEN_ZONE:
            return 0, float("-inf"), type_rank
        try:
            conflict_time = float(conflict.time_info.get("conflict_start", 0.0))
        except Exception:
            conflict_time = 0.0
        if not np.isfinite(conflict_time):
            conflict_time = 0.0
        return 1, round(conflict_time, 6), type_rank

    @staticmethod
    def _conflict_dedup_key(conflict: ConflictDetail) -> Tuple:
        cached = getattr(conflict, "_dedup_key", None)
        if cached is not None:
            return cached
        info = conflict.time_info if isinstance(conflict.time_info, dict) else {}
        conflict_time = float(info.get("conflict_start", 0.0))
        occurrence_key = (
            info.get("agv1_path_index"), info.get("agv1_occurrence"),
            info.get("agv2_path_index"), info.get("agv2_occurrence"),
            info.get("agv1_edge_index"), info.get("agv1_edge_occurrence"),
            info.get("agv2_edge_index"), info.get("agv2_edge_occurrence"),
        )
        key = (
            conflict.type.value,
            tuple(sorted(conflict.agv_ids)),
            conflict.location,
            occurrence_key,
            round(conflict_time, 3),
        )
        conflict._dedup_key = key
        return key

    def _recalculate_earliest_conflict(self):
        if not self._conflict_cache_by_key:
            self._earliest_conflict = None
            self._earliest_conflict_key = None
            return
        self._earliest_conflict = min(
            self._conflict_cache_by_key.values(),
            key=self._conflict_sort_key,
        )
        self._earliest_conflict_key = self._conflict_dedup_key(self._earliest_conflict)

    def _replace_conflict_cache(self, conflicts: List[ConflictDetail]):
        self._conflict_cache_by_key = {}
        self._conflict_keys_by_agv = defaultdict(set)
        for conflict in conflicts:
            key = self._conflict_dedup_key(conflict)
            if key in self._conflict_cache_by_key:
                continue
            self._conflict_cache_by_key[key] = conflict
            for agv_id in conflict.agv_ids:
                self._conflict_keys_by_agv[int(agv_id)].add(key)
        self._recalculate_earliest_conflict()

    def _refresh_conflict_cache(self, changed_agv_ids: set, conflicts: List[ConflictDetail]):
        removed_keys = set()
        for agv_id in changed_agv_ids:
            removed_keys.update(self._conflict_keys_by_agv.get(int(agv_id), set()))
        earliest_removed = self._earliest_conflict_key in removed_keys

        for key in removed_keys:
            old_conflict = self._conflict_cache_by_key.pop(key, None)
            if old_conflict is None:
                continue
            for agv_id in old_conflict.agv_ids:
                self._conflict_keys_by_agv[int(agv_id)].discard(key)

        appended = []
        for conflict in conflicts:
            key = self._conflict_dedup_key(conflict)
            if key in self._conflict_cache_by_key:
                continue
            self._conflict_cache_by_key[key] = conflict
            appended.append(conflict)
            for agv_id in conflict.agv_ids:
                self._conflict_keys_by_agv[int(agv_id)].add(key)

        if earliest_removed:
            self._recalculate_earliest_conflict()
        else:
            for conflict in appended:
                if (
                    self._earliest_conflict is None
                    or self._conflict_sort_key(conflict)
                    < self._conflict_sort_key(self._earliest_conflict)
                ):
                    self._earliest_conflict = conflict
                    self._earliest_conflict_key = self._conflict_dedup_key(conflict)

    def _detect_conflicts_for_agvs(
            self,
            changed_agv_ids: set,
            agv_infos: List[Dict],
            node_occupy_windows: Dict[int, List[TimeWindow]],
            edge_occupy_windows: Dict[str, List[TimeWindow]],
            all_agv_node_windows: Dict[int, Dict[int, List[TimeWindow]]],
            region_occupy_windows: Dict[int, List[TimeWindow]],
            forbidden_zones: List[int],
            control_region_ids: List[int],
            safety_interval: float,
    ) -> List[ConflictDetail]:
        """Recompute every conflict involving one of the changed AGVs."""
        changed_agv_ids = {int(agv_id) for agv_id in changed_agv_ids}
        changed_infos = [
            info for info in agv_infos if int(info["id"]) in changed_agv_ids
        ]
        agv_paths = {int(info["id"]): self.resources.path(info["path"]) for info in agv_infos}
        conflicts = []
        self._suppressed_conflicts.clear()

        conflicts.extend(self._detect_forbidden_zone_conflicts(
            agv_infos=changed_infos,
            forbidden_zones=forbidden_zones,
        ))

        affected_regions = {
            int(region_id)
            for region_id, windows in region_occupy_windows.items()
            if any(int(window.agv_id) in changed_agv_ids for window in windows)
        }
        region_subset = {
            region_id: windows
            for region_id, windows in region_occupy_windows.items()
            if region_id in affected_regions
        }
        if region_subset:
            conflicts.extend(self._detect_region_conflicts(
                region_occupy_windows=region_subset,
                control_region_ids=control_region_ids,
            ))

        affected_nodes = set()
        for agv_id in changed_agv_ids:
            affected_nodes.update(map(self.resources.key, all_agv_node_windows.get(agv_id, {})))
        node_subset = {
            node: windows
            for node, windows in node_occupy_windows.items()
            if node in affected_nodes
        }
        if node_subset:
            conflicts.extend(self._detect_node_conflicts_first_only(
                node_occupy_windows=node_subset,
                agv_paths=agv_paths,
                safety_interval=safety_interval,
            ))

        affected_edges = set()
        for agv_id in changed_agv_ids:
            for edge_id in self.timeline_engine.get_agv_edge_windows(agv_id):
                edge_id = self.resources.edge(str(edge_id))
                affected_edges.add(edge_id)
                try:
                    u, v = map(int, str(edge_id).split("-"))
                    affected_edges.add(f"{v}-{u}")
                except (TypeError, ValueError):
                    pass
        edge_subset = {
            edge_id: windows
            for edge_id, windows in edge_occupy_windows.items()
            if edge_id in affected_edges
        }
        if edge_subset:
            conflicts.extend(self._detect_edge_conflicts_simple(
                edge_occupy_windows=edge_subset
            ))

        return [
            conflict for conflict in conflicts
            if changed_agv_ids.intersection(int(x) for x in conflict.agv_ids)
        ]

    @timed_solver_method("region_windows")
    def _merge_region_time_windows(self, agv_infos: List[Dict], all_agv_node_windows: Dict[int, Dict[int, List[TimeWindow]]]) -> Dict:
        active_ids = {int(info["id"]) for info in agv_infos}
        for stale_id in tuple(self._region_windows_by_agv):
            if stale_id not in active_ids:
                self._region_windows_by_agv.pop(stale_id, None)

        for agv_info in agv_infos:
            agv_id = int(agv_info["id"])
            version = self.timeline_engine.get_timeline_version(agv_id)
            cached = self._region_windows_by_agv.get(agv_id)
            if cached is not None and cached[0] == version:
                continue

            region_time_segments = defaultdict(list)
            for node_index, windows in all_agv_node_windows.get(agv_id, {}).items():
                region_id = self._node_to_control_region.get(node_index, 0)
                if region_id > 0 and region_id in self.control_region_id_list:
                    region_time_segments[region_id].extend(
                        (window.start, window.end) for window in windows
                    )

            windows_by_region = {}
            for region_id, time_segments in region_time_segments.items():
                if not time_segments:
                    continue
                time_segments.sort(key=lambda item: item[0])
                merged = []
                current_start, current_end = time_segments[0]
                for start, end in time_segments[1:]:
                    if start <= current_end:
                        current_end = max(current_end, end)
                    else:
                        merged.append((current_start, current_end))
                        current_start, current_end = start, end
                merged.append((current_start, current_end))
                windows_by_region[region_id] = [
                    TimeWindow(agv_id=agv_id, start=start, end=end)
                    for start, end in merged
                ]
            self._region_windows_by_agv[agv_id] = (version, windows_by_region)

        control_region_windows = defaultdict(list)
        for agv_info in agv_infos:
            agv_id = int(agv_info["id"])
            for region_id, windows in self._region_windows_by_agv[agv_id][1].items():
                control_region_windows[region_id].extend(windows)

        self._merge_rms_current_region_occupancy(control_region_windows)
        self._region_chronological_windows = {
            region_id: sorted(windows, key=lambda window: (window.start, window.end))
            for region_id, windows in control_region_windows.items()
        }
        return dict(control_region_windows)

    def _merge_rms_current_region_occupancy(self, control_region_windows):
        context = self.map_data.get("rms_context", {}) if isinstance(self.map_data, dict) else {}
        areas = context.get("control_areas", []) or []
        agv_by_robot = context.get("agv_id_by_robot_name", {}) or {}
        for area in areas:
            try:
                if int(area.get("occupiedStatus") or 0) != 1:
                    continue
                region_id = int(area.get("region_id") or 0)
            except (TypeError, ValueError):
                continue
            if region_id <= 0:
                continue

            robot_name = str(area.get("robotId") or "")
            agv_id = agv_by_robot.get(robot_name)
            if agv_id is None:
                continue
            try:
                agv_id = int(agv_id)
            except (TypeError, ValueError):
                continue

            release_time = self._estimate_region_release_time(agv_id, region_id)
            if release_time is None or release_time <= 0:
                continue
            control_region_windows[region_id].append(
                TimeWindow(agv_id=agv_id, start=0.0, end=float(release_time))
            )

    def _estimate_region_release_time(self, agv_id: int, region_id: int) -> Optional[float]:
        tl = self.timeline_engine.timelines.get(int(agv_id)) if self.timeline_engine is not None else None
        if tl is None or not tl.path:
            return None

        first_idx = None
        for i, node in enumerate(tl.path):
            if self._node_to_control_region.get(int(node), 0) != int(region_id):
                continue
            try:
                if float(tl.leave_times[i]) >= 0.0:
                    first_idx = i
                    break
            except (IndexError, TypeError, ValueError):
                continue
        if first_idx is None:
            return None

        release = None
        for j in range(first_idx, len(tl.path)):
            node_region = self._node_to_control_region.get(int(tl.path[j]), 0)
            if int(node_region) != int(region_id):
                break
            try:
                release = float(tl.leave_times[j])
            except (IndexError, TypeError, ValueError):
                break
        return release

    def _detect_all_conflicts_final(
            self,
            agv_infos: List[Dict],
            node_occupy_windows: Dict[int, List[TimeWindow]],
            edge_occupy_windows: Dict[str, List[TimeWindow]],
            region_occupy_windows: Dict[int, List[TimeWindow]],
            forbidden_zones: List[int],
            control_region_ids: List[int],
            safety_interval: float
    ) -> List[ConflictDetail]:
        conflicts = []
        self._suppressed_conflicts.clear()

        conflicts.extend(self._detect_forbidden_zone_conflicts(
            agv_infos=agv_infos,
            forbidden_zones=forbidden_zones
        ))

        if control_region_ids and len(control_region_ids) > 0:
            conflicts.extend(self._detect_region_conflicts(
                region_occupy_windows=region_occupy_windows,
                control_region_ids=control_region_ids
            ))

        agv_paths = {info['id']: self.resources.path(info['path']) for info in agv_infos}
        conflicts.extend(self._detect_node_conflicts_first_only(
            node_occupy_windows=node_occupy_windows,
            agv_paths=agv_paths,
            safety_interval=safety_interval
        ))

        conflicts.extend(self._detect_edge_conflicts_simple(
            edge_occupy_windows=edge_occupy_windows
        ))

        return conflicts

    @staticmethod
    def _overlap_groups(
            windows: List[TimeWindow],
            chronological_windows: List[TimeWindow]
    ) -> List[Tuple[int, List[int]]]:
        """Return overlapping pairs in the original nested-loop order."""
        positions = {id(window): index for index, window in enumerate(windows)}
        active = []
        pairs = []
        for window in chronological_windows:
            start = float(window.start)
            active = [item for item in active if float(item.end) > start]
            current_index = positions.get(id(window))
            if current_index is None:
                continue
            for previous in active:
                if float(window.end) <= float(previous.start):
                    continue
                previous_index = positions[id(previous)]
                if previous_index < current_index:
                    pairs.append((previous_index, current_index))
                else:
                    pairs.append((current_index, previous_index))
            active.append(window)

        pairs.sort()
        groups = []
        for first_index, second_index in pairs:
            if not groups or groups[-1][0] != first_index:
                groups.append((first_index, [second_index]))
            else:
                groups[-1][1].append(second_index)
        return groups

    @staticmethod
    def _cross_overlap_groups(
            first_windows: List[TimeWindow],
            second_windows: List[TimeWindow],
            first_chronological: List[TimeWindow],
            second_chronological: List[TimeWindow]
    ) -> List[Tuple[int, List[int]]]:
        """Return cross-list overlaps in the original Cartesian-product order."""
        first_positions = {id(window): index for index, window in enumerate(first_windows)}
        second_positions = {id(window): index for index, window in enumerate(second_windows)}
        pairs = []
        second_start = 0
        for first in first_chronological:
            while (
                second_start < len(second_chronological)
                and float(second_chronological[second_start].end) <= float(first.start)
            ):
                second_start += 1
            for second in second_chronological[second_start:]:
                if float(second.start) >= float(first.end):
                    break
                if float(first.start) < float(second.end):
                    pairs.append((first_positions[id(first)], second_positions[id(second)]))

        pairs.sort()
        groups = []
        for first_index, second_index in pairs:
            if not groups or groups[-1][0] != first_index:
                groups.append((first_index, [second_index]))
            else:
                groups[-1][1].append(second_index)
        return groups

    def _classify_conflict_by_path(self, w1, w2, conflict_node, agv1_path, agv2_path, safety_interval):
        cache_key = (
            int(w1.agv_id), self.timeline_engine.get_timeline_version(int(w1.agv_id)),
            int(w2.agv_id), self.timeline_engine.get_timeline_version(int(w2.agv_id)),
            int(conflict_node), w1.path_index, w1.occurrence,
            w2.path_index, w2.occurrence, float(safety_interval),
        )
        cached = self._classification_cache.get(cache_key)
        if cached is not None:
            return cached
        result = self._classify_conflict_by_path_uncached(
            w1, w2, conflict_node, agv1_path, agv2_path, safety_interval
        )
        self._classification_cache[cache_key] = result
        return result

    @timed_solver_method("edge_check")
    def _detect_edge_conflicts_simple(self, edge_occupy_windows: Dict[str, List[TimeWindow]]) -> List[ConflictDetail]:
        conflicts, detected_pairs = [], set()

        # 同向边占用
        for edge_id, windows in edge_occupy_windows.items():
            u, v = map(int, edge_id.split('-'))
            chronological = (sorted(windows, key=lambda w: w.start) if self.resources.aliases
                             else self.timeline_engine.get_edge_chronological_windows(edge_id))
            for i, candidate_indices in self._overlap_groups(windows, chronological):
                for j in candidate_indices:
                    w1, w2 = windows[i], windows[j]
                    if w1.agv_id == w2.agv_id:
                        continue

                    loc_key = self._edge_occ_location_key(f"edge:{u}-{v}", w1, w2)
                    valid, overlap_start_eff, overlap_end_eff = self._pair_overlap_after_gate(
                        w1, w2, family="edge", location_key=loc_key
                    )
                    if not valid:
                        continue

                    overlap = overlap_end_eff - overlap_start_eff
                    conflict_start = overlap_start_eff
                    severity = 7 if overlap > 2.0 else (5 if overlap > 0.5 else 3)
                    agv_pair = tuple(sorted([w1.agv_id, w2.agv_id]))
                    key = (
                        "same", agv_pair, edge_id,
                        w1.path_index, w1.occurrence, w2.path_index, w2.occurrence,
                        round(conflict_start, 6)
                    )
                    if key in detected_pairs:
                        continue
                    detected_pairs.add(key)

                    ur, uc = self._index_to_position(u)
                    vr, vc = self._index_to_position(v)
                    conflicts.append(ConflictDetail(
                        type=ConflictType.EDGE_OCCUPY,
                        agv_ids=[w1.agv_id, w2.agv_id],
                        location=f"边{u}->{v}({ur},{uc})→({vr},{vc})",
                        severity=severity,
                        time_info={
                            "agv1_id": w1.agv_id, "agv1_window": [w1.start, w1.end],
                            "agv2_id": w2.agv_id, "agv2_window": [w2.start, w2.end],
                            "overlap_duration": overlap,
                            "conflict_start": conflict_start,
                            "edge_id": f"{u}-{v}",
                            "agv1_edge_index": w1.path_index,
                            "agv1_edge_occurrence": w1.occurrence,
                            "agv2_edge_index": w2.path_index,
                            "agv2_edge_occurrence": w2.occurrence,
                            "same_direction": True
                        },
                        description=f"AGV{w1.agv_id}和AGV{w2.agv_id}在边{u}->{v}同向占用冲突"
                    ))

        # 对向边占用
        processed_undirected = set()
        for edge_id, windows_uv in edge_occupy_windows.items():
            u, v = map(int, edge_id.split('-'))
            rev_id = f"{v}-{u}"
            if rev_id not in edge_occupy_windows:
                continue

            undirected = (min(u, v), max(u, v))
            if undirected in processed_undirected:
                continue
            processed_undirected.add(undirected)

            windows_vu = edge_occupy_windows[rev_id]
            overlap_groups = self._cross_overlap_groups(
                windows_uv,
                windows_vu,
                sorted(windows_uv, key=lambda w: w.start) if self.resources.aliases else self.timeline_engine.get_edge_chronological_windows(edge_id),
                sorted(windows_vu, key=lambda w: w.start) if self.resources.aliases else self.timeline_engine.get_edge_chronological_windows(rev_id),
            )
            for i, candidate_indices in overlap_groups:
                for j in candidate_indices:
                    w1, w2 = windows_uv[i], windows_vu[j]
                    if w1.agv_id == w2.agv_id:
                        continue

                    loc_key = self._edge_occ_location_key(f"edge_op:{undirected[0]}-{undirected[1]}", w1, w2)
                    valid, overlap_start_eff, overlap_end_eff = self._pair_overlap_after_gate(
                        w1, w2, family="edge", location_key=loc_key
                    )
                    if not valid:
                        continue

                    overlap = overlap_end_eff - overlap_start_eff
                    conflict_start = overlap_start_eff
                    severity = 8 if overlap > 2.0 else (6 if overlap > 0.5 else 4)

                    agv_pair = tuple(sorted([w1.agv_id, w2.agv_id]))
                    key = (
                        "opposite", agv_pair, undirected,
                        w1.path_index, w1.occurrence, w2.path_index, w2.occurrence,
                        round(conflict_start, 6)
                    )
                    if key in detected_pairs:
                        continue
                    detected_pairs.add(key)

                    ur, uc = self._index_to_position(undirected[0])
                    vr, vc = self._index_to_position(undirected[1])

                    conflicts.append(ConflictDetail(
                        type=ConflictType.EDGE_OCCUPY,
                        agv_ids=[w1.agv_id, w2.agv_id],
                        location=f"边{undirected[0]}<->{undirected[1]}({ur},{uc})↔({vr},{vc})",
                        severity=severity,
                        time_info={
                            "agv1_id": w1.agv_id, "agv1_window": [w1.start, w1.end],
                            "agv2_id": w2.agv_id, "agv2_window": [w2.start, w2.end],
                            "overlap_duration": overlap,
                            "conflict_start": conflict_start,
                            "edge_id": f"{u}-{v} vs {v}-{u}",
                            "agv1_edge_index": w1.path_index,
                            "agv1_edge_occurrence": w1.occurrence,
                            "agv2_edge_index": w2.path_index,
                            "agv2_edge_occurrence": w2.occurrence,
                            "same_direction": False
                        },
                        description=f"AGV{w1.agv_id}与AGV{w2.agv_id}在边{u}<->{v}对向占用冲突"
                    ))

        return conflicts

    @timed_solver_method("forbidden_check")
    def _detect_forbidden_zone_conflicts(self, agv_infos, forbidden_zones):
        conflicts = []
        if not forbidden_zones:
            return conflicts

        forbidden_set = set(int(x) for x in forbidden_zones)
        detected_this_round = set()

        agv_path_map = {}
        for info in agv_infos or []:
            try:
                agv_id = int(info.get("id"))
                path = info.get("path", []) or []
                agv_path_map[agv_id] = list(path)
            except Exception:
                continue

        for agv_id, path in agv_path_map.items():
            if not path:
                continue

            released_source = released_source_for_forbidden_check(self.map_data, agv_id, path)
            hit_positions = [i for i, n in enumerate(path) if int(n) in forbidden_set
                             and not (i == 0 and released_source)]
            if not hit_positions:
                continue

            segments = []
            seg_s = hit_positions[0]
            prev = hit_positions[0]
            for p in hit_positions[1:]:
                if p == prev + 1:
                    prev = p
                else:
                    segments.append((seg_s, prev))
                    seg_s = p
                    prev = p
            segments.append((seg_s, prev))

            for s_idx, e_idx in segments:
                enter_node = int(path[s_idx])
                exit_node = int(path[e_idx])

                cid = (int(agv_id), int(s_idx), int(e_idx), int(enter_node), int(exit_node))
                if cid in detected_this_round:
                    continue
                detected_this_round.add(cid)

                row, col = self._index_to_position(enter_node)
                conflicts.append(ConflictDetail(
                    type=ConflictType.FORBIDDEN_ZONE,
                    agv_ids=[agv_id],
                    location=f"节点{enter_node}({row},{col})",
                    severity=9,
                    time_info={
                        "agv_id": agv_id,
                        "node_index": enter_node,
                        "forbidden_segment": [s_idx, e_idx],
                        "enter_node": enter_node,
                        "exit_node": exit_node
                    },
                    description=f"AGV{agv_id}路径经过禁区，需绕行"
                ))

        return conflicts

    @timed_solver_method("region_check")
    def _detect_region_conflicts(self, region_occupy_windows, control_region_ids):
        valid_region_set = set(control_region_ids) if control_region_ids else set(self.control_region_id_list)
        conflicts, detected_pairs = [], set()
        for region_id, windows in region_occupy_windows.items():
            if region_id <= 0 or region_id not in valid_region_set:
                continue
            chronological = self._region_chronological_windows.get(region_id, [])
            for i, candidate_indices in self._overlap_groups(windows, chronological):
                for j in candidate_indices:
                    w1, w2 = windows[i], windows[j]
                    if w1.agv_id == w2.agv_id:
                        continue

                    loc_key = f"region:{int(region_id)}"
                    valid, overlap_start_eff, overlap_end_eff = self._pair_overlap_after_gate(
                        w1, w2, family="region", location_key=loc_key
                    )
                    if not valid:
                        continue

                    pair_key = (tuple(sorted([w1.agv_id, w2.agv_id])), region_id, round(overlap_start_eff, 6))
                    if pair_key in detected_pairs:
                        continue

                    overlap = overlap_end_eff - overlap_start_eff
                    severity = 6 if overlap > 0.5 else 3
                    conflicts.append(ConflictDetail(
                        type=ConflictType.REGION,
                        agv_ids=[w1.agv_id, w2.agv_id],
                        location=f"管控区域{region_id}",
                        severity=severity,
                        time_info={
                            "agv1_id": w1.agv_id, "agv1_window": [w1.start, w1.end],
                            "agv2_id": w2.agv_id, "agv2_window": [w2.start, w2.end],
                            "overlap_duration": overlap,
                            "conflict_start": overlap_start_eff,
                            "region_id": region_id
                        },
                        description=f"AGV{w1.agv_id}和AGV{w2.agv_id}同时进入管控区域{region_id}"
                    ))
                    detected_pairs.add(pair_key)
        return conflicts

    @timed_solver_method("node_check")
    def _detect_node_conflicts_first_only(self, node_occupy_windows, agv_paths, safety_interval):
        all_conflicts = self._detect_node_conflicts_based_on_path(
            node_occupy_windows=node_occupy_windows,
            agv_paths=agv_paths,
            safety_interval=safety_interval
        )

        groups = {}
        owners = getattr(self.timeline_engine, "terminal_owners", ())
        for c in all_conflicts:
            pair = tuple(sorted(c.agv_ids))
            if self._strict_gate_suppresses(c) and any(
                    a in owners and agv_paths[a][-1] != agv_paths[b][-1] and agv_paths[a][-1] in agv_paths[b][:-1]
                    for a, b in (pair, pair[::-1])):
                continue
            groups.setdefault(pair, []).append(c)

        result = []
        for pair, cs in groups.items():
            cs.sort(key=lambda c: float(c.time_info.get("conflict_start", 0.0)))
            if not cs:
                continue

            t0 = float(cs[0].time_info.get("conflict_start", 0.0))
            for c in cs:
                t = float(c.time_info.get("conflict_start", 0.0))
                if abs(t - t0) < 1e-3:
                    result.append(c)
                else:
                    break

        return result

    def export_region_index(self):
        return {
            "node_to_control_region": dict(self._node_to_control_region),
            "control_region_to_nodes": {k: list(v) for k, v in self._control_region_to_nodes.items()},
            "node_to_forbidden_zone": dict(self._node_to_forbidden_zone),
            "forbidden_zone_to_nodes": {k: list(v) for k, v in self._forbidden_zone_to_nodes.items()},
            "forbidden_nodes": list(self.forbidden_nodes),
        }

    @staticmethod
    def _windows_overlap(w1: TimeWindow, w2: TimeWindow) -> bool:
        return w1.start < w2.end and w2.start < w1.end

    def _arrival_time_for_window(self, w: TimeWindow) -> float:
        try:
            idx = int(w.path_index)
            tl = self.timeline_engine.timelines.get(int(w.agv_id))
            if tl is not None and 0 <= idx < len(tl.arrival_times):
                return float(tl.arrival_times[idx])
        except Exception:
            pass
        return float(w.start)
