import numpy as np
from planner_runtime import timed_solver_method
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, replace
from enum import Enum
import logging
from collections import defaultdict
from wireless.timeline_engine import TimelineEngine, TimeWindow, parse_replan_semantics


logger = logging.getLogger(__name__)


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


class ConflictDetector:
    """
    冲突检测模块（pair gate版本，不兼容旧AGV gate）
    关键点：
    1) 支持不重建时间线（依赖 TimelineEngine 当前状态）
    2) 检测门槛改为“AGV对级 pair gate”
    3) gate 在“冲突生成前”参与判定（不是事后过滤）
    """

    def __init__(self, map_data: Dict, occupy_ahead: int = 2, timeline_engine: Optional[TimelineEngine] = None, enable_pair_gate: bool = True):
        self.map_data = map_data
        self.rows = map_data.get('rows', 20)
        self.cols = map_data.get('cols', 10)
        self.total_positions = self.rows * self.cols
        self.occupy_ahead = occupy_ahead
        self.timeline_engine = timeline_engine or TimelineEngine(map_data, occupy_ahead=occupy_ahead)
        self.resources = self.timeline_engine.resources

        self.reachable = map_data.get('reachable', np.ones((self.total_positions, self.total_positions), dtype=int))
        self.distance = map_data.get('distance', np.ones((self.total_positions, self.total_positions)))
        self.region_ids = map_data.get('region_ids', np.full((self.rows, self.cols), 0))

        # 区域矩阵（20x10，0=非区域，1/2/...=区域ID）
        self.control_region_matrix = np.asarray(
            map_data.get('control_region_ids', np.zeros((self.rows, self.cols), dtype=int)),
            dtype=int
        )
        self.forbidden_zone_matrix = np.asarray(
            map_data.get('forbidden_zone_ids', np.zeros((self.rows, self.cols), dtype=int)),
            dtype=int
        )

        self.node_enabled = map_data.get('node_enabled', np.ones((self.rows, self.cols), dtype=bool))
        self.edge_enabled = map_data.get('edge_enabled',
                                         np.ones((self.total_positions, self.total_positions), dtype=bool))
        self.disabled_edges = map_data.get('disabled_edges', [])

        # 统一映射索引
        self.control_region_id_list = []
        self.forbidden_zone_id_list = []

        self._control_region_to_nodes = {}
        self._node_to_control_region = {}

        self._forbidden_zone_to_nodes = {}
        self._node_to_forbidden_zone = {}

        self.forbidden_nodes = set()

        self._build_region_zone_maps()
        self._detected_conflicts = set()
        self._suppressed_conflicts = []

        # pair gate 保留为本轮/跨迭代防重复处理兜底。
        # 动态占用负责减少由原路径未来预占用造成的虚假冲突；
        # gate 只避免同一 AGV 对同一 occurrence 冲突被反复处理。
        self.enable_pair_gate = bool(enable_pair_gate)
        self._pair_detect_gate = defaultdict(float)
        self._handled_conflicts_by_bucket: Dict[Tuple, set] = defaultdict(set)

        # Conflict detection cache. TimelineEngine replaces the AGVTimeline
        # object whenever an AGV is updated, so object identity is a cheap and
        # exact dirty marker for the current planning process.
        self._conflict_cache: List[ConflictDetail] = []
        self._conflict_cache_initialized = False
        self._cached_timeline_signatures: Dict[int, Tuple] = {}
        self._cached_detection_context: Optional[Tuple] = None
        self._conflict_cache_by_key: Dict[Tuple, ConflictDetail] = {}
        self._conflict_keys_by_agv: Dict[int, set] = defaultdict(set)
        self._earliest_conflict: Optional[ConflictDetail] = None
        self._earliest_conflict_key: Optional[Tuple] = None
        self._validated_path_cache: Dict[Tuple[int, Tuple[int, ...], bool], bool] = {}
        self._region_windows_by_agv: Dict[int, Tuple[int, Dict[int, List[TimeWindow]]]] = {}
        self._region_chronological_windows: Dict[int, List[TimeWindow]] = {}
        self._classification_cache: Dict[Tuple, Tuple[ConflictType, int, str]] = {}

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

    def detect_conflicts(
        self,
        all_paths: List[List[int]],
        agv_speeds: List[float],
        agv_ids: List[int],
        node_stay_time: float = 1.0,
        safety_interval: float = 2.0,
        forbidden_zones: Optional[List[int]] = None,
        control_region_ids: Optional[List[int]] = None,
        rebuild_timeline: bool = False
    ) -> List[ConflictDetail]:
        """
        主冲突检测接口（pair gate增量版）
        - rebuild_timeline=False: 使用当前 timeline_engine 真实状态
        """
        if not all_paths or not agv_speeds:
            return []

        if len(all_paths) != len(agv_speeds) or len(all_paths) != len(agv_ids):
            raise ValueError(f"AGV数量不匹配: 路径数={len(all_paths)}, 速度数={len(agv_speeds)}, AGV编号数={len(agv_ids)}")

        for i, speed in enumerate(agv_speeds):
            if speed <= 0:
                agv_id = agv_ids[i] if i < len(agv_ids) else i
                raise ValueError(f"AGV {agv_id} 速度必须为正数: {speed}")

        if node_stay_time < 0 or safety_interval < 0:
            raise ValueError(f"时间参数必须为非负数: node_stay_time={node_stay_time}, safety_interval={safety_interval}")

        valid_paths, valid_speeds, valid_agv_ids = [], [], []
        for agv_id, (path, speed) in zip(agv_ids, zip(all_paths, agv_speeds)):
            if not path or len(path) < 2:
                logger.warning(f"AGV {agv_id} 路径为空或过短，已跳过")
                continue
            if not self._validate_path(agv_id, path):
                logger.warning(f"AGV {agv_id} 路径包含无效节点，已跳过")
                continue
            valid_paths.append(path)
            valid_speeds.append(speed)
            valid_agv_ids.append(agv_id)

        if not valid_paths:
            return []

        if forbidden_zones is None:
            forbidden_zones = list(self.forbidden_nodes)
        if control_region_ids is None:
            control_region_ids = list(self.control_region_id_list)

        if isinstance(control_region_ids, np.ndarray):
            control_region_ids = control_region_ids.tolist()
        elif not isinstance(control_region_ids, list):
            control_region_ids = list(control_region_ids)

        agv_infos = [{'id': agv_id, 'path': path, 'speed': speed}
                     for agv_id, path, speed in zip(valid_agv_ids, valid_paths, valid_speeds)]

        if rebuild_timeline:
            self.timeline_engine.build_initial(agv_infos=agv_infos, node_stay_time=node_stay_time)

        node_occupy_windows = self.timeline_engine.get_node_occupy_windows()
        edge_occupy_windows = self.timeline_engine.get_edge_occupy_windows()

        all_agv_node_windows = {
            info['id']: self.timeline_engine.get_agv_node_windows(info['id']) for info in agv_infos
        }

        region_occupy_merged = self._merge_region_time_windows(agv_infos, all_agv_node_windows)

        if self.resources.aliases:
            node_occupy_windows = self.resources.merge_windows(node_occupy_windows, self.resources.key)
            edge_occupy_windows = self.resources.merge_windows(edge_occupy_windows, self.resources.edge)

        current_signatures = self._timeline_signatures(agv_infos)
        detection_context = self._detection_context(
            agv_infos=agv_infos,
            forbidden_zones=forbidden_zones,
            control_region_ids=control_region_ids,
            node_stay_time=node_stay_time,
            safety_interval=safety_interval,
        )

        can_increment = (
            self._conflict_cache_initialized
            and not rebuild_timeline
            and detection_context == self._cached_detection_context
            and set(current_signatures) == set(self._cached_timeline_signatures)
        )

        changed_agv_ids = {
            agv_id
            for agv_id, signature in current_signatures.items()
            if self._timeline_signature_changed(
                self._cached_timeline_signatures.get(agv_id), signature
            )
        } if can_increment else set()

        if can_increment and not changed_agv_ids:
            unique_conflicts = list(self._conflict_cache_by_key.values())
        elif can_increment:
            refreshed_conflicts = self._detect_conflicts_for_agvs(
                changed_agv_ids=changed_agv_ids,
                agv_infos=agv_infos,
                node_occupy_windows=node_occupy_windows,
                edge_occupy_windows=edge_occupy_windows,
                all_agv_node_windows=all_agv_node_windows,
                region_occupy_windows=region_occupy_merged,
                forbidden_zones=forbidden_zones,
                control_region_ids=control_region_ids,
                safety_interval=safety_interval,
            )
            self._refresh_conflict_cache(changed_agv_ids, refreshed_conflicts)
            unique_conflicts = list(self._conflict_cache_by_key.values())
        else:
            conflicts = self._detect_all_conflicts_final(
                agv_infos=agv_infos,
                node_occupy_windows=node_occupy_windows,
                edge_occupy_windows=edge_occupy_windows,
                region_occupy_windows=region_occupy_merged,
                forbidden_zones=forbidden_zones,
                control_region_ids=control_region_ids,
                safety_interval=safety_interval
            )
            unique_conflicts = self._remove_duplicate_conflicts(conflicts)
            self._replace_conflict_cache(unique_conflicts)

        self._conflict_cache = list(unique_conflicts)
        self._conflict_cache_initialized = True
        self._cached_timeline_signatures = current_signatures
        self._cached_detection_context = detection_context
        self._detected_conflicts.clear()
        if self.enable_pair_gate:
            visible_conflicts = [
                conflict for conflict in unique_conflicts
                if not self._strict_gate_suppresses(conflict)
            ]
        else:
            visible_conflicts = unique_conflicts
        earliest_visible = (
            min(visible_conflicts, key=self._conflict_sort_key)
            if visible_conflicts else None
        )
        return ConflictList(visible_conflicts, earliest_visible)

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

    def _validate_path(self, agv_id: int, path: List[int]) -> bool:
        released_source = released_source_for_forbidden_check(self.map_data, agv_id, path)
        cache_key = (int(agv_id), tuple(int(node) for node in path), released_source)
        cached = self._validated_path_cache.get(cache_key)
        if cached is not None:
            return cached

        for index, node_index in enumerate(path):
            if node_index < 0 or node_index >= self.total_positions:
                logger.error(f"AGV {agv_id} 路径包含无效节点索引: {node_index}")
                self._validated_path_cache[cache_key] = False
                return False
            row, col = self._index_to_position(node_index)
            if not self.node_enabled[row, col] and not (index == 0 and released_source):
                logger.error(f"AGV {agv_id} 路径包含禁用节点: {node_index}")
                self._validated_path_cache[cache_key] = False
                return False

        tl = self.timeline_engine.timelines.get(int(agv_id))
        stationary_ok, stationary_error = TimelineEngine._validate_stationary_wait_encoding(
            path,
        )
        if not stationary_ok:
            logger.error(f"AGV {agv_id} 静止等待路径非法: {stationary_error}")
            self._validated_path_cache[cache_key] = False
            return False

        for i in range(len(path) - 1):
            if int(path[i]) == int(path[i + 1]):
                continue
            if not self.edge_enabled[path[i], path[i + 1]]:
                logger.error(f"AGV {agv_id} 路径包含禁用边: {path[i]}->{path[i + 1]}")
                self._validated_path_cache[cache_key] = False
                return False
        self._validated_path_cache[cache_key] = True
        return True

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

    def _detect_node_conflicts_based_on_path(self, node_occupy_windows, agv_paths, safety_interval):
        conflicts = []
        detected_pairs = set()

        owners = getattr(self.timeline_engine, 'terminal_owners', ())
        for node_index, windows in node_occupy_windows.items():
            if len(windows) < 2:
                continue
            for i, stop in enumerate(windows):
                owner = stop.agv_id
                if owner not in owners or stop.path_index != len(agv_paths[owner])-1:
                    continue
                last = max((w.end for w in windows if agv_paths[w.agv_id][-1] != node_index
                            and w.start >= stop.end), default=None)
                if last is not None:
                    windows = list(windows)
                    windows[i] = replace(stop, end=last)
            if self.resources.aliases or windows is not node_occupy_windows[node_index]:
                chronological = sorted(windows, key=lambda w: w.start)
            else:
                chronological = self.timeline_engine.get_node_chronological_windows(node_index)
            for i, candidate_indices in self._overlap_groups(windows, chronological):
                for j in candidate_indices:
                    w1, w2 = windows[i], windows[j]
                    if w1.agv_id == w2.agv_id:
                        continue

                    loc_key = self._node_occ_location_key(node_index, w1, w2)
                    valid, overlap_start_eff, overlap_end_eff = self._pair_overlap_after_gate(
                        w1, w2, family="node", location_key=loc_key
                    )
                    if not valid:
                        continue

                    overlap = overlap_end_eff - overlap_start_eff
                    conflict_start = overlap_start_eff
                    agv1_path = agv_paths.get(w1.agv_id, [])
                    agv2_path = agv_paths.get(w2.agv_id, [])

                    ctype, severity, desc = self._classify_conflict_by_path(
                        w1, w2, node_index, agv1_path, agv2_path, safety_interval
                    )

                    agv_pair = tuple(sorted([w1.agv_id, w2.agv_id]))
                    key = (
                        agv_pair, node_index, ctype.value,
                        w1.path_index, w1.occurrence, w2.path_index, w2.occurrence,
                        round(conflict_start, 6)
                    )
                    if key in detected_pairs:
                        continue

                    row, col = self._index_to_position(node_index)
                    conflicts.append(ConflictDetail(
                        type=ctype,
                        agv_ids=[w1.agv_id, w2.agv_id],
                        location=f"节点{node_index}({row},{col})",
                        severity=severity,
                        time_info={
                            "agv1_id": w1.agv_id, "agv1_window": [w1.start, w1.end],
                            "agv2_id": w2.agv_id, "agv2_window": [w2.start, w2.end],
                            "overlap_duration": overlap,
                            "node_index": node_index,
                            "agv1_path_index": w1.path_index,
                            "agv1_occurrence": w1.occurrence,
                            "agv1_arrival_time": self._arrival_time_for_window(w1),
                            "agv2_path_index": w2.path_index,
                            "agv2_occurrence": w2.occurrence,
                            "agv2_arrival_time": self._arrival_time_for_window(w2),
                            "conflict_start": conflict_start
                        },
                        description=desc
                    ))
                    detected_pairs.add(key)
        return conflicts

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

    def _classify_conflict_by_path_uncached(self, w1, w2, conflict_node, agv1_path, agv2_path, safety_interval):
        if conflict_node not in agv1_path or conflict_node not in agv2_path:
            return ConflictType.NODE_CROSSING, 6, f"AGV{w1.agv_id}和AGV{w2.agv_id}在节点{conflict_node}路径交叉"

        def _resolve_idx(path, w):
            # 1) path_index可信时直接使用
            if w.path_index is not None:
                try:
                    i = int(w.path_index)
                    if 0 <= i < len(path) and int(path[i]) == int(conflict_node):
                        return i
                except Exception:
                    pass

            # 2) path_index缺失时，用occurrence定位；不能退回path.index的第一次出现
            if w.occurrence is not None:
                try:
                    target_occ = int(w.occurrence)
                    cnt = 0
                    for i, n in enumerate(path):
                        if int(n) == int(conflict_node):
                            cnt += 1
                            if cnt == target_occ:
                                return i
                except Exception:
                    pass

            # 3) 只有该节点在路径中唯一出现时，才允许使用唯一索引
            candidates = [i for i, n in enumerate(path) if int(n) == int(conflict_node)]
            if len(candidates) == 1:
                return candidates[0]
            return None

        idx1 = _resolve_idx(agv1_path, w1)
        idx2 = _resolve_idx(agv2_path, w2)

        if idx1 is None or idx2 is None:
            return ConflictType.NODE_CROSSING, 7, (
                f"AGV{w1.agv_id}和AGV{w2.agv_id}在节点{conflict_node}路径交叉"
                f"（缺少可靠path_index/occurrence，未使用path.index兜底）"
            )

        from wireless.terminal_occupancy import terminal_owner
        owner = terminal_owner(self.timeline_engine, w1, w2, conflict_node, (agv1_path, agv2_path))
        if owner is not None:
            return ConflictType.NODE_TERMINAL_OCCUPANCY, 8, f"AGV{owner}终点占用节点{conflict_node}"

        def _incident_edges(path, idx):
            """Return directed edges incident to this exact path occurrence."""
            edges = set()
            if idx > 0:
                edges.add((int(path[idx - 1]), int(path[idx])))
            if idx < len(path) - 1:
                edges.add((int(path[idx]), int(path[idx + 1])))
            return edges

        edges1 = _incident_edges(agv1_path, idx1)
        edges2 = _incident_edges(agv2_path, idx2)

        def _crosses_immediate_turn(path, new_idx, step):
            """Do not join the outbound and return legs of an A->B->A maneuver."""
            other_idx = new_idx - (2 * step)
            return (
                0 <= other_idx < len(path)
                and int(path[new_idx]) == int(path[other_idx])
            )

        def _reverse_common_edge_count(path1, i1, path2, i2):
            """Count the reverse-contiguous edges through these exact occurrences."""
            count = 0

            # path1 backwards, path2 forwards
            a, b = i1 - 1, i2 + 1
            while a >= 0 and b < len(path2) and int(path1[a]) == int(path2[b]):
                if count > 0 and (
                    _crosses_immediate_turn(path1, a, -1)
                    or _crosses_immediate_turn(path2, b, 1)
                ):
                    break
                count += 1
                a -= 1
                b += 1

            # path1 forwards, path2 backwards
            a, b = i1 + 1, i2 - 1
            side_count = 0
            while a < len(path1) and b >= 0 and int(path1[a]) == int(path2[b]):
                if side_count > 0 and (
                    _crosses_immediate_turn(path1, a, 1)
                    or _crosses_immediate_turn(path2, b, -1)
                ):
                    break
                side_count += 1
                a += 1
                b -= 1
            return count + side_count

        # A node-level head-on conflict requires a reverse-common corridor of
        # at least two consecutive edges. A single reverse edge remains the
        # responsibility of edge conflict detection; the node itself may be a
        # branch crossing.
        reverse_common_edges = _reverse_common_edge_count(agv1_path, idx1, agv2_path, idx2)
        if reverse_common_edges >= 2:
            # A reverse corridor can terminate at a branch node. When the
            # reverse-contiguous part exists on only one side of this exact
            # occurrence and both AGVs leave in different directions, this
            # node event is an endpoint crossing rather than an interior
            # head-on event.
            left_count = 0
            a, b = idx1 - 1, idx2 + 1
            while a >= 0 and b < len(agv2_path) and int(agv1_path[a]) == int(agv2_path[b]):
                left_count += 1
                a -= 1
                b += 1

            right_count = 0
            a, b = idx1 + 1, idx2 - 1
            while a < len(agv1_path) and b >= 0 and int(agv1_path[a]) == int(agv2_path[b]):
                right_count += 1
                a += 1
                b -= 1

            next1 = int(agv1_path[idx1 + 1]) if idx1 + 1 < len(agv1_path) else None
            next2 = int(agv2_path[idx2 + 1]) if idx2 + 1 < len(agv2_path) else None
            one_sided_endpoint = (
                (left_count >= 2 and right_count == 0)
                or (right_count >= 2 and left_count == 0)
            )
            if (
                    one_sided_endpoint
                    and next1 is not None
                    and next2 is not None
                    and next1 != next2
            ):
                return ConflictType.NODE_CROSSING, 7, (
                    f"AGV{w1.agv_id}和AGV{w2.agv_id}在反向重合段端点{conflict_node}路径交叉"
                )
            return ConflictType.NODE_OPPOSITE, 8, f"AGV{w1.agv_id}和AGV{w2.agv_id}在节点{conflict_node}对向行驶"

        # Likewise, one shared directed edge identifies a same-direction
        # overlap at this occurrence.  Repeated nodes remain unambiguous
        # because idx1/idx2 were resolved from path_index/occurrence above.
        has_same_edge = bool(edges1.intersection(edges2))
        if (has_same_edge and idx1 > 0 and idx2 > 0
                and agv1_path[idx1 - 1] != agv2_path[idx2 - 1]
                and (w1.start - w2.start) * (w1.end - w2.end) < 0):
            return ConflictType.NODE_CROSSING, 7, f"车辆进入与释放节点{conflict_node}的先后不一致"
        if has_same_edge:
            time_interval = min(abs(w2.start - w1.end), abs(w1.start - w2.end))
            if 0 <= time_interval < safety_interval:
                return ConflictType.NODE_SAME_DIRECTION, 4, f"AGV{w1.agv_id}和AGV{w2.agv_id}在节点{conflict_node}跟随距离过近"
            return ConflictType.NODE_SAME_DIRECTION, 5, f"AGV{w1.agv_id}和AGV{w2.agv_id}在节点{conflict_node}同向行驶"

        return ConflictType.NODE_CROSSING, 7, f"AGV{w1.agv_id}和AGV{w2.agv_id}在节点{conflict_node}路径交叉"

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

    def _index_to_position(self, index: int) -> Tuple[int, int]:
        if index < 0 or index >= self.total_positions:
            logger.warning(f"节点索引越界: {index}, 最大索引: {self.total_positions - 1}")
            return 0, 0
        return index // self.cols, index % self.cols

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

    @staticmethod
    def _remove_duplicate_conflicts(conflicts: List[ConflictDetail]) -> List[ConflictDetail]:
        seen, unique = set(), []
        for c in conflicts:
            key = ConflictDetector._conflict_dedup_key(c)
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique
