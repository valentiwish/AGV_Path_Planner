import numpy as np
from planner_runtime import timed_solver_method
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, replace
from enum import Enum
import logging
from collections import defaultdict
from wireless.timeline_engine import TimelineEngine, TimeWindow, parse_replan_semantics
logger = logging.getLogger(__name__)
from planner_core.conflict_module import BaseConflictDetector, ConflictType, ConflictDetail, ConflictList, released_source_for_forbidden_check


class ConflictDetector(BaseConflictDetector):
    """WiFi implementation with communication-specific behavior."""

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
                    if (ctype == ConflictType.NODE_SAME_DIRECTION and w1.start != w2.start
                            and w1.path_index and w2.path_index
                            and agv1_path[w1.path_index - 1] == agv2_path[w2.path_index - 1]):
                        front, rear = (w1, w2) if w1.start < w2.start else (w2, w1)
                        at = self.timeline_engine.locate_agv_at_time(rear.agv_id, rear.start)
                        if (at.current_position_type == "edge" and at.path_index + 1 < rear.path_index
                                and front.end + safety_interval <= self.timeline_engine.timelines[rear.agv_id].arrival_times[at.path_index + 1]):
                            continue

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
                    # At a path start the matched reverse edges already prove
                    # that the departure opposes the other vehicle's approach.
                    and idx1 > 0 and idx2 > 0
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

    def _index_to_position(self, index: int) -> Tuple[int, int]:
        if index < 0 or index >= self.total_positions:
            logger.warning(f"节点索引越界: {index}, 最大索引: {self.total_positions - 1}")
            return 0, 0
        return index // self.cols, index % self.cols

    @staticmethod
    def _remove_duplicate_conflicts(conflicts: List[ConflictDetail]) -> List[ConflictDetail]:
        seen, unique = set(), []
        for c in conflicts:
            key = ConflictDetector._conflict_dedup_key(c)
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique
