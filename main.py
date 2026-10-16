# main.py
import os
import json
from collections import defaultdict
from rds_http_interface_package.planner_settings import NODE_STAY_TIME

from rds_http_interface_package.rms_conversion_layer import to_internal_active, to_internal_realtime
from astar_module import AStarPlanner, NoPathError
from conflict_module import ConflictDetector, ConflictType
from replaning import AGVReplanner, AGVState
from timeline_engine import TimelineEngine, parse_replan_semantics
from output_module import OutputModule
from animation_module import AnimationModule
from algorithm_logging import algorithm_log
from replan_logging import replan_active_log


def group_tasks_by_release_time(tasks_data):
    batches = defaultdict(list)
    for task in tasks_data:
        if task.get("id") is None:
            continue
        rt = float(task.get("release_time", 0.0))
        batches[rt].append(task)
    return [(rt, batches[rt]) for rt in sorted(batches.keys())]


def process_realtime_snapshot(
        payload,
        safety_interval: float = 2.0,
        node_stay_time: float = NODE_STAY_TIME,
        occupy_ahead: int = 2,
        apply_replan: bool = False,
):
    """Run the algorithm-side realtime calibration/detection flow for RMS 2.3.3 data.

    This is intentionally not an HTTP handler and does not adapt the output
    callback.  It only turns the RMS realtime snapshot into the existing
    timeline/conflict/replan pipeline.
    """
    realtime_input = to_internal_realtime(
        payload,
        snapshot_received_at=None,
        node_stay_time=node_stay_time,
    )
    agv_infos = realtime_input.build_timeline_agv_infos()

    shared_timeline = TimelineEngine(realtime_input.map_data, occupy_ahead=occupy_ahead)
    shared_timeline.build_initial(agv_infos, node_stay_time=node_stay_time)

    detector = ConflictDetector(
        realtime_input.map_data,
        occupy_ahead=occupy_ahead,
        timeline_engine=shared_timeline
    )
    region_index = detector.export_region_index() if hasattr(detector, "export_region_index") else {}

    replanner = AGVReplanner(
        realtime_input.map_data,
        safety_interval=safety_interval,
        node_stay_time=node_stay_time,
        timeline_engine=shared_timeline,
        region_index=region_index
    )
    replanner.set_elevator_state_by_agv_id(realtime_input.elevator_state_by_agv_id)

    states = {
        int(info["id"]): AGVState(
            agv_id=int(info["id"]),
            path=list(info.get("path", [])),
            speed=float(info.get("speed", 1.0)),
            original_path=list(info.get("original_path", info.get("path", []))),
        )
        for info in agv_infos
    }

    conflicts = detector.detect_conflicts(
        all_paths=[info["path"] for info in agv_infos],
        agv_speeds=[info["speed"] for info in agv_infos],
        agv_ids=[info["id"] for info in agv_infos],
        safety_interval=safety_interval,
        node_stay_time=node_stay_time,
        rebuild_timeline=False,
    )

    replan_results = []
    if apply_replan and conflicts:
        replan_results = replanner.replan_all(conflicts, states)
        if replan_results:
            shared_timeline.apply_replan_results(replan_results, default_node_stay_time=node_stay_time)

    return {
        "realtime_input": realtime_input,
        "timeline_engine": shared_timeline,
        "conflicts": conflicts,
        "suppressed_conflicts": detector.get_suppressed_conflicts(),
        "needs_replan": bool(conflicts),
        "replan_results": replan_results,
        "runtime_status_warnings": dict(realtime_input.realtime_blocked_status_by_agv_id),
    }


def main(
        max_iters: int = 8,
        enable_animation: bool = True,
        rms_request_path: str = None,
        enable_output: bool = True,
        internal_planning_input=None,
        animation_video_path=None,
        show_animation=True,
        video_fps=20,
        node_stay_time=NODE_STAY_TIME,
        planning_source="active",
        fixed_agv_infos=None,
):
    # 1) 输入
    if internal_planning_input is None:
        if rms_request_path is None:
            raise ValueError(
                "Planning input is required; start the HTTP service with start_path_planner.ps1"
            )
        with open(rms_request_path, "r", encoding="utf-8") as file:
            internal_planning_input = to_internal_active(json.load(file))
        robots_data, tasks_data, map_data = internal_planning_input.as_planner_tuple()
    else:
        robots_data, tasks_data, map_data = internal_planning_input.as_planner_tuple()

    # 2) 机器人-任务映射
    task_to_robot = {}
    robot_info_map = {}
    for robot in robots_data:
        agv_id = robot.get("id")
        task_id = robot.get("current_task_id")
        if agv_id is not None:
            robot_info_map[agv_id] = robot
        if agv_id is not None and task_id is not None:
            task_to_robot[task_id] = agv_id

    # 3) 任务按下发时间分批
    task_batches = group_tasks_by_release_time(tasks_data)
    if not task_batches:
        print("[INFO] 无可用任务，结束。")
        return
    all_release_tasks = []
    for _, batch in task_batches:
        all_release_tasks.extend(batch)
    task_batches = [(0.0, all_release_tasks)]

    from rms_execution_timeline import idle_resource_conflicts

    # 4) 初始化模块
    from rms_execution_timeline import apply_parked_locks
    context = map_data.get('rms_context', {})
    stationary_locks = {
        map_data['node_names'][task['goal']]: task.get('rms_robot_name')
        for task in tasks_data
        if ((task.get('rms_execution_profile') or {}).get('path') == [task['goal']]
            or (task['start'] == task['goal'] and not task.get('waypoints')
                and not context['running_task_map'].get(task.get('rms_robot_name'))
                and not context['nav_task_queue_map'].get(task.get('rms_robot_name'))))
    }
    idle_lock_owner = lambda robot: (
        not context.get('running_task_map', {}).get(robot)
        and not context.get('nav_task_queue_map', {}).get(robot)
    )
    stationary_locks.update({
        name: owner for name, owner in context.get('locked_stations', {}).items()
        if idle_lock_owner(owner)
    })
    apply_parked_locks(map_data, (
        task.get('rms_robot_name') for task in tasks_data
        if any(node != task['start'] for node in [*task.get('waypoints', []), task['goal']])
    ), stationary_locks=stationary_locks)
    planner = AStarPlanner(map_data)
    shared_timeline = TimelineEngine(map_data, occupy_ahead=2)
    detector = ConflictDetector(
        map_data,
        occupy_ahead=2,
        timeline_engine=shared_timeline,
        enable_pair_gate=True,
    )
    region_index = detector.export_region_index() if hasattr(detector, "export_region_index") else {}

    replanner = AGVReplanner(
        map_data,
        safety_interval=2.0,
        node_stay_time=node_stay_time,
        timeline_engine=shared_timeline,
        region_index=region_index,
    )

    if planning_source == "realtime":
        replanner.set_elevator_state_by_agv_id(map_data["rms_context"].get("elevator_state_by_agv_id", {}))
    elif "rms_context" in map_data:
        rms_context = map_data["rms_context"]
        robot_ids = rms_context.get("agv_id_by_robot_name", {})
        replanner.set_elevator_state_by_agv_id({
            int(robot_ids[name]): state
            for name, state in rms_context.get("elevator_map", {}).items()
            if name in robot_ids
        })

    # 5) 全局状态
    agv_states = {}
    agv_to_task = {}
    path_results = {}
    final_conflicts = []
    final_replan_results = []
    iteration_logs = []
    handled_idle_resources = set()

    global_iter_no = 0

    # 6) 按批次处理
    for release_time, batch_tasks in task_batches:
        batch_task_ids = [t["id"] for t in batch_tasks]
        print(f"\n[INFO] 处理批次 release_time = {release_time:.2f}s, tasks = {batch_task_ids}")

        batch_agv_infos = []

        # 6.1 批次内任务一起规划并接入
        for task in batch_tasks:
            task_id = task.get("id")
            agv_id = task_to_robot.get(task_id)
            task_release_time = float(task.get("release_time", release_time))
            algorithm_log(f"[{planning_source.upper()} START] robot={task.get('rms_robot_name', agv_id)} start={task.get('start')} release_time={task_release_time:.6f}s")

            if agv_id is None:
                print(f"[WARN] Task {task_id} 未绑定AGV，跳过")
                continue

            robot = robot_info_map.get(agv_id, {})
            speed = float(robot.get("speed", 1.0))

            try:
                if task['start'] == task['goal'] and not task.get('waypoints'):
                    path, cost, explored = [task['start']], 0.0, 0
                else:
                    from rms_execution_timeline import find_path_avoiding_idle_regions
                    path, cost, explored = find_path_avoiding_idle_regions(map_data, task, planner)
            except NoPathError:
                raise
            except Exception as e:
                print(f"[WARN] AGV {agv_id} 任务 {task_id} 规划失败: {e}")
                continue

            execution = task.get('rms_execution_profile')
            if execution is not None:
                prefix = map_data['rms_context']['active_execution_prefixes'].get(agv_id, [])
                path = list(prefix[:-1]) + list(path)
                execution = dict(execution, path=list(path))
                for field in ('waits', 'slots', 'moves'):
                    execution[field] = {i: value for i, value in execution[field].items()
                                        if i <= execution['boundary']}
                execution['waits'] = dict(execution['fixed_waits'])
                execution['slots'] = dict(execution['fixed_slots'])
                shared_timeline.rms_execution_profiles[agv_id] = execution

            agv_states[agv_id] = AGVState(
                agv_id=agv_id,
                path=path,
                speed=speed,
                original_path=path[:],
                task_priority=task.get("priority", 1),
            )
            agv_to_task[agv_id] = task_id
            path_results[task_id] = {
                "initial_path": path[:],
                "path": path,
                "cost": cost,
                "explored": explored
            }

            batch_agv_infos.append({
                "id": agv_id,
                "path": path,
                "speed": speed,
                "release_time": task_release_time,
                "rms_execution_profile": execution,
                "rms_replan_start_index": execution['boundary'] if execution else 0,
            })

        # 6.2 将本批次 AGV 一次性加入时间线
        # 说明：这里用“当前已有时间线 + 本批次”重建一次，以保证同批次一起进入，且与一次性下发一致
        if batch_agv_infos:
            all_agv_infos = []
            for agv_id, tl in shared_timeline.timelines.items():
                all_agv_infos.append({
                    "id": agv_id,
                    "path": tl.path[:],
                    "speed": tl.speed,
                    "release_time": getattr(tl, "start_time", 0.0),
                    "no_preoccupy_indices": set(getattr(tl, "no_preoccupy_indices", set()) or set()),
                    "strategy_barrier_indices": set(getattr(tl, "strategy_barrier_indices", set()) or set()),
                    "strategy_edge_indices": set(getattr(tl, "strategy_edge_indices", set()) or set())
                })
            all_agv_infos.extend(fixed_agv_infos or [])
            all_agv_infos.extend(batch_agv_infos)

            shared_timeline.build_initial(all_agv_infos, node_stay_time=node_stay_time, preserve_ledgers=True)
            for info in batch_agv_infos:
                if info.get('rms_execution_profile') is not None:
                    agv_id = info['id']
                    boundary = info['rms_execution_profile']['boundary']
                    tl = shared_timeline.timelines[agv_id]
                    names = map_data.get('node_names', [])
                    algorithm_log(f"[{planning_source.upper()} EXECUTION] AGV={agv_id} origin=0s "
                                  f"boundary={names[tl.path[boundary]]} "
                                  f"arrival={tl.arrival_times[boundary]:.6f}s "
                                  f"fixed_prefix={tl.path[:boundary + 1]}")

        # 6.3 当前批次接入后，基于“当前全量状态”做闭环冲突检测/重规划
        for _ in range(max_iters):
            global_iter_no += 1

            agv_ids_sorted = sorted(shared_timeline.timelines)
            if not agv_ids_sorted:
                break

            all_paths = [shared_timeline.timelines[a].path for a in agv_ids_sorted]
            agv_speeds = [shared_timeline.timelines[a].speed for a in agv_ids_sorted]

            try:
                conflicts = detector.detect_conflicts(
                    all_paths=all_paths,
                    agv_speeds=agv_speeds,
                    agv_ids=agv_ids_sorted,
                    node_stay_time=node_stay_time,
                    safety_interval=2.0,
                    forbidden_zones=None,
                    rebuild_timeline=False
                )
                resource_conflicts = idle_resource_conflicts(
                    shared_timeline, agv_states, map_data, handled_idle_resources)
                if resource_conflicts:
                    conflicts = list(conflicts) + resource_conflicts
            except Exception as e:
                print(f"[ITER {global_iter_no}] 冲突检测失败: {e}")
                break

            final_conflicts = conflicts

            active_agv_ids = sorted(int(a) for a in agv_states.keys())

            conflict_agv_ids = sorted({
                int(a)
                for c in conflicts
                for a in getattr(c, "agv_ids", [])
            })
            print(f"[ITER {global_iter_no}] 冲突数: {len(conflicts)}")
            print(f"[ITER {global_iter_no}] 当前活动AGV: {active_agv_ids}")
            algorithm_log(f"[ITER {global_iter_no}] 冲突涉及AGV: {conflict_agv_ids}")


            if not conflicts:
                iteration_logs.append({
                    "iter": global_iter_no,
                    "release_time": release_time,
                    "released_task_ids": batch_task_ids,

                    "active_agv_ids": active_agv_ids,
                    "conflict_agv_ids": conflict_agv_ids,
                    "actual_replan_agv_ids": [],

                    "conflict_count": 0,
                    "conflicts": [],
                    "replan_results": []
                })
                break

            states_for_replan = {
                k: AGVState(
                    agv_id=v.agv_id,
                    path=v.path[:],
                    speed=v.speed,
                    original_path=v.original_path[:],
                    task_priority=v.task_priority,
                )
                for k, v in agv_states.items() if len(v.path) > 1
            }

            try:
                replan_results = replanner.replan_all(conflicts, states_for_replan)
            except Exception as e:
                algorithm_log(f"[ITER {global_iter_no}] 重规划失败: {e}", level=40)
                iteration_logs.append({
                    "iter": global_iter_no, "release_time": release_time,
                    "released_task_ids": batch_task_ids, "active_agv_ids": active_agv_ids,
                    "conflict_agv_ids": conflict_agv_ids, "actual_replan_agv_ids": [],
                    "conflict_count": len(conflicts), "conflicts": conflicts[:],
                    "replan_results": [], "failure_reason": str(e),
                })
                break

            final_replan_results = replan_results

            actual_replan_agv_ids = []

            for r in replan_results or []:
                if isinstance(r, dict):
                    agv_id = r.get("agv_id", None)
                else:
                    agv_id = getattr(r, "agv_id", None)

                if agv_id is not None:
                    actual_replan_agv_ids.append(int(agv_id))

            actual_replan_agv_ids = sorted(set(actual_replan_agv_ids))

            algorithm_log(f"[ITER {global_iter_no}] 本轮实际重规划AGV: {actual_replan_agv_ids}")

            iteration_logs.append({
                "iter": global_iter_no,
                "release_time": release_time,
                "released_task_ids": batch_task_ids,

                "active_agv_ids": active_agv_ids,
                "conflict_agv_ids": conflict_agv_ids,
                "actual_replan_agv_ids": actual_replan_agv_ids,

                "conflict_count": len(conflicts),
                "conflicts": conflicts[:],
                "replan_results": replan_results[:] if isinstance(replan_results, list) else replan_results
            })

            if not replan_results:
                algorithm_log(
                    f"[ITER {global_iter_no}] 重规划失败: 无重规划结果，当前批次结束。",
                    level=30,
                )
                break

            try:
                def _get(obj, key, default=None):
                    if isinstance(obj, dict):
                        return obj.get(key, default)
                    return getattr(obj, key, default)

                def _conflict_time(c):
                    try:
                        return round(float(c.time_info.get("conflict_start", 0.0)), 6)
                    except Exception:
                        return None

                # 1) 从本轮 replan_results 中提取“实际处理过的冲突”
                handled_keys = set()

                for rr in replan_results or []:
                    cid = _get(rr, "source_conflict_id", "")
                    ct = _get(rr, "conflict_start", None)

                    if not cid:
                        continue

                    try:
                        ct = round(float(ct), 6) if ct is not None else None
                    except Exception:
                        ct = None

                    handled_keys.add((str(cid), ct))

                # 2) 只保留本轮实际处理的冲突
                handled_conflicts = []

                for c in conflicts:
                    cid = str(getattr(c, "conflict_id", "") or "")
                    ct = _conflict_time(c)

                    if (cid, ct) in handled_keys:
                        handled_conflicts.append(c)

                # 3) 只推进实际处理冲突的 gate
                if handled_conflicts:
                    detector.update_pair_gate_by_replan_results(
                        handled_conflicts,
                        replan_results
                    )

            except Exception as e:
                print(f"[ITER {global_iter_no}] pair gate推进失败: {e}")
                break

            try:
                shared_timeline.apply_replan_results(replan_results, default_node_stay_time=node_stay_time)
                rerouted = {result.agv_id for result in replan_results
                            if getattr(result, 'status', None) == 'success'
                            and getattr(result, 'strategy', None) == 'reroute'}
                handled_idle_resources.difference_update(
                    {key for key in handled_idle_resources if key[0] in rerouted})
                for conflict in conflicts:
                    if conflict.description != 'IDLE_RESOURCE':
                        continue
                    wait = next((result for result in replan_results
                                 if getattr(result, 'source_conflict_id', None) == conflict.conflict_id
                                 and getattr(result, 'status', None) == 'success'
                                 and getattr(result, 'strategy', None) == 'wait'), None)
                    if wait is None:
                        continue
                    handled_idle_resources.add((wait.agv_id, conflict.type, conflict.location,
                                                conflict.time_info['resource_owner']))
                    if conflict.type is not ConflictType.REGION:
                        continue
                    records = map_data['rms_context'].setdefault('deferred_region_waits', [])
                    records[:] = [record for record in records
                                  if (record['agv'], record['region']) != (wait.agv_id, conflict.location)]
                    records.append({'agv': wait.agv_id, 'region': conflict.location,
                                    'node': map_data['node_names'][wait.wait_node],
                                    'end': wait.wait_end_time, 'unknown': True})
                algorithm_log(
                    f"[ITER {global_iter_no}] 重规划成功: AGV={actual_replan_agv_ids}"
                )

            except Exception as e:
                algorithm_log(f"[ITER {global_iter_no}] 时间线应用重规划失败: {e}", level=40)
                break

            for r in replan_results:
                if isinstance(r, dict):
                    agv_id_r = r.get("agv_id", None)
                    new_path = r.get("new_path", None)
                else:
                    agv_id_r = getattr(r, "agv_id", None)
                    new_path = getattr(r, "new_path", None)

                strategy, status, is_success, is_failed = parse_replan_semantics(r)
                if agv_id_r in agv_states and is_success and strategy in ("wait", "reroute") and new_path:
                    agv_states[agv_id_r].path = list(new_path)

    # 7) 回填最终路径
    for agv_id, st in agv_states.items():
        task_id = agv_to_task.get(agv_id)
        if task_id in path_results:
            path_results[task_id]["path"] = st.path[:]

    # 8) 输出模块
    output = OutputModule(map_data, tasks_data, path_results, agv_to_task=agv_to_task)
    output.rms_execution_paths = output.build_rms_execution_paths(shared_timeline)
    output.set_conflicts(final_conflicts)
    output.set_replan_results(final_replan_results)
    if hasattr(output, "set_iteration_logs"):
        output.set_iteration_logs(iteration_logs)

    # 算法侧日志：主动规划请求触发重规划时，把完整重规划过程单独落盘
    # （与实时数据触发的重规划日志分开）。
    if planning_source == "active" and hasattr(output, "render_replan_process_log"):
        active_replan_block = output.render_replan_process_log()
        if active_replan_block:
            replan_active_log(active_replan_block)

    if enable_output:
        output.print_simple_summary()
        if hasattr(output, "print_task_release_schedule"):
            output.print_task_release_schedule()
        output.print_task_info()
        output.print_conflicts_report()
        output.print_replan_report()
        if hasattr(output, "print_agv_scope_by_iteration"):
            output.print_agv_scope_by_iteration()

        if hasattr(output, "print_agv_final_paths_with_iteration_details"):
            output.print_agv_final_paths_with_iteration_details()

    # 9) 动画演示
    if enable_animation:
        anim = AnimationModule(
            map_data=map_data,
            tasks_data=tasks_data,
            path_results=path_results,
            agv_to_task=agv_to_task,
            conflicts=final_conflicts,
            replan_results=final_replan_results,
            iteration_logs=iteration_logs,
            timeline_engine=shared_timeline,
            dt=0.2
        )
        if animation_video_path is None:
            animation_video_path = os.path.join(
                os.path.dirname(__file__), "simulation_outputs", "planning_simulation.mp4"
            )
        anim.show(
            video_path=animation_video_path,
            fps=video_fps,
            display=show_animation,
        )

    # The active-planning algorithm above is unchanged.  Returning its final
    # state provides an explicit, debugger-safe hand-off to realtime execution.
    planning_time_context = map_data.get("rms_context", {}).get("planning_time_context")
    map_data.setdefault("rms_context", {})["task_priority_by_agv_id"] = {
        int(agv_id): int(state.task_priority)
        for agv_id, state in agv_states.items()
    }
    if planning_time_context is not None:
        planning_time_context.record_original_timelines(shared_timeline.timelines, map_data)
    final_ids = sorted(shared_timeline.timelines)
    final_conflicts = list(detector.detect_conflicts(
        all_paths=[shared_timeline.get_agv_path(agv_id) for agv_id in final_ids],
        agv_speeds=[shared_timeline.timelines[agv_id].speed for agv_id in final_ids],
        agv_ids=final_ids,
        node_stay_time=node_stay_time,
        safety_interval=2.0,
        rebuild_timeline=False,
    )) if final_ids else []
    final_conflicts.extend(idle_resource_conflicts(
        shared_timeline, agv_states, map_data, handled_idle_resources))
    return {
        "map_data": map_data,
        "robots_data": robots_data,
        "tasks_data": tasks_data,
        "path_results": path_results,
        "agv_to_task": agv_to_task,
        "agv_states": agv_states,
        "timeline_engine": shared_timeline,
        "iteration_logs": iteration_logs,
        "final_conflicts": final_conflicts,
        "planned_speeds": {
            int(agv_id): float(timeline.speed)
            for agv_id, timeline in shared_timeline.timelines.items()
        },
        "planned_arrival_times": {
            int(agv_id): list(timeline.arrival_times)
            for agv_id, timeline in shared_timeline.timelines.items()
        },
        "task_queues": map_data.get("rms_context", {}).get("nav_task_queue_map", {}),
        "planning_time_context": planning_time_context,
        "input_path": os.path.abspath(rms_request_path) if rms_request_path else None,
    }


def run_planning_internal(internal_planning_input, task_id, original_payload):
    """HTTP-facing in-memory facade for an already validated active request."""
    return main(
        max_iters=100,
        enable_animation=False,
        enable_output=False,
        internal_planning_input=internal_planning_input,
    )


if __name__ == "__main__":
    raise SystemExit("Start the HTTP service with start_path_planner.ps1")
