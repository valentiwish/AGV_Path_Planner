"""Both communication modes share one planning loop and retain their own execution rules."""
from collections import defaultdict


def group_tasks_by_release_time(tasks_data):
    batches = defaultdict(list)
    for task in tasks_data:
        if task.get("id") is None:
            continue
        rt = float(task.get("release_time", 0.0))
        batches[rt].append(task)
    return [(rt, batches[rt]) for rt in sorted(batches.keys())]


def plan_routes(mode, max_iters, enable_output, internal_planning_input,
                node_stay_time, planning_source, fixed_agv_infos):
    SolverTiming = mode.SolverTiming
    algorithm_log = mode.algorithm_log
    AStarPlanner = mode.AStarPlanner
    NoPathError = mode.NoPathError
    ConflictType = mode.ConflictType
    ConflictDetector = mode.ConflictDetector
    ConflictDetail = mode.ConflictDetail
    AGVReplanner = mode.AGVReplanner
    AGVState = mode.AGVState
    TimelineEngine = mode.TimelineEngine
    parse_replan_semantics = mode.parse_replan_semantics
    OutputModule = mode.OutputModule
    replan_active_log = mode.replan_active_log

    timing = SolverTiming(algorithm_log, planning_source)
    timing.mark("solver_start")
    # 1) 输入
    if internal_planning_input is None:
        raise ValueError("Validated planning input is required; start the HTTP service with start_path_planner.ps1")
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
        timing.mark("no_tasks")
        print("[INFO] 无可用任务，结束。")
        return
    all_release_tasks = []
    for _, batch in task_batches:
        all_release_tasks.extend(batch)
    task_batches = [(0.0, all_release_tasks)]

    idle_resource_conflicts = mode.execution.idle_resource_conflicts

    timing.part("prepare_input")
    # 4) 初始化模块
    apply_parked_locks = mode.execution.apply_parked_locks
    passage_session = mode.execution.passage_session
    from passage_order import initial_route
    from passage_order import record, station_deadlock, obsolete_waits
    context = map_data.get('rms_context', {})
    passages = passage_session.snapshot(context)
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
    timing.start_profile("parked_locks")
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
    detector.stage_timing = replanner.stage_timing = timing
    replanner.task_specs = {}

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

    timing.finish_profile("init_modules")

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
            replanner.task_specs[agv_id] = task
            speed = float(robot.get("speed", 1.0))

            execution = task.get('rms_execution_profile')
            robot_name = task.get("rms_robot_name", agv_id)
            timing.start_profile("prepare_tasks")
            ride_tail = (execution['path'][execution['boundary']:]
                         if execution and execution.get('committed_ride') else [])
            try:
                if (ride_tail and not task.get('waypoints') and ride_tail[-1] == task['goal']
                        and all(planner.is_node_enabled_by_index(n) for n in ride_tail[1:])
                        and all(planner.is_edge_enabled(a,b) for a,b in zip(ride_tail,ride_tail[1:]))):
                    path = ride_tail
                    cost = sum(float(map_data['distance'][a,b]) for a,b in zip(path,path[1:]))
                    explored = 0
                elif task['start'] == task['goal'] and not task.get('waypoints'):
                    path, cost, explored = [task['start']], 0.0, 0
                else:
                    find_path_avoiding_idle_regions = mode.execution.find_path_avoiding_idle_regions
                    path, cost, explored = initial_route(passages, map_data, task, planner, find_path_avoiding_idle_regions)
            except NoPathError as exc:
                timing.finish_profile("initial_route", robot_name)
                timing.mark("initial_route_failed", f"agv={agv_id}")
                names = map_data.get('node_names', [])
                start_name = names[task['start']] if 0 <= task['start'] < len(names) else task['start']
                goal_name = names[task['goal']] if 0 <= task['goal'] < len(names) else task['goal']
                raise NoPathError(
                    f"机器人 {task.get('rms_robot_name', agv_id)} 从 "
                    f"{start_name} 到 {goal_name} 不可达：{exc}"
                ) from exc
            except Exception as e:
                timing.finish_profile("initial_route", robot_name)
                print(f"[WARN] AGV {agv_id} 任务 {task_id} 规划失败: {e}")
                continue

            timing.finish_profile("initial_route", robot_name)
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

            timing.part("bind_execution_prefix")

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
            timing.start_profile("initial_timeline")
            plan_terminal_passage = mode.terminal.plan_terminal_passage
            passages.prepare(replanner, agv_states, all_agv_infos, shared_timeline.rms_replan_start_indices,
                             node_stay_time, plan_terminal_passage)
            timing.finish_profile("terminal_passage")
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
        timing.mark("initial_paths_ready")
        for _ in range(max_iters):
            global_iter_no += 1

            agv_ids_sorted = sorted(shared_timeline.timelines)
            if not agv_ids_sorted:
                break

            all_paths = [shared_timeline.timelines[a].path for a in agv_ids_sorted]
            agv_speeds = [shared_timeline.timelines[a].speed for a in agv_ids_sorted]

            try:
                timing.part("prepare_detection")
                conflicts = detector.detect_conflicts(
                    all_paths=all_paths,
                    agv_speeds=agv_speeds,
                    agv_ids=agv_ids_sorted,
                    node_stay_time=node_stay_time,
                    safety_interval=2.0,
                    forbidden_zones=None,
                    rebuild_timeline=False
                )
                timing.part("path_conflicts")
                resource_conflicts = idle_resource_conflicts(
                    shared_timeline, agv_states, map_data, handled_idle_resources)
                deadlock = station_deadlock(shared_timeline, ConflictDetail, ConflictType)
                if deadlock:
                    conflicts = [deadlock, *conflicts]
                if resource_conflicts:
                    conflicts = list(conflicts) + resource_conflicts
            except Exception as e:
                timing.mark("detect_failed", f"iter={global_iter_no}")
                print(f"[ITER {global_iter_no}] 冲突检测失败: {e}")
                break

            timing.part("idle_resource_check")
            timing.mark("detect_done", f"iter={global_iter_no} conflicts={len(conflicts)}")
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
                timing.part("prepare_replan")
                replan_results = replanner.replan_all(conflicts, states_for_replan)
            except Exception as e:
                timing.mark("replan_failed", f"iter={global_iter_no}")
                algorithm_log(f"[ITER {global_iter_no}] 重规划失败: {e}", level=40)
                iteration_logs.append({
                    "iter": global_iter_no, "release_time": release_time,
                    "released_task_ids": batch_task_ids, "active_agv_ids": active_agv_ids,
                    "conflict_agv_ids": conflict_agv_ids, "actual_replan_agv_ids": [],
                    "conflict_count": len(conflicts), "conflicts": conflicts[:],
                    "replan_results": [], "failure_reason": str(e),
                })
                break

            timing.part("resolve_conflict")
            timing.mark("replan_done", f"iter={global_iter_no}")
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

            timing.part("record_strategy")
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
                timing.mark("pair_gate_failed", f"iter={global_iter_no}")
                print(f"[ITER {global_iter_no}] pair gate推进失败: {e}")
                break

            try:
                timing.part("advance_pair_gate")
                shared_timeline.apply_replan_results(replan_results, default_node_stay_time=node_stay_time)
                record(replanner, replan_results)
                timing.part("apply_timeline")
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
                timing.mark("timeline_failed", f"iter={global_iter_no}")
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

            timing.part("sync_robot_state")
            timing.mark("timeline_applied", f"iter={global_iter_no}")

    def remaining_conflicts(checker, handled=()):
        checker.stage_timing = timing
        timeline = checker.timeline_engine
        ids = sorted(timeline.timelines)
        conflicts = list(checker.detect_conflicts(
            all_paths=[timeline.get_agv_path(agv) for agv in ids],
            agv_speeds=[timeline.timelines[agv].speed for agv in ids], agv_ids=ids,
            node_stay_time=node_stay_time, safety_interval=replanner.safety_interval,
            rebuild_timeline=False)) if ids else []
        conflicts.extend(idle_resource_conflicts(timeline, agv_states, map_data, handled))
        deadlock = station_deadlock(timeline, ConflictDetail, ConflictType)
        if deadlock:
            conflicts.append(deadlock)
        return conflicts

    # Finalize only successful oscillation escapes. Earlier encounters can shift later ones.
    for index in reversed(range(len(iteration_logs))):
        cuts = replanner.mutual_wait_cuts(iteration_logs, index)
        if not cuts:
            continue
        candidate = shared_timeline.without_wait_intervals(cuts)
        if candidate is None or remaining_conflicts(mode._review_detector(map_data, candidate)):
            continue
        shared_timeline = replanner.timeline_engine = candidate
        final_conflicts = []
        departures = {agv: candidate.timelines[agv].leave_times[idx] for agv, (idx, _, _) in cuts.items()}
        algorithm_log(f"[ITER {iteration_logs[index]['iter']}] 缩短避让前互等，全车复检通过，AGV 离开时刻 {departures}")

    if planning_source == 'realtime' and not final_conflicts:
        for cuts in obsolete_waits(replanner, iteration_logs):
            candidate = shared_timeline.without_wait_intervals(cuts)
            if candidate and not remaining_conflicts(mode._review_detector(map_data, candidate)):
                shared_timeline = replanner.timeline_engine = candidate
    timing.part("mutual_wait_review")
    # 7) 回填最终路径
    for agv_id, st in agv_states.items():
        task_id = agv_to_task.get(agv_id)
        if task_id in path_results:
            path_results[task_id]["path"] = st.path[:]

    timing.part("commit_paths")
    # 8) 输出模块
    output = OutputModule(map_data, tasks_data, path_results, agv_to_task=agv_to_task)
    output.rms_execution_paths = output.build_rms_execution_paths(shared_timeline)
    output.set_conflicts(final_conflicts)
    output.set_replan_results(final_replan_results)
    if hasattr(output, "set_iteration_logs"):
        output.set_iteration_logs(iteration_logs)

    timing.part("build_output")
    # 算法侧日志：主动规划请求触发重规划时，把完整重规划过程单独落盘
    # （与实时数据触发的重规划日志分开）。
    if planning_source == "active" and timing.phase != "preview" and hasattr(output, "render_replan_process_log"):
        timing.mark("report_start")
        active_replan_block = output.render_replan_process_log()
        timing.mark("report_rendered")
        if active_replan_block:
            replan_active_log(active_replan_block)
        timing.mark("report_done")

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

    # The active-planning algorithm above is unchanged.  Returning its final
    # state provides an explicit, debugger-safe hand-off to realtime execution.
    planning_time_context = map_data.get("rms_context", {}).get("planning_time_context")
    map_data.setdefault("rms_context", {})["task_priority_by_agv_id"] = {
        int(agv_id): int(state.task_priority)
        for agv_id, state in agv_states.items()
    }
    if planning_time_context is not None:
        planning_time_context.record_original_timelines(shared_timeline.timelines, map_data)
    timing.part("record_execution_baseline")
    # A replacement timeline already passed the full check without the old pair gates.
    timing.mark("final_check_start")
    if shared_timeline is detector.timeline_engine:
        final_conflicts = remaining_conflicts(detector, handled_idle_resources)
    timing.mark("final_check_done", f"iterations={global_iter_no} conflicts={len(final_conflicts)}")
    result = {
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
    }
    timing.mark("result_ready")
    return result
