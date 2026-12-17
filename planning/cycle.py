"""Shared path search -> timeline -> earliest conflict -> replan -> final check."""
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable
from types import ModuleType

from planner_runtime import SolverTiming
from planning.search import AStarPlanner, NoPathError
from planning.timeline import parse_replan_semantics
from planning.conflicts import ConflictDetail, ConflictType
from planning.occupancy import record_resource_waits


@dataclass(frozen=True)
class PlanningMode:
    timeline: type
    detector: type
    replanner: type
    state: type
    output: type
    execution: ModuleType
    terminal: Callable
    log: Callable
    log_replan: Callable


def group_tasks_by_release_time(tasks_data):
    batches = defaultdict(list)
    for task in tasks_data:
        if task.get("id") is None:
            continue
        rt = float(task.get("release_time", 0.0))
        batches[rt].append(task)
    return [(rt, batches[rt]) for rt in sorted(batches.keys())]


def _initial_path(mode, task, execution, planner, passages, map_data):
    from passage_order import initial_route

    # An already committed elevator ride takes precedence over a fresh route.
    ride = (execution['path'][execution['boundary']:]
            if execution and execution.get('committed_ride') else [])
    direct = not task.get('waypoints')
    if (ride and direct and ride[-1] == task['goal']
            and all(planner.is_node_enabled_by_index(n) for n in ride[1:])
            and all(planner.is_edge_enabled(a, b) for a, b in zip(ride, ride[1:]))):
        cost = sum(float(map_data['distance'][a, b]) for a, b in zip(ride, ride[1:]))
        return ride, cost, 0
    if direct and task['start'] == task['goal']:
        # Stationary robots still occupy their own locks. Check the declared
        # station permission separately from those temporary lock overrides.
        rules = map_data.get('station_rules')
        if rules and task['goal'] in rules.disabled:
            raise NoPathError("目标站点已禁用")
        return [task['start']], 0., 0
    return initial_route(passages, map_data, task, planner, mode.execution.find_path_avoiding_idle_regions)


def _bind_prefix(execution, prefix, path, continuing=False):
    """Attach issued motion once. Keep a split timer editable at its own visit."""
    path = list(prefix[:-1]) + list(path)
    boundary = execution['boundary']
    moves = {i: v for i, v in execution['moves'].items() if i < boundary}
    waits, slots = dict(execution['fixed_waits']), dict(execution['fixed_slots'])
    if continuing and path == execution['path'] and boundary in execution['waits']:
        waits[boundary] = execution['waits'][boundary]
        slots[boundary] = execution['slots'][boundary]
    return dict(execution, path=path, moves=moves, waits=waits, slots=slots)


def _siding_options(replanner, states, cycle):
    """Yield an unissued retreat along the passing car's exit to a free bay."""
    from passage_order import turnout_approaches
    yield from ((follower, owner, [side]) for follower, owner, _, _, side
                in turnout_approaches(replanner, states, cycle))
    engine = replanner.timeline_engine
    md = engine.map_data
    ctx, names = md['rms_context'], md['node_names']
    # The junction may already hold the next car. Let it take its
    # pending siding first, then use the cleared part of that approach.
    for k, owner in enumerate(cycle):
        passing = engine.timelines[cycle[k-1]].path
        if (len(passing) < 3 or owner not in states or not replanner._can_actively_yield(owner)
                or passing[1] != states[owner].path[0]):
            continue
        gate, junction = passing[1:3]
        robot = ctx['locked_stations'].get(names[junction])
        follower = ctx['agv_id_by_robot_name'].get(robot)
        if follower in cycle or follower not in states or not replanner._can_actively_yield(follower):
            continue
        # A release rebuilds the exit queue from scratch. Recover only
        # the offered bay from the real queue, never its obsolete timers.
        profile = replanner.task_specs[follower].get('rms_execution_profile')
        pending = profile['path'] if profile and not profile['boundary'] else []
        if len(pending) < 3 or pending[0] != junction or states[follower].path[0] != junction:
            continue
        side = pending[1]
        if (side in passing or names[side] in ctx['locked_stations']
                or any(n in replanner.forbidden_nodes or replanner.node_to_control_region.get(n)
                       or (replanner.station_rules and n in replanner.station_rules.no_yield)
                       for n in (junction, side))):
            continue
        if all(replanner._edge_enabled(a, b) and any(node == b for node, _ in replanner._get_action_neighbors(a))
               for a, b in ((gate, junction), (junction, side), (side, junction), (junction, gate))):
            yield follower, owner, [junction, side]


def _open_siding(replanner, states, infos, passages, dwell, path_results, agv_to_task):
    """Try a free return siding before re-timing a circular queue on retry."""
    from passage_order import station_deadlock
    engine = replanner.timeline_engine
    deadlock = station_deadlock(engine, ConflictDetail, ConflictType)
    if not deadlock:
        return
    md = engine.map_data
    robots = md['rms_context']['robot_name_by_agv_id']
    by_id = {item['id']: item for item in infos}
    for follower, owner, approach in _siding_options(replanner, states, deadlock.agv_ids):
        route = states[owner].path
        if any(n in route for n in approach):
            continue
        detour = [route[0], *approach, *approach[-2::-1], *route]
        queue = states[follower].path
        if len(approach) > 1 and queue[1:2] != approach[-1:]:
            queue = [queue[0], approach[-1], *queue]
        if replanner.station_rules and not all(replanner.station_rules.permits(p) for p in (queue, detour)):
            continue
        pair = (owner, follower)
        profiles = engine.rms_execution_profiles
        if any(a not in profiles or profiles[a]['boundary'] or profiles[a].get('committed_ride')
               or passages.executing(robots[a], profiles[a], md['node_names']) for a in pair):
            continue
        # The follower can no longer take its old slot in the siding.
        # Both paths start at an unissued boundary. Keep all issued timers.
        for aid, path in ((owner, detour), (follower, queue)):
            states[aid].path = path
            states[aid].original_path = path[:]
            by_id[aid].update(path=path, rms_execution_profile=_bind_prefix(profiles[aid], [], path))
            path_results[agv_to_task[aid]].update(initial_path=path[:], path=path)
        engine.build_initial(infos, node_stay_time=dwell)
        return


def solve(
        mode: PlanningMode,
        max_iters: int = 8,
        enable_output: bool = True,
        internal_planning_input=None,
        node_stay_time=0.0,
        planning_source="active",
        fixed_agv_infos=None,
        *,
        active_scope=None,
):
    algorithm_log = mode.log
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

    # One request is one fleet. The release time still belongs to each task.
    ordered_tasks = [task for _, tasks in group_tasks_by_release_time(tasks_data) for task in tasks]
    if not ordered_tasks:
        timing.mark("no_tasks")
        print("[INFO] 无可用任务，结束。")
        return
    timing.part("prepare_input")
    # 4) 初始化模块
    from passage_order import record, station_deadlock, obsolete_waits, live
    from planning import waits
    context = map_data.get('rms_context', {})
    passages = mode.execution.passage_session.snapshot(context)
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
    mode.execution.apply_parked_locks(map_data, (
        task.get('rms_robot_name') for task in tasks_data
        if any(node != task['start'] for node in [*task.get('waypoints', []), task['goal']])
    ), stationary_locks=stationary_locks)
    timing.start_profile("parked_locks")
    planner = AStarPlanner(map_data)
    shared_timeline = mode.timeline(map_data)
    detector = mode.detector(
        map_data,
        occupy_ahead=shared_timeline.occupy_ahead,
        timeline_engine=shared_timeline,
        enable_pair_gate=True,
    )
    region_index = detector.export_region_index() if hasattr(detector, "export_region_index") else {}

    replanner = mode.replanner(
        map_data,
        safety_interval=2.0,
        node_stay_time=node_stay_time,
        timeline_engine=shared_timeline,
        region_index=region_index,
    )
    detector.stage_timing = replanner.stage_timing = timing
    replanner.task_specs = {}
    replanner.stops = passages.stops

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
    handled_idle_resources = {}

    mutable_queues = set()
    released = set()
    if planning_source == 'active' and context:
        from planning.scope import released_holds
        released = released_holds(internal_planning_input)
    if context.get('reuse_routes'):
        from planning.scope import must_plan
        selected = set(active_scope) if active_scope is not None else {task['rms_robot_name'] for task in tasks_data}
        mutable_queues = selected - must_plan(internal_planning_input)

    batch_task_ids = [task['id'] for task in ordered_tasks]
    batch_agv_infos = []
    for task in ordered_tasks:
        task_id = task.get("id")
        agv_id = task_to_robot.get(task_id)
        task_release_time = float(task.get("release_time", 0.0))
        algorithm_log(f"[{planning_source.upper()} START] robot={task.get('rms_robot_name', agv_id)} start={task.get('start')} release_time={task_release_time:.6f}s")

        if agv_id is None:
            print(f"[WARN] Task {task_id} 未绑定AGV，跳过")
            continue

        robot = robot_info_map.get(agv_id, {})
        replanner.task_specs[agv_id] = task
        speed = float(robot.get("speed", 1.0))

        execution = task.get('rms_execution_profile')
        robot_name = task.get("rms_robot_name", agv_id)
        fixed = active_scope is not None and robot_name not in active_scope
        if fixed or robot_name in mutable_queues:
            # Keep every unselected route and wait visible as a reservation,
            # without exposing the robot as a replanning variable.
            if not execution or not execution['path']:
                raise ValueError(f'{robot_name} has no fixed route')
            path, cost, explored = list(execution['path']), 0., 0
        else:
            timing.start_profile("prepare_tasks")
            try:
                path, cost, explored = _initial_path(mode, task, execution, planner, passages, map_data)
            except NoPathError as exc:
                timing.mark("initial_route_failed", f"agv={agv_id}")
                names = map_data['node_names']
                start, goal = names[task['start']], names[task['goal']]
                raise NoPathError(f"机器人 {robot_name} 从 {start} 到 {goal} 不可达：{exc}") from exc
            finally:
                timing.finish_profile("initial_route", robot_name)
            if execution is not None:
                prefix = context['active_execution_prefixes'].get(agv_id, [])
                # A queued continuation is distinct from the immutable timer already
                # delivered. Release-triggered replans must be free to cut the tail.
                running = context.get('running_task_map', {}).get(robot_name, ())
                stop = passages.stops.get(robot_name)
                continuing = (planning_source == 'active' and running
                              and running[-1]['startPoint'] == running[-1]['endPoint']
                              and not running[-1].get('completed')
                              and robot_name not in released and not (stop and stop.constraints))
                execution = _bind_prefix(execution, prefix, path, continuing)
                path = execution['path']
                shared_timeline.rms_execution_profiles[agv_id] = execution

        if not fixed:
            agv_states[agv_id] = mode.state(
                agv_id=agv_id, path=path, speed=speed, original_path=path[:],
                task_priority=task.get('priority', 1))
        agv_to_task[agv_id] = task_id
        path_results[task_id] = dict(initial_path=path[:], path=path, cost=cost, explored=explored)
        batch_agv_infos.append(dict(
            id=agv_id, path=path, speed=speed, release_time=task_release_time,
            rms_execution_profile=execution, rms_replan_start_index=execution['boundary'] if execution else 0))
        timing.part("bind_execution_prefix")

    if batch_agv_infos:
        all_agv_infos = [*(fixed_agv_infos or ()), *batch_agv_infos]
        shared_timeline.build_initial(all_agv_infos, node_stay_time=node_stay_time, preserve_ledgers=True)
        if context.get('reuse_routes'):
            _open_siding(replanner, agv_states, all_agv_infos, passages, node_stay_time, path_results, agv_to_task)
        timing.start_profile("initial_timeline")
        passages.prepare(replanner, agv_states, all_agv_infos, shared_timeline.rms_replan_start_indices,
                         node_stay_time, mode.terminal, mode.execution.UNKNOWN_REGION_RENEWAL_WAIT)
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

    timing.mark("initial_paths_ready")
    global_iter_no = 0
    agv_ids_sorted = sorted(shared_timeline.timelines)
    active_agv_ids = sorted(agv_states)
    for global_iter_no in range(1, max_iters + 1):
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
            resource_conflicts = mode.execution.idle_resource_conflicts(
                shared_timeline, agv_states, map_data, handled_idle_resources)
            deadlock = station_deadlock(shared_timeline, ConflictDetail, ConflictType)
            if deadlock:
                conflicts = [deadlock, *conflicts]
            if resource_conflicts:
                conflicts = list(conflicts) + resource_conflicts
        except Exception:
            timing.mark("detect_failed", f"iter={global_iter_no}")
            raise

        timing.part("idle_resource_check")
        timing.mark("detect_done", f"iter={global_iter_no} conflicts={len(conflicts)}")
        deferred = None if conflicts else detector.earliest_remaining()
        if deferred is not None:
            conflicts = [deferred]
        final_conflicts = conflicts

        conflict_agv_ids = sorted({
            int(a)
            for c in conflicts
            for a in getattr(c, "agv_ids", [])
        })
        print(f"[ITER {global_iter_no}] 冲突数: {len(conflicts)}")
        print(f"[ITER {global_iter_no}] 当前活动AGV: {active_agv_ids}")
        algorithm_log(f"[ITER {global_iter_no}] 冲突涉及AGV: {conflict_agv_ids}")

        row = dict(iter=global_iter_no, release_time=0., released_task_ids=batch_task_ids,
                   active_agv_ids=active_agv_ids, conflict_agv_ids=conflict_agv_ids,
                   actual_replan_agv_ids=[], conflict_count=len(conflicts), conflicts=conflicts[:],
                   replan_results=[])
        iteration_logs.append(row)
        if not conflicts:
            break

        states_for_replan = {
            k: mode.state(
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
            if deferred:
                replan_results = replanner.separate_reservations(deferred, states_for_replan)
            else:
                replan_results = replanner.replan_all(conflicts, states_for_replan)
        except Exception as e:
            timing.mark("replan_failed", f"iter={global_iter_no}")
            algorithm_log(f"[ITER {global_iter_no}] 重规划失败: {e}", level=40)
            row['failure_reason'] = str(e)
            break

        timing.part("resolve_conflict")
        timing.mark("replan_done", f"iter={global_iter_no}")
        final_replan_results = replan_results
        actual_replan_agv_ids = sorted({r.agv_id for r in replan_results or () if r.agv_id is not None})
        row.update(actual_replan_agv_ids=actual_replan_agv_ids, replan_results=list(replan_results or ()))
        algorithm_log(f"[ITER {global_iter_no}] 本轮实际重规划AGV: {actual_replan_agv_ids}")
        if not replan_results:
            algorithm_log(
                f"[ITER {global_iter_no}] 重规划失败: 无重规划结果，当前批次结束。",
                level=30,
            )
            break

        timing.part("record_strategy")
        try:
            detector.update_pair_gate_by_replan_results(conflicts, replan_results)
        except Exception:
            timing.mark("pair_gate_failed", f"iter={global_iter_no}")
            raise

        try:
            timing.part("advance_pair_gate")
            shared_timeline.apply_replan_results(replan_results, default_node_stay_time=node_stay_time)
            record(replanner, replan_results)
            timing.part("apply_timeline")
            record_resource_waits(map_data, handled_idle_resources, conflicts, replan_results)
            algorithm_log(
                f"[ITER {global_iter_no}] 重规划成功: AGV={actual_replan_agv_ids}"
            )

        except Exception:
            timing.mark("timeline_failed", f"iter={global_iter_no}")
            raise

        for r in replan_results:
            strategy, _, success, _ = parse_replan_semantics(r)
            if success and r.agv_id in agv_states and strategy in ('wait', 'reroute') and r.new_path:
                agv_states[r.agv_id].path = list(r.new_path)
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
        conflicts.extend(mode.execution.idle_resource_conflicts(timeline, agv_states, map_data, handled))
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
        if candidate is None or remaining_conflicts(mode.detector(map_data, candidate.occupy_ahead, candidate, enable_pair_gate=False)):
            continue
        shared_timeline = replanner.timeline_engine = candidate
        final_conflicts = []
        departures = {agv: candidate.timelines[agv].leave_times[idx] for agv, (idx, _, _) in cuts.items()}
        algorithm_log(f"[ITER {iteration_logs[index]['iter']}] 缩短避让前互等，全车复检通过，AGV 离开时刻 {departures}")

    if planning_source == 'realtime' and not final_conflicts:
        for cuts in obsolete_waits(replanner, iteration_logs):
            candidate = shared_timeline.without_wait_intervals(cuts)
            if candidate and not remaining_conflicts(mode.detector(map_data, candidate.occupy_ahead, candidate, enable_pair_gate=False)):
                shared_timeline = replanner.timeline_engine = candidate
    timing.part("mutual_wait_review")

    alternatives = []
    if not final_conflicts and node_stay_time == 0:
        from planning.alternatives import improve

        def verify_alternative(candidate, changed, move=None):
            retained = {k: v for k, v in handled_idle_resources.items() if k[0] != changed}
            if move:
                old, new = move
                retained.update({k: (new, seconds) for k, (node, seconds) in handled_idle_resources.items()
                                 if k[0] == changed and node == old})
            return remaining_conflicts(
                mode.detector(map_data, candidate.occupy_ahead, candidate, enable_pair_gate=False), retained)

        shared_timeline, alternatives = improve(
            shared_timeline, planner, replanner, agv_states, verify_alternative, passages)
        for item in alternatives:
            algorithm_log(f"[WAIT REVIEW] {item}")
        timing.part("compare_wait_routes")
    # 7) 回填最终路径
    for agv_id, st in agv_states.items():
        task_id = agv_to_task.get(agv_id)
        if task_id in path_results:
            path_results[task_id]["path"] = st.path[:]

    timing.part("commit_paths")
    # A replacement timeline already passed the full check without the old pair gates.
    timing.mark("final_check_start")
    if shared_timeline is detector.timeline_engine:
        detector.enable_pair_gate = False
        final_conflicts = remaining_conflicts(detector, handled_idle_resources)
    timing.mark("final_check_done", f"iterations={global_iter_no} conflicts={len(final_conflicts)}")
    if timing.phase == "preview" and planning_source == "active":
        # The scope pass has finished all fleet checks. It must not prepare a
        # callback, persist an execution baseline or alter the passage session.
        return {"timeline_engine": shared_timeline, "final_conflicts": final_conflicts,
                "reused_routes": sorted(mutable_queues)}

    # 8) 输出模块
    output = mode.output(map_data, tasks_data, path_results, agv_to_task=agv_to_task)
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
            mode.log_replan(active_replan_block)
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

    planning_time_context = map_data.get("rms_context", {}).get("planning_time_context")
    map_data.setdefault("rms_context", {})["task_priority_by_agv_id"] = {
        task_to_robot[task['id']]: int(task.get('priority', 1))
        for task in tasks_data if task['id'] in task_to_robot
    }
    if planning_time_context is not None:
        planning_time_context.record_original_timelines(shared_timeline.timelines, map_data)
    timing.part("record_execution_baseline")
    shared_timeline.wait_log = algorithm_log
    shared_timeline.wait_constraints = waits.constraints(shared_timeline, iteration_logs, live(shared_timeline))
    result = {
        "map_data": map_data,
        "robots_data": robots_data,
        "tasks_data": tasks_data,
        "path_results": path_results,
        "agv_to_task": agv_to_task,
        "agv_states": agv_states,
        "timeline_engine": shared_timeline,
        "iteration_logs": iteration_logs,
        "wait_alternatives": alternatives,
        "final_conflicts": final_conflicts,
        "reused_routes": sorted(mutable_queues),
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
