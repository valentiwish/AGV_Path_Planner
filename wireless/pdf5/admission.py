"""Active preparation is transport-side. Freeze only requested vehicles selected for this batch."""
from collections import Counter
from copy import deepcopy
import json
from rds_planner import prepare_dispatch
from rds_planner.contract import require
from rds_planner.shared_goal import stage_resources, stage_passages, stage_starts, stage_blocked
from rds_planner.guarded import tail
from rds_planner.model import same_steps, unpack


def observe_passages(data, holds):
    # Only a confirmed visit followed by a departure can clear a passage.
    for item in holds.values():
        gate = item.get("passage")
        if not gate:
            continue
        owner = item["owner"]
        if data["lockedStations"].get(gate) != owner:
            continue
        # A look-ahead lock alone is not evidence of a crossing.
        pkg = (data["taskStatusMap"].get(owner) or {}).get("task_status_package") or {}
        flags = {r["task_id"]: r["status"] for r in pkg.get("task_status_list") or []}
        if (pkg.get("target_name") == gate and pkg.get("percentage") == 1
                and 4 in flags.values()):
            item["visitedGate"] = True
        for step in data["runningTaskMap"].get(owner, []):
            if (step["startPoint"] == gate == pkg.get("source_name")
                    and step["endPoint"] == pkg.get("target_name") != gate
                    and flags.get(step["taskId"]) == 2 and (pkg.get("percentage") or 0) > 0):
                item["visitedGate"] = True


def due_handoff(data, ids, known):
    """Recognize an active request for the unissued last leg of a held mission."""
    locks = data["lockedStations"]
    cars = {a["robotName"]: a for a in data["agents"]}
    due = []
    for n in ids:
        item = known.get(n)
        if not item or data["runningTaskMap"].get(n) or data["robotForElevatorFSMMap"].get(n):
            continue
        bay, goal = item["node"], item["goal"]
        if item.get("passage"):
            gate, owner = item["passage"], item["owner"]
            remaining = (data["runningTaskMap"].get(owner, []) +
                         data["navTaskQueueMap"].get(owner, []))
            if (not item.get("visitedGate") or gate in locks or owner not in cars
                    or cars[owner]["endPoint"] == gate or cars[owner]["startPoint"] == gate
                    or any(step["endPoint"] in (goal, gate) for step in remaining)):
                continue
        allowed = (None, n) if item.get("startWait") else (n,)
        if (cars[n]["startPoint"] != bay or locks.get(bay) not in allowed or cars[n]["endPoint"] != goal
                or goal in locks or goal in data["forbiddenArea"]["forbiddenPoints"]
                or not tail(item) or not same_steps(tuple(map(unpack, data["navTaskQueueMap"].get(n, []))),
                                                    tail(item))):
            continue
        if any(m != n and (a["endPoint"] == goal or not data["navTaskQueueMap"].get(m)
                           and a["startPoint"] != a["endPoint"]) for m, a in cars.items()):
            continue
        due.append(n)
    # There is no per-robot release token on the wire. Never guess between
    # multiple candidates, or release a hold on a passive timer alone.
    return due[0] if len(due) == 1 else None


def _active_stops(data, agent, seq, confirmed, memory, *, ongoing):
    """Only advance a repeated waybill along its confirmed route suffix."""
    n = agent["robotName"]
    queue = data["navTaskQueueMap"].get(n, [])
    if not seq:
        return seq
    identity = (agent["groupName"], agent["endPoint"], tuple(seq))
    if n not in memory or not matches(data, {n: memory[n]}):
        # A passive replacement or restart can invalidate the cached suffix.
        # For an existing two-stop leg the wire still carries its old origin.
        # Never discard a visit still present in NAV, or truncate a new job.
        if (len(seq) == 2 and seq[1] == agent["endPoint"] and seq[0] != seq[1]
                and queue and queue[0]["startPoint"] == agent["startPoint"]
                and queue[-1]["endPoint"] == seq[1] and seq[0] != agent["startPoint"]
                and all(step["endPoint"] != seq[0] for step in queue)
                and all(x["endPoint"] == y["startPoint"] for x, y in zip(queue, queue[1:]))
                and (confirmed.get(n) == identity or
                     (ongoing and n not in confirmed and (data["runningTaskMap"].get(n)
                      or data["lockedStations"].get(agent["startPoint"]) == n)))):
            return [seq[1]]
        return seq
    path, goals, _ = memory[n]
    if not queue:
        # An idle vehicle can be starting a new trip with the same stops.
        running = data["runningTaskMap"].get(n, [])
        if not running or not same_steps(path[-1:], (unpack(running[-1]),)):
            return seq
    if confirmed.get(n) != identity:
        return seq
    for _, end, _ in path[:len(path)-len(queue)]:
        if goals and end == goals[0] and (len(goals) > 1 or not queue):
            goals = goals[1:]
    return _with_origin(agent, list(goals), agent["startPoint"])


def prepare(data, ids, external, known, confirmed, memory):
    require(ids, "主动请求名单为空")
    agents = {a["robotName"]: a for a in data["agents"]}
    fixed = external | {n for n, state in data["robotForElevatorFSMMap"].items() if state}
    # A newly assigned goal supersedes only that robot's previous hold.
    holds = {n: item for n, item in known.items()
             if n in agents and agents[n]["endPoint"] == item["goal"]}
    # The RDS mission can extend beyond the frozen navigation endpoint.
    # Only the ordered portion up to the last occurrence of that endpoint
    # belongs to this request. The original waybill stays with RDS.
    sources = {}
    for n, meta in data["robotRunDTOListMap"].items():
        goal = agents[n]["endPoint"]
        seq = [v for v in meta["stationList"] if v]
        ongoing = bool(seq and seq[-1] != goal and goal in seq)
        if goal in seq:
            seq = seq[:len(seq)-seq[::-1].index(goal)]
        sources[n] = (agents[n]["groupName"], goal, tuple(seq))
        if n not in fixed and n not in known:
            seq = _active_stops(data, agents[n], seq, confirmed, memory, ongoing=ongoing)
        meta["stationList"] = seq
    goals = [a["endPoint"] for a in data["agents"]]
    changes = {}
    if len(set(goals)) != len(goals) or any(n in ids for n in holds):
        # Do not manufacture dispatch metadata for unrelated, read-only vehicles.
        requested = set(ids)
        active = dict(data, agents=[a for a in data["agents"] if a["robotName"] in requested])
        for field in ("navTaskQueueMap", "runningTaskMap"):
            active[field] = {n: q for n, q in data[field].items() if n in requested}
        if len({agents[n]["endPoint"] for n in ids}) != len(ids) or holds:
            prepared, detail = prepare_dispatch({"data": active}, known=holds, fixed=fixed)
            changes.update(detail["waiting"])
            data = dict(data, robotRunDTOListMap=prepared["data"]["robotRunDTOListMap"])
    if fixed or data["controlAreas"] or set(data["lockedStations"].values()) - set(ids):
        changes.update(stage_resources(data, {**holds, **changes}, fixed))
    require(set(changes) <= set(ids) - fixed, "不能改写固定车辆")
    return data, holds, changes, sources


def live_stages(data, fixed, known, raw_meta):
    # Later waybill stops are hints for candidate selection, never a release.
    departures = {}
    for a in data["agents"]:
        n, goal = a["robotName"], a["endPoint"]
        meta = raw_meta.get(n)
        if not isinstance(meta, dict):
            continue
        stops = meta.get("stationList")
        if (isinstance(stops, list) and stops.count(goal) == 1 and stops[-1] != goal):
            next_stop = stops[stops.index(goal) + 1]
            if isinstance(next_stop, str) and next_stop:
                departures[n] = next_stop
    changes = stage_starts(data, known, fixed)
    changes.update(stage_passages(data, {**known, **changes}, fixed, departures))
    changes.update(stage_blocked(data, {**known, **changes}, fixed, departures))
    return changes, departures


def forbidden_key(area):
    return (frozenset(area["forbiddenPoints"]),
            frozenset((e["startPoint"], e["endPoint"]) for e in area["forbiddenPaths"]))


def _row_key(row):
    # Keep all fields. Each collection chooses its own multiplicity rules.
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _path_key(edge):
    # Match Python's numeric equality even when reordered rows need hashing.
    # Never round fractional lengths or convert large integers to floats.
    length = edge["curveLength"]
    if isinstance(length, float) and length.is_integer():
        edge = dict(edge, curveLength=int(length))
    return _row_key(edge)


def _area_key(area):
    owner = area["robotId"]
    if area["occupiedStatus"] == 0 and owner is None:
        owner = ""
    return _row_key(dict(area, robotId=owner, areaInfo=json.loads(area["areaInfo"]),
                         areaContainPoints=sorted(json.loads(area["areaContainPoints"]))))


def same_map(before, fresh):
    """Treat list order and equivalent number encodings as wire details."""
    # PDF 5 allows duplicate roads. Compare complete directional edge records.
    old, new = before["pathList"], fresh["pathList"]
    if old != new and set(map(_path_key, old)) != set(map(_path_key, new)):
        return False
    old, new = before["controlAreas"], fresh["controlAreas"]
    return old == new or Counter(map(_area_key, old)) == Counter(map(_area_key, new))


def check_frozen_map(before, fresh):
    require(same_map(before, fresh), "冻结时拓扑或管控已变化")


def remaining_stops(agent, stops, issued=(), rest=()):
    """Consume the original origin once, then only the exact issued prefix."""
    goals = list(stops)
    if goals and goals[0] == agent["startPoint"] and (
            len(goals) > 1 or agent["startPoint"] != agent["endPoint"]):
        goals.pop(0)
    for step in issued:
        if goals and goals[0] == step["endPoint"] and (len(goals) > 1 or not rest):
            goals.pop(0)
    return goals


def frozen_stops(agent, stops, issued, rest):
    if not issued:
        return list(stops)
    goals = remaining_stops(agent, stops, issued, rest)
    return _with_origin(agent, goals, issued[-1]["endPoint"])


def _with_origin(agent, goals, boundary):
    # Scene consumes one leading origin on active input. Mark the origin
    # explicitly when the next business visit repeats this same station.
    if goals and goals[0] == boundary and (len(goals) > 1 or agent["endPoint"] != boundary):
        goals.insert(0, boundary)
    return goals


def arrived(before, fresh, agent):
    """Only retire a background route with proof of its final completion."""
    n, goal = agent["robotName"], agent["endPoint"]
    if (fresh["lockedStations"].get(goal) != n or fresh["runningTaskMap"].get(n)
            or fresh["navTaskQueueMap"].get(n) or before["robotForElevatorFSMMap"].get(n)
            or fresh["robotForElevatorFSMMap"].get(n)):
        return False
    route = before["navTaskQueueMap"].get(n) or before["runningTaskMap"].get(n)
    if not route or route[-1]["endPoint"] != goal:
        return False
    pkg = (fresh["taskStatusMap"].get(n) or {}).get("task_status_package") or {}
    return (pkg.get("target_name") == goal and
            any(row["task_id"] == route[-1]["taskId"] and row["status"] == 4
                for row in pkg.get("task_status_list") or []))


def realign(planner, frame):
    """Keep selected boundaries strict. Refresh background occupancy separately."""
    job = planner._job
    aligned = aligned_data(planner._full_active, set(job["ids"]), frame["data"])
    bounds = {a["robotName"]: [a["startPoint"], a["endPoint"]] for a in aligned["agents"]}
    planner.align_frozen(aligned, dict(taskId=job["task"], ids=job["ids"], boundaries=bounds))


def aligned_data(before, selected, fresh):
    """Refresh all dynamic maps together, preserving the active business request."""
    by_name = {a["robotName"]: a for a in fresh["agents"]}
    before_names = {a["robotName"] for a in before["agents"]}
    for n in by_name.keys() - before_names:
        require(not fresh["navTaskQueueMap"].get(n) and not fresh["runningTaskMap"].get(n)
                and fresh["lockedStations"].get(by_name[n]["startPoint"]) == n,
                "冻结期间出现未核实的运行车辆 " + n)
    aligned = dict(before, agents=[], lockedStations=fresh["lockedStations"],
                   robotRunDTOListMap=deepcopy(before["robotRunDTOListMap"]))
    require(forbidden_key(before["forbiddenArea"]) == forbidden_key(fresh["forbiddenArea"]),
            "冻结时禁行约束已变化")
    check_frozen_map(before, fresh)
    for n in before_names:
        require(before["robotForElevatorFSMMap"].get(n, 0) == fresh["robotForElevatorFSMMap"].get(n, 0),
                "冻结时乘梯状态变化")
    for key in ("navTaskQueueMap", "runningTaskMap", "taskStatusMap"):
        aligned[key] = dict(before[key])
    for old in before["agents"]:
        n = old["robotName"]
        a = by_name.get(n)
        q = before["navTaskQueueMap"].get(n, [])
        if a is None:
            if n not in selected and arrived(before, fresh, old):
                # Preserve the station owner in lockedStations, but never
                # project an already finished controller command again.
                for key in ("navTaskQueueMap", "runningTaskMap", "robotRunDTOListMap"):
                    aligned[key].pop(n, None)
                aligned["taskStatusMap"][n] = fresh["taskStatusMap"][n]
                continue
            require(not q and not before["runningTaskMap"].get(n),
                    "冻结时缺少运行车辆 "+n)
            aligned["agents"].append(old)
            continue
        aligned["agents"].append(a)
        rest = fresh["navTaskQueueMap"].get(n, [])
        for key in ("navTaskQueueMap", "runningTaskMap", "taskStatusMap"):
            if n in fresh[key]:
                aligned[key][n] = fresh[key][n]
            else:
                aligned[key].pop(n, None)
        if n in aligned["robotRunDTOListMap"]:
            meta = aligned["robotRunDTOListMap"][n]
            consumed = max(0, len(q)-len(rest))
            if n not in selected and not same_steps(tuple(map(unpack, q[consumed:])),
                                                     tuple(map(unpack, rest))):
                # A replaced background route has no proven consumed NAV prefix.
                # Retain all pending business visits, verified by Scene.valid.
                consumed = 0
            meta["stationList"] = frozen_stops(old, meta["stationList"], q[:consumed], rest)
    return aligned


def matches(data, updates):
    agents = {a["robotName"]:a for a in data["agents"]}
    for n, (path, _, _) in updates.items():
        a = agents.get(n)
        if not a or not path or a["endPoint"] != path[-1][1]:
            return False
        q = tuple(map(unpack, data["navTaskQueueMap"].get(n, [])))
        if len(q)>len(path) or not same_steps(q, path[len(path)-len(q):]):
            return False
        if a["startPoint"] != (q[0][0] if q else path[-1][1]):
            return False
    return True


def old_queue_advanced(data, frozen, updates):
    """A dispatched old task proves unlock only when its actual route contradicts
    the proposed suffix. Never infer rejection from elapsed time or a missing car.
    """
    for n, (plan, _, _) in updates.items():
        old = frozen.get(n, [])
        rest = data["navTaskQueueMap"].get(n, [])
        used = len(old) - len(rest)
        if used <= 0 or old[used:] != rest:
            continue
        issued = data["runningTaskMap"].get(n, [])
        if not issued or not issued[-1]["dispatched"]:
            continue
        step = issued[-1]
        prior = old[used-1]
        if step["taskId"] != prior["taskId"] or unpack(step) != unpack(prior):
            continue
        observed = tuple(map(unpack, [step]+rest))
        if len(observed)>len(plan) or not same_steps(observed,plan[-len(observed):]):
            return True
    return False


def queue_evidence(data, frozen, updates):
    """Only a distinguishable route or replacement task can confirm a batch."""
    if old_queue_advanced(data, frozen, updates):
        return False
    if not matches(data, updates):
        return None
    for n, (path, _, _) in updates.items():
        old = frozen.get(n, [])
        old_ids = {t["taskId"] for t in old}
        queued = data["navTaskQueueMap"].get(n, [])
        if queued and any(t["taskId"] not in old_ids for t in queued):
            return True
        # The scheduler may already have issued every new step. Require an
        # actual matching movement, never just an empty queue at the endpoint.
        if not queued:
            issued = data["runningTaskMap"].get(n, [])
            if issued and issued[-1]["dispatched"] and issued[-1]["taskId"] not in old_ids:
                last = unpack(issued[-1])
                if (same_steps((last,), path[-1:]) and last[0] != last[1]
                        and (not old or not same_steps((last,), (unpack(old[-1]),)))):
                    return True
    return None
