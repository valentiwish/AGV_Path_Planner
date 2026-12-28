"""Active preparation is transport-side. Returned ids always match the original agents."""
from copy import deepcopy
from rds_planner import prepare_dispatch
from rds_planner.contract import require
from rds_planner.shared_goal import stage_resources
from rds_planner.model import same_steps, unpack



def prepare(data, ids, external, known):
    require(ids, "主动请求名单为空")
    agents = {a["robotName"]: a for a in data["agents"]}
    fixed = external | {n for n, state in data["robotForElevatorFSMMap"].items() if state}
    # A newly assigned goal supersedes only that robot's previous hold.
    holds = {n: item for n, item in known.items()
             if n in agents and agents[n]["endPoint"] == item["goal"]}
    # The RDS mission can extend beyond the frozen navigation endpoint.
    # Only the ordered portion up to the last occurrence of that endpoint
    # belongs to this request. The original waybill stays with RDS.
    for n, meta in data["robotRunDTOListMap"].items():
        goal = agents[n]["endPoint"]
        seq = [v for v in meta["stationList"] if v]
        if goal in seq:
            seq = seq[:len(seq)-seq[::-1].index(goal)]
        meta["stationList"] = seq
    goals = [a["endPoint"] for a in data["agents"]]
    changes = {}
    if holds or len(set(goals)) != len(goals):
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
    return data, holds, changes


def forbidden_key(area):
    return (frozenset(area["forbiddenPoints"]),
            frozenset((e["startPoint"], e["endPoint"]) for e in area["forbiddenPaths"]))


def realign(planner, frame):
    """A post-request snapshot may only consume an exact queue prefix."""
    before = planner._full_active
    fresh = frame["data"]
    by_name = {a["robotName"]: a for a in fresh["agents"]}
    aligned = dict(before, agents=[], lockedStations=fresh["lockedStations"],
                   robotRunDTOListMap=deepcopy(before["robotRunDTOListMap"]))
    require(forbidden_key(before["forbiddenArea"]) == forbidden_key(fresh["forbiddenArea"]),
            "冻结时禁行约束已变化")
    for key in ("controlAreas", "pathList"):
        require(before[key] == fresh[key], "冻结时拓扑或管控已变化")
    for key in ("navTaskQueueMap", "runningTaskMap", "taskStatusMap"):
        aligned[key] = dict(before[key])
    for old in before["agents"]:
        n = old["robotName"]
        a = by_name.get(n)
        q = before["navTaskQueueMap"].get(n, [])
        if a is None:
            require(not q and not before["runningTaskMap"].get(n),
                    "冻结时缺少运行车辆 "+n)
            aligned["agents"].append(old)
            continue
        require(before["robotForElevatorFSMMap"].get(n, 0) ==
                fresh["robotForElevatorFSMMap"].get(n, 0), "冻结时乘梯状态变化")
        aligned["agents"].append(a)
        rest = fresh["navTaskQueueMap"].get(n, [])
        for key in ("navTaskQueueMap", "runningTaskMap", "taskStatusMap"):
            if n in fresh[key]:
                aligned[key][n] = fresh[key][n]
            else:
                aligned[key].pop(n, None)
        if n in aligned["robotRunDTOListMap"]:
            goals = aligned["robotRunDTOListMap"][n]["stationList"]
            for step in q[:len(q)-len(rest)]:
                if goals and goals[0] == step["endPoint"] and (len(goals)>1 or not rest):
                    goals.pop(0)
    job = planner._job
    bounds = {a["robotName"]: [a["startPoint"], a["endPoint"]] for a in aligned["agents"]}
    planner.align_frozen(aligned, dict(taskId=job["task"], ids=job["ids"], boundaries=bounds))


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
