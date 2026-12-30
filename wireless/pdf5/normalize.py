"""Build a private planning view. Never mutate RDS input or its robot list."""
from collections import defaultdict
from copy import deepcopy
import json
from math import isfinite

from rds_planner import check_data
from rds_planner.contract import require, name
from rds_planner.model import same_steps, unpack
from rms_topology import resolve_elevator_edges
from wireless.rds_http_interface_package.planner_config import allowed_area_types


def topology(edges):
    groups = defaultdict(set)
    lanes = defaultdict(set)
    missing = []
    for edge in edges:
        a, b, g = edge["startPoint"], edge["endPoint"], edge.get("groupName")
        d = edge["curveLength"]
        require(name(a) and name(b) and type(d) in (float, int) and isfinite(d) and d >= 0,
                "拓扑边端点或长度无效")
        if not name(g):
            require((g is None or isinstance(g, str) and not g.strip()) and
                    a != b and a.startswith("SM") and b.startswith("SM"), "普通边缺少分组")
            missing.append(dict(edge, groupName=None))
        else:
            require(g != "__LOCKED_LIFT__", "保留分组不能配置为可通行分组")
            groups[a].add(g)
            groups[b].add(g)
    if missing:
        # Same eligibility as the formal resolver. Never grant cross-group travel.
        keys = [(g, v) for v, gs in groups.items() for g in gs]
        resolved = resolve_elevator_edges(missing, keys)
        edges = [t for t in edges if name(t.get("groupName"))]
        for t in resolved:
            g = t.pop("_from_group")
            t.pop("_to_group")
            edges.append(dict(t, groupName=g))
    for edge in edges:
        lanes[edge["startPoint"], edge["endPoint"]].add(edge["groupName"])
    return edges, groups, lanes


def running_view(data):
    """Only a positively completed sequential prefix may be dropped."""
    for n, run in data["runningTaskMap"].items():
        if not run:
            continue
        pkg = (data["taskStatusMap"].get(n) or {}).get("task_status_package") or {}
        rows = pkg.get("task_status_list") or []
        flags = {t["task_id"]: t["status"] for t in rows}
        queued = {t["taskId"] for t in data["navTaskQueueMap"].get(n, [])}
        issued = [t for t in run if t["taskId"] not in queued or t["dispatched"]
                  or flags.get(t["taskId"]) == 2]
        # Individual completion is explicit. A report for a later task
        # alone may cover earlier ones only under the SDK's prefix rules.
        done = [t["completed"] or flags.get(t["taskId"]) == 4 for t in issued]
        cut = max((i + 1 for i, complete in enumerate(done) if complete), default=0)
        prefix = issued[:cut]
        require(not any(flags.get(t["taskId"]) in (1, 2, 3) for t in prefix),
                n + " 执行与完成状态矛盾")
        if not all(done[:cut]):
            last = prefix[-1]
            dest = last["endPoint"]
            rest = issued[cut:]
            boundary = (rest[0]["startPoint"] if rest else
                        next((a["startPoint"] for a in data["agents"] if a["robotName"] == n),
                             None))
            # A car may leave agents with its last controller sample still
            # visible. Its NAV head or the confirmed locked arrival anchors it.
            if boundary is None:
                queue = data["navTaskQueueMap"].get(n, [])
                boundary = queue[0]["startPoint"] if queue else dest
            require(not data["robotForElevatorFSMMap"].get(n)
                    and flags.get(last["taskId"]) == 4
                    and pkg.get("target_name") == dest and pkg.get("distance") == 0
                    and data["lockedStations"].get(dest) == n and boundary == dest
                    and len({t["taskId"] for t in run}) == len(run)
                    and run[:cut] == prefix
                    and all(t["taskId"] not in queued and flags.get(t["taskId"]) in (None, 4)
                            for t in prefix)
                    and all(l["endPoint"] == r["startPoint"] for l, r in zip(prefix, prefix[1:])),
                    n + " 已发前缀缺少连续完成依据，等待下一帧")
        issued = issued[cut:]
        data["runningTaskMap"][n] = issued
        if not issued or data["robotForElevatorFSMMap"].get(n):
            continue
        # RDS can leave both wire flags false even for a controller-confirmed
        # motion. Only the private view is annotated for application evidence.
        for step in issued:
            if (step["taskId"] not in queued and flags.get(step["taskId"]) in (1, 2, 3)
                    and step["startPoint"] != step["endPoint"]):
                step["dispatched"] = True
        first = issued[0]
        a, b, length = first["startPoint"], first["endPoint"], first["totalCurveLength"]
        if a == b or not length:
            continue
        target, distance = pkg.get("target_name"), pkg.get("distance")
        # Do not infer controller status from locks or an idle sample.
        # An unmatched current command is handled as WAIT_TELEMETRY by SDK.
        if (pkg.get("source_name"), target) == (a, b):
            pct = pkg.get("percentage")
            # The controller reports a fraction on site. The SDK consumes
            # percent. Prefer distance on the identified current movement,
            # as in execution_profile; never rescale unrelated telemetry.
            if flags.get(first["taskId"]) in (1, 2, 3):
                if type(distance) in (int, float) and 0 <= distance <= length:
                    pkg["percentage"] = 100 * (1 - distance / length)
                elif type(pct) in (int, float) and 0 <= pct <= 1:
                    pkg["percentage"] = 100 * pct


def pending_progress(data):
    """Moving fronts whose controller sample has not caught up with dispatch."""
    for n, steps in data["runningTaskMap"].items():
        if not steps or data["robotForElevatorFSMMap"].get(n):
            continue
        step = steps[0]
        a, b = step["startPoint"], step["endPoint"]
        if a == b or not step["totalCurveLength"]:
            continue
        pkg = (data["taskStatusMap"].get(n) or {}).get("task_status_package") or {}
        flags = {t["task_id"]: t["status"] for t in pkg.get("task_status_list") or []}
        if ((pkg.get("source_name"), pkg.get("target_name")) != (a, b)
                or flags.get(step["taskId"]) not in (1, 2, 3) or pkg.get("percentage") is None):
            yield n


def remove_issued_overlap(data):
    """Trim only a proven running suffix mirrored at the head of the NAV queue."""
    anchors = {a["robotName"]: a["startPoint"] for a in data["agents"]}
    for n, issued in data["runningTaskMap"].items():
        queue = data["navTaskQueueMap"].get(n)
        if not issued or not queue:
            continue
        sent = [t["taskId"] for t in issued]
        pending = [t["taskId"] for t in queue]
        shared = set(sent).intersection(pending)
        if not shared:
            continue
        count = len(shared)
        prefix, rest = queue[:count], queue[count:]
        suffix = issued[-count:]
        require(sent[-count:] == pending[:count] and set(pending[:count]) == shared
                and shared.isdisjoint(sent[:-count]) and shared.isdisjoint(pending[count:]),
                n + " 执行与待发任务重叠位置不明确")
        pkg = (data["taskStatusMap"].get(n) or {}).get("task_status_package") or {}
        flags = {t["task_id"]: t["status"] for t in pkg.get("task_status_list") or []}
        for task, mirror in zip(suffix, prefix):
            state = flags.get(task["taskId"])
            require(not mirror["completed"] and state in (None, 1, 2, 3)
                    and (task["dispatched"] or state == 2)
                    and same_steps((unpack(task),), (unpack(mirror),)),
                    n + " 重叠步进的路径或执行状态不一致")
        boundary = issued[-1]["endPoint"]
        require(anchors[n] == boundary and (not rest or rest[0]["startPoint"] == boundary)
                and all(a["endPoint"] == b["startPoint"] for a, b in zip(issued, issued[1:])),
                n + " 去重后执行边界不连续")
        data["navTaskQueueMap"][n] = rest


def normalize(raw, active):
    require(isinstance(raw, dict), "data 必须为对象")
    # Copy the mutable maps; topology rows and agent dictionaries are read only.
    data = {k: (list(v) if k in ("agents", "pathList") and isinstance(v, list)
                else deepcopy(v)) for k, v in raw.items()}
    if active:
        # Historical WiFi requests predate FSM reporting. A live READY frame,
        # in contrast, must carry all nine fields, even for an empty map.
        data.setdefault("robotForElevatorFSMMap", {})
    for k in ("agents", "pathList", "controlAreas"):
        require(isinstance(data.get(k), list), k+" 必须是数组")
    ids = [a["robotName"] for a in data["agents"]]
    requested = set(ids)
    require(len(requested) == len(ids), "重复车辆编号")
    data["pathList"], groups, lanes = topology(data["pathList"])
    # The formal platform uses the same point-set exclusion for legacy areas.
    for area in data["controlAreas"]:
        kind = area["areaType"]
        require(type(kind) is int and kind in allowed_area_types(), "未许可的区域类型")
        if kind in (5, 6, 7):
            area["areaType"] = 4
        require(area["areaType"] in (2, 3, 4), "禁行区域须由 forbiddenArea 表达")
        require(not area["occupiedStatus"] or name(area["robotId"]), "区域占用缺少持有者")
        if area["areaInfo"] is None:
            area["areaInfo"] = "{}"
        if area["areaContainPoints"] is None:
            # Same null representation as the formal converter. A held area
            # must never lose its exclusion because the member list is missing.
            require(not area["occupiedStatus"], "已占用管控区域缺少站点范围")
            area["areaContainPoints"] = "[]"
        require(isinstance(json.loads(area["areaInfo"]), dict), "区域几何信息无效")
        require(not area["occupiedStatus"] or json.loads(area["areaContainPoints"]),
                "已占用管控区域缺少站点范围")
    if active:
        meta = data["robotRunDTOListMap"]
        require(isinstance(meta, dict), "robotRunDTOListMap 应为对象")
        data["robotRunDTOListMap"] = {k: v for k, v in meta.items() if k in requested}
        require(not any(a["endPoint"] in data["forbiddenArea"]["forbiddenPoints"]
                        for a in data["agents"]), "任务终点已被禁用")
    run, nav = data["runningTaskMap"], data["navTaskQueueMap"]
    for n, entry in data["taskStatusMap"].items():
        pkg = entry.get("task_status_package") or {}
        rows = pkg.get("task_status_list")
        if rows is not None:
            require(isinstance(rows, list), "控制器历史应为数组")
            current = {t["taskId"] for t in run.get(n, []) if not t["completed"]}
            history = []
            for row in rows:
                require(isinstance(row, dict), "控制器历史项应为对象")
                tid, status = row.get("task_id"), row.get("status")
                if tid is None or (tid == "" and status == 4):
                    continue
                if status is None:
                    require(tid not in current, n + " 当前执行任务缺少控制器状态")
                    continue
                history.append(row)
            pkg["task_status_list"] = history
    running_view(data)
    external = set()
    for n in sorted((set(run) | set(nav)) - requested):
        q = nav.get(n, [])
        queued = {t["taskId"] for t in q}
        pkg = (data["taskStatusMap"].get(n) or {}).get("task_status_package") or {}
        flags = {t["task_id"]: t["status"] for t in pkg.get("task_status_list") or []}
        issued = [t for t in run.get(n, []) if not t["completed"] and flags.get(t["taskId"]) != 4
                  and (t["dispatched"] or t["taskId"] not in queued or flags.get(t["taskId"]) == 2)]
        if not issued and not q:
            if n in run:
                run[n] = []
            continue
        steps = issued + q
        options = [groups[t["startPoint"]] if t["startPoint"] == t["endPoint"]
                   else lanes[t["startPoint"], t["endPoint"]] for t in steps]
        choices = set.intersection(*options)
        if len(choices)>1:
            # Read-only paths cannot create new permissions. Resolve by the
            # supplied lengths, with only float32 serialization tolerance.
            for t in steps:
                a, b, d = t["startPoint"], t["endPoint"], t["totalCurveLength"]
                if a == b:
                    continue
                choices &= {edge["groupName"] for edge in data["pathList"]
                            if (edge["startPoint"], edge["endPoint"]) == (a,b)
                            and abs(edge["curveLength"]-d) <= max(1e-4,d*2e-7)}
        require(choices, n + " 名单外路径没有匹配的同组拓扑")
        start = issued[-1]["endPoint"] if issued else q[0]["startPoint"]
        data["agents"].append(dict(robotName=n, groupName=min(choices),
                                   startPoint=start, endPoint=steps[-1]["endPoint"]))
        external.add(n)
    # A duplicate directed edge may have several lengths. Only the one
    # actually dispatched can describe this vehicle's immutable prefix.
    used = {}
    for a in data["agents"]:
        n = a["robotName"]
        for t in run.get(n, []):
            if t["startPoint"] == t["endPoint"]:
                continue
            key = (a["groupName"], t["startPoint"], t["endPoint"])
            used.setdefault(key, set()).add(t["totalCurveLength"])
    if used:
        matched = set()
        for edge in data["pathList"]:
            key = (edge["groupName"], edge["startPoint"], edge["endPoint"])
            if len(used.get(key, ())) == 1:
                d = next(iter(used[key]))
                if abs(edge["curveLength"]-d) <= max(1e-4,d*2e-7):
                    matched.add(key)
        keep = []
        for edge in data["pathList"]:
            key = (edge["groupName"], edge["startPoint"], edge["endPoint"])
            candidates = used.get(key)
            if key in matched:
                d = next(iter(candidates))
                if abs(edge["curveLength"]-d)>max(1e-4,d*2e-7):
                    continue
            keep.append(edge)
        data["pathList"] = keep
    check_data(data, active)
    remove_issued_overlap(data)
    for n, steps in data["runningTaskMap"].items():
        if any(t["startPoint"]==t["endPoint"] and t["totalCurveLength"]>1 for t in steps):
            from .fleet import archived_projection
            data = archived_projection(data)
            break
    return data, ids, external
