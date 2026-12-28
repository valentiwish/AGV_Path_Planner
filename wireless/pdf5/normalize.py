"""Build a private planning view. Never mutate RDS input or its robot list."""
from collections import defaultdict
from copy import deepcopy
import json
from math import isfinite

from rds_planner import check_data
from rds_planner.contract import require, name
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
        cut = max((i + 1 for i, t in enumerate(issued)
                   if t["completed"] or flags.get(t["taskId"]) == 4), default=0)
        require(not any(flags.get(t["taskId"]) in (1, 2, 3) for t in issued[:cut]),
                n + " 执行与完成状态矛盾")
        issued = issued[cut:]
        data["runningTaskMap"][n] = issued
        if not issued or data["robotForElevatorFSMMap"].get(n):
            continue
        first = issued[0]
        a, b, length = first["startPoint"], first["endPoint"], first["totalCurveLength"]
        if a == b or not length:
            continue
        target, distance = pkg.get("target_name"), pkg.get("distance")
        locked = all(data["lockedStations"].get(t[k]) == n for t in issued
                     for k in ("startPoint", "endPoint"))
        if not pkg and locked:
            # Missing controller sample: account for the entire issued prefix
            # from time zero only if all endpoints are still physically locked.
            pkg = {}
            data["taskStatusMap"][n] = {"task_status_package": pkg}
            pkg.update(source_name=a, target_name=b, percentage=0, distance=length,
                       task_status_list=[dict(task_id=first["taskId"], status=1, type=3)])
        elif (target == a and distance == 0 and rows and all(r["status"] == 4 for r in rows)
              and locked):
            # Between two controller reports, the full issued segment is still ahead.
            # This projection is private. No task identifier or physical lock is created.
            pkg.update(source_name=a, target_name=b, percentage=0, distance=length,
                       task_status_list=rows[-1:] + [dict(task_id=first["taskId"], status=1, type=3)])
        elif (pkg.get("source_name"), target) == (a, b):
            pct = pkg.get("percentage")
            if (pct is None or type(pct) in (int, float) and not 0 <= pct <= 100) and (
                    type(distance) in (int,float) and 0 <= distance <= length):
                pkg["percentage"] = 100 * ((length-distance)/length)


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
        require(isinstance(json.loads(area["areaInfo"]), dict), "区域几何信息无效")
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
            pkg["task_status_list"] = [r for r in rows if not (
                r.get("task_id") in ("", None) and r.get("status") == 4)]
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
    for n, steps in data["runningTaskMap"].items():
        if any(t["startPoint"]==t["endPoint"] and t["totalCurveLength"]>1 for t in steps):
            from .fleet import archived_projection
            data = archived_projection(data)
            break
    return data, ids, external
