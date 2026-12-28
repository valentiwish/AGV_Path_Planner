"""WiFi wire validation, independent of HTTP, Socket.IO and storage."""
import json
from math import isfinite
from .model import FIELDS, unpack
from .lift import transfer


def require(test, message):
    if not test:
        raise ValueError(message)


def name(value):
    return isinstance(value, str) and bool(value.strip())


def number(x):
    return type(x) in (int, float) and isfinite(x)


def mission(meta):
    require(isinstance(meta, dict) and set(meta) == {"stationList", "priority"},
            "业务目标必须包含 stationList 和 priority")
    seq = meta["stationList"]
    require(isinstance(seq, list) and all(x is None or isinstance(x, str) for x in seq),
            "stationList 必须为站点数组")
    priority = meta["priority"]
    require(type(priority) is int and priority in (1, 2, 3), "priority 应为 1、2 或 3")
    return tuple(x for x in seq if x), priority


def check_data(data, active=False):
    """Check the exact data object and return the corresponding robot names."""
    fields = FIELDS | ({"robotRunDTOListMap"} if active else set())
    require(isinstance(data, dict) and set(data) == fields,
            "主动 data 应有十字段" if active else "实时 data 应有九字段")
    for key in fields:
        kind = list if key in ("pathList", "agents", "controlAreas") else dict
        require(isinstance(data[key], kind), key + " 容器类型错误")
    agents = data["agents"]
    require(all(isinstance(a, dict) and all(name(a.get(k)) for k in
                ("robotName", "groupName", "startPoint", "endPoint")) for a in agents),
            "agents 车辆、分组或端点无效")
    ids = [a["robotName"] for a in agents]
    require(len(ids) == len(set(ids)), "重复车辆编号")
    if active:
        for n, meta in data["robotRunDTOListMap"].items():
            require(n in ids, "业务目标包含未知车辆")
            mission(meta)
    f = data["forbiddenArea"]
    require(set(f) == {"forbiddenPoints", "forbiddenPaths"} and
            all(isinstance(x, list) for x in f.values()) and
            all(name(v) for v in f["forbiddenPoints"]), "禁区格式错误")
    for edge in f["forbiddenPaths"] + data["pathList"]:
        require(isinstance(edge, dict) and name(edge.get("startPoint")) and
                name(edge.get("endPoint")), "边的起终点无效")
    for edge in data["pathList"]:
        d = edge.get("curveLength")
        require(name(edge.get("groupName")) and number(d) and d >= 0, "拓扑分组或长度无效")
        require(d > 0 or edge["startPoint"] == edge["endPoint"] or
                (edge["startPoint"].startswith("SM") and edge["endPoint"].startswith("SM")),
                "非电梯移动边长度应大于零")
    for a in data["controlAreas"]:
        require(isinstance(a, dict) and set(a) == {
            "areaName","mapName","areaCenterPoint","areaInfo","areaContainPoints",
            "areaType","occupiedStatus","robotId"}, "管控区域应有八字段")
        require(isinstance(a["areaInfo"], str) and isinstance(a["areaContainPoints"], str)
                and a["areaType"] in (2, 3, 4) and a["occupiedStatus"] in (0, 1),
                "管控区域数据错误")
        require(type(a["areaType"]) is int and type(a["occupiedStatus"]) is int,
                "区域类型和状态应为整数")
        points = json.loads(a["areaContainPoints"])
        require(isinstance(points, list) and all(name(p) for p in points), "区域站点列表错误")
    groups={a['robotName']:a['groupName'] for a in agents}
    virtual={(e['groupName'],e['startPoint'],e['endPoint']) for e in data['pathList']
             if transfer(e['startPoint'],e['endPoint'],e['curveLength'])}
    for key in ("navTaskQueueMap", "runningTaskMap"):
        for n, steps in data[key].items():
            require(name(n) and isinstance(steps, list), key + " 队列类型错误")
            require(not steps or n in ids, "存在未纳入 agents 的运行队列，无法复验全车")
            for t in steps:
                require(isinstance(t, dict) and name(t.get("taskId")) and
                        name(t.get("startPoint")) and name(t.get("endPoint")) and
                        type(t.get("dispatched")) is bool and type(t.get("completed")) is bool
                        and number(t.get("totalCurveLength")) and (t["totalCurveLength"] > 0 or
                        (t["totalCurveLength"] == 0 and (groups[n],t["startPoint"],t["endPoint"]) in virtual)),
                        key + " 步进数据错误")
    require(all(name(v) and name(n) for v, n in data["lockedStations"].items()), "站点锁格式错误")
    require(all(type(i) is int and 0 <= i <= 9 for i in data["robotForElevatorFSMMap"].values()),
            "乘梯状态错误")
    for status in data["taskStatusMap"].values():
        require(not isinstance(status,dict) or "taskStatusPackage" not in status, "控制器字段须用 snake_case")
        require(isinstance(status, dict), "控制器状态类型错误")
        pkg = status.get("task_status_package")
        if pkg is None:
            continue
        require(isinstance(pkg, dict), "task_status_package 类型错误")
        rows = pkg.get("task_status_list")
        if rows is not None:
            require(isinstance(rows, list) and
                    all(isinstance(t, dict) and name(t.get("task_id")) and
                        type(t.get("status")) is int for t in rows), "控制器状态列表错误")
        if pkg.get("percentage") is not None:
            require(number(pkg["percentage"]) and 0 <= pkg["percentage"] <= 100,
                    "控制器进度无效")
    return ids


def validate_result(scene, ids, rows):
    """Check decoded success rows against a frozen Scene, including all fixed queues."""
    require(isinstance(rows, list) and rows and len(rows) == len(ids) == len(set(ids)),
            "回调车辆数量错误")
    todo = set(ids)
    plan = scene.old.copy()
    for row in rows:
        require(isinstance(row, dict) and set(row) == {"robotName", "pathPlanning"},
                "结果对象字段错误")
        n, steps = row["robotName"], row["pathPlanning"]
        require(n in todo and n in scene.ag, "车辆重复或不在冻结名单")
        todo.remove(n)
        require(isinstance(steps, list) and steps and all(
            isinstance(t, dict) and set(t) == {"startPoint","endPoint","totalCurveLength"}
            for t in steps), "步进字段错误或成功路径为空")
        from .guarded import decoded
        plan[n] = decoded(scene,n,steps)
        require(n in scene.eligible or plan[n] == scene.old[n], "不可调整车辆的队列发生变化")
    require(not todo and scene.verify(plan, set(ids)), "整批路径、业务站顺序或资源窗口复验失败")
    return True
