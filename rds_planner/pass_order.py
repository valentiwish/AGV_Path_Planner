"""Execution-side precedence. No lock mutation and no controller I/O."""
from collections import defaultdict
from math import inf
from .lift import seconds
from .contract import require, number, name


def build_order(scene, plan, task_id, callback_ids):
    """Compile from the last verified whole-fleet plan, including fixed queues."""
    visits = defaultdict(list)
    routes = {}
    for robot in scene.ids:
        path = scene.front[robot] + plan[robot]
        routes[robot] = dict(issuedTaskIds=scene.issued_ids[robot],
                             steps=[list(step) for step in path])
        t = -scene.progress[robot]
        incoming = None

        if robot in scene.isolated or robot in scene.lifts:continue

        def visit(node, end, leave):
            row = (end, robot, incoming, leave)
            visits["station", node].append(row)
            for area in scene.areas.get(node, ()):
                visits[area].append(row)

        for i, (u, v, length) in enumerate(path):
            if u != v:
                release = t + (0.30 * length if length else seconds(u,v,length))
                length=seconds(u,v,length)
                if release > 0:
                    visit(u, release, i)
                incoming = i
                visits["lane", *sorted((u, v))].append((t + length, robot, i, i))
            t += length
        visit(path[-1][1] if path else scene.start[robot], inf, None)

    rules = []
    for resource, rows in sorted(visits.items()):
        prior = last = None
        for _, robot, enter, leave in sorted(rows, key=lambda row: row[0]):
            if last and last[0] != robot:
                prior = last
            if prior is not None and enter is not None:
                require(prior[1] is not None, "永久占用站点不能再分配")
                # Issued actions cannot be withdrawn. Reject contradictory
                # reservations instead of giving the host an impossible barrier.
                require(enter >= len(scene.front[robot]), "待保护的动作已下发，不能补设先后约束")
                rules.append(dict(resource=list(resource), beforeRobot=prior[0],
                                  exitStep=prior[1], afterRobot=robot, entryStep=enter,
                                  releasePct=100 if resource[0]=="lane" or routes[prior[0]]["steps"][prior[1]][2]==0 else 30))
            last = (robot, leave)
    return dict(schema="rds.visit-order.v1",taskId=task_id,callbackIds=sorted(callback_ids),
                gapSeconds=scene.cfg["gap"],routes=routes,dependencies=rules)


class ExecutionGuard:
    """One instance per committed order, called serially under the host's scheduler lock.
    An allowed prefix is an upper bound only. RDS still performs its normal checks.
    """
    def __init__(self, order):
        require(order["schema"]=="rds.visit-order.v1" and name(order["taskId"]), "顺序版本错误")
        self.task_id = order["taskId"]
        self.gap = order["gapSeconds"]
        require(number(self.gap) and self.gap>=0, "资源间隔错误")
        self.routes = order["routes"]
        require(isinstance(self.routes,dict) and self.routes and
                isinstance(order["dependencies"],list), "缺少全车通行顺序")
        self.needs = defaultdict(set)
        self.expected = {}
        self.released = {}
        for row in order["dependencies"]:
            prior, i = row["beforeRobot"], row["exitStep"]
            later, j = row["afterRobot"], row["entryStep"]
            key = tuple(row["resource"])
            require(key and key[0] in ("station","area","lane") and
                    all(isinstance(v,str) for v in key), "未知资源")
            for n, step in ((prior,i),(later,j)):
                require(n in self.routes and type(step) is int and
                        0<=step<len(self.routes[n]["steps"]), "访问序号错误")
            pct=100 if key[0]=="lane" or self.routes[prior]["steps"][i][2]==0 else 30
            require(row["releasePct"]==pct and prior!=later, "通行依赖错误")
            require(j>=len(self.routes[later]["issuedTaskIds"]), "不能阻止已发动作")
            event = (prior, i, key)
            self.expected[event] = pct
            self.needs[later,j].add(event)

    def observe(self, task_id, robot, step, resource, percent, unlocked, now):
        """Call only for authoritative events mapped to the exact exit step."""
        if task_id!=self.task_id or not number(now) or type(step) is not int:
            return False
        event = (robot, step, tuple(resource))
        if event not in self.expected or unlocked is not True or not number(percent):
            return False
        if not self.expected[event]<=percent<=100:
            return False
        self.released.setdefault(event, now)
        return True

    def allowed_prefix(self, task_id, robot, start, requested, now):
        """start is the next unissued absolute step index. Never skip a blocked step."""
        route = self.routes.get(robot)
        if (task_id!=self.task_id or route is None or type(start) is not int
                or type(requested) is not int or requested<=0 or not number(now)
                or not len(route["issuedTaskIds"])<=start<len(route["steps"])):
            return 0
        count = min(requested,len(route["steps"])-start)
        for j in range(start,start+count):
            if any(e not in self.released or now < self.released[e]+self.gap
                   for e in self.needs.get((robot,j),())):
                return j-start
        return count
