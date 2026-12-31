"""PDF5 wire membership and immutable running queues. Use the installed SDK for verification."""
from copy import deepcopy
from rds_planner.guarded import remembered, tail
from rds_planner.shared_goal import stage_blocked
from rds_planner.insertion import underway
from rds_planner.model import Scene, same_steps, unpack
from rds_planner import Planner, check_data
from .admission import check_frozen_map, forbidden_key, frozen_stops


class FleetPlanner(Planner):
    """Keep the requested wire set separate from editable vehicles."""

    @staticmethod
    def readonly(data, requested, fixed):
        readonly = {a["robotName"] for a in data["agents"]} - set(requested)
        readonly.update(fixed)
        readonly.update(n for n,v in data["robotForElevatorFSMMap"].items() if v)
        for a in data["agents"]:
            n = a["robotName"]
            stops = data["robotRunDTOListMap"].get(n, {}).get("stationList", [])
            if (a["startPoint"] == a["endPoint"] and not data["navTaskQueueMap"].get(n)
                    and not any(v and v != a["endPoint"] for v in stops)):
                readonly.add(n)
        return readonly

    def scope(self, data, ids, fixed, holds, handoff=None, *, retry=None,
              departures=None):
        """Preview a private full scene, without touching an unconfirmed earlier job."""
        readonly = self.readonly(data, ids, fixed)
        editable = [n for n in ids if n not in readonly]
        # Stationary acknowledgements and held starts have no editable move.
        # They still need a receipt even when the SDK selects no new route.
        receipts = set()
        for n in ids:
            if (n in fixed or data["robotForElevatorFSMMap"].get(n)
                    or data["runningTaskMap"].get(n)):
                continue
            q = data["navTaskQueueMap"].get(n, [])
            if not q and (n in readonly or n in holds):
                receipts.add(n)
            elif n in holds and q and same_steps(tuple(map(unpack, q)), tail(holds[n])):
                receipts.add(n)
        if not editable and not receipts:
            raise ValueError("没有需要规划的可调整车辆")
        if not readonly and not any(data["runningTaskMap"].values()) and not any(data["navTaskQueueMap"].values()):
            return editable, None
        # Let the SDK own the selection and search budgets.
        probe = FleetPlanner(dict(self.config), allow_wait_steps=True)
        probe.enable_staging({}, fixed)
        probe.sync_waiting(holds)
        probe._full_active = data
        probe._readonly = readonly
        probe._external = set(fixed)
        # A scene with only new assignments (possibly with static guards)
        # does not always meet the SDK's incremental precondition.
        scene = probe._scene(data, True)
        if not underway(scene):
            return [n for n in ids if n in editable or n in receipts], None
        try:
            result = probe.precheck_active({"data": data})
        except ValueError:
            if retry is None or probe.diagnostics.get("failureCode") not in ("SEARCH_UNVERIFIED", "TIME_LIMIT"):
                raise
            fresh = [n for n in editable if not scene.front[n] and not scene.old[n] and n not in holds]
            if not fresh:
                raise
            avoid = {key[1] for key in scene.deferred_resources if key[0] == "station"}
            avoid.update(key[1] for key, _, end, owner in scene.static
                         if key[0] == "station" and end == float("inf") and owner not in fresh)
            extra = stage_blocked(data, holds, fixed, departures, retry=fresh, avoid=avoid)
            if not extra:
                raise
            selected = self.scope(data, ids, fixed, {**holds, **extra}, handoff)
            retry.update(extra)
            return selected
        chosen = set(result["solveIds"])
        if receipts - chosen:
            if not chosen <= set(editable) or not set(result["mandatory"]) <= chosen | receipts:
                raise ValueError("未确认可提交的主动调整范围")
            if handoff in editable:
                chosen.add(handoff)
            return [n for n in ids if n in chosen or n in receipts], None
        if handoff and handoff not in holds and handoff in editable and handoff not in chosen:
            # Releasing a latched tail needs a receipt even if its geometry
            # is unchanged. Revalidate the actual route with the SDK after ACK.
            chosen.add(handoff)
            if chosen <= set(editable) and set(result["mandatory"]) <= chosen:
                return [n for n in ids if n in chosen], None
        if not chosen or not chosen <= set(editable) or not set(result["mandatory"]) <= chosen:
            raise ValueError("未确认可提交的主动调整范围")
        # The SDK normally drops its witness if the wire membership shrinks.
        # Bind only this request's local witness to its selected job.
        _, old, plan, info = probe._prepared
        return [n for n in ids if n in chosen], (old, plan, info)

    def accept_active(self, body, *, fixed=(), expected=None, witness=None):
        if not isinstance(body, dict) or set(body) != {"data"}:
            raise ValueError("主动请求根对象应只有 data")
        data = body["data"]
        names = check_data(data, True)
        requested = list(expected) if expected is not None else [n for n in names if n not in fixed]
        if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(names):
            raise ValueError("主动名单为空、重复或不在快照中")
        if witness and set(witness[2]["solveIds"]) != set(requested):
            raise ValueError("预检名单与受理名单不符")
        readonly = self.readonly(data, requested, fixed)
        editable = set(requested) - readonly
        request=dict(data,agents=[a for a in data['agents'] if a['robotName'] in requested])
        for key in ('robotRunDTOListMap','taskStatusMap','navTaskQueueMap',
                    'runningTaskMap','robotForElevatorFSMMap'):
            request[key]={n:x for n,x in data[key].items() if n in requested}
        # Staging is computed against the full fleet before narrowing the wire set.
        receipt = super().accept_active({"data":request}, _staged={})
        if receipt["status"] == "success":
            if witness:
                self._job["preview"] = witness
            self._full_active = deepcopy(data)
            self._readonly = readonly
            self._external = set(fixed)
            self.diagnostics.update(visible=len(names), editable=len(editable),
                                    fixed=sorted(readonly.intersection(names)))
        return receipt

    def finish(self, task_id, *, applied):
        job = self._job or {}
        super().finish(task_id, applied=applied)
        if applied and job["mode"] == "active":
            # The wire result covers only selected cars. Preserve confirmed
            # mission metadata for unchanged queues without issuing them again.
            self._memory.update(job.get("background", {}))

    def restore_remaining(self, frame, saved):
        memory, holds, identities = saved
        data = frame["data"]
        # Reuse the SDK's suffix checks and waypoint consumption, including
        # repeated visits and Java float rounding. Never infer a new mission.
        scene = Scene(data, False, memory, self.config, self.allow_wait_steps)
        remaining = {}
        for n in scene.ids:
            a = scene.ag[n]
            if not scene.old[n] and scene.start[n] == a["endPoint"] and n not in holds:
                continue
            if n not in memory or identities.get(n) != (a["groupName"], a["endPoint"]):
                raise ValueError(n + " 缺少可核实的剩余任务，需要主动任务数据")
            path = memory[n][0]
            if not scene.old[n] and (not path or scene.start[n] != path[-1][1]):
                raise ValueError(n + " 无法核实已发边界，需要主动任务数据")
            remaining[n] = dict(stationList=list(scene.targets[n]), priority=scene.priority[n])
        self.bind_remaining(frame, remaining)
        self.sync_waiting({n: item for n, item in holds.items() if n in remaining})

    def needs_background_refresh(self):
        """Ask for a fresher sample if two read-only trajectories overlap."""
        selected = set(self._job["ids"])
        scene = self._scene(self._job["data"], True)
        return any(a not in selected and b not in selected
                   for _, _, a, b, *_ in scene.conflicts(scene.old))

    def align_frozen(self, data, session):
        """Protect the receipt while accounting for live read-only trajectories."""
        job=self._job
        if not job or job['task']!=session['taskId'] or set(session['ids'])!=set(job['ids']):
            raise ValueError('主动冻结名单已变化')
        advanced, parked = self.check_alignment(self._full_active, data, session["ids"],
                                                 self._readonly, session["boundaries"])
        self._readonly.update(parked)
        # Preserve the preview as a candidate only. SDK rebase and repair
        # both validate against the newly frozen scene and the original IDs.
        self._full_active=deepcopy(data)
        self.diagnostics['alignedAtFreeze']=advanced

    def check_alignment(self, old, data, selected, readonly, boundaries=None):
        from .admission import arrived
        from rds_planner.model import same_steps, unpack
        check_data(data,True)
        before={a['robotName']:a for a in old['agents']}
        now={a['robotName']:a for a in data['agents']}
        check_frozen_map(old, data)
        dropped = before.keys() - now.keys()
        if (now.keys() - before.keys() or not dropped <= readonly
                or any(not arrived(old, data, before[n]) for n in dropped)
                or forbidden_key(data['forbiddenArea']) != forbidden_key(old['forbiddenArea'])
                or data['robotForElevatorFSMMap'] != old['robotForElevatorFSMMap']):
            raise ValueError('冻结时场景或可调范围发生变化')
        advanced=[];parked=set()
        for n,a in now.items():
            origin=before[n]
            q=old['navTaskQueueMap'].get(n,[])
            rest=data['navTaskQueueMap'].get(n,[])
            count=len(q)-len(rest)
            if a['groupName']!=origin['groupName'] or a['endPoint']!=origin['endPoint']:
                raise ValueError(n+' 冻结时分组或业务终点变化')
            if n in selected:
                # Float32 rounding is permitted for length only. Check every
                # task in order, including its identity and dispatch flags.
                suffix = q[count:] if count >= 0 else []
                if (count < 0 or not same_steps(tuple(map(unpack, suffix)), tuple(map(unpack, rest)))
                        or any(a_step[key] != b_step[key]
                               for a_step, b_step in zip(suffix, rest)
                               for key in ("taskId", "completed", "dispatched"))
                        or a['startPoint']!=(q[count-1]['endPoint'] if count else origin['startPoint'])
                        or (boundaries is not None and
                            [a['startPoint'], a['endPoint']] != boundaries[n])):
                    raise ValueError(n+' 冻结起点或未发队列无法按原前缀对齐')
            elif n in readonly:
                # No write permission. A fresh, continuous route can replace
                # old NAV identifiers; the full scene is verified before send.
                issued = data['runningTaskMap'].get(n, [])
                if not issued and not rest and a['startPoint'] != a['endPoint']:
                    raise ValueError(n+' 背景车辆缺少剩余路径')
                suffix = count>=0 and same_steps(tuple(map(unpack,q[count:])),tuple(map(unpack,rest)))
                if not suffix:
                    if not rest or not issued or issued[-1]["endPoint"] != rest[0]["startPoint"]:
                        raise ValueError(n+" 背景车辆新队列缺少连续的执行段")
                    count=0
                boundary=q[count-1]['endPoint'] if count else origin['startPoint']
                if a['startPoint']!=boundary and not (issued and issued[-1]['endPoint']==a['startPoint']):
                    raise ValueError(n+' 背景车辆缺少执行边界依据')
            else:
                raise ValueError(n+' 冻结起点或未发队列无法按原前缀对齐')
            if count:advanced.append(n)
            if n not in old['robotRunDTOListMap']:
                continue
            meta=old['robotRunDTOListMap'][n]
            goals = frozen_stops(origin, meta["stationList"], q[:count], rest)
            current=data['robotRunDTOListMap'][n]
            if current['priority']!=meta['priority'] or current['stationList']!=goals:
                if not (not rest and a['startPoint']==a['endPoint'] and not goals and
                        current==dict(priority=meta['priority'],stationList=[a['endPoint']])):
                    raise ValueError(n+' 剩余业务目标已变化')
            if not rest and a['startPoint']==a['endPoint'] and not any(g!=a['endPoint'] for g in goals):
                parked.add(n)
        # A new movement can appear before its controller sample. Let the
        # SDK check the frozen input while a fresh-frame retry is still possible.
        if any(data["runningTaskMap"].values()):
            Scene(data, True, None, self.config, self.allow_wait_steps)
        return advanced, parked

    def _scene(self, data, active=False, memory=None):
        # Only this SDK hook is version-specific. A READY frame always stands alone.
        if active and getattr(self, "_full_active", None) is not None:
            data = self._full_active
        if not active and memory and self._fixed:
            # Use live occupancy for read-only cars. Unconfirmed queue changes
            # cannot invalidate the stored route of an unrelated editable car.
            memory = {n: route for n, route in memory.items() if n not in self._fixed}
        scene = super()._scene(data, active, memory)
        if active:
            from rds_planner.phases import isolate_active, isolate_external_queue
            isolate_active(scene)
            if scene.isolated-set(getattr(self, '_readonly', set())):
                raise ValueError('受阻旧队列必须在发出主动请求前分离，不能下发失效路径')
        frozen = getattr(self, "_readonly", set()) if active else self._fixed
        scene.eligible.difference_update(frozen)
        if active:
            if self._job and self._job["mode"] == "active":
                self._job["background"] = {
                    n: remembered(scene, n, scene.old[n]) for n in frozen
                    if n in scene.old and scene.old[n] and n not in self._external
                    and (n in data["robotRunDTOListMap"] or n not in self._memory)
                    and n not in self._holds}
            for n in set(scene.ids).intersection(frozen)-scene.isolated:
                # A fully issued arrival has no new target or artificial wait step.
                # For an external queue preserve its existing terminal constraint.
                if not scene.old[n] and scene.start[n]==scene.ag[n]["endPoint"]:
                    scene.park_only.add(n)
                if not scene.old[n] or n in self._external:
                    scene.targets[n] = (scene.ag[n]["endPoint"],) if scene.old[n] else ()
                if not scene.valid(n, scene.old[n]):
                    raise ValueError(n + " 固定路线与终点或拓扑不一致")
                scene.invalid.discard(n)
            isolate_external_queue(scene, self._external)
            self.diagnostics.update(issuedCars=sum(bool(p) for p in scene.front.values()),
                                    areaPoints=len(scene.areas))
        return scene


class ArchivedFrame(dict):
    released_sources = None

def archived_projection(data):
    """RDS-only view. Controller commands and physical lock ownership are unchanged."""
    locks = dict(data["lockedStations"])
    paths = data["runningTaskMap"].copy()
    for a in data["agents"]:
        n=a["robotName"]
        steps=paths.get(n,[])
        # Keep the actual owner even for historical trailing locks. Scene
        # reserves them against other vehicles without inventing an extra ID.
        if not any(t["startPoint"]==t["endPoint"] and t["totalCurveLength"]>1 for t in steps):
            continue
        result=[]
        for t in steps:
            remaining=t["totalCurveLength"]
            if t["startPoint"]!=t["endPoint"] or remaining<=1:
                result.append(t)
                continue
            if remaining>86400:
                raise ValueError("历史等待秒数超出可展开范围")
            i=0
            while remaining>0:
                length=min(1.,remaining)
                result.append(dict(t,taskId=t["taskId"] if not i else t["taskId"]+"@part"+str(i),
                                   totalCurveLength=length))
                remaining-=length
                i+=1
        paths[n]=result
    out=ArchivedFrame(data,lockedStations=locks,runningTaskMap=paths)
    out.released_sources=getattr(data,'released_sources',None)
    return out
