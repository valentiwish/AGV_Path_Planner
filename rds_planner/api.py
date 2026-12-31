"""One serialized planning context per RDS scheduling domain."""
import json
from copy import deepcopy
from time import monotonic, time
from uuid import uuid4

from .mapchange import layout, delta, reconsider
from .contract import check_data, mission, name, require, validate_result
from .iterate import solve, refine, score
from .preflight import validate, rebase
from .shared_goal import admit
from .insertion import underway, insert
from .model import Scene, wire
from .overview import assess
from .pass_order import build_order
from .recovery import job_keys, joint, observe
from .scope_select import select
from .stability import affected, signature, compare, fixed_repair
from .settings import DEFAULT, checked
from .guarded import outbound,remembered,private_view,propose_active
from .phases import stage_scene,staged_memory,structural,failure,defer,protect


def _active(body):
    require(isinstance(body, dict) and set(body) == {"data"}, "主动请求根对象应只有 data")
    data = body["data"]
    ids = check_data(data, True)
    require(ids, "主动受理需要非空机器人列表")
    return data, ids


def _header(frame):
    require(isinstance(frame, dict) and name(frame.get("runtimeId")) and
            type(frame.get("version")) is int and frame["version"] >= 0, "快照标识错误")
    require(frame.get("status") == "READY" and type(frame.get("capturedAt")) is int
            and type(frame.get("validUntil")) is int
            and frame["validUntil"] > max(time()*1000, frame["capturedAt"]),
            "快照非 READY 或已过期")
    return frame["runtimeId"], frame["version"]


def prepare_dispatch(body,*,preferred=None,known=None,fixed=()):
    """Host-side only. Call before RDS freezes any endpoint; retain original goals."""
    prepared = deepcopy(body)
    data, ids = _active(prepared)
    # Never convert a terminal to a transit point. Report later orders separately.
    onward = {}
    for a in data['agents']:
        n, segment = a['robotName'], a['endPoint']
        stations = [v for v in data['robotRunDTOListMap'].get(n,{}).get('stationList',[]) if v]
        if segment in stations[:-1] and stations[-1]!=segment:
            require(data['robotForElevatorFSMMap'].get(n,0)==0, '乘梯车辆不能自动延长导航段')
            onward[n] = dict(segment=segment, goal=stations[-1], stationList=stations)
            stop=len(stations)-stations[::-1].index(segment)
            data['robotRunDTOListMap'][n]['stationList']=stations[:stop]
            onward[n]['remaining']=stations[stop:]
    if len({a["endPoint"] for a in data["agents"]}) == len(ids) and not known:
        transit = []
        for a in data["agents"]:
            goal, park = a["endPoint"], a["robotName"]
            through = [n for n, meta in data["robotRunDTOListMap"].items()
                       if n != park and goal in meta["stationList"]]
            if through:
                transit.append(dict(goal=goal,park=park,through=through))
        detail = {"waiting": {}, "transit": transit}
        if onward:detail['continued']=onward
        return prepared, detail
    require(set(ids) <= data["robotRunDTOListMap"].keys(),
            "同终点拆段需要宿主提供全部车辆的实际业务目标和优先级")
    detail = admit(data,preferred={**{n:x['remaining'][0] for n,x in onward.items()},**(preferred or {})},known=known,fixed=fixed)
    if onward:detail['continued']=onward
    return prepared, detail


class Planner:
    """Call from a single worker. The host owns transport, ACK delivery and queue commits."""

    def __init__(self, config=None, *, allow_wait_steps=False):
        require(type(allow_wait_steps) is bool, "等待模式应为布尔值")
        self.config = checked({**DEFAULT, **(config or {})})
        self.allow_wait_steps = allow_wait_steps
        self.diagnostics = {}
        self._layout = self._seen_layout = None
        self._memory = {}
        self._order = None
        self._job = None
        self._runtime = None
        self._version = -1
        self._applied_order = None
        self._waits = {}
        self._edges = None
        self._attempt = 0
        self._proposal = None
        self._previous = None
        self._prepared = None

        self._quiet_version=-1
        self._staging=False
        self._departures={}
        self._fixed=set()
        self._holds={}
        self._quiet=0.

    def enable_staging(self, departures=None, fixed=()):
        """Opt in only if the host can stage, roll back and resume a real business goal."""
        self._idle()
        departures=dict(departures or {})
        require(all(name(n) and name(v) for n,v in departures.items()),'离站提示须为车名到下一站的映射')
        if departures!=self._departures or set(fixed)!=self._fixed:self._proposal=None
        self._staging=True
        self._departures,self._fixed=departures,set(fixed)

    def sync_waiting(self,waiting):
        """Authoritative host records. Never infer release from an elapsed timer."""
        self._idle()
        if waiting!=self._holds:
            self._proposal=None
            self._prepared=None
            self._holds=deepcopy(waiting)

    def pending_stages(self,task_id):
        require(self._job and self._job['task']==task_id,'候补查询与会话不匹配')
        return deepcopy(self._job.get('waiting',{}))

    def _idle(self):
        require(self._job is None, "存在未结束的规划会话")

    def preview(self, body):
        """Active scope assessment. No task, queue write or ACK."""
        self._idle()
        data, _ = _active(body)
        if any(data["navTaskQueueMap"].values()) or any(data["runningTaskMap"].values()):
            stage = self.precheck_active(body)
            return dict(deepcopy(self._prepared[3]["overview"]), **stage)
        self._prepared = None
        return assess(data, self.config)

    def precheck_active(self, body):
        """Optional host preview before the RDS request. Keeps the verified witness local."""
        self._idle()
        self._prepared=None
        start=monotonic()
        data,ids=_active(body)
        s=self._scene(data,True)
        protect(s,propose_active(data,self._holds,self._fixed,self._departures))
        require(underway(s),'新增任务选车需已有运行段或待发队列')
        plan,info=insert(s,start+self.config['budget']/1000-.035)
        if plan is None:
            self.diagnostics=dict(mode='active',status='UNVERIFIED',solver=info,
                failureCode=info.get('failureCode'),reason=info.get('reason'))
        require(plan is not None,info.get('reason','未能确认范围'))
        self._prepared=(deepcopy(data),s.old,plan,deepcopy(info))
        return {k:info[k] for k in ('newIds','mandatory','predicted','solveIds','fixedIds','scopeMs','score')}

    def accept_active(self, body, *, _staged=None):
        """2.3.2. Return this receipt immediately; do not send a passive start."""
        start = monotonic()
        try:
            self._idle()
            data, ids = _active(body)
            moved=propose_active(data,self._holds,self._fixed,self._departures)
            if _staged is not None:
                moved.update(_staged)
            elif self._staging:
                from .shared_goal import stage_blocked
                moved.update(stage_blocked(data,{**self._holds,**moved},self._fixed,self._departures))
            holds={**self._holds,**moved}
            require(len({holds.get(a["robotName"],{}).get("node",a["endPoint"]) for a in data["agents"]}) == len(ids),
                    "共用终点需要先 prepare_dispatch 并同步候补记录，冻结原业务终点")
            self._proposal = None
            task = "P-" + uuid4().hex
            self._job = dict(task=task, ids=ids, mode="active", data=deepcopy(data), start=start,waiting=moved)
            prepared,self._prepared=self._prepared,None
            if prepared:
                original,old,plan,info=prepared
                if ({a['robotName'] for a in original['agents']}==set(ids)
                        and original['robotRunDTOListMap']==data['robotRunDTOListMap']
                        and {a['robotName']:a['endPoint'] for a in original['agents']}==
                            {a['robotName']:a['endPoint'] for a in data['agents']}):
                    self._job['preview']=(old,plan,info)
            self.diagnostics = dict(taskId=task, mode="active")
            return dict(status="success", taskId=task, robotIds=ids.copy())
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            return dict(status="failed", info=str(exc))

    def _scene(self, data, active=False, memory=None):
        return protect(Scene(data, active, self._memory if memory is None else memory,
                     self.config, self.allow_wait_steps),self._holds)

    def _snapshot(self, frame, *, newer=False, frozen_job=None):
        runtime, version = _header(frame)
        if self._runtime is not None:
            require(runtime == self._runtime, "RDS 进程已变化，请建立新会话并恢复剩余业务")
        require(version > self._version if newer else version >= self._version, "快照重复或迟到")
        data = frame.get("data")
        check_data(data)
        waiting=(frozen_job or {}).get('waiting',{})
        if waiting:
            actual={a['robotName']:a['endPoint'] for a in data['agents']}
            require(all(actual.get(n)==item['goal'] for n,item in waiting.items()),'候补车辆必须冻结原业务终点')
        s = self._scene(data,memory=staged_memory(self._memory,waiting))
        if frozen_job:
            self._runtime,self._version=runtime,version
            protect(s,waiting)
            structural(s,stage_scene(s,False)[1])
            require(not (set(frozen_job["ids"]) & s.isolated),"冻结后入选车与受阻区相交")
        missing = sorted(s.eligible - self._memory.keys())
        require(not missing, "缺少已应用任务的目标，先调用 bind_remaining：" + ",".join(missing))
        self._runtime, self._version = runtime, version
        return s

    def commit_renewal(self,n,item,path,priority):
        """Host calls this on the serialized worker after a validated HOLD commit only."""
        from .guarded import barrier
        from .model import same_steps
        self._idle()
        require(same_steps(path,barrier(item)) and priority in (1,2,3),
                '续等队列与确认的候补记录不一致')
        prior=self._holds.get(n)
        require(not prior or all(prior.get(k)==item.get(k) for k in ('goal','node')),
                '续等候补边界已改变')
        self._memory[n]=(tuple(path),(item['goal'],),priority)
        self._holds[n]=deepcopy(item)
        self._proposal=self._prepared=self._previous=None
        self._quiet=0.
        self._waits.pop(n,None)

    def bind_remaining(self, frame, remaining):
        """Cold attach. remaining uses stationList/priority for the *unissued* suffix."""
        self._idle()
        runtime, version = _header(frame)
        require(self._runtime in (None, runtime) and version >= self._version, "进程变化或旧帧")
        data = frame.get("data")
        check_data(data)
        # Bind the actual wire queue before projecting a guard onto its bay.
        scene = Scene(data,False,{},self.config,self.allow_wait_steps)
        pending = {n for n in scene.ids if scene.old[n] or scene.start[n] != scene.ag[n]["endPoint"]}
        require(isinstance(remaining, dict) and pending <= set(remaining) <= set(scene.ids),
                "请为全部存在未发业务的车辆提供剩余业务")
        memory = {}
        for n, meta in remaining.items():
            goals, priority = mission(meta)
            goal = scene.ag[n]["endPoint"]
            if (not goals or goals[-1] != goal) and (scene.old[n] or scene.start[n] != goal):
                goals += (goal,)
            memory[n] = (scene.old[n], goals, priority)
        self._proposal = None
        self._previous=None
        self._quiet=0.
        if self._layout is None:self._layout=layout(data)
        self._memory, self._runtime, self._version = memory, runtime, version-1
        self._waits, self._edges = {}, None

    def select_scope(self, snapshot, *, manual=False, latest=None, protected_task=None):
        """Return the exact 2.3.4 start body or None. Call on fresh full events only."""
        self._idle()
        pending,self._proposal=self._proposal,None
        measured = start = monotonic()
        mode = "manual" if manual else "passive"
        self.diagnostics = dict(mode=mode)
        if isinstance(snapshot, dict) and snapshot.get("status") in ("NOT_READY", "INACTIVE"):
            if (snapshot.get("runtimeId") == self._runtime and
                    type(snapshot.get("version")) is int and snapshot["version"] > self._version):
                self._version = snapshot["version"]
                self._waits, self._edges = {}, None
            self.diagnostics["status"] = "NO_FRAME"
            return None
        try:
            s = self._snapshot(snapshot, newer=True)
        except ValueError as exc:
            if '控制器进度与任务不一致' not in str(exc):raise
            self.diagnostics.update(status='WAIT_TELEMETRY',failureCode='PROGRESS_NOT_ALIGNED',
                                    reason=str(exc),version=snapshot.get('version'))
            return None
        current_map=layout(s.raw)
        if self._layout is None:self._layout=current_map
        event=delta(self._layout,current_map)
        if event:
            self.diagnostics.update(trigger='MAP_CHANGED',mapChange=event)
        if self._seen_layout!=current_map:
            self._previous=None
            self._seen_layout=current_map
        waiting,issue=stage_scene(s,self._staging and not manual,self._departures,self._fixed)
        issue=structural(s,issue)
        if s.isolation:
            self.diagnostics['isolation']=s.isolation
            if waiting and s.isolated.intersection(waiting):
                issue=dict(status='WAIT_RELEASE',reason='候补范围与受阻区相交',isolation=s.isolation)
        if issue:
            self._previous=None
            self.diagnostics.update(status=issue['status'],scope=issue,reason=issue['reason'])
            return None
        start -= max(0., time()-snapshot["capturedAt"]/1000 - (monotonic()-start))
        deadline = min(start + 2.45, measured + self.config["budget"]/1000)
        if manual:
            ids = sorted(s.eligible)
            if not ids:
                return None
            seed = None
            extra = {}
            if len(s.ids)>=41 and not any(s.front.values()):
                from .dense import recover_dense
                seed = recover_dense(s,ids,min(deadline,monotonic()+.93),extra)
            for margin in (.95,.3,0.):
                if seed:break
                seed = joint(s, ids, min(deadline,monotonic()+.16), margin)
                if seed:
                    break
            if seed is None:
                seed, _ = solve(s, ids, deadline, limit=self.config["limit"], improve=False)
            info = dict(status="MANUAL", ids=ids, **extra)
        else:
            self._waits, alert = observe(s, self._waits, snapshot["capturedAt"])
            if alert:
                self._attempt = self._attempt+1 if self._edges == alert["edges"] else 1
                self._edges = alert["edges"]
                alert["attempt"] = self._attempt
            else:
                self._edges = None
            # Host opt-in only. New tasks, hard restrictions, real cycles and
            # missing progress must never be hidden by nominal time drift.
            if (not event and protected_task and protected_task == self._applied_order and len(s.ids)>=41
                    and not (alert and alert["cycles"]) and not s.invalid and not s.static
                    and not s.areas and not s.closed and not s.banned):
                self.diagnostics.update(status="ORDER_GUARDED",taskId=protected_task)
                self._previous=None
                return None
            if pending:
                self.diagnostics.update(baseVersion=pending["version"],checkVersion=self._version)
                advanced=[]
                diff,progress=compare(pending["mark"],s,advanced)
                if waiting!=pending.get("waiting",{}):diff.append("@stage")
                self.diagnostics.update(progressRobots=progress,advancedRobots=advanced)
                if not diff and monotonic()<pending["start"]+2.35:
                    keys=pending["ids"]
                    candidate=rebase(s,keys,pending["witness"])
                    if (candidate and all(candidate[n]!=s.old[n] for n in keys)
                            and monotonic()<pending["start"]+2.35):
                        _header(snapshot)
                        task="P-"+uuid4().hex
                        info=pending["info"]
                        info.update(status="FEASIBLE",confirmedBy="nextReady",
                                    checkVersion=self._version,progressRobots=progress,advancedRobots=advanced,
                                    revalidatedScore=score(s,candidate))
                        self._job=dict(task=task,mode=mode,start=pending["start"],
                            mapReview=current_map,
                            waiting=waiting,ids=keys,before=s.old,seed=candidate,version=self._version,
                            mark=signature(s,pending["mark"][1]) if progress or advanced else pending["mark"])
                        self.diagnostics.update(scope=info,status="CONFIRMED",taskId=task,
                            scopeMs=pending["scopeMs"],elapsedMs=round((monotonic()-pending["start"])*1000,2))
                        return dict(taskId=task,robotIds=keys.copy())
                # Recompute on this frame. A changed frame cannot double as
                # confirmation of the newly calculated candidate.
                self.diagnostics.update(recomputed=True,changedRobots=diff,
                    discardReason="STATE_CHANGED" if diff else "STALE_OR_INVALID")
            if not event and not pending and not waiting and self._version<=self._quiet_version and defer(s,alert,self._quiet):
                self.diagnostics.update(status="DRIFT_DEFERRED")
                return None
            predicted,info = select(s,rescue=alert,previous=self._previous)
            if event:
                if info.pop('waitReview',None):
                    predicted=[]
                    info.update(ids=[],X=0,status='UNCHANGED')
                info.update(trigger='MAP_CHANGED',mapChange=event)
            if s.isolation:info['isolation']=s.isolation
            if waiting:info['staged']=deepcopy(waiting)
            info.update(predicted=predicted,method="one-shot-v3")
            self.diagnostics["scope"] = info
            shortcut=None
            if event and not predicted and info['status']=='UNCHANGED' and not waiting:
                shortcut=reconsider(s,self._layout,current_map,info,deadline-.035,self._fixed)
                if shortcut is None:
                    self.diagnostics.update(status='MAP_RETRY')
                    return None
                predicted=shortcut[0]
                info['predicted']=predicted
                if not predicted:
                    self._layout=current_map
                    self.diagnostics.update(status='MAP_UNCHANGED')
            if not predicted:
                if info.get('status')=='BLOCKED':
                    info['failureCode']='FIXED_CONFLICT'
                    self.diagnostics.update(failureCode='FIXED_CONFLICT',reason=info.get('reason'))
                self._previous = None
                return None
            ids, seed = shortcut or validate(s,predicted,info,deadline-.035)
            if info.get('waitReview') and not ids:
                self._previous=None
                self.diagnostics.update(status='WAIT_REQUIRED')
                return None
            self._previous = None if seed else dict(ids=predicted,level=info.get("level",0),
                taskId=None,blockers=info.get("blockers",[]))
            info.update(added=sorted(set(ids)-set(predicted)),removed=sorted(set(predicted)-set(ids)))
        self.diagnostics["scope"] = info
        if (not seed or not ids or not s.verify(seed,ids) or
            (not manual and any(seed[n]==s.old[n] for n in ids)) or monotonic()>=deadline):
            info.update(status="UNVERIFIED",ids=[],X=0,
                        failureCode=failure(s,info,deadline-.035,info.get('predicted',ids)))
            self.diagnostics['failureCode']=info['failureCode']
            return None
        _header(snapshot)
        info.update(status="FEASIBLE",ids=list(ids),X=len(ids),initial=score(s,seed))
        if not manual:
            names=affected(s,ids,alert)
            mark=signature(s,names)
            ms=round((monotonic()-measured)*1000,3)
            if monotonic()>=deadline:
                info.update(status="TIME_LIMIT",ids=[],X=0)
                return None
            info.update(status="WAIT_NEXT_FRAME",baseVersion=self._version,watchIds=names)
            self._proposal=dict(version=self._version,start=start,ids=list(ids),waiting=waiting,
                info=deepcopy(info),witness=(s.old,seed),mark=mark,scopeMs=ms)
            self.diagnostics.update(status="WAIT_NEXT_FRAME",scopeMs=ms)
            if latest:
                newer=latest()
                if newer.get("runtimeId")==self._runtime and newer.get("version",-1)>self._version:
                    return self.select_scope(newer)
            return None
        task = "P-" + uuid4().hex
        self._job = dict(task=task, mode=mode, start=start, ids=list(ids),
                         before=s.old, seed=seed, version=self._version)
        self.diagnostics.update(taskId=task,scopeMs=round((monotonic()-start)*1000,3))
        return dict(taskId=task, robotIds=list(ids))

    def recheck_scope(self, snapshot):
        """Check a newer frame without a new ID, scope expansion or an ACK."""
        job=self._job
        require(job and job['mode']!='active' and not job.get('accepted'), '没有待复核的选车名单')
        s=self._snapshot(snapshot)
        waiting,issue=stage_scene(s,self._staging and job['mode']=='passive',self._departures,self._fixed)
        if structural(s,issue) or waiting!=job.get('waiting',{}) or set(job['ids'])&s.isolated:return None
        if job.get("mark"):
            advanced=[]
            diff,progress=compare(job["mark"],s,advanced)
            self.diagnostics.update(changedRobots=diff,progressRobots=progress,advancedRobots=advanced)
            if diff:return None
        candidate=rebase(s,job['ids'],(job['before'],job['seed']))
        if candidate is None:return None
        if job.get("mark"):
            if monotonic()>=job["start"]+2.45 or any(candidate[n]==s.old[n] for n in job["ids"]):return None
            if progress or advanced:job["mark"]=signature(s,job["mark"][1])
            _header(snapshot)
        job.update(before=s.old,seed=candidate,version=snapshot["version"],rechecked=snapshot['version'])
        return dict(taskId=job['task'],robotIds=list(job['ids']))

    def _repair(self,s,ids,end):
        self.diagnostics['fixedRepair']=True
        outside=sorted(s.invalid-set(ids))
        if outside:
            self.diagnostics.update(failureCode='OUTSIDE_INVALID',outsideIds=outside)
            raise ValueError('冻结后名单外路径失效，等待下一会话 '+','.join(outside))
        for t,key,n,m,*_ in s.conflicts(s.old):
            if n not in ids and m not in ids:
                self.diagnostics.update(failureCode='OUTSIDE_CONFLICT',outsideIds=[n,m],
                                        resource=list(key),atSeconds=round(t,3))
                raise ValueError(f'冻结名单外冲突 {n} / {m}，资源 {key}，预计 {t:.2f} 秒，待新帧重选')
        return fixed_repair(s,ids,end-.05)

    def _solve(self, s, job, end):
        ids = job["ids"]
        if s.active:
            if job.get('preview'):
                old,plan,info=job['preview']
                initial=rebase(s,info['solveIds'],(old,plan))
                info.update(reusedPreview=initial is not None)
                if initial is None:
                    initial=self._repair(s,info['solveIds'],end)
                    require(initial is not None,'新增任务原范围复核失败，禁止在 ACK 后扩大名单')
            elif underway(s):
                initial,info=insert(s,min(end,monotonic()+self.config['budget']/1000)-.035)
            else:
                initial, info = solve(s,ids,end,limit=self.config["limit"],improve=False,previous=self._order)
            if not initial:
                return None,info
            info.update(initialIterations=info["iterations"],initialMs=round((monotonic()-job["start"])*1000,2))
        else:
            info = None
            initial = rebase(s,ids,(job["before"],job["seed"]))
            if not initial:
                self.diagnostics["fixedRepair"]=True
                initial=self._repair(s,ids,end)
                require(initial is not None, "冻结后初解失效，原名单内修复未通过")
                job.update(before=s.old,seed=initial)
        job["initial"] = initial
        return refine(s,ids,initial,min(end,monotonic()+(.15 if s.active else .08)),info)

    def plan(self, ack, frozen=None, *, latest=None):
        """Run after ACK on a worker. Return exactly four fields, or None for a negative ACK."""
        j = self._job
        require(j is not None and isinstance(ack, dict) and ack.get("taskId") == j["task"],
                "ACK 与当前会话不匹配")
        status = ack.get("status")
        if status not in ("accepted", "duplicate"):
            require("payload" not in j, "已有结果，请先确认应用状态")
            self.diagnostics["ack"] = status
            if status == "rejected" or j["mode"] == "active":
                self._job = None
            else:
                require(status in ("busy", "timeout", "interrupted", "failed"), "未知 ACK")
            return None
        j["accepted"] = True
        if "payload" in j:
            return j["payload"].copy()
        active = j["mode"] == "active"
        origin, ids = j["start"], j["ids"]
        end = min(origin+2.5, monotonic()+self.config["seconds"])
        encoded = "[]"
        try:
            if active:
                s = self._scene(j["data"], True)
                protect(s,j.get("waiting",{}))
            else:
                require(frozen is not None, "ACK 后未取得更新的有效全量快照")
                require(frozen.get('version',-1)>j['version'], '快照重复或迟到')
                s = self._snapshot(frozen,frozen_job=j)
                require(set(ids) <= s.eligible, "冻结后可调整范围变化")
            require(monotonic() < end, "冻结等待用完计算预算")
            p, info = self._solve(s, j, end)
            self.diagnostics["solver"] = info
            if info.get('failureCode'):self.diagnostics['failureCode']=info['failureCode']
            if active and info.get("incremental") and p:
                require(s.verify(p, info["solveIds"]), "范围外队列有变化，禁止提交")
            reason = info.get("reason", "全车复核失败")
            if not self.allow_wait_steps:
                reason += "。严格模式仅允许拓扑中声明的同站等待步"
            require(p and s.verify(p, ids), reason)
            if not active:
                current = latest() if latest else frozen
                now = self._snapshot(current,frozen_job=j)
                require(set(ids) <= now.eligible and all(
                    (now.start[n], now.ag[n]["endPoint"], now.targets[n]) ==
                    (s.start[n], s.ag[n]["endPoint"], s.targets[n]) for n in ids),
                    "冻结边界或剩余目标变化")
                p = {**now.old, **{n:p[n] for n in ids}}
                if not now.verify(p, ids):
                    p = rebase(now,ids,(j["before"],j["seed"]))
                    reused = bool(p)
                    if not p:
                        self.diagnostics["fixedRepair"]=True
                        p=self._repair(now,ids,end)
                    require(p is not None, "提交前原范围修复未通过，本次终止")
                    info.update(retainedInitial=reused,score=score(now,p))
                info["changed"] = sorted(n for n in ids if p[n] != now.old[n])
                s = now
            full=outbound(s,p,ids)
            rows = wire(full, ids)
            validate_result(s, ids, rows)
            j["visit_order"] = build_order(s,p,j["task"],ids)
            encoded = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if not active:
                _header(current)
            require(monotonic() < origin+2.72, "超出计算与复核时限")
            j["updates"] = {n:remembered(s,n,full[n]) for n in ids}
            if active and info.get("order"):
                j["hint"] = dict(order=info["order"], jobs=job_keys(s),
                                 guard=info.get("temporarySeconds", 8.), escape=info.get("allowEscape", False))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError, OSError) as exc:
            encoded = "[]"
            self.diagnostics["reason"] = str(exc)
            self.diagnostics.setdefault('failureCode','TIME_LIMIT' if monotonic()>=end else
                ('FIXED_SCOPE_UNVERIFIED' if self.diagnostics.get('fixedRepair') else 'VALIDATION_FAILED'))
        ms = round((monotonic()-origin)*1000, 2)
        j["payload"] = dict(status="failed" if encoded == "[]" else "success",
                            taskId=j["task"], processingTime=f"{ms}ms", result=encoded)
        self.diagnostics.update(totalMs=ms, status=j["payload"]["status"])
        return j["payload"].copy()

    def visit_order(self, task_id):
        """Read the full dependency manifest after successful plan(), before finish()."""
        job=self._job
        require(job and task_id==job["task"] and job.get("payload",{}).get("status")=="success",
                "没有该任务的成功顺序表")
        return deepcopy(job["visit_order"])

    def finish(self, task_id, *, applied):
        """Commit only after queue replacement. applied=False also cancels an abandoned job."""
        j = self._job
        require(j is not None and j["task"] == task_id and type(applied) is bool, "会话编号或应用状态错误")
        if applied:
            require(j.get("payload", {}).get("status") == "success", "无可提交的成功结果")
            if j['mode']=='active':self._layout=layout(j['data'])
            elif j.get('mapReview') is not None:self._layout=j['mapReview']
            self._memory.update(j["updates"])
            self._holds.update(deepcopy(j.get('waiting',{})))
            self._applied_order=task_id
            self._quiet_version=self._version+5
            self._quiet=monotonic()+.45 if j["mode"]=="passive" else 0.
            self._previous=None
            if "hint" in j:
                self._order = deepcopy(j["hint"])
        if not applied and j["mode"]!="active":
            self._proposal=None
            self.diagnostics["retryOnNextFrame"]=True
            if j.get("accepted"):
                scope=self.diagnostics.get("scope",{})
                self._previous=dict(ids=j["ids"],level=scope.get("level",0),taskId=task_id,
                                    blockers=scope.get("blockers",[]))
                self._quiet=0.
        self.diagnostics["applied"] = applied
        self._job = None

    def reset(self):
        """New missions on the same scheduling domain. Retain only the ordering hint."""
        self._idle()
        self._proposal = self._previous = self._prepared = None
        self._applied_order=None
        self._departures.clear()
        self._fixed.clear()
        self._holds.clear()
        self._quiet=0.
        self._layout=self._seen_layout=None
        self._memory.clear()
        self._waits, self._edges = {}, None
        self._runtime, self._version = None, -1
        self.diagnostics = {}
