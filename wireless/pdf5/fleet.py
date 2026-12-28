"""PDF5 wire membership and immutable running queues. Adapted from 2.7.2 pdf5_adapter."""
from copy import deepcopy
from rds_planner import Planner, check_data
from .admission import forbidden_key


class FleetPlanner(Planner):
    """Keep the requested wire set separate from editable vehicles."""

    def accept_active(self, body, *, fixed=(), expected=None):
        if not isinstance(body, dict) or set(body) != {"data"}:
            raise ValueError("主动请求根对象应只有 data")
        data = body["data"]
        names = check_data(data, True)
        requested=list(expected) if expected is not None else [n for n in names if n not in fixed]
        if not requested or len(set(requested))!=len(requested) or not set(requested)<=set(names):
            raise ValueError('原始主动名单为空、重复或不在快照中')
        readonly=set(names)-set(requested) | set(fixed)
        readonly.update(n for n,v in data['robotForElevatorFSMMap'].items() if v)
        for a in data['agents']:
            n=a['robotName']
            stops=data['robotRunDTOListMap'].get(n,{}).get('stationList',[])
            if (a['startPoint']==a['endPoint'] and not data['navTaskQueueMap'].get(n)
                    and not any(v and v!=a['endPoint'] for v in stops)):
                readonly.add(n)
        editable=set(requested)-readonly
        request=dict(data,agents=[a for a in data['agents'] if a['robotName'] in requested])
        for key in ('robotRunDTOListMap','taskStatusMap','navTaskQueueMap',
                    'runningTaskMap','robotForElevatorFSMMap'):
            request[key]={n:x for n,x in data[key].items() if n in requested}
        receipt = super().accept_active({"data":request})
        if receipt["status"] == "success":
            self._full_active = deepcopy(data)
            self._readonly = readonly
            self._external = set(fixed)
            self.diagnostics.update(visible=len(names), editable=len(editable),
                                    fixed=sorted(readonly.intersection(names)))
        return receipt

    def align_frozen(self, data, session):
        """Accept only consumption of an exact prefix of the admitted NAV queue."""
        old=self._full_active
        job=self._job
        if not job or job['task']!=session['taskId'] or set(session['ids'])!=set(job['ids']):
            raise ValueError('主动冻结名单已变化')
        check_data(data,True)
        before={a['robotName']:a for a in old['agents']}
        now={a['robotName']:a for a in data['agents']}
        if (set(now) != set(before)
                or forbidden_key(data['forbiddenArea']) != forbidden_key(old['forbiddenArea'])
                or any(data[k] != old[k] for k in ('pathList','controlAreas','robotForElevatorFSMMap'))):
            raise ValueError('冻结时场景或可调范围发生变化')
        advanced=[];parked=set()
        for n,a in now.items():
            origin=before[n]
            q=old['navTaskQueueMap'].get(n,[])
            rest=data['navTaskQueueMap'].get(n,[])
            count=len(q)-len(rest)
            if (count<0 or q[count:]!=rest or a['groupName']!=origin['groupName']
                    or a['endPoint']!=origin['endPoint']
                    or a['startPoint']!=(q[count-1]['endPoint'] if count else origin['startPoint'])
                    or (n in session['ids'] and [a['startPoint'],a['endPoint']]!=session['boundaries'][n])):
                raise ValueError(n+' 冻结起点或未发队列无法按原前缀对齐')
            if count:advanced.append(n)
            if n not in old['robotRunDTOListMap']:
                continue
            meta=old['robotRunDTOListMap'][n]
            goals=list(meta['stationList'])
            for step in q[:count]:
                if goals and goals[0]==step['endPoint'] and (len(goals)>1 or not rest):
                    goals.pop(0)
            current=data['robotRunDTOListMap'][n]
            if current['priority']!=meta['priority'] or current['stationList']!=goals:
                if not (not rest and a['startPoint']==a['endPoint'] and not goals and
                        current==dict(priority=meta['priority'],stationList=[a['endPoint']])):
                    raise ValueError(n+' 剩余业务目标已变化')
            if not rest and a['startPoint']==a['endPoint'] and not any(g!=a['endPoint'] for g in goals):
                parked.add(n)
        self._readonly.update(parked)
        self._full_active=deepcopy(data)
        self.diagnostics['alignedAtFreeze']=advanced

    def _scene(self, data, active=False, memory=None):
        # Only this SDK hook is version-specific. A READY frame always stands alone.
        if active and self._full_active is not None:
            data = self._full_active
        scene = super()._scene(data, active, memory)
        if active:
            from rds_planner.phases import isolate_active
            isolate_active(scene)
            if scene.isolated-set(self._readonly):
                raise ValueError('受阻旧队列必须在发出主动请求前分离，不能下发失效路径')
        frozen = self._readonly if active else self._fixed
        scene.eligible.difference_update(frozen)
        if active:
            for n in set(scene.ids).intersection(frozen)-scene.isolated:
                # A fully issued arrival has no new target or artificial wait step.
                # For an external queue preserve its existing terminal constraint.
                if not scene.old[n] and scene.start[n]==scene.ag[n]["endPoint"]:
                    scene.park_only.add(n)
                scene.targets[n] = (scene.ag[n]["endPoint"],) if scene.old[n] else ()
                if not scene.valid(n, scene.old[n]):
                    raise ValueError(n + " 固定路线与终点或拓扑不一致")
                scene.invalid.discard(n)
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