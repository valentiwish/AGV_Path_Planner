"""R22IO WiFi time windows. Times relative to the current snapshot, nominal 1 m/s."""
from collections import defaultdict
from heapq import heappush, heappop
from math import inf, isfinite
import json

FIELDS=set('pathList agents controlAreas navTaskQueueMap runningTaskMap taskStatusMap lockedStations forbiddenArea robotForElevatorFSMMap'.split())
from .settings import DEFAULT
from .lift import seconds,transfer,shafts

SAME_POINT_LENGTH=0.001

def unpack(t):
    d=t['totalCurveLength']
    if type(d) not in (float,int) or not isfinite(d) or d<0 or (not d and not transfer(t['startPoint'],t['endPoint'],d)):
        raise ValueError('零长度步进仅允许有拓扑依据的不同轿厢站之间的虚拟段')
    return t['startPoint'],t['endPoint'],float(d)

def wire(plan,ids):
    return [dict(robotName=n,pathPlanning=[dict(startPoint=a,endPoint=b,totalCurveLength=d)
              for a,b,d in plan[n]]) for n in sorted(ids)]

def same_steps(left,right):
    # RDS stores navigation lengths as Java float; topology uses double.
    from math import isclose
    return len(left)==len(right) and all(a[:2]==b[:2] and
        isclose(a[2],b[2],rel_tol=2e-7,abs_tol=1e-7) for a,b in zip(left,right))

def cost(path):
    return sum(seconds(a,b,d) for a,b,d in path)

def matches(p,targets):
    j=0
    for _,b,_ in p:
        if j<len(targets) and b==targets[j]: j+=1
    return j==len(targets)

class Scene:
    def __init__(self,data,active=False,memory=None,config=None,allow_wait_steps=True):
        if set(data)!=FIELDS|({'robotRunDTOListMap'} if active else set()):
            raise ValueError('WiFi 快照字段不完整或含多余字段')
        self.active=active
        self.allow_wait_steps=allow_wait_steps
        self.wait_edges=set()
        self.park_only=set()
        self.lifts={n for n,state in data['robotForElevatorFSMMap'].items() if state}
        self.lift_edges=set()
        self.cfg=config or DEFAULT
        self.raw=data
        self.deferred_resources=frozenset()
        self.isolated=frozenset();self.isolation={};self.avoid_goals={}
        self.approach_gates={}
        self.ag={x['robotName']:x for x in data['agents']}
        if len(self.ag)!=len(data['agents']) or not all(self.ag):raise ValueError('车辆标识异常')
        self.ids=tuple(sorted(self.ag))
        self.locks=data['lockedStations']
        f=data['forbiddenArea']
        self.banned=set(f['forbiddenPoints'])
        self.closed={(e['startPoint'],e['endPoint']) for e in f['forbiddenPaths']}
        self.shafts=shafts(data['pathList'])
        self.graph=defaultdict(dict)
        for e in data['pathList']:
            a,b,d=e['startPoint'],e['endPoint'],e['curveLength']
            if not isfinite(d) or d<0:raise ValueError('拓扑长度错误')
            if e['groupName']=='__LOCKED_LIFT__':
                if not (a.startswith('SM') and b.startswith('SM')):raise ValueError('虚拟梯边无效')
                self.lift_edges.add((a,b,float(d)))
                continue
            if a==b:self.wait_edges.add((e['groupName'],a,float(d)))
            if a==b:continue
            if not d and not transfer(a,b,d):raise ValueError('非法零长度移动边')
            if not e['groupName']:raise ValueError('缺少拓扑分组，不能推测跨层通行权限')
            row=self.graph[e['groupName'],a]
            if b in row and bool(row[b])!=bool(d):raise ValueError('同组同向边同时声明为普通边与虚拟边')
            row[b]=min(row.get(b,inf),d)
        self.areas=defaultdict(list)
        self.static=[]
        for v,key in self.shafts.items():self.areas[v].append(key)
        for area in data['controlAreas']:
            if area['areaType'] not in (2,3,4): continue
            key=('area',area['mapName'] or '',area['areaName'])
            points=json.loads(area['areaContainPoints'])
            for v in points:self.areas[v].append(key)
            owner=area.get('robotId')
            if area['occupiedStatus']==1:
                if not owner:raise ValueError('占用区域缺少持有者')
                self.static.append((key,0,inf,owner))
        self.issued_ids={}
        self.old={};self.front={};self.start={};self.targets={};self.priority={}
        self.eligible=set();self.progress={};self.invalid=set()
        self.cache={};self.paths={}
        for n,x in self.ag.items():
            a=x['startPoint'];goal=x['endPoint']
            self.start[n]=a
            queue=data['navTaskQueueMap'].get(n,[])
            qids={t['taskId'] for t in queue}
            status=(data['taskStatusMap'].get(n) or {}).get('task_status_package') or {}
            flags={t['task_id']:t['status'] for t in status.get('task_status_list') or []}
            running=data['runningTaskMap'].get(n,[])
            # Some controllers report only the final completed command. If
            # the ordered prefix and locked arrival uniquely corroborate it,
            # do not resurrect its predecessors as live movements.
            cut=max((i+1 for i,t in enumerate(running) if flags.get(t['taskId'])==4),default=0)
            if cut>1:
                prefix=running[:cut]
                v=prefix[-1]['endPoint']
                if (n not in self.lifts and status.get('target_name')==v and status.get('distance')==0
                    and self.locks.get(v)==n and (running[cut]['startPoint'] if cut<len(running) else a)==v
                    and all(l['endPoint']==r['startPoint'] for l,r in zip(prefix,prefix[1:]))
                    and len({t['taskId'] for t in running})==len(running)
                    and all(t['taskId'] not in qids and flags.get(t['taskId']) in (None,4) for t in prefix)):
                    running=running[cut:]
            run=[t for t in running if flags.get(t['taskId'])!=4 and not t.get('completed')]
            issued=[t for t in run if t['taskId'] not in qids or t['dispatched'] or flags.get(t['taskId'])==2]
            if any(t['taskId'] in qids for t in issued):
                raise ValueError(n+' 下发边界与剩余队列重叠，等待下一帧')
            self.issued_ids[n]=[t["taskId"] for t in issued]
            self.front[n]=p=tuple(map(unpack,issued))
            self.old[n]=q=tuple(map(unpack,queue))
            if (p and p[-1][1]!=a) or (q and q[0][0]!=a) or any(l[1]!=r[0] for l,r in zip(p+q,(p+q)[1:])):
                raise ValueError(n+' 边界不连续，等待下一帧')
            if any(not self.valid_step(n,t) for t in p):raise ValueError(n+' 已发段违反拓扑或禁行约束')
            self.progress[n]=0.
            if p and p[0][0]!=p[0][1] and p[0][2] and n not in self.lifts:
                u,v,d=p[0]
                if (status.get('source_name'),status.get('target_name'))!=(u,v) or flags.get(issued[0]['taskId']) not in (1,2,3):
                    raise ValueError(n+' 控制器进度与任务不一致')
                pct=status.get('percentage')
                if pct is None or not 0<=pct<=100:raise ValueError(n+' 进度无效')
                self.progress[n]=pct*d/100
            meta=data.get('robotRunDTOListMap',{}).get(n,{})
            self.priority[n]=meta.get('priority',1)
            if self.priority[n] not in (1,2,3):self.priority[n]=1
            goals=tuple(t for t in meta.get('stationList',[]) if t)
            # Full active business sequences can include the current origin.
            # Consume it once. Preserve repeated visits and the original wire DTO.
            if active and goals and goals[0]==a and (len(goals)>1 or goal!=a):
                goals=goals[1:]
            if not active and memory and n in memory:
                previous,goals,self.priority[n]=memory[n]
                if len(q)>len(previous) or (q and not same_steps(previous[-len(q):],q)):
                    raise ValueError(n+' 队列已变化，无法确认剩余业务目标')
                for _,b,_ in previous[:len(previous)-len(q)]:
                    if goals and b==goals[0] and (len(goals)>1 or not q):goals=goals[1:]
            # A stale singleton in an applied receipt is not another visit.
            # Keep the parked vehicle and its infinite window. Do not consume
            # via stops, repeated visits, moving boundaries or an unheld pose.
            if (not active and not q and not p and a==goal and self.locks.get(a)==n
                    and tuple(goals)==(goal,) and n not in self.lifts):
                goals=()
            if (not goals or goals[-1]!=goal) and (a!=goal or q or active or goals):goals+=(goal,)
            # A new stationary acknowledgement has no motion to schedule.
            # Keep its full parking window and never erase a visit via another stop.
            if active and a==goal and not q and n not in self.lifts and goals==(a,):
                self.park_only.add(n)
                self.targets[n]=()
                continue
            self.targets[n]=goals
            if not self.valid(n,q):self.invalid.add(n)
            if (q or a!=goal or active) and data['robotForElevatorFSMMap'].get(n,0)==0:
                self.eligible.add(n)
        # A lift FSM has no reliable departure time. Fixed steps are not
        # search edges. Reserve their resources against all movable vehicles
        # from earliest possible access to infinity, including the current locks.
        # Do not drop conflicts between two read-only elevator users. Their
        # *nominal* windows, not the unbounded safeguards against third parties,
        # decide whether these two frozen queues already conflict.
        self.lift_conflicts=[]
        frozen=defaultdict(list)
        for n in sorted(self.lifts.intersection(self.ids)):
            if self.old[n] and not self.valid(n,self.old[n]):raise ValueError(n+' 乘梯固定队列不合法')
            seq=self.front[n]+self.old[n]
            claims=project(n,seq,self.start[n],0.,len(self.front[n]),self.areas)
            for key,a,b,_ in claims:
                for x,y,other in frozen[key]:
                    if n!=other and a+1e-8<y+self.cfg['gap'] and x+1e-8<b+self.cfg['gap']:
                        self.lift_conflicts.append((max(a,x),key,n,other,a,b,x,y))
                frozen[key].append((a,b,n))
            offset=seconds(*self.front[n][0]) if self.front[n] else 0.
            self.static.extend((r,max(0.,a-offset),inf,n) for r,a,b,_ in claims)
        for v,owner in self.locks.items():
            # A trailing lock is real, but its owner has not changed. Reserve
            # it and its areas for all peers until the next snapshot releases it.
            if owner in self.lifts or owner not in self.ag or v not in {self.start[owner],*(a for a,b,d in self.front[owner]),*(b for a,b,d in self.front[owner])}:
                evidence=getattr(data,'released_sources',None) or {}
                until=1. if owner in self.ag and evidence.get(v)==owner else inf
                self.static.append((('station',v),0,until,owner))
                self.static.extend((r,0,until,owner) for r in self.areas.get(v,()))

    def valid_step(self,n,t):
        a,b,d=t
        if a in self.banned or b in self.banned or (a,b) in self.closed or d<0 or not isfinite(d):return False
        if a==b:return 0<d<=1 and (self.allow_wait_steps or abs(d-SAME_POINT_LENGTH)<1e-9 or (self.ag[n]['groupName'],a,d) in self.wait_edges)
        if n in self.lifts and (a,b,d) in self.lift_edges:return True
        length=self.graph[self.ag[n]['groupName'],a].get(b)
        return length is not None and bool(length)==bool(d) and abs(length-d)<=max(1e-4,length*2e-7)

    def valid(self,n,p):
        a=self.start[n]
        goal=self.ag[n]['endPoint']
        for t in p:
            if not self.cfg['allow_return'] and a==goal and t[1]!=goal:return False
            if t[1] in (self.avoid_goals.get(n),self.approach_gates.get(n)) or t[0]!=a or not self.valid_step(n,t):return False
            a=t[1]
        return a==self.ag[n]['endPoint'] and matches(p,self.targets[n])

    def route(self,n,avoid=()):
        key=n,avoid
        if key in self.paths:return self.paths[key]
        a=self.start[n]; out=[]
        banned=self.banned.copy();closed=self.closed.copy()
        if n in self.avoid_goals:banned.add(self.avoid_goals[n])
        if n in self.approach_gates:banned.add(self.approach_gates[n])
        guard=getattr(self,'guards',{}).get(n)
        if guard and guard.get('routeWait'):banned.update(guard['blockedPoints'])
        if avoid:
            if avoid[0]=='station':banned.add(avoid[1])
            if avoid[0]=='lane':closed.update([avoid[1:],avoid[:0:-1]])
            if avoid[0]=='area':banned.update(v for v,areas in self.areas.items() if avoid in areas)
            if avoid[0]=='edge':closed.add(avoid[1:])
        for goal in self.targets[n]:
            if goal in banned or a in banned:return None
            if a==goal:
                out.append((a,a,1.));continue
            todo=[(0.,a)];best={a:0};prev={}
            while todo:
                c,u=heappop(todo)
                if u==goal:break
                if c>best[u]:continue
                for v,w in self.graph[self.ag[n]['groupName'],u].items():
                    if v in banned or (u,v) in closed:continue
                    if not self.cfg['allow_return'] and v==self.ag[n]['endPoint'] and goal!=v:continue
                    eta=c+seconds(u,v,w)
                    if eta<best.get(v,inf):
                        prev[v]=(u,v,w);best[v]=eta;heappush(todo,(eta,v))
            if goal not in prev:
                self.paths[key]=None;return None
            v=goal;leg=[]
            while v!=a:
                leg.append(prev[v]);v=prev[v][0]
            out.extend(reversed(leg));a=goal
        self.paths[key]=tuple(out)
        return tuple(out)

    def windows(self,n,suffix):
        # Isolation installs exactly one projected calendar in static.
        # Check before consulting cache, including for an unchanged old suffix.
        if n in self.lifts or n in self.isolated:return ()
        if (getattr(self,'guards',{}).get(n,{}).get('startWait')
                and self.locks.get(self.start[n]) not in (None,n)):
            return ()  # the foreign lock and its actual route stay in the calendar
        key=n,suffix
        if key in self.cache:return self.cache[key]
        path=self.front[n]+suffix
        claims=project(n,path,self.start[n],self.progress[n],len(self.front[n]),self.areas)
        self.cache[key]=claims
        return claims

    def conflicts(self,plan):
        cal={};bad=[row for row in self.lift_conflicts if not self.isolated.intersection(row[2:4])]
        gap=self.cfg['gap']
        for r,a,b,n in self.static:cal.setdefault(r,[]).append((a,b,n))
        for n in self.ids:
            if n in self.isolated:continue
            for r,a,b,owner in self.windows(n,plan[n]):
                occupied=cal.get(r)
                if occupied is None:
                    cal[r]=[(a,b,n)]
                    continue
                for x,y,other in occupied:
                    # A frozen elevator's future arrival cannot dislodge an
                    # already locked parking owner. Both claims still block all
                    # third parties. Re-evaluate before any lift exit (FSM=0).
                    if (other in self.lifts and x>0 and n not in self.eligible
                            and not plan[n] and self.start[n]==self.ag[n]['endPoint']
                            and r==('station',self.start[n]) and self.locks.get(self.start[n])==n):
                        continue
                    if n!=other and a+1e-8<y+gap and x+1e-8<b+gap:
                        bad.append((max(a,x),r,n,other,a,b,x,y))
                occupied.append((a,b,n))
        return sorted(bad)

    def verify(self,plan,ids):
        if set(plan)!=set(self.ids) or not set(ids)<=set(self.ids):return False
        for n,p in plan.items():
            if n in self.isolated:
                if n in ids or p!=self.old[n]:return False
                continue
            if n not in ids and p!=self.old[n]:return False
            if n in self.park_only or n in self.lifts:
                if p!=self.old[n] or (not p and self.start[n]!=self.ag[n]['endPoint']):return False
                continue
            if n in getattr(self,'parked_guards',{}):
                if p!=self.old[n]:return False
                continue
            if n in ids and not p:return False
            if p!=self.old[n] and getattr(self,'external_tail',None):
                if any(('station',b) in self.external_tail or self.external_tail.intersection(
                        self.areas.get(b,())) for a,b,d in p):return False
            # Transit is allowed. A newly introduced permanent parking point
            # must not strand a suspended mission when its restriction clears.
            if self.deferred_resources and p and p!=self.old[n] and (
                    not self.old[n] or self.old[n][-1][1]!=p[-1][1]):
                goal=p[-1][1]
                if (('station',goal) in self.deferred_resources or
                        self.deferred_resources.intersection(self.areas.get(goal,()))):return False
            if not self.valid(n,p):return False
        return not self.conflicts(plan)



def project(n,path,start,initial,issued,areas):
    claims=[]; now=0.; rolled=[]; barrier=0.
    v=path[0][0] if path else start
    begin=0.
    def station(v,a,b):
        if b<=a:return
        claims.append((('station',v),a,b,n))
        for r in areas.get(v,()):claims.append((r,a,b,n))
    for index,(a,b,d) in enumerate(path):
        progress=initial if index==0 else 0.
        if a==b:
            now+=d-progress;barrier=now;rolled.clear()
            continue
        virtual=transfer(a,b,d)
        d=seconds(a,b,d)
        release=now+max(0,(d if virtual else .3*d)-progress)
        station(a,begin,release)
        begin=max(barrier,rolled[-2] if len(rolled)>=2 else 0.)
        if index<issued:begin=0.
        rolled.append(release)
        end=now+d-progress
        claims.append((('lane',*sorted((a,b))),now,end,n))
        now=end;v=b
    station(v,begin,inf)
    return claims



