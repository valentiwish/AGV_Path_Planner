"""Passive admission with a guarded suffix to the original mission goal."""
from collections import defaultdict
from copy import deepcopy
from time import monotonic
from .shared_goal import admit

def problem(code,why,**facts):
    return dict(status=code,reason=why,ids=[],X=0,trials=[],checked=0,**facts)

def stage_scene(s,enabled,departures=None,fixed=()):
    from .guarded import relocate
    moved=relocate(s,fixed,departures) if enabled else {}
    if moved:
        protect(s,moved)
        s.invalid.update(moved)
    by=defaultdict(list)
    for n in s.ids:by[s.ag[n]['endPoint']].append(n)
    shared={v:ns for v,ns in by.items() if len(ns)>1}
    if not shared:return (moved,None) if moved else opposing(s,enabled,fixed)
    if not enabled:
        return {},problem('SHARED_ENDPOINT','需要在冻结前确认候补终点，保持原任务',goals=shared)
    # Work exclusively on copies. A conflicting *unissued* suffix must be replaced.
    data=deepcopy(s.raw)
    data['agents']=[dict(s.ag[n]) for n in s.ids]
    data['robotRunDTOListMap']={n:dict(stationList=list(s.targets[n]),priority=s.priority[n]) for n in s.ids}
    try:
        detail=admit(data,preferred=departures or {},fixed=set(fixed)|(set(s.ids)-s.eligible))
    except ValueError as exc:
        return {},problem('SHARED_ENDPOINT',str(exc),goals=shared)
    wait=detail['waiting']
    for n,item in wait.items():
        goal=item['goal']
        if (n not in s.eligible or not s.targets[n] or s.targets[n][-1]!=goal
                or not s.cfg['allow_return'] and any(b==goal for _,b,_ in s.front[n])):
            return {},problem('ISSUED_ENDPOINT','已发动作或业务边界不允许候补',robot=n,goals=shared)
    protect(s,wait)
    s.invalid.update(wait)
    return {**moved,**wait},None

def staged_memory(memory,waiting):
    return memory

def protect(s,waiting):
    from .guarded import project
    return project(s,waiting)

def opposing(s,enabled,fixed):
    """Detect a forced opposite-direction traversal before a parking command is issued."""
    from .guarded import onward
    if not s.invalid or not (s.banned or s.closed):return {},None
    for n in sorted(s.invalid & s.eligible):
        if n in getattr(s,'guards',{}) or not s.old[n]:continue
        if not any(a in s.banned or b in s.banned or (a,b) in s.closed for a,b,d in s.old[n]):continue
        route=s.route(n)
        if not route:continue
        spine=[s.start[n]]+[b for a,b,d in route if a!=b]
        group=s.ag[n]['groupName']
        for m in sorted(s.eligible-{n}-set(fixed)):
            g=s.ag[m]['endPoint']
            if (s.ag[m]['groupName']!=group or m in getattr(s,'guards',{}) or not s.old[m] or s.targets[m]!=(g,)
                    or g not in spine[1:-1] or s.start[m] not in spine[spine.index(g)+1:]
                    or connected(s,n,[g]) or any(b==g for _,b,_ in s.front[m])):continue
            can_return=bool(s.cfg['allow_return'])
            # A simple dead-end chain with no side edge has no place to swap order.
            # Count undirected neighbours conservatively even on one-way maps.
            adj=defaultdict(set)
            for (k,a),row in s.graph.items():
                if k!=group or a in s.banned:continue
                for b in row:
                    if b not in s.banned and (a,b) not in s.closed:
                        adj[a].add(b);adj[b].add(a)
            prev=g;cur=spine[spine.index(g)+1];chain=[]
            while cur not in chain and cur!=g:
                chain.append(cur)
                choices=adj[cur]-{prev}
                if not can_return and not choices and s.start[m] in chain and spine[-1] in chain and s.start[n] not in chain:
                    return {},problem('NO_YIELD_BAY','禁行后单通道迎面冲突，终点前无侧线，禁止穿越终点再返回',
                         robot=n,holder=m,resource=['station',g],goals={g:[n,m]},corridor=chain)
                if len(choices)!=1:break
                prev,cur=cur,next(iter(choices))
            if not enabled:continue
            # Include the opposing approach. The best bay can lie beyond the original goal.
            blocked=set(spine)|set(s.locks)|set(s.areas)|{s.ag[j]['endPoint'] for j in s.ids}
            for j in s.ids:
                if j!=m:blocked.update(b for a,b,d in s.front[j]+s.old[j])
            candidates=[]
            corridor=spine if can_return else spine[spine.index(g)+1:]
            for v in sorted(set().union(*(adj[x] for x in corridor))-blocked):
                back=onward(s,m,v,g)
                into=onward(s,m,s.start[m],v,() if can_return else {g})
                if not back or not into:continue
                if any(not connected(s,j,{v}) for j in s.eligible if j!=m):continue
                candidates.append((sum(t[2] for t in into+back),v,back))
            if candidates:
                _,v,back=min(candidates)
                wait={m:dict(goal=g,node=v,owner=n,through=True,tail=[list(t) for t in back],
                             distance=round(sum(t[2] for t in back),3))}
                protect(s,wait)
                s.invalid.add(m)
                return wait,None
    return {},None

def isolate_active(s):
    """Separate a blocked old queue before admitting an independent new job.

    Never hide a new job, a proposed guard or an issued movement. The caller
    keeps every issued movement and preserves the original pending queue.
    """
    if s.isolated:return s.isolated
    fresh={n for n in s.eligible if not s.old[n] and s.start[n]!=s.ag[n]['endPoint']}
    old={n for n in s.eligible if s.old[n] and n not in getattr(s,'guards',{})
         and s.old[n][-1][1]==s.ag[n]['endPoint'] and n not in s.lifts}
    if not fresh or not old:return frozenset()
    from copy import copy
    trial=copy(s)
    trial.static=list(s.static)
    trial.eligible=old.copy()
    trial.invalid=s.invalid & old
    structural(trial)
    group=trial.isolated
    if not group or group.intersection(fresh) or group.intersection(getattr(s,'guards',{})):
        return frozenset()
    s.static=trial.static
    s.isolated=group
    s.isolation=trial.isolation
    s.deferred_resources=trial.deferred_resources
    s.eligible.difference_update(group)
    s.invalid.difference_update(group)
    return group

def structural(s,stage_issue=None,*,forced=None):
    if s.isolated:return None
    blocked=dict(forced or {})
    if stage_issue:
        names={n for group in stage_issue.get('goals',{}).values() for n in group}
        if not names:return stage_issue
        blocked.update({n:stage_issue for n in names})
    occupied={r:n for r,a,b,n in s.static if b==float('inf')}
    held_now={r:n for r,a,b,n in s.static if a<=0 and b==float('inf')}
    parked={s.start[n]:n for n in s.ids if not s.old[n] and s.start[n]==s.ag[n]['endPoint']
            and s.locks.get(s.start[n])==n}
    unavailable={**parked,**{r[1]:n for r,n in occupied.items() if r[0]=='station'}}
    # A held mutex cuts every approach through its member stations.
    # A future elevator claim alone is not evidence of a current hard stop.
    for v,owner in parked.items():
        if not s.front[owner]:
            for key in s.areas.get(v,()):held_now.setdefault(key,owner)
    for v,keys in s.areas.items():
        for key in keys:
            if key in held_now:unavailable.setdefault(v,held_now[key])
    for n in sorted(s.eligible):
        if n in blocked:continue
        for goal in s.targets[n]:
            for resource in [('station',goal),*s.areas.get(goal,())]:
                holder=occupied.get(resource)
                if holder and holder!=n:
                    blocked[n]=problem('WAIT_RELEASE','目标资源未获释放，等待新快照',robot=n,
                                   resource=list(resource),holder=holder,goal=goal)
                    break
            if n in blocked:break
        if n in blocked:continue
        if n in s.invalid and not connected(s,n):
            blocked[n]=problem('NO_ROUTE','有向拓扑、候补避让或禁行约束阻断剩余任务',robot=n,goals=list(s.targets[n]))
            continue
        if unavailable and (n in s.invalid or any(b in unavailable for a,b,d in s.old[n])):
            points={v for v,holder in unavailable.items() if holder!=n}
            if points and not connected(s,n,points):
                occupied_lift=any(unavailable.get(v) in s.lifts for v in points)
                waiting=occupied_lift and connected(s,n,{v for v in points if unavailable[v] not in s.lifts})
                blocked[n]=problem('WAIT_RELEASE','等待乘梯车释放通道，后续按实时帧复核' if waiting else '可达路径被不可调整的停车锁或外部站点锁截断',
                               robot=n,heldStations={v:unavailable[v] for v in sorted(points)})
    if not blocked:return None
    # The controller can still dispatch up to the first enforceable stop.
    # Keep the original queue for reconciliation, not as a second calendar.
    group=set(blocked)
    hard=set()
    claims=[]
    boundaries={}
    withheld=set()
    for n in sorted(group):
        points={s.start[n]}|{v for v,owner in s.locks.items() if owner==n}
        resources=set()
        for u,v,_ in s.front[n]:
            points.update((u,v))
            if u!=v:resources.add(('lane',*sorted((u,v))))
        for v in points:
            resources.add(('station',v))
            resources.update(s.areas.get(v,()))
        hard.update(resources)
        claims.extend((key,0.,float('inf'),n) for key in sorted(resources))
        queue=s.old[n]
        cut=len(queue)
        for i,(u,v,length) in enumerate(queue):
            if (u in s.banned or v in s.banned or (u,v) in s.closed
                    or parked.get(v,n)!=n or held_now.get(('station',v),n)!=n
                    or any(held_now.get(k,n)!=n for k in s.areas.get(v,()))):
                cut=i
                break
        # A reachable unissued prefix has normal WiFi lock windows.
        # Its last reachable station is the conservative stopping location.
        if cut:
            for key,start,end,owner in s.windows(n,queue[:cut]):
                if key not in resources:
                    claims.append((key,start,end,owner))
                    if end==float('inf'):hard.add(key)
        for _,v,_ in queue[cut:]:
            withheld.add(('station',v))
            withheld.update(s.areas.get(v,()))
        boundaries[n]=dict(stop=queue[cut-1][1] if cut else s.start[n],
            executableSteps=cut,deferredSteps=len(queue)-cut,
            barrier=list(queue[cut][:2]) if cut<len(queue) else None)
    # A future crossing alone is not grounds for freezing a peer. Its
    # overlap with the protected prefix is handled by ordinary scope selection.
    s.isolated=frozenset(group)
    s.deferred_resources=frozenset(withheld)
    s.isolation=dict(blocked=blocked,fixedIds=sorted(group),resourceCount=len(hard),
                     boundaries=boundaries,protected=[list(k) for k in sorted(hard)])
    s.eligible.difference_update(group)
    s.invalid.difference_update(group)
    s.static.extend(claims)
    if not s.eligible or (not s.invalid and not s.conflicts(s.old)):
        return dict(next(iter(blocked.values())),isolation=s.isolation)
    return None

def connected(s,n,blocked=()):
    origin=s.start[n]
    group=s.ag[n]['groupName']
    for goal in s.targets[n]:
        if goal in s.banned or origin in s.banned:return False
        reached={origin}
        todo=[origin]
        while todo and goal not in reached:
            a=todo.pop()
            for b in s.graph.get((group,a),()):
                if b==s.avoid_goals.get(n) or b in reached or b in blocked or b in s.banned or (a,b) in s.closed:continue
                reached.add(b)
                todo.append(b)
        if goal not in reached:return False
        origin=goal
    return True

def failure(s,info,end,ids):
    if monotonic()>=end:return 'SEARCH_TIMEOUT'
    if info.get('status')=='BLOCKED':return 'FIXED_CONFLICT'
    tried=[set(t['ids']) for t in info.get('trials',[]) if 'ids' in t]
    if tried and not any(s.eligible<=t for t in tried) and set(info.get('blockers',()))-set(ids):
        return 'SCOPE_LIMIT'
    return 'SEARCH_EXHAUSTED'

def defer(s,alert,until):
    # Briefly debounce far-future drift only. Never suppress a real lock dependency.
    if (not until or s.invalid or alert or s.static or
            any(s.old[n] and not s.front[n] and s.locks.get(s.old[n][0][1]) not in (None,n)
                for n in s.eligible)):
        return False
    conflicts=s.conflicts(s.old)
    if not conflicts or min(x[0] for x in conflicts)<=8:return False
    if monotonic()<until and not any(r[0]=="station" and r[1] in (s.ag[a]["endPoint"],s.ag[b]["endPoint"]) for _,r,a,b,*_ in conflicts):return True
    # Only drift on through resources, with an actual commanded wait in
    # front of the next move. Do not delay a terminal or a new restriction.
    def waiting(n):
        seconds=0.
        for a,b,d in s.old[n]:
            if a!=b:break
            seconds+=d
            if seconds>=10:return True
        return False
    return all(r[0]=='station' and all(s.ag[n]['endPoint']!=r[1] for n in (a,b))
               and (waiting(a) or waiting(b)) for t,r,a,b,*_ in conflicts)

def isolate_external_queue(s,fixed):
    """A read-only old queue cannot be rerouted around another vehicle's live lock."""
    fixed=set(fixed)&set(s.ids)
    if s.isolated or not fixed:return
    blocked={}
    # Only a real, current lock that is also an indefinite external claim.
    held={k[1]:m for k,a,b,m in s.static if k[0]=='station' and a==0 and b==float('inf')
          and s.locks.get(k[1])==m and (m not in s.ag or m in fixed)}
    for n in sorted(fixed):
        if not s.old[n] or n in s.lifts or n in getattr(s,'guards',{}):continue
        if any(held.get(v,n)!=n for v in [s.start[n],*(u for u,v,d in s.front[n])]):continue
        for _,v,_ in s.old[n]:
            if held.get(v,n)!=n:
                blocked[n]=problem('WAIT_RELEASE','范围外既有队列等待实际持锁车辆释放',
                                   robot=n,holder=held[v],point=v)
                break
    if not blocked:return
    from copy import copy
    trial=copy(s)
    trial.static=list(s.static)
    trial.invalid=set()
    trial.eligible=set()
    structural(trial,forced=blocked)
    # Keep the complete current prefix and its indefinite stop. Reject any
    # already-issued conflict. Do not create new dependencies on the held tail.
    if any(row[0]<=0 and set(row[2:4])&set(blocked) for row in s.conflicts(s.old)):return
    claims=list(s.static)
    for k,a,b,n in trial.static[len(s.static):]:
        if any(k==other and m!=n and a<right+s.cfg['gap'] and left<b+s.cfg['gap']
               for other,left,right,m in claims):return
        claims.append((k,a,b,n))
    s.static=trial.static
    s.isolated=trial.isolated
    s.isolation=trial.isolation
    s.deferred_resources=trial.deferred_resources
    s.external_tail=trial.deferred_resources
    s.eligible.difference_update(s.isolated)
    s.invalid.difference_update(s.isolated)
