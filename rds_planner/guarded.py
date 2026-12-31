"""A hold is a barrier in a real route, never an alternative mission endpoint."""
from .model import unpack, wire, same_steps, SAME_POINT_LENGTH
from copy import deepcopy
from heapq import heappush,heappop

PERIOD=20
START_PERIOD=10

def period(item):
    return START_PERIOD if item.get('startWait') else PERIOD

def onward(s,n,bay,goal,avoid=()):
    group=s.ag[n]['groupName']
    queue=[(0.,bay,())];seen=set(avoid)-{goal,bay}
    while queue:
        d,v,path=heappop(queue)
        if v in seen or v in s.banned:continue
        if v==goal and path:return path
        seen.add(v)
        for w,l in s.graph.get((group,v),{}).items():
            if w not in seen and (v,w) not in s.closed:
                heappush(queue,(d+l,w,path+((v,w,l),)))
    return ()

def tail(item):
    return tuple(tuple(t) for t in item.get('tail',()))

def barrier(item):
    v=item['node']
    return ((v,v,1.),)*period(item)+tail(item)

def check_leg(s,n,item):
    v=item['node'];g=item['goal']
    if v==g or not tail(item):raise ValueError(n+' 候补站缺少到业务终点的路径')
    for step in barrier(item):
        if step[0]!=v or v==g or not s.valid_step(n,step):
            raise ValueError(n+' 等待步或候补后路径不符合地图约束')
        v=step[1]
    if v!=g:raise ValueError(n+' 候补后路径未到业务终点')

def project(s,waiting):
    # Model only the executable prefix. A closed barrier holds its bay to infinity.
    # The real queue and the stored mission retain the whole path, including its tail.
    if not hasattr(s,'guards'):s.guards={};s.parked_guards={}
    for n,item in waiting.items():
        if n not in s.ag:continue
        if n in s.guards:
            previous=s.guards[n]
            if item==previous:continue
            if (n not in s.parked_guards or item['goal']!=previous['goal']
                    or item['owner']!=previous['owner'] or n not in s.eligible
                    or item.get('ticket')!=previous.get('ticket')
                    or item.get('fromBay')!=previous['node']
                    or s.locks.get(previous['node'])!=n
                    or item['node']==previous['node']):
                raise ValueError(n+' 候补调整与当前锁定状态不符')
            s.old[n]=s.parked_guards.pop(n)
            s.ag[n]=dict(s.ag[n],endPoint=item['goal'])
            s.targets[n]=(item['goal'],)

        v=item['node'];g=item['goal']
        if s.ag[n]['endPoint']!=g:
            raise ValueError(n+' 候补原终点不匹配')
        if item.get('startWait'):
            if (s.start[n]!=v or n in s.lifts or
                any(a!=v or b!=v for a,b,d in s.front[n])):
                raise ValueError(n+' 启动等待已不在原边界')
            check_leg(s,n,item)
            pending=s.old[n]
            rest=tail(item)
            if pending:
                head=pending[:-len(rest)]
                if (len(head)>START_PERIOD or not same_steps(pending[-len(rest):],rest)
                    or any(a!=v or b!=v or d!=1. for a,b,d in head)):
                    raise ValueError(n+' 启动等待队列或尾段已改变')
            # A declared start is not a second occupant of the live owner's lock.
            # This task has no executable navigation segment before re-admission.
            s.guards[n]=item
            # An expired hold that is repeated in another active batch must
            # never turn into a naked movement tail while it is still blocked.
            expired=pending and same_steps(pending,rest) and not s.front[n]
            s.parked_guards[n]=barrier(item) if not pending or (s.active and expired) else pending
            s.eligible.discard(n)
            s.targets[n]=()
            s.ag[n]=dict(s.ag[n],endPoint=v)
            s.old[n]=()
            s.invalid.discard(n)
            continue
        if not s.cfg['allow_return'] and any(b==g for a,b,d in s.front[n]):raise ValueError(n+' 已下发进站动作不可改为候补')
        s.guards[n]=item
        if item.get("passage"):s.approach_gates[n]=item["passage"]
        s.ag[n]=dict(s.ag[n],endPoint=v)
        if not s.cfg['allow_return']:s.avoid_goals[n]=g
        targets=s.targets[n]
        if not targets or targets[-1]!=g:raise ValueError(n+' 候补剩余业务不匹配')
        s.targets[n]=targets[:-1]+(v,)
        q=s.old[n]
        rest=tail(item)
        if rest and len(q)>=len(rest) and same_steps(q[-len(rest):],rest):
            head=q[:-len(rest)]
            if s.start[n]==v and all(a==b==v for a,b,d in head) and not targets[:-1]:
                s.old[n]=()
                s.targets[n]=()
                s.parked_guards[n]=q
            elif len(head)>=PERIOD and same_steps(head[-PERIOD:],barrier(item)[:PERIOD]):
                s.old[n]=head[:-PERIOD]
        if s.valid(n,s.old[n]):s.invalid.discard(n)
        else:s.invalid.add(n)
    if waiting:s.paths.clear();s.cache.clear()
    return s

def outbound(s,plan,ids):
    actual=plan.copy()
    for n in ids:
        if n in s.park_only:
            a=s.start[n]
            step=(a,a,SAME_POINT_LENGTH)
            if not s.valid_step(n,step):raise ValueError(n+' 同站回执违反禁行约束')
            actual[n]=(step,)
            continue
        item=getattr(s,'guards',{}).get(n)
        if not item:continue
        if n in s.parked_guards:
            if plan[n]!=s.old[n]:raise ValueError(n+' 未确认换位，不能改写候补队列')
            actual[n]=s.parked_guards[n]
            continue
        check_leg(s,n,item)
        if not s.valid(n,plan[n]):raise ValueError(n+' 候补前路径不符合约束')
        actual[n]=plan[n]+barrier(item)
    return actual

def remembered(s,n,path):
    item=getattr(s,'guards',{}).get(n)
    goals=s.targets[n] if not item else s.targets[n][:-1]+(item['goal'],)
    return path,goals,s.priority[n]

def decoded(s,n,steps):
    q=tuple(map(unpack,steps))
    if n in s.park_only:
        a=s.start[n]
        if not same_steps(q,((a,a,SAME_POINT_LENGTH),)) or not s.valid_step(n,q[0]):raise ValueError(n+' 只读停车回执被改写')
        return ()
    item=getattr(s,'guards',{}).get(n)
    if not item:return q
    if n in s.parked_guards:
        if not same_steps(q,s.parked_guards[n]):raise ValueError(n+' 未调整候补车的等待或尾段被改写')
        return s.old[n]
    check_leg(s,n,item)
    end=barrier(item)
    if len(q)<len(end) or not same_steps(q[-len(end):],end):
        raise ValueError(n+' 缺少完整 20 秒等待或进站后缀')
    return q[:-len(end)]

def private_view(data,known):
    d=deepcopy(data)
    for a in d['agents']:
        n=a['robotName']
        if n in known:
            item=known[n]
            if a['endPoint']!=item['goal']:raise ValueError(n+' 既有候补终点变化')
            a['endPoint']=item['node']
            meta=d.get('robotRunDTOListMap',{}).get(n)
            if meta and meta['stationList'] and meta['stationList'][-1]==item['goal']:
                meta['stationList'][-1]=item['node']
    return d

def renewal_steps(data,robot,item):
    """Create only the configured hold + original tail, after admission and ACK.
    The caller must keep the barrier closed and check release on each expiry.
    """
    from .model import Scene
    scene=Scene(data)
    check_leg(scene,robot,item)
    if (scene.ag[robot]['endPoint']!=item['goal'] or scene.start[robot]!=item['node']
            or (not item.get('startWait') and scene.locks.get(item['node'])!=robot) or scene.front[robot]
            or not same_steps(scene.old[robot],tail(item))
            or robot not in scene.eligible):
        raise ValueError(robot+' 续等仅适用于候补站已锁定、倒计时结束且尚未下发进站段的车辆')
    return wire({robot:barrier(item)},[robot])

def relocate(s, fixed=(), departures=None):
    """Suggest new parking only for a stationary guard blocking real work.
    No changes to the live guard book until the host accepts the callback.
    """
    parked={n:q for n,q in getattr(s,'parked_guards',{}).items() if not s.guards[n].get('startWait')}
    if not parked:return {}
    fixed=set(fixed)
    # Compare the current executable route, not another guard's barred suffix.
    routes={}
    for m in s.ids:
        if m in parked:continue
        q=s.old[m] if s.old[m] and m not in s.invalid else s.route(m)
        routes[m]=set(b for a,b,d in s.front[m]+(q or ()) if a!=b)
    forbidden=set(s.banned)|set(s.areas)|set(s.locks)|set(s.start.values())
    traffic={v for row in routes.values() for v in row}
    forbidden.update(v for goals in s.targets.values() for v in goals)
    forbidden.update(a['endPoint'] for a in s.ag.values())
    forbidden.update(w['goal'] for w in s.guards.values())
    forbidden.update((departures or {}).values())
    # Do not take the first step through an occupied business station.
    occupied={s.start[m] for m in s.ids if not s.old[m]}
    result={}
    for n in sorted(parked,key=lambda m:(s.guards[m].get('ticket',0),m)):
        item=s.guards[n];v=item['node'];goal=item['goal']
        if n in fixed or n not in s.eligible or s.locks.get(v)!=n:continue
        if any(a!=v or b!=v for a,b,d in s.front[n]):continue
        if not any(v in path for path in routes.values()):continue
        inaccessible=occupied|{pt for pt,owner in s.locks.items() if owner!=n}
        blocked_areas={k for k,a,b,owner in s.static if k[0]=='area' and owner!=n}
        inaccessible.update(pt for pt,keys in s.areas.items() if blocked_areas.intersection(keys))
        group=s.ag[n]['groupName']
        queue=[(0.,v)];seen=set()
        parked_later={a['endPoint'] for m,a in s.ag.items() if m!=n and m not in s.guards}
        parked_later.update(dest for m,dest in (departures or {}).items() if m!=n)
        parked_later.discard(goal)
        # Prefer a quiet bay, but allow a transit point if every affected
        # moving mission can bypass it. Actual windows are still mandatory.
        from .phases import connected
        fixed_stops={s.start[j] for j in s.ids if not s.old[j] and
                     s.start[j]==s.ag[j]['endPoint'] and j!=n}
        fixed_stops.update(pt for pt,owner in s.locks.items() if owner not in s.ag)
        def bypass(u):
            return all(m in s.eligible and connected(s,m,fixed_stops|{u}) and
                       not any(b==u for a,b,d in s.front[m])
                       for m,path in routes.items() if u in path)
        fallback=None
        while queue:
            dist,u=heappop(queue)
            if u in seen:continue
            seen.add(u)
            if u not in forbidden and s.valid_step(n,(u,u,1.)) and (u not in traffic or bypass(u)):
                # Never move into a cul-de-sac behind the very vehicle
                # whose parking order this relocation is meant to enable.
                back=onward(s,n,u,goal,{w['node'] for m,w in s.guards.items() if m!=n}|
                            {w['node'] for w in result.values()}|parked_later)
                if not back and item['owner'] in s.ag:
                    owner_goal=s.ag[item['owner']]['endPoint']
                    back=onward(s,n,u,goal,{w['node'] for m,w in s.guards.items() if m!=n}|
                                {w['node'] for w in result.values()}|{owner_goal})
                if back:
                    proposal=deepcopy(item)
                    proposal.update(node=u,goal=goal,fromBay=v,tail=[list(t) for t in back],
                                    distance=round(sum(t[2] for t in back),3))
                    check_leg(s,n,proposal)
                    if u not in traffic:
                        fallback=proposal
                        break
                    if fallback is None:fallback=proposal
            for w,length in s.graph.get((group,u),{}).items():
                if (w in seen or w in inaccessible or w==goal or w in s.banned or
                        (u,w) in s.closed):continue
                heappush(queue,(dist+length,w))
        if fallback:
            result[n]=fallback
            forbidden.add(fallback['node']);occupied.add(fallback['node'])
    return result

def propose_active(data, known, fixed=(), departures=None):
    if not known:return {}
    from .model import Scene
    return relocate(project(Scene(data,True),known),fixed,departures)
