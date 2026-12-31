"""Business admission before freezing the RDS request. Never shorten a route."""
from collections import defaultdict

from .guarded import private_view,onward

def admit(data,preferred=None,fixed=(),known=None):
    from .guarded import propose_active
    moved=propose_active(data,known,fixed,preferred)
    data=private_view(data,{**(known or {}),**moved})
    by_goal=defaultdict(list)
    meta=data['robotRunDTOListMap']
    stops={}
    pinned=set(fixed)
    for a in data['agents']:
        n=a['robotName']
        goal=a['endPoint']
        by_goal[goal].append(n)
        stations=[v for v in meta[n]['stationList'] if v]
        if stations and stations[-1]==goal:stations.pop()
        stops[n]=stations
        # Only the already-issued prefix is immutable. Existing unissued
        # work can be replaced when the host freezes the new leg.
        issued=[t for t in data['runningTaskMap'].get(n,[]) if t.get('dispatched') and not t.get('completed')]
        if (a['startPoint']==goal or data['robotForElevatorFSMMap'].get(n,0)
                or any(t['endPoint']==goal for t in issued)):
            pinned.add(n)
    positions={a['robotName']:a['startPoint'] for a in data['agents']}
    hold={}
    for goal,group in sorted(by_goal.items()):
        if len(group)<2:continue
        # Existing work is immutable here. Prefer moving a vehicle whose
        # initial position is itself required by another task. Stable ties.
        def rank(n):
            needed=positions[n] in by_goal or any(positions[n] in stops[j] for j in stops if j!=n)
            return (n not in pinned,not bool((preferred or {}).get(n)),not needed,-meta[n]['priority'],n)
        winner=min(group,key=rank)
        # Stable order for NEW tickets. Assignment order never reorders the book.
        for n in sorted(group):
            if n==winner:continue
            if n in pinned or data['lockedStations'].get(positions[n])!=n:
                raise ValueError('同终点车辆已锁定最终停车动作或缺少边界锁，无法拆段 '+n)
            hold[n]=dict(goal=goal,owner=winner,node=positions[n])
    if hold:
        stage(data,hold,stops,preferred)
    transit=[]
    for goal,group in by_goal.items():
        park=next(n for n in group if n not in hold)
        through=[n for n in stops if n!=park and goal in stops[n]]
        if through:transit.append(dict(goal=goal,park=park,through=through))
    # A waiting owner may receive a new goal equal to its follower's
    # bay. Keep that order pending if the follower cannot relocate yet.
    holds={**(known or {}),**moved,**hold}
    for n in hold:
        path=set();m=n
        while m in holds:
            if m in path:raise ValueError(n+' 候补依赖成环，等待出口可换位后重试')
            path.add(m);m=holds[m]['owner']
    return dict(waiting={**moved,**hold},transit=transit)

def transit_pending(robots,r):
    """Protect only the FINAL entry. Earlier visits by this car may leave."""
    q=r['queue']
    if not q or len(q)>3 and q[-1]['startPoint']!=q[-1]['endPoint']:return False
    goal=r['goal']
    if q[-1]['endPoint']!=goal:return False
    if not any(t['startPoint']!=goal and t['endPoint']==goal for t in q[:3]):return False
    return any(any(t['endPoint']==goal for t in other['controller']) or
               any(t['endPoint']==goal for t in (other['queue'][:-len(other['goalWait']['tail'])] if (other.get('goalWait') or {}).get('tail') else other['queue']))
               for other in robots.values() if other is not r and (other.get('goalWait') or {}).get('node',other['goal'])!=goal)

def final_entry(q,goal):
    return max(i for i,t in enumerate(q) if t['endPoint']==goal and t['startPoint']!=goal)


def fixed_approach_owners(scene):
    """Only occupancy from now to infinity can cut an approach.

    Use the same resources as Scene.conflicts, including projected area
    claims of a parked member. A live lock by itself is not a parking plan.
    """
    owners=defaultdict(set)
    def collect(rows):
        for key,start,end,owner in rows:
            if start<=0 and end==float('inf'):
                owners[key].add(owner)
    collect(scene.static)
    for n in scene.ids:
        v=scene.start[n]
        if v!=scene.ag[n]['endPoint'] or any(t!=v for t in scene.targets[n]):continue
        if any(a!=b for a,b,_ in scene.old[n]):continue
        # Issued actions end at v. Their released sources are finite windows.
        collect(scene.windows(n,scene.old[n]))
    points=defaultdict(set)
    for key,holders in owners.items():
        if key[0]=='station':points[key[1]].update(holders)
    for v,keys in scene.areas.items():
        for key in keys:
            if key in owners:points[v].update(owners[key])
    return points


def _approaches(scene,n,stops,blocked):
    """One flood from the last required stop instead of a search per bay."""
    if not reachable(scene,n,stops,blocked):return set()
    group=scene.ag[n]['groupName']
    start=stops[-1] if stops else scene.start[n]
    todo=[start];seen={start}
    while todo:
        a=todo.pop()
        for b in scene.graph.get((group,a),{}):
            if b in seen or b in blocked or b in scene.banned or (a,b) in scene.closed:continue
            seen.add(b);todo.append(b)
    return seen


def _bay_distances(scene,group,goal,avoid):
    from heapq import heappush,heappop
    reverse=defaultdict(list)
    for (g,a),edges in scene.graph.items():
        if g!=group or a in scene.banned or a in avoid:continue
        for b,length in edges.items():
            if b not in scene.banned and (a,b) not in scene.closed:
                reverse[b].append((a,length))
    queue=[(0.,goal)];dist={}
    while queue:
        length,v=heappop(queue)
        if v in dist:continue
        dist[v]=length
        for u,w in reverse[v]:
            if u not in dist:heappush(queue,(length+w,u))
    return dist


def _assign_bays(scene,hold,options,future,preferred,deadline,optional=False):
    """Backtrack only provisional choices. No published ticket or task is edited."""
    from time import monotonic
    chosen={}
    attempts=0
    def check_budget():
        if attempts>4096 or monotonic()>=deadline:
            if optional:raise TimeoutError
            raise ValueError('候补点组合搜索达到预算，尚未确认可行分配，保留原任务')

    def compatible(taken,previous,added):
        # Protect the approach to ordinary tasks and any known next job.
        # Other guards have their own filtered approaches. They may traverse
        # a future bay before it is occupied, subject to full time validation.
        for j in scene.ids:
            dest=preferred.get(j)
            if j in hold and not dest:continue
            goals=scene.targets[j]
            if dest:goals=goals+(dest,)
            if not reachable(scene,j,goals,taken-{chosen.get(j)}):return False
        # Rebuild earlier tails too. A later choice must not trap an earlier car.
        tails={}
        for j,v in chosen.items():
            tail=previous.get(j)
            if not tail or any(b==added for _,b,_ in tail):
                tail=onward(scene,j,v,hold[j]['goal'],future[j]|taken)
            if not tail:return False
            tails[j]=tail
        return tails

    def visit(taken,tails):
        nonlocal attempts
        check_budget()
        if len(chosen)==len(hold):return tails
        free={n:[v for v in row if v not in taken] for n,row in options.items() if n not in chosen}
        n=min(free,key=lambda j:(len(free[j]),j))
        if not free[n] or len(set().union(*free.values()))<len(free):return None
        for v in free[n]:
            attempts+=1
            check_budget()
            chosen[n]=v
            occupied=taken|{v}
            updated=compatible(occupied,tails,v)
            result=visit(occupied,updated) if updated else None
            if result:return result
            del chosen[n]
        return None

    try:tails=visit(set(),{})
    except TimeoutError:
        if optional:return None
        raise
    if optional and not tails:return None
    if not tails:raise ValueError('没有可同时使用且不阻断其他任务的候补点组合，保留原任务')
    return chosen,tails


def stage(data,hold,stops,preferred=None):
    from .model import Scene
    from time import monotonic
    if not hold:return
    deadline=monotonic()+.35
    scene=Scene(data,True)
    permanent=fixed_approach_owners(scene)
    neighbours=defaultdict(set)
    for (group,a),row in scene.graph.items():
        for b in row:
            if a!=b and a not in scene.banned and b not in scene.banned and (a,b) not in scene.closed:
                neighbours[group,a].add(b)
                neighbours[group,b].add(a)
    reserved=set(scene.start.values()) | set(scene.locks)
    reserved.update(t for goals in scene.targets.values() for t in goals)
    reserved.update(scene.areas)
    reserved.update(step[1] for n in scene.ids for step in scene.front[n])
    traffic={step[1] for n in scene.ids for step in scene.old[n]}
    for n in scene.ids:
        if n not in hold:traffic.update(b for a,b,d in scene.route(n) or ())
    preferred=preferred or {}
    options={};future={};distances={};durable={}
    # Other terminal stops may have become occupied by the time a guard
    # is released. Prefer tails that still work after those cars park.
    terminals={a['endPoint'] for m,a in scene.ag.items() if m not in hold and m not in preferred}
    for n in sorted(hold):
        item=hold[n]
        goal=item['goal']
        future[n]={v for m,v in preferred.items() if m!=n and v}
        key=(scene.ag[n]['groupName'],goal,frozenset(future[n]-{goal}))
        if key not in distances:distances[key]=_bay_distances(scene,*key)
        dist=distances[key]
        durable[n]=future[n]|(terminals-{goal})
        blocked=set(item.get('blockedPoints',()))
        blocked.update(pt for pt,owners in permanent.items() if owners-{n})
        # Constraints from this snapshot end at the barrier, never on its tail.
        access=_approaches(scene,n,stops[n],blocked)
        candidates=(access & dist.keys())-reserved-future[n]
        candidates.difference_update(item.get('excludedBays',()))
        group=scene.ag[n]['groupName']
        def rank(v):
            # A short detour to a quiet spur is preferable to parking at a junction.
            degree=len(neighbours[group,v])
            penalty=5. if v in traffic else 0.
            if item.get('routeWait') or item.get('resourceWait') or item.get('passage'):
                penalty+=(7. if v in traffic else 0.)+8.*max(0,degree-2)
            return dist[v]+penalty,dist[v],v
        options[n]=sorted((v for v in candidates if scene.valid_step(n,(v,v,1.))),key=rank)
        if not options[n]:
            if blocked and not (access & (dist.keys()-reserved)):
                raise ValueError(n+' 当前固定占用条件下无可达候补点，保留原任务')
            raise ValueError(n+' 未找到可达且不阻断其他任务的候补点，保留原任务')

    result=None
    if terminals:
        safe={}
        for n,row in options.items():
            key=(scene.ag[n]['groupName'],hold[n]['goal'],frozenset(durable[n]-{hold[n]['goal']}))
            if key not in distances:distances[key]=_bay_distances(scene,*key)
            safe[n]=[v for v in row if v in distances[key]]
        if all(safe.values()):
            result=_assign_bays(scene,hold,safe,durable,preferred,min(deadline,monotonic()+.12),optional=True)
    chosen,tails=result or _assign_bays(scene,hold,options,future,preferred,deadline)
    for n,item in hold.items():
        suffix=tails[n]
        item.update(node=chosen[n],distance=round(sum(t[2] for t in suffix),3),
                    tail=[list(t) for t in suffix])


def reachable(s,n,goals,blocked):
    start=s.start[n]
    group=s.ag[n]['groupName']
    for target in goals:
        todo=[start];seen={start}
        while todo and target not in seen:
            a=todo.pop()
            for b in s.graph.get((group,a),{}):
                if b in seen or b in blocked or b in s.banned or (a,b) in s.closed:continue
                seen.add(b);todo.append(b)
        if target not in seen:return False
        start=target
    return True

def stage_resources(data,existing,fixed):
    """An external owner has no verified departure. Stage outside its entire footprint."""
    from .model import Scene
    d=private_view(data,existing)
    s=Scene(d,True)
    blocked=defaultdict(set)
    for key,a,b,owner in s.static:
        if b!=float('inf') or a>0 or owner in s.lifts:continue
        if key[0]=='station':blocked[key[1]].add(owner)
        if key[0]=='area':
            for pt,keys in s.areas.items():
                if key in keys:blocked[pt].add(owner)
    hold={}
    for n in sorted(s.eligible-set(fixed)-set(existing)):
        a=s.start[n];g=s.ag[n]['endPoint']
        if a==g or s.locks.get(a)!=n:continue
        owners=blocked.get(g,set())-{n}
        # Do not take parking rights away from a moving member of the batch.
        owners={m for m in owners if m not in s.ag or
                (m in fixed and not s.old[m] and s.start[m]==s.ag[m]['endPoint'])}
        if not owners:continue
        points=sorted(pt for pt,holders in blocked.items() if holders-{n})
        hold[n]=dict(goal=g,node=a,owner=sorted(owners)[0],resourceWait=True,blockedPoints=points)
    if hold:
        stops={n:list(s.targets[n][:-1]) for n in s.ids}
        stage(d,hold,stops)
    return hold


def stage_passages(data, existing, fixed, departures):
    """Protect a compulsory intermediate stop until its current customer leaves."""
    if not departures:
        return {}
    from .model import Scene
    d=private_view(data,existing)
    s=Scene(d,True)
    parked={}
    for owner,next_stop in sorted(departures.items()):
        if owner not in s.ag or owner in existing or owner in s.lifts:continue
        gate=s.ag[owner]['endPoint']
        if not next_stop or gate==next_stop or not (s.front[owner] or s.old[owner]):continue
        if not s.valid(owner,s.old[owner]):continue
        for key,start,end,_ in s.windows(owner,s.old[owner]):
            if key==('station',gate) and end==float('inf'):
                parked[gate]=(owner,start)
    hold={}
    for n in sorted(s.eligible-set(fixed)-set(existing)):
        goal=s.ag[n]['endPoint']
        if s.front[n] or s.old[n] or s.start[n]==goal or s.targets[n]!=(goal,) or s.locks.get(s.start[n]) not in (None,n):continue
        path=s.route(n)
        if not path:continue
        for key,_,end,_ in s.windows(n,path):
            if key[0]!='station' or key[1] not in parked:continue
            gate=key[1]
            owner,arrival=parked[gate]
            if gate in (s.start[n],goal) or end<=arrival or s.route(n,key):continue
            hold[n]=dict(goal=goal,node=s.start[n],owner=owner,
                         passage=gate,blockedPoints=[gate])
            break
    if hold:
        stage(d,hold,{n:list(s.targets[n][:-1]) for n in s.ids},departures)
    return hold

def stage_blocked(data,existing,fixed,departures=None,*,retry=(),exclude=(),avoid=()):
    """Plan only an executable approach. Keep a closed barrier before the real tail."""
    from .model import Scene
    starts=stage_starts(data,existing,fixed)
    existing={**existing,**starts}
    d=private_view(data,existing)
    s=Scene(d,True)
    fresh={n for n in s.eligible-set(fixed)-set(existing)
           if not s.old[n] and not s.front[n] and s.start[n]!=s.ag[n]['endPoint']}
    if not fresh:return starts
    obstacles=fixed_approach_owners(s)
    hold={}
    for n in sorted(fresh):
        a=s.start[n];g=s.ag[n]['endPoint']
        if s.locks.get(a) not in (None,n) or not s.route(n):continue
        blocked={pt for pt,owners in obstacles.items() if owners-{n}}|set(avoid)
        if a in blocked:continue
        # If the complete business route remains open, give the ordinary solver
        # the first chance. Retry a staged prefix only on a verified failure.
        if n not in retry and (not blocked or reachable(s,n,s.targets[n],blocked)):continue
        if retry and n not in retry:continue
        gates=[b for _,b,_ in s.route(n) if b in blocked]
        owner=min(obstacles[gates[0]]-{n},default=None) if gates else None
        hold[n]=dict(goal=g,node=a,owner=owner,routeWait=True,
                     blockedPoints=sorted(blocked),excludedBays=sorted(exclude))
    if hold:
        stage(d,hold,{n:list(s.targets[n][:-1]) for n in s.ids},departures)
    return {**starts,**hold}

def stage_starts(data, existing, fixed=()):
    """Build an inactive task prefix, never grant a claim to somebody else's station."""
    from .model import Scene
    fixed=set(fixed)
    names=[r['robotName'] for r in data['agents']
           if r['robotName'] not in fixed and r['robotName'] not in existing
           and data['lockedStations'].get(r['startPoint']) not in (None,r['robotName'])
           and not data['navTaskQueueMap'].get(r['robotName'])
           and not data['runningTaskMap'].get(r['robotName'])]
    if not names:return {}
    scene=Scene(data,True)
    holds={}
    for n in names:
        a=scene.start[n]
        g=scene.ag[n]['endPoint']
        if n not in scene.eligible or n in scene.lifts or a==g:continue
        if n in scene.locks.values():raise ValueError(n+' 当前持锁位置与待启动起点不一致')
        route=scene.route(n)
        if not route or not scene.valid(n,route):
            raise ValueError(n+' 无合法启动后路径，请复核拓扑和禁行')
        holds[n]=dict(startWait=True,owner=scene.locks[a],goal=g,node=a,
                      tail=[list(t) for t in route],via=list(scene.targets[n][:-1]))
    return holds
