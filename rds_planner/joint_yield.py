"""Bounded joint pull-out search. Bays are internal waypoints, never wire goals."""
from collections import defaultdict
from heapq import heappop, heappush
from itertools import count
from math import ceil, inf
from time import monotonic
from .model import cost


def dependencies(s, base):
    owners=defaultdict(set)
    for n in s.eligible:
        if n not in getattr(s,'guards',{}):
            owners[s.ag[n]['endPoint']].add(n)
    return {(n,m) for n in s.eligible for a,b,d in base[n] if a!=b
            for m in owners.get(b,()) if n!=m}


def route(s,n,start,goals,avoid,until):
    """Shortest legal walk through outstanding stops, avoiding stationary peers."""
    group=s.ag[n]['groupName']
    out=[]
    for target in goals:
        if target==start:continue
        if target in avoid or target in s.banned:return None
        pq=[(0.,start)];seen={start:0.};prev={}
        while pq:
            if monotonic()>=until:return None
            t,v=heappop(pq)
            if v==target:break
            if t>seen[v]:continue
            for b,d in s.graph.get((group,v),{}).items():
                if b in avoid or b in s.banned or (v,b) in s.closed:continue
                if t+d<seen.get(b,inf):
                    seen[b]=t+d;prev[b]=(v,b,d);heappush(pq,(t+d,b))
        if target not in prev:return None
        v=target;leg=[]
        while v!=start:
            edge=prev[v];leg.append(edge);v=edge[0]
        out.extend(reversed(leg));start=target
    return tuple(out)


def construct(s,ids,until,log):
    """Try local permutations of moves into distinct bays and back to final stops."""
    if not s.cfg['allow_return'] or len(ids)<2 or monotonic()>=until:return None
    ids=set(ids)
    base=s.old.copy()
    for n in sorted(ids):
        if not base[n] or n in s.invalid:
            base[n]=s.route(n)
            if not base[n] or monotonic()>=until:return None
    links=[pair for pair in dependencies(s,base) if set(pair)<=ids]
    if not links:return None
    bad=s.conflicts(base)
    group={v for _,_,i,j,*_ in bad for v in (i,j) if v in ids}
    if not any(group.intersection(pair) for pair in links):return None
    # Only pull out members of a coupled, editable conflict. All other queues
    # and all controller prefixes stay present during every verification.
    for _ in range(len(ids)):
        old=len(group)
        for pair in links:
            if group.intersection(pair):group.update(pair)
        if old==len(group):break
    if len(group)<2 or group.intersection(getattr(s,'guards',{})):return None
    names=sorted(group)
    goals={n:s.ag[n]['endPoint'] for n in names}
    if len(set(goals.values()))!=len(names):return None
    fixed={k[1] for k,a,b,owner in s.static if k[0]=='station' and b==inf and owner not in group}
    reserved=set(s.locks)|set(s.areas)|fixed|s.banned|set(s.start.values())
    for n in s.ids:
        reserved.add(s.ag[n]['endPoint'])
        reserved.update(s.targets[n])
        reserved.update(v for a,v,d in s.front[n])
    # Explore branches near the contested corridor, including those beyond a goal.
    spine={v for n in names for a,v,d in base[n] if a!=v}|{s.start[n] for n in names}
    hubs={goals[m] for n,m in links if n in group}
    bays={}
    for n in names:
        group_name=s.ag[n]['groupName']
        # Rank by directed outward and return distance. Do not scan the whole
        # floor for every move. A branch up to two edges away is also usable.
        pool=set()
        frontier=hubs|{goals[n]}
        for depth in range(3):
            nxt={w for u in frontier for w in s.graph.get((group_name,u),{})
                 if w not in s.banned and (u,w) not in s.closed}
            pool.update(nxt-reserved-spine)
            frontier=nxt
        options=[]
        for v in sorted(pool):
            if monotonic()>=until:return None
            if not s.valid_step(n,(v,v,1.)):continue
            back=route(s,n,v,[goals[n]],fixed,until)
            into=route(s,n,s.start[n],list(s.targets[n][:-1])+[v],fixed,until)
            if back and into:options.append((cost(into)+cost(back),v))
        bays[n]=[v for _,v in sorted(options)[:6]]
    if not any(bays.values()):return None
    # Each move either reaches a bay once or makes the final approach.
    # A robot may traverse its own destination before finishing. The time
    # windows, not the order of the vertex names, distinguish the two visits.
    start={n:s.start[n] for n in names}
    prefix={n:max(0.,cost(s.front[n])-s.progress[n]) for n in names}
    serial=count();heap=[];visited={}
    def push(plan,positions,done,parked,t,steps):
        key=tuple((positions[n],n in done,n in parked) for n in names)
        if visited.get(key,inf)<=t:return
        visited[key]=t
        heappush(heap,(-len(done),len(steps),t,next(serial),plan,positions,done,parked,steps))
    push({**base,**{n:() for n in names}},start,set(),{},0.,[])
    explored=0
    while heap and monotonic()<until and explored<min(512,s.cfg['limit']):
        _,_,cursor,_,plan,pos,done,parked,steps=heappop(heap)
        explored+=1
        if len(done)==len(names):
            if parked and s.verify(plan,ids):
                if log is not None:
                    for field in ('attemptIds','best','placed','unplaced','bestMethod'):log.pop(field,None)
                    log.update(orderMethod='多车联合让行',order=list(dict.fromkeys([r['robot'] for r in steps]+sorted(ids))),
                               jointYield=dict(robots=names,bays=parked,sequence=steps,states=explored))
                return plan
            continue
        for n in names:
            if n in done:continue
            avoid=fixed|{v for m,v in pos.items() if m!=n}
            start_at=prefix[n]+cost(plan[n])
            pause=max(0,ceil(cursor+s.cfg['gap']-start_at-1e-8)) if steps else 0
            if pause and not s.valid_step(n,(pos[n],pos[n],1.)):continue
            if pause+sum(d for a,b,d in plan[n] if a==b)>s.cfg['maxwait']:continue
            for v in [goals[n]]+([] if n in parked else bays[n]):
                if monotonic()>=until:return None
                final=v==goals[n]
                if v in avoid or v==pos[n]:continue
                stops=[] if n in parked else list(s.targets[n][:-1])
                leg=route(s,n,pos[n],stops+[v],avoid,until)
                if not leg:continue
                entry=plan[n]+((pos[n],pos[n],1.),)*pause+leg
                if final and not s.valid(n,entry):continue
                current={**plan,n:entry}
                if s.conflicts(current):continue
                action=dict(robot=n,point=v,kind='finish' if final else 'yield')
                push(current,{**pos,n:v},done|{n} if final else done,
                     parked if final else {**parked,n:v},start_at+pause+cost(leg),steps+[action])
    return None
