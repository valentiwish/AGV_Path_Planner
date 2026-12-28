"""Priority-based space-time search using WiFi lock intervals, for autonomous starts."""
from collections import defaultdict
from math import inf,ceil
from heapq import heappop,heappush
from itertools import count
from time import monotonic
from .model import cost
from .lift import seconds

def distances(s,n):
    # Reverse directed shortest times give lower bounds through ordered targets.
    incoming=defaultdict(list)
    for (group,a),row in s.graph.items():
        if group!=s.ag[n]['groupName'] or a in s.banned:continue
        for b,d in row.items():
            if b!=s.avoid_goals.get(n) and b not in s.banned and (a,b) not in s.closed:incoming[b].append((a,seconds(a,b,d)))
    tables=[defaultdict(float)]
    for goal in reversed(s.targets[n]):
        # An unreachable remaining leg invalidates the whole proposed suffix.
        if len(tables)>1 and goal not in tables[-1]:
            return [{} for _ in s.targets[n]] + [defaultdict(float)]
        base=tables[-1][goal]
        q=[(base,goal)];best={goal:base}
        while q:
            c,v=heappop(q)
            if c>best[v]:continue
            for u,w in incoming[v]:
                if c+w<best.get(u,inf):
                    best[u]=c+w;heappush(q,(c+w,u))
        tables.append(best)
    return tables[::-1]

def search(s,n,dist,blocked,cal,until,escape=False):
    group=s.ag[n]['groupName']
    goals=s.targets[n];gap=s.cfg['gap']
    start=s.start[n]
    yield_goal=bool(s.cfg['allow_return'] and n in s.eligible
                    and n not in getattr(s,'guards',{}))
    if yield_goal:escape=True
    if not goals or any(a==b for a,b in zip((start,)+goals,goals)):return None
    safe={}
    def intervals(v):
        if v not in safe:
            prev=0;out=[]
            station=('station',v)
            slots=list(cal.get(station,()))
            for key,x,y,owner in s.static:
                if key==station and owner==n and (x,y) in slots:slots.remove((x,y))
            for region in s.areas.get(v,()):
                reserved=list(cal.get(region,()))
                for key,x,y,owner in s.static:
                    if key==region and owner==n and (x,y) in reserved:reserved.remove((x,y))
                slots.extend(reserved)
            for a,b in sorted(slots):
                if a-gap>prev:out.append((prev,a-gap))
                prev=max(prev,b+gap)
            if prev<inf:out.append((prev,inf))
            safe[v]=out
        return safe[v]
    root=intervals(start)
    if not root or root[0][0]>0:return None
    seq=count();seen={}
    t=early=later=0.
    for idx,(a,b,d) in enumerate(s.front[n]):
        done=0 if idx else s.progress[n]
        if a==b:
            t+=d-done;early=later=t
        else:
            early,later=later,t+max(0.,(.30*d if d else seconds(a,b,d))-done)
            d=seconds(a,b,d)
            t+=d-done
    if root[0][1]<t:return None
    # Store one parent link per candidate. Expand waits into controller
    # steps only for the winning path, not for every node on the frontier.
    bits={start:1}
    queue=[(0,next(seq),start,0,0,t,early,later,0,None,1)]
    while queue and monotonic()<until:
        _,_,a,j,k,t,early,later,wait,path,visited=heappop(queue)
        # A limited number of non-dominated labels per safe interval.
        key=(a,j,k)
        if seen.get(key,inf)<=t:continue
        seen[key]=t
        end=intervals(a)[k][1]
        if j==len(goals):
            if end==inf:
                steps=[]
                while path is not None:
                    path,u,v,length,pause=path
                    steps.append((u,v,length))
                    if pause:steps.extend([(u,u,1.)]*pause)
                return tuple(reversed(steps))
            continue
        for b,d in s.graph[group,a].items():
            # For a deadlock a temporary pull-out may be necessary. The seen
            # table still forbids returning to the same goal stage/safe interval.
            if not escape:
                if b not in bits:bits[b]=1<<len(bits)
                if visited & bits[b]:continue
            if b==s.avoid_goals.get(n) or b in blocked or b in s.banned or (a,b) in s.closed:continue
            if not s.cfg['allow_return'] and b==goals[-1] and goals[j]!=b:continue
            target_step=j+int(b==goals[j]);h=dist[target_step].get(b,0 if target_step==len(goals) else inf)
            if h==inf:continue
            length=d
            d=seconds(a,b,d)
            lane=sorted(cal.get(('lane',min(a,b),max(a,b)),()))
            for idx,(lo,hi) in enumerate(intervals(b)):
                if hi<t+d:continue
                step=target_step
                if step==len(goals) and hi<inf:
                    # A finite interval permits transit but cannot certify final parking.
                    if not yield_goal:continue
                    step=j
                # An explicit stop prevents prefetch over the stop boundary.
                w=0 if early>=lo else max(1,ceil(lo-t-1e-8))
                for x,y in lane:
                    if t+w+d+gap<=x+1e-8:break
                    if t+w<y+gap-1e-8:w=max(w,ceil(y+gap-t-1e-8))
                if w and (a in s.shafts or not s.valid_step(n,(a,a,1.))):continue
                depart=t+w;arrive=depart+d;release=depart+.3*d if length else arrive
                if wait+w>s.cfg['maxwait'] or release>end+1e-8:break
                if arrive>hi+1e-8 or seen.get((b,step,idx),inf)<=arrive:continue
                nxt=(path,a,b,length,w)
                mask=0 if escape else (bits[b] if step!=j else visited|bits[b])
                heappush(queue,(arrive+h,next(seq),b,step,idx,arrive,depart if w else later,release,wait+w,nxt,mask))
    return None

def construct(s,base,deadline,previous=None,log=None):
    if not s.active:return None
    if len({a['endPoint'] for a in s.ag.values()})!=len(s.ids):return None
    from .recovery import initial_orders,joint
    if log is None:log={}
    movable=set(s.ids) & s.eligible
    if not movable:return None
    def orders():
        for label,order,guard,escape in initial_orders(s,base,previous,log):
            yield label,[n for n in order if n in movable],guard,escape
    log['jointWithPrefixes']=any(s.front.values()) or any(s.old.values())
    return joint(s,movable,deadline,preferred=orders(),diagnostic=log,attempts=s.cfg['trials'])

def repair_subset(s,ids,deadline,log=None):
    p=s.old.copy()
    cal=defaultdict(list)
    for key,x,y,owner in s.static:cal[key].append((x,y))
    for n in s.ids:
        if n not in ids:
            for key,x,y,_ in s.windows(n,p[n]):cal[key].append((x,y))
    parking={n for n in ids if any(n!=m and s.ag[n]['endPoint'] in s.targets[m][:-1] for m in ids)}
    order=sorted(ids,key=lambda n:(n in parking,-s.priority[n],n))
    placed=[n for n in s.ids if n not in ids]
    for n in order:
        if monotonic()>=deadline:
            if log is not None:log['localTimeout']=True
            return None
        path=search(s,n,distances(s,n),set(),cal,deadline)
        if not path:
            if log is not None:
                # Show observed overlaps, not a claim of proven infeasibility.
                pairs=[]
                for _,res,i,j,*_ in s.conflicts(p):
                    if n not in (i,j):continue
                    other=j if i==n else i
                    if other not in placed:continue
                    row=[other,' → '.join(map(str,res[1:]))]
                    if row not in pairs:pairs.append(row)
                    if len(pairs)>=5:break
                log['localFailure']=dict(robot=n,start=s.start[n],conflicts=pairs,
                                         timeout=monotonic()>=deadline)
            return None
        p[n]=path
        placed.append(n)
        for key,x,y,_ in s.windows(n,path):cal[key].append((x,y))
    if not s.verify(p,ids):return None
    if log is not None:log.update(order=placed,orderMethod='保留非候选路径，按优先级预约')
    return p

