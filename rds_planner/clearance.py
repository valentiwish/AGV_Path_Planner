"""Spatial clearance followed by time-window placement, before scope confirmation."""
from collections import defaultdict
from heapq import heappop, heappush
from math import ceil, inf
from random import Random
from time import monotonic
from .lift import seconds
from .model import cost, project

def checkpoint(log,names,placed,method):
    # The count and both lists must describe the SAME completed attempt.
    names=set(names)
    included=names.intersection(placed)
    if log.get('attemptIds')==sorted(names) and log.get('best',-1)>=len(included):return
    log.update(attemptIds=sorted(names),best=len(included),placed=sorted(included),
               unplaced=sorted(names-included),bestMethod=method)

class Retry(Exception):
    pass

def inversions(graph,starts,goal,obstructed=False):
    adj=defaultdict(set)
    for u,row in graph.items():
        for v in row:
            adj[u].add(v);adj[v].add(u)
    seen=set()
    for root in sorted(adj):
        if len(adj[root])==2:continue
        for v in sorted(adj[root]):
            if v in seen or len(adj[v])!=2:continue
            prev=root;inside=[]
            while len(adj[v])==2 and v not in seen:
                seen.add(v);inside.append(v)
                prev,v=v,next(iter(adj[v]-{prev}))
            if obstructed and len(adj[root])==1:inside.insert(0,root)
            if obstructed and len(adj[v])==1:inside.append(v)
            index={x:i for i,x in enumerate(inside)}
            pairs=sorted((index[a],index[goal[n]]) for n,a in starts.items()
                         if a in index and goal[n] in index)
            # A fixed car can turn a through road into a cul-de-sac.
            # Entrants destined deeper than a resident must enter first.
            outside=[index[goal[n]] for n,a in starts.items() if a not in index and goal[n] in index]
            throat=(len(adj[root])==1 and any(i<j for i in outside for _,j in pairs)
                    or len(adj[v])==1 and any(i>j for i in outside for _,j in pairs))
            if (obstructed and throat) or any(a[1]>b[1] for a,b in zip(pairs,pairs[1:])):
                yield inside,root,v

def clear_routes(s,names,deadline,log):
    names=sorted(set(names))
    if (not names or not set(names)<=s.eligible or
        any(s.targets[n]!=(s.ag[n]['endPoint'],) for n in names)):return
    goal={n:s.targets[n][0] for n in names}
    starts={n:s.start[n] for n in names}
    targets=set(goal.values())
    if len(set(starts.values()))!=len(names) or len(targets)!=len(names):return
    fixed=set(s.ids)-set(names)
    free0=defaultdict(lambda:-inf)
    unavailable=set(s.banned)
    for key,lo,hi,owner in s.static:
        free0[key]=max(free0[key],hi)
    for n in s.ids:
        for key,lo,hi,_ in s.windows(n,s.old[n] if n in fixed else ()):
            if hi==inf and n not in fixed:continue
            free0[key]=max(free0[key],hi)
    unavailable.update(k[1] for k,t in free0.items() if k[0]=='station' and t==inf)
    unavailable.update(v for v,keys in s.areas.items() if any(free0.get(k)==inf for k in keys))
    if unavailable.intersection(targets|set(starts.values())):return
    graph=defaultdict(dict)
    for (group,u),row in s.graph.items():
        if u in unavailable:continue
        graph[group][u]={v:d for v,d in row.items() if v not in unavailable and (u,v) not in s.closed}
    roads={n:graph[s.ag[n]['groupName']] for n in names}
    rng=Random(log.get('seed',210))
    gap=s.cfg['gap']
    cap=900 if len(s.ids)>=41 and s.cfg['maxwait']==360 else s.cfg['maxwait']
    def path(n,dest,blocked):
        src=loc[n]
        prev={src:None};best={src:0};heap=[(0,src)]
        while heap:
            t,u=heappop(heap)
            if t!=best[u]:continue
            if u==dest:
                out=[]
                while u!=src:out.append(u);u=prev[u]
                return out[::-1]
            for v,d in roads[n].get(u,{}).items():
                if v in blocked or v==s.avoid_goals.get(n):continue
                dt=t+seconds(u,v,d)+(penalty if v in at else 0)
                if dt<best.get(v,inf):
                    best[v]=dt;prev[v]=u;heappush(heap,(dt,v))
    def siding(n,blocked,avoid):
        # A chain may include different groups. Each displaced car must
        # possess every directed edge of its own part of the chain.
        src=loc[n]
        queue=[(src,n)];prev={src:None}
        for u,driver in queue:
            if u not in at and u not in avoid:
                out=[]
                while u!=src:out.append(u);u=prev[u]
                return out[::-1]
            for v in roads[driver].get(u,{}):
                if v not in prev and v not in blocked and v!=s.avoid_goals.get(driver):
                    queue.append((v,at.get(v,driver)));prev[v]=u
    def move(n,row):
        if not row:return
        u=loc[n];a=u;leg=[]
        for b in row:
            if b in at:raise Retry
            leg.append((a,b,roads[n][a][b]));a=b
        claims=project(n,leg,u,0.,0,s.areas)
        now=clock[n]
        delay=int(bool(routes[n] or s.front[n]))
        for key,x,y,_ in claims:
            if key==('station',u) or key in s.areas.get(u,()):continue
            if free.get(key,-inf)>-inf:
                if free[key]==inf:raise Retry
                delay=max(delay,ceil(free[key]+gap-x-now-1e-8))
        if delay:
            if u in s.shafts or not s.valid_step(n,(u,u,1.)):raise Retry
            waits[n]+=delay
            if waits[n]>max(900,cap) or (cap!=360 and waits[n]>cap):raise Retry
            routes[n].extend([(u,u,1.)]*delay)
        now+=delay
        for key,x,y,_ in claims:
            if y!=inf:free[key]=max(free.get(key,-inf),now+y)
        clock[n]=now+cost(leg)
        routes[n].extend(leg)
        del at[u];loc[n]=a;at[a]=n
    def clear(n,row):
        avoid=set(row)|{loc[n]}
        blocked=settled|{loc[n]}
        for u in reversed(row):
            if u not in at:continue
            if u in settled:return False
            branch=siding(at[u],blocked,avoid|targets) or siding(at[u],blocked,avoid)
            if not branch:return False
            chain=[u]+branch
            end=len(chain)
            for i in range(len(chain)-2,-1,-1):
                if chain[i] in at:
                    move(at[chain[i]],chain[i+1:end])
                    end=i+1
        return True
    same_group=len({s.ag[n]['groupName'] for n in names})==1
    corridors=list(inversions(roads[names[0]],starts,goal,bool(unavailable))) if same_group else []
    if corridors:log['invertedCorridors']=[row for row,_,_ in corridors]
    owners={v:n for n,v in goal.items()}
    def cross(row,left,right):
        split=rng.randrange(1,len(row)) if attempt else len(row)//2
        if len(roads[names[0]].get(left,{}))<2:split=0
        elif len(roads[names[0]].get(right,{}))<2:split=len(row)
        elif attempt%5==1:split=rng.choice((0,len(row)))
        halves=[(row[:split],left),(row[split:][::-1],right)]
        if attempt%2:halves.reverse()
        region=set(row)
        # Empty a corridor toward both exits. Never park on a throat.
        settled.update(region)
        for half,fork in halves:
            for j,u in enumerate(half):
                if u not in at:continue
                n=at[u]
                approach=half[:j][::-1]+[fork]
                if any(b not in roads[n].get(a,{}) for a,b in zip([u]+approach,approach)):raise Retry
                avoid=region|targets|{left,right}
                graph=roads[n]
                queue=[(fork,[])];seen=region|{fork}
                for a,branch in queue:
                    if a not in avoid and a not in at and (attempt%3 or len(graph.get(a,{}))<3):break
                    for b in graph.get(a,{}):
                        if b not in seen:queue.append((b,branch+[b]));seen.add(b)
                else:raise Retry
                out=approach+branch
                if not clear(n,out):raise Retry
                move(n,out)
        for half,fork in halves:
            for j in reversed(range(len(half))):
                if half[j] not in owners:continue
                n=owners[half[j]]
                approach=path(n,fork,settled)
                if approach is None or not clear(n,approach):raise Retry
                entry=half[:j+1]
                if any(b not in roads[n].get(a,{}) for a,b in zip([fork]+entry,entry)):raise Retry
                move(n,approach+entry)
                pending.remove(n);order.append(n)
    best=None;value=inf
    for attempt in range(s.cfg['trials']):
        if monotonic()>=deadline:break
        log['clearanceAttempts']=attempt+1
        loc=starts.copy();at={v:n for n,v in loc.items()}
        free=dict(free0);settled=set()
        routes={n:[] for n in names};waits=defaultdict(int)
        clock={n:cost(s.front[n])-s.progress[n] for n in names}
        pending=names[:];rng.shuffle(pending);order=[]
        penalty=rng.choice((20,50,80,160))
        try:
            if corridors and attempt%4!=3:
                for corridor in corridors:cross(*corridor)
            sealed=settled.copy()
            for turn in range(10):
                for n in pending[:]:
                    if monotonic()>=deadline:return best
                    u=loc[n];v=goal[n]
                    if u!=v:
                        row=path(n,v,((targets-{v})|sealed) if attempt%7==6 else settled)
                        if not row or (not turn and attempt%2 and any(x in at for x in row)):continue
                        if not clear(n,row):
                            # The opposed vehicle cannot pass us. Back out beyond
                            # the first fork and keep its exit clear for the next pass.
                            cur=u;prev=row[0];chain={u}
                            while len(roads[n].get(cur,{}))==2:
                                other=set(roads[n][cur])-{prev}
                                if len(other)!=1:break
                                nxt=next(iter(other))
                                if nxt in chain:break
                                prev,cur=cur,nxt;chain.add(cur)
                            escape=siding(n,settled|set(row),chain|targets)
                            if escape and clear(n,escape):move(n,escape)
                            continue
                        move(n,row)
                    if not routes[n]:routes[n].append((v,v,1.))
                    pending.remove(n);order.append(n)
                    if attempt%4==2:settled.add(v)
                pending=[m for m in names if loc[m]!=goal[m] or not routes[m]]
                if not pending:break
                rng.shuffle(pending)
            if pending:
                checkpoint(log,names,set(names)-set(pending),'clearance')
                continue
            plan={**s.old,**{n:tuple(q) for n,q in routes.items()}}
            # A spatial ordering is a draft only. Refit costly legs against
            # all other fixed windows, before enforcing the actual wait cap.
            if max(waits.values(),default=0)>cap:
                if not retime(s,plan,names,deadline,cap,True):
                    from copy import copy
                    from .dense import dense
                    overdue=[n for n in names if sum(d for a,b,d in plan[n] if a==b)>cap]
                    if not overdue or any(s.front[n] for n in overdue):continue
                    trial=copy(s)
                    trial.old=plan
                    plan=dense(trial,min(deadline,monotonic()+.035),{},overdue)
                    if not plan:continue
            if s.verify(plan,names) and monotonic()<deadline:
                times=[cost(plan[n]) for n in names]
                quality=max(times)+sum(times)/len(times)
                if quality<value:
                    if best is None:deadline=min(deadline,monotonic()+.030)
                    best=plan;value=quality
                    log.update(order=list(dict.fromkeys(order)),orderMethod='单通道退让与分段预约',waitCap=cap,
                               clearanceMoves=sum(a!=b for n in names for a,b,d in plan[n]))
                if max(times)<180:break
        except Retry:
            continue
    return best

def retime(s,plan,names,deadline,cap,required=False):
    from .reserve import search,distances
    cal=defaultdict(list)
    for k,x,y,_ in s.static:cal[k].append((x,y))
    for n in s.ids:
        for k,x,y,_ in s.windows(n,plan[n]):cal[k].append((x,y))
    delays={n:sum(d for a,b,d in plan[n] if a==b) for n in names}
    for n in sorted(names,key=lambda n:(-delays[n],n)):
        if monotonic()>=deadline:return not required
        if delays[n] <= (cap if required else 4):break
        for k,x,y,_ in s.windows(n,plan[n]):cal[k].remove((x,y))
        q=search(s,n,distances(s,n),set(),cal,deadline,escape=True)
        if q and cost(q)<cost(plan[n]) and s.valid(n,q):
            plan[n]=q
        elif required:return False
        for k,x,y,_ in s.windows(n,plan[n]):cal[k].append((x,y))
    return True
