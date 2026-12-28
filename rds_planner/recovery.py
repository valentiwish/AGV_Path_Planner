"""Joint reservation search for interlocked queues. All plans are checked against the original snapshot."""
from collections import defaultdict
from time import monotonic
from random import Random
from copy import copy
from .model import cost
from .reserve import search,distances

def observe(s,previous,stamp):
    """Real wait-for graph. Exclude issued motions and intentional wait slices."""
    edges={};since={};stuck=[]
    for n in sorted(s.eligible):
        if s.front[n] or not s.old[n]:continue
        a,b,_=s.old[n][0]
        owner=s.locks.get(b)
        if a==b or owner is None or owner==n:continue
        edges[n]=owner
        if owner in s.front and s.front[owner]:continue
        key=(n,a,b,owner)
        since[key]=previous.get(key,stamp)
        if stamp-since[key]>=3000:stuck.append(n)
    cycles=[]
    done=set()
    for n in edges:
        path=[]
        while n in edges and n not in done:
            path.append(n);done.add(n);n=edges[n]
        if n in path:cycles.append(path[path.index(n):])
    if not cycles and not stuck:return since,None
    return since,dict(cycles=cycles,stuck=stuck,edges=edges)

def job_keys(s):
    # Only ordering hints survive a reset. Never reuse a path or a lock window.
    return {n:[s.ag[n]['groupName'],s.start[n],list(s.targets[n]),s.priority[n]] for n in s.ids}

def initial_orders(s,base,previous,log):
    starts={v:n for n,v in s.start.items()}
    goals={a['endPoint']:n for n,a in s.ag.items()}
    before={n:set() for n in s.ids}
    for n in s.ids:
        for _,v,_ in base[n]:
            # Let a start owner leave first; reserve through traffic before
            # the final occupant parks on a station permanently.
            if v in starts and starts[v]!=n:before[n].add(starts[v])
            if v in goals and goals[v]!=n:before[goals[v]].add(n)
    pending=set(s.ids);order=[]
    while pending:
        n=min(pending,key=lambda i:(len(before[i]&pending),-sum(i in before[j] for j in pending),
                                    -s.priority[i],-cost(base[i]),i))
        pending.remove(n);order.append(n)
    log['dependencies']={n:sorted(v) for n,v in before.items() if v}
    log['dependencyOrder']=order
    if previous:
        keys=job_keys(s)
        prior=previous['order']
        if (len(set(prior))==len(prior) and set(prior)<=set(s.ids)
                and all(previous['jobs'].get(n)==keys[n] for n in prior)):
            added=[n for n in order if n not in prior]
            log['inherited']=len(prior)
            log['added']=added
            yield ('沿用上次成功顺序',added+prior,previous.get('guard',8.),previous.get('escape',False))
    yield ('起终点通行依赖',order,8.,False)
    yield ('短任务先行',sorted(s.ids,key=lambda n:cost(base[n])),8.,False)
    yield ('起终点依赖与临时让行',order,12.,True)

def joint(scene,ids,until,margin=0,attempts=28,order_seed=0,preferred=(),diagnostic=None):
    ids=set(ids)
    if not ids or not ids<=scene.eligible:return None
    s=copy(scene)
    s.cfg=dict(scene.cfg,gap=scene.cfg['gap']+margin)
    fixed=defaultdict(list)
    for k,x,y,n in s.static:fixed[k].append((x,y))
    for n in s.ids:
        if n not in ids:
            for k,x,y,_ in s.windows(n,s.old[n]):fixed[k].append((x,y))
    if monotonic()>=until:return None
    names=sorted(ids)
    dist={}
    for n in names:
        if monotonic()>=until:return None
        dist[n]=distances(s,n)
    rng=Random(order_seed)
    def orders():
        yield from preferred
        parking={n for n in names if any(n!=m and s.ag[n]['endPoint'] in s.targets[m][:-1] for m in names)}
        yield ('途经优先' if parking else '优先级',sorted(names,key=lambda n:(n in parking,-s.priority[n],-cost(s.old[n]),n)),0.,False)
        for i in range(attempts-1):
            yield ('变换排序与临时让行',rng.sample(names,len(names)),(8.,12.,20.,25.,40.,60.,15.)[i%7],True)
    def pull_out():
        from .joint_yield import construct
        remaining=until-monotonic()
        if remaining<.003:return None
        trial=construct(s,ids,min(until,monotonic()+min(.12,remaining*.7)),diagnostic)
        if trial and scene.verify(trial,ids):return trial
        return None
    attempted=False
    for index,(label,order,guard,escape) in enumerate(orders()):
        if index==4:
            attempted=True
            coordinated=pull_out()
            if coordinated:return coordinated
        if monotonic()>=until:return None
        todo=list(order);placed=[]
        if diagnostic is not None:
            diagnostic['orderAttempts']=diagnostic.get('orderAttempts',0)+1
        plan=s.old.copy()
        cal=defaultdict(list,{k:v.copy() for k,v in fixed.items()})
        temporary={}
        for n in names:
            claims=[]
            # Account for all other controllers before changing any suffix.
            for k,x,y,_ in s.windows(n,()):
                if y==float('inf'):y=max(guard,cost(s.front[n])-s.progress[n]+s.cfg['gap'])
                interval=(x,y)
                claims.append((k,interval));cal[k].append(interval)
            temporary[n]=claims
        while todo and monotonic()<until:
            for n in todo:
                if monotonic()>=until:return None
                for k,interval in temporary[n]:cal[k].remove(interval)
                path=search(s,n,dist[n],set(),cal,min(until,monotonic()+.034),escape=escape)
                if path:break
                for k,interval in temporary[n]:cal[k].append(interval)
            else:break
            plan[n]=path;todo.remove(n);placed.append(n)
            for k,x,y,_ in s.windows(n,path):cal[k].append((x,y))
        if not todo and s.verify(plan,ids) and scene.verify(plan,ids):
            if diagnostic is not None:
                for field in ('attemptIds','best','placed','unplaced','bestMethod'):diagnostic.pop(field,None)
                diagnostic.update(order=placed,orderMethod=label,temporarySeconds=guard,allowEscape=escape)
            return plan
        if diagnostic is not None and todo:
            from .clearance import checkpoint
            checkpoint(diagnostic,names,placed,'joint')
    return None if attempted else pull_out()
