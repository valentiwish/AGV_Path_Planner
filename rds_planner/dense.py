"""Repair a partial, jointly reserved initial fleet plan. Only complete verified plans escape."""
from time import monotonic
from random import Random
from collections import defaultdict
from .reserve import search,distances

def dense(s,deadline,log,movable=None):
    # In recovery, all vehicles outside the trial keep their complete windows.
    # Never reassign an issued movement or an already completed vehicle.
    if movable is None:
        if not s.active or any(s.front.values()) or any(s.old.values()) or set(s.ids)!=s.eligible:return
        ids=list(s.ids)
    else:
        ids=sorted(set(movable))
        if not ids or not set(ids)<=s.eligible or any(s.front[n] for n in ids):return
    fixed=sorted(set(s.ids)-set(ids))
    rng=Random(log.get("seed",210))
    dist={n:distances(s,n) for n in ids}
    if any(s.start[n] not in dist[n][0] for n in ids):return
    plan={}
    pending=list(ids)
    rng.shuffle(pending)
    attempts=0;best=-1
    claims={}
    def intervals(n,p):
        return [(k,(a,b)) for k,a,b,_ in s.windows(n,p)]
    while monotonic()<deadline and attempts<max(12,s.cfg["trials"]*2):
        attempts+=1
        seed=pending[0]
        focus={s.start[seed],*s.targets[seed]}
        focus.update(s.graph[s.ag[seed]['groupName'],s.start[seed]])
        if plan:
            weights=[]
            for m in plan:
                hit=max([0]+[(6 if x[1]==s.start[seed] and a<90 else 2 if x[1] in focus else 0) for x,(a,b) in claims[m] if x[0]=='station'])
                weights.append((rng.random()*(1+hit),m))
            drop=[n for _,n in sorted(weights,reverse=True)[:rng.choice((2,4,6,8,10,14))]]
            for n in drop:plan.pop(n)
            pending+=drop
        guard=rng.choice((5.,12.,20.,35.,45.,75.))
        cal=defaultdict(list)
        for k,x,y,owner in s.static:cal[k].append((x,y))
        for n in plan:
            for k,t in claims[n]:cal[k].append(t)
        for n in fixed:
            for key,x,y,_ in s.windows(n,s.old[n]):cal[key].append((x,y))
        temps={}
        for n in pending:
            temps[n]=[(k,(0.,guard)) for k,a,b,_ in s.windows(n,())]
            for k,t in temps[n]:cal[k].append(t)
        failed=[]
        for n in pending:
            if monotonic()>=deadline:return
            for k,t in temps[n]:cal[k].remove(t)
            p=search(s,n,dist[n],set(),cal,deadline,escape=True)
            if p:
                plan[n]=p
                claims[n]=intervals(n,p)
                for k,t in claims[n]:cal[k].append(t)
            else:
                failed.append(n)
                for k,t in temps[n]:cal[k].append(t)
        if not failed:
            plan={**s.old,**plan}
            if not s.verify(plan,ids):return None
        if not failed:
            for field in ('attemptIds','best','placed','unplaced','bestMethod'):log.pop(field,None)
            log.update(order=list(plan),orderMethod='局部移除与重插',orderAttempts=attempts,temporarySeconds=guard,allowEscape=True)
            return plan
        if len(plan)>best:
            best=len(plan)
            from .clearance import checkpoint
            checkpoint(log,ids,plan,'dense')
            log.update(orderAttempts=attempts)
            checkpoint=plan.copy()

        elif len(plan)<best and rng.random()<.85:
            plan=checkpoint.copy()
            claims={n:intervals(n,p) for n,p in plan.items()}
            failed=[n for n in ids if n not in plan]
        rng.shuffle(failed)
        pending=failed


def recover_dense(scene,names,until,log):
    """Reinsert stuck suffixes within the pre-confirmation budget."""
    from copy import copy
    s=copy(scene)
    if len(s.ids)<41 or len(names)<12 or any(s.front[n] for n in names):return
    if s.cfg['maxwait']==360:
        s.cfg=dict(s.cfg,maxwait=900)
    info={}
    p=dense(s,until,info,names)
    if not p or monotonic()>=until:return
    log.update(waitCap=s.cfg['maxwait'],reinsertAttempts=info['orderAttempts'],
               recoveryMethod='高密度互锁 · 保留已发段和固定车，按剩余业务重插')
    return p
