"""Read-only passive feasibility search. No transport or controller access."""
from time import monotonic
from .iterate import solve,occupancy
from .recovery import joint
from .model import same_steps

def rebase(scene,ids,witness):
    """Use current fixed queues. Only consume an exact, already-issued prefix."""
    before,plan=witness
    if not set(ids)<=scene.eligible:return None
    candidate=scene.old.copy()
    for n in ids:
        old=before[n]
        k=len(old)-len(scene.old[n])
        if k<0 or not same_steps(old[k:],scene.old[n]):return None
        if same_steps(plan[n][:k],old[:k]):
            candidate[n]=plan[n][k:]
        else:
            # Only reconnect at the real boundary after the issued prefix.
            # Never undo a command. Remaining mission order is checked below.
            tail=next((plan[n][i:] for i,step in enumerate(plan[n])
                       if step[0]==scene.start[n] and scene.valid(n,plan[n][i:])),None)
            if not tail:return None
            candidate[n]=tail
    return candidate if scene.verify(candidate,ids) else None

def validate(s,predicted,log,end):
    """Try a small cover, its blockers, then larger editable sets within budget."""
    if log.get('waitReview'):
        return trim_traffic(s,[],s.old,log,min(end,monotonic()+.045),log['waitReview'])
    base=set(predicted)
    rescue=log.get('rescue') or {}
    incident={n for _,_,a,b,*_ in s.conflicts(s.old) for n in (a,b)} & s.eligible
    incident.update(set(rescue.get('edges',{})) & s.eligible)
    dense=len(s.ids)>=15 or bool(rescue)
    seen=set()
    blockers=set(log.get('priorBlockers',[]))
    order=log.get('level',0)+rescue.get('attempt',1)-1
    def attempt(names,kind,duration,margin=0.,restart=0):
        names=sorted(names)
        key=tuple(names),kind,margin,restart
        if key in seen or monotonic()>=end:return
        seen.add(key)
        until=min(end,monotonic()+duration)
        current=s
        if len(s.ids)>=41 and s.cfg['maxwait']==360 and log.get('checked',0)>0:
            from copy import copy
            current=copy(s)
            current.cfg=dict(s.cfg,maxwait=900)
            log['waitCap']=900
        if kind=='joint':
            info={}
            plan=joint(current,names,until,margin=margin,attempts=s.cfg['trials'],
                       order_seed=order+restart,diagnostic=info)
        else:
            plan,info=solve(current,names,until,limit=s.cfg['preview'],improve=False)
        blockers.update(set(info.get('blockers',[])) & s.eligible)
        changed={n for n in names if plan and plan[n]!=s.old[n]}
        ok=bool(changed and s.verify(plan,changed))
        log['checked']+=1
        log['trials'].append(dict(ids=names,kind=kind,margin=margin,
            status='FEASIBLE' if ok else 'UNKNOWN',blockers=info.get('blockers',[]),
            iterations=info.get('iterations',info.get('orderAttempts',0))))
        if not ok:return
        if info.get('jointYield'):
            log.update(jointYield=info['jointYield'],strategy='多车联合让行')
        # Minimize over two choices per car (old or trial queue), not over
        # all possible routes. Keep the verified incumbent on timeout.
        if len(changed)>max(1,log['lower']) and monotonic()<end:
            changed,plan=compact(s,changed,plan,rescue,min(end,monotonic()+.025))
        return sorted(changed),plan

    def trials():
        if dense:yield attempt(base,'joint',.055,.95)
        # A highly coupled, stationary knot can defeat every full ordering.
        # Repair the partial schedule, then confirm only verified changes.
        if len(s.ids)>=41 and len(base)>=12 and not any(s.front.values()):
            from .dense import recover_dense
            groups=[base]
            related=base|incident|blockers
            if related!=base:groups.append(related)
            if groups[-1]!=s.eligible:groups.append(s.eligible)
            for names in groups:
                if monotonic()>=end:return
                trial_end=min(end,monotonic()+(.78 if names==s.eligible else .18))
                p=recover_dense(s,names,trial_end,log)
                log['checked']+=1
                log['trials'].append(dict(ids=sorted(names),kind='reinsert',
                    status='FEASIBLE' if p else 'UNKNOWN',iterations=log.get('reinsertAttempts',0)))
                if p:
                    changed={n for n in names if p[n]!=s.old[n]}
                    changed,p=compact(s,changed,p,rescue,min(end,monotonic()+.025))
                    if changed and s.verify(p,changed):yield sorted(changed),p
        if log.get('level',0):
            related=base|incident|blockers
            linked={k for n in related for k,_,_,_ in s.windows(n,s.old[n])}
            peers={n for n in s.eligible-related if any(k in linked for k,_,_,_ in s.windows(n,s.old[n]))}
            yield attempt(related,'joint',.075,0.)
            if peers:yield attempt(related|peers,'joint',.16,.3)
        yield attempt(base,'local',.080 if dense else .13)
        if blockers-base:yield attempt(base|blockers,'joint',.060,.3)
        related=base|incident|blockers
        for group in (base,related):
            yield attempt(group,'joint',.065,.3)
            yield attempt(group,'joint',.05)
        yield attempt(related,'local',.065)
        if monotonic()<end and len(s.eligible)>=3:
            from .clearance import clear_routes
            hint={}
            p=clear_routes(s,s.eligible,min(end,monotonic()+.35),hint)
            log['checked']+=1
            log['trials'].append(dict(ids=sorted(s.eligible),kind='clearance',
                status='FEASIBLE' if p else 'UNKNOWN',iterations=hint.get('clearanceAttempts',0)))
            if p:
                changed={n for n in s.eligible if p[n]!=s.old[n]}
                changed,p=compact(s,changed,p,rescue,min(end,monotonic()+.025))
                if changed and s.verify(p,changed):
                    log.update(strategy=hint['orderMethod'],clearanceAttempts=hint['clearanceAttempts'])
                    yield sorted(changed),p
        yield attempt(s.eligible,'joint',.14,.95)
        yield attempt(s.eligible,'joint',.14)
        yield attempt(s.eligible,'local',.12)
        # Keep the original fast attempts. Use remaining time only on difficult
        # cases, varying the reservation order before a single scope is frozen.
        if s.cfg['budget']>800:
            for restart,margin in enumerate((.3,0.,.95,0.),1):
                for names in (base|incident|blockers,s.eligible):
                    if monotonic()>=end:return
                    yield attempt(names,'joint',.18,margin,restart)

    for result in trials():
        if result:
            names,plan=result
            if not s.active and not s.invalid and not rescue:
                from .scope_select import traffic_waits
                waits={n:k for n,k in traffic_waits(s).items() if n not in names}
                if waits:
                    return trim_traffic(s,names,plan,log,min(end-.015,monotonic()+.035),waits)
            return result
        if monotonic()>=end:break
    log['blockers']=sorted(blockers)
    return [],None


def compact(s,changed,plan,rescue,until):
    # Old/old overlap requires one changed endpoint. A new/old overlap
    # implies that accepting the new path also requires changing its peer.
    clauses={frozenset((a,b)) & changed for _,_,a,b,*_ in s.conflicts(s.old)}
    if not clauses or frozenset() in clauses:return changed,plan
    fixed=(s.invalid | set(rescue.get('edges',{}))) & changed
    deps={n:set() for n in changed}
    old=occupancy(s,s.old)
    gap=s.cfg['gap']
    for n in changed:
        if monotonic()>=until:return changed,plan
        for key,a,b,_ in s.windows(n,plan[n]):
            for x,y,m in old.get(key,()):
                if m in changed and m!=n and a+1e-8<y+gap and x+1e-8<b+gap:
                    deps[n].add(m)
    best=changed
    seen=set()
    def branch(taken):
        nonlocal best
        if monotonic()>=until or len(seen)>=1024:return
        todo=list(taken)
        while todo:
            add=deps[todo.pop()]-taken
            todo.extend(add)
            taken.update(add)
        key=frozenset(taken)
        if len(taken)>=len(best) or key in seen:return
        seen.add(key)
        left=[c for c in clauses if c.isdisjoint(taken)]
        if not left:
            best=taken
            return
        pair=min(left,key=lambda c:(len(c),sorted(c)))
        for n in sorted(pair,key=lambda n:(len(deps[n]-taken),n)):
            branch(taken|{n})
    branch(fixed)
    if best and len(best)<len(changed):
        smaller={**s.old,**{n:plan[n] for n in best}}
        if s.verify(smaller,best):return best,smaller
    return changed,plan

def trim_traffic(s,ids,plan,log,until,waits):
    # A waiting queue has no motion before its first departure. Advance it
    # only when all downstream visits, locks and permanent parking still fit.
    from .iterate import compatible
    chosen=list(ids)
    saved={}
    table=None
    for n,k in sorted(waits.items(),key=lambda t:(-t[1],t[0])):
        if monotonic()>=until:break
        if n not in s.eligible or n in chosen:continue
        if table is None:table=occupancy(s,plan)
        # The trigger counts pending steps, not the minimum time saved.
        for drop in range(k,0,-1):
            if monotonic()>=until:break
            q=plan[n][drop:]
            log['checked']+=1
            if not compatible(s,table,n,q):continue
            trial={**plan,n:q}
            if s.verify(trial,chosen+[n]):
                chosen.append(n)
                saved[n]=drop
                plan=trial
                table=None
                break
    if saved and not ids:
        # An issued one-second pause may finish between confirmation and
        # the ACK. Validate that case as well. Never remove it in the real plan.
        from copy import copy
        risk=[]
        for n in sorted(s.eligible-set(chosen)):
            if n in getattr(s,'guards',{}) or not plan[n] or len(s.front[n])!=1:continue
            u,v,_=plan[n][0]
            if (u!=v and s.front[n][0][:2]==(u,u) and s.locks.get(v) not in (n,None)):
                risk.append(n)
        if risk:
            after=copy(s)
            after.front={**s.front,**{n:() for n in risk}}
            after.cache={}
            for n in risk:
                if not any(n in c[2:4] for c in after.conflicts(plan)):continue
                u=s.start[n]
                if u in s.shafts or sum(d for a,b,d in plan[n] if a==b)+1>s.cfg['maxwait']:
                    return [],None
                trial={**plan,n:((u,u,1.),)+plan[n]}
                if not s.verify(trial,chosen+[n]):return [],None
                plan=trial
                chosen.append(n)
                log.setdefault('expiringWait',[]).append(n)
            if not after.verify(plan,chosen):return [],None
    log.update(waitSaved=saved,status='FEASIBLE' if chosen else 'UNCHANGED')
    if not ids:log['strategy']='提前恢复通行 · 复核剩余等待'
    return sorted(chosen),plan if chosen else None
