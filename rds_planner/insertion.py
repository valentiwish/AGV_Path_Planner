"""Preflight for an active request that includes a running fleet."""
from copy import copy
from time import monotonic,perf_counter
from .scope_select import select
from .preflight import validate
from .iterate import solve,score
from .recovery import joint

def underway(s):
    return bool(s.park_only or getattr(s,'parked_guards',{})) or any(s.front.values()) or any(s.old.values())

def insert(s,end,strict=False):
    from .phases import isolate_active
    tic=perf_counter()
    isolate_active(s)
    view=copy(s)
    view.active=False
    # Unchanged parked cars keep their exact unissued timer. A relocation
    # removes this flag before selection and becomes mandatory instead.
    view.eligible=s.eligible-set(getattr(s,'parked_guards',{}))
    view.invalid=set(s.invalid)
    fresh={n for n in s.ids if not s.old[n] and not s.front[n] and n in view.eligible}
    mandatory=fresh|{n for n in s.ids if not s.old[n] and n in view.eligible}|view.invalid
    view.invalid.update(mandatory)
    proposed,detail=select(view)
    ids=sorted(set(proposed)|mandatory)
    collisions=detail['conflicts']
    overview=dict(cars=list(s.ids),candidate=ids,lower=max(detail['lower'],len(mandatory)),
                  count=detail['conflictCount'],pairs=sorted({tuple(sorted(c['cars'])) for c in collisions}),
                  resources=sorted({str(c['resource'][1]) for c in collisions}),crossings=[])
    info=dict(incremental=True,newIds=sorted(fresh),mandatory=sorted(mandatory),solveIds=[],
              predicted=ids,overview=overview,rawConflicts=detail['conflictCount'],
              rawMoves=sum(len(q) for q in s.old.values()),planGap=s.cfg['gap'],changed=[],
              iterations=0,strict=strict,expanded=False,scope=detail,strategy='新增任务 · 先选车再联合试排')
    if s.isolated:
        info.update(isolation=s.isolation,deferredIds=sorted(s.isolated),
                    blockedIds=sorted(s.isolation['blocked']))
    plan=None
    chosen=[]
    if not mandatory<=s.eligible or detail.get('status')=='BLOCKED':
        info['reason']='涉及已固定的冲突或不可调整车辆，保留原队列'
    elif not ids:
        if s.verify(s.old,[]):plan=s.old.copy()
    else:
        if strict:
            plan=joint(view,ids,min(end,monotonic()+.4),attempts=s.cfg['trials'])
            if not plan:
                plan,_=solve(view,ids,end,improve=False,limit=s.cfg['preview'])
            if plan:chosen=sorted(n for n in ids if plan[n]!=s.old[n])
        else:
            chosen,plan=validate(view,ids,detail,end)
    if detail.get('clearanceAttempts'):
        info.update(clearanceAttempts=detail['clearanceAttempts'],strategy='新增任务 · 单通道退让与分段预约')
    if detail.get('jointYield'):
        info.update(jointYield=detail['jointYield'],strategy='新增任务 · 多车联合让行')
    if not plan or not mandatory<=set(chosen) or not s.verify(plan,chosen) or monotonic()>=end:
        info.setdefault('reason','新增任务在预算内未确认可行范围，已下发段和原队列保持不变')
        info['status']='UNVERIFIED'
        plan=None
    else:
        info.update(solveIds=sorted(chosen),changed=sorted(chosen),score=score(s,plan),
                    fixedIds=sorted(set(s.ids)-set(chosen)),status='FEASIBLE',
                    expanded=bool(set(chosen)-set(ids)),finalConflicts=0,
                    added=sorted(set(chosen)-set(ids)),removed=sorted(set(ids)-set(chosen)))
    info['scopeMs']=round((perf_counter()-tic)*1000,3)
    return plan,info
