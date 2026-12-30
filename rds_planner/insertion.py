"""Preflight for an active request that includes a running fleet."""
from copy import copy
from time import monotonic,perf_counter
from .scope_select import select
from .preflight import validate
from .iterate import solve,score
from .recovery import joint

def underway(s):
    return bool(s.park_only or getattr(s,'parked_guards',{})) or any(s.front.values()) or any(s.old.values())

def direct_insert(s,n,end):
    # A newly arriving car may reach a terminal only after the last
    # scheduled visitor. Jump to its release, preserving every peer queue.
    from math import ceil,isfinite
    from .iterate import occupancy
    route=s.route(n)
    if not route or not s.valid(n,route):return None
    table=occupancy(s,s.old)
    u=s.start[n]
    wait=(u,u,1.)
    delay=0
    for _ in range(32):
        if monotonic()>=end or delay>s.cfg['maxwait']:return None
        if delay and (u in s.shafts or not s.valid_step(n,wait)):return None
        q=(wait,)*delay+route
        jump=0
        for key,a,b,_ in s.windows(n,q):
            for lo,hi,m in table.get(key,()):
                if m==n or a+1e-8>=hi+s.cfg['gap'] or lo+1e-8>=b+s.cfg['gap']:continue
                if not isfinite(hi):return None
                jump=max(jump,ceil(hi+s.cfg['gap']-a))
        if not jump:
            trial={**s.old,n:q}
            return trial if s.verify(trial,[n]) else None
        delay+=jump
    return None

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
    if (len(fresh)==1 and mandatory==fresh and set(ids)==fresh
            and not strict and not getattr(s,'guards',{})):
        plan=direct_insert(s,next(iter(fresh)),min(end,monotonic()+.025))
    if plan:
        chosen=sorted(fresh)
        info.update(strategy='新增任务 · 按在途车释放时刻直接插入')
    elif not mandatory<=s.eligible or detail.get('status')=='BLOCKED':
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
        missing=sorted(n for n in mandatory if not s.route(n))
        blockers=sorted(set(detail.get('blockers',())))
        code=('NO_ROUTE' if missing else 'TIME_LIMIT' if monotonic()>=end else
              'FIXED_CONFLICT' if detail.get('status')=='BLOCKED' else 'SEARCH_UNVERIFIED')
        info.update(failureCode=code,unreachable=missing,blockers=blockers)
        info.setdefault('reason',f'{code} 新增任务未确认可行范围，必选车 {sorted(mandatory)}，不可达 {missing}，搜索阻挡车 {blockers}，原队列不变')
        info['status']='UNVERIFIED'
        plan=None
    else:
        info.update(solveIds=sorted(chosen),changed=sorted(chosen),score=score(s,plan),
                    fixedIds=sorted(set(s.ids)-set(chosen)),status='FEASIBLE',
                    expanded=bool(set(chosen)-set(ids)),finalConflicts=0,
                    added=sorted(set(chosen)-set(ids)),removed=sorted(set(ids)-set(chosen)))
    info['scopeMs']=round((perf_counter()-tic)*1000,3)
    return plan,info
