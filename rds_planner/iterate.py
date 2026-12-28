"""Bounded best-first conflict repair and feasible-only local improvement."""
from heapq import heappop,heappush
from math import isfinite,ceil
from itertools import count
from time import monotonic
from .model import cost
from collections import defaultdict

def score(scene,plan):
    times={n:cost(p) for n,p in plan.items()}
    return score_times(scene,times)

def score_times(scene,times):
    return round(sum(scene.priority[n]*t for n,t in times.items())+scene.cfg["weight"]*max(times.values(),default=0),4)

def occupancy(s,plan):
    table=defaultdict(list)
    for r,a,b,n in s.static:table[r].append((a,b,n))
    for n in s.ids:
        for r,a,b,_ in s.windows(n,plan[n]):table[r].append((a,b,n))
    return table

def compatible(s,table,n,q):
    # All other routes are unchanged from a verified incumbent.
    gap=s.cfg['gap']
    for r,a,b,_ in s.windows(n,q):
        for x,y,other in table.get(r,()):
            if n!=other and a+1e-8<y+gap and x+1e-8<b+gap:return False
    return True

def repairs(s,n,p,res,mine,other_end):
    # Delaying dispatch can move a lock by much more than the pause itself.
    # Try small waits as well as release-event jumps at different boundaries.
    if isfinite(other_end):
        jump=max(1,ceil(other_end+s.cfg["gap"]-mine))
        available=int(s.cfg['maxwait']-sum(d for a,b,d in p if a==b))
        if available>0:
            indices=[j for j,(a,b,d) in enumerate(p) if a!=b]
            for j in dict.fromkeys(indices[:2]+indices[-5:]+[j for j in indices if p[j][1] in res[1:]]):
                a=p[j][0]
                if a in s.shafts or not s.valid_step(n,(a,a,1.)):continue
                for w in sorted({1,min(jump,available),min(available,max(1,jump-int(cost(s.front[n]+p[:j]))))}):
                    yield p[:j]+((a,a,1.),)*w+p[j:]
    yield s.route(n,res)
    for a,b,d in p:
        if a!=b and b in res[1:]:
            yield s.route(n,('edge',a,b))
            break
    yield s.route(n)

def sweep(s,base,ids,deadline):
    """Delay only the visit that conflicts, retry following visits against all owners."""
    p=base.copy()
    for _ in range(180):
        if monotonic()>deadline:return None
        conflicts=s.conflicts(p)
        if not conflicts:return p
        _,res,n,m,a,b,x,y=conflicts[0]
        if res[0]!='station':return None
        options=[]
        for i,start,stop,release in ((n,a,b,y),(m,x,y,b)):
            if i not in ids or not isfinite(release):continue
            # Align the offending occurrence, not the first occurrence of the station.
            # A static trailing lock may share a vehicle ID (even a time)
            # with a moving visit. Only move the actual dynamic occurrence.
            if (res,start,stop,i) in s.static:continue
            visits=[(lo,hi) for r,lo,hi,owner in s.windows(i,p[i]) if r==res]
            if (start,stop) not in visits:continue
            arrivals=[j for j,(u,v,d) in enumerate(p[i]) if u!=v and v==res[1]]
            k=visits.index((start,stop))-(len(visits)-len(arrivals))
            if not 0<=k<len(arrivals):continue
            j=arrivals[k]
            u=p[i][j][0]
            if u in s.shafts or not s.valid_step(i,(u,u,1.)):continue
            eta=cost(s.front[i])+cost(p[i][:j])-s.progress[i]
            wait=max(1,ceil(release+s.cfg['gap']-eta+1e-8))
            if wait+sum(d for u,v,d in p[i] if u==v)>s.cfg['maxwait']:continue
            options.append((wait*s.priority[i],i,j,wait))
        if not options:return None
        _,i,j,w=min(options)
        v=p[i][j][0]
        p[i]=p[i][:j]+((v,v,1.),)*w+p[i][j:]
    return None

from time import perf_counter

def solve(s,ids,deadline,seed=None,limit=180,improve=True,previous=None,strict=False):
    started=perf_counter()
    plan,log=_solve(s,ids,deadline,seed,limit,improve,previous,strict,started)
    elapsed=(perf_counter()-started)*1000
    if s.active and 'scopeMs' not in log:
        log['scopeMs']=round(elapsed,3)
    else:
        log['solveMs']=round(max(0.,elapsed-log.get('scopeMs',0)),3)
    return plan,log

def _solve(s,ids,deadline,seed,limit,improve,previous,strict,started):
    ids=set(ids)
    nominal=s
    if len(s.ids)>=15 and (s.active or s.invalid) and not (s.active and len(s.ids)>=41):
        from copy import copy
        s=copy(s)
        s.cfg=dict(s.cfg,gap=s.cfg["gap"]+(1.2 if s.active else .7))
    log=dict(iterations=0,generated=0,blockers=[],improvements=[],status='UNKNOWN')
    log.update(planGap=s.cfg['gap'],solveIds=[] if s.active else sorted(ids),strict=strict and s.active)
    for area in s.raw['controlAreas']:
        if area['areaType'] not in (2,3,4):continue
        import json
        points=json.loads(area['areaContainPoints'])
        owners={s.locks[v]:v for v in points if v in s.locks}
        if area.get('occupiedStatus')==1 and area.get('robotId'):
            owners.setdefault(area['robotId'],'人工占用')
        if len(owners)>1:
            log['reason']='管控区 '+area['areaName']+' 已同时被多车占用：'+'、'.join(f'{n}({v})' for n,v in owners.items())
            return None,log
    base=s.old.copy()
    for n in ids:
        if n not in s.eligible and (n in s.invalid or not base[n]):
            log['reason']=n+' 不可调整且没有合法可回传的原队列'
            return None,log
        if n in s.invalid or not base[n]:
            base[n]=s.route(n)
            if not base[n]:
                blocked=[v for v in (s.start[n],*s.targets[n]) if v in s.banned]
                log['reason']=(n+' 起点或必经业务站落在禁区 '+'、'.join(blocked) if blocked else
                    n+' 按途经顺序无可用有向路径，请检查禁区、禁行边与拓扑连通性')
                return None,log
    seq=count();heap=[];seen=set();best=None;value=float('inf')
    def push(plan,bad=None):
        key=tuple(plan[n] for n in sorted(ids))
        if key in seen:return
        seen.add(key)
        if bad is None:bad=s.conflicts(plan)
        c=score(s,plan)
        heappush(heap,(len(bad),c,next(seq),plan,bad))
        log['generated']+=1
    if seed and not s.active and s.verify(seed,ids):push(seed)
    raw=s.conflicts(base)
    push(base,raw)
    log.update(rawConflicts=len(raw),rawMoves=sum(a!=b for p in base.values() for a,b,_ in p),
               inputSteps=sum(map(len,s.old.values())),strategy='局部冲突修复')
    if s.active:
        from .overview import overview
        log['overview']=overview(s,base,raw)
        chosen=set(log['overview']['candidate'])
        log.update(scopeMs=round((perf_counter()-started)*1000,3),expanded=False)
        parked={}
        parked_areas={}
        for n in s.ids:
            goal=s.ag[n]['endPoint']
            if goal in parked:
                log['reason']=f'{parked[goal]} 和 {n} 终点均为 {goal}，完成后不能同时占用'
                return None,log
            parked[goal]=n
            for area in s.areas.get(goal,()):
                if area in parked_areas and parked_areas[area]!=n:
                    log['reason']=f'{parked_areas[area]} 和 {n} 的终点同属互斥区域 {area[-1]}，无法同时永久停放'
                    return None,log
                parked_areas[area]=n
        if not raw:
            improve=False
        elif strict:
            from copy import copy
            s=copy(s);s.old=base
            ids=chosen
            log['solveIds']=sorted(ids)
            if not ids:
                log['reason']='没有可调整的候选车';return None,log
        else:
            log.update(expanded=chosen!=ids,solveIds=sorted(ids))
    # Repeated stops on a shuttle route are intentional. Try retiming
    # the exact visits before considering any spatial detour.
    if s.active and raw and any(s.targets[n].count(s.ag[n]['endPoint'])>1 for n in ids):
        retimed=sweep(s,base,ids,min(deadline,monotonic()+.45))
        if retimed and s.verify(retimed,ids):
            push(retimed)
            log['strategy']='重复业务站 · 保持路线按次调整等待'
    if s.active and raw and heap[0][0] and len(s.ids)>1:
        from .reserve import construct
        from .reserve import repair_subset
        from copy import copy
        trial=copy(s);trial.old=base
        local_end=deadline if strict else monotonic()+min(.18,max(0.,deadline-monotonic())*.22)
        coordinated=repair_subset(trial,chosen,local_end,log) if chosen and chosen<=s.eligible else None
        if coordinated:
            log.update(expanded=False,solveIds=sorted(chosen))
        if not coordinated and not strict:
            if not any(s.old.values()) and not any(s.front.values()) and len(ids)>=3:
                from .clearance import clear_routes
                until=min(deadline,monotonic()+max(0.,deadline-monotonic())*.40)
                if len(ids)<15:
                    # Preserve the specialized multi-bay witness and its
                    # diagnostics on small fleets before wider clearance.
                    coordinated=construct(s,base,min(until,monotonic()+.15),previous,log)
                if len(ids)>=15 and not any(len(s.targets[n])!=1 for n in ids):
                    from .dense import dense
                    coordinated=dense(s,min(until,monotonic()+.065),log)
                if not coordinated:coordinated=clear_routes(s,ids,until,log)
                if coordinated:log.update(expanded=True,solveIds=sorted(ids))
            if not coordinated and len(s.ids)>=15 and not any(s.old.values()) and not any(s.front.values()):
                from .dense import dense
                # Use the configured resource gap. Do not add the optional
                # medium-fleet buffer on heavily saturated networks.
                remaining=max(0.,deadline-monotonic())
                end_dense=monotonic()+remaining*.86
                s=nominal
                log['planGap']=s.cfg['gap']
                extend=len(s.ids)>=41 and s.cfg['maxwait']==360
                coordinated=dense(s,min(end_dense,monotonic()+.32) if extend else end_dense,log)
                if not coordinated and extend and monotonic()<end_dense:
                    s=copy(s)
                    s.cfg=dict(s.cfg,maxwait=900)
                    log['waitCap']=900
                    coordinated=dense(s,end_dense,log)
                if not coordinated and monotonic()<end_dense:
                    from .clearance import clear_routes
                    coordinated=clear_routes(s,ids,end_dense,log)
                if coordinated:log.update(expanded=True,solveIds=sorted(ids))
            if not coordinated:
                coordinated=construct(s,base,deadline,previous,log)
                if coordinated:log.update(solveIds=sorted(s.eligible),expanded=set(chosen)!=s.eligible)
        if coordinated:
            if log.get('orderMethod')=='单通道退让与分段预约' and monotonic()<deadline:
                from .clearance import retime
                shorter=coordinated.copy()
                retime(s,shorter,ids,min(deadline,monotonic()+.060),s.cfg['maxwait'])
                if s.verify(shorter,ids):coordinated=shorter
            for field in ('attemptIds','best','placed','unplaced','bestMethod'):log.pop(field,None)
            log['strategy']='联合时间窗预约 · '+log['orderMethod']
            push(coordinated)
    if not s.active and heap[0][0] and len(s.ids)>=15 and (len(ids)>=3 or len(raw)>6):
        from .recovery import joint
        end=min(deadline,monotonic()+.19)
        patched=joint(s,ids,end,attempts=8)
        if patched:
            log['strategy']='保留已发动作 · 联合预约与临时避让'
            push(patched)
    if not s.active and s.invalid and heap[0][0]:
        from .reserve import repair_subset
        repaired=repair_subset(s,ids,deadline)
        if repaired:
            log['strategy']='保留已发动作 + 固定其他车锁窗 + 局部时空绕行'
            push(repaired)
    if len(ids)>=5 and heap[0][0]:
        accelerated=sweep(s,base,ids,deadline)
        if accelerated and s.verify(accelerated,ids):push(accelerated)
    while heap and log['iterations']<limit and (monotonic()<deadline or not log['iterations']):
        _,c,_,p,bad=heappop(heap)
        log['iterations']+=1
        if not bad:
            if c<value and s.verify(p,ids):
                best=p;value=c
                log['improvements'].append([log['iterations'],value])
            if best is not None:break
        else:
            _,r,n,m,a,b,x,y=bad[0]
            for i,t,end in ((n,a,y),(m,x,b)):
                if i not in ids or i not in s.eligible:
                    if i in s.eligible and i not in log['blockers']:log['blockers'].append(i)
                    continue
                for q in repairs(s,i,p[i],r,t,end):
                    if monotonic()>deadline:break
                    if q and q!=p[i] and s.valid(i,q):push({**p,i:q})
    if best is None:
        detail='，尚未排入 '+ '、'.join(log['unplaced']) if log.get('unplaced') else ''
        reason='达到时间上限' if monotonic()>=deadline else '达到搜索步数上限' if heap else '候选耗尽'
        if s.active and len(s.ids)>=41 and log.get('best') is not None:
            detail+='。本轮最多联合排入 '+str(log['best'])+'/'+str(len(s.ids))+' 台，未提交部分路线'
        log.setdefault('reason',reason+'，未找到通过全车校验的方案'+detail)
        return None,log
    # Coordinate descent. Remove or shorten waits and compare shorter detours.
    if improve:
        # Reserve time for wire encoding, final validation and RMS commit.
        deadline=min(deadline,monotonic()+(.15 if s.active else .035))
        best,value=improve_plan(s,ids,best,value,deadline,log)
        # Compare other feasible siblings already generated in conflict repair.
        while heap and heap[0][0]==0 and monotonic()<deadline:
            _,c,_,alt,_=heappop(heap)
            if c<value and s.verify(alt,ids):
                best,value=alt,c
                log['improvements'].append([log['iterations'],value])
    if not s.verify(best,ids):raise ValueError('最终全车校验失败')
    if s.active and not raw:log.update(order=list(s.ids),orderMethod='独立路线无冲突')
    if s.active and any(best[n]!=base[n] for n in set(s.ids)-set(log['solveIds'])):
        raise ValueError('出现范围外改路，已阻止下发')
    log['changed']=sorted(n for n in ids if best[n]!=(base[n] if s.active else s.old[n]))
    log.update(finalConflicts=len(s.conflicts(best)),moves=sum(a!=b for p in best.values() for a,b,_ in p),status='FEASIBLE',score=value,initial=log['improvements'][0][1],
               waits={n:round(sum(d for a,b,d in best[n] if a==b),3) for n in sorted(ids)})
    return best,log




def improve_plan(s,ids,best,value,deadline,log):
    # Only feasible, strictly better moves. Never mutate the checkpoint.
    times={n:cost(p) for n,p in best.items()}
    table=None
    for _ in range(s.cfg["rounds"]):
        old=value
        for n in sorted(ids):
            if s.active and n not in log['solveIds']:continue
            if monotonic()>=deadline:break
            p=best[n]
            choices=[s.route(n),s.old[n]]
            # Remove a complete detour only after ordered-goal and global resource checks.
            if not s.active:
                last={s.start[n]:0}
                for pos,(u,v,_) in enumerate(p,1):
                    if v!=u and v in last and len(choices)<14:
                        choices.append(p[:last[v]]+p[pos:])
                    last[v]=pos
                    if monotonic()>=deadline:break
            if any(a==b for a,b,d in p):
                choices.extend(s.route(n,('edge',a,b)) for a,b,d in p[:10] if a!=b and monotonic()<deadline)
            j=0
            while j<len(p):
                k=j+1
                if p[j][0]==p[j][1]:
                    while k<len(p) and p[k][:2]==p[j][:2]:k+=1
                    # Bound the candidates per wait block instead of making
                    # a full copy of a long queue for each one-second slice.
                    size=k-j
                    cuts=sorted({size,max(1,size//2),max(1,size//4),1},reverse=True)
                    if not s.active and size>=8:
                        cuts=sorted(set(cuts)|{size-i for i in (1,2,4,8,16,32,64,128) if i<size},reverse=True)
                    choices.extend(p[:j]+p[j+i:] for i in cuts)
                j=k
            for q in dict.fromkeys(choices):
                if not q or q==best[n] or monotonic()>=deadline:continue
                duration=cost(q)
                c=score_times(s,{**times,n:duration})
                if c>=value:continue
                log['iterations']+=1
                if table is None:table=occupancy(s,best)
                if s.valid(n,q) and compatible(s,table,n,q):
                    best,value={**best,n:q},c
                    times[n]=duration;table=None
                    log['improvements'].append([log['iterations'],value])
                    break
        if old==value:break
    return best,value

def smooth_waits(s,ids,plan,value,deadline,log):
    # Only adjust an already verified passive scope. Keep the original
    # feasible plan when the brief alternative search cannot improve it.
    def delays(paths):
        return {n:sum(d for a,b,d in paths[n] if a==b) for n in ids}
    if s.active or not ids or not s.cfg["rounds"]:return plan,value
    waits=delays(plan)
    limit=max(waits.values())
    if limit<90 or monotonic()>=deadline:return plan,value
    from copy import copy
    from .recovery import joint
    work=copy(s)
    work.old=plan
    end=min(deadline,monotonic()+.032)
    longest=max(sorted(ids),key=waits.get)
    for group in ([longest],sorted(ids)):
        if monotonic()>=end:break
        order=sorted(group,key=lambda n:(-waits[n],n))
        alt=joint(work,group,end,attempts=2,preferred=[('长等待优先',order,0.,False)])
        if not alt:continue
        c=score(s,alt)
        if c<value and max(delays(alt).values())<limit and s.verify(alt,ids):
            log['peakWaitBefore']=limit
            log['peakWaitAfter']=max(delays(alt).values())
            return alt,c
    return plan,value

def refine(s,ids,initial,deadline,initial_log=None):
    # Post-ACK phase. There is no route construction or expansion from scratch.
    from copy import copy
    start=perf_counter()
    log=dict(initial_log or {})
    if s.active and log.get('planGap',0)>s.cfg['gap']:
        s=copy(s)
        s.cfg=dict(s.cfg,gap=log['planGap'])
    if not s.verify(initial,ids):raise ValueError('初解与冻结边界不符')
    value=score(s,initial)
    log.setdefault('solveIds',sorted(ids))
    log.setdefault('rawConflicts',len(s.conflicts(s.old)))
    log.setdefault('rawMoves',sum(a!=b for p in s.old.values() for a,b,_ in p))
    log.setdefault('strategy','固定名单 · 迭代优化预计算初解')
    log.update(iterations=0,improvements=[[0,value]],initial=value,planGap=s.cfg['gap'])
    best=initial
    try:
        allowed=set(log['solveIds']) & set(ids) & s.eligible
        warm,base=smooth_waits(s,allowed,initial,value,deadline,log)
        proposed,c=improve_plan(s,allowed,warm.copy(),base,deadline,log)
        fixed=set(s.ids)-set(log['solveIds'])
        if (c<value and all(proposed[n]==initial[n] for n in fixed) and s.verify(proposed,ids)
                and (s.active or any(proposed[n]!=s.old[n] for n in ids))):
            best=proposed
    except Exception as error:
        log['optimizationError']=str(error)
    log.update(score=score(s,best),status='FEASIBLE',finalConflicts=0,
               retainedInitial=best is initial,solveMs=round(1000*(perf_counter()-start),3),
               moves=sum(a!=b for p in best.values() for a,b,_ in p),
               waits={n:round(sum(d for a,b,d in best[n] if a==b),3) for n in sorted(ids)})
    if log.get('incremental'):
        log['changed']=sorted(n for n in ids if best[n]!=s.old[n])
    elif s.active:
        log['changed']=sorted(n for n in ids if best[n]!=(s.old[n] if s.old[n] and n not in s.invalid else s.route(n)))
    return best,log
