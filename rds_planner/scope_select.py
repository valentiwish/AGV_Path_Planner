"""Passive stage one: inspect only the already issued and queued steps.
No route generation, reservation search or calls to the formal solver here.
"""
from collections import Counter
from math import isfinite

def select(s,rescue=None,previous=None):
    bad=s.conflicts(s.old)
    pairs={frozenset((i,j)) & s.eligible for _,_,i,j,*_ in bad}
    pairs.update(frozenset((i,)) & s.eligible for i in s.invalid)
    first={}
    for t,r,i,j,*_ in bad:
        if len(first)<80:first.setdefault((r,i,j),t)
    log=dict(conflictCount=len(bad),conflicts=[dict(resource=r,cars=[i,j],time=round(t,3))
             for (r,i,j),t in first.items()],invalid=sorted(s.invalid),lower=0,method='conflict-cover-v1',
             minimal=False,ids=[],X=0,checked=0,trials=[],status='UNCHANGED')
    required=set(s.invalid)
    # Prefer changing the approaching vehicle over the one already holding
    # the resource. Issued motions cannot be recalled by an ACK.
    approaching=Counter()
    for _,resource,i,j,a,b,x,y in bad:
        if resource[0]=='station':
            owner=s.locks.get(resource[1])
            if owner==i:approaching[j]+=1
            if owner==j:approaching[i]+=1
    if rescue:
        log['rescue']=rescue
        required.update(n for group in rescue['cycles'] for n in group if n in s.eligible)
        for n in rescue['stuck']:
            required.update({n,rescue['edges'][n]} & s.eligible)
    if not pairs and not required:
        # Revisit only leading, still unissued traffic waits. Avoid staging,
        # repeated business stops, immutable cars and existing safety holds.
        waits=traffic_waits(s)
        if waits:
            ids=sorted(waits)
            log.update(status='PREDICTED',ids=ids,X=len(ids),waitReview=waits,level=0)
            return ids,log
        return [],log
    if frozenset() in pairs:
        log.update(status='BLOCKED',reason='冲突涉及不可调整的车辆，等待下一帧')
        return [],log
    must={next(iter(p)) for p in pairs if len(p)==1}
    taken=must.copy()
    lower=len(must)
    for p in sorted(pairs,key=lambda a:tuple(sorted(a))):
        if not taken.intersection(p):taken.update(p);lower+=1
    log['lower']=lower
    chosen=must|required
    edges=[p for p in pairs if p.isdisjoint(chosen)]
    while edges:
        deg=Counter(n for p in edges for n in p)
        n=min(deg,key=lambda k:(-deg[k],-approaching[k],s.priority[k],k))
        chosen.add(n)
        edges=[p for p in edges if n not in p]
    for n in sorted(chosen-must-required,reverse=True):
        if all(p & (chosen-{n}) for p in pairs):chosen.remove(n)
    log['cover']=sorted(chosen)
    # If the next station is occupied, holding at the current queue boundary
    # can block a following vehicle. Use its existing arrival window only.
    hold={}
    for _,res,i,j,a,b,x,y in bad:
        if res[0]!='station':continue
        for n,other,release in ((i,j,y),(j,i,b)):
            if (n in chosen and other not in chosen and s.old[n] and s.old[n][0][1]==res[1]
                    and isfinite(release)):
                v=s.start[n]
                hold[v]=max(hold.get(v,0.),release+s.cfg['gap'])
    if hold:
        for n in sorted(s.eligible-chosen):
            if any(k[0]=='station' and k[1] in hold and t<hold[k[1]]
                   for k,t,_,_ in s.windows(n,s.old[n])):
                chosen.add(n)
    log['following']=sorted(chosen-set(log['cover']))
    # A failed ACK-gated solve can inform a NEW request on a later frame.
    # Never change the list of a session already notified to RMS.
    involved=set().union(*pairs,required)
    level=0
    if previous and involved.intersection(previous['ids']):
        level=previous['level']+1
        # Keep the original prediction measurable even on repeated failures.
        # Expansion is a trial in preflight, never an automatic freeze.
        log['priorBlockers']=sorted(set(previous['blockers']) & s.eligible)
        log['priorTask']=previous['taskId']
    ids=sorted(chosen)
    log.update(ids=ids,X=len(ids),level=level,status='PREDICTED',minimal=len(ids)==lower)
    return ids,log

WAIT_REVIEW_STEPS = 2  # Consecutive queued one-second steps, excluding issued commands.

def traffic_waits(s):
    waits={}
    if not s.active:
        for n in sorted(s.eligible):
            if (n in getattr(s,'guards',{}) or n in s.park_only or n in s.lifts
                    or s.targets[n]!=(s.ag[n]['endPoint'],)):continue
            steps=s.old[n]
            count=next((j for j,(u,v,d) in enumerate(steps) if u!=v),0)
            if count>=WAIT_REVIEW_STEPS and all(t==(s.start[n],s.start[n],1.) for t in steps[:count]):
                waits[n]=count
    return waits
