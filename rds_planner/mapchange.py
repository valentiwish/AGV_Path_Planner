"""Layout events exclude telemetry. Never mutate the scene or dispatched prefix."""
import json
from time import monotonic

def layout(data):
    f=data['forbiddenArea']
    return (frozenset(f['forbiddenPoints']),
            frozenset((e['startPoint'],e['endPoint']) for e in f['forbiddenPaths']),
            frozenset((a['mapName'] or '',a['areaName'],a['areaType'],
                       tuple(sorted(set(json.loads(a['areaContainPoints'])))),
                       json.dumps(a.get('areaCenterPoint'),sort_keys=True),a.get('areaInfo')) for a in data['controlAreas']),
            frozenset((e['groupName'],e['startPoint'],e['endPoint'],e['curveLength'])
                      for e in data['pathList']))

def delta(before,after):
    if before is None or before==after:return None
    result={}
    for key,old,new in zip(('forbiddenPoints','forbiddenPaths','controlAreas','paths'),before,after):
        if old!=new:result[key]=dict(added=len(new-old),removed=len(old-new))
    return result

def reconsider(s,before,after,log,end,fixed=()):
    """A feasible unchanged queue needs no ACK. Test only map-related savings."""
    points=before[0]^after[0]
    edges=before[1]^after[1]
    for area in before[2]^after[2]:points=points.union(area[3])
    changed=before[3]^after[3]
    choices=[]
    from .model import cost
    for n in sorted(s.eligible-set(fixed)-set(getattr(s,'guards',{}))):
        if monotonic()>=end:return None
        old=s.old[n]
        if not old or not s.targets[n]:continue
        route=s.route(n)
        if not route or cost(old)-cost(route)<1e-5 or not s.valid(n,route):continue
        group=s.ag[n]['groupName']
        if not any(a in points or b in points or (a,b) in edges or
                   (group,a,b,d) in changed for a,b,d in old+route):continue
        choices.append((cost(route)-cost(old),n,route))
    ids=[]
    plan=dict(s.old)
    log['mapCandidates']=[n for _,n,_ in sorted(choices)]
    for _,n,route in sorted(choices):
        if monotonic()>=end:return None
        plan[n]=route
        if s.verify(plan,ids+[n]):ids.append(n)
        else:plan[n]=s.old[n]
    ids.sort()
    log.update(mapReview='SHORTER' if ids else 'KEEP',checked=log.get('checked',0)+len(choices))
    return ids,plan if ids else None
