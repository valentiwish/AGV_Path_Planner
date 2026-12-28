"""Read-only initial scope assessment before RMS acceptance. No queue writes."""
from .model import Scene,cost
def overview(s,base,bad=None):
    if bad is None:bad=s.conflicts(base)
    pairs={frozenset((i,j)) for _,r,i,j,*rest in bad}
    parking={n for n in s.ids if any(n!=m and s.ag[n]['endPoint'] in s.targets[m][:-1] for m in s.ids)}
    def cover():
        todo=pairs.copy()
        chosen=[]
        while todo:
            eligible=set.union(set(),*todo)&s.eligible
            if not eligible:break
            i=min(eligible,key=lambda v:(-sum(v in e for e in todo),v not in parking,s.priority[v],-cost(base[v]),v))
            chosen.append(i)
            todo={e for e in todo if i not in e}
        for i in chosen[::-1]:
            if all(e.intersection(set(chosen)-{i}) for e in pairs):chosen.remove(i)
        return sorted(chosen)
    taken=set();lower=0
    for e in sorted(pairs,key=lambda e:tuple(sorted(e))):
        if not e.intersection(taken):
            taken.update(e);lower+=1
    return dict(cars=list(s.ids),candidate=cover(),lower=lower,count=len(bad),
                pairs=sorted(sorted(x) for x in pairs),resources=sorted({str(r[1]) for _,r,*_ in bad}))
def assess(data,cfg):
    if len(data['agents'])>=15:cfg=dict(cfg,gap=cfg['gap']+1.2)
    s=Scene(data,True,config=cfg)
    base={n:s.route(n) for n in s.ids}
    missing=[n for n in s.ids if not base[n]]
    if missing:raise ValueError('无法到达业务目标 '+','.join(missing))
    crossings=[]
    for n in s.ids:
        goal=s.ag[n]['endPoint']
        visitors=[m for m in s.ids if m!=n and goal not in s.targets[m][:-1]
                  and any(b==goal for _,b,_ in base[m])]
        if visitors:crossings.append(dict(goal=goal,park=n,through=visitors))
    return dict(overview(s,base),crossings=crossings)

