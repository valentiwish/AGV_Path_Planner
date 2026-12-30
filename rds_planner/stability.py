"""Section 4.10. Proposal states are immutable copies of scheduling-relevant inputs."""
from copy import deepcopy
from time import monotonic
from math import isfinite
from .preflight import rebase
from .iterate import solve
from .recovery import joint

def affected(scene,ids,rescue=None):
    names=set(ids)|scene.invalid
    for _,_,a,b,*_ in scene.conflicts(scene.old):
        names.update((a,b))
    if rescue:
        for group in rescue.get('cycles',()):names.update(group)
        for n in rescue.get('stuck',()):
            names.add(n)
            names.add(rescue['edges'][n])
    return sorted(names & set(scene.ids))

def signature(scene,names):
    d=scene.raw
    rt={}
    held={n:[] for n in names}
    for station,owner in scene.locks.items():
        if owner in held:held[owner].append(station)
    for n in names:
        status=dict(d['taskStatusMap'].get(n) or {})
        # Envelope creation time is refreshed even for a parked robot.
        status.pop('create_on',None)
        rt[n]=(scene.ag.get(n),scene.targets.get(n),d['runningTaskMap'].get(n,[]),
               d['navTaskQueueMap'].get(n,[]),status,sorted(held[n]),
               d['robotForElevatorFSMMap'].get(n,0))
    layout=(sorted(scene.ids),sorted((edge['groupName'],edge['startPoint'],edge['endPoint'],
            edge['curveLength']) for edge in d['pathList']),sorted(scene.banned),sorted(scene.closed),
            d['controlAreas'],scene.cfg,scene.avoid_goals,sorted(scene.isolated))
    return deepcopy((layout,rt))

def _forward(before, after, front):
    """Only telemetry on the same, still executing, non-wait leg can advance."""
    if not front or front[0][0]==front[0][1]:return False
    if before[:4]!=after[:4] or before[5:]!=after[5:]:return False
    return _progress_fields(before[4],after[4])

def _progress_fields(previous,current):
    left,right=dict(previous),dict(current)
    a,b=left.pop("task_status_package",None),right.pop("task_status_package",None)
    if left!=right or not isinstance(a,dict) or not isinstance(b,dict):return False
    if a.keys()!=b.keys():return False
    if any(a[k]!=b[k] for k in a if k not in ("percentage","distance")):return False
    pct0,pct1=a.get("percentage"),b.get("percentage")
    def numeric(x):
        return type(x) in (float,int) and 0<=x<=1e308 and isfinite(x)
    if not (numeric(pct0) and numeric(pct1) and pct0<=pct1<100):return False
    if "distance" in a and not (a["distance"] is None and b["distance"] is None):
        d0,d1=a["distance"],b["distance"]
        if not (numeric(d0) and numeric(d1) and d1<=d0):return False
    return True

def _advanced(before,after):
    # A rolling lock is not an arbitrary change of ownership. Match the
    # actual command identities all the way from the old queue to the front.
    ag,targets,front,q,status,locks,lift=before
    now,goals,issued,tail,report,held,elevator=after
    if not ag or not now or lift!=elevator or lift:return False
    if dict(ag,startPoint=now['startPoint'])!=now:return False
    def key(t):
        return (t['taskId'],t['startPoint'],t['endPoint'],t['totalCurveLength'])
    if not front and not q:return False
    k=len(q)-len(tail)
    if k<0 or q[k:]!=tail:return False
    path=front+q[:k]
    count=len(path)-len(issued)
    if count<0 or [key(t) for t in path[count:]]!=[key(t) for t in issued]:return False
    # RDS consumes one-second stationary slices internally. Those are
    # deliberately not dispatched as motion commands to the controller.
    if any(t.get('completed') or (not t.get('dispatched') and
           (t['startPoint']!=t['endPoint'] or t['totalCurveLength']>1)) for t in issued):return False
    if any(dict(x,dispatched=y.get('dispatched'))!=y for x,y in zip(path[count:],issued)):return False
    if len({t['taskId'] for t in path})!=len(path):return False
    if now['startPoint']!=(q[k-1]['endPoint'] if k else ag['startPoint']):return False
    for t in q[:k]:
        if targets and targets[0]==t['endPoint']:targets=targets[1:]
    if goals!=targets:return False
    def ok(r):
        pkg=r.get('task_status_package') or {}
        return (r.get('ret_code',0)==0 and not pkg.get('info') and
                all(item['status'] in (2,4) for item in pkg.get('task_status_list') or ()))
    if not ok(status) or not ok(report):return False
    prev=status.get('task_status_package') or {}
    curr=report.get('task_status_package') or {}
    if front and count==0 and front[0]['startPoint']!=front[0]['endPoint']:
        if status!=report and not _progress_fields(status,report):return False
    if count:
        # Require completion evidence for dropped moves. Wait slices have
        # no telemetry but must continue at the exact same boundary.
        done={t['task_id'] for t in curr.get('task_status_list') or () if t['status']==4}
        if any(t['taskId'] not in done and t['startPoint']!=t['endPoint'] for t in path[:count]):return False
    dest={t['endPoint'] for t in issued}|{now['startPoint']}
    if not dest<=set(held):return False
    if not (set(held)-set(locks))<={t['endPoint'] for t in q[:k]}:return False
    released={t['startPoint'] for t in path[:count]}
    if issued and curr.get('percentage',0) is not None and curr.get('percentage',0)>=30:
        if count or not front or (prev.get('percentage') or 0)<30:released.add(issued[0]['startPoint'])
    if not (set(locks)-set(held))<=released:return False
    return bool(k or count or set(locks)!=set(held))

def compare(mark,scene,advanced=None):
    """Return material changes and progress-only robots. Always rebase next."""
    layout,robots=mark
    current,states=signature(scene,robots)
    diff,progress=[],[]
    for n,prior in robots.items():
        if states[n]==prior:continue
        if _forward(prior,states[n],scene.front.get(n)):
            progress.append(n)
        elif advanced is not None and _advanced(prior,states[n]):advanced.append(n)
        else:diff.append(n)
    if layout!=current:diff.append("@map-or-constraints")
    return diff,progress

def changed(mark,scene):
    return compare(mark,scene)[0]

def fixed_repair(scene,ids,deadline):
    """Post-ACK fallback: no scope selection, no writes and no new notice."""
    if not set(ids)<=scene.eligible or monotonic()>=deadline:return None
    if not scene.invalid<=set(ids):return None
    # An unchanged pair cannot be repaired by any route inside this ACK.
    if any(a not in ids and b not in ids for _,_,a,b,*_ in scene.conflicts(scene.old)):
        return None
    if len(ids)>=12 and len(scene.ids)>=41 and not any(scene.front[n] for n in ids):
        from .dense import recover_dense
        plan=recover_dense(scene,ids,min(deadline,monotonic()+.42),{})
        if plan and scene.verify(plan,ids):return plan
    for margin in (0.,.3):
        if monotonic()>=deadline:break
        plan=joint(scene,ids,min(deadline,monotonic()+.16),margin,attempts=scene.cfg['trials'])
        if plan and scene.verify(plan,ids):return plan
    if monotonic()<deadline:
        plan,_=solve(scene,ids,deadline,improve=False,limit=scene.cfg['limit'])
        if plan and scene.verify(plan,ids):return plan
    return None
