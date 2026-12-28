"""PDF5: explicitly supplied directed SM transfers, never inferred links."""
# Relative forecast only. The RDS virtual step itself always stays zero.
TRANSFER_SECONDS=12.0

def transfer(a,b,d):
    return d==0 and a!=b and a.startswith('SM') and b.startswith('SM')

def seconds(a,b,d):
    return TRANSFER_SECONDS if d==0 and a!=b else d

def shafts(edges):
    # Each connected component of supplied transfers shares a car. Union is
    # ONLY for exclusivity. No reverse edge or group permission is created.
    adj={}
    for e in edges:
        a,b=e['startPoint'],e['endPoint']
        if transfer(a,b,e['curveLength']):
            adj.setdefault(a,set()).add(b)
            adj.setdefault(b,set()).add(a)
    resources={}
    for root in sorted(adj):
        if root in resources:continue
        key=('area','@PDF5/virtual',root)
        todo=[root]
        while todo:
            u=todo.pop()
            if u in resources:continue
            resources[u]=key
            todo.extend(adj[u])
    return resources

def check_maps(maps):
    """Offline publish-time check for {mapName: iterable of point IDs}.
    This manifest is not an extra field of the PDF5 live request.
    """
    owners={}
    for name,points in maps.items():
        if not isinstance(name,str) or not name.strip():raise ValueError('地图名为空')
        for v in points:
            if not isinstance(v,str) or not v.strip():raise ValueError('站点编号为空')
            if owners.setdefault(v,name)!=name:
                raise ValueError(f'{v} 同时出现在 {owners[v]} 和 {name}，必须先修正站点编号')
    return owners

def check_topology(maps,paths):
    """Optional preflight before publishing a merged pathList; never create edges."""
    from math import isfinite
    owners=check_maps(maps)
    lengths={}
    for e in paths:
        a,b,d,g=e['startPoint'],e['endPoint'],e['curveLength'],e['groupName']
        if not isinstance(g,str) or not g.strip():raise ValueError('缺少拓扑分组')
        if a not in owners or b not in owners:raise ValueError('未知地图站点')
        if type(d) not in (int,float) or not isfinite(d) or d<0:raise ValueError('无效边长')
        if transfer(a,b,d):
            if owners[a]==owners[b]:raise ValueError('跨层虚拟边两端在同一楼层')
        elif (d==0 and a!=b) or owners[a]!=owners[b]:
            raise ValueError('跨层移动必须提供分组明确的 SM 零长度虚拟边')
        if bool(lengths.setdefault((g,a,b),d))!=bool(d):raise ValueError('拓扑边类型不一致')
    return owners
