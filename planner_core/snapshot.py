"""Private copies of request snapshots, including repeated edges."""
from copy import deepcopy


_SCALARS = (str, int, float, bool, type(None))


def copy_snapshot(value):
    """Only flat JSON edges can skip recursive copying. Keep aliases and order."""
    body = value.get("payload", value) if type(value) is dict else None
    data = body.get("data", body) if type(body) is dict else None
    edges = data.get("pathList") if type(data) is dict else None
    if type(edges) is not list:
        return deepcopy(value)

    memo = {}
    copied = []
    for edge in edges:
        if type(edge) is not dict:
            return deepcopy(value)
        for key, item in edge.items():
            if type(key) is not str or type(item) not in _SCALARS:
                return deepcopy(value)
        ref = id(edge)
        if ref not in memo:
            memo[ref] = edge.copy()
        copied.append(memo[ref])
    memo[id(edges)] = copied
    return deepcopy(value, memo)
