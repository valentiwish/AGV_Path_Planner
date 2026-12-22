"""Request-local planning input. Never share dynamic state across solves or requests."""
from copy import copy, deepcopy


def distinct_edges(edges):
    """Keep the first occurrence, including direction, length and resolved elevator floors."""
    seen = set()
    for edge in edges:
        key = (edge["groupName"], edge["startPoint"], edge["endPoint"], edge["curveLength"],
               edge.get("_from_group"), edge.get("_to_group"))
        if key not in seen:
            seen.add(key)
            yield edge


def _copy_data(data):
    # The validated schema admits only flat scalar edges. Retain the complete
    # wire order and give each consumer private edge dictionaries.
    edges = data["pathList"]
    return deepcopy(data, {id(edges): [e.copy() for e in edges]})


def _fork_map(base):
    """Clone each mutable container, sharing only immutable names, keys and scalars."""
    graph = copy(base["station_topology"])
    for name, index in vars(graph).items():
        isolated = index.copy()
        if name in ("ids", "next", "lengths", "linked"):
            for key, value in index.items():
                isolated[key] = value.copy()
        setattr(graph, name, isolated)

    # Matrix.copy and dict.copy avoid descending into every immutable cell.
    result = {k: copy(v) for k, v in base.items()}
    result["station_topology"] = graph
    result["node_ids_by_name"] = {k: v.copy() for k, v in base["node_ids_by_name"].items()}
    result["topology_edges"] = [e.copy() for e in base["topology_edges"]]
    return result


class RequestMap:
    """Own a previously validated HTTP envelope. Only private copies go to solvers."""

    def __init__(self, payload):
        self.payload = payload
        self._base = None
        self._edges = None
        self._nodes = None
        self._diagnostics = []

    @classmethod
    def from_validated(cls, payload):
        return cls({"data": _copy_data(payload["data"])})

    def normalize(self, converter):
        if self._edges is None:
            # All raw records have already passed contract validation. Keep virtual
            # edges until their endpoints are resolved, including diagnostics.
            raw = self.payload["data"]["pathList"]
            seen = set()
            compact = []
            for e in raw:
                group = e.get("groupName")
                if group and group.strip():
                    key = (group, e["startPoint"], e["endPoint"], e["curveLength"])
                    if key in seen:
                        continue
                    seen.add(key)
                compact.append(e)
            edges, nodes = converter._normalize_edges(compact, self._diagnostics)
            self._edges, self._nodes = list(distinct_edges(edges)), nodes
        return self._edges

    def fresh_map(self, converter, diagnostics):
        self.normalize(converter)
        diagnostics.extend(self._diagnostics)
        if self._base is None:
            self._base = converter._build_map(self._edges, self._nodes)
        # Even mutable graph indices and matrices are isolated from runner hooks.
        return _fork_map(self._base)

    def tables(self, payload):
        if self.payload is not payload or self._base is None:
            raise ValueError("Missing or mismatched request topology")
        return self._base["station_topology"], self._edges

    def copy_data(self):
        return _copy_data(self.payload["data"])
