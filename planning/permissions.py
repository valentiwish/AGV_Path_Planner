"""Offline station flags indexed by (map group, station), outside the RDS wire format."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from planning.conversion import RMSInputError


@lru_cache(maxsize=1)
def _load(path):
    try:
        flags = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise RMSInputError(f'Cannot load station rules {path}: {exc}') from exc
    if not isinstance(flags, dict):
        raise RMSInputError('Station rules must be grouped by map name')
    result = {}
    for group, stations in flags.items():
        if not group or not isinstance(stations, dict):
            raise RMSInputError(f'Invalid station group {group!r}')
        for name, rule in stations.items():
            if (not name or not isinstance(rule, dict) or not rule
                    or rule.keys() - {'isEnable', 'isWorkPoint', 'canTransit', 'canYield'}
                    or any(type(v) is not bool for v in rule.values())):
                raise RMSInputError(f'Invalid station flags for {group}:{name}')
            ordinary = not rule.get('isWorkPoint', False)
            result[group, name] = (rule.get('isEnable', True),
                                   rule.get('canTransit', ordinary),
                                   rule.get('canYield', ordinary))
    return result


@dataclass(frozen=True)
class StationRules:
    disabled: frozenset
    no_transit: frozenset
    no_yield: frozenset

    def permits(self, nodes):
        # A-B-A is a side visit. A-B-B-C is through traffic with a wait.
        # The task's own endpoints may be work points, including a dead end.
        route = [int(node) for node, _ in groupby(nodes)]
        if any(n in self.disabled for n in route):
            return False
        for prev, node, nxt in zip(route, route[1:], route[2:]):
            if node in (self.no_yield if prev == nxt else self.no_transit):
                return False
        return True


def for_map(keys):
    path = os.environ.get('RDS_STATION_RULES')
    if not path:
        return None
    flags = _load(path)
    blocked = [set(), set(), set()]
    for node, key in enumerate(keys):
        if key in flags:
            for mask, allowed in zip(blocked, flags[key]):
                if not allowed:
                    mask.add(node)
    return StationRules(*(frozenset(mask) for mask in blocked))
