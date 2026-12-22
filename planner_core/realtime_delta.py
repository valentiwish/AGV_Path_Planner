"""Realtime push delta tracking for the interface log.

Realtime snapshots repeat the full downstream state every frame, so an
interesting event (a new topology node, a newly forbidden point, a changed
control area, ...) is invisible unless consecutive frames are compared.  This
module renders an explicit change block listing added/removed items, and stays
silent when nothing changed.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_MAX_RENDER_ITEMS = 40


def _stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _group_name(value: Any) -> str:
    text = "" if value is None else str(value)
    return text or "-"


def _station(value: Any) -> str:
    return "" if value is None else str(value)


def _step_label(step: Mapping[str, Any]) -> str:
    return (
        f"{step.get('taskId')}:"
        f"{_station(step.get('startPoint'))}->{_station(step.get('endPoint'))}"
    )


def _steps_state(raw: Any) -> Tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(
        _step_label(step) if isinstance(step, Mapping) else str(step)
        for step in raw
    )


def _area_label(area: Mapping[str, Any]) -> str:
    name = area.get("areaName")
    if name:
        return str(name)
    return json.dumps(area, ensure_ascii=False, sort_keys=True)


def _area_state(area: Mapping[str, Any]) -> str:
    return json.dumps(
        {str(key): area.get(key) for key in sorted(area)},
        ensure_ascii=False,
        sort_keys=True,
    )


def _status_state(status: Mapping[str, Any]) -> str:
    package = status.get("task_status_package")
    if isinstance(package, Mapping):
        detail = (
            f"info={package.get('info')} "
            f"target={package.get('target_name')} "
            f"percentage={package.get('percentage')}"
        )
    else:
        detail = f"package={package}"
    return f"ret_code={status.get('ret_code')} {detail}"


def _payload_state(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Reduce a realtime payload to the comparable state used for diffing."""
    data = payload.get("data") if isinstance(payload, Mapping) else None
    data = data if isinstance(data, Mapping) else {}

    nodes: set = set()
    edges: set = set()
    for edge in data.get("pathList") or []:
        if not isinstance(edge, Mapping):
            continue
        group = _group_name(edge.get("groupName"))
        start = _station(edge.get("startPoint"))
        end = _station(edge.get("endPoint"))
        nodes.add(f"{group}|{start}")
        nodes.add(f"{group}|{end}")
        edges.add(f"{group}:{start}->{end}")

    forbidden = data.get("forbiddenArea")
    forbidden = forbidden if isinstance(forbidden, Mapping) else {}
    forbidden_points = {
        _station(point) for point in (forbidden.get("forbiddenPoints") or [])
    }
    forbidden_paths = set()
    for path in forbidden.get("forbiddenPaths") or []:
        if not isinstance(path, Mapping):
            continue
        forbidden_paths.add(
            f"{_group_name(path.get('groupName'))}:"
            f"{_station(path.get('startPoint'))}->{_station(path.get('endPoint'))}"
        )

    areas: Dict[str, str] = {}
    for area in data.get("controlAreas") or []:
        if isinstance(area, Mapping):
            areas[_area_label(area)] = _area_state(area)

    agents: Dict[str, str] = {}
    for agent in data.get("agents") or []:
        if not isinstance(agent, Mapping):
            continue
        agents[_station(agent.get("robotName"))] = (
            f"{_group_name(agent.get('groupName'))}:"
            f"{_station(agent.get('startPoint'))}->{_station(agent.get('endPoint'))}"
        )

    nav = {
        str(robot): _steps_state(steps)
        for robot, steps in (data.get("navTaskQueueMap") or {}).items()
    }
    running = {
        str(robot): _steps_state(steps)
        for robot, steps in (data.get("runningTaskMap") or {}).items()
    }
    status = {
        str(robot): _status_state(value)
        for robot, value in (data.get("taskStatusMap") or {}).items()
        if isinstance(value, Mapping)
    }
    elevator = {
        str(robot): str(value)
        for robot, value in (data.get("robotForElevatorFSMMap") or {}).items()
    }
    # lockedStations is keyed by physical station and valued by the locking robot.
    locked = {
        _station(station): _station(robot)
        for station, robot in (data.get("lockedStations") or {}).items()
    }

    return {
        "nodes": nodes,
        "edges": edges,
        "forbidden_points": forbidden_points,
        "forbidden_paths": forbidden_paths,
        "areas": areas,
        "agents": agents,
        "locked": locked,
        "nav": nav,
        "running": running,
        "status": status,
        "elevator": elevator,
    }


class RealtimeDeltaTracker:
    """Thread-safe diff between consecutive realtime snapshots."""

    def __init__(self, max_items: int = _MAX_RENDER_ITEMS) -> None:
        self._lock = threading.Lock()
        self._previous: Optional[Dict[str, Any]] = None
        self._max_items = max(1, int(max_items))

    def observe(
        self,
        payload: Mapping[str, Any],
        *,
        request_id: Optional[str] = None,
    ) -> Optional[str]:
        """Return a rendered change block, or None when nothing changed.

        The first observed frame only establishes the baseline and returns a
        single baseline block; later frames return a block only on change.
        """
        try:
            current = _payload_state(payload)
        except Exception:
            return None
        with self._lock:
            previous = self._previous
            self._previous = current
        if previous is None:
            return self._baseline_block(current, request_id)
        return self._delta_block(previous, current, request_id)

    # ----- rendering helpers -----
    def _render(self, items: Iterable[Any]) -> str:
        values = [str(item) for item in items]
        if len(values) > self._max_items:
            head = values[: self._max_items]
            return (
                json.dumps(head, ensure_ascii=False)
                + f" ...(+{len(values) - self._max_items} more)"
            )
        return json.dumps(values, ensure_ascii=False)

    def _set_lines(self, prefix: str, added: Iterable[str], removed: Iterable[str]) -> List[str]:
        lines: List[str] = []
        added_values = sorted(str(item) for item in added)
        removed_values = sorted(str(item) for item in removed)
        if added_values:
            lines.append(f"{prefix}_added = {self._render(added_values)}")
        if removed_values:
            lines.append(f"{prefix}_removed = {self._render(removed_values)}")
        return lines

    def _dict_lines(self, prefix: str, previous: Mapping[str, str], current: Mapping[str, str]) -> List[str]:
        lines: List[str] = []
        added = sorted(current.keys() - previous.keys())
        removed = sorted(previous.keys() - current.keys())
        changed = sorted(
            key for key in current.keys() & previous.keys() if current[key] != previous[key]
        )
        if added:
            lines.append(f"{prefix}_added = {self._render(added)}")
        if removed:
            lines.append(f"{prefix}_removed = {self._render(removed)}")
        if changed:
            lines.append(f"{prefix}_changed = {self._render(changed)}")
            for key in changed[: self._max_items]:
                lines.append(f"{prefix}[{key}] = {previous[key]} -> {current[key]}")
        return lines

    def _steps_lines(self, prefix: str, previous: Mapping[str, Tuple[str, ...]], current: Mapping[str, Tuple[str, ...]]) -> List[str]:
        lines: List[str] = []
        added = sorted(current.keys() - previous.keys())
        removed = sorted(previous.keys() - current.keys())
        if added:
            lines.append(f"{prefix}_robots_added = {self._render(added)}")
        if removed:
            lines.append(f"{prefix}_robots_removed = {self._render(removed)}")
        for robot in sorted(current.keys() & previous.keys()):
            old, new = previous[robot], current[robot]
            if old == new:
                continue
            added_steps = [step for step in new if step not in old]
            removed_steps = [step for step in old if step not in new]
            detail: List[str] = []
            if added_steps:
                detail.append(f"added={self._render(added_steps)}")
            if removed_steps:
                detail.append(f"removed={self._render(removed_steps)}")
            if not detail:
                detail.append(f"reordered {len(old)}->{len(new)}")
            lines.append(f"{prefix}[{robot}] = {' '.join(detail)}")
        return lines

    def _baseline_block(self, state: Mapping[str, Any], request_id: Optional[str]) -> str:
        lines = [_stamp(), "[REALTIME DELTA]", "baseline = true"]
        if request_id:
            lines.append(f"request_id = {request_id}")
        lines.extend([
            "[TOPO]",
            f"nodes = {len(state['nodes'])}",
            f"edges = {len(state['edges'])}",
            "[FORBIDDEN]",
            f"points = {len(state['forbidden_points'])}",
            f"paths = {len(state['forbidden_paths'])}",
            "[AGENTS]",
            f"robots = {len(state['agents'])}",
            f"control_areas = {len(state['areas'])}",
            f"locked_stations = {len(state['locked'])}",
        ])
        return "\n".join(lines)

    def _delta_block(
        self,
        previous: Mapping[str, Any],
        current: Mapping[str, Any],
        request_id: Optional[str],
    ) -> Optional[str]:
        sections: List[Tuple[str, List[str]]] = [
            ("TOPO", self._set_lines("nodes", current["nodes"] - previous["nodes"], previous["nodes"] - current["nodes"])
                     + self._set_lines("edges", current["edges"] - previous["edges"], previous["edges"] - current["edges"])),
            ("FORBIDDEN", self._set_lines("points", current["forbidden_points"] - previous["forbidden_points"], previous["forbidden_points"] - current["forbidden_points"])
                          + self._set_lines("paths", current["forbidden_paths"] - previous["forbidden_paths"], previous["forbidden_paths"] - current["forbidden_paths"])),
            ("CONTROL_AREAS", self._dict_lines("areas", previous["areas"], current["areas"])),
            ("LOCKED", self._dict_lines("locked", previous["locked"], current["locked"])),
            ("AGENTS", self._dict_lines("agents", previous["agents"], current["agents"])),
            ("NAV_QUEUE", self._steps_lines("nav", previous["nav"], current["nav"])),
            ("RUNNING_TASKS", self._steps_lines("running", previous["running"], current["running"])),
            ("TASK_STATUS", self._dict_lines("status", previous["status"], current["status"])),
            ("ELEVATOR", self._dict_lines("elevator", previous["elevator"], current["elevator"])),
        ]
        changed_sections = [(name, lines) for name, lines in sections if lines]
        if not changed_sections:
            return None
        block = [_stamp(), "[REALTIME DELTA]"]
        if request_id:
            block.append(f"request_id = {request_id}")
        for name, lines in changed_sections:
            block.append(f"[{name}]")
            block.extend(lines)
        return "\n".join(block)
