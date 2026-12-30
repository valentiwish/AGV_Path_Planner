"""Persist confirmed WiFi routes only. Always revalidate against current RDS tasks."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from rds_planner.model import same_steps, unpack
from .audit import event
from .admission import matches


class Checkpoint:
    def __init__(self, filename, endpoint):
        self.path = Path(filename) if filename else None
        self.endpoint = endpoint
        self.saved = {}
        if not self.path:
            return
        try:
            doc = json.loads(self.path.read_text("utf8"))
            if doc["format"] == 1 and doc["endpoint"] == endpoint and isinstance(doc["cars"], dict):
                self.saved = doc["cars"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as exc:
            event("WiFi 恢复记录不可用", error=exc)

    def save(self, service, data):
        if not self.path:
            return
        planner = service.planner
        pending = {n for entry in service.deferred.values() for n in entry["job"]["updates"]}
        cars = {}
        for a in data["agents"]:
            n = a["robotName"]
            route = planner._memory.get(n)
            queue = data["navTaskQueueMap"].get(n, [])
            if (not route or not queue or n in pending or
                    service.identities.get(n) != (a["groupName"], a["endPoint"]) or
                    not matches(data, {n: route})):
                continue
            cars[n] = dict(group=a["groupName"], goal=a["endPoint"],
                           tasks=[t["taskId"] for t in queue], route=route,
                           hold=planner._holds.get(n), source=service.confirmed_stops.get(n))
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", encoding="utf8", dir=self.path.parent,
                                    delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(dict(format=1, endpoint=self.endpoint, cars=cars),
                          stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.path)
            self.saved.clear()
        except (ValueError, TypeError, OSError) as exc:
            event("WiFi 恢复记录写入失败", error=exc)
            if tmp:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def restore(self, service, data):
        if not self.saved:
            return
        p = service.planner
        restored = []
        for a in data["agents"]:
            n = a["robotName"]
            entry = self.saved.get(n)
            if not entry or n in p._memory:
                continue
            queue = data["navTaskQueueMap"].get(n, [])
            if not queue:
                continue
            try:
                path, goals, priority = entry["route"]
                path = tuple(tuple(t) for t in path)
                ids = [t["taskId"] for t in queue]
                if (entry["group"] != a["groupName"] or entry["goal"] != a["endPoint"]
                        or entry["tasks"][-len(ids):] != ids or priority not in (1, 2, 3)
                        or not same_steps(path[-len(ids):], tuple(map(unpack, queue)))):
                    continue
                route = path, tuple(goals), priority
                if not matches(data, {n: route}):
                    continue
                source = entry.get("source")
                if source:
                    service.confirmed_stops[n] = (source[0], source[1], tuple(source[2]))
                if entry.get("hold"):
                    p.sync_waiting({**p._holds, n: entry["hold"]})
                p._memory[n] = route
                service.identities[n] = (a["groupName"], a["endPoint"])
                restored.append(n)
            except (TypeError, KeyError, ValueError, IndexError) as exc:
                event("WiFi 车辆恢复记录无效", robot=n, error=exc)
        if restored:
            for n in restored:
                self.saved.pop(n)
            event("WiFi 已核对并恢复任务", robotIds=restored)
