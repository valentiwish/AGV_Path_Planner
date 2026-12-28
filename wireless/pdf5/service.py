"""WiFi adapter for the formal FastAPI entry. No access to RMS process memory."""
from collections import OrderedDict
from copy import deepcopy
import logging
import threading
import time

from rds_planner.api import _header
from rds_planner.contract import require, name
from rds_planner.gateway import Gateway, BUSY
from .fleet import FleetPlanner
from .normalize import normalize
from .admission import prepare, realign, matches, queue_evidence, forbidden_key

log = logging.getLogger("wifi.pdf5")
BAD_REQUEST = (ValueError, KeyError, TypeError, OverflowError, IndexError, AttributeError)


class _YieldToActive(Exception):
    """The passive scope is still unfrozen and RMS needs the active receipt."""


class Service(Gateway):
    def __init__(self, config):
        super().__init__(config)
        self.planner = FleetPlanner(config.get("parameters"), allow_wait_steps=True)
        self.jobs = OrderedDict()
        self.external = set()
        self.before_holds = None
        self.deferred = OrderedDict()
        self.recovery = None
        self.domain = None
        self.consumer = None
        self.accepted_frames = 0
        self._active_pending = threading.Event()
        self._start_sent = False
        self._start_busy = False

    def start(self):
        if not self.consumer or not self.consumer.is_alive():
            self.stop.clear()
            self.consumer = threading.Thread(target=self.monitor, daemon=True, name="pdf5-monitor")
            self.consumer.start()

    def close(self):
        self.stop.set()
        self.sync.set()
        self.disconnected()
        if self.consumer:
            self.consumer.join(4)

    def status(self):
        return dict(runtimeId=self.runtime, version=self.version, accepted=self.accepted_frames,
                    phase=self.phase, lastError=self.error)

    def record(self, tid, state, ids=None):
        if tid not in self.jobs:
            self.jobs[tid] = dict(task_id=tid, robot_ids=list(ids or ()))
            if len(self.jobs)>512:
                self.jobs.popitem(last=False)
        self.jobs[tid]["state"] = state

    def accept(self, snapshot, received_at=None):
        # Fully validate before advancing the version, including on a runtime change.
        try:
            require(isinstance(snapshot, dict) and set(snapshot) ==
                    {"runtimeId","version","capturedAt","validUntil","status","data"},
                    "实时帧字段不完整或包含额外字段")
            rid, v = snapshot["runtimeId"], snapshot["version"]
            require(name(rid) and type(v) is int and v >= 0 and
                    type(snapshot["capturedAt"]) is int, "实时帧标识无效")
            state = snapshot["status"]
            require(state in ("READY","INACTIVE","NOT_READY"), "快照状态无效")
            frame, ext = None, set()
            if state=="READY":
                until = snapshot["validUntil"]
                require(type(until) is int and until>snapshot["capturedAt"], "快照有效期无效")
                data, _, ext = normalize(snapshot["data"], False)
                if until>time.time()*1000:
                    frame = dict(snapshot, data=data)
            else:
                require(snapshot["data"] is None and snapshot["validUntil"] is None, "非就绪帧包含运行数据")
        except BAD_REQUEST as exc:
            log.warning("discard snapshot: %s", exc)
            return dict(accepted=False, reason=str(exc))
        with self.cv:
            if rid in self.retired or (rid==self.runtime and v<=self.version):
                return dict(accepted=False, reason="duplicate_or_late_version")
            if self.runtime and rid!=self.runtime:
                self.retired.add(self.runtime)
                self.stream_generation += 1
            if not frame:
                self.stream_generation += 1
            self.runtime, self.version = rid, v
            self.frame, self.external = frame, ext
            self.accepted_frames += 1
            self.subscribed = True
            self.cv.notify_all()
            self.sync.set()
        return dict(accepted=True, version=v)

    def receive(self, frame):
        return self.accept(frame)

    def finish_job(self, applied, state=None):
        p = self.planner
        if p._job:
            tid = p._job["task"]
            if applied:
                self._supersede(p._job["updates"])
            p.finish(tid, applied=applied)
            self.record(tid, state or ("APPLIED" if applied else "NOT_APPLIED"))
        if not applied and self.before_holds is not None:
            p.sync_waiting(self.before_holds)
        self.before_holds = None
        self.waiting = None
        self.phase = "IDLE"

    def abort(self, exc):
        self.error = str(exc)
        log.warning("session stopped: %s", exc)
        self.finish_job(False)

    def _defer_queue(self):
        # The SDK has one calculation slot. Retain the previous task's context
        # independently until the RMS exposes its queue or supersedes it.
        tid, version, since = self.waiting
        p = self.planner
        job = p._job
        holds = {**p._holds, **job.get("waiting", {})}
        self.deferred[tid] = (version, since, job.get("frozen_nav", {}),
                              job["updates"].copy(), holds)
        self.finish_job(False, state="UNCONFIRMED")

    def _supersede(self, names):
        for tid, (_, _, _, updates, _) in list(self.deferred.items()):
            for n in names:
                updates.pop(n, None)
            if not updates:
                del self.deferred[tid]

    def _observe_deferred(self, frame):
        p = self.planner
        for tid, (version, since, old, updates, holds) in list(self.deferred.items()):
            if time.monotonic() - since > 60:
                del self.deferred[tid]
                continue
            if frame["version"] <= version:
                continue
            data = frame["data"]
            verdict = queue_evidence(data, old, updates)
            full = set(updates) == set(self.jobs.get(tid, {}).get("robot_ids", ()))
            if verdict is False:
                if full:
                    self.record(tid, "NOT_APPLIED")
                del self.deferred[tid]
                continue
            # A later request may cover only part of the fleet. Restore only
            # observable routes; don't roll back a newer committed mission.
            seen = {n: item for n, item in updates.items()
                    if verdict or queue_evidence(data, old, {n: item}) is True}
            if seen:
                p._memory.update(seen)
                p.sync_waiting({**{n:v for n,v in p._holds.items() if n not in seen},
                                **{n:holds[n] for n in seen if n in holds}})
                if full and verdict:
                    self.record(tid, "APPLIED")
                for n in seen:
                    del updates[n]
                if not updates:
                    del self.deferred[tid]

    def reconcile(self, f):
        tid, version, since = self.waiting
        if f["version"] <= version:
            return False
        job = self.planner._job
        data = f["data"]
        verdict = queue_evidence(data, job.get("frozen_nav", {}), job["updates"])
        if verdict is None:
            if time.monotonic()-since > 60 or matches(data, job["updates"]):
                self._defer_queue()
                return True
            return False
        self.finish_job(verdict)
        self.last = dict(self.last, queueMatched=verdict, oldQueueDispatched=not verdict)
        return True

    def reset_domain(self):
        p = self.planner
        source = (p._job or {}).get("runtime") or p._runtime or self.domain
        self.domain = self.runtime
        if source and self.runtime and source != self.runtime:
            if p._job:
                self.finish_job(False)
            self.deferred.clear()
            self.recovery = None
            p.reset()
            self.manifests.clear()
            self.protection = None

    def active(self, body):
        # run_preview serializes active requests. Do not treat a monitor
        # critical section as a frozen session. Reserve time for the HTTP reply.
        deadline = time.monotonic() + 2.45
        try:
            require(isinstance(body,dict) and set(body)=={"data"}, "主动请求必须仅含 data")
            data, ids, fixed = normalize(body["data"], True)
        except BAD_REQUEST as exc:
            return dict(status="failed", info=str(exc))
        self._active_pending.set()
        try:
            if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
                return dict(status="failed", info="等待规划会话释放超时")
        finally:
            self._active_pending.clear()
        p = self.planner
        try:
            self.reset_domain()
            if self.waiting:
                with self.cv:
                    frame = self.frame
                if frame and frame["validUntil"] > time.time()*1000:
                    self.reconcile(frame)
            if p._job and not self.waiting:
                return dict(status="failed", info="已有规划会话")
            previous = self.before_holds if self.waiting and self.before_holds is not None else p._holds
            prepared, holds, changes = prepare(data, ids, fixed, previous)
            if self.waiting:
                # A partial active request cannot reject the preceding batch.
                # Check admission before releasing its calculation slot.
                probe = FleetPlanner(p.config, allow_wait_steps=True)
                probe.enable_staging({}, fixed)
                probe.sync_waiting({**holds, **changes})
                check = probe.accept_active(dict(data=prepared), expected=ids, fixed=fixed)
                if check["status"] != "success":
                    return check
                self._defer_queue()
            self.before_holds = deepcopy(p._holds)
            p.enable_staging({}, fixed)
            visible = {a["robotName"] for a in data["agents"]}
            hidden = {n: item for n, item in p._holds.items() if n not in visible}
            p.sync_waiting({**hidden, **holds, **changes})
            receipt = p.accept_active(dict(data=prepared), expected=ids, fixed=fixed)
            if receipt["status"] != "success":
                self.finish_job(False)
                return receipt
            job = p._job
            job.update(runtime=self.runtime, handoff=bool(self.deferred))
            self.record(job["task"], "WAITING_ACK", ids)
            self.phase = "AWAIT_ACTIVE_ACK"
            return receipt
        except BAD_REQUEST as exc:
            if not p._job and self.before_holds is not None:
                self.finish_job(False)
            return dict(status="failed", info=str(exc))
        finally:
            self.lock.release()

    def ack(self, ack):
        require(isinstance(ack, dict) and name(ack.get("taskId"))
                and isinstance(ack.get("message"), str)
                and ack.get("status") in BUSY+("rejected","accepted","duplicate"), "主动 ACK 无效")
        tid = ack["taskId"]
        if tid in self.acknowledged:
            return
        with self.lock:
            if tid in self.acknowledged:
                return
            job = self.planner._job
            require(job and job["mode"]=="active" and tid==job["task"], "任务与 ACK 不匹配")
            if ack["status"] not in ("accepted","duplicate"):
                self.finish_job(False)
                return
            self.recovery = None
            self.acknowledged.append(tid)
            with self.cv:
                job["ack_version"] = self.version
                job["ack_generation"] = self.stream_generation
            self.phase = "ACTIVE"
            self.record(tid, "ACCEPTED")
            threading.Thread(target=self.active_worker, args=(ack,), daemon=True).start()

    def active_worker(self, ack):
        with self.lock:
            p = self.planner
            job = p._job
            try:
                with self.cv:
                    # The RMS can issue more steps until it freezes the active batch.
                    # On a live feed use the first post-ACK view for moving queues.
                    # Initial dispatch and offline requests never wait for a stream.
                    # When two active requests arrive before the very first
                    # READY, the previous batch may already be moving.
                    if (job["handoff"] or (self.subscribed and self.frame)) and any(
                            p._full_active["navTaskQueueMap"].values()):
                        self.cv.wait_for(lambda: self.version != job["ack_version"] or
                                         self.stream_generation != job["ack_generation"],
                                         timeout=max(0, min(1.25, job["start"] + 1.55 - time.monotonic())))
                    frame = self.frame
                    require(job["ack_generation"] == self.stream_generation, "冻结后实时流已中断")
                    require(not job["runtime"] or job["runtime"] == self.runtime, "冻结期间调度实例已更换")
                if frame and frame["version"] > job["ack_version"]:
                    _header(frame)
                    realign(p, frame)
                job["frozen_nav"] = p._full_active["navTaskQueueMap"]
                result = p.plan(ack)
                require(not job["runtime"] or self.runtime == job["runtime"], "计算期间调度实例已更换")
            except Exception as exc:
                self.error = str(exc)
                p.diagnostics.update(reason=str(exc), totalMs=0, status="failed")
                result = dict(taskId=ack["taskId"], status="failed", processingTime="0ms", result="[]")
            try:
                self.deliver(result)
            except Exception as exc:
                self.abort(exc)

    def passive(self, frame):
        self._start_sent = self._start_busy = False
        try:
            super().passive(frame)
        except _YieldToActive:
            # No successful ACK. The next fresh snapshot must recheck the
            # scope after the active request changes the scheduling boundary.
            self.planner.finish(self.planner._job["task"], applied=False)
            self.phase = "RETRY_NEXT_FRAME"

    def send(self, endpoint, body):
        if self.cfg.get("callbacks_disabled"):
            raise ValueError("调度回调已禁用")
        if endpoint == "startPathPlanning":
            if not self._start_sent and self._active_pending.is_set():
                raise _YieldToActive
            self._start_sent = True
        reply = super().send(endpoint, body)
        if endpoint == "startPathPlanning":
            require(set(reply) == {"taskId", "status", "message"} and isinstance(reply["message"],str)
                    and reply["status"] in BUSY + ("rejected","accepted","duplicate"), "被动 ACK 格式无效")
            if reply["taskId"] == body["taskId"]:
                # RMS may already own the active slot while awaiting our reply.
                # Keep the SDK's same-ID backoff. Only a second explicit busy
                # permits handoff; never infer rejection from a transport error.
                if reply["status"] == "busy" and self._start_busy and self._active_pending.is_set():
                    raise _YieldToActive
                self._start_busy = reply["status"] == "busy"
        if endpoint == "startPathPlanning" and reply.get("taskId")==body["taskId"] and (
                reply.get("status") in ("accepted", "duplicate")):
            # Gateway.passive waits for a version strictly greater than this
            # baseline. Packets received while the write lock was pending do not count.
            with self.cv:
                job = self.planner._job
                self.record(job["task"], "ACCEPTED", job["ids"])
                self.check.update(ackVersion=self.version, selectedVersion=job["version"])
                job["version"] = max(self.version, job["version"])
                job["ack_generation"] = self.stream_generation
        return reply

    def latest(self):
        f = super().latest()
        job = self.planner._job
        if job and job.get("ack_generation", self.stream_generation) != self.stream_generation:
            raise ValueError("ACK 后实时流已中断")
        if job and job["mode"] == "passive":
            job["frozen_nav"] = f["data"]["navTaskQueueMap"]
        return f

    def deliver(self, result):
        p = self.planner
        tid = result["taskId"]
        if p._job["mode"]=="passive":
            self.check.update(solveVersion=p._version)
        failure = self._initial_failure(p._job) if result["status"] == "failed" else None
        super().deliver(result)
        if failure is not None:
            self.recovery = failure
            self.phase = "WAIT_RELEASE"
        if self.waiting:
            self.record(tid, "AWAIT_QUEUE")
        else:
            self.record(tid, "FAILED")
            if self.before_holds is not None:
                p.sync_waiting(self.before_holds)
                self.before_holds = None
        self.sync.set()

    def _initial_failure(self, job):
        """Keep the original waypoints only after a failed initial route search."""
        p = self.planner
        if job["mode"] != "active" or "solver" not in p.diagnostics or "initial" in job:
            return None
        d = p._full_active
        if p._memory or any(d["runningTaskMap"].values()) or any(d["navTaskQueueMap"].values()):
            return None
        return (self.runtime, self.version, d)

    def _resume_initial(self, frame):
        runtime, version, before = self.recovery
        data = frame["data"]
        if runtime and runtime != frame["runtimeId"]:
            self.recovery = None
            return False
        if runtime and frame["version"] <= version:
            return False
        if all(before[k] == data[k] for k in ("lockedStations", "controlAreas")) and (
                forbidden_key(before["forbiddenArea"]) == forbidden_key(data["forbiddenArea"])):
            return False
        current = {a["robotName"]: a for a in data["agents"]}
        remaining = {}
        for a in before["agents"]:
            n = a["robotName"]
            if n not in current:
                return False
            if (any(current[n][k] != a[k] for k in ("startPoint","endPoint","groupName"))
                    or data["runningTaskMap"].get(n) or data["navTaskQueueMap"].get(n)):
                self.recovery = None
                return False
            if n in before["robotRunDTOListMap"]:
                meta = deepcopy(before["robotRunDTOListMap"][n])
                stops = meta["stationList"]
                if stops and stops[0] == a["startPoint"] and (len(stops)>1 or a["startPoint"]!=a["endPoint"]):
                    stops.pop(0)
                remaining[n] = meta
        # Use the SDK's normal passive selection, confirmation, start and ACK.
        self.planner.bind_remaining(frame, remaining)
        self.recovery = None
        return True

    def monitor(self):
        seen = None
        while not self.stop.is_set():
            self.sync.wait(.25)
            self.sync.clear()
            with self.lock:
                if self._active_pending.is_set():
                    continue
                p = self.planner
                try:
                    self.reset_domain()
                    if self.waiting and time.monotonic()-self.waiting[2] > 60:
                        self._defer_queue()
                    if p._job and not self.waiting:
                        if self.phase=="AWAIT_ACTIVE_ACK" and time.monotonic()-p._job["start"]>60:
                            self.abort(ValueError("主动 ACK 超时"))
                        continue
                    with self.cv:
                        f, ext = self.frame, set(self.external)
                    if not f or f is seen:
                        continue
                    seen = f
                    _header(f)
                    if self.waiting and not self.reconcile(f):
                        continue
                    self._observe_deferred(f)
                    if self.recovery and not self._resume_initial(f):
                        continue
                    if p._runtime==f["runtimeId"] and f["version"]<=p._version:
                        continue
                    p.enable_staging({}, ext)
                    self.passive(f)
                except Exception as exc:
                    self.error = str(exc)
                    if p._job and not self.waiting:
                        self.abort(exc)
                    elif not self.waiting:
                        p._proposal = None
                        self.phase = "RETRY_NEXT_FRAME"
