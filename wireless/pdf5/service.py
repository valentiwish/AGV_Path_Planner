"""WiFi adapter for the formal FastAPI entry. No access to RMS process memory."""
from collections import OrderedDict
from copy import deepcopy
from http.client import HTTPException
from urllib.error import HTTPError
import threading
import time

from rds_planner.api import _header
from rds_planner.contract import require, name
from rds_planner.gateway import Gateway, BUSY
from .audit import event, snapshot as log_snapshot
from .fleet import FleetPlanner
from .checkpoint import Checkpoint
from .normalize import normalize, pending_progress
from .admission import (due_handoff, prepare, realign, aligned_data, matches, queue_evidence,
                        forbidden_key, same_map, remaining_stops)

BAD_REQUEST = (ValueError, KeyError, TypeError, OverflowError, IndexError, AttributeError)


class _RetryNextFrame(Exception):
    """RMS has not frozen this proposal. Drop it and reselect on a fresh frame."""


class Service(Gateway):
    def __init__(self, config):
        super().__init__(config)
        self.planner = FleetPlanner(config.get("parameters"), allow_wait_steps=True)
        self.planner.progress_frame = self._passive_progress
        self.jobs = OrderedDict()
        self.external = set()
        self.before_holds = None
        self.deferred = OrderedDict()
        self.recovery = None
        self.restart = None
        self.identities = {}
        self.confirmed_stops = {}
        self.domain = None
        self.consumer = None
        self.checkpoint = Checkpoint(config.get("state_file"), self.rds)
        self.unverified = set()
        self.accepted_frames = 0
        self.frame_received = 0.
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

    def record(self, tid, state, ids=None, *, error=None):
        if tid not in self.jobs:
            self.jobs[tid] = dict(task_id=tid, robot_ids=list(ids or ()))
            if len(self.jobs)>512:
                self.jobs.popitem(last=False)
        item = self.jobs[tid]
        item["state"] = state
        if state == "APPLIED":
            item.pop("confirmation", None)
            if self.last.get("taskId") == tid:
                self.last.update(queueMatched=True, confirmation=None)
        if error is not None:
            item["error"] = str(error)
        event("会话状态", tid, state=state, robotIds=item["robot_ids"], error=error)

    def accept(self, snapshot, received_at=None):
        arrival = time.time()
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
            event("实时帧校验失败", error=exc)
            return dict(accepted=False, reason=str(exc))
        with self.cv:
            if rid in self.retired or (rid==self.runtime and v<=self.version):
                event("忽略重复或迟到帧", runtimeId=rid, version=v)
                return dict(accepted=False, reason="duplicate_or_late_version")
            if self.runtime and rid!=self.runtime:
                self.retired.add(self.runtime)
                self.stream_generation += 1
            if not frame:
                self.stream_generation += 1
            self.runtime, self.version = rid, v
            self.frame, self.external = frame, ext
            self.frame_received = arrival
            self.accepted_frames += 1
            self.subscribed = True
            self.cv.notify_all()
            self.sync.set()
        event("实时快照", runtimeId=rid, version=v, status=state, usable=frame is not None)
        log_snapshot(snapshot, received_at)
        return dict(accepted=True, version=v)

    def receive(self, frame):
        return self.accept(frame)

    def finish_job(self, applied, state=None):
        p = self.planner
        if p._job:
            tid = p._job["task"]
            if applied:
                self._supersede(p._job["updates"])
                if p._job["mode"] == "active":
                    self.restart = None
                    self.recovery = None
                    self._remember_stops(p._job["updates"].keys() | p._job.get("background", {}).keys(),
                                         p._job["sources"])
                    self.identities.update({a["robotName"]: (a["groupName"], a["endPoint"])
                                            for a in p._full_active["agents"]})
            p.finish(tid, applied=applied)
            self.record(tid, state or ("APPLIED" if applied else "NOT_APPLIED"))
        if not applied and self.before_holds is not None:
            p.sync_waiting(self.before_holds)
        self.before_holds = None
        self.waiting = None
        self.phase = "IDLE"

    def abort(self, exc):
        self.error = str(exc)
        tid = (self.planner._job or {}).get("task")
        event("会话中止", tid, phase=self.phase, error=exc)
        if tid in self.jobs:
            self.jobs[tid]["error"] = str(exc)
        self.finish_job(False)

    def _remember_stops(self, names, sources):
        for n in names:
            if n in sources:
                self.confirmed_stops[n] = sources[n]
            else:
                self.confirmed_stops.pop(n, None)

    def _job_identities(self):
        p = self.planner
        identities = self.identities.copy()
        if p._job["mode"] == "active":
            identities.update({a["robotName"]: (a["groupName"], a["endPoint"])
                               for a in p._full_active["agents"]})
        return identities

    @staticmethod
    def _same_missions(data, updates, identities):
        for agent in data["agents"]:
            n = agent["robotName"]
            if n in updates and n in identities and identities[n] != (agent["groupName"], agent["endPoint"]):
                return False
        return True

    def _queue_diagnostics(self, tid, frame, job, identities):
        """Explain missing application evidence without changing the verdict."""
        data = frame["data"]
        agents = {a["robotName"]: a for a in data["agents"]}
        details = []
        for n, route in job["updates"].items():
            agent = agents.get(n)
            group, goal = identities.get(n, (None, None))
            if not agent:
                reason = "AGENT_MISSING"
            elif group and group != agent["groupName"]:
                reason = "GROUP_CHANGED"
            elif goal and agent["endPoint"] != goal:
                reason = "GOAL_CHANGED"
            elif not matches(data, {n: route}):
                reason = "QUEUE_OR_BOUNDARY_MISMATCH"
            elif queue_evidence(data, job.get("frozen_nav", {}), {n: route}) is True:
                reason = "MATCHED_WAITING_BATCH"
            else:
                reason = "NO_REPLACEMENT_EVIDENCE"
            details.append(dict(robot=n, reason=reason, expectedGoal=goal or
                                (route[0][-1][1] if route[0] else None),
                                actualGoal=agent and agent["endPoint"],
                                queued=len(data["navTaskQueueMap"].get(n, [])),
                                issued=len(data["runningTaskMap"].get(n, [])),
                                held=sorted(k for k, owner in data["lockedStations"].items()
                                            if owner == n)))
        detail = dict(runtimeId=frame["runtimeId"], version=frame["version"], robots=details)
        item = self.jobs.get(tid)
        if item is None:
            return
        previous = item.get("confirmation", {})
        item["confirmation"] = detail
        if self.last.get("taskId") == tid:
            self.last.update(queueMatched=False, confirmation=detail)
        if previous.get("robots") != details:
            event("队列应用待核实", tid, **detail)

    def _defer_queue(self, frame=None):
        # The SDK has one calculation slot. Retain the previous task's context
        # independently until the RMS exposes its queue or supersedes it.
        tid, version, since = self.waiting
        p = self.planner
        job = p._job
        if frame is not None:
            self._queue_diagnostics(tid, frame, job, self._job_identities())
        else:
            event("未取得更新队列", tid, version=version)
        self.deferred[tid] = dict(version=version, since=since, job=job,
                                  holds={**p._holds, **job.get("waiting", {})},
                                  identities=self._job_identities(),
                                  predecessor=p._applied_order)
        self.finish_job(False, state="UNCONFIRMED")

    def _supersede(self, names):
        # An overlapping replacement invalidates evidence for the old batch.
        for tid, entry in list(self.deferred.items()):
            if set(names).intersection(entry["job"]["updates"]):
                del self.deferred[tid]

    def _observe_deferred(self, frame):
        p = self.planner
        data = frame["data"]
        for tid, entry in list(self.deferred.items()):
            if time.monotonic() - entry["since"] > 60:
                del self.deferred[tid]
                continue
            if frame["version"] <= entry["version"]:
                continue
            job = entry["job"]
            updates = job["updates"]
            identities = entry["identities"]
            if not self._same_missions(data, updates, identities):
                self._queue_diagnostics(tid, frame, job, identities)
                del self.deferred[tid]
                continue
            verdict = queue_evidence(data, job.get("frozen_nav", {}), updates)
            if verdict is None:
                self._queue_diagnostics(tid, frame, job, identities)
                continue
            del self.deferred[tid]
            if not verdict:
                self.record(tid, "NOT_APPLIED")
                continue

            # Preserve SDK commit bookkeeping only if no later plan was applied.
            # Never roll the fleet's ordering hints back over a newer commit.
            background = {n: item for n, item in job.get("background", {}).items()
                          if matches(data, {n: item}) and
                          self._same_missions(data, {n}, identities)}
            if entry["predecessor"] == p._applied_order:
                p._job = dict(job, background=background)
                try:
                    p.finish(tid, applied=True)
                finally:
                    p._job = None
            else:
                background = {n: item for n, item in background.items() if n not in p._memory}
                p._memory.update({**background, **updates})
            seen = updates.keys() | background.keys()
            if "sources" in job:
                self._remember_stops(seen, job["sources"])
            self.identities.update({n: identities[n] for n in seen if n in identities})
            holds = entry["holds"]
            p.sync_waiting({**{n: v for n, v in p._holds.items() if n not in updates},
                            **{n: holds[n] for n in updates if n in holds}})
            self.record(tid, "APPLIED")
            self.checkpoint.save(self, data)

    def reconcile(self, f):
        tid, version, since = self.waiting
        if f["version"] <= version:
            return False
        job = self.planner._job
        data = f["data"]
        if not self._same_missions(data, job["updates"], self._job_identities()):
            self._defer_queue(f)
            return True
        verdict = queue_evidence(data, job.get("frozen_nav", {}), job["updates"])
        if verdict is None and job.get("handoff") and len(job["updates"]) == 1:
            # RMS reuses task IDs for an identical suffix. Actual departure from
            # the latched bay is positive evidence that this handoff was applied.
            n = job["handoff"]
            path = job["updates"][n][0]
            if (path and matches(data, job["updates"]) and
                    len(data["navTaskQueueMap"].get(n, [])) < len(path)):
                verdict = True
        if verdict is None:
            # A stored response does not prove replacement. Quarantine only
            # the unconfirmed robots and keep processing this READY frame.
            self._defer_queue(f)
            return True
        self.finish_job(verdict)
        if verdict:
            self.checkpoint.save(self, data)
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
            self.restart = (p._memory.copy(), deepcopy(p._holds), self.identities.copy()) if p._memory else None
            self.identities.clear()
            self.confirmed_stops.clear()
            p.reset()
            self.manifests.clear()
            self.protection = None

    def _progress_frame(self, received, generation, until, version=-1):
        """Wait only inside the current phase budget. Never cross a stream reset."""
        with self.cv:
            while generation == self.stream_generation and not self.stop.is_set():
                frame = self.frame
                if (frame and frame["version"] > version and self.frame_received >= received
                        and frame["validUntil"] > time.time() * 1000
                        and not any(pending_progress(frame["data"]))):
                    return frame
                remaining = until - time.monotonic()
                if remaining <= 0:
                    break
                self.cv.wait(remaining)
        return None

    def active(self, body, received_at=None):
        # run_preview serializes active requests. Do not treat a monitor
        # critical section as a frozen session. Reserve time for the HTTP reply.
        started = time.monotonic()
        received = received_at or time.time()
        received_tick = started - max(0., time.time() - received)
        deadline = received_tick + 2.45
        with self.cv:
            request_runtime = self.runtime
            request_generation = self.stream_generation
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
            if not p._job:
                self.checkpoint.restore(self, data)
            if self.waiting:
                with self.cv:
                    frame = self.frame
                if frame and frame["validUntil"] > time.time()*1000:
                    self.reconcile(frame)
                # A new active DTO can expose the previous applied batch
                # before the next READY. Only accept positive queue evidence.
                if (self.waiting and self._same_missions(data, p._job["updates"], self._job_identities())
                        and queue_evidence(data, p._job.get("frozen_nav", {}), p._job["updates"]) is True):
                    self.finish_job(True)
                self.checkpoint.save(self, data)
            if p._job and not self.waiting:
                return dict(status="failed", info="已有规划会话")
            missing = list(pending_progress(data))
            if missing:
                event("主动受理等待执行进度", robotIds=missing)
                frame = self._progress_frame(received, request_generation, deadline - .8)
                require(frame is not None, "未取得与执行段一致的控制器进度 " + ",".join(missing))
                selected = set(ids) - fixed
                aligned = aligned_data(data, selected, frame["data"])
                p.check_alignment(data, aligned, selected, fixed)
                data = aligned
                fixed = fixed & {a["robotName"] for a in data["agents"]}
                event("主动受理进度复核通过", version=frame["version"], robotIds=missing)
            previous = self.before_holds if self.waiting and self.before_holds is not None else p._holds
            handoff = due_handoff(data, ids, previous)
            if handoff:
                previous = {n: item for n, item in previous.items() if n != handoff}
            prepared, holds, changes, sources = prepare(
                data, ids, fixed, previous, self.confirmed_stops, p._memory)
            requested = ids
            ids, witness = p.scope(prepared, requested, fixed, {**holds, **changes}, deadline, handoff)
            event("主动选车", requested=requested, selected=ids,
                  scopeMs=witness[2].get("scopeMs") if witness else None)
            if request_runtime and request_runtime != self.runtime:
                raise ValueError("受理期间调度实例已更换")
            require(time.monotonic() < deadline, "主动选车超过受理时限")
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
            receipt = p.accept_active(dict(data=prepared), expected=ids, fixed=fixed,
                                      witness=witness)
            if receipt["status"] != "success":
                self.finish_job(False)
                return receipt
            job = p._job
            if time.monotonic() >= deadline or (request_runtime and self.runtime != request_runtime):
                self.finish_job(False)
                return dict(status="failed", info="主动受理超时或实例已变化")
            job.update(runtime=self.runtime, received=received, generation=request_generation, sources=sources,
                       handoff=handoff, received_tick=received_tick, admitted_at=time.monotonic())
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
        event("主动冻结应答", tid, status=ack["status"], message=ack["message"])
        if tid in self.acknowledged:
            return
        with self.lock:
            if tid in self.acknowledged:
                return
            job = self.planner._job
            require(job and job["mode"]=="active" and tid==job["task"], "任务与 ACK 不匹配")
            if ack["status"] not in ("accepted","duplicate"):
                self.jobs[tid]["error"] = ack["message"] or ack["status"]
                self.finish_job(False)
                return
            self.acknowledged.append(tid)
            with self.cv:
                job["ack_at"] = time.monotonic()
                job["ack_version"] = self.version
                job["ack_generation"] = self.stream_generation
            self.phase = "ACTIVE"
            self.record(tid, "ACCEPTED")
            threading.Thread(target=self.active_worker, args=(ack,), daemon=True).start()

    def active_worker(self, ack):
        with self.lock:
            p = self.planner
            job = p._job
            stage = "冻结复核"
            try:
                with self.cv:
                    # ACK has no boundary version. A selected NAV suffix can
                    # advance between a pre-ACK sample and the RMS write lock.
                    # A new car alone, or a fully issued suffix, cannot do so.
                    frame = self.frame if self.frame_received >= job["received"] else None
                    queued = {n for n in job["ids"] if p._full_active["navTaskQueueMap"].get(n)}
                    if queued and frame:
                        visible = {a["robotName"] for a in frame["data"]["agents"]}
                        queued = {n for n in queued if n not in visible or
                                  frame["data"]["navTaskQueueMap"].get(n)}
                    if queued:
                        self.cv.wait_for(lambda: self.version > job["ack_version"] or
                                         self.stream_generation != job["generation"] or self.stop.is_set(),
                                         timeout=1.35)
                        frame = self.frame
                        require(frame and frame["version"] > job["ack_version"],
                                "入选车辆仍有待发段，未取得可验证冻结边界的更新帧")
                    require(job["generation"] == job["ack_generation"] == self.stream_generation,
                            "主动受理后实时流已中断")
                    require(not job["runtime"] or job["runtime"] == self.runtime, "冻结期间调度实例已更换")
                event("主动冻结复核", ack["taskId"], ackVersion=job["ack_version"],
                      runtimeId=self.runtime, frameVersion=frame["version"] if frame else None)
                if frame:
                    _header(frame)
                    try:
                        realign(p, frame)
                    except ValueError as exc:
                        # A dispatch can precede controller feedback by multiple frames.
                        event("冻结镜像待复核", ack["taskId"], version=frame["version"], error=exc)
                        retry = self._progress_frame(job["received"], job["generation"],
                                                     job["ack_at"] + 1.8, frame["version"])
                        if not retry or retry["runtimeId"] != frame["runtimeId"]:
                            raise
                        _header(retry)
                        realign(p, retry)
                        event("冻结镜像复核通过", ack["taskId"], version=retry["version"])
                job["frozen_nav"] = p._full_active["navTaskQueueMap"]
                stage = "主动规划"
                # The SDK uses job.start for both solve and final validation.
                # Keep the original timestamp for lifecycle and end-to-end logging.
                job["start"] = time.monotonic()
                result = p.plan(ack)
                event("主动耗时", ack["taskId"],
                      admissionMs=round((job["admitted_at"]-job["received_tick"])*1000, 2),
                      ackWaitMs=round((job["ack_at"]-job["admitted_at"])*1000, 2),
                      freezeMs=round((job["start"]-job["ack_at"])*1000, 2),
                      solveMs=result["processingTime"],
                      totalMs=round((time.monotonic()-job["received_tick"])*1000, 2))
                require(not job["runtime"] or self.runtime == job["runtime"], "计算期间调度实例已更换")
                require(job["ack_generation"] == self.stream_generation, "计算期间实时流已中断")
            except Exception as exc:
                self.error = str(exc)
                event(stage, ack["taskId"], error=exc)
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
        except _RetryNextFrame as reason:
            job = self.planner._job
            event(str(reason), job["task"], version=self.version, selectedVersion=job["version"],
                  robotIds=job["ids"])
            self.planner.finish(job["task"], applied=False)
            self.phase = "RETRY_NEXT_FRAME"
        finally:
            event("被动复核", runtimeId=frame["runtimeId"], version=frame["version"],
                  phase=self.phase, decision=self.check.get("status"),
                  reason=self.check.get("reason"))

    def send(self, endpoint, body):
        if endpoint != "startPathPlanning" or self.cfg.get("callbacks_disabled"):
            return self._send_once(endpoint, body)
        # Keep one notice and one taskId across uncertain HTTP outcomes. A
        # transport timeout can mean the receiver has already frozen this task.
        job = self.planner._job
        generation = self.pending_generation
        uncertain = False
        for attempt in range(3):
            if attempt:
                if self.stop.wait(.12 * 2**(attempt-1)):
                    raise ValueError("被动通知已停止")
                require(self.stream_generation == generation and self.runtime == self.planner._runtime,
                        "通知重试期间实时流或调度实例已变化")
                if not uncertain:
                    latest = self.latest()
                    if latest["version"] > job["version"]:
                        job["start"] = time.monotonic()
                        if not self.planner.recheck_scope(latest):
                            # Explicit non-acceptance only. Keep the same task ID
                            # for uncertain deliveries and for valid retries.
                            raise _RetryNextFrame("被动通知未受理且原范围已变化，等待新帧重选")
            try:
                reply = self._send_once(endpoint, body)
                require(reply["taskId"] == body["taskId"], "被动 ACK 任务编号不匹配")
            except (OSError, HTTPException, ValueError) as exc:
                if attempt == 2:
                    raise ValueError("原编号被动通知未获有效应答") from exc
                uncertain = True
                continue
            if reply["status"] not in BUSY:
                return reply
            self.planner.plan(reply)
        raise ValueError("原编号被动通知重试后仍未受理")

    def _send_once(self, endpoint, body):
        if self.cfg.get("callbacks_disabled"):
            raise ValueError("调度回调已禁用")
        if endpoint == "startPathPlanning":
            if not self._start_sent and self._active_pending.is_set():
                raise _RetryNextFrame("未冻结的被动通知让出会话")
            self._start_sent = True
        tid = body["taskId"]
        event("发送调度请求", tid, endpoint=endpoint, status=body.get("status"),
              robotIds=body.get("robotIds"), runtimeId=self.runtime, version=self.version)
        try:
            reply = super().send(endpoint, body)
        except Exception as exc:
            event("调度请求异常", tid, endpoint=endpoint, error=exc)
            # SDK retries OSError/ValueError. Do not convert a definitive HTTP
            # rejection or a malformed result receipt into a transport retry.
            if isinstance(exc, HTTPError):
                exc.close()
                if not 500 <= exc.code < 600:
                    raise RuntimeError(f"{endpoint} HTTP {exc.code}") from exc
            if endpoint == "getPathPlanningTask" and isinstance(exc, ValueError):
                raise RuntimeError("结果回执不是有效 JSON 对象") from exc
            raise
        event("调度应答", tid, endpoint=endpoint, code=reply.get("code"),
              status=reply.get("status"), replyTaskId=reply.get("taskId"),
              message=reply.get("message", reply.get("msg")))
        if endpoint == "getPathPlanningTask":
            code = reply.get("code")
            if type(code) is not int or code != 200:
                raise RuntimeError(f"调度拒绝结果回调，业务 code={code!r}")
        if endpoint == "startPathPlanning":
            require(set(reply) == {"taskId", "status", "message"} and isinstance(reply["message"],str)
                    and reply["status"] in BUSY + ("rejected","accepted","duplicate"), "被动 ACK 格式无效")
            if reply["taskId"] == body["taskId"]:
                # RMS may already own the active slot while awaiting our reply.
                # Keep the same task ID. Only a second explicit busy
                # permits handoff; never infer rejection from a transport error.
                if reply["status"] == "busy" and self._start_busy and self._active_pending.is_set():
                    raise _RetryNextFrame("未冻结的被动通知让出会话")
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
                job["ack_generation"] = self.pending_generation
                job["start"] = time.monotonic()
        return reply

    def _passive_progress(self, job, frame):
        # The gateway already waited for a newer version. Only spend the
        # remainder of that same window if controller feedback is delayed.
        if not any(pending_progress(frame["data"])):
            return frame
        newer = self._progress_frame(0., job["ack_generation"], job["start"] + 1.65,
                                     frame["version"])
        return newer or frame

    def latest(self):
        f = super().latest()
        job = self.planner._job
        if job and job.get("ack_generation", self.stream_generation) != self.stream_generation:
            raise ValueError("ACK 后实时流已中断")
        if job and job["mode"] == "passive":
            if job.get("accepted") and "ack_generation" in job:
                f = self._passive_progress(job, f)
                require(job["ack_generation"] == self.stream_generation, "ACK 后实时流已中断")
            job["frozen_nav"] = f["data"]["navTaskQueueMap"]
        return f

    def deliver(self, result):
        p = self.planner
        tid = result["taskId"]
        if p._job["mode"]=="passive":
            self.check.update(solveVersion=p._version)
        failed = result["status"] == "failed"
        reason = (p.diagnostics.get("reason") or "规划未返回路径") if failed else None
        event("规划结果", tid, mode=p._job["mode"], robotIds=p._job["ids"],
              status=result["status"], processingTime=result["processingTime"],
              failureCode=p.diagnostics.get("failureCode"), error=reason,
              outsideIds=p.diagnostics.get("outsideIds"), resource=p.diagnostics.get("resource"),
              atSeconds=p.diagnostics.get("atSeconds"))
        if failed and tid in self.jobs:
            self.jobs[tid]["error"] = reason
        failure = self._initial_failure(p._job) if failed else None
        if not failed:
            # NAV step IDs do not include the planning taskId. Once a newer
            # result can reach RMS, its suffix cannot confirm an older batch.
            # Retire overlapping evidence before the first send (also covers
            # a lost callback response). Keep the old job UNCONFIRMED.
            self._supersede(p._job["updates"])
        super().deliver(result)
        if failure is not None:
            self.recovery = failure
            self.phase = "WAIT_RELEASE"
        if self.waiting:
            self.record(tid, "AWAIT_QUEUE")
        else:
            self.record(tid, "FAILED", error=reason)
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
        if (before["lockedStations"] == data["lockedStations"]
                and forbidden_key(before["forbiddenArea"]) == forbidden_key(data["forbiddenArea"])
                and before["robotForElevatorFSMMap"] == data["robotForElevatorFSMMap"]
                and same_map(before, data)):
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
                meta["stationList"] = remaining_stops(a, meta["stationList"])
                remaining[n] = meta
            else:
                remaining[n] = dict(stationList=[a["endPoint"]], priority=1)
        # Use the SDK's normal passive selection, confirmation, start and ACK.
        self.planner.bind_remaining(frame, remaining)
        self.identities.update({n: (current[n]["groupName"], current[n]["endPoint"])
                                for n in remaining})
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
                    self.checkpoint.restore(self, f["data"])
                    self._observe_deferred(f)
                    if self.restart:
                        try:
                            p.restore_remaining(f, self.restart)
                        except BAD_REQUEST as exc:
                            self.phase = "WAIT_REMAINING"
                            self.error = str(exc)
                            event("等待可核实的剩余任务", runtimeId=self.runtime, error=exc)
                            continue
                        self.identities.update({a["robotName"]: (a["groupName"], a["endPoint"])
                                                for a in f["data"]["agents"]})
                        self.restart = None
                        self.error = ""
                        event("调度重启后恢复剩余任务", runtimeId=self.runtime, version=f["version"])
                    if self.recovery and not self._resume_initial(f):
                        continue
                    if p._runtime==f["runtimeId"] and f["version"]<=p._version:
                        continue
                    for deferred in self.deferred.values():
                        ext.update(deferred["job"]["updates"])
                    # Realtime does not include priority or the remaining business
                    # stops. Retain unknown routes as obstacles until verified.
                    unknown = {a["robotName"] for a in f["data"]["agents"]
                               if a["robotName"] not in p._memory and
                               f["data"]["navTaskQueueMap"].get(a["robotName"])} - ext
                    if unknown != self.unverified:
                        event("待主动报文核实的只读车辆", robotIds=sorted(unknown))
                        self.unverified = unknown
                    p.enable_staging({}, ext | unknown)
                    self.passive(f)
                except Exception as exc:
                    event("实时监测异常", runtimeId=self.runtime, version=self.version, error=exc)
                    self.error = str(exc)
                    if p._job and not self.waiting:
                        self.abort(exc)
                    elif not self.waiting:
                        p._proposal = None
                        self.phase = "RETRY_NEXT_FRAME"
