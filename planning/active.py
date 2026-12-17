"""One active request lifecycle per communication mode. Preview never commits a plan."""
from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from fastapi import HTTPException, Request, Response

from planner_runtime import StageTimes, solver_scope
from planning.scope import preview_fleet, select_queues, changed_routes, request_robots
from planning.search import NoPathError


# The coordinator polls for 60 s. Retain diagnostics and callback identities
# across two such windows, including the time taken by a polling cycle.
HISTORY_SECONDS = 120.0


class ActiveJobs:
    def __init__(self, mode, stay, converter, callback, log):
        self.mode, self.stay = mode, stay
        self.convert, self.callback, self.log = converter, callback, log
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rds-active-plan")
        self.lock = threading.RLock()
        self.jobs = {}
        self.runner = self.on_ready = self.on_no_path = None

    def configure_plan_runner(self, runner):
        self.runner = runner

    def configure_context_ready_hook(self, hook):
        self.on_ready = hook

    def configure_no_path_hook(self, hook):
        self.on_no_path = hook

    def owns(self, task_id):
        with self.lock:
            return task_id in self.jobs

    def get_job(self, task_id):
        with self.lock:
            job = self.jobs.get(task_id)
            if job is None:
                return None
            # The raw request and trace have a single owner. Never copy them into status responses.
            snapshot = {k: v for k, v in job.items() if k not in ("payload", "trace", "expires", "search")}
        return deepcopy(snapshot)

    def job_status(self, task_id: str) -> dict:
        job = self.get_job(task_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown taskId")
        return job

    def _prune(self):
        now = time.monotonic()
        for task_id in [key for key, job in self.jobs.items() if job.get("expires", float("inf")) <= now]:
            job = self.jobs.pop(task_id)
            if job["state"] == "WAITING_ACK":
                self.mode.log(f"[ACTIVE] expired without freeze ACK taskId={task_id}", level=30)

    def _input(self, payload, task_id, received, trace, scope, reuse):
        parts = StageTimes()
        internal = self.convert.to_internal_active(
            payload, active_plan_received_at=received, task_id=task_id,
            validated=True, commit_roles=False, stage_times=parts)
        trace.mark("转换层输入转换成功", ok=True, **parts.milliseconds())
        internal.map_data["rms_context"].update(
            active_scope=frozenset(scope), fresh_routes=not reuse, reuse_routes=reuse)
        return internal

    def _select(self, payload, trace, received, task_id):
        data = payload["data"]
        if not data["agents"]:
            raise self.convert.ContractError("data.agents must not be empty")
        names = request_robots(data)
        if not names:
            raise self.convert.ContractError("全部动作已下发，当前没有可替换队列或新路段")
        policy = os.getenv('RDS_ACTIVE_SCOPE', 'affected')
        if policy not in ('agents', 'affected'):
            raise RuntimeError("Unsupported RDS_ACTIVE_SCOPE")
        if policy == 'agents' and len(names) != len(data['agents']):
            raise self.convert.ContractError("全量模式下 agents 包含只剩已下发动作的车辆，无法返回可执行路段")
        if (policy == 'agents' or len(names) == 1 or
                not any(data.get("navTaskQueueMap", {}).get(n) for n in names)):
            return names, (tuple(names), False)

        def preview(scope, reuse=False):
            internal = self._input(payload, task_id, received, trace, scope, reuse)
            return internal, preview_fleet(internal, self.mode, self.stay, scope)

        try:
            with solver_scope(task_id, "preview", trace.started_tick):
                return select_queues(names, preview)
        except (NoPathError, self.convert.RMSInputError) as exc:
            # The existing failure callback and recovery flow requires an ACK.
            trace.mark("范围计算无可用路径", ok=False, error=str(exc))
            return names, (tuple(names), False)

    def _scope(self, payload, trace, received, task_id):
        return self._select(payload, trace, received, task_id)[0]

    async def accept(self, payload, trace, received_at, *, validated=False) -> dict:
        if not validated:
            self.convert.validate_active_envelope(payload)
        data = payload["data"]
        trace.mark("输入校验通过", ok=True)
        trace.set_request_summary(f"agents={len(data['agents'])} path_edges={len(data['pathList'])} "
                                  f"locked={len(data['lockedStations'])} areas={len(data['controlAreas'])}")
        task_id = f"PLAN_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex.upper()}"
        ids, search = await asyncio.to_thread(self._select, payload, trace, received_at, task_id)
        with self.lock:
            self._prune()
            self.jobs[task_id] = dict(task_id=task_id, state="WAITING_ACK", received_at=received_at,
                                      payload=payload, robot_ids=ids, search=search, trace=trace,
                                      expires=time.monotonic() + HISTORY_SECONDS)
        trace.mark("返回ACK 200", ok=True, taskId=task_id, mode="async_ack", robots=len(ids))
        self.mode.log(f"[TIMING] taskId={task_id} request_id={trace.request_id} stage=ack_ready "
                      f"request_ms={(time.perf_counter()-trace.started_tick)*1000:.3f}")
        return {"status": "success", "taskId": task_id, "robotIds": list(ids)}

    async def ack(self, request: Request) -> Response:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid JSON: {exc}") from exc
        if not isinstance(payload, dict) or any(not isinstance(payload.get(k), str)
                                                for k in ("status", "taskId", "message")):
            raise HTTPException(status_code=400, detail="status, taskId and message must be strings")
        task_id, status = payload["taskId"], payload["status"]
        if not task_id.strip() or not status.strip():
            raise HTTPException(status_code=400, detail="status and taskId must be non-empty")
        with self.lock:
            self._prune()
            job = self.jobs.get(task_id)
            if job is None:
                raise HTTPException(status_code=404, detail="unknown taskId")
            if job["state"] == "WAITING_ACK":
                job["ack"] = dict(payload)
                if status in ("accepted", "duplicate"):
                    job["trace"].mark("收到 RMS 冻结确认", ok=True, taskId=task_id, status=status)
                    self.mode.log(f"[TIMING] taskId={task_id} stage=freeze_ack_received "
                                  f"request_ms={(time.perf_counter()-job['trace'].started_tick)*1000:.3f}")
                    job.pop('expires')
                    job["state"] = "ACCEPTED"
                    self.executor.submit(self._run, job, time.perf_counter())
                elif status == "rejected":
                    job.update(state="REJECTED", error=payload["message"])
                    job.pop("payload")
                    job.pop("trace")
        return Response(status_code=200)

    def commit(self, task_id, context, payload, results):
        """Apply an accepted initial plan or its recovery with the same task identity."""
        self.mode.execution.business_roles(payload["data"])
        self.mode.execution.passage_session.accept(context["timeline_engine"], results, task_id)
        if self.on_ready:
            self.on_ready(task_id, context, payload)

    def _run(self, job, queued):
        task_id, ids = job["task_id"], job["robot_ids"]
        with self.lock:
            payload, trace = job.pop("payload"), job.pop("trace")
            job["state"] = "PLANNING"
        started = time.perf_counter()
        enabled = os.getenv("RDS_CALLBACK_DISABLED", "0") != "1"
        attempted = False
        internal = None
        outcome = {}
        with self.log.bind_trace(trace):
            trace.mark("正式规划线程就绪", queue_ms=round((started-queued)*1000, 3))
            try:
                if self.runner is None:
                    raise RuntimeError("active planning runner is not configured")
                # Changing which cars can participate in precedence decisions
                # can lose a feasible solution. Recompute it after ACK, without
                # ever accepting a change to a queue outside the frozen set.
                frozen = tuple(ids)
                choices = ((frozen, job["search"][1]), job["search"], (frozen, True))
                with solver_scope(task_id, "formal", trace.started_tick):
                    for scope, reuse in dict.fromkeys(choices):
                        internal = self._input(payload, task_id, job["received_at"], trace, scope, reuse)
                        context = self.runner(internal, task_id, payload)
                        if context.get("final_conflicts"):
                            continue
                        timeline = context["timeline_engine"]
                        if set(changed_routes(internal, timeline)) <= set(ids):
                            break
                        trace.mark("候选触及冻结名单外队列，禁止提交", ok=False)
                    else:
                        raise self.convert.RMSInputError("active planning still has unresolved conflicts")
                trace.mark("算法规划成功", ok=True)
                inner = self.convert.build_results_from_context(payload, context, robot_ids=ids, validated=True)
                trace.mark("输出结果契约校验通过", ok=True, robots=len(inner))
                elapsed = f"{round((time.perf_counter()-started)*1000)}ms"
                with self.lock:
                    job.update(state="CALLBACK", processing_time=elapsed)
                result = {"skipped": True}
                if enabled:
                    body = self.convert.build_callback_payload(status="success", task_id=task_id,
                        processing_time=elapsed, inner_results=inner)
                    attempted = True
                    result = self.callback.send_callback_payload(body)
                    # Commit only after business acceptance. Never publish a preview,
                    # a failed result or a callback rejected by the coordinator.
                    self.commit(task_id, context, payload, inner)
                outcome.update(state="DONE", callback=result, inner_result=inner)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                trace.mark("算法执行失败" if not attempted else "回调或提交失败", ok=False, error=error)
                outcome.update(state="FAILED", error=error)
                if enabled and not attempted:
                    try:
                        body = self.convert.build_failure_callback(task_id=task_id,
                            processing_time=f"{round((time.perf_counter()-started)*1000)}ms",
                            info=self.callback.planning_failure_info(exc))
                        reply = self.callback.send_callback_payload(body)
                        outcome["failure_callback_http"] = reply["httpStatus"]
                        if internal is not None and isinstance(exc, NoPathError) and self.on_no_path:
                            self.on_no_path(task_id, internal, payload)
                    except Exception as cb_error:
                        outcome["failure_callback_error"] = f"{type(cb_error).__name__}: {cb_error}"
            finally:
                with self.lock:
                    job.update(outcome, expires=time.monotonic() + HISTORY_SECONDS)
                ok = outcome.get("state") == "DONE"
                trace.set_result(self.log.trace_summary("2.3.2", ok, http=200,
                    duration_ms=round((time.perf_counter()-started)*1000),
                    detail=f"robots={len(ids)} | {self.log.steps_summary(trace.timeline)}"))
                trace.emit(level=20 if ok else 40)

