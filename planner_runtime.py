"""Process-wide I/O resources shared by the wireless and optical planners."""

import atexit
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter, thread_time
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from functools import wraps
from pathlib import Path
from collections import deque
from queue import Empty, Queue
from threading import Lock


_logger = logging.getLogger("agv_path_planner.algorithm")
_log_lock = Lock()
_client_lock = Lock()
_callback_client = None


class _AlgorithmFormatter(logging.Formatter):
    def format(self, record):
        # QueueListener owns this record. Render once for both sinks and rotation.
        parts = getattr(record, "stage_parts", None)
        if parts:
            record.msg += " " + " ".join(f"{name}_ms={seconds * 1000:.3f}"
                                         for name, seconds in parts.items())
            record.stage_parts = None
        return super().format(record)


class _LogQueueHandler(QueueHandler):
    def prepare(self, record):
        # This in-process queue can pass fully rendered string records by reference.
        if type(record.msg) is str and not (record.args or record.exc_info or record.stack_info):
            return record
        return super().prepare(record)

    def enqueue(self, record):
        # Backpressure on a stalled disk preserves records and bounds memory.
        self.queue.put(record)


class _BatchListener(QueueListener):
    """Free queue slots in bursts while retaining per-record delivery to both sinks."""

    def __init__(self, pending, *handlers):
        super().__init__(pending, *handlers)
        self._batch = deque()

    def dequeue(self, block):
        if self._batch:
            return self._batch.popleft()
        first = self.queue.get(block)
        if first is not self._sentinel and self.queue.qsize() >= 32:
            for _ in range(511):
                try:
                    record = self.queue.get_nowait()
                except Empty:
                    break
                self._batch.append(record)
                if record is self._sentinel:
                    break
        return first


def algorithm_logger(default_path: Path) -> logging.Logger:
    if getattr(_logger, "_algorithm_configured", False):
        return _logger
    with _log_lock:
        if getattr(_logger, "_algorithm_configured", False):
            return _logger
        configured_path = os.getenv("ALGORITHM_LOG_FILE", "").strip()
        path = Path(configured_path).expanduser() if configured_path else default_path
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=int(os.getenv("ALGORITHM_LOG_MAX_BYTES", "10485760")),
            backupCount=int(os.getenv("ALGORITHM_LOG_BACKUP_COUNT", "5")), encoding="utf-8",
        )
        console = logging.StreamHandler()
        formatter = _AlgorithmFormatter(
            "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
        )
        for handler in (console, file_handler):
            handler.setFormatter(formatter)
        pending = Queue(maxsize=4096)
        listener = _BatchListener(pending, console, file_handler)
        listener.start()
        # Drain before stopping the listener and before logging closes its files.
        atexit.register(listener.stop)
        atexit.register(pending.join)
        _logger.setLevel(getattr(logging, os.getenv("ALGORITHM_LOG_LEVEL", "INFO").upper(), logging.INFO))
        _logger.propagate = False
        _logger.addHandler(_LogQueueHandler(pending))
        _logger._algorithm_configured = True
    return _logger


_solver_scope = ContextVar("solver_timing_scope", default=None)


@contextmanager
def solver_scope(task_id, phase, request_start):
    token = _solver_scope.set((task_id, phase, request_start))
    try:
        yield
    finally:
        _solver_scope.reset(token)


def timed_solver_method(stage):
    """Accumulate one solver substage per call, including exceptional exits."""
    def decorate(method):
        @wraps(method)
        def measured(self, *args, **kwargs):
            timer = getattr(self, "stage_timing", None)
            if timer is None:
                return method(self, *args, **kwargs)
            start = perf_counter()
            try:
                return method(self, *args, **kwargs)
            finally:
                timer.add(stage, perf_counter() - start)
        return measured
    return decorate


class StageTimes:
    def __init__(self):
        self.boundary = perf_counter()
        self.parts = {}

    def add(self, stage, seconds):
        self.parts[stage] = self.parts.get(stage, 0.0) + seconds

    def part(self, stage):
        now = perf_counter()
        self.add(stage, now - self.boundary)
        self.boundary = now

    def milliseconds(self):
        return {f"{name}_ms": round(value * 1000, 3) for name, value in self.parts.items()}


class SolverTiming(StageTimes):
    """Monotonic wall-clock checkpoints for one solver invocation."""

    def __init__(self, log, source):
        self.log = log
        super().__init__()
        self.start = self.previous = self.boundary
        self.previous_cpu = thread_time()
        self.slowest_robot = None
        scope = _solver_scope.get() if source == "active" else None
        task, phase, self.request_start = scope or ("-", source, None)
        self.phase = phase
        self.prefix = f"[TIMING] taskId={task} phase={phase} run={int(self.start * 1e9)}"

    def start_profile(self, previous_stage):
        """Close the preceding part and sample CPU only around selected work."""
        self.part(previous_stage)
        self.profile_cpu = thread_time()

    def finish_profile(self, stage, robot=None):
        start = self.boundary
        self.part(stage)
        cpu = thread_time() - self.profile_cpu
        self.add(stage + "_cpu", cpu)
        elapsed = self.boundary - start
        if robot is not None and elapsed > self.parts.get("slowest_route", -1):
            self.slowest_robot = robot
            self.parts["slowest_route"] = elapsed
            self.parts["slowest_route_cpu"] = cpu

    def mark(self, stage, details=""):
        now = perf_counter()
        cpu = thread_time()
        request = (f" request_ms={(now - self.request_start) * 1000:.3f}"
                   if self.request_start is not None else "")
        parts = self.parts
        self.parts = {}
        if self.slowest_robot is not None:
            details = f"{details} slowest_route_robot={self.slowest_robot}".strip()
            self.slowest_robot = None
        self.log(f"{self.prefix} stage={stage} step_ms={(now - self.previous) * 1000:.3f} "
                 f"step_cpu_ms={(cpu - self.previous_cpu) * 1000:.3f} "
                 f"solve_ms={(now - self.start) * 1000:.3f}{request} {details}".rstrip(), stage_parts=parts)
        self.previous = self.boundary = now
        self.previous_cpu = cpu


def callback_client():
    """Share the connection pool until the process and its planning workers exit."""
    global _callback_client
    with _client_lock:
        if _callback_client is None:
            import httpx

            _callback_client = httpx.Client()
            atexit.register(_callback_client.close)
        return _callback_client
