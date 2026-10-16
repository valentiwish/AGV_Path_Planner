"""Offline regression and loopback integration tests; no field services required."""

import contextlib
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / ".test_artifacts" / time.strftime("%Y%m%d-%H%M%S")
ARTIFACTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rds_http_interface_package"))
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ARTIFACTS / "matplotlib")
for name in ("ALGORITHM_LOG_FILE", "REPLAN_ACTIVE_LOG_FILE", "REPLAN_REALTIME_LOG_FILE",
             "RDS_LOG_FILE", "RDS_DELTA_LOG_FILE", "RDS_ACTIVE_REQUEST_LOG_FILE",
             "RDS_REALTIME_SNAPSHOT_LOG_FILE"):
    os.environ[name] = str(ARTIFACTS / (name.lower() + ".log"))

import httpx
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from packaging.requirements import Requirement
import socketio
import uvicorn

from astar_module import AStarPlanner, NoPathError
from main import run_planning_internal
from rds_http_interface_package import interface_server
from rds_http_interface_package.planner_config import load_planner_config
from rds_http_interface_package.rms_conversion_layer import (
    ContractError, build_results_from_context, to_internal_active,
    validate_active_envelope, validate_algorithm_results,
)
from rds_http_interface_package.socketio_snapshot_gate import (
    SnapshotEnvelopeError, SocketIOSnapshotGate,
)


def active_payload():
    return {"data": {
        "pathList": [
            {"groupName": "test-map", "startPoint": a, "endPoint": b, "curveLength": length}
            for a, b, length in (("A", "B", 1), ("B", "C", 1), ("A", "C", 5))
        ],
        "agents": [{"robotName": "test-robot", "groupName": "test-map",
                    "startPoint": "A", "endPoint": "C"}],
        "controlAreas": [], "navTaskQueueMap": {}, "runningTaskMap": {},
        "taskStatusMap": {}, "lockedStations": {},
        "forbiddenArea": {"forbiddenPoints": [], "forbiddenPaths": []},
        "robotForElevatorFSMMap": {},
        "robotRunDTOListMap": {"test-robot": {"stationList": ["A", "C"], "priority": 1}},
    }}


class EnvironmentTests(unittest.TestCase):
    def test_all_declared_dependencies_and_imports(self):
        modules = {"numpy": "numpy", "matplotlib": "matplotlib", "imageio-ffmpeg": "imageio_ffmpeg",
                   "fastapi": "fastapi", "uvicorn": "uvicorn", "httpx": "httpx",
                   "python-socketio": "socketio", "python-engineio": "engineio"}
        for file in (ROOT / "requirements.txt", ROOT / "rds_http_interface_package/requirements_interface.txt"):
            for line in file.read_text().splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                req = Requirement(line)
                with self.subTest(requirement=line):
                    self.assertIn(importlib.metadata.version(req.name), req.specifier)
                    importlib.import_module(modules[req.name])
        importlib.import_module("requests")
        importlib.import_module("websocket")

    def test_source_syntax_and_core_imports(self):
        for file in list(ROOT.glob("*.py")) + list((ROOT / "rds_http_interface_package").glob("*.py")):
            with self.subTest(source=file.name):
                compile(file.read_bytes(), str(file), "exec")
                importlib.import_module(file.stem)

    def test_runtime_config(self):
        config = load_planner_config()
        self.assertTrue(config["listenHost"])
        self.assertGreater(config["listenPort"], 0)

    def test_ffmpeg_executable(self):
        import imageio_ffmpeg
        result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-version"],
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"ffmpeg version", result.stdout)


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.payload = active_payload()
        self.internal = to_internal_active(self.payload, active_plan_received_at=time.time())
        self.map = self.internal.map_data
        self.nodes = self.map["node_id_by_name"]

    def test_shortest_directed_path(self):
        path, cost, _ = AStarPlanner(self.map).find_path(self.nodes["A"], self.nodes["C"])
        self.assertEqual([self.map["node_names"][node] for node in path], ["A", "B", "C"])
        self.assertEqual(cost, 2)

    def test_reverse_route_is_unreachable(self):
        with self.assertRaises(NoPathError):
            AStarPlanner(self.map).find_path(self.nodes["C"], self.nodes["A"])

    def test_disabled_node_uses_alternate_route(self):
        self.map["node_enabled"][0, self.nodes["B"]] = 0
        path, cost, _ = AStarPlanner(self.map).find_path(self.nodes["A"], self.nodes["C"])
        self.assertEqual(path, [self.nodes["A"], self.nodes["C"]])
        self.assertEqual(cost, 5)

    def test_disabled_goal_rejected(self):
        self.map["node_enabled"][0, self.nodes["C"]] = 0
        with self.assertRaises(NoPathError):
            AStarPlanner(self.map).find_path(self.nodes["A"], self.nodes["C"])

    def test_full_planning_output_contract(self):
        with contextlib.redirect_stdout(io.StringIO()):
            context = run_planning_internal(self.internal, "test-task", self.payload)
        results = build_results_from_context(self.payload, context, robot_ids=["test-robot"])
        validate_algorithm_results(self.payload, results, ["test-robot"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["robotName"], "test-robot")
        self.assertTrue(results[0]["pathPlanning"])

    def test_malformed_input_contract_rejected(self):
        del self.payload["data"]["agents"]
        with self.assertRaises(ContractError):
            validate_active_envelope(self.payload)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.submitted = []
        self.invalidated = []
        self.gate = SocketIOSnapshotGate(prepare_payload=lambda value: value,
            submit_payload=lambda value, **kwargs: self.submitted.append((value, kwargs)),
            invalidate_payload=self.invalidated.append)
        self.addCleanup(self.gate.close)
        now = int(time.time() * 1000)
        self.snapshot = {"runtimeId": "test-runtime", "version": 1, "capturedAt": now,
                         "status": "READY", "validUntil": now + 60000, "data": {}}

    def test_ready_snapshot_accepted(self):
        self.assertTrue(self.gate.accept(self.snapshot)["usable"])
        self.assertEqual(len(self.submitted), 1)

    def test_duplicate_snapshot_not_dispatched(self):
        self.gate.accept(self.snapshot)
        self.assertFalse(self.gate.accept(self.snapshot)["accepted"])
        self.assertEqual(len(self.submitted), 1)

    def test_expired_snapshot_invalidated(self):
        self.snapshot["validUntil"] = int(time.time() * 1000) - 1000
        self.assertFalse(self.gate.accept(self.snapshot)["usable"])
        self.assertFalse(self.gate.status()["available"])
        self.assertTrue(self.invalidated)

    def test_invalid_envelope_keeps_previous_snapshot(self):
        self.gate.accept(self.snapshot)
        with self.assertRaises(SnapshotEnvelopeError):
            self.gate.accept({"runtimeId": "bad"})
        self.assertTrue(self.gate.status()["available"])
        self.assertEqual(self.gate.status()["version"], 1)


class HTTPValidationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(interface_server.app)
        self.addCleanup(self.client.close)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "path-planner")

    def test_openapi(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("/pathPlanningTask", response.json()["paths"])

    def test_invalid_planning_and_realtime_requests(self):
        for route in ("/pathPlanningTask", "/pathPlanning/robotCurrentInfo"):
            with self.subTest(route=route):
                self.assertEqual(self.client.post(route, json={}).status_code, 400)

    def test_unknown_task_ack_rejected(self):
        response = self.client.post("/pathPlanning/ack", json={
            "status": "accepted", "taskId": "nonexistent", "message": "test"})
        self.assertEqual(response.status_code, 404)

    def test_lifecycle_hooks(self):
        with patch.object(interface_server.SOCKETIO_REALTIME, "start") as start, \
             patch.object(interface_server.SOCKETIO_REALTIME, "stop") as stop:
            with TestClient(interface_server.app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
            start.assert_called_once()
            stop.assert_called_once()


class LiveIntegrationTests(unittest.TestCase):
    """Real Uvicorn, WebSocket subscription, planning ACK and HTTP callback."""

    @classmethod
    def setUpClass(cls):
        cls.callbacks = queue.Queue()
        cls.subscribed = threading.Event()
        mock_api = FastAPI()
        sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins=[])

        @mock_api.get("/health")
        async def health():
            return {"status": "ok", "service": "simulated-rms"}

        @mock_api.post("/pathPlanning/getPathPlanningTask")
        async def callback(request: Request):
            cls.callbacks.put(await request.json())
            return {"code": 200, "message": "test callback accepted"}

        @sio.on("subscribe")
        async def subscribe(sid, data):
            await sio.emit("subscription_ack", {
                "requestId": data["requestId"], "action": "subscribe",
                "topics": data["topics"], "success": True}, to=sid)
            cls.subscribed.set()

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        cls.addClassCleanup(listener.close)
        mock_port = listener.getsockname()[1]
        mock_app = socketio.ASGIApp(sio, other_asgi_app=mock_api)
        cls.mock_server = uvicorn.Server(uvicorn.Config(mock_app, host="127.0.0.1",
            port=mock_port, ws="wsproto", log_level="error", lifespan="off"))
        cls.mock_thread = threading.Thread(target=cls.mock_server.run,
                                          kwargs={"sockets": [listener]}, daemon=True)
        cls.mock_thread.start()
        cls.addClassCleanup(cls.stop_mock)
        cls.wait_for(lambda: cls.mock_server.started)

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            planner_port = probe.getsockname()[1]
        child_env = dict(os.environ, RDS_BASE_URL=f"http://127.0.0.1:{mock_port}",
            PUSHERGO_URL=f"http://127.0.0.1:{mock_port}", RDS_CALLBACK_DISABLED="0",
            NO_PROXY="127.0.0.1,localhost", PYTHONUNBUFFERED="1")
        cls.log = (ARTIFACTS / "live-server.log").open("w", encoding="utf-8")
        cls.addClassCleanup(cls.log.close)
        cls.process = subprocess.Popen([sys.executable, "-B", "-m", "uvicorn",
            "rds_http_interface_package.interface_server:app", "--app-dir",
            str(ROOT / "rds_http_interface_package"), "--host", "127.0.0.1",
            "--port", str(planner_port), "--log-level", "warning"], cwd=ROOT,
            env=child_env, stdout=cls.log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        cls.addClassCleanup(cls.stop_planner)
        cls.client = httpx.Client(base_url=f"http://127.0.0.1:{planner_port}",
                                  timeout=3, trust_env=False)
        cls.addClassCleanup(cls.client.close)

        def ready():
            if cls.process.poll() is not None:
                raise AssertionError("Uvicorn exited; see " + str(ARTIFACTS / "live-server.log"))
            try:
                return cls.client.get("/health").status_code == 200
            except httpx.TransportError:
                return False
        cls.wait_for(ready)

    @classmethod
    def wait_for(cls, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("Timed out waiting for local integration service")

    @classmethod
    def stop_planner(cls):
        if cls.process.poll() is None:
            cls.process.terminate()
            try:
                cls.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.process.kill()
                cls.process.wait(timeout=5)

    @classmethod
    def stop_mock(cls):
        cls.mock_server.should_exit = True
        cls.mock_thread.join(timeout=8)

    def test_live_health_and_socketio_subscription(self):
        self.wait_for(lambda: self.client.get("/health").json()["socketRealtime"]["subscribed"])
        body = self.client.get("/health").json()
        self.assertTrue(body["socketRealtime"]["connected"])
        self.assertTrue(self.subscribed.is_set())

    def test_live_rds_reverse_connectivity(self):
        response = self.client.get("/_integration/check-rds")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"], response.text)

    def test_live_planning_ack_and_callback(self):
        payload = active_payload()
        response = self.client.post("/pathPlanningTask", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        task = response.json()
        self.assertEqual(task["robotIds"], ["test-robot"])
        status_url = "/_integration/jobs/" + task["taskId"]
        self.assertEqual(self.client.get(status_url).json()["state"], "WAITING_ACK")
        ack = self.client.post("/pathPlanning/ack", json={
            "status": "accepted", "taskId": task["taskId"], "message": "test freeze"})
        self.assertEqual(ack.status_code, 200, ack.text)
        self.wait_for(lambda: self.client.get(status_url).json()["state"] in ("DONE", "FAILED"))
        job = self.client.get(status_url).json()
        self.assertEqual(job["state"], "DONE", job)
        self.assertEqual(job["callback"]["httpStatus"], 200)
        validate_algorithm_results(payload, job["inner_result"], ["test-robot"])
        callback = self.callbacks.get(timeout=3)
        self.assertEqual(callback["taskId"], task["taskId"])
        self.assertEqual(callback["status"], "success")


if __name__ == "__main__":
    unittest.main(verbosity=2)
