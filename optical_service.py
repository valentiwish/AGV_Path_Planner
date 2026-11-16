"""Serve the optical active request, freeze ACK and result callback."""
import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rds_http_interface_package.active_contract import ContractError, validate_active_envelope
from rds_http_interface_package.optical_planning import plan


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class Sessions:
    def __init__(self, callback):
        self.callback = callback
        self.pending = {}
        self.accepted = set()
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.maneuvers = {}

    def accept(self, body):
        validate_active_envelope(body)
        ids = [a["robotName"] for a in body["data"]["agents"]]
        if not ids:
            return {"status": "failed", "info": "no participating robot"}
        tid = "OPT-" + uuid.uuid4().hex
        with self.lock:
            self.pending[tid] = body
        return dict(status="success", taskId=tid, robotIds=ids)

    def ack(self, body):
        if (not isinstance(body, dict) or set(body) != {"taskId", "status", "message"}
                or any(not isinstance(v, str) for v in body.values())):
            raise ContractError("invalid ACK")
        status = body["status"]
        if status not in {"accepted", "duplicate", "rejected", "failed", "timeout",
                          "interrupted", "busy"}:
            raise ContractError("unknown ACK status")
        tid = body["taskId"]
        with self.lock:
            if tid in self.accepted:
                return
            if tid not in self.pending:
                raise KeyError("unknown taskId")
            if status in {"accepted", "duplicate"}:
                self.worker.submit(self.run, tid, self.pending[tid])
                self.accepted.add(tid)
                del self.pending[tid]
            elif status == "rejected":
                del self.pending[tid]

    def run(self, tid, body):
        started = time.monotonic()
        try:
            inner = plan(body, tid, self.maneuvers)
            status = "success"
        except Exception:
            logging.exception("planning failed: %s", tid)
            status, inner = "failed", []
        result = encode(dict(status=status, taskId=tid,
                             processingTime=f"{round((time.monotonic()-started)*1000)}ms",
                             result=encode(inner))).encode("utf-8")
        for attempt in range(6):
            try:
                req = Request(self.callback, data=result, headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=3) as response:
                    reply = json.load(response)
                    if not 200 <= response.status < 300 or not isinstance(reply, dict) or reply.get("code") != 200:
                        raise ValueError(f"callback refused: {reply}")
                return
            except (ValueError, OSError) as exc:
                logging.warning("callback %s attempt %d: %s", tid, attempt + 1, exc)
                permanent = isinstance(exc, ValueError) or isinstance(exc, HTTPError) and 400 <= exc.code < 500
                if permanent or attempt == 5:
                    return
                time.sleep(min(8, 2 ** attempt))

    def close(self):
        self.worker.shutdown(wait=True)


def make_server(host, port, sessions):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, obj=None):
            raw = b"" if obj is None else encode(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            if self.path not in {"/pathPlanningTask", "/pathPlanning/ack"}:
                return self.reply(404)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length <= 0:
                    raise ValueError("expected a JSON request body")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/pathPlanningTask":
                    self.reply(200, sessions.accept(body))
                else:
                    sessions.ack(body)
                    self.reply(200)
            except KeyError as exc:
                self.reply(404, dict(status="failed", info=str(exc)))
            except (ValueError, TypeError) as exc:
                self.reply(400, dict(status="failed", info=str(exc)))

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--callback-url", required=True)
    args = parser.parse_args()
    sessions = Sessions(args.callback_url)
    server = make_server(args.host, args.port, sessions)
    print(server.server_port, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        sessions.close()
