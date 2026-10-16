from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

import socketio
from rds_http_interface_package.planner_config import pusher_go_url

try:  # service started with this package directory on sys.path
    from interface_realtime_snapshot import (
        DISPATCHER,
        prepare_realtime_payload,
        submit_socketio_snapshot,
    )
    from socketio_snapshot_gate import SnapshotEnvelopeError, SocketIOSnapshotGate
except ImportError:  # package import from repository root
    from rds_http_interface_package.interface_realtime_snapshot import (
        DISPATCHER,
        prepare_realtime_payload,
        submit_socketio_snapshot,
    )
    from rds_http_interface_package.socketio_snapshot_gate import (
        SnapshotEnvelopeError,
        SocketIOSnapshotGate,
    )


LOGGER = logging.getLogger(__name__)
NAMESPACE = "/"
TOPIC = "robot_nav_info"
SNAPSHOT_EVENT = "robot_navigation_snapshot"
SUBSCRIBE_EVENT = "subscribe"
SUBSCRIPTION_ACK_EVENT = "subscription_ack"


def _positive_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        LOGGER.warning("%s=%r is invalid; using %s", name, raw, default)
        return default
    if value <= 0:
        LOGGER.warning("%s=%r is not positive; using %s", name, raw, default)
        return default
    return value


@dataclass(frozen=True)
class SocketIORealtimeSettings:
    url: str
    socketio_path: str
    subscription_ack_timeout: float
    subscription_retry_max: float
    subscribe_event: str = SUBSCRIBE_EVENT

    @classmethod
    def from_environment(cls) -> "SocketIORealtimeSettings":
        path = os.getenv("PUSHERGO_SOCKETIO_PATH", "/socket.io/").strip("/")
        return cls(
            url=os.getenv("PUSHERGO_URL", pusher_go_url()).rstrip("/"),
            socketio_path=path or "socket.io",
            subscription_ack_timeout=_positive_float(
                "PUSHERGO_SUBSCRIPTION_ACK_TIMEOUT", 3.0
            ),
            subscription_retry_max=_positive_float(
                "PUSHERGO_SUBSCRIPTION_RETRY_MAX", 5.0
            ),
            # Contract v6 fixes the independent ACK event and its action, but
            # does not name the outbound Hub subscription event.
            subscribe_event=os.getenv(
                "PUSHERGO_SUBSCRIBE_EVENT", SUBSCRIBE_EVENT
            ),
        )


class PusherGoRealtimeClient:
    """Socket.IO subscriber for the contract-v6 RMS realtime stream."""

    def __init__(self, settings: Optional[SocketIORealtimeSettings] = None) -> None:
        self.settings = settings or SocketIORealtimeSettings.from_environment()
        self.sio = socketio.Client(reconnection=True)
        self.snapshot_gate = SocketIOSnapshotGate(
            prepare_payload=prepare_realtime_payload,
            submit_payload=submit_socketio_snapshot,
            invalidate_payload=DISPATCHER.invalidate,
        )
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._runner: Optional[threading.Thread] = None
        self._connected = False
        self._subscribed = False
        self._connection_generation = 0
        self._pending_request_id: Optional[str] = None
        self._pending_result: Optional[bool] = None
        self._last_error: Optional[str] = None
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.sio.on("connect", self._on_connect, namespace=NAMESPACE)
        self.sio.on("disconnect", self._on_disconnect, namespace=NAMESPACE)
        self.sio.on(
            SUBSCRIPTION_ACK_EVENT,
            self._on_subscription_ack,
            namespace=NAMESPACE,
        )
        self.sio.on(SNAPSHOT_EVENT, self._on_snapshot, namespace=NAMESPACE)

    def _on_connect(self) -> None:
        with self._condition:
            self._connected = True
            self._subscribed = False
            self._connection_generation += 1
            generation = self._connection_generation
            self._pending_request_id = None
            self._pending_result = None
            self._last_error = None
            self._condition.notify_all()
        threading.Thread(
            target=self._subscription_loop,
            args=(generation,),
            daemon=True,
            name="pushergo-subscription",
        ).start()

    def _on_disconnect(self, reason: Any = None) -> None:
        with self._condition:
            self._connected = False
            self._subscribed = False
            self._pending_request_id = None
            self._pending_result = None
            if reason is not None:
                self._last_error = f"disconnected: {reason}"
            self._condition.notify_all()

    def _subscription_loop(self, generation: int) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            with self._condition:
                if (
                    not self._connected
                    or generation != self._connection_generation
                    or self._subscribed
                ):
                    return
                request_id = uuid.uuid4().hex
                self._pending_request_id = request_id
                self._pending_result = None

            request = {
                "requestId": request_id,
                "action": "subscribe",
                "topics": [TOPIC],
            }
            try:
                # Contract v6 requires the independent subscription_ack event;
                # do not use sio.call() or an emit callback here.
                self.sio.emit(
                    self.settings.subscribe_event,
                    request,
                    namespace=NAMESPACE,
                )
            except Exception as exc:
                with self._condition:
                    self._last_error = f"subscription emit failed: {exc}"
                    if self._pending_request_id == request_id:
                        self._pending_result = False
                    self._condition.notify_all()

            deadline = time.monotonic() + self.settings.subscription_ack_timeout
            with self._condition:
                while (
                    self._connected
                    and generation == self._connection_generation
                    and self._pending_request_id == request_id
                    and self._pending_result is None
                    and not self._stop.is_set()
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._condition.wait(timeout=remaining)
                if (
                    not self._connected
                    or generation != self._connection_generation
                    or self._stop.is_set()
                ):
                    return
                if self._pending_result is True and self._subscribed:
                    return
                self._last_error = self._last_error or "subscription ACK timeout or failure"

            wait_seconds = min(backoff, self.settings.subscription_retry_max)
            if self._stop.wait(wait_seconds):
                return
            backoff = min(backoff * 2.0, self.settings.subscription_retry_max)

    def _on_subscription_ack(self, payload: Any) -> None:
        with self._condition:
            if not isinstance(payload, dict):
                return
            request_id = payload.get("requestId")
            if request_id != self._pending_request_id:
                return
            success = (
                payload.get("action") == "subscribe"
                and payload.get("topics") == [TOPIC]
                and payload.get("success") is True
            )
            self._pending_result = success
            self._subscribed = success
            if success:
                self._last_error = None
            else:
                self._last_error = "subscription_ack rejected or did not match the request"
            self._condition.notify_all()

    def _on_snapshot(self, snapshot: Any) -> None:
        with self._condition:
            subscribed = self._connected and self._subscribed
        if not subscribed:
            return
        try:
            outcome = self.snapshot_gate.accept(snapshot, received_at=time.time())
            if not outcome.get("accepted"):
                LOGGER.info(
                    "Socket.IO snapshot ignored: runtimeId=%s version=%s reason=%s",
                    outcome.get("runtimeId"),
                    outcome.get("version"),
                    outcome.get("reason"),
                )
        except SnapshotEnvelopeError as exc:
            # A malformed event is discarded.  It does not update the version
            # baseline or invalidate a prior READY frame before validUntil.
            LOGGER.warning("Socket.IO snapshot rejected: %s", exc)
        except Exception as exc:
            LOGGER.exception("Socket.IO snapshot processing failed: %s", exc)

    def _run(self) -> None:
        reconnect_wait = 1.0
        while not self._stop.is_set():
            try:
                self.sio.connect(
                    self.settings.url,
                    socketio_path=self.settings.socketio_path,
                    namespaces=[NAMESPACE],
                    transports=["websocket"],
                )
                reconnect_wait = 1.0
                self.sio.wait()
            except Exception as exc:
                with self._condition:
                    self._last_error = f"connection failed: {exc}"
                LOGGER.warning(
                    "PusherGo Socket.IO connection failed (%s): %s",
                    self.settings.url,
                    exc,
                )
            finally:
                with self._condition:
                    self._connected = False
                    self._subscribed = False
                    self._pending_request_id = None
                    self._pending_result = None
                    self._condition.notify_all()
            if self._stop.wait(reconnect_wait):
                return
            reconnect_wait = min(
                reconnect_wait * 2.0,
                self.settings.subscription_retry_max,
            )

    def start(self) -> None:
        with self._condition:
            if self._runner is not None and self._runner.is_alive():
                return
            self._stop.clear()
            self._runner = threading.Thread(
                target=self._run,
                daemon=True,
                name="pushergo-socketio-client",
            )
            self._runner.start()

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        try:
            if self.sio.connected:
                self.sio.disconnect()
        finally:
            self.snapshot_gate.close()
        runner = self._runner
        if runner is not None and runner.is_alive():
            runner.join(timeout=5.0)

    def status(self) -> Dict[str, Any]:
        with self._condition:
            result = {
                "url": self.settings.url,
                "socketioPath": "/" + self.settings.socketio_path.strip("/") + "/",
                "namespace": NAMESPACE,
                "topic": TOPIC,
                "event": SNAPSHOT_EVENT,
                "subscribeEvent": self.settings.subscribe_event,
                "connected": self._connected,
                "subscribed": self._subscribed,
                "pendingRequestId": self._pending_request_id,
                "lastError": self._last_error,
            }
        result["snapshot"] = self.snapshot_gate.status()
        return result


SOCKETIO_REALTIME = PusherGoRealtimeClient()
