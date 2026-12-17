from __future__ import annotations

import math
import threading
import time
from copy import deepcopy
from typing import Any, Callable, Dict, Mapping, Optional


class SnapshotEnvelopeError(ValueError):
    """The Socket.IO event is not a usable contract-v6 snapshot envelope."""


class CapturedSnapshot(dict):
    """Carry the envelope time and runtime alongside the unmodified RDS payload."""


PreparedPayload = Dict[str, Any]
PreparePayload = Callable[[Mapping[str, Any]], PreparedPayload]
SubmitPayload = Callable[..., None]
InvalidatePayload = Callable[[str], None]


class SocketIOSnapshotGate:
    """Apply contract-v6 runtime, version, status and expiry semantics.

    Invalid envelopes are rejected without changing the version baseline or
    invalidating a previous READY snapshot that has not reached validUntil.
    """

    def __init__(
        self,
        *,
        prepare_payload: PreparePayload,
        submit_payload: SubmitPayload,
        invalidate_payload: InvalidatePayload,
    ) -> None:
        self._prepare_payload = prepare_payload
        self._submit_payload = submit_payload
        self._invalidate_payload = invalidate_payload
        self._lock = threading.RLock()
        self._runtime_id: Optional[str] = None
        self._version: Optional[int] = None
        self._valid_until_ms: Optional[int] = None
        self._available = False
        self._input_generation = 0
        self._expiry_timer: Optional[threading.Timer] = None

    @staticmethod
    def _timestamp(value: Any, field: str, *, nullable: bool = False) -> Optional[int]:
        if value is None and nullable:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SnapshotEnvelopeError(f"{field} must be a Unix millisecond number")
        number = float(value)
        if not math.isfinite(number):
            raise SnapshotEnvelopeError(f"{field} must be finite")
        return int(number)

    @staticmethod
    def _parse_envelope(snapshot: Any) -> Dict[str, Any]:
        if not isinstance(snapshot, Mapping):
            raise SnapshotEnvelopeError("snapshot must be an object")
        required = {
            "runtimeId", "version", "capturedAt", "status", "validUntil", "data"
        }
        missing = required - set(snapshot)
        if missing:
            raise SnapshotEnvelopeError(
                "snapshot fields missing: " + ",".join(sorted(missing))
            )
        runtime_id = snapshot.get("runtimeId")
        if not isinstance(runtime_id, str) or not runtime_id:
            raise SnapshotEnvelopeError("runtimeId must be a non-empty string")
        version = snapshot.get("version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise SnapshotEnvelopeError("version must be an integer")
        captured_at = SocketIOSnapshotGate._timestamp(
            snapshot.get("capturedAt"), "capturedAt"
        )
        valid_until = SocketIOSnapshotGate._timestamp(
            snapshot.get("validUntil"), "validUntil", nullable=True
        )
        status = snapshot.get("status")
        if not isinstance(status, str):
            raise SnapshotEnvelopeError("status must be a string")
        return {
            "runtimeId": runtime_id,
            "version": version,
            "capturedAt": captured_at,
            "status": status,
            "validUntil": valid_until,
            "data": snapshot.get("data"),
        }

    def _cancel_expiry_locked(self) -> None:
        timer = self._expiry_timer
        self._expiry_timer = None
        if timer is not None:
            timer.cancel()

    def _commit_version_locked(self, runtime_id: str, version: int) -> None:
        self._runtime_id = runtime_id
        self._version = version

    def _invalidate_locked(self, reason: str) -> None:
        self._cancel_expiry_locked()
        self._available = False
        self._input_generation += 1
        self._valid_until_ms = None
        self._invalidate_payload(reason)

    def _expire(self, runtime_id: str, version: int, valid_until_ms: int) -> None:
        with self._lock:
            if (
                self._runtime_id != runtime_id
                or self._version != version
                or self._valid_until_ms != valid_until_ms
                or not self._available
            ):
                return
            now_ms = int(time.time() * 1000)
            if now_ms < valid_until_ms:
                delay = max(0.001, (valid_until_ms - now_ms) / 1000.0)
                timer = threading.Timer(
                    delay, self._expire,
                    args=(runtime_id, version, valid_until_ms),
                )
                timer.daemon = True
                self._expiry_timer = timer
                timer.start()
                return
            self._invalidate_locked("validUntil expired")

    def accept(self, snapshot: Any, *, received_at: Optional[float] = None) -> Dict[str, Any]:
        envelope = self._parse_envelope(snapshot)
        runtime_id = envelope["runtimeId"]
        version = envelope["version"]
        status = envelope["status"]
        valid_until_ms = envelope["validUntil"]
        data = envelope["data"]
        received_at = time.time() if received_at is None else float(received_at)

        prepared: Optional[PreparedPayload] = None
        if status == "READY" and data is not None and valid_until_ms is not None:
            if not isinstance(data, Mapping):
                raise SnapshotEnvelopeError("READY snapshot data must be an object")
            # Validate and normalize before changing runtime/version state.  A
            # parse failure therefore leaves the prior valid snapshot intact.
            try:
                prepared = self._prepare_payload({"data": deepcopy(dict(data))})
            except SnapshotEnvelopeError:
                raise
            except Exception as exc:
                raise SnapshotEnvelopeError(str(exc)) from exc

        with self._lock:
            if self._runtime_id == runtime_id and self._version is not None:
                if version <= self._version:
                    return {
                        "accepted": False,
                        "reason": "duplicate_or_late_version",
                        "runtimeId": runtime_id,
                        "version": version,
                    }

            if status in {"INACTIVE", "NOT_READY"} or data is None or valid_until_ms is None:
                self._commit_version_locked(runtime_id, version)
                self._invalidate_locked(
                    f"snapshot unavailable: status={status}, "
                    f"data={'null' if data is None else 'present'}, "
                    f"validUntil={valid_until_ms}"
                )
                return {
                    "accepted": True,
                    "usable": False,
                    "reason": "snapshot_unavailable",
                    "runtimeId": runtime_id,
                    "version": version,
                }

            if status != "READY":
                return {
                    "accepted": False,
                    "reason": "status_not_ready",
                    "runtimeId": runtime_id,
                    "version": version,
                }

            assert prepared is not None
            now_ms = int(time.time() * 1000)
            self._commit_version_locked(runtime_id, version)
            if valid_until_ms <= now_ms:
                self._invalidate_locked("READY snapshot already expired")
                return {
                    "accepted": True,
                    "usable": False,
                    "reason": "snapshot_expired",
                    "runtimeId": runtime_id,
                    "version": version,
                }

            self._cancel_expiry_locked()
            self._available = True
            self._valid_until_ms = valid_until_ms
            prepared = CapturedSnapshot(prepared)
            prepared.captured_at = envelope["capturedAt"] / 1000.0
            prepared.stream = (runtime_id, self._input_generation)
            prepared.valid_until = valid_until_ms / 1000.0
            # A newer full frame can arrive during the scope calculation.
            # Copies share this read-only check, not the payload or a guessed ETA.
            def is_current():
                with self._lock:
                    return self._available and self._runtime_id == runtime_id and self._version == version
            prepared.is_current = is_current
            self._submit_payload(
                prepared,
                received_at=received_at,
                runtime_id=runtime_id,
                version=version,
                valid_until_ms=valid_until_ms,
            )
            delay = max(0.001, (valid_until_ms - now_ms) / 1000.0)
            timer = threading.Timer(
                delay, self._expire,
                args=(runtime_id, version, valid_until_ms),
            )
            timer.daemon = True
            self._expiry_timer = timer
            timer.start()
            return {
                "accepted": True,
                "usable": True,
                "reason": "ready",
                "runtimeId": runtime_id,
                "version": version,
            }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "runtimeId": self._runtime_id,
                "version": self._version,
                "validUntil": self._valid_until_ms,
                "available": self._available,
            }

    def close(self) -> None:
        with self._lock:
            self._cancel_expiry_locked()
