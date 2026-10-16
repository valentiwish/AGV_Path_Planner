from __future__ import annotations
import os
import time
from typing import Any, Dict, Iterable, Optional
import httpx
from rds_http_interface_package.planner_config import rds_base_url as configured_rds_base_url

try:  # imported as a top-level module (service runs inside the package dir)
    from interface_logging import trace_step
except ImportError:  # imported as rds_http_interface_package.* from the repo root
    from rds_http_interface_package.interface_logging import trace_step

class StartNotificationError(RuntimeError):
    pass

def build_start_payload(task_id: str, robot_ids: Iterable[str]) -> Dict[str, Any]:
    task_id = str(task_id).strip()
    robots = []
    seen = set()
    for raw in robot_ids:
        value = str(raw).strip()
        if value and value not in seen:
            seen.add(value)
            robots.append(value)
    if not task_id:
        raise ValueError("taskId must be non-empty")
    if not robots:
        raise ValueError("robotIds must be non-empty")
    return {"taskId": task_id, "robotIds": robots}

def notify_start_planning(
    *,
    task_id: str,
    robot_ids: Iterable[str],
    rds_base_url: Optional[str] = None,
    timeout_seconds: float = 3.0,
    client: Optional[httpx.Client] = None,
    max_attempts: int = 3,
    retry_backoff_seconds: float = 0.5,
) -> Dict[str, Any]:
    """Send realtime-replan start notification and wait for a contract ACK.

    Only ``accepted`` and ``duplicate`` authorize planning.  Transient ACK
    states retry the exact same payload and taskId with bounded backoff.
    """
    base = (rds_base_url or os.getenv("RDS_BASE_URL", configured_rds_base_url())).rstrip("/")
    if not base:
        raise StartNotificationError("RDS_BASE_URL is not configured")
    payload = build_start_payload(task_id, robot_ids)
    trace_step(
        "→ 2.3.4 POST /pathPlanning/startPathPlanning",
        ok=None,
        taskId=payload["taskId"],
        robots=payload["robotIds"],
    )
    attempts = max(1, int(max_attempts))
    backoff = max(0.0, float(retry_backoff_seconds))
    transient_statuses = {"busy", "timeout", "interrupted", "failed"}
    owns_client = client is None
    client = client or httpx.Client(timeout=timeout_seconds)
    try:
        for attempt in range(1, attempts + 1):
            try:
                response = client.post(
                    base + "/pathPlanning/startPathPlanning", json=payload
                )
            except httpx.HTTPError as exc:
                if attempt >= attempts:
                    raise StartNotificationError(
                        f"start notification transport failed after {attempt} attempt(s): {exc}"
                    ) from exc
                if backoff > 0:
                    time.sleep(backoff * (2 ** (attempt - 1)))
                continue

            if not 200 <= response.status_code < 300:
                raise StartNotificationError(
                    f"start notification rejected: HTTP {response.status_code}, "
                    f"body={response.text[:500]}"
                )
            try:
                body = response.json()
            except Exception as exc:
                raise StartNotificationError(
                    "start notification ACK must be a JSON object"
                ) from exc
            if not isinstance(body, dict):
                raise StartNotificationError(
                    "start notification ACK must be a top-level JSON object"
                )

            ack_status = str(body.get("status", "")).strip().lower()
            ack_task_id = str(body.get("taskId", "")).strip()
            if ack_task_id != payload["taskId"]:
                raise StartNotificationError(
                    f"start notification ACK taskId mismatch: "
                    f"expected {payload['taskId']!r}, got {ack_task_id!r}"
                )
            if ack_status in {"accepted", "duplicate"}:
                trace_step(
                    "← 2.3.4 应答",
                    ok=True,
                    http=response.status_code,
                    ack=ack_status,
                    attempts=attempt,
                )
                return {
                    "httpStatus": response.status_code,
                    "ackStatus": ack_status,
                    "taskId": ack_task_id,
                    "attempts": attempt,
                    "request": dict(payload),
                    "body": body,
                }
            if ack_status in transient_statuses:
                if attempt >= attempts:
                    raise StartNotificationError(
                        f"start notification ACK remained {ack_status!r} "
                        f"after {attempt} attempt(s)"
                    )
                if backoff > 0:
                    time.sleep(backoff * (2 ** (attempt - 1)))
                continue
            if ack_status == "rejected":
                raise StartNotificationError(
                    f"start notification rejected by RMS: {body.get('message', '')}"
                )
            raise StartNotificationError(
                f"unsupported start notification ACK status: {ack_status!r}"
            )
        raise StartNotificationError("start notification did not receive an actionable ACK")
    except StartNotificationError as exc:
        trace_step("← 2.3.4 应答", ok=False, error=str(exc))
        raise
    finally:
        if owns_client:
            client.close()
