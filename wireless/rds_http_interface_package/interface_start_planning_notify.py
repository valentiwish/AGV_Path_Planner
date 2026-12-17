"""Bind the shared start handshake to wireless configuration and logging."""
from functools import partial
from planning.notifications import StartNotificationError, build_start_payload, notify_start_planning as notify
from wireless.rds_http_interface_package.planner_config import rds_base_url
from wireless.rds_http_interface_package.interface_logging import trace_step

notify_start_planning = partial(notify, trace_step=trace_step, configured_rds_base_url=rds_base_url)
