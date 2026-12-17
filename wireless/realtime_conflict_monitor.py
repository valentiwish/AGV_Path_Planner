"""Bind wireless snapshot conversion, execution timing and HTTP calls."""
from planning.realtime import (RealtimeMonitor, RealtimeMonitorResult, RealtimeSpeedEstimator,
                               RealtimeVehicleState, RMSInputError, EPS)
from wireless import main, terminal_occupancy, replan_logging
from wireless.rds_http_interface_package import (interface_logging, interface_result_callback,
    interface_start_planning_notify, rms_conversion_layer, planner_config)


class RealtimeConflictMonitor(RealtimeMonitor):
    planner = main
    execution = main.rms_execution_timeline
    terminal = terminal_occupancy
    convert = rms_conversion_layer
    notify = interface_start_planning_notify
    callback = interface_result_callback
    log = interface_logging
    replan_log = replan_logging
    config = planner_config
    default_ahead = 2

    def _snapshot(self, payload, received_at):
        return self.convert.to_internal_realtime(
            payload, snapshot_received_at=float(received_at),
            planning_time_context=self.planning_time_context,
            node_stay_time=self.node_stay_time)
