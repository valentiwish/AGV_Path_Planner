"""Bind optical snapshot conversion, execution timing and HTTP calls."""
from planning.realtime import (RealtimeMonitor, RealtimeMonitorResult, RealtimeSpeedEstimator,
                               RealtimeVehicleState, RMSInputError, EPS)
from optical import main, terminal_occupancy, replan_logging
from optical.rds_http_interface_package import (interface_logging, interface_result_callback,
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
    default_ahead = 1

    def _snapshot(self, payload, received_at):
        return self.convert.to_internal_realtime(
            payload, snapshot_received_at=float(received_at),
            planning_time_context=self.planning_time_context,
            node_stay_time=self.node_stay_time,
            previous_timeline=self.timeline_engine if self.history else self.baseline_timeline)

    def _preview_wait_renewals(self, realtime_input, infos, timeline, starts, diagnostics, iterations):
        """Preview only waits that could expire during the ordinary scope handshake."""
        profiles = timeline.rms_execution_profiles
        moving_from = {p['path'][0]: aid for aid, p in profiles.items() if p['edge']}
        renewals, projected = {}, {}
        for aid, wait in profiles.items():
            path = wait['path']
            if (len(path) < 2 or wait['boundary'] != 0 or wait['locks'] != {path[0]}
                    or wait['waits'].get(0, 0.) <= 0 or path[1] not in moving_from):
                continue
            owner = moving_from[path[1]]
            move = profiles[owner]
            now, interval = move['observed_at'], move['frame_interval']
            release = timeline.timelines[owner].unlock_times[0]
            departure = wait['origin'] + wait['waits'][0]
            if interval <= 0 or not (now < release <= now + interval and now < departure < now + 2 * interval):
                continue
            # Only the scope calculation sees the hypothetical overdue edge.
            projected[owner] = dict(move, origin=now + interval, observed_at=now + interval,
                                    moves={**move['moves'], 0: move['edge_length']})
            renewals[aid] = (owner, move['edge'], path[:2], release)
        if not renewals:
            return {}
        preview = [dict(info, release_time=projected[info['id']]['origin'],
                        rms_execution_profile=projected[info['id']])
                   if info['id'] in projected else info for info in infos]
        try:
            plan, _, _ = self._run_complete_planning(realtime_input, preview, starts, diagnostics,
                                                     iterations, planning_agv_ids=renewals)
        except RMSInputError as exc:
            diagnostics.append(f'conditional wait renewal scope unavailable: {exc}')
            return {}
        return {aid: condition for aid, condition in renewals.items()
                if plan.timelines[aid].path == timeline.timelines[aid].path
                and plan.timelines[aid].leave_times[0] > timeline.timelines[aid].leave_times[0] + EPS}
