"""Recover an initial search after a station or control area changes."""
from copy import deepcopy
import time
from types import SimpleNamespace

from planning.realtime import RealtimeMonitorResult
from planning.scope import request_robots, changed_routes
from planning.search import NoPathError


class InitialNoPathRecovery:
    """Keep the original graph and segment. Only the occupancy is refreshed."""

    def __init__(self, task_id, internal, payload, service, monitor_class):
        self.task_id = task_id
        self.original_payload = deepcopy(payload)
        self.service = service
        self.last_key = self._occupancy_key(payload)
        self.candidate_key = None
        self.pending = None
        self.monitor = monitor_class(
            map_data=internal.map_data, baseline_paths_by_agv={},
            execution_paths_by_agv={}, agv_to_task={}, execute_replan=True, verbose=False,
        )

    @staticmethod
    def _occupancy_key(payload):
        data = payload['data']
        return {
            'lockedStations': deepcopy(data['lockedStations']),
            'controlAreas': [
                {field: deepcopy(area.get(field)) for field in (
                    'areaName', 'mapName', 'areaType', 'areaContainPoints',
                    'occupiedStatus', 'robotId',
                )}
                for area in data['controlAreas']
            ],
        }

    def _input(self, payload, received_at, task_id, names):
        internal = self.service.convert.to_internal_active(
            payload, active_plan_received_at=received_at, task_id=task_id, commit_roles=False)
        internal.map_data['rms_context']['active_scope'] = frozenset(names)
        return internal

    def _solve(self, internal, task_id, payload):
        context = self.service.runner(internal, task_id, payload)
        if context.get('final_conflicts'):
            raise self.service.convert.RMSInputError('unresolved conflicts in initial recovery')
        scope = internal.map_data['rms_context']['active_scope']
        if not set(changed_routes(internal, context['timeline_engine'])) <= scope:
            raise self.service.convert.RMSInputError('initial recovery changed a fixed route')
        return context

    def _observe(self, payload, received_at, notes):
        merged = deepcopy(self.original_payload)
        for field in ('lockedStations', 'controlAreas'):
            merged['data'][field] = deepcopy(payload['data'][field])
        key = self._occupancy_key(merged)
        if self.candidate_key != key and key == self.last_key:
            return 'WAITING_INITIAL_PATH'

        names = request_robots(merged['data'])
        if not names:
            return 'WAITING_INITIAL_PATH'
        if key != self.candidate_key:
            self.last_key, self.candidate_key = key, None
            original = self._input(merged, received_at, self.task_id, names)
            self._solve(original, self.task_id, merged)
            self.candidate_key = key
            return 'WAITING_SCOPE_SNAPSHOT'

        current = self._input(merged, received_at, self.task_id, names)
        indices = current.map_data['rms_context']['agv_id_by_robot_name']
        scope = self.monitor._notify_replan_start(
            SimpleNamespace(map_data=current.map_data), [indices[name] for name in names],
            notes, phase='INITIAL_NO_PATH')
        if scope is not None:
            self.pending = (merged, received_at, scope)
        return 'WAITING_INITIAL_PATH'

    def _complete(self, started):
        payload, received_at, scope = self.pending
        task_id, names = scope['task_id'], scope['robot_ids']
        internal = self._input(payload, received_at, task_id, names)
        context = self._solve(internal, task_id, payload)
        results = self.service.convert.build_results_from_context(payload, context, robot_ids=names)
        self.service.callback.callback_result(
            task_id=task_id, active_payload=payload, inner_results=results,
            expected_robot_ids=names, status='success', processing_time=f'{round((time.perf_counter()-started)*1000)}ms')
        # A locally failed commit must never contradict an already accepted callback.
        self.pending = self.candidate_key = None
        self.service.commit(task_id, context, payload, results)

    def _report_failure(self, exc, started, notes):
        if self.pending is None:
            return
        callback = self.service.callback
        try:
            callback.send_callback_payload(self.service.convert.build_failure_callback(
                task_id=self.pending[2]['task_id'],
                processing_time=f'{round((time.perf_counter()-started)*1000)}ms',
                info=callback.planning_failure_info(exc)))
            self.pending = None
        except Exception as error:
            notes.append(f'失败结果回调未保存：{error}')

    def handle_snapshot(self, payload, received_at):
        self.monitor.snapshot_seq += 1
        notes = []
        decision = 'WAITING_INITIAL_PATH'
        started = time.perf_counter()
        try:
            if self.pending is None:
                decision = self._observe(payload, received_at, notes)
            if self.pending is not None:
                self._complete(started)
                decision = 'REPLAN_SUCCESS'
        except NoPathError as exc:
            self.candidate_key = None
            notes.append(str(exc))
            self._report_failure(exc, started, notes)
        except Exception as exc:
            decision = 'ERROR'
            notes.append(f'{type(exc).__name__}: {exc}')
            self._report_failure(exc, started, notes)
            if self.pending is None:
                self.last_key = self.candidate_key = None
        return RealtimeMonitorResult(
            snapshot_seq=self.monitor.snapshot_seq, received_at=float(received_at),
            decision=decision, needs_replan=decision != 'REPLAN_SUCCESS',
            realtime_states={}, conflicts=[], replan_results=[], baseline_paths={},
            execution_paths={}, node_windows={}, edge_windows={}, diagnostics=notes,
            payload=deepcopy(payload),
        )
