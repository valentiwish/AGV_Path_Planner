"""Regression checks for station identity scoped by map group."""
from copy import deepcopy
import contextlib
import io
import time
import unittest

from test_runtime import active_payload
from astar_module import AStarPlanner
from main import run_planning_internal
from rds_http_interface_package.rms_conversion_layer import (
    ContractError, build_results_from_context, normalize_realtime_for_processing,
    to_internal_active, to_internal_realtime, validate_active_envelope,
    validate_algorithm_results, validate_realtime_envelope,
)
from rds_http_interface_package.socketio_snapshot_gate import SocketIOSnapshotGate


def duplicate_payload():
    value = active_payload()
    data = value['data']
    data['pathList'].extend([
        {'groupName': 'other-map', 'startPoint': 'A', 'endPoint': 'B', 'curveLength': 10},
        {'groupName': 'other-map', 'startPoint': 'B', 'endPoint': 'C', 'curveLength': 10},
    ])
    data['agents'].append({'robotName': 'other-robot', 'groupName': 'other-map',
                           'startPoint': 'A', 'endPoint': 'C'})
    data['robotRunDTOListMap']['other-robot'] = {'stationList': ['A', 'C'], 'priority': 1}
    return value


def realtime(value):
    wire = deepcopy(value)
    del wire['data']['robotRunDTOListMap']
    return wire


class StationChecks(unittest.TestCase):
    def test_independent_groups_full_planning(self):
        value = duplicate_payload()
        original = deepcopy(value)
        validate_active_envelope(value)
        internal = to_internal_active(value, active_plan_received_at=time.time())
        data = internal.map_data
        self.assertEqual(data['node_count'], 6)
        self.assertNotEqual(data['node_id_by_group_and_name'][('test-map', 'A')],
                            data['node_id_by_group_and_name'][('other-map', 'A')])
        self.assertNotIn('A', data['node_id_by_name'])
        for task, group, cost in zip(internal.tasks_data, ('test-map', 'other-map'), (2, 20)):
            path, actual_cost, _ = AStarPlanner(data).find_path(task['start'], task['goal'])
            self.assertEqual(actual_cost, cost)
            self.assertEqual([data['node_keys'][node] for node in path],
                             [(group, name) for name in ('A', 'B', 'C')])
        with contextlib.redirect_stdout(io.StringIO()):
            context = run_planning_internal(internal, 'station-name-review', value)
        results = build_results_from_context(value, context)
        validate_algorithm_results(value, results)
        lengths = {item['robotName']: sum(step['totalCurveLength'] for step in item['pathPlanning'])
                   for item in results}
        self.assertEqual(lengths, {'test-robot': 2.0, 'other-robot': 20.0})
        self.assertEqual(value, original)

    def test_realtime_queue_group_identity(self):
        wire = realtime(duplicate_payload())
        wire['data']['navTaskQueueMap'] = {
            robot: [{'taskId': robot + '-1', 'startPoint': 'A', 'endPoint': 'B',
                     'totalCurveLength': length, 'dispatched': False, 'completed': False}]
            for robot, length in (('test-robot', 1), ('other-robot', 10))
        }
        validate_realtime_envelope(wire)
        internal = to_internal_realtime(wire, snapshot_received_at=time.time())
        for robot, group in (('test-robot', 'test-map'), ('other-robot', 'other-map')):
            agv = internal.map_data['rms_context']['agv_id_by_robot_name'][robot]
            path = internal.runtime_paths_by_agv_id[agv]
            self.assertEqual([internal.map_data['node_keys'][node] for node in path],
                             [(group, 'A'), (group, 'B')])

    def test_socket_snapshot_accepts_duplicate_names(self):
        submitted = []
        gate = SocketIOSnapshotGate(prepare_payload=normalize_realtime_for_processing,
            submit_payload=lambda value, **kwargs: submitted.append(value),
            invalidate_payload=lambda reason: None)
        self.addCleanup(gate.close)
        now = int(time.time() * 1000)
        result = gate.accept({'runtimeId': 'station-review', 'version': 1, 'capturedAt': now,
                              'status': 'READY', 'validUntil': now + 60000,
                              'data': realtime(duplicate_payload())['data']})
        self.assertTrue(result['usable'])
        self.assertEqual(len(submitted), 1)

    def test_repeated_sm_names_without_virtual_edges(self):
        value = duplicate_payload()
        for edge in value['data']['pathList']:
            edge['startPoint'] = 'SM' + edge['startPoint']
            edge['endPoint'] = 'SM' + edge['endPoint']
        validate_active_envelope(value)
        validate_realtime_envelope(realtime(value))

    def test_ambiguous_virtual_endpoint_rejected(self):
        value = duplicate_payload()
        value['data']['pathList'].extend([
            {'groupName': group, 'startPoint': 'SM1001', 'endPoint': 'A', 'curveLength': 1}
            for group in ('test-map', 'other-map')
        ])
        value['data']['pathList'].extend([
            {'groupName': 'other-map', 'startPoint': 'C', 'endPoint': 'SM2001', 'curveLength': 1},
            {'startPoint': 'SM1001', 'endPoint': 'SM2001', 'curveLength': 1},
        ])
        for validator, wire in ((validate_active_envelope, value),
                                (validate_realtime_envelope, realtime(value))):
            with self.assertRaisesRegex(ContractError, 'one existing grouped station'):
                validator(wire)

    def test_explicit_forbidden_group_does_not_affect_namesake(self):
        value = duplicate_payload()
        value['data']['forbiddenArea']['forbiddenPaths'] = [dict(value['data']['pathList'][0])]
        data = to_internal_active(value).map_data
        lookup = data['node_id_by_group_and_name']
        self.assertEqual(data['edge_enabled'][lookup[('test-map', 'A')], lookup[('test-map', 'B')]], 0)
        self.assertEqual(data['edge_enabled'][lookup[('other-map', 'A')], lookup[('other-map', 'B')]], 1)

    def test_ambiguous_forbidden_edge_requires_group(self):
        value = duplicate_payload()
        value['data']['forbiddenArea']['forbiddenPaths'] = [
            {'startPoint': 'A', 'endPoint': 'B', 'curveLength': 1}]
        with self.assertRaisesRegex(ContractError, 'groupName is required'):
            to_internal_active(value)

    def test_unambiguous_forbidden_edge_infers_group(self):
        value = duplicate_payload()
        value['data']['forbiddenArea']['forbiddenPaths'] = [
            {'startPoint': 'A', 'endPoint': 'C', 'curveLength': 5}]
        data = to_internal_active(value).map_data
        lookup = data['node_id_by_group_and_name']
        self.assertEqual(data['edge_enabled'][lookup[('test-map', 'A')], lookup[('test-map', 'C')]], 0)


if __name__ == '__main__':
    unittest.main()
