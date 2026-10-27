"""开发者电梯虚拟边版本的契约、跨组规划及实时转换回归。Author: Leo."""

from copy import deepcopy
import contextlib
import io
import time
import unittest

from test_runtime import active_payload
from astar_module import AStarPlanner, NoPathError
from main import run_planning_internal
from rds_http_interface_package.rms_conversion_layer import (
    ContractError, RMSInputError, build_results_from_context,
    normalize_realtime_for_processing, to_internal_active, to_internal_realtime,
    validate_active_envelope, validate_algorithm_results, validate_realtime_envelope,
)
from rds_http_interface_package.socketio_snapshot_gate import SocketIOSnapshotGate


def elevator_payload(cross_group=False):
    """返回独立请求，两端已有真实地图节点，虚拟段缺省分组。"""
    payload = active_payload()
    payload["data"]["pathList"] = [
        {"groupName": "test-map", "startPoint": "A", "endPoint": "SM1001", "curveLength": 2.0},
        {"startPoint": "SM1001", "endPoint": "SM2001", "curveLength": 1.0},
        {"groupName": "other-map" if cross_group else "test-map",
         "startPoint": "SM2001", "endPoint": "C", "curveLength": 3.0},
    ]
    return payload


def realtime_payload(payload):
    """复制并移除主动请求专有字段，返回九字段实时快照。"""
    result = deepcopy(payload)
    del result["data"]["robotRunDTOListMap"]
    return result


class ElevatorGroupTests(unittest.TestCase):
    def assert_planning(self, payload, expected_names):
        """验证实际寻路、完整结果转换及原始报文不被改写，返回内部规划输入。"""
        original = deepcopy(payload)
        internal = to_internal_active(payload, active_plan_received_at=time.time())
        task = internal.tasks_data[0]
        path, cost, _ = AStarPlanner(internal.map_data).find_path(task["start"], task["goal"])
        self.assertEqual([internal.map_data["node_names"][node] for node in path], expected_names)
        self.assertEqual(cost, 6.0)
        with contextlib.redirect_stdout(io.StringIO()):
            context = run_planning_internal(internal, "elevator-group-test", payload)
        results = build_results_from_context(payload, context, ["test-robot"])
        validate_algorithm_results(payload, results, ["test-robot"])
        self.assertEqual(len(results[0]["pathPlanning"]), 3)
        self.assertEqual(payload, original)
        return internal

    def test_sm_missing_null_and_empty_group(self):
        """同组和跨组 SM 段均允许缺失、null 或空文本分组。"""
        for cross_group in (False, True):
            for value in ("missing", None, "", "   "):
                with self.subTest(cross_group=cross_group, group=value):
                    payload = elevator_payload(cross_group)
                    if value != "missing":
                        payload["data"]["pathList"][1]["groupName"] = value
                    validate_active_envelope(payload)
                    validate_realtime_envelope(realtime_payload(payload))
                    self.assertEqual(to_internal_active(payload).map_data["node_count"], 4)

    def test_other_segments_keep_strict_group_validation(self):
        """普通段、单端 SM 及等待自环的缺省或非法分组仍被拒绝。"""
        for start, end in (("A", "C"), ("SM1001", "C"), ("A", "SM2001"), ("SM1001", "SM1001")):
            for group in ("missing", None, "", 7, False):
                with self.subTest(start=start, end=end, group=group):
                    payload = active_payload()
                    edge = {"startPoint": start, "endPoint": end, "curveLength": 1.0}
                    if group != "missing":
                        edge["groupName"] = group
                    payload["data"]["pathList"] = [edge]
                    with self.assertRaises(ContractError):
                        validate_active_envelope(payload)
                    with self.assertRaises(ContractError):
                        validate_realtime_envelope(realtime_payload(payload))

    def test_virtual_segment_keeps_other_field_validation(self):
        """虚拟段不豁免非法长度、未知字段或非字符串分组。"""
        for change in ({"curveLength": -1}, {"curveLength": "bad"}, {"extra": True}, {"groupName": 3}):
            with self.subTest(change=change):
                payload = elevator_payload()
                payload["data"]["pathList"][1].update(change)
                with self.assertRaises(ContractError):
                    validate_active_envelope(payload)

    def test_same_group_full_planning(self):
        """同组虚拟路径可完成规划和结果校验。"""
        self.assert_planning(elevator_payload(), ["A", "SM1001", "SM2001", "C"])

    def test_cross_group_planning_keeps_native_nodes(self):
        """跨组连接复用真实节点 ID，别名不复制节点或改写原生分组。"""
        internal = self.assert_planning(elevator_payload(True), ["A", "SM1001", "SM2001", "C"])
        data = internal.map_data
        lookup = data["node_id_by_group_and_name"]
        self.assertEqual(data["node_count"], 4)
        self.assertIn(("other-map", "SM2001"), data["node_keys"])
        self.assertEqual(lookup[("test-map", "SM2001")], lookup[("other-map", "SM2001")])

    def test_cross_group_realtime_and_socket_snapshot(self):
        """实时队列转换及 Socket.IO 入口支持与主动规划一致的跨组连接。"""
        payload = elevator_payload(True)
        internal = to_internal_active(payload, active_plan_received_at=time.time())
        wire = realtime_payload(payload)
        wire["data"]["navTaskQueueMap"] = {"test-robot": [
            {"taskId": f"virtual-{i}", "startPoint": edge["startPoint"], "endPoint": edge["endPoint"],
             "totalCurveLength": edge["curveLength"], "dispatched": False, "completed": False}
            for i, edge in enumerate(payload["data"]["pathList"])
        ]}
        converted = to_internal_realtime(wire, snapshot_received_at=time.time(),
                                        planning_time_context=internal.planning_time_context)
        self.assertEqual(len(converted.runtime_paths_by_agv_id), 1)
        submitted = []
        gate = SocketIOSnapshotGate(prepare_payload=normalize_realtime_for_processing,
            submit_payload=lambda value, **kwargs: submitted.append(value),
            invalidate_payload=lambda reason: None)
        self.addCleanup(gate.close)
        now = int(time.time() * 1000)
        result = gate.accept({"runtimeId": "elevator-test", "version": 1, "capturedAt": now,
                              "status": "READY", "validUntil": now + 60000, "data": wire["data"]})
        self.assertTrue(result["usable"])
        self.assertEqual(len(submitted), 1)

    def test_reverse_access_requires_reverse_virtual_edge(self):
        """单向虚拟边不自动赋予反向跨组访问。"""
        payload = elevator_payload(True)
        payload["data"]["agents"][0].update(groupName="other-map", startPoint="C", endPoint="A")
        with self.assertRaises(RMSInputError):
            to_internal_active(payload)

    def test_explicit_reverse_virtual_edge_allows_return_route(self):
        """显式提供反向普通边和虚拟边后，返回路线可完成结果转换。"""
        payload = elevator_payload(True)
        payload["data"]["pathList"].extend([
            {"groupName": "other-map", "startPoint": "C", "endPoint": "SM2001", "curveLength": 3.0},
            {"startPoint": "SM2001", "endPoint": "SM1001", "curveLength": 1.0},
            {"groupName": "test-map", "startPoint": "SM1001", "endPoint": "A", "curveLength": 2.0},
        ])
        payload["data"]["agents"][0].update(groupName="other-map", startPoint="C", endPoint="A")
        payload["data"]["robotRunDTOListMap"]["test-robot"]["stationList"] = ["C", "A"]
        self.assert_planning(payload, ["C", "SM2001", "SM1001", "A"])

    def test_virtual_and_destination_forbidden_edges_remain_blocked(self):
        """同组与跨组规划均执行虚拟边和目标组普通边的禁行约束。"""
        for cross_group in (False, True):
            for index in (1, 2):
                with self.subTest(cross_group=cross_group, edge_index=index):
                    payload = elevator_payload(cross_group)
                    blocked = dict(payload["data"]["pathList"][index])
                    blocked.pop("groupName", None)
                    payload["data"]["forbiddenArea"]["forbiddenPaths"] = [blocked]
                    internal = to_internal_active(payload)
                    task = internal.tasks_data[0]
                    with self.assertRaises(NoPathError):
                        AStarPlanner(internal.map_data).find_path(task["start"], task["goal"])
                    steps = [{"startPoint": edge["startPoint"], "endPoint": edge["endPoint"],
                              "totalCurveLength": edge["curveLength"]} for edge in payload["data"]["pathList"]]
                    with self.assertRaisesRegex(ContractError, "forbidden"):
                        validate_algorithm_results(payload, [{"robotName": "test-robot", "pathPlanning": steps}])

    def test_orphan_virtual_configuration_is_rejected(self):
        """完整保留开发者策略：孤立电梯边缺少已分组节点时拒绝整帧。"""
        payload = active_payload()
        payload["data"]["pathList"].append({"startPoint": "SM1001", "endPoint": "SM2001", "curveLength": 1.0})
        with self.assertRaisesRegex(ContractError, "existing grouped station"):
            validate_active_envelope(payload)
        with self.assertRaisesRegex(ContractError, "existing grouped station"):
            validate_realtime_envelope(realtime_payload(payload))

    def test_missing_intermediate_grouped_node_is_rejected(self):
        """虚拟链中间节点不能只根据其他虚拟边猜测归属。"""
        payload = elevator_payload()
        payload["data"]["pathList"][1:2] = [
            {"startPoint": "SM1001", "endPoint": "SM1500", "curveLength": 1.0},
            {"startPoint": "SM1500", "endPoint": "SM2001", "curveLength": 1.0},
        ]
        with self.assertRaisesRegex(ContractError, "SM1500"):
            validate_active_envelope(payload)

    def test_ambiguous_station_identity_is_rejected(self):
        """真实地图中的同名 SM 分属多个组时拒绝错误连图。"""
        payload = elevator_payload(True)
        payload["data"]["pathList"].append(
            {"groupName": "third-map", "startPoint": "SM1001", "endPoint": "X", "curveLength": 1.0})
        with self.assertRaisesRegex(ContractError, "elevator endpoint SM1001 must identify one existing grouped station"):
            validate_active_envelope(payload)

    def test_cross_group_without_virtual_edge_is_rejected(self):
        """没有虚拟连接时不授予跨组节点别名。"""
        payload = elevator_payload(True)
        payload["data"]["pathList"].pop(1)
        with self.assertRaises(RMSInputError):
            to_internal_active(payload)


if __name__ == "__main__":
    unittest.main()
