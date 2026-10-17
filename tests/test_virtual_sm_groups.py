"""SM 虚拟边缺省分组的契约、规划和实时输入回归。Author: Leo."""

from copy import deepcopy
import contextlib
import io
import time
import unittest

from test_runtime import active_payload
from astar_module import AStarPlanner, NoPathError
from main import run_planning_internal
from rds_http_interface_package.rms_conversion_layer import (
    ContractError, build_results_from_context, normalize_realtime_for_processing,
    to_internal_active, to_internal_realtime, validate_active_envelope,
    validate_algorithm_results, validate_realtime_envelope,
)
from rds_http_interface_package.socketio_snapshot_gate import SocketIOSnapshotGate


def virtual_payload():
    """构造经过两端已有 SM 节点的单向虚拟通路，返回独立请求副本。"""
    payload = active_payload()
    payload["data"]["pathList"] = [
        {"groupName": "test-map", "startPoint": "A", "endPoint": "SM1001", "curveLength": 2.0},
        {"startPoint": "SM1001", "endPoint": "SM2001", "curveLength": 1.0},
        {"groupName": "test-map", "startPoint": "SM2001", "endPoint": "C", "curveLength": 3.0},
    ]
    return payload


def realtime_payload(payload):
    """复制主动请求并移除主动专有字段，返回九字段实时包络。"""
    result = deepcopy(payload)
    del result["data"]["robotRunDTOListMap"]
    return result


class VirtualSMGroupTests(unittest.TestCase):
    def test_missing_null_and_empty_groups_accepted_only_for_sm_edges(self):
        """主动与实时契约均允许 SM 虚拟边省略、null 或空字符串分组。"""
        for value in (None, "", "   ", "missing"):
            with self.subTest(group=value):
                payload = virtual_payload()
                if value != "missing":
                    payload["data"]["pathList"][1]["groupName"] = value
                validate_active_envelope(payload)
                validate_realtime_envelope(realtime_payload(payload))
                self.assertEqual(to_internal_active(payload).map_data["node_count"], 4)

    def test_other_edges_keep_strict_group_validation(self):
        """普通边及仅单端为 SM 的边仍拒绝缺省或非法分组。"""
        for endpoints in (("A", "B"), ("SM1001", "B"), ("A", "SM2001"), ("SM1001", "SM1001")):
            for value in (None, "", 7, False, "missing"):
                with self.subTest(endpoints=endpoints, group=value):
                    payload = active_payload()
                    edge = {"startPoint": endpoints[0], "endPoint": endpoints[1], "curveLength": 1.0}
                    if value != "missing":
                        edge["groupName"] = value
                    payload["data"]["pathList"] = [edge]
                    for validate, wire in (
                        (validate_active_envelope, payload),
                        (validate_realtime_envelope, realtime_payload(payload)),
                    ):
                        with self.assertRaises(ContractError):
                            validate(wire)

    def test_sm_edges_keep_other_field_checks(self):
        """SM 豁免不放宽长度、未知字段及非字符串分组校验。"""
        for change in ({"curveLength": -1}, {"curveLength": "bad"}, {"extra": True}, {"groupName": 3}):
            with self.subTest(change=change):
                payload = virtual_payload()
                payload["data"]["pathList"][1].update(change)
                with self.assertRaises(ContractError):
                    validate_active_envelope(payload)

    def test_virtual_route_reaches_existing_nodes_and_output_validation(self):
        """虚拟边接入已有节点，算法结果可完整通过输出校验。"""
        payload = virtual_payload()
        original = deepcopy(payload)
        internal = to_internal_active(payload, active_plan_received_at=time.time())
        names = internal.map_data["node_id_by_name"]
        path, cost, _ = AStarPlanner(internal.map_data).find_path(names["A"], names["C"])
        self.assertEqual([internal.map_data["node_names"][node] for node in path], ["A", "SM1001", "SM2001", "C"])
        self.assertEqual(cost, 6.0)
        with self.assertRaises(NoPathError):
            AStarPlanner(internal.map_data).find_path(names["C"], names["A"])
        with contextlib.redirect_stdout(io.StringIO()):
            context = run_planning_internal(internal, "sm-virtual-test", payload)
        results = build_results_from_context(payload, context, ["test-robot"])
        validate_algorithm_results(payload, results, ["test-robot"])
        self.assertEqual(results[0]["pathPlanning"][1],
                         {"startPoint": "SM1001", "endPoint": "SM2001", "totalCurveLength": 1.0})
        self.assertEqual(payload, original)

    def test_realtime_conversion_and_socket_gate_accept_virtual_edge(self):
        """实时转换和 Socket.IO 入口使用同一缺省规则，不丢弃合法帧。"""
        payload = realtime_payload(virtual_payload())
        active = to_internal_active(virtual_payload(), active_plan_received_at=time.time())
        converted = to_internal_realtime(payload, snapshot_received_at=time.time(),
                                        planning_time_context=active.planning_time_context)
        self.assertEqual(converted.map_data["node_count"], 4)
        submitted = []
        gate = SocketIOSnapshotGate(prepare_payload=normalize_realtime_for_processing,
            submit_payload=lambda value, **kw: submitted.append(value),
            invalidate_payload=lambda reason: None)
        self.addCleanup(gate.close)
        now = int(time.time() * 1000)
        snapshot = {"runtimeId": "sm-test", "version": 1, "capturedAt": now,
                    "validUntil": now + 60000, "status": "READY", "data": payload["data"]}
        self.assertTrue(gate.accept(snapshot)["usable"])
        self.assertEqual(len(submitted), 1)

    def test_unrelated_duplicate_elevator_edges_do_not_block_ordinary_route(self):
        """两台电梯的重复孤立虚拟边不阻断普通导航。"""
        payload = active_payload()
        for _ in range(2):
            payload["data"]["pathList"].extend([
                {"startPoint": "SM1001", "endPoint": "SM2001", "curveLength": 1.0},
                {"startPoint": "SM2001", "endPoint": "SM1001", "curveLength": 1.0},
            ])
        internal = to_internal_active(payload, active_plan_received_at=time.time())
        names = internal.map_data["node_id_by_name"]
        _, cost, _ = AStarPlanner(internal.map_data).find_path(names["A"], names["C"])
        self.assertEqual(cost, 2)
        validate_realtime_envelope(realtime_payload(payload))

    def test_virtual_chain_resolves_from_one_anchored_endpoint(self):
        """乱序 SM 虚拟链沿已知端点确定分组，不生成重复物理节点。"""
        payload = virtual_payload()
        payload["data"]["pathList"] = [
            {"startPoint": "SM2001", "endPoint": "SM3001", "curveLength": 1.0},
            {"startPoint": "SM1001", "endPoint": "SM2001", "curveLength": 1.0},
            {"groupName": "test-map", "startPoint": "A", "endPoint": "SM1001", "curveLength": 2.0},
        ]
        payload["data"]["agents"][0]["endPoint"] = "SM3001"
        payload["data"]["robotRunDTOListMap"]["test-robot"]["stationList"] = ["A", "SM3001"]
        internal = to_internal_active(payload)
        self.assertEqual(internal.map_data["node_count"], 4)
        self.assertTrue(all(group == "test-map" for group, _ in internal.map_data["node_keys"]))

    def test_virtual_only_input_resolves_agent_group(self):
        """仅有虚拟边时，以明确的 SM 端点 Agent 分组保持节点身份。"""
        payload = virtual_payload()
        payload["data"]["pathList"] = [payload["data"]["pathList"][1]]
        payload["data"]["agents"][0].update(startPoint="SM1001", endPoint="SM2001")
        payload["data"]["robotRunDTOListMap"]["test-robot"]["stationList"] = ["SM1001", "SM2001"]
        self.assertEqual(to_internal_active(payload).map_data["node_keys"],
                         [("test-map", "SM1001"), ("test-map", "SM2001")])

    def test_conflicting_virtual_group_ownership_rejected(self):
        """存在相互冲突的分组归属时拒绝猜测。"""
        payload = virtual_payload()
        payload["data"]["pathList"][2]["groupName"] = "other-map"
        with self.assertRaisesRegex(ContractError, "ambiguous"):
            validate_active_envelope(payload)

    def test_forbidden_virtual_edge_remains_blocked(self):
        """缺省分组不绕过虚拟边禁行和结果禁行校验。"""
        payload = virtual_payload()
        payload["data"]["forbiddenArea"]["forbiddenPaths"] = [
            {"startPoint": "SM1001", "endPoint": "SM2001", "curveLength": 1.0}
        ]
        internal = to_internal_active(payload)
        names = internal.map_data["node_id_by_name"]
        with self.assertRaises(NoPathError):
            AStarPlanner(internal.map_data).find_path(names["A"], names["C"])
        results = [{"robotName": "test-robot", "pathPlanning": [
            {"startPoint": a, "endPoint": b, "totalCurveLength": length}
            for a, b, length in (("A", "SM1001", 2), ("SM1001", "SM2001", 1), ("SM2001", "C", 3))
        ]}]
        with self.assertRaisesRegex(ContractError, "forbidden"):
            validate_algorithm_results(payload, results)

    def test_existing_grouped_paths_and_sm_case_are_preserved(self):
        """显式分组路径保持原行为，SM 前缀判定不改写站点大小写。"""
        payload = virtual_payload()
        payload["data"]["pathList"][1]["groupName"] = "test-map"
        validate_active_envelope(payload)
        payload["data"]["pathList"] = [
            {"groupName": "test-map", "startPoint": "A", "endPoint": "sm1001", "curveLength": 2},
            {"startPoint": "sm1001", "endPoint": "sm2001", "curveLength": 1},
            {"groupName": "test-map", "startPoint": "sm2001", "endPoint": "C", "curveLength": 3},
        ]
        self.assertIn(("test-map", "sm1001"), to_internal_active(payload).map_data["node_keys"])


if __name__ == "__main__":
    unittest.main()
