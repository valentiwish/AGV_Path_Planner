from optical.rds_http_interface_package.interface_realtime_snapshot import (
    DISPATCHER, prepare_realtime_payload, submit_socketio_snapshot,
)
from optical.rds_http_interface_package.socketio_snapshot_gate import (
    SocketIOSnapshotGate,
)
from wireless.rds_http_interface_package.interface_socketio_realtime import SOCKETIO_REALTIME

SNAPSHOT_GATE = SocketIOSnapshotGate(
    prepare_payload=prepare_realtime_payload,
    submit_payload=submit_socketio_snapshot,
    invalidate_payload=DISPATCHER.invalidate,
)
