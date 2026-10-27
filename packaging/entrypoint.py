"""Standalone Windows distribution entry. Existing application code is unchanged."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    root = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[1]
    )
    os.chdir(root)
    # The original server imports a few sibling interface modules by bare name.
    # Keep the original source import behavior, without modifying its files.
    sys.path.insert(0, str(root / "rds_http_interface_package"))

    config_file = root / "configs" / "runtime_config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Missing deployment config: {config_file}")

    # Frozen module __file__ points below root when built using
    # PyInstaller --onedir --contents-directory ., matching source layout.
    from rds_http_interface_package.planner_config import load_planner_config

    config = load_planner_config()
    os.environ["RDS_BASE_URL"] = f"http://{config['rdsHost']}:{config['rdsPort']}"
    os.environ["PUSHERGO_URL"] = f"http://{config['pusherGoHost']}:{config['pusherGoPort']}"
    os.environ.pop("RDS_CALLBACK_DISABLED", None)
    os.environ.setdefault("PYTHONUTF8", "1")

    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    filenames = {
        "ALGORITHM_LOG_FILE": "algorithm.log",
        "REPLAN_ACTIVE_LOG_FILE": "replan_active.log",
        "REPLAN_REALTIME_LOG_FILE": "replan_realtime.log",
        "RDS_LOG_FILE": "interface.log",
        "RDS_DELTA_LOG_FILE": "realtime_delta.log",
        "RDS_ACTIVE_REQUEST_LOG_FILE": "active_requests.log",
        "RDS_REALTIME_SNAPSHOT_LOG_FILE": "realtime_snapshots.log",
    }
    for name, filename in filenames.items():
        os.environ.setdefault(name, str(log_dir / filename))

    from rds_http_interface_package.interface_server import app
    import uvicorn

    print(f"Path Planner: http://{config['listenHost']}:{config['listenPort']}", flush=True)
    print(f"Configuration: {config_file}", flush=True)
    uvicorn.run(app, host=config["listenHost"], port=config["listenPort"], log_level="info")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
