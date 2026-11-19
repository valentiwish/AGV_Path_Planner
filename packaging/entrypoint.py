"""Launch the combined service from a portable Windows distribution."""

import os
import sys
from pathlib import Path


def main() -> None:
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
    os.chdir(root)

    from optical.rds_http_interface_package.planner_config import (
        load_planner_config as load_optical_config,
    )
    from wireless.rds_http_interface_package.planner_config import load_planner_config

    # Match wireless/start_path_planner.ps1 for shared connection and listen settings.
    config = load_planner_config()
    load_optical_config()
    os.environ["RDS_BASE_URL"] = f"http://{config['rdsHost']}:{config['rdsPort']}"
    os.environ["PUSHERGO_URL"] = f"http://{config['pusherGoHost']}:{config['pusherGoPort']}"
    os.environ.pop("RDS_CALLBACK_DISABLED", None)

    # The Socket.IO client reads the connection environment when it is imported.
    from planner_entry import app
    import uvicorn

    print(f"Path Planner: http://{config['listenHost']}:{config['listenPort']}", flush=True)
    uvicorn.run(app, host=config["listenHost"], port=config["listenPort"], log_level="info")


if __name__ == "__main__":
    main()
