"""Read the single deployment configuration shared by startup and validation."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "runtime_config.json"


@lru_cache(maxsize=1)
def load_planner_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise RuntimeError("runtime_config.json must contain an object")
    for key in ("rdsHost", "pusherGoHost", "listenHost"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise RuntimeError(f"runtime_config.json {key} must be a non-empty string")
    for key in ("rdsPort", "pusherGoPort", "listenPort"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
            raise RuntimeError(f"runtime_config.json {key} must be a TCP port (1-65535)")
    values = config.get("allowedAreaTypes")
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) for value in values
    ):
        raise RuntimeError("runtime_config.json allowedAreaTypes must be an integer array")
    return config


def rds_base_url() -> str:
    config = load_planner_config()
    return f"http://{config['rdsHost']}:{config['rdsPort']}"


def pusher_go_url() -> str:
    config = load_planner_config()
    return f"http://{config['pusherGoHost']}:{config['pusherGoPort']}"


def allowed_area_types() -> frozenset[int]:
    return frozenset(load_planner_config()["allowedAreaTypes"])
