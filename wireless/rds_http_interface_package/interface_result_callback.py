"""Shared error text for rejected active requests."""
from __future__ import annotations


def planning_failure_info(exc: BaseException) -> str:
    return f"规划失败：{exc}；请检查相关机器人任务、地图站点及禁行配置"
