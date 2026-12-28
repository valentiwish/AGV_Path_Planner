"""Request envelope checks shared by both planning modes."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


class ContractError(ValueError):
    """Wire-format or semantic contract violation."""


def _obj(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{path} must be a JSON object")
    return value


def _exact_keys(value: Mapping[str, Any], expected: Sequence[str], path: str) -> None:
    actual = set(value.keys())
    wanted = set(expected)
    missing = sorted(wanted - actual)
    extra = sorted(actual - wanted)
    if missing or extra:
        parts = []
        if missing:
            parts.append("missing=" + ",".join(missing))
        if extra:
            parts.append("extra=" + ",".join(extra))
        raise ContractError(f"{path} fields mismatch: {'; '.join(parts)}")
