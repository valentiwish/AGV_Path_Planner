"""Apply wireless terminal and path-start rules to the common detector."""
from planning.conflicts import (ConflictDetail, ConflictDetector as BaseDetector, ConflictList,
                                ConflictType, released_source_for_forbidden_check)
from wireless.timeline_engine import TimelineEngine
from wireless import terminal_occupancy


class ConflictDetector(BaseDetector):
    terminal = terminal_occupancy
    timeline_type = TimelineEngine
    classify_start_as_crossing = False
