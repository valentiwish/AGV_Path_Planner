"""Execution timing for wireless vehicles."""
from planning.timeline import (AGVStateAtTime, AGVTimeline, TimeWindow, TERMINAL_OCCUPANCY_TIME,
                               TimelineEngine as BaseTimeline, parse_replan_semantics)
from wireless import rms_execution_timeline


class TimelineEngine(BaseTimeline):
    execution = rms_execution_timeline
