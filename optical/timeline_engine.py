"""Execution timing for optical vehicles."""
from planning.timeline import (AGVStateAtTime, AGVTimeline, TimeWindow, TERMINAL_OCCUPANCY_TIME,
                               TimelineEngine as BaseTimeline, parse_replan_semantics)
from optical import rms_execution_timeline
import numpy as np


class TimelineEngine(BaseTimeline):
    execution = rms_execution_timeline
    default_ahead = 1
    unlock_fraction = 1.0

    def departure_after_station_release(self, owner, index, node, release, safety_interval):
        """Allow passage after the optical release margin and any pending lock confirmation."""
        earliest = release + safety_interval
        profile = self.rms_execution_profiles.get(owner, {})
        interval = profile.get('frame_interval', 0.)
        if interval > 0 and index in (0, 1) and node in profile['locks'] and np.isfinite(release):
            observed = profile['observed_at']
            if release > observed:
                confirmation = observed + np.ceil((release - observed) / interval) * interval
                earliest = max(earliest, confirmation)
        return earliest
