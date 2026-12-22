"""Reuse one validated realtime topology per input worker and communication mode."""
from threading import local

from planner_core.request_map import RequestMap


class RealtimeMaps(local):
    """Only the last ordered, validated wire edges survive a frame change."""
    previous = None

    def for_edges(self, paths):
        previous = self.previous
        if previous is None or paths != previous.payload["data"]["pathList"]:
            # Do not retain the payload, lock state, queues or area rules.
            previous = RequestMap.from_validated({"data": {"pathList": paths}})
            self.previous = previous
        return previous
