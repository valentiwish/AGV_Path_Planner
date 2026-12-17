"""Separate irrevocable controller work and the replaceable RMS queue."""


def execution_queues(data, robot, error_type):
    running = list(data.get('runningTaskMap', {}).get(robot, ()) or ())
    raw = data.get('navTaskQueueMap', {}).get(robot, ()) or ()
    sent = {s['taskId'] for s in running}
    if len(sent) != len(running):
        raise error_type(f'{robot}: running queue contains duplicate taskIds')
    if len({s['taskId'] for s in raw}) != len(raw):
        raise error_type(f'{robot}: nav queue contains duplicate taskIds')
    # Some reports mirror the controller prefix in both maps, including
    # timers. The controller owns those IDs, irrespective of the mirror flag.
    queued = [s for s in raw if s['taskId'] not in sent and not s.get('completed')]
    return running, queued


def remaining_issued(running, queued, start, robot, error_type):
    # A current one-second self-step is accounted as consumed. Timers
    # behind it or behind a dispatched move have not executed yet.
    issued = [s for s in running[start:] if not s.get('completed')]
    if issued and issued[0]['startPoint'] == issued[0]['endPoint']:
        issued = issued[1:]
    # An inconsistent frame cannot authorize dropping or joining motions.
    chain = issued + queued
    if any(a['endPoint'] != b['startPoint'] for a, b in zip(chain, chain[1:])):
        raise error_type(f'{robot}: remaining runtime queue is not continuous')
    return issued
