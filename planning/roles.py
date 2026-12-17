"""Only classify the current endpoint. A later leg needs its own request."""


def classify_endpoints(state, data, realtime_data):
    if data is not None:
        # Simultaneous new requests have equal rank. Only a successful
        # commit persists the ranks computed on this snapshot.
        ordinal = 1 + max((v.get('assigned', 0) for v in state.values()), default=0)
        for agent in data['agents']:
            robot = agent['robotName']
            start, end = agent['startPoint'], agent['endPoint']
            old = state.get(robot)
            run = data['robotRunDTOListMap'].get(robot)
            if run is None and old and old['end'] == end:
                continue
            if run is None:
                seq = old['seq'] if (old and old['end'] == start and old['cursor'] < len(old['seq'])
                                    and old['seq'][old['cursor']] == end) else []
            else:
                seq = [s for s in run.get('stationList', []) if s is not None and s != '']
            if old and old['seq'] == seq and old['end'] == end:
                # Replanning/duplicate requests do not advance a business stage.
                continue
            cursor = old['cursor'] if old and old['seq'] == seq else 0
            if cursor == len(seq) and seq and start == seq[0]:
                cursor = 0
            if cursor < len(seq) and seq[cursor] == start:
                cursor += 1
            hit = next((i for i in range(cursor, len(seq)) if seq[i] == end), None)
            role = ('intermediate' if hit is not None and hit + 1 < len(seq)
                    else 'final' if hit is not None else 'unknown')
            continuing = old and (old['end'] == end or (
                old['end'] == start and old['role'] == 'intermediate'))
            state[robot] = {'seq': seq, 'cursor': hit + 1 if hit is not None else cursor,
                            'end': end, 'role': role,
                            'since': old.get('since', ordinal) if continuing else ordinal,
                            'assigned': old['assigned'] if old and old['end'] == end else ordinal}
            if old and old['end'] != end:
                state[robot]['previous'] = {'role': old['role'], 'end': old['end']}
    roles = {robot: {k: value[k] for k in ('role', 'end', 'since', 'assigned')}
             for robot, value in state.items()}
    if realtime_data is not None:
        ends = {a['robotName']: a['endPoint'] for a in realtime_data['agents']}
        locks = realtime_data['lockedStations']
        for robot, value in state.items():
            previous = value.get('previous')
            if previous and (ends.get(robot) == previous['end'] or (
                    robot not in ends and locks.get(previous['end']) == robot
                    and locks.get(value['end']) != robot)):
                # A queued/transition frame can still describe the preceding
                # stage. Interpret its endpoint; do not advance cached state.
                roles[robot] = dict(previous)
    return roles
