"""Remember the branch selected by each active planning request."""
current = None


def select(data, wireless, optical):
    global current
    current = wireless if "taskStatusMap" in data else optical
    return current
