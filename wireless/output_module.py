from planning.output import OutputModule as BaseOutput, _wait_slices
from wireless.algorithm_logging import algorithm_log


class OutputModule(BaseOutput):
    log = staticmethod(algorithm_log)
