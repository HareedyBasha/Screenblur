"""The program's clock. Live it is the real 'time' module; replay and video analysis swap in a virtual one."""
import time as _real


class VirtualClock:
    """Runs on a recording's own clock: set .t before each frame."""

    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def perf_counter(self):
        return self.t

    def time(self):
        return self.t

    def sleep(self, _):
        pass

    def __getattr__(self, name):
        return getattr(_real, name)


class _Proxy:
    impl = _real

    def __getattr__(self, name):
        return getattr(self.impl, name)


time = _Proxy()


def use(clock=None):
    """Make every module read time from `clock`; None goes back to the real one."""
    time.impl = _real if clock is None else clock
