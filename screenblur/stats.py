"""Where the milliseconds go. Any thread adds samples; table() prints averages and starts over.

Uses the real clock on purpose (not screenblur.clock): a replay's virtual time would measure nothing."""
import threading
from contextlib import contextmanager
from time import perf_counter

from screenblur import settings as cfg

_lock = threading.Lock()
_data = {}                                   # group -> {name: [runs, total ms, max ms]}, in first-seen order


def add(group, name, ms):
    if not cfg.TIMING:
        return
    with _lock:
        e = _data.setdefault(group, {}).setdefault(name, [0, 0.0, 0.0])
        e[0] += 1
        e[1] += ms
        e[2] = max(e[2], ms)


@contextmanager
def span(group, name):
    t = perf_counter()
    try:
        yield
    finally:
        add(group, name, (perf_counter() - t) * 1000)


def table(group, title, frames=None):
    """The group's rows as text (and clear them), or "" without samples.

    frames: the stages add up to one frame, so also show each one's cost per frame and share of the total."""
    with _lock:
        rows = _data.pop(group, None)
    if not rows:
        return ""
    total = sum(r[1] for r in rows.values())
    head = f"  {'':<44}{'avg ms':>9}{'max ms':>9}{'runs':>7}"
    out = [title, head + (f"{'ms/frame':>10}{'share':>7}" if frames else f"{'total s':>9}")]
    for name, (n, s, mx) in rows.items():
        line = f"  {name:<44}{s / n:>9.1f}{mx:>9.1f}{n:>7}"
        if frames:
            line += f"{s / frames:>10.2f}{100 * s / max(total, 1e-9):>6.0f}%"
        else:
            line += f"{s / 1000:>9.1f}"
        out.append(line)
    if frames:
        out.append(f"  {'TOTAL per frame':<44}{'':>25}{total / frames:>10.2f}{100:>6}%")
    return "\n".join(out)
