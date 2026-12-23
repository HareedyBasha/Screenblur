"""Which parts of the screen to scan."""
from screenblur import settings as cfg
from screenblur.core.geometry import iou


def clip_windows(rects, fw, fh):
    """Clip window rects to the captured screen; drop ones that are off-screen or tiny."""
    out = []
    for x, y, w, h in rects:
        x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
        if x1 - x0 >= cfg.MIN_WINDOW_PX and y1 - y0 >= cfg.MIN_WINDOW_PX:
            out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def plan_jobs(windows, fw, fh):
    """What to scan this frame: [(roi, keep)].

    roi = (x, y, w, h) region that gets cropped and run through the models.
    keep = window rects a detection's center must fall inside (None = everything in the roi).
    windows None means scan the whole screen; an empty list means scan nothing."""
    if windows is None:
        return [((0, 0, fw, fh), None)]
    rects = clip_windows(windows, fw, fh)
    if not rects:
        return []
    if len(rects) == 1:
        return [(rects[0], None)]
    x0, y0 = min(r[0] for r in rects), min(r[1] for r in rects)
    x1, y1 = max(r[0] + r[2] for r in rects), max(r[1] + r[3] for r in rects)
    union = (x0, y0, x1 - x0, y1 - y0)
    total = sum(w * h for _, _, w, h in rects)
    combine = cfg.TARGET_MODE == "union" or (
        cfg.TARGET_MODE == "auto" and
        (len(rects) > cfg.MAX_SEPARATE or union[2] * union[3] <= cfg.UNION_MAX_RATIO * total))
    if combine:
        return [(union, rects)]            # one scan; detections outside the windows are dropped
    return [(r, None) for r in rects]      # one scan per window


def inside_any(box, rects):
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in rects)


def dedupe(boxes):
    """Drop near-duplicate boxes (a person seen through two overlapping windows)."""
    kept = []
    for b in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        if all(iou(b, k) < 0.5 for k in kept):
            kept.append(b)
    return kept


def jobs_bbox(jobs):
    x0, y0 = min(r[0] for r, _ in jobs), min(r[1] for r, _ in jobs)
    x1, y1 = max(r[0] + r[2] for r, _ in jobs), max(r[1] + r[3] for r, _ in jobs)
    return x0, y0, x1, y1
