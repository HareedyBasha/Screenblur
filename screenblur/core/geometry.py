"""Box arithmetic."""
from screenblur import settings as cfg


def inside_frac(a, b):
    """Share of box a that lies inside box b."""
    ax, ay, aw, ah = a
    ix = max(0, min(ax + aw, b[0] + b[2]) - max(ax, b[0]))
    iy = max(0, min(ay + ah, b[1] + b[3]) - max(ay, b[1]))
    return ix * iy / (aw * ah) if aw * ah else 0.0


def is_duplicate(box, other):
    """Whether an extra (anime) box is the same person as one that is already there."""
    return iou(box, other) >= cfg.ANIME_DUP_IOU or bool(box[2] * box[3] and inside_frac(box, other) >= cfg.ANIME_DUP_INSIDE)


def merge_boxes(primary, extra):
    """The primary (YOLO) boxes stay exactly as they are; an extra (anime) box is added only if it isn't
    a duplicate of one that is already there."""
    out = list(primary)
    for b in extra:
        if not any(is_duplicate(b, k) for k in out):
            out.append(b)
    return out


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def expand_box(x, y, w, h, k, fw, fh):
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = max(0, int(cx - w * k / 2)), max(0, int(cy - h * k / 2))
    x1, y1 = min(fw, int(cx + w * k / 2)), min(fh, int(cy + h * k / 2))
    return (x0, y0, x1 - x0, y1 - y0)


def body_box_from_face(x, y, w, h, fw, fh):
    """Rough upper-body box under a face (size set by SCAN_BODY_WIDTH / SCAN_BODY_DEPTH)."""
    cx = x + w / 2
    half = cfg.SCAN_BODY_WIDTH * w / 2
    x0, x1 = max(0, int(cx - half)), min(fw, int(cx + half))
    y0, y1 = max(0, int(y - 0.6 * h)), min(fh, int(y + cfg.SCAN_BODY_DEPTH * h))
    return (x0, y0, x1 - x0, y1 - y0)
