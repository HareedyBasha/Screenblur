"""Faces within a person box, and the body sections placed from them."""
from screenblur import settings as cfg
from screenblur.core import combine


SECTION_KEYS = ("CHEST", "STOMACH", "WAIST", "THIGH", "KNEE")
SECOND_FACE_P = 0.8          # how female a smaller face must read before it overrides the largest one


def section_weight(k):
    return getattr(cfg, "BODY_W_" + SECTION_KEYS[k])


def section_edges():
    try:
        e = [float(v) for v in cfg.BODY_SECTION_EDGES.split(",")]
    except ValueError:
        e = []
    if len(e) != len(SECTION_KEYS) + 1 or any(b <= a for a, b in zip(e, e[1:])):
        e = [0.3, 1.8, 2.8, 3.8, 5.6, 8.5]
    return e


def section_geometry(face_y, face_h, box_h):
    """Where the body sections are in a person's box: [(k, row0, row1, cov)], rows counted from the top of the box.
    The sections are bands below the chin measured in face heights (BODY_SECTION_EDGES); cov is the share of a band
    that lies inside the box; sections with less than SECTION_MIN_COV are left out, so a bust has only a chest."""
    u = max(1.0, face_h)
    chin = face_y + face_h
    e = section_edges()
    out = []
    for k in range(len(SECTION_KEYS)):
        a, b = chin + e[k] * u, chin + e[k + 1] * u
        cov = (min(b, box_h) - max(a, 0.0)) / (b - a)
        if cov >= cfg.SECTION_MIN_COV:
            r0, r1 = int(max(0.0, a - cfg.SECTION_PAD * u)), int(min(box_h, b + cfg.SECTION_PAD * u))
            if r1 - r0 >= 12:
                out.append((k, r0, r1, min(1.0, cov)))
    return out


def pick_geom_face(faces):
    """(top, height) of the largest reasonably sure face: it only places the sections, so it is judged more
    loosely than the face whose gender reading counts."""
    ok = [f for f in faces if f[5] >= cfg.SECTION_FACE_CONF and f[2] >= 12.0]
    if not ok:
        return None
    f = max(ok, key=lambda f: f[2] * f[3])
    return f[1], f[3]


def pick_face(faces, w, h):
    """From [(x, y, w, h, p_female, det_score)] found in a person's head crop: (p_female, share of a body in
    view) for the largest face that passes FACE_CONF and MIN_FACE_PX, or None. w, h = the person's box. A whole
    person is about 8 face heights tall, a bust about 3."""
    ok = [f for f in faces if f[5] >= cfg.FACE_CONF and f[2] >= cfg.MIN_FACE_PX]
    if not ok:
        return None
    f = max(ok, key=lambda f: f[2] * f[3])
    ratio = max(w, h) / max(1.0, f[3])          # how much body is in view: always judged from the largest face
    p = f[4]
    if cfg.SECOND_FACE_SHARE < 1.0:             # a woman beside a man in the same box
        need = cfg.SECOND_FACE_SHARE * f[2] * f[3]
        others = [g[4] for g in ok if g[2] * g[3] >= need and g[4] >= SECOND_FACE_P]
        p = max([p] + others)
    return p, float(combine.ramp(ratio, cfg.BODY_VIS_BUST, cfg.BODY_VIS_FULL, 0.1))
