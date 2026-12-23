"""Combines the evidence into blur / do not blur."""
import math

from screenblur import settings as cfg
from screenblur.clock import time
from screenblur.core.sections import SECTION_KEYS, section_weight


def scan_blur_box(t):
    """Box to blur for a scan-found face: the face, plus the body estimate if the body agrees."""
    if t.face_box is None:
        return t.box
    if not t.ext_readings:
        return t.face_box
    m = sum(t.ext_readings) / len(t.ext_readings)
    thr = t.ext_thr - cfg.HYSTERESIS if t.ext_on else t.ext_thr + cfg.HYSTERESIS
    t.ext_on = m >= thr
    return t.box if t.ext_on else t.face_box


# ---- blur policy + patches ----------------------------------------------------
def logit(p):
    p = min(max(p, 1e-3), 1.0 - 1e-3)
    return math.log(p / (1.0 - p))


def style_amount(t):
    """0..1: how drawn (anime, cartoon) this person looks. 0 = photo or realistic render, which keeps the
    behaviour exactly as it was before the style router existed."""
    if not cfg.STYLE_ROUTER or len(t.style_readings) < 2:
        return 0.0
    m = sum(t.style_readings) / len(t.style_readings)
    return min(1.0, max(0.0, (m - cfg.STYLE_MIN_P) / max(1e-6, cfg.STYLE_FULL_P - cfg.STYLE_MIN_P)))


def body_factor(t):
    """How much a body reading counts: the less of a body is in view, the less it says (never below BODY_MIN_W)."""
    if t.vis is None:
        return 1.0
    return cfg.BODY_MIN_W + (1.0 - cfg.BODY_MIN_W) * t.vis


def gate_factor(t):
    """1.0 for something that looks like a person, down to PERSON_GATE_MIN for something that doesn't (text, a car,
    a UI square): the evidence about 'woman or man' means little when there may be nobody there."""
    if cfg.PERSON_GATE_MIN >= 1.0 or not t.pres_readings:
        return 1.0
    m = sum(t.pres_readings) / len(t.pres_readings)
    g = min(1.0, max(0.0, (m - cfg.PERSON_GATE_LO) / max(1e-6, cfg.PERSON_GATE_HI - cfg.PERSON_GATE_LO)))
    return cfg.PERSON_GATE_MIN + (1.0 - cfg.PERSON_GATE_MIN) * g


def fused_p(t):
    """Weighted average (in log-odds) of the face and body evidence; None if there is none."""
    parts = []
    face, body = t.readings, t.body_readings
    fw = cfg.FACE_WEIGHT * (1.0 - min(cfg.STYLE_FACE_CUT, 0.99) * style_amount(t))   # drawn faces: face model counts less
    if face and fw > 0:
        parts.append((fw, sum(face) / len(face)))
    if body and cfg.BODY_WEIGHT > 0:
        parts.append((cfg.BODY_WEIGHT * body_factor(t), sum(body) / len(body)))
    for k, (rd, cov) in t.sec.items():
        w = section_weight(k) * cov
        if rd and w > 0:
            parts.append((w, sum(rd) / len(rd)))
    if not parts and not (t.learned or t.pin):
        return None
    z = sum(w * logit(p) for w, p in parts) / sum(w for w, _ in parts) if parts else 0.0
    z *= gate_factor(t)
    z = max(-50.0, min(50.0, z + t.learned + t.pin))                # + what the feedback memory says
    return 1.0 / (1.0 + math.exp(-z))


LAT_LEFT = [30]


def secs_text(t):
    return "".join(f" {SECTION_KEYS[k].lower()} {sum(rd) / len(rd):.2f}" for k, (rd, _c) in sorted(t.sec.items()) if rd)


def describe(t):
    f = sum(t.readings) / len(t.readings) if t.readings else None
    b = sum(t.body_readings) / len(t.body_readings) if t.body_readings else None
    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    return (f"face {fmt(f)} (n={len(t.readings)}) body {fmt(b)} (n={len(t.body_readings)}, x{body_factor(t):.2f}) gate x{gate_factor(t):.2f}{secs_text(t)} "
            f"drawn {style_amount(t):.2f} learned {t.learned:+.1f} pin {t.pin:+.1f}")


def should_blur(t):
    p = fused_p(t)
    if p is None:
        return cfg.BLUR_UNKNOWN
    if cfg.DEBUG_FLIPS and t.decision is None and LAT_LEFT[0] > 0:
        LAT_LEFT[0] -= 1
        print(f"new person decided {(time.monotonic() - t.born) * 1000:.0f} ms after it appeared | {describe(t)}")
    z = logit(p) - logit(cfg.BLUR_THRESHOLD)
    band = cfg.UNCERTAIN_Z_FACE if t.readings else cfg.UNCERTAIN_Z      # body-only evidence is the shaky kind
    if z >= band:
        out = True
    elif z <= -band:
        out = False
    elif t.decision is not None:
        out = t.decision                                   # evidence too weak to change anything
    else:
        out = cfg.BLUR_UNKNOWN
    if cfg.DEBUG_FLIPS and out != t.decision and t.decision is not None:
        print(f"decision -> {'BLUR' if out else 'clear'} at {tuple(int(v) for v in t.box)} "
              f"p={p:.2f} | {describe(t)}")
    t.decision = out
    return out
