"""Combines the evidence into blur / do not blur."""
from screenblur import settings as cfg
from screenblur import stats
from screenblur.clock import time
from screenblur.core import combine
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
def style_amount(t):
    """0..1: how drawn (anime, cartoon) this person looks. 0 = photo or realistic render, which keeps the
    behaviour exactly as it was before the style router existed."""
    if not cfg.STYLE_ROUTER or len(t.style_readings) < 2:
        return 0.0
    m = sum(t.style_readings) / len(t.style_readings)
    return float(combine.ramp(m, cfg.STYLE_MIN_P, cfg.STYLE_FULL_P))


def body_factor(t):
    """How much a body reading counts: the less of a body is in view, the less it says (never below BODY_MIN_W)."""
    if t.vis is None:
        return 1.0
    return combine.body_factor(t.vis, cfg.BODY_MIN_W)


def gate_factor(t):
    """1.0 for something that looks like a person, down to PERSON_GATE_MIN for something that doesn't (text, a car,
    a UI square): the evidence about 'woman or man' means little when there may be nobody there."""
    if cfg.PERSON_GATE_MIN >= 1.0 or not t.pres_readings:
        return 1.0
    m = sum(t.pres_readings) / len(t.pres_readings)
    return float(combine.gate_factor(m, cfg.PERSON_GATE_MIN, cfg.PERSON_GATE_LO, cfg.PERSON_GATE_HI))


def person_p(t):
    """Mean learned p(this is a person), or None without a reading (check off, or no body pass yet)."""
    return sum(t.person_readings) / len(t.person_readings) if t.person_readings else None


def vetoed(t):
    """The learned person check says there is nobody here. A 'blur' flag beats it."""
    m = person_p(t)
    return m is not None and m < cfg.PERSON_VETO and t.pin <= 0 and t.learned <= 0


def only_part(t):
    """CLIP says the box is just a hand, arm or foot. A face in it, or a 'blur' flag, beats that."""
    r = t.part_readings
    return (cfg.PART_VETO > 0 and bool(r) and sum(r) / len(r) > cfg.PART_VETO
            and not t.readings and t.pin <= 0 and t.learned <= 0)


def fused_p(t):
    """Weighted average (in log-odds) of the face and body evidence; None if there is none."""
    if vetoed(t) or only_part(t):
        return combine.VETO_P
    parts = []
    face, body = t.readings, t.body_readings
    fw = combine.face_weight(cfg.FACE_WEIGHT, cfg.STYLE_FACE_CUT, style_amount(t))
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
    z, _ = combine.weighted_log_odds([(w, p, True) for w, p in parts])
    gate = gate_factor(t)
    if gate < 1.0:
        z = combine.shrink_to_threshold(z, gate, cfg.BLUR_THRESHOLD)
    z = z + t.learned + t.pin                               # + what the feedback memory says
    return float(combine.sig(z))


LAT_LEFT = [30]


def secs_text(t):
    return "".join(f" {SECTION_KEYS[k].lower()} {sum(rd) / len(rd):.2f}" for k, (rd, _c) in sorted(t.sec.items()) if rd)


def describe(t):
    f = sum(t.readings) / len(t.readings) if t.readings else None
    b = sum(t.body_readings) / len(t.body_readings) if t.body_readings else None
    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    return (f"face {fmt(f)} (n={len(t.readings)}) body {fmt(b)} (n={len(t.body_readings)}, x{body_factor(t):.2f}) gate x{gate_factor(t):.2f}{secs_text(t)} "
            f"{'' if person_p(t) is None else f'person {person_p(t):.2f} '}"
            f"{'' if not t.part_readings else f'part {sum(t.part_readings) / len(t.part_readings):.2f} '}"
            f"drawn {style_amount(t):.2f} learned {t.learned:+.1f} pin {t.pin:+.1f}")


def should_blur(t):
    p = fused_p(t)
    if p is None:
        return cfg.BLUR_UNKNOWN
    if cfg.DEBUG_FLIPS and t.decision is None and LAT_LEFT[0] > 0:
        LAT_LEFT[0] -= 1
        print(f"new person decided {(time.monotonic() - t.born) * 1000:.0f} ms after it appeared | {describe(t)}")
    zz = combine.margin(p, cfg.BLUR_THRESHOLD)
    band = cfg.UNCERTAIN_Z_FACE if t.readings else cfg.UNCERTAIN_Z      # body-only evidence is the shaky kind
    # evidence too weak to change anything keeps the earlier decision
    previous = t.decision if t.decision is not None else cfg.BLUR_UNKNOWN
    # clearing someone already blurred takes more evidence than clearing someone new
    clear_band = band + (cfg.UNBLUR_EXTRA_Z if t.decision else 0.0)
    out = True if zz >= band else False if zz <= -clear_band else bool(previous)
    if cfg.DEBUG_FLIPS and out != t.decision and t.decision is not None:
        print(f"decision -> {'BLUR' if out else 'clear'} at {tuple(int(v) for v in t.box)} "
              f"p={p:.2f} | {describe(t)}")
    if out and not t.timed_blur and t.face_box is None:
        t.timed_blur = True
        stats.add("new", "blur decided", (time.monotonic() - t.born) * 1000)
    t.decision = out
    return out
