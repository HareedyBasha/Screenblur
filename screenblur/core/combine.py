"""The decision formulas, shared by the live program (one person) and the tuner (all crops at once).

Every function accepts single numbers or numpy arrays. Settings are passed in as arguments, because the tuner tries
candidate values that are not the ones in use. Change a rule here and both follow. Gathering the inputs (averaging
readings over time, picking the face) stays with the caller.
"""
import numpy as np


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def logit(p):
    p = np.clip(p, 1e-3, 1.0 - 1e-3)
    return np.log(p / (1.0 - p))


def ramp(x, lo, hi, min_span=1e-6):
    """0 at or below lo, 1 at or above hi, a straight line between."""
    return np.clip((x - lo) / np.maximum(min_span, hi - lo), 0.0, 1.0)


def visibility(box_long_side, face_h, bust, full):
    """Share of a body in view (0 bust .. 1 full), from how many face heights fit in the person's box."""
    return ramp(box_long_side / np.maximum(1.0, face_h), bust, full, 0.1)


def gear_probability(female_logit, male_logit, gear_logit, bias):
    """p(helmet / mask / combat gear): the gear prompts against the better of woman / man."""
    return sig(gear_logit - np.logaddexp(female_logit, male_logit) + bias)


def face_weight(weight, drawn_cut, drawn_amount):
    """Drawn faces: the face model counts for less."""
    return weight * (1.0 - np.minimum(drawn_cut, 0.99) * drawn_amount)


def body_factor(vis, min_w):
    """The less of a body is in view, the less its reading says (never below min_w)."""
    return min_w + (1.0 - min_w) * vis


def gate_factor(presence, gate_min, lo, hi):
    """1.0 for something that looks like a person, down to gate_min for something that doesn't."""
    return gate_min + (1.0 - gate_min) * ramp(presence, lo, hi)


VETO_P = 0.001                  # what a box that isn't a person scores: far below any blur threshold


def shrink_to_threshold(z, factor, threshold):
    """Weaken evidence toward "can't tell". That point is the blur threshold, not p = 0.5: shrinking to 0.5 made
    every gated-out box (text, UI) blur whenever BLUR_THRESHOLD was tuned below 0.5."""
    t = logit(threshold)
    return np.where(factor < 1.0, t + (z - t) * factor, z)


def weighted_log_odds(evidence):
    """evidence: [(weight, p_female, use)]. Returns (weighted average in log-odds, whether there was any)."""
    num = den = 0.0
    for weight, p, use in evidence:
        num = num + np.where(use, weight * logit(p), 0.0)
        den = den + np.where(use, weight, 0.0)
    has = den > 0
    return np.where(has, num / np.where(has, den, 1.0), 0.0), has


def margin(p, threshold):
    """How far, in log-odds, p is above (+) or below (-) the blur threshold."""
    return logit(p) - logit(threshold)


def decide(zz, band, otherwise):
    """Blur, clear, or `otherwise` when the margin is inside the uncertain band."""
    return np.where(zz >= band, True, np.where(zz <= -band, False, otherwise))
