"""Per-person state and tracking."""
import cv2
import numpy as np

from screenblur import settings as cfg
from screenblur.clock import time
from screenblur.core.geometry import iou


class StillGate:
    """True when the picture is (almost) the same as the last one that was processed."""

    def __init__(self, diff, max_s):
        self.diff, self.max_s, self.prev, self.t = diff, max_s, None, 0.0

    def skip(self, frame):
        now = time.monotonic()
        thumb = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
        if (self.prev is not None and now - self.t < self.max_s
                and float(np.abs(thumb - self.prev).mean()) < self.diff):
            return True
        self.prev, self.t = thumb, now
        return False


class Track:
    def __init__(self, box):
        self.box = box
        self.miss = 0
        self.born = time.monotonic()
        self.last_seen = self.born        # used by scan-found (face-only) tracks
        self.last_hit = self.born         # last time a detector box matched this track
        self.weak = False                 # matched by a weak detection in the last loop
        self.vis = None                   # share of a body in view (0 bust .. 1 full), from the face size; None = unknown
        self.geom = None                  # (face top, face height) in the box, to place the body sections
        self.sec = {}                     # section index -> (readings, share of the band inside the box)
        self.sig_sec = None               # whether the last body check read sections (the skip rule needs it)
        self.pres_readings = ()           # CLIP's p(this is a person) readings (PERSON_GATE_MIN)
        self.person_readings = ()         # learned p(this is a person) readings (PERSON_VETO)
        self.part_readings = ()           # CLIP's p(only a hand / arm / foot) readings (PART_VETO)
        self.first_claimed = False        # timing: a worker has picked this person up
        self.timed_blur = False           # timing: the time to the first blur was recorded
        self.hits = 0                     # detector loops that found this person
        self.extra = False                # born from an anime box that YOLO didn't have
        self.body_sig = self.face_sig = self.sig_mem = None   # thumbnails of the last crops read (skip identical ones)
        self.last_recover = 0.0
        self.pin = 0.0                    # log-odds from a hotkey flag on THIS person; never recomputed
        self.readings = ()                # recent face p(female), newest last (tuple: atomic swap)
        self.pending = ()                 # face readings that disagree with the current average
        self.body_readings = ()           # recent body p(female)
        self.style_readings = ()          # recent p(drawn) from the style router
        self.last_check = 0.0             # 0 = due immediately
        self.last_body_check = 0.0
        self.busy = False                 # claimed by a worker
        self.decision = None              # last blur decision (for hysteresis)
        self.learned = 0.0                # log-odds push from the feedback memory (+ = blur)
        self.face_box = None              # scan-found faces: the face on its own (box = body estimate)
        self.ext_readings = ()            # scan-found faces: body model readings of the body estimate
        self.ext_on = False               # scan-found faces: blur currently extended over the body
        self.ext_n = 0                    # scan-found faces: how many memory/body checks have run
        self.under_box = None             # scan-found faces: the area below the face (checked for a body)
        self.ext_thr = cfg.SCAN_BODY_MIN_P    # scan-found faces: threshold that matches the readings above

    def shift(self, dx, dy):
        x, y, w, h = self.box
        self.box = (x + dx, y + dy, w, h)
        if self.face_box is not None:
            fx, fy, fw_, fh_ = self.face_box
            self.face_box = (fx + dx, fy + dy, fw_, fh_)
        if self.under_box is not None:
            ux, uy, uw, uh = self.under_box
            self.under_box = (ux + dx, uy + dy, uw, uh)

    def add_reading(self, p):
        r = self.readings
        if len(r) >= cfg.VOTES_NEEDED:
            mean = sum(r) / len(r)
            if abs(p - mean) > cfg.CONFLICT_DELTA:
                pend = self.pending + (p,)
                if len(pend) >= cfg.CONFLICT_COUNT:       # repeated disagreement: old label was wrong
                    self.readings, self.pending = pend, ()
                else:                                  # one odd reading is not enough to flip
                    self.pending = pend
                return
        self.pending = ()
        self.readings = (r + (p,))[-cfg.WINDOW:]

    def add_body_reading(self, p):
        self.body_readings = (self.body_readings + (p,))[-cfg.WINDOW:]

    def add_section_reading(self, k, p, cov):
        old = self.sec.get(k, ((), 0.0))[0]
        # a new dict, not an in-place insert: other threads may be looping over the old one
        self.sec = {**self.sec, k: ((old + (p,))[-cfg.WINDOW:], cov)}

    def add_pres_reading(self, p):
        self.pres_readings = (self.pres_readings + (p,))[-cfg.WINDOW:]

    def add_part_reading(self, p):
        self.part_readings = (self.part_readings + (p,))[-cfg.WINDOW:]

    def add_person_reading(self, p):
        self.person_readings = (self.person_readings + (p,))[-cfg.WINDOW:]

    def add_style_reading(self, p):
        self.style_readings = (self.style_readings + (p,))[-cfg.WINDOW:]


def inherit(new, grave, now):
    """A new track on the spot of a recently dead one is (almost always) the same person: take over what
    was learned about them, so a detector blink doesn't throw away the readings and the flag."""
    grave[:] = [(ts, g) for ts, g in grave if now - ts <= cfg.GRAVE_S]
    best = max(grave, key=lambda e: iou(e[1].box, new.box), default=None)
    if best is None or iou(best[1].box, new.box) < 0.25:
        return
    g = best[1]
    grave.remove(best)
    new.readings, new.pending, new.body_readings = g.readings, g.pending, g.body_readings
    new.style_readings, new.decision, new.learned, new.pin = g.style_readings, g.decision, g.learned, g.pin
    new.last_check, new.last_body_check = g.last_check, g.last_body_check
    new.hits, new.vis, new.pres_readings = g.hits, g.vis, g.pres_readings
    new.geom, new.sec = g.geom, dict(g.sec)
    new.person_readings, new.part_readings = g.person_readings, g.part_readings
    new.first_claimed = new.timed_blur = True        # the same person: not a new one for the timing


def update_tracks(tracks, boxes, weak=(), grave=None, extra=()):
    now = time.monotonic()
    pairs = sorted(((iou(t.box, b), ti, bi)
                    for ti, t in enumerate(tracks) for bi, b in enumerate(boxes)),
                   reverse=True)
    used_t, used_b = set(), set()
    for score, ti, bi in pairs:
        if score < 0.3:
            break
        if ti in used_t or bi in used_b:
            continue
        tracks[ti].box, tracks[ti].miss, tracks[ti].last_hit = boxes[bi], 0, now
        tracks[ti].hits += 1
        tracks[ti].weak = boxes[bi] in weak
        used_t.add(ti)
        used_b.add(bi)
    for ti, t in enumerate(tracks):
        if ti not in used_t:
            t.miss += 1
    alive = []
    for t in tracks:
        if t.miss <= cfg.HOLD or now - t.last_hit <= (cfg.HOLD_ESTABLISHED_S if t.hits >= 8 else cfg.HOLD_S):
            alive.append(t)
        elif grave is not None:
            grave.append((now, t))
    tracks[:] = alive
    for bi, b in enumerate(boxes):
        if bi not in used_b and b not in weak:         # a weak box may keep a person, never create one
            t = Track(b)
            t.extra = b in extra
            if grave is not None:
                inherit(t, grave, now)
            tracks.append(t)
