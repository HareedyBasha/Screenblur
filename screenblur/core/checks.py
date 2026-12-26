"""One face / body check of one tracked person."""
import cv2
import numpy as np

from screenblur import settings as cfg
from screenblur.core.fusion import style_amount
from screenblur.core.sections import SECTION_KEYS, pick_face, pick_geom_face, section_geometry, section_weight


def check_person(stage, frame, track):
    """Look for a face in the head region of one person and record a reading if found."""
    fh, fw = frame.shape[:2]
    x, y, w, h = track.box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + int(h * cfg.HEAD_FRACTION))
    if x1 - x0 < cfg.MIN_FACE_PX or y1 - y0 < cfg.MIN_FACE_PX:
        return
    crop = np.ascontiguousarray(frame[y0:y1, x0:x1][:, :, ::-1])      # RGB -> BGR
    sig = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA).astype(np.int16)
    if track.face_sig is not None and float(np.abs(sig - track.face_sig).mean()) < cfg.BODY_SKIP_DIFF:
        return                                         # the same head as last time: the same answer
    track.face_sig = sig
    faces = stage.faces_all(crop, min(cfg.FACE_CONF, cfg.SECTION_FACE_CONF))
    g = pick_geom_face(faces)
    if g is not None:
        track.geom = g
    f = pick_face(faces, w, h)
    if f is not None:
        track.add_reading(f[0])
        track.vis = f[1] if track.vis is None else 0.6 * track.vis + 0.4 * f[1]     # share of a body in view


def body_crop(frame, box):
    """The picture the body model sees for one person's box, or None if it is too small."""
    fh, fw = frame.shape[:2]
    x, y, w, h = box
    px, py = int(w * 0.05), int(h * 0.03)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(fw, x + w + px), min(fh, y + h + py)
    if y1 - y0 < cfg.BODY_MIN_PX or x1 - x0 < cfg.BODY_MIN_PX // 2:
        return None
    return np.ascontiguousarray(frame[y0:y1, x0:x1])


def check_body(body, frame, track):
    """Run the body model on one person's box and record a body reading."""
    crop = body_crop(frame, track.box)
    if crop is None:
        return
    sig = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA).astype(np.int16)
    mem = getattr(body, "memory", None)                    # replaced (not edited) at every flag and undo
    want_sec = (track.geom is not None and hasattr(body, "read")
                and any(section_weight(k) > 0 for k in range(len(SECTION_KEYS))))
    if (track.body_sig is not None and track.sig_mem is mem and len(track.body_readings) >= cfg.VOTES_NEEDED
            and track.sig_sec == want_sec and float(np.abs(sig - track.body_sig).mean()) < cfg.BODY_SKIP_DIFF):
        return                                             # same picture, same flags: nothing new to learn
    track.body_sig, track.sig_mem, track.sig_sec = sig, mem, want_sec
    if hasattr(body, "read"):                              # CLIP: also consults the feedback memory
        emb = body.embed(crop)
        p, track.learned = body.score(emb), body.learned_bias(emb)
        sp = body.style_p(emb)                             # same embedding: the style costs nothing extra
        if sp is not None:
            track.add_style_reading(sp)
        if getattr(body, "has_presence", False):
            track.add_pres_reading(body.presence(emb))     # 'is this a person at all', also free
        if getattr(body, "person_head", None) is not None and cfg.PERSON_VETO > 0:
            track.add_person_reading(body.person_p(emb))   # the same question, learned from your labels
        if getattr(body, "part", None) is not None and cfg.PART_VETO > 0:
            pp = float(body.part_p(emb))
            track.add_part_reading(pp)
            if body.part_debug:
                print(f"clip body part: p(only a part) = {pp:.3f}, box {crop.shape[1]}x{crop.shape[0]}")
                body.part_debug -= 1
        if want_sec:                                       # one more CLIP pass per section in use
            fh_, fw_ = frame.shape[:2]
            x, y, w, h = track.box
            top, bot, left, right = max(0, int(y)), min(fh_, int(y + h)), max(0, int(x)), min(fw_, int(x + w))
            for k, r0, r1, cov in section_geometry(track.geom[0], track.geom[1], bot - top):
                if section_weight(k) <= 0:
                    continue
                sub = frame[top + r0:top + r1, left:right]
                if sub.shape[0] >= 12 and sub.shape[1] >= 12:
                    track.add_section_reading(k, body.score(body.embed(np.ascontiguousarray(sub), views=1), whole=False), cov)
    else:
        p = body.p_female(crop)
    track.add_body_reading(p)


def check_ext_body(body, frame, track):
    """Scan-found face, checked on a worker thread:
    1. the feedback memory and the gear question are asked about the head (the same crop a flag is saved
       from), so flags and 'helmet / mask' looks reach faces the person detector never boxed;
    2. if the face reads likely female, the area under it is checked for a body (see scan_blur_box).
    Everything is stored apart from the face evidence, so it can extend the blur or hold it back."""
    track.ext_n += 1
    if track.face_box is not None and hasattr(body, "learned_bias"):
        head = body_crop(frame, track.face_box)
        if head is not None:
            emb = body.embed(head)
            gp = body.gear_p(emb) if hasattr(body, "gear_p") else 0.0
            lb = body.learned_bias(emb)
            track.learned = lb if lb != 0.0 else -cfg.FEEDBACK_STRENGTH * gp   # a flag beats the gear guess
            sp = body.style_p(emb) if hasattr(body, "style_p") else None
            if sp is not None:
                track.add_style_reading(sp)
                if cfg.STYLE_HEAD_READING and style_amount(track) > 0:
                    # a drawn face: the face model is unreliable, so CLIP's reading of the head counts too
                    track.add_body_reading(body.score(emb))
                else:
                    track.body_readings = ()          # scan-found faces have no other body readings
    if not cfg.SCAN_BODY_ESTIMATE:
        return
    ev = track.body_readings if (track.body_readings and style_amount(track) > 0) else track.readings
    if ev and sum(ev) / len(ev) < 0.4 and track.learned <= 0:
        return                                    # reads male: nothing to extend
    if getattr(body, "has_presence", False) and track.under_box is not None:
        crop = body_crop(frame, track.under_box)
        if crop is None:
            return
        p = body.presence(body.embed(crop, views=1))
        thr = cfg.SCAN_BODY_PRESENT_P
    else:
        crop = body_crop(frame, track.box)
        if crop is None:
            return
        p = body.read(crop)[0] if hasattr(body, "read") else body.p_female(crop)
        thr = cfg.SCAN_BODY_MIN_P
    track.ext_thr = thr
    track.ext_readings = (track.ext_readings + (p,))[-cfg.WINDOW:]
