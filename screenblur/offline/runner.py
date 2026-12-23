"""What replay and video analysis share: running a claimed check at once, on the virtual clock."""
from screenblur.core import checks


def run_check(kind, track, frame, face_stage, body_stage, clock):
    """Do one check from Pipeline.claim_work and release the track, as a live worker thread would."""
    try:
        if kind == "face":
            checks.check_person(face_stage, frame, track)
        elif kind == "ext":
            checks.check_ext_body(body_stage, frame, track)
        else:
            checks.check_body(body_stage, frame, track)
    finally:
        if kind == "face":
            track.last_check = clock.t
        else:
            track.last_body_check = clock.t
        track.busy = False
