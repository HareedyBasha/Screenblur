"""Does the face model get worse than CLIP as faces get smaller? A report only: nothing is changed or tuned.

    python -m screenblur.tuning.face_size
    python -m screenblur.tuning.face_size --dir D:\\some\\dataset

Uses your labeled crops (W = female, M = not; N and U are left out) and your current settings. Only crops where
BOTH the face model and CLIP's whole-body reading exist are compared, so both are judged on the same pictures.

  ranks right   how often a W gets a higher female score than an M from the same row (100% perfect, 50% coin
                flip). It doesn't depend on a threshold, so it is the fairest number to compare face and body.
  missed W      females the source alone would leave unblurred at 0.5
  blurred M     others the source alone would blur at 0.5
"""
import argparse

import numpy as np

from screenblur import paths
from screenblur import settings as cfg
from screenblur.tuning import tune

BUCKETS = [(0, 32), (32, 48), (48, 80), (80, 100000)]      # face width in pixels
FEW = 20                                                   # fewer W or M than this: don't trust the row


def ranks_right(scores, female):
    w, m = scores[female], scores[~female]
    if not len(w) or not len(m):
        return float("nan")
    diff = w[:, None] - m[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def describe(p, female):
    missed = (p[female] < 0.5).mean() if female.any() else float("nan")
    false = (p[~female] >= 0.5).mean() if (~female).any() else float("nan")
    pct = lambda v: "   -" if np.isnan(v) else f"{v:4.0%}"
    return f"{pct(ranks_right(p, female))}        {pct(missed)}      {pct(false)}"


def main():
    ap = argparse.ArgumentParser(description="Compare the face model and CLIP by face size.")
    ap.add_argument("--dir", default=paths.DATASET)
    args = ap.parse_args()

    data, body = tune.build_data(args.dir)
    P = {name: getattr(cfg, name) for name in dir(cfg) if name.isupper()}
    face_p, body_p, _ = tune.Evaluator(data, tune.fixed_settings()).readings(P)

    # width of the face that was read: the largest one that passes, as Evaluator.readings picks it
    head_ok = (data.hw >= cfg.MIN_FACE_PX) & (data.hh >= cfg.MIN_FACE_PX)
    ok = (data.fdet >= cfg.FACE_CONF) & (data.fw >= cfg.MIN_FACE_PX) & head_ok[:, None]
    width = np.where(ok, data.fw, 0.0)[np.arange(data.n), np.where(ok, data.fw * data.fh, -1.0).argmax(1)]

    person = data.lab != 2                                  # 0 = W, 1 = M, 2 = not a person
    both = person & ~np.isnan(face_p) & ~np.isnan(body_p)
    print(f"\n{person.sum()} labeled people; {both.sum()} have both a face and a body reading "
          f"({(person & np.isnan(face_p)).sum()} have no usable face)")
    print(f"\n{'face width':<12}{'W':>5}{'M':>5}   {'source':<8}ranks right  missed W  blurred M")
    for lo, hi in BUCKETS:
        rows = both & (width >= lo) & (width < hi)
        female = data.lab[rows] == 0
        nw, nm = int(female.sum()), int((~female).sum())
        label = f"{max(lo, cfg.MIN_FACE_PX)}-{hi - 1} px" if hi < 100000 else f"{lo}+ px"
        note = "" if min(nw, nm) >= FEW else "   (too few to trust)"
        print(f"{label:<12}{nw:>5}{nm:>5}   {'face':<8}{describe(face_p[rows], female)}{note}")
        print(f"{'':<25}{'body':<8}{describe(body_p[rows], female)}")
    print("\nWeighting small faces less is worth trying only if 'face' falls clearly further than 'body' as the\n"
          "faces get smaller. If both fall together, or the face stays ahead, leave it.")


if __name__ == "__main__":
    main()
