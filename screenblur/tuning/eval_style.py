"""Measures what the style router changes, on your own labeled pictures. Nothing is blurred or captured.

Put crops of single people (tight, like the pictures the flag hotkeys save in feedback/) here:

    eval/photo/female/   eval/photo/male/     real photos and realistic game characters
    eval/anime/female/   eval/anime/male/     anime, cartoon and other drawn characters

(.jpg / .jpeg / .png). Any other folder name under eval/ works too; it is reported as its own group and
its name is only used in the report. A few dozen per folder is enough to see a trend, more is better.

    python -m screenblur eval-style                 (or: python -m screenblur eval-style --dir D:\\some\\folder)

For each picture it does what blur.py does: the face model on the head area, CLIP on the whole picture, then
the same fusion, once with STYLE_ROUTER off (the old behaviour) and once on. Per group it prints:
  - how many pictures were judged "drawn" by the router (the photo group should be ~0, anime high)
  - misses (females not blurred) and false blurs (males blurred), router off vs on
  - for each group, how many pictures changed decision.
The point is the photo line: if 'changed' there is 0 or tiny, the router costs real-photo detection nothing.
Needs the same files as blur.py (clip_image.onnx, clip_prompts.npz with the style prompts, insightface).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works for paths with characters outside the Windows code page (OpenCV's own can't)."""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


from screenblur import paths
from screenblur import settings as cfg
from screenblur.core import fusion as fusion_mod
from screenblur.core import track as track_mod
from screenblur.models import clip as clip_mod
from screenblur.models import face as face_mod



def decide(track, router):
    cfg.STYLE_ROUTER = router
    p = fusion_mod.fused_p(track)
    if p is None:
        return cfg.BLUR_UNKNOWN, None
    return p >= cfg.BLUR_THRESHOLD, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=paths.EVAL)
    args = ap.parse_args()
    if not os.path.isdir(args.dir):
        sys.exit(f"no folder {args.dir}: see the top of this file for the layout")

    clip = clip_mod.make_body_stage()
    if not isinstance(clip, clip_mod.ClipStage):
        sys.exit("needs the CLIP body stage (python -m screenblur build-clip)")
    if clip.style is None:
        sys.exit("no style prompts: run python -m screenblur build-clip first")
    face = face_mod.FaceStage("cpu", 3)
    cfg.DEBUG_RAW = False
    clip.debug_left = clip.style_debug = 0

    rows = {}                       # group -> label -> list of (off, on, p_off, p_on, style)
    n_total, t0 = 0, time.time()
    for group in sorted(os.listdir(args.dir)):
        for label in ("female", "male"):
            folder = os.path.join(args.dir, group, label)
            if not os.path.isdir(folder):
                continue
            for f in sorted(os.listdir(folder)):
                if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img = imread_u(os.path.join(folder, f))
                if img is None:
                    continue
                rgb = np.ascontiguousarray(img[:, :, ::-1])
                h, w = rgb.shape[:2]
                t = track_mod.Track((0, 0, w, h))
                head = np.ascontiguousarray(img[:max(1, int(h * cfg.HEAD_FRACTION))])
                p_face = face.best_reading(head)
                if p_face is None:
                    p_face = face.best_reading(img)             # close-up: the whole picture is the face
                if p_face is not None:
                    t.add_reading(p_face)
                emb = clip.embed(rgb)
                t.add_body_reading(clip.score(emb))
                sp = clip.style_p(emb)
                cfg.STYLE_ROUTER = True
                t.add_style_reading(sp)
                t.add_style_reading(sp)                         # blur.py needs two readings to trust it
                off, p_off = decide(t, False)
                on, p_on = decide(t, True)
                cfg.STYLE_ROUTER = True
                rows.setdefault(group, {}).setdefault(label, []).append((off, on, p_off, p_on, sp, p_face is not None))
                n_total += 1
    if not n_total:
        sys.exit("no pictures found")

    print(f"\n{n_total} pictures in {time.time() - t0:.0f} s. BLUR_THRESHOLD = {cfg.BLUR_THRESHOLD}, "
          f"STYLE_MIN_P = {cfg.STYLE_MIN_P}, STYLE_FULL_P = {cfg.STYLE_FULL_P}, "
          f"STYLE_FACE_CUT = {cfg.STYLE_FACE_CUT}\n")
    for group, labels in rows.items():
        allr = [r for v in labels.values() for r in v]
        drawn = sum(r[4] >= cfg.STYLE_MIN_P for r in allr)
        faces = sum(r[5] for r in allr)
        print(f"== {group}: {len(allr)} pictures | judged drawn: {drawn} ({100 * drawn // len(allr)}%) | "
              f"face found: {faces}")
        for label in ("female", "male"):
            v = labels.get(label)
            if not v:
                continue
            n = len(v)
            blur_off = sum(r[0] for r in v)
            blur_on = sum(r[1] for r in v)
            changed = sum(r[0] != r[1] for r in v)
            if label == "female":
                print(f"   female ({n}): missed  router off {n - blur_off:>3} ({100 * (n - blur_off) // n}%)"
                      f"  ->  on {n - blur_on:>3} ({100 * (n - blur_on) // n}%)   changed decision: {changed}")
            else:
                print(f"   male   ({n}): blurred router off {blur_off:>3} ({100 * blur_off // n}%)"
                      f"  ->  on {blur_on:>3} ({100 * blur_on // n}%)   changed decision: {changed}")
        print()
    print("Reading it: in the photo group 'changed decision' should be ~0. In the drawn group, misses and false\n"
          "blurs should go down. If real photos change, raise STYLE_MIN_P; if drawn pictures aren't judged drawn,\n"
          "lower it (the 'clip style' lines the program prints at start show typical values).")


if __name__ == "__main__":
    main()
