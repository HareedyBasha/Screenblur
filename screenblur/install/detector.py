"""Choose the person detector. A newer one is only taken if it is not slower on this PC.

    python -m screenblur detector              which one is in use
    python -m screenblur detector yolo26n      export it at your size, time both, switch if it costs no more
    python -m screenblur detector yolov8n      go back to the original
"""
import argparse
import os
import re
import shutil
import sys

from screenblur import paths

ORIGINAL = "yolov8n"
SLOWER_OK = 1.05            # timing noise: up to 5 % counts as "not more expensive"


def time_both(old, new, runs=80):
    """Median milliseconds of one detection with each model on PERSON_DEVICE, runs interleaved."""
    import numpy as np                              # late: the export above may have reinstalled onnxruntime
    from screenblur import settings as cfg
    from screenblur.clock import time
    from screenblur.models import person, sessions
    loaded = [sessions.make_session(m, cfg.PERSON_DEVICE, cfg.PERSON_THREADS) for m in (old, new)]
    if cfg.PERSON_DEVICE == "gpu" and any(s.get_providers()[0] != "DmlExecutionProvider" for s in loaded):
        sys.exit("DirectML did not load, so GPU timings can't be compared: run  python -m screenblur setup  first. "
                 "Nothing changed.")
    frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    ms = [[], []]
    for i in range(runs + 8):                       # the first 8 rounds are warm-up
        for k, sess in enumerate(loaded):
            t0 = time.perf_counter()
            person.detect(sess, frame)
            if i >= 8:
                ms[k].append((time.perf_counter() - t0) * 1000)
    return float(np.median(ms[0])), float(np.median(ms[1])), cfg.PERSON_DEVICE


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", nargs="?", help="yolov8n (original), yolo11n, yolo26n; also s / m sizes")
    ap.add_argument("--force", action="store_true", help="switch even if it is slower here")
    args = ap.parse_args()
    if not args.name:
        print(f"person detector: {paths.PERSON_NET}  ({paths.PERSON_MODEL})")
        return
    name = args.name.lower()
    if not re.fullmatch(paths.DETECTOR_NAMES, name):
        sys.exit(f"{args.name}: expected a name like yolo26n, yolo11n or yolov8n")
    if name == paths.PERSON_NET:
        print(f"{name} is already in use")
        return
    from screenblur.install import modes, wizard, yolo
    if not os.path.exists(paths.PERSON_MODEL):
        sys.exit("no detector installed yet: run  python -m screenblur setup  first")
    size = wizard.current_size() or modes.default_size()[0]
    new = yolo.export_path(name, size)
    if not os.path.exists(new):
        ok = yolo.export(name, size)
        wizard.fix_onnxruntime(False)               # the export may have installed the CPU-only package
        if not ok:
            sys.exit(f"could not export {name}; nothing changed")
    if name != ORIGINAL:                            # going back is always allowed
        try:
            old_ms, new_ms, device = time_both(paths.PERSON_MODEL, new)
        except Exception as e:
            sys.exit(f"{name} does not run here ({str(e).splitlines()[0][:150]}); nothing changed")
        print(f"one detection on the {device} at {size[0]}x{size[1]}: {paths.PERSON_NET} {old_ms:.1f} ms, "
              f"{name} {new_ms:.1f} ms")
        if new_ms > old_ms * SLOWER_OK and not args.force:
            print(f"{name} is slower on this PC, so {paths.PERSON_NET} stays (--force to switch anyway)")
            return
    paths.ensure_dirs()
    kept = yolo.export_path(paths.PERSON_NET, size)          # so going back needs no new export
    if not os.path.exists(kept):
        os.makedirs(paths.SIZES, exist_ok=True)
        shutil.copy2(paths.PERSON_MODEL, kept)
    shutil.copy2(new, paths.person_model(name))
    with open(paths.DETECTOR_FILE, "w", encoding="utf-8") as f:
        f.write(name + "\n")
    print(f"now using {name}. Restart blur.py. Other mode sizes are exported when first used.")
    from screenblur import settings as cfg
    if cfg.MODEL != paths.PERSON_MODEL:
        print(f"note: your config sets MODEL = {cfg.MODEL}, which overrides this: remove that line to use {name}")
