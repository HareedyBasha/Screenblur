"""Diagnostics for the person detector: how much does each input size cost, and what does it find?

Phase 1 (needs the plain 'onnxruntime' package, because ultralytics' export check asks for it):
    pip install onnxruntime
    python -m screenblur bench-detector --export
    pip uninstall -y onnxruntime onnxruntime-directml
    pip install onnxruntime-directml

Phase 2:
    python -m screenblur bench-detector --bench --image shot.png --loop-ms 20

shot.png: a screenshot of the scene that gives you trouble (Win+Shift+S, save it). Use the
window you scan, at the size it really has, so preprocessing costs and people sizes are real.
--loop-ms: the 'detector loop' number the main script prints today (about 20 for you). It lets
the report estimate what the whole loop would cost at each size, not just the model.

Exports go to bench_models/ (your live yolov8n.onnx is never touched). Annotated pictures go to
bench_out/, one per model, so you can compare what each size finds.
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np

from screenblur import paths
from screenblur.install import yolo
from screenblur.models import person, sessions

MODELS_DIR = paths.SIZES
OUT_DIR = paths.BENCH_OUT
LIVE_MODEL = paths.PERSON_MODEL
CONF = 0.30                                 # threshold of the annotated pictures and counts
DEFAULT_SIZES = ["288x512", "384x672", "480x864", "576x1024", "736x1312", "896x1600"]


def parse_size(text):
    h, w = (int(v) for v in text.lower().split("x"))
    if h % 32 or w % 32:
        sys.exit(f"size {text}: both numbers must be multiples of 32")
    return h, w


# ---- phase 1: export -------------------------------------------------------------
def export(models, sizes):
    for name in models:
        for size in sizes:
            if os.path.exists(yolo.export_path(name, size)):
                print(f"skip {name}_{size[0]}x{size[1]}.onnx (exists)")
                continue
            yolo.export(name, size)
    print("done. Now restore onnxruntime-directml (python -m screenblur setup) and run: "
          "python -m screenblur bench-detector --bench")


# ---- phase 2: benchmark (mirrors detect() in the live program) ---------------
def make_session(path, device, threads, gpu_id=0):
    """The live program's session, or None when the device isn't available."""
    try:
        sess = sessions.make_session(path, device, threads, gpu_id)
    except Exception as e:                  # e.g. an adapter index that doesn't exist
        print(f"  could not create the session ({str(e).splitlines()[0][:100]})")
        return None
    if device == "gpu" and sess.get_providers()[0] != "DmlExecutionProvider":
        return None
    return sess


def bench_one(sess, img, runs):
    mh, mw = sess.get_inputs()[0].shape[2:4]
    name = sess.get_inputs()[0].name
    pre, inf, post, out, r = [], [], [], None, 1.0
    for i in range(runs + 8):               # the first 8 runs are warm-up
        t0 = time.perf_counter()
        blob, r = person.preprocess(img, mh, mw)
        t1 = time.perf_counter()
        out = sess.run(None, {name: blob})[0][0].T
        t2 = time.perf_counter()
        person.decode(out, r, CONF)
        t3 = time.perf_counter()
        if i >= 8:
            pre.append(t1 - t0)
            inf.append(t2 - t1)
            post.append(t3 - t2)
    total = np.array(pre) + np.array(inf) + np.array(post)
    return {"pre": np.mean(pre) * 1e3, "inf": np.mean(inf) * 1e3, "post": np.mean(post) * 1e3,
            "total": float(np.mean(total) * 1e3), "p95": float(np.percentile(total, 95) * 1e3),
            "n20": len(person.decode(out, r, 0.20)), "n30": len(person.decode(out, r, 0.30)),
            "n50": len(person.decode(out, r, 0.50)), "boxes": person.decode(out, r, CONF), "shape": (mh, mw)}


def load_image(path, screen):
    import cv2
    if path:
        bgr = cv2.imread(path)
        if bgr is None:
            sys.exit(f"could not read {path}")
        print(f"image: {path} ({bgr.shape[1]}x{bgr.shape[0]})")
        return bgr
    w, h = screen
    print(f"no --image given: using noise at {w}x{h}. Timings are valid, detection counts are not.")
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


def annotate(bgr, boxes, label, path):
    import cv2
    pic = bgr.copy()
    for (x, y, w, h), s in boxes:
        cv2.rectangle(pic, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(pic, f"{s:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(pic, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", pic)
    if ok:
        with open(path, "wb") as f:
            f.write(buf.tobytes())


def bench(args):
    import cv2
    files = sorted(glob.glob(os.path.join(MODELS_DIR, "*.onnx")))
    if os.path.exists(LIVE_MODEL):
        files.append(LIVE_MODEL)
    if not files:
        sys.exit("no models found: run  python -m screenblur bench-detector --export  first")
    bgr = load_image(args.image, parse_size_wh(args.screen))
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])                  # the main script feeds RGB
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []                                                  # (label, device, stats)
    for path in files:
        label = os.path.splitext(os.path.basename(path))[0]
        if path == LIVE_MODEL:
            label = "live:" + paths.PERSON_NET
        saved = False
        runs = [(d, g) for d in args.devices for g in (args.gpu_ids if d == "gpu" else [0])]
        for device, gid in runs:
            if device == "gpu" and len(args.gpu_ids) > 1:
                device = f"gpu{gid}"                                  # label each adapter separately
            sess = make_session(path, "gpu" if device.startswith("gpu") else "cpu", args.threads, gid)
            if sess is None:
                print(f"{label}: {device} not available, skipping "
                      f"(see the README's GPU check)")
                continue
            st = bench_one(sess, rgb, args.runs)
            results.append((label, device, st))
            print(f"  done {label} on {device}: {st['total']:.1f} ms")
            if not saved:
                safe = re.sub(r"[^A-Za-z0-9_.-]", "_", label)
                annotate(bgr, st["boxes"], f"{label}  conf>{CONF}  people={len(st['boxes'])}",
                         os.path.join(OUT_DIR, safe + ".jpg"))
                saved = True
    report(results, args)


def parse_size_wh(text):
    w, h = (int(v) for v in text.lower().split("x"))
    return w, h


def report(results, args):
    results.sort(key=lambda r: (r[1], r[2]["shape"][0] * r[2]["shape"][1]))
    base = {}                                                     # device -> time at 384x672
    for label, device, st in results:
        if st["shape"] == (384, 672):
            base[device] = st["total"]
    print()
    print(f"{'model':<22}{'input':<11}{'dev':<6}{'pre':>6}{'infer':>7}{'post':>6}{'total':>7}"
          f"{'p95':>7}  {'people @.20/.30/.50':<21}{'est. loop':>10}")
    for label, device, st in results:
        h, w = st["shape"]
        est = ""
        if args.loop_ms and device in base:
            est_ms = args.loop_ms - base[device] + st["total"]
            est = f"{est_ms:.0f} ms" + (" ok" if est_ms <= args.budget_ms else " SLOW")
        print(f"{label:<22}{f'{h}x{w}':<11}{device:<6}{st['pre']:>6.1f}{st['inf']:>7.1f}"
              f"{st['post']:>6.1f}{st['total']:>7.1f}{st['p95']:>7.1f}  "
              f"{st['n20']}/{st['n30']}/{st['n50']:<14}{est:>10}")
    print()
    print(f"Budget: {args.budget_ms:.0f} ms per loop (capture runs at 30 fps = 33 ms per frame).")
    if not args.loop_ms:
        print("Tip: add --loop-ms 20 (your current 'detector loop' number) to estimate the whole loop.")
    print(f"Annotated pictures: {OUT_DIR}")
    print("Read it like this: where the people count stops rising as the size grows, more "
          "resolution is wasted. Open the pictures to check the extra boxes are real people.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--export", action="store_true", help="phase 1: export the sizes")
    ap.add_argument("--bench", action="store_true", help="phase 2: time and compare")
    ap.add_argument("--models", nargs="+", default=[paths.PERSON_NET], help="export: e.g. yolov8n yolov8s")
    ap.add_argument("--sizes", nargs="+", default=DEFAULT_SIZES, help="export: HxW, multiples of 32")
    ap.add_argument("--image", help="bench: screenshot of the problem scene")
    ap.add_argument("--screen", default="2560x1440", help="bench: noise size when no --image")
    ap.add_argument("--devices", nargs="+", default=["gpu", "cpu"], choices=["gpu", "cpu"])
    ap.add_argument("--threads", type=int, default=6, help="bench: CPU threads (PERSON_THREADS)")
    ap.add_argument("--gpu-ids", type=int, nargs="+", default=[0],
                    help="bench: DirectML adapter indexes to test, e.g. 0 1 (GPU_ID in the main script)")
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--loop-ms", type=float, help="bench: your current 'detector loop' ms")
    ap.add_argument("--budget-ms", type=float, default=30.0)
    args = ap.parse_args()
    if args.export:
        export(args.models, [parse_size(s) for s in args.sizes])
    elif args.bench:
        bench(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
