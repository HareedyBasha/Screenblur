"""Times the CLIP body-stage model on the CPU and on the GPU, and what moving it to the GPU would cost and free.

    python -m screenblur bench-clip
    python -m screenblur bench-clip --workers 2 --rate 5 --threads 3 --gpu-id 0
    python -m screenblur bench-clip --devices cpu          (only one device)

It runs clip_image.onnx the way blur.py does (same resizing and padding, same session options) and reports:
  - one reading at a time (ms): the latency of a single check
  - several readings at once from --workers threads sharing one model, as blur.py's workers do (on the GPU they
    take turns, because DirectML allows one thread in Run per session; --unlocked tries it without): the latency
    each one sees and the readings per second the model can sustain
  - whether the CPU and GPU give the same answer (cosine similarity of the embeddings; should be ~1.0)
  - what that means at --rate readings per second: the CPU cores moving CLIP to the GPU would free, and the share
    of the GPU's time it would take. A body check costs one reading, plus one more for every body section in use
    (BODY_W_* above 0) and for the extra CLIP_VIEWS, so multiply the rate accordingly.

Your pictures in benchmark_images\\ (if any) are cut into person-sized crops as test input; otherwise noise is
used. The timing doesn't depend on the content, the equality check is better with real pictures.
Needs the same files as blur.py (clip_image.onnx and clip_prompts.npz from export_clip.py) and onnxruntime-directml
for the GPU numbers. The real cost in a game also depends on what the game is doing to the GPU: test there too.
"""
import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np

from screenblur import paths
from screenblur import settings as cfg
from screenblur.models import sessions

IMAGE_MODEL = paths.CLIP_IMAGE_MODEL
PROMPTS = paths.CLIP_PROMPTS
BENCH_DIR = paths.BENCH_IMAGES
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
WARMUP = 8


def make_session(device, threads, gpu_id):
    """The live program's session. None when the device isn't available."""
    try:
        sess = sessions.make_session(IMAGE_MODEL, device, threads, gpu_id)
    except Exception as e:
        print(f"  could not create the {device} session ({str(e).splitlines()[0][:100]})")
        return None
    if device == "gpu" and sess.get_providers()[0] != "DmlExecutionProvider":
        print("  the GPU backend did not load (see the README's GPU check)")
        return None
    return sess


def preprocess(crop_rgb, size, mean, std, pad):
    """What ClipStage.embed_view does before the model: fit inside, pad, normalise."""
    h, w = crop_rgb.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(crop_rgb, (max(1, round(w * s)), max(1, round(h * s))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = pad
    y0, x0 = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    x = (canvas.astype(np.float32) / 255.0 - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def test_crops(n=6):
    """Person-sized crops (tall rectangles) from the benchmark pictures, or noise if there are none."""
    rng = np.random.default_rng(0)
    crops = []
    files = sorted(f for f in os.listdir(BENCH_DIR) if f.lower().endswith(IMAGE_EXT)) if os.path.isdir(BENCH_DIR) else []
    for f in files:
        img = cv2.imread(os.path.join(BENCH_DIR, f))
        if img is None:
            continue
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        h, w = rgb.shape[:2]
        for _ in range(max(1, n // max(1, len(files)))):
            ch = int(rng.uniform(0.25, 0.6) * h)
            cw = max(16, int(ch * rng.uniform(0.35, 0.6)))
            y, x = int(rng.integers(0, max(1, h - ch))), int(rng.integers(0, max(1, w - cw)))
            crops.append(np.ascontiguousarray(rgb[y:y + ch, x:x + cw]))
    if not crops:
        print("no pictures in benchmark_images\\: using noise as test input (timings are valid, the equality check is weak)")
        crops = [rng.integers(0, 255, (int(rng.uniform(200, 500)), int(rng.uniform(80, 250)), 3), dtype=np.uint8)
                 for _ in range(n)]
    return crops[:max(n, 1)]


def stats(values):
    a = np.array(values) * 1e3
    return float(a.mean()), float(np.percentile(a, 95))


def run_single(sess, blobs, runs):
    name = sess.get_inputs()[0].name
    inf = []
    for i in range(runs + WARMUP):
        blob = blobs[i % len(blobs)]
        t = time.perf_counter()
        sess.run(None, {name: blob})
        if i >= WARMUP:
            inf.append(time.perf_counter() - t)
    return stats(inf)


def run_concurrent(sess, blobs, workers, runs, lock=None):
    """`workers` threads share one session, each doing `runs` readings. Returns (mean ms, p95 ms, readings/s).
    With a lock the calls take turns, as blur.py does on the GPU (DirectML allows one thread in Run per session)."""
    name = sess.get_inputs()[0].name
    for i in range(WARMUP):
        sess.run(None, {name: blobs[i % len(blobs)]})
    lat, lock, barrier = [], threading.Lock(), threading.Barrier(workers)

    def work(k):
        mine = []
        barrier.wait()
        for i in range(runs):
            t = time.perf_counter()
            if lock is None:
                sess.run(None, {name: blobs[(i + k) % len(blobs)]})
            else:
                with lock:
                    sess.run(None, {name: blobs[(i + k) % len(blobs)]})
            mine.append(time.perf_counter() - t)
        with lock:
            lat.extend(mine)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    mean, p95 = stats(lat)
    return mean, p95, len(lat) / wall


def embed_all(sess, blobs):
    name = sess.get_inputs()[0].name
    out = []
    for b in blobs:
        e = np.asarray(sess.run(None, {name: b})[0][0], np.float32)
        out.append(e / (np.linalg.norm(e) + 1e-8))
    return out


def main():
    ap = argparse.ArgumentParser(description="Time the CLIP body-stage model on CPU and GPU.",
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--devices", nargs="+", default=["cpu", "gpu"], choices=["cpu", "gpu"])
    ap.add_argument("--threads", type=int, default=cfg.CLIP_THREADS,
                    help="CPU threads for the model (CLIP_THREADS, default from your config)")
    ap.add_argument("--workers", type=int, default=cfg.FACE_WORKERS,
                    help="readings in flight at once (FACE_WORKERS)")
    ap.add_argument("--gpu-id", type=int, default=cfg.GPU_ID, help="DirectML adapter (GPU_ID)")
    ap.add_argument("--rate", type=float, default=5.0,
                    help="CLIP readings per second to estimate the load for (default 5: a few people on screen)")
    ap.add_argument("--runs", type=int, default=40, help="readings per test (default 40)")
    ap.add_argument("--unlocked", action="store_true",
                    help="GPU: let the workers call the model at the same time (not what blur.py does; DirectML\n"
                         "may stall or crash this, which is the point of trying it)")
    args = ap.parse_args()
    for f in (IMAGE_MODEL, PROMPTS):
        if not os.path.exists(f):
            sys.exit(f"missing {f}: run python -m screenblur setup first")

    d = np.load(PROMPTS)
    mean, std, size = d["mean"].astype(np.float32), d["std"].astype(np.float32), int(d["size"])
    pad = (mean * 255).astype(np.uint8)
    crops = test_crops()
    t0 = time.perf_counter()
    blobs = [preprocess(c, size, mean, std, pad) for c in crops]
    pre_ms = (time.perf_counter() - t0) / len(crops) * 1e3
    print(f"CLIP input {size}x{size}, {len(crops)} test crops, CPU threads {args.threads}, workers {args.workers}, "
          f"GPU adapter {args.gpu_id}")
    print(f"resizing and normalising a crop (always on the CPU, in either case): {pre_ms:.1f} ms\n")

    res, embs = {}, {}
    for dev in args.devices:
        print(f"{dev.upper()}:")
        sess = make_session(dev, args.threads, args.gpu_id)
        if sess is None:
            continue
        s_mean, s_p95 = run_single(sess, blobs, args.runs)
        lock = threading.Lock() if (dev == "gpu" and not args.unlocked) else None
        c_mean, c_p95, per_s = run_concurrent(sess, blobs, max(1, args.workers),
                                              max(10, args.runs // max(1, args.workers)), lock)
        res[dev] = {"single": s_mean, "single_p95": s_p95, "conc": c_mean, "conc_p95": c_p95, "per_s": per_s}
        embs[dev] = embed_all(sess, blobs)
        print(f"  one at a time:        {s_mean:7.1f} ms   (p95 {s_p95:.1f})")
        print(f"  {args.workers} at once, shared:    {c_mean:7.1f} ms each (p95 {c_p95:.1f}), "
              f"{per_s:.1f} readings/s sustained")
        del sess

    print()
    if "cpu" in res and "gpu" in res:
        same = min(float(a @ b) for a, b in zip(embs["cpu"], embs["gpu"]))
        print(f"CPU and GPU agree: lowest cosine similarity over the crops {same:.4f} (should be about 1.0)"
              + ("" if same > 0.99 else "   <- WARNING: the GPU gives different readings; don't trust it"))
        c, g = res["cpu"], res["gpu"]
        print(f"GPU is {c['single'] / g['single']:.1f}x faster for one reading, and {g['per_s'] / c['per_s']:.1f}x "
              f"the throughput with {args.workers} workers.")
        r = args.rate
        cores = r * c["single"] / 1e3 * args.threads
        busy = r * g["single"] / 1e3 * 100
        print(f"\nAt {r:g} readings per second (each body section in use or extra view counts as another reading):")
        print(f"  on the CPU, CLIP takes about {cores:.1f} of your CPU cores ({args.threads} threads, "
              f"{c['single']:.1f} ms per reading)")
        print(f"  on the GPU, it takes about {busy:.1f}% of the GPU's time ({g['single']:.1f} ms per reading)")
        print("\nSo CLIP_DEVICE = \"gpu\" frees those CPU cores for the game and spends that GPU share. "
              "The GPU is the better place for it unless the game leaves no GPU time to spare; the\n"
              "'on the GPU' figure is measured on an idle GPU and will be higher while a game is running. "
              "Compare your FPS in the game with both settings.")
    elif res:
        print("Only one device was measured; run without --devices to compare.")
    else:
        sys.exit("no device could be measured")


if __name__ == "__main__":
    main()
