"""Pre-blur a video: run the blur pipeline on it offline and export a blurred copy.

    python -m screenblur video movie.mp4                          asks which mode (Enter = the one you used last)
    python -m screenblur video movie.mp4 --mode standard
    python -m screenblur video movie.mp4 -o D:\\out\\clean.mp4 --mode max
    python -m screenblur video movie.mp4 --limit 60               only the first 60 seconds, to try a mode and see its speed
    python -m screenblur video movie.mp4 --clear-track 7 --blur-track 12     fix mistakes after reading review.html (fast)

Live, the program has to decide in a tenth of a second, with one eye on your game's frame rate, and you can correct
it with F9 and the flag keys. Here nothing is live, so the work is split in two, and the first part can be as thorough
as you want to pay for.

1. ANALYSE (the slow part, needs the models). Every frame goes through the real pipeline (the same code as blur.py).
   The MODE says how much effort that gets. The returns diminish quickly: the biggest gains come from the cheap
   second pass below and from a decent detector, the last bit of the expensive modes is small.

     draft      FASTER than live. A smaller detector (0.45x your default size), slower re-checks, a cheaper face scan.
     balanced   Your live settings and your default detector size. About as fast as the live program; what it adds
                over live is the second pass (no decision delay, no flicker, gaps filled, bridged, boxes that cover
                movement), because nothing here is made on the fly.
     standard   YOLOv8s, a check every 0.25 s, every model on the GPU, anime detector and face scan on every
                tenth of a second. A good default.
     high       YOLOv8m at 1.5x your default size, a check every 0.15 s, CLIP reading each crop two ways, the face scan
                at 960 on every frame, no skipping of still frames.
     max        YOLOv8m at the video's own size (up to 1280x2304), a check every 0.1 s, CLIP reading each crop three
                ways, the anime detector at a large input and the face scan at 1280 on every frame, a second look
                for every person lost.

   Whatever the mode, your settings (config.json, e.g. from tune.py), your flags in feedback\\ and your tuned weights
   still apply. What it records for every person is their box and the evidence (the fused log-odds) in every frame,
   and it saves that next to the output as <output>_analysis\\ (analysis.json.gz plus a picture of each person).
   It prints where the time went, and remembers the speed of each mode on your PC for the menu.

2. DECIDE AND RENDER (fast, no models). With the whole video known, each person gets ONE consistent decision from all
   their evidence, instead of a guess made in the moment:
     - no waiting for a first reading: the blur starts on the person's first frame
     - the evidence is smoothed over time (and shifted by the lag of the reading window), so a decision follows what a
       person really is and doesn't flip on single frames; short flickers are removed
     - gaps are filled (the box is interpolated while the detector lost the person), a person who vanishes for a moment
       and comes back is bridged, and blur starts a few frames early and ends a few frames late
     - each box is the union over neighbouring frames, so it covers movement and detector jitter
     - one-or-two-frame detections that never looked like a woman are dropped
   The video is then written with the original audio (needs ffmpeg for that; without it you get a silent video).

Because you can't flag anything in an exported video, it also writes <output>_analysis\\review.html: one picture per
person, with the decision and how sure it was, the doubtful ones first. Look through it. To change a person, run the
same command again with --blur-track N or --clear-track N (several: 3,7,12). The analysis is reused, so that takes a
minute, not hours. The smoothing and box options below can be re-run the same way, and --reanalyze starts over.

Limits: a constant frame rate is assumed; the analysis is only saved when it finishes, so a crash loses it; a person
the detector never saw can't be blurred (try --detector yolov8x, or a larger --yolo size, to find more).
"""
import argparse
import gzip
import html
import json
import math
import os
import shutil
import subprocess
import sys
import time as real_time
import traceback

import cv2
import numpy as np

from screenblur import paths
from screenblur.core import combine
from screenblur.clock import VirtualClock
from screenblur.clock import use as use_clock
from screenblur.install import wizard, yolo
from screenblur.offline.runner import run_check

ANALYSIS_VERSION = 1
PARAM_NAMES = ["BLUR_THRESHOLD", "UNCERTAIN_Z", "UNCERTAIN_Z_FACE", "BLUR_UNKNOWN", "PAD", "BLUR_SHORT_SIDE", "WINDOW"]


def ceil32(v):
    return int(math.ceil(v / 32.0) * 32)


# ======================================================================================
# video helpers
# ======================================================================================
def probe(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    info = {"fps": cap.get(cv2.CAP_PROP_FPS) or 30.0, "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return info


def read_frames(path, limit_frames=None):
    cap = cv2.VideoCapture(path)
    i = 0
    while limit_frames is None or i < limit_frames:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1
    cap.release()


# ======================================================================================
# pass 1: analysis (needs blur.py and the models)
# ======================================================================================
def ensure_detector(name, size):
    """Path of an exported YOLOv8 person detector at this input size (exported on first use)."""
    path = yolo.export_path(name, size)
    if os.path.exists(path):
        return path
    ok = yolo.export(name, size, simplify=True)
    wizard.fix_onnxruntime(False)             # the export may have put the CPU-only onnxruntime back
    return path if ok else None


def usable_detector(path):
    """A YOLOv8 export has output [1, 84, N]: 4 box values and 80 class scores (class 0 = person), as blur.py expects."""
    try:
        import onnxruntime as ort
        shape = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).get_outputs()[0].shape
        return len(shape) == 3 and shape[1] == 84
    except Exception:
        return False


TIERS = {
    "draft": {
        "title": "Draft", "detector": "yolov8n", "scale": 0.45, "gap": None, "anime_long": 960,
        "about": "Faster than live: a smaller detector, slower re-checks, a cheaper face scan.",
        "settings": {"CLIP_VIEWS": 1, "RECHECK_STABLE_S": 2.5, "BODY_STABLE_S": 2.5, "SCAN_DET_SIZE": 480,
                     "SCAN_INTERVAL_S": 0.30, "ANIME_INTERVAL_S": 0.25, "ANIME_IDLE_INTERVAL_S": 0.70,
                     "STILL_DIFF": 2.5, "RECOVER_MAX": 2},
    },
    "balanced": {
        "title": "Balanced", "detector": "live", "scale": 1.0, "gap": None, "anime_long": None,
        "about": "Your live settings and default detector size, with the second pass on top.",
        "settings": {},
    },
    "standard": {
        "title": "Standard", "detector": "yolov8s", "scale": 1.0, "gap": 0.25, "anime_long": 1280,
        "about": "YOLOv8s, a check every 0.25 s, all models on the GPU. A good default.",
        "settings": {"PERSON_DEVICE": "gpu", "ANIME_DEVICE": "gpu", "CLIP_DEVICE": "gpu", "CLIP_VIEWS": 1,
                     "SCAN_DET_SIZE": 640, "SCAN_INTERVAL_S": 0.10, "ANIME_INTERVAL_S": 0.10,
                     "ANIME_IDLE_INTERVAL_S": 0.10, "RECOVER_MAX": 4},
    },
    "high": {
        "title": "High", "detector": "yolov8m", "scale": 1.5, "gap": 0.15, "anime_long": 1280,
        "about": "YOLOv8m at 1.5x your default size, a check every 0.15 s, CLIP two ways, no frame skipping.",
        "settings": {"PERSON_DEVICE": "gpu", "ANIME_DEVICE": "gpu", "CLIP_DEVICE": "gpu", "CLIP_VIEWS": 2,
                     "CLIP_VIEWS_MARGIN": 0.0, "SCAN_DET_SIZE": 960, "SCAN_INTERVAL_S": 0.0, "STILL_DIFF": 0.0,
                     "ANIME_INTERVAL_S": 0.0, "ANIME_IDLE_INTERVAL_S": 0.0, "RECOVER_MAX": 6},
    },
    "max": {
        "title": "Max", "detector": "yolov8m", "scale": "native", "gap": 0.10, "anime_long": 1920,
        "about": "YOLOv8m at the video's own size, a check every 0.1 s, CLIP three ways, everything on every frame.",
        "settings": {"PERSON_DEVICE": "gpu", "ANIME_DEVICE": "gpu", "CLIP_DEVICE": "gpu", "FACE_DEVICE": "cpu",
                     "CLIP_VIEWS": 3, "CLIP_VIEWS_MARGIN": 0.0, "SCAN_DET_SIZE": 1280, "SCAN_INTERVAL_S": 0.0,
                     "STILL_DIFF": 0.0, "ANIME_INTERVAL_S": 0.0, "ANIME_IDLE_INTERVAL_S": 0.0, "RECOVER_MAX": 10},
    },
}
ORDER = ["draft", "balanced", "standard", "high", "max"]
DEFAULT_MODE = "standard"
STATE_FILE = paths.VIDEO_STATE


def read_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def write_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE_FILE)


def choose_mode(state):
    last = state.get("last", DEFAULT_MODE)
    print("\nPre-blur: choose a mode (the analysis is the slow part; the returns diminish quickly)\n")
    for i, m in enumerate(ORDER, 1):
        fps = state.get("fps", {}).get(m)
        print(f"{i}. {TIERS[m]['title']:<9} {TIERS[m]['about']}")
        print(f"             {'last run on this PC: %.1f frames/s' % fps if fps else 'not run yet'}"
              + ("   <- last used" if m == last else ""))
    while True:
        try:
            text = input(f"\nNumber or name [{last}]: ").strip().lower() or last
        except EOFError:
            text = last
        if text.isdigit() and 1 <= int(text) <= len(ORDER):
            return ORDER[int(text) - 1]
        hits = [m for m in ORDER if m.startswith(text)]
        if len(hits) == 1:
            return hits[0]
        print("  not a mode, try again")


def analysis_plan(mode, args, info):
    """Everything the analysis will use, decided up front: (blur settings, detector name or 'live', detector size,
    the gap between checks the lag correction assumes). Also the fingerprint that tells whether a saved analysis fits."""
    t = TIERS[mode]
    s = dict(t["settings"])
    gap = args.read_interval if args.read_interval is not None else t["gap"]
    if gap is not None:                                 # this mode sets its own check schedule
        g = max(float(gap), 1e-3)                       # must stay above 0: the check loop would never end
        for k in ("RECHECK_UNKNOWN_S", "RECHECK_VOTING_S", "RECHECK_STABLE_S", "BODY_FAST_S", "BODY_STABLE_S"):
            s[k] = g
    if args.scan_size:
        s["SCAN_DET_SIZE"] = int(args.scan_size)
    if t["anime_long"]:
        scale = min(1.0, t["anime_long"] / float(max(info["w"], info["h"])))
        s["ANIME_IMGSZ"] = (ceil32(info["w"] * scale), ceil32(info["h"] * scale))
    s["MOTION_COMP"] = bool(args.motion_comp)           # a video is detected on every frame: no need to follow scrolling
    s["MOTION_PREDICT"] = False
    s["DEBUG_FLIPS"] = s["DEBUG_RAW"] = s["TIMING"] = False
    from screenblur import paths
    # the modes name YOLOv8 sizes; follow the family chosen with `python -m screenblur detector`
    detector = args.detector or t["detector"].replace("yolov8", paths.PERSON_NET[:-1])
    size = None
    if detector != "live":
        if args.yolo:
            size = tuple(int(v) for v in args.yolo.lower().split("x"))
        elif t["scale"] == "native":
            size = (min(1280, ceil32(info["h"])), min(2304, ceil32(info["w"])))
        else:
            from screenblur.install import modes as launcher
            default, _ = launcher.default_size()        # the size chosen in setup
            ladder = launcher.ladder_for(default)
            target = default[0] * default[1] * t["scale"]
            size = min(ladder, key=lambda z: abs(math.log(z[0] * z[1] / target)))
    lag_gap = min(float(gap) if gap is not None else 0.25, 0.25)
    from screenblur import settings as cfg
    learned = [os.path.getmtime(f) if os.path.exists(f) else 0 for f in (paths.CLASSIFIER, paths.PERSON_HEAD)]
    # your config and what tune learned are part of the fingerprint: after a re-tune, the video is analysed again
    sig = json.dumps({"mode": mode, "detector": detector, "size": size, "settings": s, "lag": lag_gap,
                      "config": cfg.settings_snapshot(), "learned": learned}, sort_keys=True, default=str)
    return {"settings": s, "detector": detector, "size": size, "lag_gap": lag_gap, "sig": sig}


def analyse(src, info, args, work, mode, plan):
    from screenblur import settings as cfg
    from screenblur.live import pipeline as pipeline_mod
    from screenblur.models import loader as loader_mod
    for k, v in plan["settings"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    # the detector
    if plan["detector"] != "live":
        size = plan["size"]
        path = ensure_detector(plan["detector"], size)
        if path and usable_detector(path):
            cfg.MODEL = path
            print(f"person detector: {plan['detector']} at {size[0]}x{size[1]}")
        else:
            print(f"warning: {plan['detector']} at {size[0]}x{size[1]} is not usable; using the live detector as it is")
    person_sess, face_stages, body, scan_stage, anime = loader_mod.load_models()
    if body is None:
        print("WARNING: no CLIP body stage: people without a readable face will be judged by BLUR_UNKNOWN only")
    clock = VirtualClock()
    saved_flags = (cfg.TIMING, cfg.DEBUG_RAW, cfg.DEBUG_FLIPS)
    use_clock(clock)
    cfg.TIMING = cfg.DEBUG_RAW = cfg.DEBUG_FLIPS = False
    pl = pipeline_mod.Pipeline(person_sess, face_stages, body, scan_stage, lambda payload: None, anime, start=False)
    pl.reveal = True
    pl.windows = None                                  # the whole picture
    stage = face_stages[0]

    fps = info["fps"]
    limit_frames = int(args.limit * fps) if args.limit else None
    total = min(info["frames"], limit_frames) if limit_frames and info["frames"] else (limit_frames or info["frames"])
    data, ids, refs, thumbs = {}, {}, [], {}
    t_start = real_time.time()
    base, n_done = 1000.0, 0
    spent_in = {"detector + tracking": 0.0, "anime detector": 0.0, "face scan": 0.0, "face + CLIP checks": 0.0}
    clk = real_time.perf_counter
    for i, bgr in read_frames(src, limit_frames):
        clock.t = base + i / fps
        frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_a = clk()
        if pl.anime is not None:
            pl.anime_step(frame)                       # first, so its boxes belong to this very frame
        t_b = clk()
        if scan_stage is not None:
            pl.scan_step(scan_stage, frame)
        t_c = clk()
        pl.process_frame(frame, clock.t)
        t_d = clk()
        run_checks(pl, stage, frame, clock)
        t_e = clk()
        spent_in["anime detector"] += t_b - t_a
        spent_in["face scan"] += t_c - t_b
        spent_in["detector + tracking"] += t_d - t_c
        spent_in["face + CLIP checks"] += t_e - t_d
        record(pl, i, clock, fps, frame, data, ids, refs, thumbs)
        n_done = i + 1
        if n_done % 50 == 0:
            spent = real_time.time() - t_start
            eta = (spent / n_done) * (total - n_done) if total else 0
            print(f"  analysed {n_done}" + (f"/{total}" if total else "") + f" frames, {len(data)} people so far, "
                  f"{n_done / spent:.1f} frames/s" + (f", about {eta / 60:.0f} min left" if total else ""), flush=True)
    use_clock(None)
    cfg.TIMING, cfg.DEBUG_RAW, cfg.DEBUG_FLIPS = saved_flags
    took = max(1e-6, real_time.time() - t_start)
    speed = n_done / took
    print(f"\nanalysis took {took / 60:.1f} min for {n_done} frames ({speed:.1f} frames/s, "
          f"{speed / fps:.2f}x the video's speed). Where the time went, per frame:")
    for name, sec in sorted(spent_in.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<22}{sec / max(1, n_done) * 1000:7.1f} ms  ({sec / max(1e-6, sum(spent_in.values())):.0%})")
    params = {k: getattr(cfg, k) for k in PARAM_NAMES if hasattr(cfg, k)}
    params["threshold_z"] = float(combine.logit(cfg.BLUR_THRESHOLD))
    params["lag_s"] = 0.5 * params.get("WINDOW", 8) * plan["lag_gap"]     # readings average the last WINDOW checks
    an = {"version": ANALYSIS_VERSION, "sig": plan["sig"], "mode": mode, "speed_fps": speed,
          "video": {"fps": fps, "w": info["w"], "h": info["h"], "frames": n_done,
                    "size": os.path.getsize(src), "mtime": int(os.path.getmtime(src)), "limit": args.limit},
          "params": params, "tracks": {str(k): v for k, v in data.items()}}
    save_analysis(an, thumbs, work)
    return an


def run_checks(pl, stage, frame, clock):
    """Finish every face / body check that is due, at once (live they run on worker threads and take a while)."""
    for _ in range(500):
        kind, t = pl.claim_work()
        if t is None:
            break
        try:
            run_check(kind, t, frame, stage, pl.body, clock)
        except Exception:
            traceback.print_exc()


def record(pl, i, clock, fps, frame, data, ids, refs, thumbs):
    """Append this frame's state of every person (and scan-found face) to the analysis."""
    from screenblur.core import fusion as fusion_mod
    fh, fw = frame.shape[:2]
    for kind, group in (("p", pl.tracks), ("f", pl.face_tracks)):
        for t in group:
            key = id(t)
            if key not in ids:                         # keep the object alive, or Python may reuse its id
                ids[key] = len(ids) + 1
                refs.append(t)
                data[ids[key]] = {"kind": kind, "f": [], "box": [], "fbox": [], "obs": [], "z": [], "face": [],
                                  "ext": []}
            tid = ids[key]
            d = data[tid]
            p = fusion_mod.fused_p(t)
            box = [int(v) for v in t.box]
            if kind == "f":
                fusion_mod.scan_blur_box(t)                  # keeps t.ext_on up to date
                fbox = [int(v) for v in (t.face_box or t.box)]
                obs = clock.t - t.last_seen < 0.5 / fps
                ext = bool(t.ext_on)
            else:
                fbox, obs, ext = box, t.miss == 0, False
            d["f"].append(i)
            d["box"].append(box)
            d["fbox"].append(fbox)
            d["obs"].append(1 if obs else 0)
            d["z"].append(None if p is None else round(float(combine.logit(p)), 3))
            d["face"].append(1 if t.readings else 0)
            d["ext"].append(1 if ext else 0)
            # keep a picture of the person for review.html: the biggest, clearest one seen so far
            area = box[2] * box[3]
            if obs and area > 1.3 * thumbs.get(tid, (0, None))[0] and box[2] >= 16 and box[3] >= 16:
                x0, y0 = max(0, box[0]), max(0, box[1])
                crop = frame[y0:min(fh, box[1] + box[3]), x0:min(fw, box[0] + box[2])]
                if crop.size:
                    s = 220.0 / max(crop.shape[:2])
                    small = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                                       interpolation=cv2.INTER_AREA)
                    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                                           [cv2.IMWRITE_JPEG_QUALITY, 88])
                    if ok:
                        thumbs[tid] = (area, enc.tobytes())


def save_analysis(an, thumbs, work):
    os.makedirs(os.path.join(work, "thumbs"), exist_ok=True)
    with gzip.open(os.path.join(work, "analysis.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(an, f, separators=(",", ":"))
    for tid, (_, jpg) in thumbs.items():
        with open(os.path.join(work, "thumbs", f"{tid:04d}.jpg"), "wb") as f:
            f.write(jpg)


def load_analysis(work, src, info, limit, sig):
    path = os.path.join(work, "analysis.json.gz")
    if not os.path.exists(path):
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            an = json.load(f)
    except (OSError, ValueError):
        return None
    v = an.get("video", {})
    same = (an.get("version") == ANALYSIS_VERSION and v.get("size") == os.path.getsize(src)
            and v.get("mtime") == int(os.path.getmtime(src)) and v.get("limit") == limit
            and an.get("sig") == sig)
    return an if same else None


# ======================================================================================
# pass 2a: from the analysis to a blur plan (pure numpy: no models)
# ======================================================================================
def odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def smooth_nan(a, w):
    """Centered moving average that ignores NaN; NaN where the window holds no value."""
    w = max(1, min(w, len(a)))                          # np.convolve(..., "same") needs the window <= the data
    w -= 1 - w % 2                                      # ...and an odd window keeps it centered
    ok = ~np.isnan(a)
    v = np.where(ok, a, 0.0)
    k = np.ones(w)
    num, cnt = np.convolve(v, k, "same"), np.convolve(ok.astype(float), k, "same")
    out = np.full(len(a), np.nan)
    m = cnt > 0
    out[m] = num[m] / cnt[m]
    return out


def fill_nan(a):
    """Carry the nearest valid value into gaps (forward, then backward). None if there is no value at all."""
    a = a.copy()
    ok = ~np.isnan(a)
    if not ok.any():
        return None
    idx = np.where(ok, np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    a = a[idx]
    first = int(np.argmax(ok))
    a[:first] = a[first]
    return a


def shift_earlier(a, lag):
    """a[i] -> a[i + lag]: the readings are averages of the PAST, so the evidence at time t describes t - lag/2."""
    if lag <= 0 or len(a) <= lag:
        return a
    return np.concatenate([a[lag:], np.repeat(a[-1:], lag)])


def hysteresis(zc, band):
    """The live decision rule (dead zone around the threshold; inside it the previous decision stays), then the
    start of the track takes the first real decision: a person is judged from their first frame."""
    dec, prev = [None] * len(zc), None
    for i in range(len(zc)):
        if zc[i] >= band[i]:
            prev = True
        elif zc[i] <= -band[i]:
            prev = False
        dec[i] = prev
    first = next((d for d in dec if d is not None), None)
    if first is not None:
        for i in range(len(dec)):
            if dec[i] is not None:
                break
            dec[i] = first
    return dec


def runs(dec):
    out, s = [], 0
    for i in range(1, len(dec) + 1):
        if i == len(dec) or dec[i] != dec[s]:
            out.append([s, i, dec[s]])
            s = i
    return out


def drop_short_runs(dec, min_len):
    """A decision that lasts less than min_len frames between two equal decisions is a flicker: remove it."""
    dec = list(dec)
    while True:
        rs = runs(dec)
        for k in range(1, len(rs) - 1):
            s, e, _ = rs[k]
            if e - s < min_len and rs[k - 1][2] == rs[k + 1][2]:
                for i in range(s, e):
                    dec[i] = rs[k - 1][2]
                break
        else:
            return dec


def union_filter(arr, radius):
    """Boxes (x0, y0, x1, y1) -> the union of each box and its neighbours within `radius` frames."""
    out = arr.copy()
    for i in range(len(arr)):
        a, b = max(0, i - radius), min(len(arr), i + radius + 1)
        out[i, 0], out[i, 1] = arr[a:b, 0].min(), arr[a:b, 1].min()
        out[i, 2], out[i, 3] = arr[a:b, 2].max(), arr[a:b, 3].max()
    return out


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def track_boxes(tr, n, f0, fps, o):
    """The box to blur for every frame of a track's life: (absolute frames, boxes as an (m, 4) array of x, y, w, h).
    Frames where the detector had lost the person are interpolated; the start and end are extended a little."""
    idx = np.array(tr["f"]) - f0
    box = np.full((n, 4), np.nan)
    box[idx] = np.array(tr["box"], float)
    obs = np.zeros(n, bool)
    obs[idx] = np.array(tr["obs"], bool)
    if tr["kind"] == "f":                              # scan-found face: the face alone, or the body estimate too
        fbox = np.full((n, 4), np.nan)
        fbox[idx] = np.array(tr["fbox"], float)
        ext = np.zeros(n)
        ext[idx] = tr["ext"]
        use_body = smooth_nan(ext, odd(0.7 * fps)) >= 0.5
        box = np.where(use_body[:, None], box, fbox)
    if not obs.any():
        return None
    o_idx = np.where(obs)[0]
    first, last = int(o_idx[0]), int(o_idx[-1])
    lead, tail = int(round(o.lead_s * fps)), int(round(o.tail_s * fps))
    lo, hi = first - lead, last + tail
    frames = np.arange(lo, hi + 1)
    out = np.empty((len(frames), 4))
    for c in range(4):
        out[:, c] = np.interp(frames, o_idx, box[o_idx, c])        # flat before the first and after the last
    xyxy = np.column_stack([out[:, 0], out[:, 1], out[:, 0] + out[:, 2], out[:, 1] + out[:, 3]])
    xyxy = union_filter(xyxy, o.box_union)
    boxes = np.column_stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]])
    return frames + f0, boxes


def decide_track(tr, n, f0, fps, P, o):
    """(decisions for the n frames from f0, mean margin, status text, face share)."""
    idx = np.array(tr["f"]) - f0
    z = np.full(n, np.nan)
    z[idx] = [np.nan if v is None else v for v in tr["z"]]
    face = np.zeros(n)
    face[idx] = tr["face"]
    lag = int(round(P.get("lag_s", 0.4) * fps))
    w = odd(o.smooth_s * fps)
    zs = fill_nan(smooth_nan(shift_earlier(z, lag), w))
    hf = smooth_nan(shift_earlier(face, lag), w)
    face_share = float(np.nanmean(face)) if n else 0.0
    unknown = bool(P.get("BLUR_UNKNOWN", False))
    if zs is None:                                      # not a single reading of any kind
        return [unknown] * n, float("nan"), "no evidence", face_share
    zc = zs - P["threshold_z"]
    has_face = np.nan_to_num(hf, nan=0.0) > 0.3
    band = np.where(has_face, P.get("UNCERTAIN_Z_FACE", 0.2), P.get("UNCERTAIN_Z", 0.6))
    dec = hysteresis(zc, band)
    undecided = all(d is None for d in dec)
    dec = [unknown if d is None else d for d in dec]
    dec = drop_short_runs(dec, int(round(o.min_seg_s * fps)))
    return dec, float(np.mean(zc)), ("too close to call" if undecided else ""), face_share


def plan_blur(an, o, force_blur=(), force_clear=()):
    """The whole decision pass. Returns (plan: frame -> [boxes], meta: track id -> info for the review page)."""
    P, fps, nfr = an["params"], an["video"]["fps"], an["video"]["frames"]
    plan, meta, blurred_ends = {}, {}, []
    min_hits = int(round(o.min_track_s * fps))
    for key, tr in an["tracks"].items():
        tid = int(key)
        f0, f1 = tr["f"][0], tr["f"][-1]
        n = f1 - f0 + 1
        dec, margin, note, face_share = decide_track(tr, n, f0, fps, P, o)
        n_obs = int(sum(tr["obs"]))
        zmax = max([v for v in tr["z"] if v is not None], default=-99.0) - P["threshold_z"]
        status = note
        if n_obs < min_hits and zmax < 2.0:             # a flash that never looked like a woman
            dec, status = [False] * n, "flash (dropped)"
        if tid in force_blur:
            dec, status = [True] * n, "forced: blur"
        elif tid in force_clear:
            dec, status = [False] * n, "forced: clear"
        tb = track_boxes(tr, n, f0, fps, o)
        frac = sum(dec) / n
        label = "BLUR" if frac > 0.98 else "clear" if frac < 0.02 else "MIXED"
        meta[tid] = {"kind": tr["kind"], "t0": f0 / fps, "t1": f1 / fps, "frac": frac, "label": label,
                     "margin": margin, "note": status, "face": face_share, "n_obs": n_obs}
        if tb is None or not any(dec):
            continue
        frames, boxes = tb
        didx = np.clip(frames - f0, 0, n - 1)
        first_b = last_b = None
        for fr, bx, di in zip(frames, boxes, didx):
            if dec[di] and 0 <= fr < nfr:
                plan.setdefault(int(fr), []).append(tuple(float(v) for v in bx))
                if first_b is None:
                    first_b = (int(fr), tuple(bx))
                last_b = (int(fr), tuple(bx))
        if first_b:
            blurred_ends.append((first_b, last_b))
    if o.bridge_s > 0:
        bridge(plan, blurred_ends, int(round(o.bridge_s * fps)), nfr)
    return plan, meta


def bridge(plan, ends, max_gap, nfr):
    """A person the detector lost for a while and found again under a new track: blur the gap between the end of
    one blurred track and the start of the next one that begins on the same spot."""
    for (_, (la, ba)) in ends:
        for ((fb, bb), _) in ends:
            gap = fb - la
            if gap < 2 or gap > max_gap:
                continue
            cx1, cy1 = ba[0] + ba[2] / 2, ba[1] + ba[3] / 2
            cx2, cy2 = bb[0] + bb[2] / 2, bb[1] + bb[3] / 2
            near = math.hypot(cx1 - cx2, cy1 - cy2) < 0.6 * max(ba[2], ba[3], bb[2], bb[3])
            if box_iou(ba, bb) >= 0.15 or near:
                for k in range(la + 1, fb):
                    a = (k - la) / gap
                    plan.setdefault(k, []).append(tuple((1 - a) * u + a * v for u, v in zip(ba, bb)))


# ======================================================================================
# pass 2b: render
# ======================================================================================
def blur_region(frame, box, pad, short_side):
    """The same look as blur.py's overlay: the area (plus PAD) shrunk, blurred, and scaled back up."""
    fh, fw = frame.shape[:2]
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    x0, y0 = max(0, int(x) - px), max(0, int(y) - py)
    x1, y1 = min(fw, int(x + w) + px), min(fh, int(y + h) + py)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    crop = frame[y0:y1, x0:x1]
    f = max(4, min(crop.shape[:2]) // short_side)
    small = cv2.resize(crop, (max(2, (x1 - x0) // f), max(2, (y1 - y0) // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)


class Writer:
    """Encodes the frames with ffmpeg (video quality settings, the original audio), or without audio via OpenCV."""

    def __init__(self, out, src, info, o):
        self.out, self.proc, self.vw = out, None, None
        w, h, fps = info["w"], info["h"], info["fps"]
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            if o.encoder == "nvenc":
                venc = ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(o.crf), "-b:v", "0"]
            else:
                venc = ["-c:v", "libx264", "-preset", o.preset, "-crf", str(o.crf)]
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps:.6f}", "-i", "-", "-i", src]
            if o.limit:
                cmd += ["-t", f"{o.limit:.3f}"]
            cmd += ["-map", "0:v:0"]
            if o.audio != "none":
                cmd += ["-map", "1:a?", "-c:a", "copy" if o.audio == "copy" else "aac"] + \
                       ([] if o.audio == "copy" else ["-b:a", "192k"])
            cmd += venc + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            print("note: ffmpeg was not found, so the video has no audio and is encoded with OpenCV "
                  "(install ffmpeg, e.g. 'winget install Gyan.FFmpeg', and run again to get audio and better quality)")
            self.vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, bgr):
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(bgr).tobytes())
        else:
            self.vw.write(bgr)

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            code = self.proc.wait()
            if code != 0:
                print(f"ffmpeg stopped with an error (code {code}). If it complained about the audio, "
                      f"run again with --audio aac (or --audio none).")
                return False
        else:
            self.vw.release()
        return True


def render(src, out, info, plan, an, o):
    P = an["params"]
    pad = o.pad if o.pad is not None else P.get("PAD", 0.08)
    short = o.blur_size if o.blur_size else P.get("BLUR_SHORT_SIDE", 32)
    limit_frames = an["video"]["frames"]
    writer = Writer(out, src, info, o)
    t0 = real_time.time()
    n = 0
    for i, bgr in read_frames(src, limit_frames):
        for box in plan.get(i, ()):
            blur_region(bgr, box, pad, short)
        writer.write(bgr)
        n = i + 1
        if n % 200 == 0:
            print(f"  rendered {n}/{limit_frames} frames ({n / (real_time.time() - t0):.0f} frames/s)", flush=True)
    ok = writer.close()
    print(f"{'wrote' if ok else 'wrote (with errors)'} {out}: {n} frames, blur in {len(plan)} of them")


# ======================================================================================
# review page
# ======================================================================================
def write_review(meta, work, name):
    rows = sorted(meta.items(), key=lambda kv: (abs(kv[1]["margin"]) if not math.isnan(kv[1]["margin"]) else -1))
    cells = []
    for tid, m in rows:
        thumb = os.path.join("thumbs", f"{tid:04d}.jpg")
        has = os.path.exists(os.path.join(work, thumb))
        marg = "-" if math.isnan(m["margin"]) else f"{m['margin']:+.1f}"
        color = {"BLUR": "#c33", "clear": "#393", "MIXED": "#c80"}[m["label"]]
        cells.append(
            f"<div class='c'>" + (f"<img src='{html.escape(thumb)}'>" if has else "<div class='n'>no picture</div>") +
            f"<b style='color:{color}'>{m['label']}</b> <b>#{tid}</b> {'scan face' if m['kind'] == 'f' else 'person'}<br>"
            f"{m['t0']:.1f}s - {m['t1']:.1f}s, {m['n_obs']} frames<br>"
            f"margin {marg} (+ = woman), face in {m['face']:.0%}"
            + (f"<br><i>{html.escape(m['note'])}</i>" if m["note"] else "") + "</div>")
    page = ("<!doctype html><meta charset='utf-8'><title>review</title><style>"
            "body{font:14px sans-serif;background:#222;color:#ddd;margin:16px}"
            ".g{display:flex;flex-wrap:wrap;gap:12px}.c{background:#333;padding:8px;width:240px}"
            "img{max-width:224px;max-height:224px;display:block;margin:0 auto 6px}.n{height:60px}</style>"
            f"<h2>{html.escape(name)}: {len(meta)} people</h2>"
            "<p>The doubtful ones come first (margin close to 0). To change one, run the command again with "
            "<code>--blur-track N</code> or <code>--clear-track N</code>.</p><div class='g'>" + "".join(cells) + "</div>")
    with open(os.path.join(work, "review.html"), "w", encoding="utf-8") as f:
        f.write(page)
    unsure = [(tid, m) for tid, m in rows if m["note"] != "flash (dropped)" and not math.isnan(m["margin"])][:8]
    if unsure:
        print("most doubtful people (see review.html):")
        for tid, m in unsure:
            print(f"  #{tid}: {m['label']} at {m['t0']:.1f}s-{m['t1']:.1f}s, margin {m['margin']:+.1f}")


# ======================================================================================
def parse_ids(text):
    try:
        return [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("expected track numbers like 3 or 3,7,12")


def main():
    ap = argparse.ArgumentParser(description="Pre-blur a video offline, as well as it can be done.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("-o", "--output", help="output file (default: <video>_blurred.mp4 next to it)")
    ap.add_argument("--limit", type=float, help="only the first N seconds (to try it out)")
    ap.add_argument("--config", help="settings file for blur.py (default: config.json if it exists)")
    ap.add_argument("--mode", choices=ORDER, help="how much effort the analysis gets (asked if not given)")
    g = ap.add_argument_group("analysis (each overrides what the mode sets)")
    g.add_argument("--detector", help="e.g. yolov8m, yolo26m, or 'live' = the live detector as it is")
    g.add_argument("--yolo", help="detector input size HxW, multiples of 32")
    g.add_argument("--read-interval", type=float,
                   help="seconds between a person's face and CLIP checks (0 = every frame)")
    g.add_argument("--motion-comp", action="store_true",
                   help="follow scrolling like the live program (for screen recordings of scrolling pages)")
    g.add_argument("--scan-size", type=int,
                   help="input size of the full-picture face scan (1280 costs about 4x 640, on the CPU)")
    g.add_argument("--reanalyze", action="store_true", help="ignore a saved analysis and start over")
    g = ap.add_argument_group("deciding (changing these re-uses the analysis)")
    g.add_argument("--smooth-s", type=float, default=1.5, help="evidence is averaged over this many seconds")
    g.add_argument("--min-seg-s", type=float, default=0.4, help="a decision change shorter than this is a flicker")
    g.add_argument("--min-track-s", type=float, default=0.2, help="shorter detections are dropped unless clearly female")
    g.add_argument("--lead-s", type=float, default=0.1, help="start blurring this long before a person is first seen")
    g.add_argument("--tail-s", type=float, default=0.15, help="keep blurring this long after the last sighting")
    g.add_argument("--bridge-s", type=float, default=1.5, help="join blurred people lost and found again within this")
    g.add_argument("--box-union", type=int, default=2, help="each box covers its neighbours within this many frames")
    g.add_argument("--pad", type=float, help="extra margin around each box (default: PAD of blur.py)")
    g.add_argument("--blur-size", type=int, help="blur strength: pixels on the short side after shrinking; lower = stronger")
    g.add_argument("--blur-track", type=parse_ids, action="append", default=[], metavar="N[,N]",
                   help="blur these people whatever the evidence says (numbers from review.html)")
    g.add_argument("--clear-track", type=parse_ids, action="append", default=[], metavar="N[,N]",
                   help="never blur these people")
    g = ap.add_argument_group("encoding")
    g.add_argument("--encoder", choices=["x264", "nvenc"], default="x264")
    g.add_argument("--crf", type=int, default=14, help="quality, lower = better (default 14; nvenc: 16)")
    g.add_argument("--preset", default="slow", help="x264 preset (default slow)")
    g.add_argument("--audio", choices=["copy", "aac", "none"], default="copy")
    o = ap.parse_args()

    src = o.video
    if not os.path.exists(src):
        sys.exit(f"{src} not found")
    out = o.output or os.path.splitext(src)[0] + "_blurred.mp4"
    if os.path.abspath(out) == os.path.abspath(src):
        sys.exit("the output would overwrite the input")
    work = os.path.splitext(out)[0] + "_analysis"
    info = probe(src)
    print(f"{src}: {info['w']}x{info['h']}, {info['fps']:.3f} fps, about {info['frames']} frames")

    state = read_state()
    mode = o.mode or choose_mode(state)
    state["last"] = mode
    write_state(state)
    plan = analysis_plan(mode, o, info)
    print(f"mode: {TIERS[mode]['title']}")
    an = None if o.reanalyze else load_analysis(work, src, info, o.limit, plan["sig"])
    if an is None:
        print("analysing (this is the slow part; the result is saved, so deciding and rendering can be repeated) ...")
        an = analyse(src, info, o, work, mode, plan)
        state = read_state()
        state.setdefault("fps", {})[mode] = round(an["speed_fps"], 2)
        write_state(state)
        print(f"analysis saved in {work}")
    else:
        print(f"re-using the saved analysis in {work} (same mode and settings; --reanalyze to redo it)")
    force_blur = {v for lst in o.blur_track for v in lst}
    force_clear = {v for lst in o.clear_track for v in lst}
    plan, meta = plan_blur(an, o, force_blur, force_clear)
    write_review(meta, work, os.path.basename(src))
    print(f"{len(meta)} people found; review pictures: {os.path.join(work, 'review.html')}")
    render(src, out, info, plan, an, o)


if __name__ == "__main__":
    main()
