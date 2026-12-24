"""Step 1 of the tuning workflow: collect candidate crops to label.

    python -m screenblur collect recordings\\20261220_213000 "D:\\clips\\gameplay1.mp4" "D:\\screenshots\\store_pages"
    python -m screenblur collect "D:\\clips\\long.mp4" --start 120 --end 180        (only that minute of a long video)
    python -m screenblur collect "D:\\clips\\gameplay1.mp4" --preview                (count what it would keep, save nothing)
    python -m screenblur collect --help

Inputs can be any mix of:
  - a folder made by the record hotkey (recordings\\<time>, has a meta.json)
  - a video file (.mp4 .mkv .avi .mov .webm)
  - a folder of screenshots (.png .jpg .jpeg .webp); one folder counts as one source
  - any folder is searched with its subfolders (--no-recursive: only itself): each video in it is its own source,
    and the pictures directly inside a folder are one more. Wildcards like D:\\clips\\*.mp4 work too
  - a single picture

It runs the person detector (YOLO) and the anime detector at a low confidence, so that it finds
more boxes than blur.py would act on: real people AND the detector's mistakes (text, cars, UI squares, parts of
characters). Each kept box becomes a crop. You label the crops with label.py (W / M / N), and tune then also
chooses CONF and ANIME_CONF from how many of the boxes you called "not a person".

WHAT IT KEEPS (labeling time is the scarce thing, so most of the boxes are thrown away on purpose):
  - boxes too small to matter: blur.py only reads a body when the box is about 64 px tall, so a box under
    --min-height px (default 96) or under --min-height-frac (default 4.5 %) of the frame height is ignored
  - the same person in neighbouring frames is one track; at most --max-per-track crops are kept per track
  - near-identical crops (a person standing still, a menu held for seconds) are kept once
  - crops that look alike to CLIP (the same background character after the camera moved) are kept once per source:
    see --same-look, and check what it drops with --show-dropped
  - each source keeps at most --per-source crops. They are spread over four ranges of detector confidence, weighted
    toward the confident ones (--bin-weights 0,1,3,6: real people and close calls teach the most)
  - everything goes into dataset\\ (change with --dir): crops\\, context\\ (the whole frame with the box drawn,
    to judge hard ones), meta.json. Running it again adds to the dataset; the same box is never added twice.

LONG VIDEOS are scanned from start to end, and the crops are picked at random from all of it. Frames are read twice
(once to detect, once to cut the few that are kept), so memory stays small however long the video is, but the time
grows with its length. --start / --end (seconds) limit it to a part, and --max-frames stops early.

The source name (the folder or video name) is also what tune.py keeps together when it checks itself on data it has
not tuned on, so use a variety of sources: several games, store pages, different art styles (see the README's
"Choosing sources").
"""
import argparse
import glob
import json
import os
import random
import re
import sys

import cv2
import numpy as np


from screenblur import paths
from screenblur import settings as cfg
from screenblur.core import geometry as geometry_mod
from screenblur.models import clip as clip_mod
from screenblur.models import anime as anime_mod
from screenblur.models import person as person_mod

VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
BINS = [(0.0, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 1.01)]


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works for paths with characters outside the Windows code page (OpenCV's own can't)."""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite_u(path, img, params=None):
    """cv2.imwrite that works for any path, and reports failure (the real one just returns False, and on Windows
    it can't write names with characters outside the code page, like the | that YouTube titles carry)."""
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img, params or [])
    if not ok:
        return False
    try:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return True
    except OSError:
        return False


def safe_name(text):
    """File names made only of letters, digits and . _ - (video titles carry characters Windows can't store)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "source"


def save_meta(path, meta):
    """Atomic: a crash or Ctrl+C can't leave a half-written meta.json."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f)
    os.replace(tmp, path)


def iter_frames(path, fps, start=0.0, end=0.0, name=None):
    """Yield (source, frame_id, rgb_frame) sampled at about `fps` frames per second, between start and end seconds
    (end 0 = to the end). The same call always yields the same frames, so a second pass can find them again."""
    if os.path.isdir(path):
        name = name or os.path.basename(os.path.normpath(path))
        meta_file = os.path.join(path, "meta.json")
        if os.path.exists(meta_file):                         # a recording made with the record hotkey
            with open(meta_file) as f:
                times = json.load(f)["times"]
            last = -1e9
            for i, t in enumerate(times):
                if t < start:
                    continue
                if end and t > end:
                    break
                if t - last >= 1.0 / fps - 1e-6:
                    img = imread_u(os.path.join(path, f"{i:06d}.jpg"))
                    if img is not None:
                        yield name, i, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        last = t
            return
        for i, f in enumerate(sorted(os.listdir(path))):      # a folder of screenshots
            if f.lower().endswith(IMAGE_EXT):
                img = imread_u(os.path.join(path, f))
                if img is not None:
                    yield name, i, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif path.lower().endswith(VIDEO_EXT):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"cannot open {path}")
            return
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / fps)))
        name, i = name or os.path.splitext(os.path.basename(path))[0], 0
        if start > 0:
            i = int(start * src_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        stop = int(end * src_fps) if end else None
        while stop is None or i < stop:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, img = cap.retrieve()
                if ok:
                    yield name, i, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            i += 1
        cap.release()
    elif path.lower().endswith(IMAGE_EXT):
        img = imread_u(path)
        if img is not None:
            yield os.path.basename(os.path.dirname(os.path.abspath(path))), 0, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        print(f"skipping {path}: not a recording folder, picture folder, video or picture")


def expand_inputs(inputs, recursive=True):
    """Turn what was typed into the units to read: wildcards expanded; a folder searched for recordings, videos and
    pictures. Each unit becomes one source (a video; a folder's pictures; a recording)."""
    units = []

    def walk(d):
        if os.path.exists(os.path.join(d, "meta.json")):           # a recording from the record hotkey
            units.append(d)
            return
        names = sorted(os.listdir(d))
        if any(f.lower().endswith(IMAGE_EXT) for f in names):
            units.append(d)                                        # the pictures directly in it: one source
        for f in names:
            p = os.path.join(d, f)
            if os.path.isfile(p) and f.lower().endswith(VIDEO_EXT):
                units.append(p)                                    # each video: a source of its own
        if recursive:
            for f in names:
                if os.path.isdir(os.path.join(d, f)):
                    walk(os.path.join(d, f))

    for item in inputs:
        matches = sorted(glob.glob(item)) if any(c in item for c in "*?[") and not os.path.exists(item) else [item]
        if not matches:
            print(f"nothing matches {item}")
        for p in matches:
            if os.path.isdir(p):
                n0 = len(units)
                walk(p)
                if len(units) == n0:
                    print(f"nothing to read in {p} (no videos, pictures or recording)")
            elif os.path.exists(p):
                units.append(p)
            else:
                print(f"not found: {p}")
    seen, out = set(), []
    for u in units:
        k = os.path.normcase(os.path.abspath(u))
        if k not in seen:
            seen.add(k)
            out.append(u)
    return out


def unit_names(units):
    """A source name per unit: the video's file name or the folder's name; folder names are added where two clash."""
    def base(u):
        if os.path.isdir(u):
            return os.path.basename(os.path.normpath(u))
        if u.lower().endswith(VIDEO_EXT):
            return os.path.splitext(os.path.basename(u))[0]
        return os.path.basename(os.path.dirname(os.path.abspath(u)))      # a single picture: its folder
    names = {u: base(u) for u in units}
    clash = {}
    for u in units:
        if os.path.isdir(u) or u.lower().endswith(VIDEO_EXT):
            clash.setdefault(names[u], []).append(u)
    for n, us in clash.items():
        if len(us) > 1:
            for u in us:
                parent = os.path.basename(os.path.dirname(os.path.normpath(os.path.abspath(u))))
                names[u] = f"{parent}_{n}"
    return names


def candidates_for(frame, person_sess, anime, min_h):
    """[{box, y, a}] for one frame: YOLO boxes and anime boxes merged as blur.py merges them, keeping both scores."""
    cands = []
    for box, sc in person_mod.detect(person_sess, frame):
        cands.append({"box": tuple(int(v) for v in box), "y": float(sc), "a": 0.0})
    if anime is not None:
        for box, sc in anime.detect(frame):
            box = tuple(int(v) for v in box)
            dup = next((c for c in cands if geometry_mod.is_duplicate(box, c["box"])), None)
            if dup is not None:
                dup["a"] = max(dup["a"], float(sc))
            else:
                cands.append({"box": box, "y": 0.0, "a": float(sc)})
    return [c for c in cands if c["box"][3] >= min_h and c["box"][2] >= 12]


def crop_region(frame, box):
    """The picture body_crop() would show CLIP for this box (box + 5 % / 3 % padding), and where the box lies in it."""
    fh, fw = frame.shape[:2]
    x, y, w, h = box
    bx0, by0, bx1, by1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
    px, py = int(w * 0.05), int(h * 0.03)
    x0, y0, x1, y1 = max(0, x - px), max(0, y - py), min(fw, x + w + px), min(fh, y + h + py)
    return (np.ascontiguousarray(frame[y0:y1, x0:x1]), [bx0 - x0, by0 - y0, bx1 - bx0, by1 - by0],
            [bx0, by0, bx1 - bx0, by1 - by0])


def score_of(c):
    return max(c["y"], c["a"])


def group_into_tracks(per_frame):
    """per_frame: [(frame_id, [cand])] in time order -> list of tracks (lists of (frame_id, cand))."""
    tracks, active = [], []                                   # active: [track, last_box, last_order]
    for order, (fid, cands) in enumerate(per_frame):
        used = set()
        pairs = sorted(((geometry_mod.iou(t[1], c["box"]), ti, ci) for ti, t in enumerate(active)
                        for ci, c in enumerate(cands)), reverse=True)
        taken = set()
        for ov, ti, ci in pairs:
            if ov < 0.4:
                break
            if ti in taken or ci in used:
                continue
            taken.add(ti)
            used.add(ci)
            active[ti][0].append((fid, cands[ci]))
            active[ti][1], active[ti][2] = cands[ci]["box"], order
        active = [t for t in active if order - t[2] <= 3]
        for ci, c in enumerate(cands):
            if ci not in used:
                tr = [(fid, c)]
                tracks.append(tr)
                active.append([tr, c["box"], order])
    return tracks


def stratified_take(items, n, score, weights, rng):
    """At most n items, spread over the confidence bins in proportion to `weights`; room a bin can't fill goes to the others."""
    if len(items) <= n:
        return list(items)
    by_bin = [[s_ for s_ in items if lo <= score(s_) < hi] for lo, hi in BINS]
    for b_ in by_bin:
        rng.shuffle(b_)
    tot = float(sum(weights))
    out = []
    for b_, w in zip(by_bin, weights):
        out += b_[:int(round(n * w / tot))]
    rest = [s_ for b_, w in zip(by_bin, weights) for s_ in b_[int(round(n * w / tot)):]]
    rng.shuffle(rest)
    return out + rest[:max(0, n - len(out))]


def pick_samples(tracks, max_per_track, n, weights, rng):
    """Up to max_per_track samples per track (spread over time), then at most n in total over the confidence bins."""
    chosen = []
    for tr in tracks:
        if len(tr) <= max_per_track:
            chosen += tr
        else:
            idx = np.linspace(0, len(tr) - 1, max_per_track).round().astype(int)
            chosen += [tr[i] for i in sorted(set(idx))]
    return stratified_take(chosen, n, lambda s_: score_of(s_[1]), weights, rng)


LOOK_LEVELS = (0.90, 0.93, 0.95, 0.97)                     # what --preview reports


def load_clip():
    """The CLIP body stage, or None when its files aren't built."""
    stage = clip_mod.make_body_stage()
    return stage if isinstance(stage, clip_mod.ClipStage) else None


def most_alike(emb, seen):
    """(index, cosine similarity) of the closest vector in `seen`, or (-1, 0.0) when it is empty."""
    if not seen:
        return -1, 0.0
    sims = np.stack(seen) @ emb
    i = int(sims.argmax())
    return i, float(sims[i])


def count_repeats(before, embs, level):
    """How many of `embs` (taken in order) look like an earlier one, or like one already in the dataset."""
    seen, n = list(before), 0
    for e in embs:
        if most_alike(e, seen)[1] >= level:
            n += 1
        else:
            seen.append(e)
    return n


def save_pair(folder, name, sim, kept_crop, dropped_crop):
    """A picture of the kept crop beside the one dropped for looking like it, to check --same-look by eye."""
    fit = lambda c: cv2.resize(c, (max(1, int(c.shape[1] * 320 / c.shape[0])), 320))
    gap = np.zeros((320, 12, 3), np.uint8)
    pair = np.hstack([fit(kept_crop), gap, fit(dropped_crop)])
    os.makedirs(folder, exist_ok=True)
    imwrite_u(os.path.join(folder, f"{sim:.3f}_{name}.jpg"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description="Collect candidate crops for labeling.")
    ap.add_argument("inputs", nargs="+", help="recording folders, videos, picture folders or pictures")
    ap.add_argument("--dir", default=paths.DATASET, help="dataset folder (default: dataset)")
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to look at (default 2; 3-4 for fast action)")
    ap.add_argument("--start", type=float, default=0.0, help="videos and recordings: start at this many seconds")
    ap.add_argument("--end", type=float, default=0.0, help="videos and recordings: stop at this many seconds (0 = the end)")
    ap.add_argument("--low-conf", type=float, default=0.15, help="detector confidence floor (default 0.15)")
    ap.add_argument("--per-source", type=int, default=200, help="most crops kept per source (default 200)")
    ap.add_argument("--bin-weights", default="0,1,3,6",
                    help="share of a source's crops per range: 0.05-0.15, 0.15-0.30, 0.30-0.50, 0.50+ (default 0,1,3,6)")
    ap.add_argument("--max-per-track", type=int, default=2, help="most crops of one person (default 2)")
    ap.add_argument("--min-height", type=int, default=96, help="ignore boxes shorter than this many px (default 96)")
    ap.add_argument("--min-height-frac", type=float, default=0.045,
                    help="...or shorter than this share of the frame height (default 0.045)")
    ap.add_argument("--dup-diff", type=float, default=4.0,
                    help="a crop that differs from one already kept by less than this (0-255, on a 12x12 thumbnail) and has "
                         "about the same size counts as the same (default 4)")
    ap.add_argument("--same-look", type=float, default=0.95,
                    help="crops of one source this alike to CLIP (cosine similarity, 1 = identical) are kept once\n"
                         "(default 0.95; lower drops more; 0 turns it off)")
    ap.add_argument("--show-dropped", action="store_true",
                    help="save each dropped look-alike beside the crop it matched, in <dir>\\dropped\\")
    ap.add_argument("--no-recursive", action="store_true", help="for folders: don't look in subfolders")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="stop after this many frames per source (default 0 = the whole video)")
    ap.add_argument("--preview", action="store_true", help="detect and report what would be kept; save nothing")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    weights = [float(v) for v in args.bin_weights.split(",")]
    if len(weights) != len(BINS) or sum(weights) <= 0:
        sys.exit("--bin-weights needs four numbers, for example 0,1,3,6")

    cfg.CONF_LOW = args.low_conf                              # detect() keeps everything above these
    cfg.ANIME_CONF_LOW = args.low_conf
    print("loading detectors ...")
    person_sess = person_mod.make_person_session(cfg.MODEL, cfg.PERSON_DEVICE, cfg.PERSON_THREADS)
    anime = None
    if cfg.ANIME_DETECTOR and os.path.exists(cfg.ANIME_MODEL):
        anime = anime_mod.AnimeDetector(cfg.ANIME_MODEL, cfg.ANIME_DEVICE, cfg.ANIME_THREADS)
    else:
        print("note: no anime detector: only YOLO boxes are collected (tune then won't tune ANIME_CONF)")

    clip = load_clip() if args.same_look > 0 else None
    if args.same_look > 0 and clip is None:
        print("note: CLIP isn't built (python -m screenblur setup): only near-identical pictures are dropped")

    if not args.preview:
        os.makedirs(os.path.join(args.dir, "crops"), exist_ok=True)
        os.makedirs(os.path.join(args.dir, "context"), exist_ok=True)
    meta_path = os.path.join(args.dir, "meta.json")
    meta = {"version": 1, "head_fraction": cfg.HEAD_FRACTION, "anime_used": anime is not None, "entries": []}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        meta["anime_used"] = bool(meta.get("anime_used")) and anime is not None
    known = {e["name"] for e in meta["entries"]}
    seen_boxes = {(e["source"], e["frame"], tuple(e["box"])) for e in meta["entries"]}   # the same box is never added twice
    rng = random.Random(args.seed)

    # ---- pass 1: detect on the sampled frames; keep only the boxes (no pictures), so memory stays small
    sources = {}
    units = expand_inputs(args.inputs, not args.no_recursive)
    names = unit_names(units)
    n_vid = sum(1 for u in units if u.lower().endswith(VIDEO_EXT) and os.path.isfile(u))
    print(f"found {n_vid} videos, {sum(1 for u in units if os.path.isdir(u))} picture folders / recordings, "
          f"{sum(1 for u in units if os.path.isfile(u)) - n_vid} single pictures")
    for path in units:
        for name, fid, frame in iter_frames(path, args.fps, args.start, args.end, names[path]):
            src = sources.setdefault(name, {"paths": [], "frames": [], "boxes": 0, "small": 0, "capped": False})
            if path not in src["paths"]:
                src["paths"].append(path)
            if args.max_frames and len(src["frames"]) >= args.max_frames:
                src["capped"] = True
                break
            h, w = frame.shape[:2]
            min_h = max(args.min_height, int(args.min_height_frac * h))
            all_c = candidates_for(frame, person_sess, anime, 1)
            cands = [c for c in all_c if c["box"][3] >= min_h and c["box"][2] >= 12]
            src["boxes"] += len(all_c)
            src["small"] += len(all_c) - len(cands)
            src["frames"].append((fid, cands))
            if len(src["frames"]) % 25 == 0:
                print(f"  {name}: {len(src['frames'])} frames, {src['boxes']} raw boxes, "
                      f"{sum(len(c) for _, c in src['frames'])} big enough", flush=True)

    # ---- choose, then pass 2: read only the frames that hold chosen boxes
    added, failed = 0, 0
    for name, src in sources.items():
        tracks = group_into_tracks(src["frames"])
        n_cands = sum(len(c) for _, c in src["frames"])
        samples = pick_samples(tracks, args.max_per_track, int(args.per_source * 3), weights, rng)   # extra: many are duplicates
        line = (f"{name}: {len(src['frames'])} frames{' (stopped at --max-frames; use --start/--end for other parts)' if src['capped'] else ''}"
                f" -> {src['boxes']} raw boxes -> {n_cands} big enough ({src['small']} too small) -> {len(tracks)} tracks"
                f" -> {len(samples)} chosen")
        need = {}
        for fid, c in samples:
            need.setdefault(fid, []).append(c)
        kept, sigs, dups = [], [], 0
        before, embs, looks = [], [], 0           # CLIP vectors: already in the dataset / of this run
        if clip is not None:
            for e in meta["entries"]:
                if e["source"] == name:
                    old = imread_u(os.path.join(args.dir, "crops", e["name"] + ".jpg"))
                    if old is not None:
                        before.append(clip.embed(np.ascontiguousarray(old[:, :, ::-1]), views=1))
        seen, seen_crops = list(before), [None] * len(before)
        for path in src["paths"]:
            for n2, fid, frame in iter_frames(path, args.fps, args.start, args.end):
                if n2 != name or fid not in need:
                    continue
                fh, fw = frame.shape[:2]
                thumb = cv2.resize(frame, (960, max(1, int(fh * 960 / fw)))) if fw > 960 else frame
                scale = fw / thumb.shape[1]
                for c in need.pop(fid):
                    crop, box_in_crop, box = crop_region(frame, c["box"])
                    if crop.size == 0 or (name, int(fid), tuple(int(v) for v in box)) in seen_boxes:
                        continue
                    sig = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA).astype(np.int16)
                    ch_, cw_ = crop.shape[:2]
                    # a duplicate looks the same AND has about the same size and shape (a plain dark picture of a
                    # different person isn't one)
                    if any(abs(np.log(cw_ / ow)) < 0.25 and abs(np.log(ch_ / oh)) < 0.25
                           and float(np.abs(sig - o).mean()) < args.dup_diff for o, ow, oh in sigs):
                        dups += 1
                        continue
                    sigs.append((sig, cw_, ch_))
                    if clip is not None:                  # the same person against a moved camera or new background
                        emb = clip.embed(crop, views=1)
                        embs.append(emb)
                        i, sim = most_alike(emb, seen)
                        if sim >= args.same_look:
                            looks += 1
                            if args.show_dropped and not args.preview and seen_crops[i] is not None:
                                save_pair(os.path.join(args.dir, "dropped"),
                                          f"{safe_name(name)}_{fid:06d}_{looks}", sim, seen_crops[i], crop)
                            continue
                        seen.append(emb)
                        seen_crops.append(crop)
                    ctx = cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR).copy()
                    x, y, w, h = box
                    cv2.rectangle(ctx, (int(x / scale), int(y / scale)), (int((x + w) / scale), int((y + h) / scale)),
                                  (0, 255, 255), 3)
                    ok, ctx_jpg = cv2.imencode(".jpg", ctx, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    kept.append({"fid": fid, "c": c, "crop": crop, "box": box, "bic": box_in_crop, "fsize": (fw, fh),
                                 "ctx": ctx_jpg.tobytes()})
                if not need:
                    break
            if not need:
                break
        kept = stratified_take(kept, args.per_source, lambda k_: score_of(k_["c"]), weights, rng)
        if args.preview:
            print(line + f" -> {dups} near-identical and {looks} look-alikes dropped -> {len(kept)} would be saved")
            if clip is not None:
                print("    look-alikes at --same-look: " + ", ".join(
                    f"{lv:.2f}: {count_repeats(before, embs, lv)}" for lv in LOOK_LEVELS) + f"  (of {len(embs)})")
            continue
        hist, saved = [0] * len(BINS), 0
        for k, item in enumerate(sorted(kept, key=lambda k_: k_["fid"])):
            fid, c, crop = item["fid"], item["c"], item["crop"]
            cname = f"{safe_name(name)}_{fid:06d}_{k:03d}"
            while cname in known:                                  # a name taken by a different box: take the next free one
                k += 1000
                cname = f"{safe_name(name)}_{fid:06d}_{k:03d}"
            ok_crop = imwrite_u(os.path.join(args.dir, "crops", cname + ".jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
            try:
                with open(os.path.join(args.dir, "context", cname + ".jpg"), "wb") as f:
                    f.write(item["ctx"])
                ok_ctx = True
            except OSError:
                ok_ctx = False
            if not (ok_crop and ok_ctx):
                failed += 1                                        # not saved: don't list a crop that has no picture
                continue
            saved += 1
            meta["entries"].append({"name": cname, "source": name, "frame": int(fid), "box": [int(v) for v in item["box"]],
                                    "frame_size": [int(item["fsize"][0]), int(item["fsize"][1])],
                                    "box_in_crop": [int(v) for v in item["bic"]],
                                    "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
                                    "yolo": round(c["y"], 4), "anime": round(c["a"], 4)})
            known.add(cname)
            seen_boxes.add((name, int(fid), tuple(int(v) for v in item["box"])))
            for bi, (lo, hi) in enumerate(BINS):
                hist[bi] += lo <= score_of(c) < hi
        added += saved
        print(line + f" -> {dups} near-identical and {looks} look-alikes dropped -> {saved} saved "
              f"(detector score {', '.join(f'{lo:.2f}-{min(hi, 1):.2f}: {n}' for (lo, hi), n in zip(BINS, hist))})")
        save_meta(meta_path, meta)                                 # after every source: stopping early loses nothing
    if args.preview:
        print("\npreview only: nothing saved.")
        return
    save_meta(meta_path, meta)
    if failed:
        print(f"WARNING: {failed} crops could not be saved (disk full, or the dataset folder is not writable)")
    print(f"\n{added} crops added; {len(meta['entries'])} in {args.dir} (about {added // 60 + 1} minutes to label the new ones)."
          f"\nNext: python -m screenblur label" + ("" if args.dir == paths.DATASET else f" --dir \"{args.dir}\""))


if __name__ == "__main__":
    main()
