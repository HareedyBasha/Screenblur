"""Replays a recording through the real pipeline, offline, and reports what flickers.

Record on the live program: press RECORD_KEY (ctrl+alt+r) to start and again to stop (or let it stop by itself after
RECORD_MAX_S). Press MARK_KEY (ctrl+alt+m) while recording whenever you see something wrong; the cursor position
is saved with the mark. Recordings are saved in recordings/<time>/.

    python -m screenblur replay recordings\\20261220_213000
    python -m screenblur replay recordings\\20261220_213000 --set CONF=0.35 --set UNCERTAIN_Z=0.3
    python -m screenblur replay recordings\\20261220_213000 --sweep UNCERTAIN_Z=0,0.3,0.6,1.0
    python -m screenblur replay recordings\\20261220_213000 --verbose          (list every dropout and flip)

It runs the same code as blur.py frame by frame (Pipeline.process_frame, the anime and scan steps and the face / body
checks), on a virtual clock, so the same recording always gives the same numbers: change a setting, run again, and
compare. Two things differ from live use: the face and body checks finish a fixed time after they start
(--worker-latency, default 0.10 s) instead of when the CPU gets to them, and the overlay isn't drawn.

What it reports:
  dropouts       a blur box vanished and the blur came back on the same spot within 3 s (the flashing you see)
  flips          a person's decision changed (blur <-> clear)
  first decision how long a new person waited for its first blur / clear decision
  tracks created more than the number of people means identities were lost and rebuilt
"""
import argparse
import ast
import json
import os
import sys

import cv2


from screenblur.clock import VirtualClock
from screenblur.clock import use as use_clock
from screenblur.offline.runner import run_check
from screenblur import settings as cfg
from screenblur.core import fusion as fusion_mod
from screenblur.core import geometry as geometry_mod
from screenblur.live import pipeline as pipeline_mod
from screenblur.models import loader as loader_mod


def load_recording(folder):
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    wins = meta.get("windows")
    meta["windows"] = None if wins is None else [tuple(w) for w in wins]
    return meta


def run_once(folder, meta, models, overrides, latency, quiet=False):
    person_sess, face_stages, body, scan_stage, anime = models
    saved = {k: getattr(cfg, k) for k in overrides}
    for k, v in overrides.items():
        setattr(cfg, k, v)
    clock = VirtualClock()
    flags = (cfg.TIMING, cfg.DEBUG_RAW, cfg.DEBUG_FLIPS)
    use_clock(clock)
    cfg.TIMING, cfg.DEBUG_RAW, cfg.DEBUG_FLIPS = False, False, False
    try:
        pl = pipeline_mod.Pipeline(person_sess, face_stages, body, scan_stage, lambda payload: None, anime, start=False)
        pl.reveal = True                                  # no patches: only the decisions matter
        pl.windows = meta["windows"]
        stage = face_stages[0]
        pending = []                                      # (due, kind, track, frame): checks still 'running'
        times = meta["times"]
        n = len(times)
        base = 1000.0
        dropouts, flips = [], []
        ghosts = []                                       # (box, frame, time): blur that vanished
        prev_blur = []
        last_dec, seen, born_at, decided_at = {}, {}, {}, {}
        mark_info = {}
        marks = {m["frame"]: m for m in meta.get("marks", [])}
        blurred_frames = 0
        for i in range(n):
            clock.t = base + times[i]
            img = cv2.imread(os.path.join(folder, f"{i:06d}.jpg"))
            if img is None:
                continue
            frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pl.process_frame(frame, clock.t)
            # what the background threads would have done meanwhile
            if pl.anime is not None:
                pl.anime_step(frame)
            if scan_stage is not None:
                pl.scan_step(scan_stage, frame)
            still = []
            for due, kind, t, fr in pending:
                if due > clock.t:
                    still.append((due, kind, t, fr))
                    continue
                run_check(kind, t, fr, stage, pl.body, clock)
            pending = still
            while len(pending) < max(1, cfg.FACE_WORKERS):
                kind, t = pl.claim_work()
                if t is None:
                    break
                pending.append((clock.t + latency, kind, t, frame))
            # --- bookkeeping for the report
            cur = [tuple(b) for b in pl.last_blur]
            blurred_frames += bool(cur)
            for b in prev_blur:
                if not any(geometry_mod.iou(b, c) >= 0.3 for c in cur):
                    ghosts.append((b, i, clock.t))
            alive = []
            for g in ghosts:
                back = next((c for c in cur if geometry_mod.iou(g[0], c) >= 0.3), None)
                if back is not None:
                    dropouts.append({"frame": g[1], "back": i, "seconds": clock.t - g[2], "box": g[0]})
                elif clock.t - g[2] <= 3.0:
                    alive.append(g)
            ghosts = alive
            prev_blur = cur
            for t in pl.tracks + pl.face_tracks:
                key = id(t)
                if key not in seen:
                    seen[key] = t
                    born_at[key] = clock.t
                    if t.decision is not None:
                        decided_at[key] = clock.t
                if t.decision is not None:
                    if key not in decided_at:
                        decided_at[key] = clock.t
                    prev = last_dec.get(key)
                    if prev is not None and prev != t.decision:
                        flips.append({"frame": i, "box": tuple(t.box), "to": "BLUR" if t.decision else "clear",
                                      "why": fusion_mod.describe(t)})
                    last_dec[key] = t.decision
            if i in marks:
                cx, cy = marks[i]["cursor"]
                best = None
                for t in pl.tracks + pl.face_tracks:
                    x, y, w, h = t.box
                    d = max(x - cx, 0, cx - (x + w)) ** 2 + max(y - cy, 0, cy - (y + h)) ** 2
                    if best is None or d < best[0]:
                        best = (d, t)
                if best is not None and best[0] < 250 ** 2:
                    t = best[1]
                    mark_info[i] = f"nearest person: {'BLUR' if t.decision else 'clear' if t.decision is not None else 'undecided'}"\
                                   f"{' (held)' if t.miss else ''} | {fusion_mod.describe(t)}"
                else:
                    mark_info[i] = "no person near the cursor in the pipeline (not detected, or not tracked)"
            if not quiet and i and i % 100 == 0:
                print(f"  ... {i}/{n} frames", flush=True)
        delays = [(decided_at[k] - born_at[k]) * 1000 for k in decided_at]
        undecided = sum(1 for k in seen if k not in decided_at)
        return {"frames": n, "seconds": times[-1] - times[0] if n > 1 else 0.0, "dropouts": dropouts, "flips": flips,
                "delays": delays, "undecided": undecided, "tracks": len(seen), "blurred_frames": blurred_frames,
                "marks": marks, "mark_info": mark_info, "times": times}
    finally:
        use_clock(None)
        cfg.TIMING, cfg.DEBUG_RAW, cfg.DEBUG_FLIPS = flags
        for k, v in saved.items():
            setattr(cfg, k, v)


def summary_line(r):
    lost = sum(d["back"] - d["frame"] for d in r["dropouts"])
    d = r["delays"]
    return (len(r["dropouts"]), lost, len(r["flips"]), r["tracks"],
            (sum(d) / len(d)) if d else 0.0, max(d) if d else 0.0)


def report(r, name, verbose):
    t = r["times"]
    print(f"\n{name}: {r['frames']} frames, {r['seconds']:.1f} s, blur on in {r['blurred_frames']} frames")
    nd, lost, nf, tracks, avg, mx = summary_line(r)
    print(f"  dropouts: {nd} (blur vanished and came back; {lost} frames without blur in total, longest "
          f"{max([d['seconds'] for d in r['dropouts']], default=0.0):.2f} s)")
    print(f"  decision flips: {nf}")
    print(f"  first decision of a new person: avg {avg:.0f} ms, max {mx:.0f} ms"
          f"{'' if not r['undecided'] else f' ({r['undecided']} never decided)'}")
    print(f"  tracks created: {tracks}  (more than the number of people = identities lost and rebuilt)")
    if verbose:
        for d in r["dropouts"]:
            print(f"    dropout at {t[d['frame']]:.2f} s for {d['seconds']:.2f} s, box {d['box']}")
        for f in r["flips"]:
            print(f"    flip at {t[f['frame']]:.2f} s -> {f['to']} at {f['box']} | {f['why']}")
    for fr, m in sorted(r["marks"].items()):
        lo, hi = t[fr] - 1.0, t[fr] + 1.0
        near_d = [d for d in r["dropouts"] if lo <= t[d["frame"]] <= hi]
        near_f = [f for f in r["flips"] if lo <= t[f["frame"]] <= hi]
        print(f"  MARK at {t[fr]:.2f} s, cursor {tuple(m['cursor'])}: {r['mark_info'].get(fr, '?')}")
        print(f"      within 1 s: {len(near_d)} dropouts, {len(near_f)} flips")
        for f in near_f:
            print(f"      flip at {t[f['frame']]:.2f} s -> {f['to']} | {f['why']}")


def parse_value(v):
    try:
        return ast.literal_eval(v)
    except Exception:
        return v


def main():
    ap = argparse.ArgumentParser(description="Replay a recording through the pipeline and report flicker.")
    ap.add_argument("folder", help="a folder made by the record hotkey (recordings/<time>)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a setting of blur.py for this run (repeatable)")
    ap.add_argument("--sweep", metavar="NAME=V1,V2,...", help="run once per value and print a comparison table")
    ap.add_argument("--worker-latency", type=float, default=0.10,
                    help="seconds a face / body check takes to finish (default 0.10)")
    ap.add_argument("--config", help="settings file to start from (default: user/config.json if it exists)")
    ap.add_argument("--verbose", action="store_true", help="list every dropout and flip")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(args.folder, "meta.json")):
        sys.exit(f"{args.folder} has no meta.json: record with the record hotkey first")
    meta = load_recording(args.folder)
    overrides = {}
    for item in args.set:
        k, _, v = item.partition("=")
        if not hasattr(cfg, k):
            sys.exit(f"blur.py has no setting {k}")
        overrides[k] = parse_value(v)
    for k, v in overrides.items():          # MODEL and the device settings are read while the models load
        setattr(cfg, k, v)
    print("loading models ...")
    models = loader_mod.load_models()
    name = os.path.basename(os.path.normpath(args.folder))
    if args.sweep:
        k, _, vals = args.sweep.partition("=")
        if not hasattr(cfg, k):
            sys.exit(f"blur.py has no setting {k}")
        rows = []
        for v in vals.split(","):
            print(f"running {k} = {v} ...")
            r = run_once(args.folder, meta, models, {**overrides, k: parse_value(v)}, args.worker_latency, quiet=True)
            rows.append((v, summary_line(r)))
        print(f"\n{name}  (sweep of {k}; worker latency {args.worker_latency * 1000:.0f} ms)")
        print(f"{k:>16} | dropouts | frames lost | flips | tracks | first decision avg / max ms")
        for v, (nd, lost, nf, tr, avg, mx) in rows:
            print(f"{v:>16} | {nd:>8} | {lost:>11} | {nf:>5} | {tr:>6} | {avg:>8.0f} / {mx:.0f}")
        return
    r = run_once(args.folder, meta, models, overrides, args.worker_latency)
    report(r, name + (f"  {overrides}" if overrides else ""), args.verbose)


if __name__ == "__main__":
    main()
