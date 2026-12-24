"""Step 2 of the tuning workflow: label the crops that collect.py saved. One key per crop.

    python -m screenblur label                      (labels the crops that have no label yet)
    python -m screenblur label --show all           (go through everything again, to fix mistakes)
    python -m screenblur label --show W             (only the crops labeled W, to double-check them)
    python -m screenblur label --source XBox Steam  (only the crops from these sources)
    python -m screenblur label --mistakes           (check what tune got wrong; C confirms a label)
    python -m screenblur label --higher-than 0.9    (only crops the program finds likely to be a woman)
    python -m screenblur label --lower-than 0.3     (only crops it finds unlikely to be one)

For each crop you see the crop itself (what the program judges) and, on the right, the whole frame with the box
outlined in yellow (to judge hard ones: armor, busts, people in the background).

  W   a woman (or a female character): blur her
  M   any other person (a man, a boy, a child, ...): do NOT blur
  N   not a person at all (text, car, logo, UI, scenery, a part of a body, an animal ...): do NOT blur
  U   unsure / can't tell: skipped by the tuner (use it rather than guessing)
  Z or Backspace   undo the last label        A / left arrow   back        D / right arrow / Space   forward without labeling
  Q or Esc   save and quit (every label is saved at once, so you can stop any time and continue later)

PAUSING AND RESUMING: just quit and start it again later; it shows only the crops that still have no label, in the same
order, so it continues where you stopped. Quit by Q, Esc, closing the window or even a crash: nothing is lost (at most the
last key). Collecting more crops later with collect.py is fine too; your labels stay and only the new crops appear.
Good habits for a big job: label in sessions of a few hundred (python -m screenblur label --limit 300 stops by itself), and run
tune.py from time to time on what you have: crops without a label are simply ignored, and since the order mixes all
sources, any part of the job is a fair sample of the whole.

Define W the way you want the program to behave: e.g. if an armored character that looks like a woman should be
blurred, label it W; if it shouldn't, M. The tuner learns your rule, so be consistent. Boxes that cover only part of a
person (a hand, a head cut off by the frame) are N unless you would want that box blurred.

Labels are stored in dataset\\labels.json. Aim for a few hundred labels with a good number of each of W, M and N
(the tuner prints how many it has), from several different games / sources.
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

from screenblur import paths


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works for paths with characters outside the Windows code page (OpenCV's own can't)."""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None

KEYS = {ord("w"): "W", ord("W"): "W", ord("m"): "M", ord("M"): "M", ord("n"): "N", ord("N"): "N",
        ord("u"): "U", ord("U"): "U"}
UNDO = {ord("z"), ord("Z"), 8}
BACK = {ord("a"), ord("A"), 2424832, 65361, 81}
FWD = {ord("d"), ord("D"), ord(" "), 2555904, 65363, 83}
QUIT = {ord("q"), ord("Q"), 27}
COLORS = {"W": (90, 90, 255), "M": (255, 160, 60), "N": (140, 140, 140), "U": (60, 200, 255)}
NAMES = {"W": "WOMAN - blur", "M": "OTHER PERSON - no blur", "N": "NOT A PERSON - no blur", "U": "UNSURE - skipped"}


class LabelStore:
    def __init__(self, path):
        self.path = path
        self.labels = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.labels = json.load(f)

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.labels, f, indent=0)
        os.replace(tmp, self.path)

    def set(self, name, label):
        if label is None:
            self.labels.pop(name, None)
        else:
            self.labels[name] = label
        self.save()

    def counts(self):
        c = {k: 0 for k in "WMNU"}
        for v in self.labels.values():
            c[v] = c.get(v, 0) + 1
        return c


def round_robin(entries, seed=0):
    """Shuffle, but interleave the sources so every game / source gets labeled from the start."""
    rng = random.Random(seed)
    by = {}
    for e in entries:
        by.setdefault(e["source"], []).append(e)
    for v in by.values():
        rng.shuffle(v)
    out, lists = [], list(by.values())
    while any(lists):
        for v in lists:
            if v:
                out.append(v.pop())
    return out


def move_unlabeled(folder, entries, labels):
    """Move the pictures of unlabeled crops to <folder>/removed (nothing is deleted). Returns how many crops moved."""
    moved = 0
    for sub in ("crops", "context"):
        dest = os.path.join(folder, "removed", sub)
        os.makedirs(dest, exist_ok=True)
        for e in entries:
            path = os.path.join(folder, sub, e["name"] + ".jpg")
            if e["name"] not in labels and os.path.exists(path):
                os.replace(path, os.path.join(dest, e["name"] + ".jpg"))
                moved += sub == "crops"
    return moved


def fit(img, height, max_w):
    h, w = img.shape[:2]
    s = min(height / h, max_w / w)
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


class Labeler:
    def __init__(self, folder, entries, store, show="unlabeled", seed=0, mistakes=None):
        self.folder, self.store = folder, store
        self.session = 0                                    # labels given in this session
        by_name = {e["name"]: e for e in entries}
        # one fixed shuffled order of ALL crops, filtered: so after a pause the rest comes in the order it would have
        # had, however many are already labeled
        self.order = [e for e in round_robin(entries, seed) if self.wanted(e["name"], show) and
                      os.path.exists(os.path.join(folder, "crops", e["name"] + ".jpg"))]   # no picture, nothing to judge
        self.pos = 0
        self.history = []                                   # (name, label before, confirmation before), for undo
        self.mistakes = None                                # {name: entry of mistakes.json} in --mistakes mode
        if mistakes is not None:
            path = os.path.join(folder, "confirmed.json")
            self.confirmed = LabelStore(path)               # same file format as the labels
            # worst first; not the ones already confirmed, or relabeled since tune ran
            todo = [m for m in mistakes if store.labels.get(m["name"]) == m["label"]
                    and self.confirmed.labels.get(m["name"]) != m["label"]]
            self.mistakes = {m["name"]: m for m in todo}
            self.order = [by_name[m["name"]] for m in todo if m["name"] in by_name and
                          os.path.exists(os.path.join(folder, "crops", m["name"] + ".jpg"))]
        self.total = len(entries)
        self.by_name = by_name

    def wanted(self, name, show):
        lab = self.store.labels.get(name)
        return lab is None if show == "unlabeled" else (show == "all" or lab == show)

    def current(self):
        return self.order[self.pos] if 0 <= self.pos < len(self.order) else None

    def render(self, H=560):
        e = self.current()
        if e is None:
            img = np.zeros((220, 700, 3), np.uint8)
            cv2.putText(img, "nothing left to label - press Q", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            return img
        crop = imread_u(os.path.join(self.folder, "crops", e["name"] + ".jpg"))
        ctx = imread_u(os.path.join(self.folder, "context", e["name"] + ".jpg"))
        crop = np.zeros((64, 64, 3), np.uint8) if crop is None else crop
        ctx = np.zeros((64, 64, 3), np.uint8) if ctx is None else ctx
        left, right = fit(crop, H, 520), fit(ctx, H, 960)
        body = np.full((H, left.shape[1] + right.shape[1] + 30, 3), 30, np.uint8)
        body[:left.shape[0], 10:10 + left.shape[1]] = left
        body[:right.shape[0], 20 + left.shape[1]:20 + left.shape[1] + right.shape[1]] = right
        lab = self.store.labels.get(e["name"])
        c = self.store.counts()
        head = np.full((56 if self.mistakes is None else 80, body.shape[1], 3), 20, np.uint8)
        if self.mistakes is not None:
            m = self.mistakes[e["name"]]
            why = "not detected" if m["p"] is None else f"woman score {m['p']:.2f}"
            cv2.putText(head, f"{m['kind'].upper()} ({why}).  Press the right label, or C to confirm the current one",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
        cv2.putText(head, f"{self.pos + 1}/{len(self.order)}  {e['source']}  frame {e['frame']}  "
                          f"detector: yolo {e['yolo']:.2f} anime {e['anime']:.2f}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        cv2.putText(head, f"labeled: W {c['W']}  M {c['M']}  N {c['N']}  U {c['U']}   of {self.total}   (this session: {self.session})",
                    (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        if lab:
            cv2.putText(head, NAMES[lab], (body.shape[1] - 330, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLORS[lab], 2)
        foot = np.full((34, body.shape[1], 3), 20, np.uint8)
        cv2.putText(foot, "W woman   M other person   N not a person   U unsure   Z undo   A/D back/forward   Q quit",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        return np.vstack([head, body, foot])

    def handle(self, key):
        """Returns False when the session should end."""
        if key in QUIT:
            return False
        e = self.current()
        confirm = self.mistakes is not None and key in (ord("c"), ord("C"))
        if (key in KEYS or confirm) and e is not None:
            name = e["name"]
            label = self.store.labels.get(name) if confirm else KEYS[key]
            before = None
            if self.mistakes is not None:
                before = self.confirmed.labels.get(name)
                self.confirmed.set(name, label)
            self.history.append((name, self.store.labels.get(name), before))
            self.store.set(name, label)
            self.session += 1
            self.pos += 1
        elif key in UNDO and self.history:
            name, label, before = self.history.pop()
            self.store.set(name, label)                     # back to what it was, not just removed
            if self.mistakes is not None:
                self.confirmed.set(name, before)
            self.session = max(0, self.session - 1)
            self.pos = max(0, next((i for i, x in enumerate(self.order) if x["name"] == name), self.pos))
        elif key in BACK:
            self.pos = max(0, self.pos - 1)
        elif key in FWD:
            self.pos = min(len(self.order), self.pos + 1)
        return True


def main():
    ap = argparse.ArgumentParser(description="Label crops with one key each.")
    ap.add_argument("--dir", default=paths.DATASET)
    ap.add_argument("--show", default="unlabeled", choices=["unlabeled", "all", "W", "M", "N", "U"])
    ap.add_argument("--mistakes", action="store_true", help="only the crops the last tune run got wrong")
    ap.add_argument("--source", nargs="+", help="only crops from these sources (video or folder names)")
    ap.add_argument("--higher-than", type=float, help="only crops with a woman probability above this (0 to 1)")
    ap.add_argument("--lower-than", type=float, help="only crops with a woman probability below this (0 to 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="stop by itself after labeling this many crops (a session)")
    ap.add_argument("--drop-missing", action="store_true",
                    help="remove entries (and their labels) whose crop picture is missing, then exit")
    ap.add_argument("--remove-unlabeled", action="store_true",
                    help="move unlabeled crops to <dir>\\removed, drop them and any missing ones from the list, then exit")
    args = ap.parse_args()
    meta_path = os.path.join(args.dir, "meta.json")
    if not os.path.exists(meta_path):
        crops = os.path.join(args.dir, "crops")
        n = len(os.listdir(crops)) if os.path.isdir(crops) else 0
        sys.exit(f"no {meta_path}: run python -m screenblur collect first" + (
            f" (the folder has {n} crop pictures but no list of them: collect was stopped before it finished)" if n else ""))
    with open(meta_path) as f:
        meta = json.load(f)
    entries = meta["entries"]
    store = LabelStore(os.path.join(args.dir, "labels.json"))
    gone = [e for e in entries if not os.path.exists(os.path.join(args.dir, "crops", e["name"] + ".jpg"))]
    if args.remove_unlabeled:
        if not store.labels:
            sys.exit("nothing is labeled yet, so this would remove every crop: stopped")
        print(f"{move_unlabeled(args.dir, entries, store.labels)} unlabeled crops moved to {os.path.join(args.dir, 'removed')}")
        gone = [e for e in entries if not os.path.exists(os.path.join(args.dir, "crops", e["name"] + ".jpg"))]
    if args.drop_missing or args.remove_unlabeled:
        if not gone:
            sys.exit("nothing to drop: every entry has its picture")
        names = {e["name"] for e in gone}
        meta["entries"] = [e for e in entries if e["name"] not in names]
        tmp = meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f)
        os.replace(tmp, meta_path)
        n_lab = sum(1 for n in names if n in store.labels)
        for n in names:
            store.labels.pop(n, None)
        store.save()
        sys.exit(f"dropped {len(gone)} entries without a picture ({n_lab} of them had labels), from: "
                 + ", ".join(sorted({e["source"] for e in gone}))
                 + "\nCollect those sources again: python -m screenblur collect <video>")
    if gone:
        print(f"note: {len(gone)} entries have no crop picture and are skipped "
              f"(python -m screenblur label --drop-missing removes them; labels made without a picture mean nothing).")
    if os.path.exists(store.path):                           # one safety copy per start
        import shutil
        shutil.copy2(store.path, os.path.join(args.dir, "labels.backup.json"))
    mistakes = None
    if args.mistakes:
        path = os.path.join(args.dir, "mistakes.json")
        if not os.path.exists(path):
            sys.exit(f"no {path}: run python -m screenblur tune first")
        with open(path, encoding="utf-8") as f:
            mistakes = json.load(f)
    lb = Labeler(args.dir, entries, store, args.show, args.seed, mistakes)
    if args.source:
        known = {e["source"].lower() for e in entries}
        wanted = {s.lower() for s in args.source}
        if wanted - known:
            left = {}
            for e in entries:
                left[e["source"]] = left.get(e["source"], 0) + (e["name"] not in store.labels)
            sys.exit("no such source: " + ", ".join(sorted(wanted - known)) + "\nsources (unlabeled crops):\n"
                     + "\n".join(f"  {s} ({n})" for s, n in sorted(left.items())))
        lb.order = [e for e in lb.order if e["source"].lower() in wanted]
    if lb.order and (args.higher_than is not None or args.lower_than is not None):
        from screenblur.tuning import tune                  # loads the models, so only when asked for
        probs = tune.woman_probabilities(args.dir, lb.order)
        lo = -1.0 if args.higher_than is None else args.higher_than
        hi = 2.0 if args.lower_than is None else args.lower_than
        unread = sum(1 for e in lb.order if e["name"] not in probs)
        lb.order = [e for e in lb.order if e["name"] in probs and lo < probs[e["name"]] < hi]
        if unread:
            print(f"{unread} crops have no face or body reading, so they are not included")
    done = sum(store.counts().values())
    print(f"{'resuming: ' if done else ''}{len(entries)} crops, {done} labeled, {len(lb.order)} to go"
          f"{f' (this session stops after {args.limit})' if args.limit else ''}. "
          f"Keys: W woman, M other person, N not a person, U unsure, Z undo, Q quit.")
    cv2.namedWindow("label", cv2.WINDOW_AUTOSIZE)
    while True:
        cv2.imshow("label", lb.render())
        key = cv2.waitKeyEx(0)
        if not lb.handle(key):
            break
        if args.limit and lb.session >= args.limit:
            print(f"session limit of {args.limit} reached")
            break
    cv2.destroyAllWindows()
    c = store.counts()
    left = sum(1 for e in entries if e["name"] not in store.labels)
    by_src = {}
    for e in entries:
        if e["name"] in store.labels:
            by_src[e["source"]] = by_src.get(e["source"], 0) + 1
    print(f"saved ({lb.session} labeled this session). total: W {c['W']}  M {c['M']}  N {c['N']}  U {c['U']};  {left} crops still to go")
    if len(by_src) > 1:
        print("labels per source: " + ", ".join(f"{k} {v}" for k, v in sorted(by_src.items())))
    if min(c["W"], c["M"] + c["N"]) < 30:
        print("note: tune works best with at least ~50 labels of W and ~50 of M + N together, from several sources.")


if __name__ == "__main__":
    main()
