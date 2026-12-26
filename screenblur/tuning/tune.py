"""Step 3 of the tuning workflow: find the settings that match YOUR labels best, and write them to a config file.

    python -m screenblur tune                          (the normal run; a few minutes)
    python -m screenblur tune --budget thorough        (more search; takes longer)
    python -m screenblur tune --fp-weight 2            (a false blur costs twice as much as a missed woman)
    python -m screenblur tune --verify                 (only check that the fast evaluator agrees with blur.py's own code)

Needs the dataset made by collect.py and label.py (dataset\\crops, meta.json, labels.json), and the same model files
as blur.py. It writes user\\config.tuned.json; to use it, copy it over user\\config.json (or start the program with
--config user\\config.tuned.json), and replay / eval tools read it the same way.

HOW IT WORKS (the short version; the README has the long one)

1. The slow part, once. For every labeled crop it runs the face model and CLIP and stores their raw outputs
   (dataset\\features.npz; delete it, or change a model, and it is rebuilt). Everything blur.py then does with
   those outputs (the thresholds, how face / body / style / gear / person-gate evidence is combined, the dead
   zones, the detector confidences) is plain arithmetic, so a complete candidate configuration can be scored on
   all crops in about a millisecond. That is what makes a proper search possible.

2. What is scored. A crop counts as "blurred" if the detector would have boxed it under the candidate CONF /
   ANIME_CONF *and* blur.py's decision says blur. A woman (W) should be blurred; M and N should not. Score =
       blur rate on W  -  fp_weight * (false-blur rate on M and N)
   with every class counting by its rate, not its size, so 500 easy M crops can't drown 40 hard W crops. A small
   second term rewards decisions that are made with margin (not hanging on a hair), and a tiny pull toward your
   current settings breaks ties.

3. The search (the objective is a staircase with many plateaus, so plain hill climbing and gradients fail):
     a. Latin-hypercube sampling of the whole space, to see where the good regions are;
     b. several CMA-ES runs (a strong derivative-free optimizer; it only needs the ranking of candidates) from
        the best samples and from your current settings, with restarts;
     c. a plateau-centering polish: each setting is scanned alone and moved to the CENTER of its widest
        best plateau, not to its edge, so the result isn't balanced on a knife edge;
     d. pruning: every setting whose change doesn't matter is put back to your current value, so the config
        changes as little as possible.

4. How much to believe it. Crops of one source (game, video) are always kept together, and the whole search is
   repeated on part of the sources and tested on the rest (cross-validation). The "honest" number it prints is that
   out-of-sample result, with a bootstrap confidence interval and the chance that the tuned settings really beat
   your current ones. It also checks that small nudges of the final settings don't change the result much, lists
   what each changed setting is worth, and lists the crops it still gets wrong (often a wrong label).
"""
import argparse
import datetime
import json
import math
import os
import shutil
import sys
import time

import numpy as np


from screenblur import paths
from screenblur import stats
from screenblur.core import classifier, combine
from screenblur.core.combine import logit, sig
from screenblur import settings as cfg
from screenblur.core import fusion as fusion_mod
from screenblur.core import sections as sections_mod
from screenblur.core import track as track_mod
from screenblur.models import clip as clip_mod
from screenblur.models import face as face_mod

KFACES = 4                                  # faces kept per crop
LAB = {"W": 0, "M": 1, "N": 2}

# name, low, high, kind, log-scale. Everything here acts after the models have produced their outputs, or is a
# detector confidence that is checked against the scores collect.py stored.
SPACE = [
    ("CONF", 0.05, 0.80, "float", False),
    ("ANIME_CONF", 0.05, 0.80, "float", False),
    ("FACE_CONF", 0.20, 0.90, "float", False),
    ("MIN_FACE_PX", 12, 64, "int", False),
    ("BODY_MIN_PX", 32, 160, "int", False),
    ("BLUR_THRESHOLD", 0.20, 0.80, "float", False),
    ("BODY_WEIGHT", 0.10, 4.0, "float", True),
    ("BODY_VIS_BUST", 1.5, 4.5, "float", False),
    ("BODY_VIS_FULL", 4.5, 10.0, "float", False),
    ("BODY_MIN_W", 0.0, 1.0, "float", False),
    ("UNCERTAIN_Z", 0.0, 1.5, "float", False),
    ("UNCERTAIN_Z_FACE", 0.0, 1.0, "float", False),
    ("CLIP_SCALE", 8.0, 100.0, "float", True),
    ("STYLE_MIN_P", 0.30, 0.90, "float", False),
    ("STYLE_FULL_P", 0.50, 0.99, "float", False),
    ("STYLE_FACE_CUT", 0.0, 0.99, "float", False),
    ("GEAR_BIAS", -4.0, 4.0, "float", False),
    ("PERSON_GATE_MIN", 0.0, 1.0, "float", False),
    ("PERSON_GATE_LO", 0.0, 0.8, "float", False),
    ("PERSON_GATE_HI", 0.2, 1.0, "float", False),
    ("BODY_W_CHEST", 0.0, 3.0, "float", False),
    ("BODY_W_STOMACH", 0.0, 3.0, "float", False),
    ("BODY_W_WAIST", 0.0, 3.0, "float", False),
    ("BODY_W_THIGH", 0.0, 3.0, "float", False),
    ("BODY_W_KNEE", 0.0, 3.0, "float", False),
    ("BLUR_UNKNOWN", 0, 1, "bool", False),
    ("PERSON_VETO", 0.0, 0.6, "float", False),          # never above 0.6: that would drop likely people
    ("SECOND_FACE_SHARE", 0.2, 1.0, "float", False),
    ("PART_VETO", 0.30, 1.0, "float", False),            # 1.0 = rejects nothing
]
SECTION_PARAMS = [n for n in [x[0] for x in SPACE] if n.startswith("BODY_W_")]
NAMES = [s[0] for s in SPACE]
BUDGETS = {   # lhs samples, cma runs, evals per run, cv: lhs, runs, evals
    "quick": (2000, 3, 4000, 600, 1, 2500),
    "normal": (6000, 6, 8000, 1500, 2, 4000),
    "thorough": (15000, 10, 16000, 3000, 3, 8000),
}


# ============================================================== the data
class Data:
    FIELDS = ["lab", "grp", "ysc", "asc", "wb", "hb", "cw", "ch", "hw", "hh", "fdet", "fw", "fh", "fp",
              "f0", "f1", "g", "ds", "dp", "sec_f0", "sec_f1", "sec_g", "sec_cov", "sec_emb", "corr", "person", "part"]

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.n = len(self.lab)
        nsec = len(sections_mod.SECTION_KEYS)
        if not hasattr(self, "part"):
            self.part = np.zeros(self.n)
        for k in ("sec_f0", "sec_f1", "sec_g", "sec_cov"):          # no section data: all zero (sections unused)
            if not hasattr(self, k):
                setattr(self, k, np.zeros((self.n, nsec)))
        if not hasattr(self, "corr"):                              # the classifier's log-odds; zero without one
            self.corr = np.zeros(self.n)
        if not hasattr(self, "person"):                            # the person check's p; 1 = no check
            self.person = np.ones(self.n)
        if not hasattr(self, "has_person"):
            self.has_person = False
        if not hasattr(self, "sec_emb"):
            self.sec_emb = np.zeros((self.n, nsec, 1), np.float32)

    def subset(self, idx):
        kw = {k: getattr(self, k)[idx] for k in self.FIELDS + ["names", "emb"] if hasattr(self, k)}
        kw.update(has_gear=self.has_gear, has_style=self.has_style, has_pres=self.has_pres, has_person=self.has_person,
                  anime_used=self.anime_used, group_names=self.group_names)
        return Data(**kw)

def imread_u(path):
    """cv2.imread that also works for paths with characters outside the Windows code page (OpenCV's own can't)."""
    import cv2
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def feature_signature(body):
    st = lambda p: os.stat(p).st_mtime_ns if os.path.exists(p) else 0
    return json.dumps({"hf": cfg.HEAD_FRACTION, "views": 1, "clip": st(cfg.CLIP_IMAGE_MODEL),
                       "prompts": st(cfg.CLIP_PROMPTS), "gear": body.gear is not None,
                       "style": body.style is not None, "pres": bool(body.has_presence), "v": 3,
                       "sec": [cfg.BODY_SECTION_EDGES, cfg.SECTION_FACE_CONF, cfg.SECTION_MIN_COV, cfg.SECTION_PAD]})


def extract_features(folder, entries, face, body, cache_name="features.npz"):
    """Run the face model and CLIP on every crop once; cache the raw outputs."""
    import cv2
    cache_path = os.path.join(folder, cache_name)
    sig_now = feature_signature(body)
    cache = {}
    if os.path.exists(cache_path):
        try:
            c = np.load(cache_path, allow_pickle=False)
            if str(c["sig"]) == sig_now:
                # read each array once: every c[k] unpacks the whole array again, and c[k][i] keeps that copy alive
                saved = {k: c[k] for k in ["ysc", "asc", "wb", "hb", "cw", "ch", "hw", "hh", "fdet", "fw", "fh", "fp",
                                           "f0", "f1", "g", "ds", "dp", "emb", "sec_f0", "sec_f1", "sec_g", "sec_cov", "sec_emb"]}
                for i, (n, st) in enumerate(zip(c["names"], c["stamps"])):
                    cache[(str(n), int(st))] = {k: a[i] for k, a in saved.items()}
            else:
                print("features: models or settings changed since the cache was made; reading the crops again")
        except Exception:
            pass
    rows, stamps, t0, new = [], [], time.time(), 0
    for k, e in enumerate(entries):
        path = os.path.join(folder, "crops", e["name"] + ".jpg")
        stamp = os.stat(path).st_mtime_ns
        row = cache.get((e["name"], stamp))
        if row is None:
            t_start = time.perf_counter()
            img = imread_u(path)
            h, w = img.shape[:2]
            bx, by, bw, bh = e["box_in_crop"]
            head = np.ascontiguousarray(img[by:by + max(1, int(bh * cfg.HEAD_FRACTION)), bx:bx + bw])
            t_face = time.perf_counter()
            stats.add("crop", "read picture", (t_face - t_start) * 1000)
            faces = face.faces_all(head, 0.2) if head.shape[0] >= 8 and head.shape[1] >= 8 else []
            geom = sections_mod.pick_geom_face(faces)                       # where the body sections are (from the loosest face)
            faces = sorted(faces, key=lambda f: -f[2] * f[3])[:KFACES]
            fa = np.full((5, KFACES), 0.0, np.float64)
            fa[0, :] = -1.0                                           # det score -1 = no face in this slot
            for j, f in enumerate(faces):
                fa[:, j] = [f[5], f[2], f[3], f[4], 0.0]
            rgb = np.ascontiguousarray(img[:, :, ::-1])
            t_clip = time.perf_counter()
            stats.add("crop", "face model", (t_clip - t_face) * 1000)
            emb = body.embed(rgb, views=1)
            t_sec = time.perf_counter()
            stats.add("crop", "CLIP, whole crop", (t_sec - t_clip) * 1000)
            nsec = len(sections_mod.SECTION_KEYS)
            sf0, sf1, sg, scov = np.zeros(nsec), np.zeros(nsec), np.zeros(nsec), np.zeros(nsec)
            semb = np.zeros((nsec, len(emb)), np.float32)
            if geom is not None:                                    # one CLIP pass per section the box reaches
                for k, r0, r1, cov in sections_mod.section_geometry(geom[0], geom[1], bh):
                    sub = rgb[by + r0:by + r1, bx:bx + bw]
                    if sub.shape[0] >= 12 and sub.shape[1] >= 12:
                        se = body.embed(np.ascontiguousarray(sub), views=1)
                        semb[k], scov[k] = se, cov
                        sf0[k], sf1[k] = float(body.cls[0] @ se), float(body.cls[1] @ se)
                        sg[k] = float(body.gear @ se) if body.gear is not None else 0.0
            stats.add("crop", "CLIP, body sections", (time.perf_counter() - t_sec) * 1000)
            gear = float(body.gear @ emb) if body.gear is not None else 0.0
            ds = float(body.style[1] @ emb - body.style[0] @ emb) if body.style is not None else 0.0
            dp = float(body.pres[0] @ emb - body.pres[1] @ emb) if body.has_presence else 0.0
            row = {"ysc": e["yolo"], "asc": e["anime"], "wb": bw, "hb": bh, "cw": w, "ch": h,
                   "hw": head.shape[1], "hh": head.shape[0], "fdet": fa[0], "fw": fa[1], "fh": fa[2], "fp": fa[3],
                   "f0": float(body.cls[0] @ emb), "f1": float(body.cls[1] @ emb), "g": gear, "ds": ds, "dp": dp,
                   "emb": emb, "sec_f0": sf0, "sec_f1": sf1, "sec_g": sg, "sec_cov": scov, "sec_emb": semb}
            stats.add("crop_total", "one crop, all of the above and the prompts", (time.perf_counter() - t_start) * 1000)
            new += 1
        rows.append(row)
        stamps.append(stamp)
        if new and (k + 1) % 25 == 0:
            print(f"  features {k + 1}/{len(entries)}  ({time.time() - t0:.0f} s)", flush=True)
    if new and cfg.TIMING:
        print(stats.table("crop", f"PER CROP, {new} newly read"))
        print(stats.table("crop_total", "PER CROP, TOTAL"))
    if new or not os.path.exists(cache_path):
        out = {"names": np.array([e["name"] for e in entries]), "stamps": np.array(stamps, np.int64),
               "sig": np.array(sig_now)}
        for key in rows[0]:
            out[key] = np.array([r[key] for r in rows])
        names_now = {e["name"] for e in entries}                  # keep what was saved for crops not asked for now
        other = [(k, v) for k, v in cache.items() if k[0] not in names_now]
        if other:
            out["names"] = np.concatenate([out["names"], np.array([k[0] for k, _ in other])])
            out["stamps"] = np.concatenate([out["stamps"], np.array([k[1] for k, _ in other], np.int64)])
            for key in rows[0]:
                out[key] = np.concatenate([out[key], np.array([v[key] for _, v in other])])
        np.savez(cache_path, **out)
        print(f"features: {new} crops read, {len(entries) - new} reused ({time.time() - t0:.0f} s)")
    return rows


def build_data(folder, only_labels=("W", "M", "N"), entries=None, cache_name="features.npz"):
    """The labeled crops and their readings. Or exactly `entries`, labeled or not (their .lab then means nothing)."""
    mp = os.path.join(folder, "meta.json")
    if not os.path.exists(mp):
        crops = os.path.join(folder, "crops")
        n = len(os.listdir(crops)) if os.path.isdir(crops) else 0
        sys.exit(f"no {mp}" + (f": the folder has {n} crop pictures but no list of them, so collect was stopped "
                               f"before it finished writing it. Run python -m screenblur collect again."
                               if n else ": run python -m screenblur collect first (and label after it)"))
    with open(mp) as f:
        meta = json.load(f)
    lp = os.path.join(folder, "labels.json")
    given = entries is not None
    if not given and not os.path.exists(lp):
        sys.exit("no labels.json: run python -m screenblur label first")
    labels = {}
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as f:
            labels = json.load(f)
    if not given:
        entries = [e for e in meta["entries"] if labels.get(e["name"]) in only_labels]
    def has_picture(e):
        p = os.path.join(folder, "crops", e["name"] + ".jpg")
        return os.path.exists(p) and os.path.getsize(p) > 0
    gone = [e for e in entries if not has_picture(e)]
    if gone:
        by_src = {}
        for e in gone:
            by_src[e["source"]] = by_src.get(e["source"], 0) + 1
        print(f"WARNING: {len(gone)} labeled crops have no picture and are skipped: "
              + ", ".join(f"{n} from {s}" for s, n in by_src.items()))
        print("  (collect could not save them, usually because of characters in the video's file name; run  "
              "python -m screenblur label --drop-missing  and collect those sources again)")
        names = {e["name"] for e in gone}
        entries = [e for e in entries if e["name"] not in names]
    c = {k: sum(1 for e in entries if labels.get(e["name"]) == k) for k in "WMN"}
    if given:
        print(f"scoring {len(entries)} crops")
    else:
        print(f"dataset: {len(entries)} labeled crops  (W {c['W']}, M {c['M']}, N {c['N']}; "
              f"{sum(1 for v in labels.values() if v == 'U')} unsure skipped) from "
              f"{len({e['source'] for e in entries})} sources")
    if not given and (c["W"] < 5 or c["M"] + c["N"] < 5):
        sys.exit("need at least a handful of W and of M/N labels (a few dozen each is a start)")
    print("loading models ...")
    t_load = time.perf_counter()
    face = face_mod.FaceStage("cpu", 3)
    cfg.CLIP_VIEWS = 1
    body = clip_mod.make_body_stage()
    if not isinstance(body, clip_mod.ClipStage):
        sys.exit("tune needs the CLIP body stage (python -m screenblur build-clip)")
    if abs(meta.get("head_fraction", cfg.HEAD_FRACTION) - cfg.HEAD_FRACTION) > 1e-9:
        print("warning: HEAD_FRACTION differs from when the crops were collected; it is not tuned")
    stats.add("tune", "load models", (time.perf_counter() - t_load) * 1000)
    with stats.span("tune", "read the crops (cached ones are free)"):
        rows = extract_features(folder, entries, face, body, cache_name)
    groups = sorted({e["source"] for e in entries})
    f = lambda key: np.array([r[key] for r in rows], np.float64)
    d = Data(names=np.array([e["name"] for e in entries]), lab=np.array([LAB.get(labels.get(e["name"]), 0) for e in entries]),
             grp=np.array([groups.index(e["source"]) for e in entries]), emb=np.array([r["emb"] for r in rows]),
             ysc=f("ysc"), asc=f("asc"), wb=f("wb"), hb=f("hb"), cw=f("cw"), ch=f("ch"), hw=f("hw"), hh=f("hh"),
             fdet=f("fdet"), fw=f("fw"), fh=f("fh"), fp=f("fp"), f0=f("f0"), f1=f("f1"), g=f("g"), ds=f("ds"),
             dp=f("dp"), sec_f0=f("sec_f0"), sec_f1=f("sec_f1"), sec_g=f("sec_g"), sec_cov=f("sec_cov"),
             sec_emb=np.array([r["sec_emb"] for r in rows], np.float32), has_gear=body.gear is not None, has_style=body.style is not None,
             has_pres=bool(body.has_presence), anime_used=bool(meta.get("anime_used")), group_names=groups)
    d.corr = classifier_corrections(d, body, honest=True)
    d.person = person_probabilities(d, body, honest=True)
    d.has_person = body.person_head is not None
    if body.part is not None:
        d.part = body.part_p(d.emb)
    return d, body


def woman_probabilities(folder, entries):
    """{crop name: how likely the program, with the current settings, finds it is a woman}. Crops with no face and
    no body reading are left out. Flag memory is not included."""
    data, _ = build_data(folder, entries=entries, cache_name="features_label.npz")
    r = Evaluator(data, fixed_settings()).run({n: getattr(cfg, n) for n in NAMES})
    return {str(n): float(p) for n, p, ok in zip(data.names, r.p, r.has_parts) if ok}


def classifier_corrections(data, body, honest):
    """The classifier's log-odds for every crop (zeros when it is off). honest=True uses, for crops it was trained
    on, the value from a model that never saw their source, so the tuner isn't graded on memorised answers.
    honest=False is exactly what the live program computes, for --verify."""
    model = getattr(body, "classifier", None)
    if not cfg.CLIP_CLASSIFIER or model is None:
        return np.zeros(data.n)
    corr = np.array(model.correction(data.emb), np.float64)
    if honest:
        for i, name in enumerate(data.names):
            corr[i] = model.honest.get(str(name), corr[i])
    return corr


def person_probabilities(data, body, honest):
    """The saved person check's p(person) for every crop (ones when there is none). honest: as for the classifier."""
    model = getattr(body, "person_head", None)
    if model is None:
        return np.ones(data.n)
    z = np.array(model.correction(data.emb), np.float64)
    if honest:
        for i, name in enumerate(data.names):
            z[i] = model.honest.get(str(name), z[i])
    return sig(z)


# ============================================================== the parameter space
class Space:
    def __init__(self, base, active):
        self.base = base
        self.active = [i for i, n in enumerate(NAMES) if n in active]
        self.u0 = np.array([self.enc(i, base[NAMES[i]]) for i in range(len(NAMES))])

    def enc(self, i, v):
        _, lo, hi, kind, log = SPACE[i]
        if kind == "bool":
            return 0.75 if v else 0.25
        v = min(max(float(v), lo), hi)
        return (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo)

    def dec(self, i, u):
        _, lo, hi, kind, log = SPACE[i]
        u = min(max(float(u), 0.0), 1.0)
        if kind == "bool":
            return bool(u >= 0.5)
        v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if log else lo + u * (hi - lo)
        return int(round(v)) if kind == "int" else v

    def full(self, x):
        u = self.u0.copy()
        u[self.active] = x
        return u

    def values(self, u):
        P = {NAMES[i]: self.dec(i, u[i]) if i in self.active else self.base[NAMES[i]] for i in range(len(NAMES))}
        P["BODY_VIS_FULL"] = max(P["BODY_VIS_FULL"], P["BODY_VIS_BUST"] + 0.5)
        P["STYLE_FULL_P"] = max(P["STYLE_FULL_P"], P["STYLE_MIN_P"] + 0.05)
        P["PERSON_GATE_HI"] = max(P["PERSON_GATE_HI"], P["PERSON_GATE_LO"] + 0.05)
        return P

    def x0(self):
        return self.u0[self.active].copy()


def active_params(data, fixed_names, only):
    off = set(fixed_names)
    if not data.anime_used or not (data.asc > 0).any():
        off.add("ANIME_CONF")
    if not data.has_gear or not cfg.GEAR_CLASS:
        off.add("GEAR_BIAS")
    if not data.has_style or not cfg.STYLE_ROUTER:
        off |= {"STYLE_MIN_P", "STYLE_FULL_P", "STYLE_FACE_CUT"}
    if not data.has_pres:
        off |= {"PERSON_GATE_MIN", "PERSON_GATE_LO", "PERSON_GATE_HI"}
    if not (data.sec_cov > 0).any():
        off |= set(SECTION_PARAMS)
    if not (data.fdet > 0).any():
        off |= {"FACE_CONF", "MIN_FACE_PX", "BODY_VIS_BUST", "BODY_VIS_FULL", "BODY_MIN_W", "UNCERTAIN_Z_FACE",
                "SECOND_FACE_SHARE"}
    if not data.has_person:
        off.add("PERSON_VETO")
    if not (data.part > 0).any() or cfg.PART_VETO <= 0:     # no prompts, or switched off by hand: leave it
        off.add("PART_VETO")
    act = [n for n in NAMES if n not in off]
    if only:
        act = [n for n in act if n in only]
    return act, sorted(off & set(NAMES))


# ============================================================== the fast evaluator
def class_score(lab, b, fp_weight, n_weight):
    """blur rate on W  -  fp_weight * (weighted mean of the false-blur rates on M and N). Rates, not counts."""
    W, M, N = lab == 0, lab == 1, lab == 2
    tpr = b[W].mean() if W.any() else 0.0
    parts = []
    if M.any():
        parts.append((1.0, b[M].mean()))
    if N.any():
        parts.append((n_weight, b[N].mean()))
    fpr = sum(w * v for w, v in parts) / sum(w for w, _ in parts) if parts else 0.0
    return tpr - fp_weight * fpr


def match_rate(lab, b, fp_weight=1.0, n_weight=1.0):
    """The headline number, 0..1: how well the decisions match your labels. Women blurred and everything else left
    alone, with the women counting as much as all the non-women together (times fp_weight), and M and N counting
    by rate, not by how many crops each has. 0.5 = no better than blurring nothing; 1.0 = every label matched."""
    W, M, N = lab == 0, lab == 1, lab == 2
    tpr = b[W].mean() if W.any() else None
    parts = []
    if M.any():
        parts.append((1.0, 1.0 - b[M].mean()))
    if N.any():
        parts.append((n_weight, 1.0 - b[N].mean()))
    tnr = sum(w * v for w, v in parts) / sum(w for w, _ in parts) if parts else None
    if tpr is None:
        return tnr
    if tnr is None:
        return tpr
    return (tpr + fp_weight * tnr) / (1.0 + fp_weight)


class Result:
    __slots__ = ("blur", "detected", "out", "p", "zz", "band", "has_parts", "veto")


class Evaluator:
    """Re-computes, for all crops at once, what blur.py would decide under a candidate configuration. Mirrors
    pick_face / check_body / fused_p / should_blur; --verify checks the agreement on the real code."""

    def __init__(self, data, fixed, fp_weight=1.0, n_weight=1.0, margin_w=0.03, reg_w=0.003):
        self.d, self.fx = data, fixed
        self.fp_weight, self.n_weight, self.margin_w, self.reg_w = fp_weight, n_weight, margin_w, reg_w
        self.W, self.M, self.N = data.lab == 0, data.lab == 1, data.lab == 2
        self.r = np.arange(data.n)

    def faces(self, P):
        """(has a face, the face p(female) that counts, height of the largest face): sections.pick_face, vectorised."""
        d, r = self.d, self.r
        head_ok = (d.hw >= P["MIN_FACE_PX"]) & (d.hh >= P["MIN_FACE_PX"])
        elig = (d.fdet >= P["FACE_CONF"]) & (d.fw >= P["MIN_FACE_PX"]) & head_ok[:, None]
        area = np.where(elig, d.fw * d.fh, -1.0)
        j = area.argmax(1)
        has_face = area[r, j] > 0
        pf = d.fp[r, j]
        if P["SECOND_FACE_SHARE"] < 1.0:
            other = (elig & (area >= P["SECOND_FACE_SHARE"] * area[r, j][:, None])
                     & (d.fp >= sections_mod.SECOND_FACE_P))
            pf = np.where(other.any(1), np.maximum(pf, np.where(other, d.fp, -1.0).max(1)), pf)
        return has_face, pf, d.fh[r, j]

    def run(self, P, learned=None):
        d, fx, r = self.d, self.fx, self.r
        R = Result()
        S = P["CLIP_SCALE"]
        det = d.ysc >= P["CONF"]
        if d.anime_used:
            det = det | (d.asc >= P["ANIME_CONF"])
        # face: the largest face that passes FACE_CONF / MIN_FACE_PX, in a head crop big enough to search
        head_ok = (d.hw >= P["MIN_FACE_PX"]) & (d.hh >= P["MIN_FACE_PX"])
        has_face, pf, fhh = self.faces(P)
        vis = combine.visibility(np.maximum(d.wb, d.hb), fhh, P["BODY_VIS_BUST"], P["BODY_VIS_FULL"])
        # body
        crop_ok = (d.ch >= P["BODY_MIN_PX"]) & (d.cw >= P["BODY_MIN_PX"] // 2)     # the CLIP pass happens
        body_ok = crop_ok & (fx["BODY_WEIGHT_ON"])                                  # ... and the whole-body reading counts
        p2 = sig(S * (d.f0 - d.f1) + d.corr)
        if d.has_gear and cfg.GEAR_CLASS:
            pg = combine.gear_probability(S * d.f0, S * d.f1, S * d.g, P["GEAR_BIAS"])
        else:
            pg = 0.0
        pb = p2 * (1.0 - pg)
        if d.has_style and cfg.STYLE_ROUTER:
            amt = combine.ramp(sig(S * d.ds), P["STYLE_MIN_P"], P["STYLE_FULL_P"])
        else:
            amt = 0.0
        amt = np.where(crop_ok, amt, 0.0)                      # style and presence come from the body crop's CLIP pass:
        fw_ = combine.face_weight(fx["FACE_WEIGHT"], P["STYLE_FACE_CUT"], amt)        # no body crop, no style reading
        fw_ = fw_ * np.ones(d.n)
        face_valid = has_face & (fw_ > 0)
        bw = P["BODY_WEIGHT"] * np.where(has_face, combine.body_factor(vis, P["BODY_MIN_W"]), 1.0)
        evidence = [(fw_, pf, face_valid), (bw, pb, body_ok)]
        sec_on = crop_ok & head_ok                                  # sections need the body pass and a placed face
        for k, key in enumerate(sections_mod.SECTION_KEYS):
            wk = P["BODY_W_" + key]
            if wk <= 0:
                continue
            cov = d.sec_cov[:, k]
            pk = sig(S * (d.sec_f0[:, k] - d.sec_f1[:, k]))
            if d.has_gear and cfg.GEAR_CLASS:
                pk = pk * (1.0 - combine.gear_probability(S * d.sec_f0[:, k], S * d.sec_f1[:, k], S * d.sec_g[:, k],
                                                          P["GEAR_BIAS"]))
            evidence.append((wk * cov, pk, sec_on & (cov > 0)))
        z, has_parts = combine.weighted_log_odds(evidence)
        if d.has_pres and P["PERSON_GATE_MIN"] < 1.0:
            g = combine.gate_factor(sig(S * d.dp), P["PERSON_GATE_MIN"], P["PERSON_GATE_LO"], P["PERSON_GATE_HI"])
            z = combine.shrink_to_threshold(z, np.where(crop_ok, g, 1.0), P["BLUR_THRESHOLD"])
        if learned is not None:                                # the flag memory's push, added after the gate as in fused_p
            z = z + learned
            has_parts = has_parts | (learned != 0)
        veto = crop_ok & (d.person < P["PERSON_VETO"])         # the learned person check, as in fusion.vetoed
        if learned is not None:
            veto = veto & (learned <= 0)
        if P["PART_VETO"] > 0:                                 # only a hand / arm / foot, as in fusion.only_part
            piece = crop_ok & ~has_face & (d.part > P["PART_VETO"])
            veto = veto | (piece if learned is None else piece & (learned <= 0))
        z = np.where(veto, logit(combine.VETO_P), z)
        has_parts = has_parts | veto
        zz = combine.margin(sig(z), P["BLUR_THRESHOLD"])
        band = np.where(has_face, P["UNCERTAIN_Z_FACE"], P["UNCERTAIN_Z"])
        out = np.where(has_parts, combine.decide(zz, band, P["BLUR_UNKNOWN"]), P["BLUR_UNKNOWN"])
        R.blur, R.detected, R.out, R.zz, R.band, R.has_parts = det & out, det, out, zz, band, has_parts
        R.veto = veto
        R.p = sig(zz + float(logit(np.array(P["BLUR_THRESHOLD"]))))
        return R

    def readings(self, P):
        """The reading of each evidence source on its own, for every crop (nan = that source has no reading):
        face, whole body, and each body section (even those whose weight is 0). Same formulas as run()."""
        d, S = self.d, P["CLIP_SCALE"]
        head_ok = (d.hw >= P["MIN_FACE_PX"]) & (d.hh >= P["MIN_FACE_PX"])
        has_face, p_face, _ = self.faces(P)
        pf = np.where(has_face, p_face, np.nan)
        crop_ok = (d.ch >= P["BODY_MIN_PX"]) & (d.cw >= P["BODY_MIN_PX"] // 2)

        def body_p(f0, f1, g, corr=0.0):
            p = sig(S * (f0 - f1) + corr)
            if d.has_gear and cfg.GEAR_CLASS:
                p = p * (1.0 - combine.gear_probability(S * f0, S * f1, S * g, P["GEAR_BIAS"]))
            return p
        pb = np.where(crop_ok, body_p(d.f0, d.f1, d.g, d.corr), np.nan)
        sec = np.full((d.n, len(sections_mod.SECTION_KEYS)), np.nan)
        for k in range(len(sections_mod.SECTION_KEYS)):
            use = crop_ok & head_ok & (d.sec_cov[:, k] > 0)
            sec[:, k] = np.where(use, body_p(d.sec_f0[:, k], d.sec_f1[:, k], d.sec_g[:, k]), np.nan)
        return pf, pb, sec

    # --- scoring
    def rates(self, blur_mask):
        tpr = blur_mask[self.W].mean() if self.W.any() else float("nan")
        fm = blur_mask[self.M].mean() if self.M.any() else float("nan")
        fn = blur_mask[self.N].mean() if self.N.any() else float("nan")
        return tpr, fm, fn

    def score(self, blur_mask):
        return class_score(self.d.lab, blur_mask, self.fp_weight, self.n_weight)

    def margin(self, R):
        mw = np.where(R.detected, np.where(R.has_parts, np.tanh((R.zz - R.band) / 2.0), 0.0), -1.0)
        mn = np.where(R.detected, np.where(R.has_parts, np.tanh((-R.zz - R.band) / 2.0), 0.0), 1.0)
        a = mw[self.W].mean()
        parts = []
        if self.M.any():
            parts.append((1.0, mn[self.M].mean()))
        if self.N.any():
            parts.append((self.n_weight, mn[self.N].mean()))
        b = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
        return 0.5 * (a + b)

    def objective(self, P, reg=0.0, learned=None):
        R = self.run(P, learned)
        return self.score(R.blur) + self.margin_w * self.margin(R) - self.reg_w * reg

    def summary(self, R):
        tpr, fm, fn = self.rates(R.blur)
        b = R.blur
        nw = (~self.W)
        tp, fp = int(b[self.W].sum()), int(b[nw].sum())
        fnn = int(self.W.sum() - tp)
        prec = tp / max(1, tp + fp)
        return {"score": self.score(b), "tpr": tpr, "fpr_m": fm, "fpr_n": fn, "acc": float((b == self.W).mean()),
                "precision": prec, "recall": tpr, "f1": 2 * prec * tpr / max(1e-9, prec + tpr),
                "tp": tp, "fn": fnn, "fp_m": int(b[self.M].sum()), "fp_n": int(b[self.N].sum()),
                "missed_undetected": int((self.W & ~R.detected).sum())}


def fixed_settings():
    return {"FACE_WEIGHT": cfg.FACE_WEIGHT, "BODY_WEIGHT_ON": cfg.BODY_WEIGHT > 0}


# ============================================================== optimizers
def lhs(n, dim, rng):
    cut = (np.arange(n)[:, None] + rng.random((n, dim))) / n
    for j in range(dim):
        cut[:, j] = cut[rng.permutation(n), j]
    return cut


def cmaes(f, x0, sigma0, max_evals, rng, popsize=None):
    """Minimal CMA-ES (Hansen) in the unit cube; f is minimized. Returns (best_x, best_f, evals)."""
    n = len(x0)
    lam = popsize or (4 + int(3 * math.log(n)))
    mu = lam // 2
    w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    xmean, sigma = np.array(x0, float), sigma0
    pc, ps = np.zeros(n), np.zeros(n)
    B, D, C, invsqrtC = np.eye(n), np.ones(n), np.eye(n), np.eye(n)
    best_x, best_f, evals, gen, eig_gen = xmean.copy(), f(np.clip(xmean, 0, 1)), 1, 0, 0
    while evals < max_evals:
        z = rng.standard_normal((lam, n))
        y = (z * D) @ B.T
        x = np.clip(xmean + sigma * y, 0.0, 1.0)             # keep inside the box
        y = (x - xmean) / sigma
        fit = np.array([f(xi) for xi in x])
        evals += lam
        gen += 1
        order = np.argsort(fit, kind="stable")
        if fit[order[0]] < best_f:
            best_f, best_x = float(fit[order[0]]), x[order[0]].copy()
        ysel = y[order[:mu]]
        yw = w @ ysel
        xmean = np.clip(xmean + sigma * yw, 0.0, 1.0)
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ yw)
        hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * gen)) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + (math.sqrt(cc * (2 - cc) * mueff) * yw if hsig else 0.0)
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (0 if hsig else cc * (2 - cc)) * C)
             + cmu * (ysel.T * w) @ ysel)
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chi - 1))
        if gen - eig_gen >= max(1, int(1 / (10 * n * (c1 + cmu)))):
            eig_gen = gen
            C = np.triu(C) + np.triu(C, 1).T
            ev, B = np.linalg.eigh(C)
            D = np.sqrt(np.maximum(ev, 1e-20))
            invsqrtC = (B / D) @ B.T
        if sigma * D.max() < 1e-3 or sigma > 2:
            break
    return best_x, best_f, evals


def plateau_polish(obj, u, active, rng, passes=3, grid=41, tol=0.002, span=None):
    """Move each setting, one at a time, to the CENTER of its widest plateau of (nearly) best scores.
    span: scan only +-span (in the unit cube) around the current value, with the same number of points: a fine scan."""
    best = obj(u)
    for _ in range(passes):
        changed = False
        for i in rng.permutation(active):
            gv = np.linspace(0.0, 1.0, grid) if span is None else np.linspace(max(0.0, u[i] - span), min(1.0, u[i] + span), grid)
            sc = np.empty(grid)
            for k, v in enumerate(gv):
                t = u.copy()
                t[i] = v
                sc[k] = obj(t)
            top = sc.max()
            good = sc >= top - tol
            runs, k = [], 0
            while k < grid:                                   # contiguous runs of near-best grid points
                if good[k]:
                    e = k
                    while e + 1 < grid and good[e + 1]:
                        e += 1
                    runs.append((k, e))
                    k = e + 1
                else:
                    k += 1
            lo, hi = max(runs, key=lambda r: (r[1] - r[0], sc[r[0]:r[1] + 1].max()))
            cand = u.copy()
            cand[i] = gv[(lo + hi) // 2]
            if obj(cand) >= top - tol:
                new = cand
            else:
                new = u.copy()
                new[i] = gv[int(sc.argmax())]
            v = obj(new)
            if v > best + 1e-9:
                best, u, changed = v, new, True
            elif v >= best - 1e-9 and abs(new[i] - u[i]) > 1e-9:
                u = new                                       # same score, more central: take it
        if not changed:
            break
    return u, best


def prune(obj, u, u0, active, tol, tols=None):
    """Put every setting back to its current value if that costs less than its tolerance; fewest changes wins.
    tols: {index: tolerance} for settings that must earn more (a body section costs a CLIP pass)."""
    u, cur = u.copy(), obj(u)
    for i in sorted(active, key=lambda i: abs(u[i] - u0[i])):
        if abs(u[i] - u0[i]) < 1e-9:
            continue
        t = u.copy()
        t[i] = u0[i]
        v = obj(t)
        if v >= cur - (tols or {}).get(i, tol):
            u, cur = t, v
    return u, cur


def optimize(ev, space, budget, rng, log=print, tag=""):
    """The full search on one Evaluator. Returns (u_full, objective)."""
    n_lhs, runs, evals, _, _, _ = budget
    act = space.active
    u0 = space.u0

    def reg(u):
        return float(np.mean((u[act] - u0[act]) ** 2)) if len(act) else 0.0

    def obj(u):
        return ev.objective(space.values(u), reg(u))

    def f(x):
        return -obj(space.full(x))

    t0 = time.time()
    base_obj = obj(u0)
    part = "" if tag else "inner "           # inner: cross-validation and classifier searches
    with stats.span("tune", part + "search: random samples"):
        X = lhs(n_lhs, len(act), rng)
        scores = np.array([f(x) for x in X])
    top = np.argsort(scores)[:max(1, runs - 1)]
    starts = [space.x0()] + [X[i] for i in top]
    log(f"{tag}  start {base_obj:+.4f} | best of {n_lhs} samples {-scores.min():+.4f}")
    best_x, best_f = space.x0(), -base_obj
    if scores.min() < best_f:
        best_x, best_f = X[scores.argmin()].copy(), float(scores.min())
    for r, s in enumerate(starts[:runs]):
        sigma = 0.25 if r == 0 else 0.15
        with stats.span("tune", part + "search: one CMA-ES run"):
            x, fv, _ = cmaes(f, s, sigma, evals, rng, popsize=14 + 2 * r)
        log(f"{tag}  CMA-ES run {r + 1}/{min(runs, len(starts))}: {-fv:+.4f}")
        if fv < best_f:
            best_x, best_f = x.copy(), fv
    u = space.full(best_x)
    with stats.span("tune", part + "search: plateau polish"):
        u, v = plateau_polish(obj, u, act, rng)
        u, v = plateau_polish(obj, u, act, rng, passes=2, grid=33, span=0.06)  # fine scan: weights like 1.05 vs 1.10
    log(f"{tag}  after plateau polish {v:+.4f}   ({time.time() - t0:.0f} s)")
    return u, v, obj


# ============================================================== the flag stage
def flag_effect(sims, signs, sim, strength):
    """blur.ClipStage.learned_bias for many crops at once. sims: (n crops, f flags) cosine similarities; signs +1
    (blur) / -1 (don't). Same rule: the closest flag of each sign counts, graded from `sim` (nothing) to 1.0 (full)."""
    k = np.clip((sims - sim) / (1.0 - sim), 0.0, 1.0)
    pos = k[:, signs > 0].max(1) if (signs > 0).any() else 0.0
    neg = k[:, signs < 0].max(1) if (signs < 0).any() else 0.0
    return strength * (pos - neg)


def select_flags(ev, P, S, sim, strength, max_flags, min_gain=0.002, pool=60):
    """Greedy choice of crops to flag. Each candidate is a crop the settings still get wrong (and that the detector
    boxes: a flag can't fix a box that doesn't exist), flagged with its CORRECT answer. A flag is scored by what it
    does to the OTHER crops: a crop never gets credit from its own flag (leave-self-out), so only flags that fix
    look-alikes are kept, and a flag on a one-off mistake or a wrong label (which nothing else resembles) gains
    nothing and is not chosen; a flag that wrongly drags look-alikes with it loses and is not chosen either.
    S: cosine similarities of all crops with all crops."""
    N = ev.d.n
    want = np.where(ev.d.lab == 0, 1, -1)
    bmax, kmax = np.zeros(N), np.zeros(N)
    idx, signs = [], []
    cur = ev.objective(P)
    for _ in range(max_flags):
        R = ev.run(P, strength * (bmax - kmax))
        wrong = R.detected & (R.blur != (ev.d.lab == 0))
        wrong[idx] = False
        cand = np.where(wrong)[0]
        if not len(cand):
            break
        cand = cand[np.argsort(-np.abs(R.zz[cand]))][:pool]
        best = None
        for c in cand:
            kc = np.clip((S[:, c] - sim) / (1.0 - sim), 0.0, 1.0)
            kc[c] = 0.0
            nb, nk = (np.maximum(bmax, kc), kmax) if want[c] > 0 else (bmax, np.maximum(kmax, kc))
            j = ev.objective(P, 0.0, strength * (nb - nk))
            if best is None or j > best[0]:
                best = (j, c, nb, nk)
        if best is None or best[0] - cur < min_gain:
            break
        cur, c, bmax, kmax = best
        idx.append(int(c))
        signs.append(int(want[c]))
    return np.array(idx, int), np.array(signs, int), cur


def flag_stage(ev, P, S, args, log=print):
    """Try a few FEEDBACK_SIM values; keep the one whose flags help the other crops most."""
    strength = cfg.FEEDBACK_STRENGTH
    best = None
    for sim in (0.82, 0.86, 0.90, 0.94):
        idx, signs, j = select_flags(ev, P, S, sim, strength, args.max_flags)
        log(f"  FEEDBACK_SIM {sim:.2f}: {len(idx)} flags, objective {j:+.4f}")
        if best is None or j > best["obj"] + 1e-9 or (abs(j - best["obj"]) <= 1e-9 and sim > best["sim"]):
            best = {"sim": sim, "idx": idx, "signs": signs, "obj": j}
    if len(best["idx"]):
        sims = S[:, best["idx"]].copy()
        sims[best["idx"], np.arange(len(best["idx"]))] = -1.0      # a crop never feels its own flag
        learned = flag_effect(sims, best["signs"], best["sim"], strength)
    else:
        learned = np.zeros(ev.d.n)
    best["learned"], best["strength"] = learned, strength
    best["R"] = ev.run(P, learned)
    return best


# ============================================================== validation
def make_folds(data, k, rng):
    g = data.grp.copy()
    names = data.group_names
    note = ""
    if len(set(g)) < 3:                                       # too few sources: keep neighbouring frames together
        g = np.array([hash((int(gi), int(fr))) for gi, fr in zip(data.grp, np.arange(data.n) // 25)])
        note = "only %d source(s): crops are grouped in blocks, so the cross-validation is optimistic" % len(set(data.grp))
    ug = list(dict.fromkeys(g.tolist()))
    rng.shuffle(ug)
    k = max(2, min(k, len(ug)))
    folds = [[] for _ in range(k)]
    sizes = [0] * k
    counts = {x: int((g == x).sum()) for x in ug}
    for x in sorted(ug, key=lambda x: -counts[x]):
        j = int(np.argmin(sizes))
        folds[j].append(x)
        sizes[j] += counts[x]
    return [np.where(np.isin(g, f))[0] for f in folds if f], note


def load_confirmed(folder):
    """{crop name: label} you have checked with label --mistakes."""
    try:
        with open(os.path.join(folder, "confirmed.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_mistakes(folder, ev, R, data):
    """Every crop these settings get wrong, the most confident first, for label --mistakes."""
    found = []
    for kind, label, m in (("false blur", "N", ev.N & R.blur), ("false blur", "M", ev.M & R.blur),
                           ("miss", "W", ev.W & ~R.blur)):
        for i in np.where(m)[0]:
            p = float(R.p[i]) if R.detected[i] else None
            sure = 0.0 if p is None else (1 - p if kind == "miss" else p)
            found.append(dict(name=str(data.names[i]), label=label, kind=kind, p=p, sure=sure))
    found.sort(key=lambda d: -d["sure"])
    with open(os.path.join(folder, "mistakes.json"), "w", encoding="utf-8") as f:
        json.dump(found, f, indent=0)
    return len(found)


def lines_of(ev, R, data, kind, n=10, confirmed=()):
    """The crops that are most confidently wrong, as text lines."""
    if kind == "false_n":
        m = ev.N & R.blur
    elif kind == "false_m":
        m = ev.M & R.blur
    elif kind == "miss":
        m = ev.W & ~R.blur
    idx = np.where(m)[0]
    if kind == "miss":
        idx = idx[np.argsort(R.zz[idx])]                       # the most 'male' readings first
    else:
        idx = idx[np.argsort(-R.zz[idx])]
    out = []
    for i in idx[:n]:
        why = "not detected" if not R.detected[i] else f"p={R.p[i]:.2f}"
        out.append(f"    {data.names[i]}  ({why}; yolo {data.ysc[i]:.2f}, anime {data.asc[i]:.2f})"
                   + ("  label confirmed" if data.names[i] in confirmed else ""))
    return len(idx), out


def auc(pos, neg):
    """Chance that a random woman scores higher than a random man (0.5 = coin flip, 1.0 = perfect ranking)."""
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def evidence_report(ev, P, R, data, title):
    """Which source tells women from men better: the face, the whole body, or a body section? Judged on the W and M
    crops alone (femininity), each source by itself, with the tuned / current settings."""
    pf, pb, sec = ev.readings(P)
    W, M, N = ev.W, ev.M, ev.N
    people = W | M
    if W.sum() < 5 or M.sum() < 5:
        print("\nWHICH EVIDENCE IS BETTER: needs at least 5 W and 5 M crops")
        return
    print(f"\nWHICH EVIDENCE TELLS WOMEN FROM MEN BETTER ({title})")
    print("  Each source alone, on the W and M crops. 'ranks right' = chance a random woman scores higher than a random")
    print("  man (50% = coin flip, 100% = perfect); 'right at 0.5' = women above 0.5 and men below, averaged; 'N reads")
    print("  female' = how often it calls a not-a-person box a woman (it should not).")
    print(f"  {'source':<22} {'has a reading':>14}  {'ranks right':>11}  {'right at 0.5':>12}  {'N reads female':>15}")
    rows = [("face", pf), ("whole body", pb)] + [(k.lower(), sec[:, i]) for i, k in enumerate(sections_mod.SECTION_KEYS)]
    fused = np.where(R.has_parts, R.zz, np.nan)
    stats = {}
    for name, v in rows + [("both fused (blur.py)", fused)]:
        have = ~np.isnan(v)
        if have[people].sum() < 5:
            continue
        thr = 0.0 if name.startswith("both") else 0.5
        a = auc(v[W & have], v[M & have])
        right = 0.5 * ((v[W & have] >= thr).mean() + (v[M & have] < thr).mean())
        nread = f"{100 * (v[N & have] >= thr).mean():5.0f}% of {int((N & have).sum())}" if (N & have).sum() >= 3 else "      -"
        stats[name] = (a, right, have)
        print(f"  {name:<22} {100 * have[people].mean():>13.0f}%  {100 * a:>10.1f}%  {100 * right:>11.1f}%  {nread:>15}")
    if "face" in stats and "whole body" in stats:
        fa, ba = stats["face"][0], stats["whole body"][0]
        print("  " + ("The face and the whole body are about equally good judges." if abs(fa - ba) < 0.02 else
                      f"The {'face' if fa > ba else 'whole body'} is the better judge of femininity "
                      f"({100 * max(fa, ba):.0f}% against {100 * min(fa, ba):.0f}% ranks right)."))
        both = people & ~np.isnan(pf) & ~np.isnan(pb)
        dis = both & ((pf >= 0.5) != (pb >= 0.5))
        if dis.sum() >= 5:
            truth = W
            fr = int((((pf >= 0.5) == truth) & dis).sum())
            print(f"  When they disagree ({int(dis.sum())} crops): the face is right {fr}, the body {int(dis.sum()) - fr}. "
                  f"FACE_WEIGHT : BODY_WEIGHT is now 1 : {P['BODY_WEIGHT']:.2f}"
                  f"{'' if cfg.STYLE_ROUTER is False else ' (before the style router, the bust discount and the person gate)'}.")
        if "face" in stats and (~np.isnan(pf))[people].mean() < 0.6:
            print(f"  Note: a face reading exists for only {100 * (~np.isnan(pf))[people].mean():.0f}% of the people, so the "
                  f"body decides the rest.")
    small = [k for k, v in stats.items() if v[2][people].sum() < 30]
    if small:
        print(f"  (few readings for: {', '.join(small)}: treat their numbers loosely)")


def reasons(ev, R):
    """Why each kind of mistake happened (counts)."""
    det, hp, zz, band = R.detected, R.has_parts, R.zz, R.band
    miss = ev.W & ~R.blur
    out = {"W_total": int(ev.W.sum()), "W_missed": int(miss.sum()),
           "W_not_detected": int((miss & ~det).sum()),
           "W_no_evidence": int((miss & det & ~hp).sum()),
           "W_vetoed": int((miss & det & R.veto).sum()),
           "W_read_not_female": int((miss & det & hp & (zz <= -band) & ~R.veto).sum()),
           "W_undecided": int((miss & det & hp & (zz > -band) & (zz < band)).sum())}
    for name, m in (("M", ev.M), ("N", ev.N)):
        fb = m & R.blur
        read_f = fb & hp & (zz >= band)
        out.update({f"{name}_total": int(m.sum()), f"{name}_false": int(fb.sum()),
                    f"{name}_read_female": int(read_f.sum()), f"{name}_default_blur": int((fb & ~read_f).sum())})
    return out


def print_shortfall(ev, R, data, args, title):
    r = reasons(ev, R)
    print(f"\nWHERE IT FALLS SHORT ({title})")
    if r["W_total"]:
        print(f"  W (should be blurred): {r['W_total'] - r['W_missed']} of {r['W_total']} blurred; {r['W_missed']} missed:")
        for key, text in (("W_not_detected", "the detector never boxed it at this CONF / ANIME_CONF (raise recall: lower the confidence; flags can't fix this)"),
                          ("W_read_not_female", "judged not female (the face / body readings said man or nothing)"),
                          ("W_vetoed", "rejected as 'not a person' by the person check (check the label; flags beat it)"),
                          ("W_undecided", "too close to call, so left alone (inside the dead zone)"),
                          ("W_no_evidence", "no face and no body reading at all")):
            if r[key]:
                print(f"    {r[key]:>4}  {text}")
    for name, label in (("M", "other person"), ("N", "not a person")):
        if r[f"{name}_total"]:
            print(f"  {name} ({label}, should be left alone): {r[name + '_total'] - r[name + '_false']} of {r[name + '_total']} left alone; "
                  f"{r[name + '_false']} wrongly blurred:")
            if r[f"{name}_read_female"]:
                print(f"    {r[name + '_read_female']:>4}  read as female")
            if r[f"{name}_default_blur"]:
                print(f"    {r[name + '_default_blur']:>4}  undecided / no evidence, and BLUR_UNKNOWN is on")
    if len(data.group_names) > 1:
        print("  by source (match rate on that source's crops):")
        rows = []
        for gi, gname in enumerate(data.group_names):
            m = data.grp == gi
            if m.any():
                rows.append((match_rate(data.lab[m], R.blur[m], args.fp_weight, args.n_weight), gname, int(m.sum())))
        for mr, gname, n in sorted(rows):
            print(f"    {100 * mr:5.1f}%  {gname}  ({n} crops)")


def fmt_rates(s):
    return (f"blurs {100 * s['tpr']:.1f}% of W | false blurs: M {100 * s['fpr_m']:.1f}%  N {100 * s['fpr_n']:.1f}%"
            if not math.isnan(s['fpr_m']) and not math.isnan(s['fpr_n']) else
            f"blurs {100 * s['tpr']:.1f}% of W | false blurs: M {100 * s['fpr_m']:.1f}%  N {100 * s['fpr_n']:.1f}%")


def main():
    ap = argparse.ArgumentParser(description="Find the settings that best match your labeled crops.")
    ap.add_argument("--dir", default=paths.DATASET)
    ap.add_argument("--budget", default="normal", choices=list(BUDGETS))
    ap.add_argument("--fp-weight", type=float, default=1.0,
                    help="cost of a false blur relative to a missed woman (default 1: equal)")
    ap.add_argument("--n-weight", type=float, default=1.0,
                    help="weight of the not-a-person (N) false blurs relative to the other-person (M) ones")
    ap.add_argument("--freeze", default="", help="comma-separated settings the tuner must not change")
    ap.add_argument("--only", default="", help="comma-separated settings: tune only these")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds (default 5)")
    ap.add_argument("--prune-tol", type=float, default=0.004,
                    help="put a setting back to its current value if that costs less than this score (default 0.004)")
    ap.add_argument("--section-tol", type=float, default=0.01,
                    help="a body section stays on only if it adds at least this much to the score (default 0.01), "
                         "because each section in use costs one CLIP pass per body check")
    ap.add_argument("--classifier", default="auto", choices=["auto", "off", "on"],
                    help="train a classifier on your labels and compare with it off and on (default auto: used only if "
                         "it helps on unseen sources)")
    ap.add_argument("--person", default="auto", choices=["auto", "off"],
                    help="learn a 'not a person' check from your N labels (default auto)")
    ap.add_argument("--test", help="a labeled folder that nothing is tuned on, for a final current / new comparison")
    ap.add_argument("--flags", default="auto", choices=["auto", "off"],
                    help="second stage: also pick crops to flag (default auto: used only if it demonstrably helps)")
    ap.add_argument("--max-flags", type=int, default=60, help="most crops the flag stage may pick (default 60)")
    ap.add_argument("--evidence", action="store_true",
                    help="only show which evidence (face / whole body / each body section) is the better judge, "
                         "with your current settings, and exit")
    ap.add_argument("--install-flags", action="store_true",
                    help="copy the flags of the last run (flags_tuned\\) into feedback\\, then exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", help="settings file to start from (default: user/config.json if it exists)")
    ap.add_argument("--out", default=paths.TUNED_CONFIG)
    ap.add_argument("--verify", action="store_true", help="only check the fast evaluator against the live code")
    ap.add_argument("--no-cv", action="store_true", help="skip the cross-validation (faster, but no honest estimate)")
    args = ap.parse_args()
    if args.install_flags:
        install_flags(os.path.join(os.path.dirname(os.path.abspath(args.out)), "flags_tuned"))
        return
    run_tune(args)


def install_flags(src):
    import shutil
    if not os.path.isdir(src):
        sys.exit(f"no {src}: run python -m screenblur tune first (it makes flags_tuned\\ when the flag stage helps)")
    n = 0
    for sub in ("blur", "unblur"):
        folder = os.path.join(src, sub)
        if not os.path.isdir(folder):
            continue
        dest = os.path.join(cfg.FEEDBACK_DIR, sub)
        os.makedirs(dest, exist_ok=True)
        for f in sorted(os.listdir(folder)):
            if not os.path.exists(os.path.join(dest, f)):
                shutil.copy2(os.path.join(folder, f), os.path.join(dest, f))
                n += 1
    print(f"copied {n} flag pictures into {cfg.FEEDBACK_DIR}; the program reads them at its next start")


def check_start_point(base, tuned_path):
    """Say where this run starts from. The tuner starts from the settings the program loads (user/config.json, or
    --config), never from config.tuned.json by itself, so after a run the tuned settings only become the starting
    point once they are copied over config.json (or passed with --config). Otherwise the next run starts from the same
    old settings, with the same seed, and finds the same improvement again, number for number."""
    if not os.path.exists(tuned_path):
        return
    try:
        with open(tuned_path, encoding="utf-8") as f:
            prev = json.load(f)
    except (OSError, ValueError):
        return
    same = lambda a, b: math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) if isinstance(a, (int, float)) \
        and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool) else a == b
    diff = [n for n in NAMES if n in prev and not same(prev[n], base[n])]
    if not diff:
        print(f"starting from your last tuned settings ({os.path.basename(tuned_path)} agrees with the settings in use)")
        return
    shown = ", ".join(f"{n} {base[n]!r} (tuned file: {prev[n]!r})" for n in diff[:5])
    print(f"NOTE: this run starts from the settings in use, which are NOT the ones in {tuned_path} from the last run "
          f"({len(diff)} differ: {shown}{', ...' if len(diff) > 5 else ''}).")
    print("      So it will find the same improvement again. To continue from the tuned settings, copy that file over "
          "config.json (in the folder the program reads it from), or run:  python -m screenblur tune --config "
          f"{tuned_path}\n")


def held_back_report(args, body, data, current, tuned, trained, person=None):
    """Current against new settings on a labeled folder that nothing was tuned or trained on (flags not included)."""
    test, _ = build_data(args.test)
    same = set(test.group_names) & set(data.group_names)
    if same:
        print("WARNING: these held-back sources were also tuned on: " + ", ".join(sorted(same)))
    fixed = fixed_settings()
    live = classifier_corrections(test, body, honest=False)              # as the current config runs
    before = Evaluator(test, fixed, args.fp_weight, args.n_weight).run(current).blur
    if person:
        test.person = sig(person[0].correction(test.emb))
    if trained:
        test.corr = np.where(test.hb >= cfg.BODY_MIN_PX, trained[1].correction(test.emb), 0.0) if trained[0] \
            else np.zeros(test.n)
    else:
        test.corr = live
    after = Evaluator(test, fixed, args.fp_weight, args.n_weight).run(tuned).blur
    print(f"\nON THE HELD-BACK FOLDER ({test.n} crops)\n  {'':<32}{'current':>10}{'new':>10}")
    for name, k, wrong in (("women not blurred", 0, False), ("men blurred", 1, True), ("non-people blurred", 2, True)):
        rows = test.lab == k
        print(f"  {name + f' (of {int(rows.sum())})':<32}{int((before[rows] == wrong).sum()):>10}"
              f"{int((after[rows] == wrong).sum()):>10}")


def run_tune(args, data=None, body=None):
    rng = np.random.default_rng(args.seed)
    if data is None:
        data, body = build_data(args.dir)
    base = {n: getattr(cfg, n) for n in NAMES}
    if not (getattr(args, "evidence", False) or args.verify):
        check_start_point(base, args.out)
    fixed = fixed_settings()
    freeze = [s for s in args.freeze.split(",") if s]
    only = [s for s in args.only.split(",") if s]
    for s_ in freeze + only:
        if s_ not in NAMES:
            sys.exit(f"unknown setting {s_}; tunable: {', '.join(NAMES)}")
    fpw, nw = args.fp_weight, args.n_weight
    # what the program does today, measured before anything new is learned
    now = Space(base, [])
    R0 = Evaluator(data, fixed, fpw, nw).run(now.values(now.u0))
    person, extra = None, None
    if not (getattr(args, "evidence", False) or args.verify):
        from screenblur.tuning import flagged
        extra = flagged.load()
    person_off = getattr(args, "person", "auto") == "off"
    if person_off:                                             # not even one saved by an earlier run
        data.person, data.has_person = np.ones(data.n), False
    elif not (getattr(args, "evidence", False) or args.verify):
        from screenblur.tuning import classify
        with stats.span("tune", "train the person check"):
            person = classify.person_stage(data, body, args, extra)
        if person:
            data.person, data.has_person = person[1], True
    act_names, off = active_params(data, freeze, only)
    space = Space(base, act_names)
    ev = Evaluator(data, fixed, args.fp_weight, args.n_weight)
    mrate = lambda lab, b: match_rate(lab, b, fpw, nw)

    if getattr(args, "evidence", False):
        P_now = space.values(space.u0)
        evidence_report(ev, P_now, ev.run(P_now), data, "current settings")
        return
    if args.verify:
        ok1 = verify(data, body, space, rng)
        ok2 = verify_flags(data, body, space, rng)
        sys.exit(0 if ok1 and ok2 else 1)
    print(f"tuning {len(act_names)} settings: {', '.join(act_names)}")
    if off:
        print(f"not tuned (no data for them, or frozen): {', '.join(off)}")
    budget = BUDGETS[args.budget]
    t_start = time.time()

    base_vals = space.values(space.u0)
    s0 = ev.summary(R0)
    print(f"\ncurrent settings: match rate {100 * mrate(data.lab, R0.blur):.1f}%   ({fmt_rates(s0)})")

    tols = {i: getattr(args, "section_tol", 0.01) for i, n in enumerate(NAMES) if n in SECTION_PARAMS}
    if person and person[2]:
        # a reliable person check stays on even where these crops don't need it: the next game's UI isn't in them
        tols[NAMES.index("PERSON_VETO")] = -1e-9
    current_blur = R0.blur.copy()

    # ---- stage 0: the classifier (before the settings, so that they are tuned for whichever wins)
    trained = None
    if args.classifier != "off":
        from screenblur.tuning import classify
        with stats.span("tune", "classifier stage (includes its searches)"):
            trained = classify.stage(data, body, act_names, fixed, budget, args, tols,
                                     without_n=bool(person and person[2]), extra=extra)
        if trained:
            data.corr = trained[2] if trained[0] else np.zeros(data.n)

    # ---- stage 1: the settings
    print("\nstage 1: searching the settings ...")
    u, v, obj = optimize(ev, space, budget, rng, tag="[all data]")
    with stats.span("tune", "prune unneeded changes"):
        u, v = prune(obj, u, space.u0, space.active, args.prune_tol, tols)
    P = space.values(u)
    R1 = ev.run(P)
    s1 = ev.summary(R1)

    # ---- stage 2: flags
    fl = None
    S = None
    if args.flags != "off" and data.n <= 6000:
        print("\nstage 2: choosing crops to flag (each is judged by what it does to the OTHER crops) ...")
        S = (data.emb @ data.emb.T).astype(np.float64)
        with stats.span("tune", "flag stage"):
            fl = flag_stage(ev, P, S, args)
        print(f"  best: FEEDBACK_SIM {fl['sim']:.2f} with {len(fl['idx'])} flags "
              f"({int((fl['signs'] > 0).sum())} blur, {int((fl['signs'] < 0).sum())} don't blur)")

    # ---- honest check: tune on some sources, test on the others
    oof_tuned = np.zeros(data.n, bool)
    oof_flag = np.zeros(data.n, bool)
    oof_base = current_blur
    cv_note, cv_ok = "", False
    if not args.no_cv:
        # its own generator: the groups depend on the data and --seed only, not on how the search went
        folds, cv_note = make_folds(data, args.folds, np.random.default_rng(args.seed))
        print(f"\ncross-validation: {len(folds)} folds of whole sources" + (f" ({cv_note})" if cv_note else ""))
        covered = np.zeros(data.n, bool)
        evfull = Evaluator(data, fixed, fpw, nw)
        for fi, test in enumerate(folds):
            train = np.setdiff1d(np.arange(data.n), test)
            sub = data.subset(train)
            if not (sub.lab == 0).any() or not (sub.lab > 0).any():
                continue
            evt = Evaluator(sub, fixed, fpw, nw)
            cvb = (budget[3], budget[4], budget[5], 0, 0, 0)
            uf, _, objt = optimize(evt, space, cvb, rng, log=lambda *_: None, tag="")
            uf, _ = prune(objt, uf, space.u0, space.active, args.prune_tol, tols)
            Pf = space.values(uf)
            Rt = evfull.run(Pf)
            oof_tuned[test] = Rt.blur[test]
            oof_flag[test] = Rt.blur[test]
            if fl is not None:                                     # flags chosen on the training sources only
                St = (sub.emb @ sub.emb.T).astype(np.float64)
                fidx, fsg, _ = select_flags(evt, Pf, St, fl["sim"], fl["strength"], args.max_flags)
                if len(fidx):
                    learned = np.zeros(data.n)
                    learned[test] = flag_effect(data.emb[test] @ sub.emb[fidx].T, fsg, fl["sim"], fl["strength"])
                    oof_flag[test] = evfull.run(Pf, learned).blur[test]
            covered[test] = True
            sb = mrate(data.lab[test], oof_base[test])
            sn = mrate(data.lab[test], oof_tuned[test])
            line = (f"  fold {fi + 1}: held-out {len(test)} crops ({', '.join(data.group_names[g] for g in sorted(set(data.grp[test])))[:50]}): "
                    f"current {100 * sb:.1f}% -> tuned {100 * sn:.1f}%")
            if fl is not None:
                line += f" -> with flags {100 * mrate(data.lab[test], oof_flag[test]):.1f}%"
            print(line)
        cv_ok = covered.all()

    # ---- decide: settings only, or settings + flags
    use_flags, verdict = False, ""
    if fl is not None and len(fl["idx"]):
        gain_same = mrate(data.lab, fl["R"].blur) - mrate(data.lab, R1.blur)
        if cv_ok:
            gain_new = mrate(data.lab, oof_flag) - mrate(data.lab, oof_tuned)
            use_flags = gain_same >= 0.01 and gain_new >= -0.005
            verdict = (f"same-game estimate {100 * gain_same:+.1f} points, unseen-source test {100 * gain_new:+.1f} points: "
                       + ("flags help look-alikes and don't hurt new sources, so they are used" if use_flags else
                          ("flags help too little to be worth it" if gain_same < 0.01 else "flags hurt on unseen sources, so they are NOT used")))
        else:
            gain_new = None
            use_flags = gain_same >= 0.02
            verdict = (f"same-game estimate {100 * gain_same:+.1f} points; no cross-validation, so the effect on new sources is unchecked"
                       + (": used" if use_flags else ": too small, not used"))
    elif fl is not None:
        gain_same, gain_new, verdict = 0.0, None, "no flag improved the other crops, so there are none"
    else:
        gain_same, gain_new = 0.0, None
    Rfin = fl["R"] if use_flags else R1

    # ---- report
    print("\n" + "=" * 76)
    print(f"RESULT ({args.budget} search, {time.time() - t_start:.0f} s)")
    if cfg.TIMING:
        print(stats.table("tune", "WHERE THE TIME WENT"))
    print("=" * 76)
    print("MATCH RATE = how well the decisions agree with your labels (100% = every label matched; 50% = no better than")
    print(f"blurring nothing). Women count as much as all the others together (x{fpw:g}); M and N count by rate, not by size.\n")
    print(f"                              match    W blurred   M left alone   N left alone    plain accuracy")
    n_w, n_m, n_n = int(ev.W.sum()), int(ev.M.sum()), int(ev.N.sum())

    def row(name, lab, b):
        W, M, N = lab == 0, lab == 1, lab == 2
        f = lambda m: f"{100 * (1 - b[m].mean()):9.1f}%" if m.any() else "        -"
        g = f"{100 * b[W].mean():9.1f}%" if W.any() else "        -"
        print(f"  {name:<26} {100 * mrate(lab, b):6.1f}%   {g}   {f(M)}    {f(N)}      {100 * (b == W).mean():6.1f}%")

    row("current settings", data.lab, R0.blur)
    row("tuned (these crops)", data.lab, R1.blur)
    if fl is not None and len(fl["idx"]):
        row("tuned + flags (same game)", data.lab, fl["R"].blur)
    cv_line = None
    if cv_ok:
        row("tuned (held-out sources)", data.lab, oof_tuned)
        rngb = np.random.default_rng(1)
        diffs = []
        for _ in range(1000):                                 # paired, stratified bootstrap
            idx = np.concatenate([rngb.choice(np.where(m)[0], m.sum()) for m in (ev.W, ev.M, ev.N) if m.any()])
            diffs.append(mrate(data.lab[idx], oof_tuned[idx]) - mrate(data.lab[idx], oof_base[idx]))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p_better = float((diffs > 0).mean())
        cv_line = (float(diffs.mean()), lo, hi, p_better)
        print(f"\n  held-out gain over the current settings: {100 * diffs.mean():+.1f} points "
              f"(95% interval {100 * lo:+.1f} .. {100 * hi:+.1f}); chance the tuned settings are really better: {100 * p_better:.0f}%")
        print("  'held-out' = tuned on other sources, tested on these: the number to believe.")
    nud = []
    for _ in range(200):
        t = u.copy()
        t[space.active] = np.clip(t[space.active] + rng.normal(0, 0.03, len(space.active)), 0, 1)
        nud.append(mrate(data.lab, ev.run(space.values(t)).blur))
    print(f"  stability: nudging every setting by ~3% of its range gives {100 * np.mean(nud):.1f}% on average "
          f"(worst 5%: {100 * np.percentile(nud, 5):.1f}%); tuned {100 * mrate(data.lab, R1.blur):.1f}%")

    if fl is not None:
        print(f"\nFLAGS: {verdict}")
        if len(fl["idx"]):
            print(f"  {len(fl['idx'])} crops chosen at FEEDBACK_SIM {fl['sim']:.2f} "
                  f"({int((fl['signs'] > 0).sum())} blur, {int((fl['signs'] < 0).sum())} don't blur). Check that their labels are right:")
            for i, sgn in list(zip(fl["idx"], fl["signs"]))[:25]:
                print(f"    {'blur  ' if sgn > 0 else 'unblur'}  {data.names[i]}")
            if len(fl["idx"]) > 25:
                print(f"    ... and {len(fl['idx']) - 25} more (all are in flags_tuned\\)")

    print("\nchanged settings (current -> tuned; what the match rate loses if you put it back):")
    changed = {}
    for i in space.active:
        n = NAMES[i]
        a, b = base_vals[n], P[n]
        if (isinstance(a, float) and abs(a - b) < 1e-9 * max(1, abs(a))) or a == b:
            continue
        t = u.copy()
        t[i] = space.u0[i]
        loss = mrate(data.lab, R1.blur) - mrate(data.lab, ev.run(space.values(t)).blur)
        changed[n] = b
        fa = f"{a:.3f}" if isinstance(a, float) else str(a)
        fb = f"{b:.3f}" if isinstance(b, float) else str(b)
        print(f"  {n:<18} {fa:>8} -> {fb:<8}  {100 * loss:+.1f} points")
    if not changed:
        print("  (none: the current settings are already as good as the search could find)")
    used = [n for n in SECTION_PARAMS if P[n] > 0 and n in act_names]
    if used:
        print(f"\nbody sections in use: {', '.join(n[7:].lower() for n in used)}  "
              f"(+{len(used)} CLIP pass{'es' if len(used) > 1 else ''} per body check for a person whose box reaches them)")
    elif any(n in act_names for n in SECTION_PARAMS):
        print("\nbody sections: none earned its CLIP pass on your labels (each had to add at least "
              f"{100 * getattr(args, "section_tol", 0.01):.0f} points; --section-tol)")

    if person:
        if P["PERSON_VETO"] > 0:
            n_cut = int((ev.N & Rfin.veto).sum())
            w_cut = int((ev.W & Rfin.veto).sum())
            print(f"\nperson check on at {P['PERSON_VETO']:.2f}: rejects {n_cut} of {n_n} N crops and {w_cut} of {n_w} W crops")
        else:
            print("\nperson check: trained, but it did not earn its place on these crops, so PERSON_VETO is 0")

    evidence_report(ev, P, R1, data, "tuned settings")
    print_shortfall(ev, Rfin, data, args, "with flags" if use_flags else "tuned settings")
    print("\nthe most confident mistakes (check their labels first; wrong labels are common):")
    confirmed = load_confirmed(args.dir)
    for kind, title in (("false_n", "false blurs on N (not a person)"), ("false_m", "false blurs on M (other person)"),
                        ("miss", "W not blurred")):
        cnt, ls = lines_of(ev, Rfin, data, kind, confirmed=confirmed)
        print(f"  {title}: {cnt}")
        for l in ls:
            print(l)

    n_wrong = save_mistakes(args.dir, ev, Rfin, data)
    print(f"\nto check all {n_wrong} mistakes: python -m screenblur label --mistakes")

    # ---- the files
    new_cfg = {}
    if cfg.CONFIG_LOADED:
        try:
            with open(cfg.CONFIG_LOADED, encoding="utf-8") as f:
                new_cfg = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        except (OSError, ValueError):
            pass
    for i in space.active:
        n = NAMES[i]
        v_ = P[n]
        new_cfg[n] = round(v_, 4) if isinstance(v_, float) else v_
    if "CONF" in new_cfg:                                          # the 'weak' detections must stay below the new CONF
        new_cfg["CONF_LOW"] = round(min(cfg.CONF_LOW, new_cfg["CONF"] * 0.5), 3)
    if "ANIME_CONF" in new_cfg:
        new_cfg["ANIME_CONF_LOW"] = round(min(cfg.ANIME_CONF_LOW, new_cfg["ANIME_CONF"] * 0.5), 3)
    if trained:
        new_cfg["CLIP_CLASSIFIER"] = bool(trained[0])
    if person_off:
        new_cfg["PERSON_VETO"] = 0.0
    if args.test:
        held_back_report(args, body, data, base, P, trained, person)
    flags_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "flags_tuned")
    if use_flags:
        new_cfg["FEEDBACK_SIM"] = fl["sim"]
        for sub in ("blur", "unblur"):
            d_ = os.path.join(flags_dir, sub)
            if os.path.isdir(d_):
                for f in os.listdir(d_):
                    if f.startswith("tuned_"):
                        os.remove(os.path.join(d_, f))
            os.makedirs(d_, exist_ok=True)
        for i, sgn in zip(fl["idx"], fl["signs"]):
            shutil.copy2(os.path.join(args.dir, "crops", data.names[i] + ".jpg"),
                         os.path.join(flags_dir, "blur" if sgn > 0 else "unblur", f"tuned_{data.names[i]}.jpg"))
    gain_set = (cv_line[0] if cv_line is not None else None)
    recommended = (cv_line is None and s1["score"] > s0["score"] + 0.01) or (cv_line is not None and cv_line[3] >= 0.9)
    kept_old = []
    for wanted, model, path, in_use in (
            (bool(trained and trained[0]), trained[1] if trained else None, paths.CLASSIFIER, cfg.CLIP_CLASSIFIER),
            (bool(person and P["PERSON_VETO"] > 0), person[0] if person else None, paths.PERSON_HEAD,
             cfg.PERSON_VETO > 0)):
        if not wanted:
            continue
        if not recommended and in_use and os.path.exists(path):
            kept_old.append(os.path.basename(path))     # the program loads it by itself: leave the old one alone
            continue
        paths.ensure_dirs()
        if os.path.exists(path):
            shutil.copy2(path, path + ".bak")
        model.save(path)
    meta = {"tuned": datetime.datetime.now().isoformat(timespec="seconds"), "crops": int(data.n),
            "W": n_w, "M": n_m, "N": n_n, "budget": args.budget, "fp_weight": fpw, "n_weight": nw,
            "match_rate_current": round(mrate(data.lab, R0.blur), 4),
            "match_rate_tuned_in_sample": round(mrate(data.lab, R1.blur), 4),
            "match_rate_tuned_heldout": round(mrate(data.lab, oof_tuned), 4) if cv_ok else None,
            "heldout_gain": None if gain_set is None else round(gain_set, 4),
            "chance_really_better": None if cv_line is None else round(cv_line[3], 3),
            "flags_used": bool(use_flags), "flags": int(len(fl["idx"])) if use_flags else 0,
            "recommended": bool(recommended)}
    out = {"_note": "written by tune.py; copy over user\\config.json to use (see README)", "_meta": meta}
    out.update(new_cfg)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}")
    if kept_old:
        print(f"Kept your current {', '.join(kept_old)}: the new result is not clearly better, and the program loads "
              f"that file by itself.")
    if recommended:
        print(f'Settings recommended. To use them every time:  copy "{os.path.abspath(args.out)}" "{paths.CONFIG}"\n'
              f'Or for one run only:  python -m screenblur run --config "{os.path.abspath(args.out)}"')
    elif cv_line is not None:
        print("Settings NOT clearly better on held-out sources: the gain may be luck or overfitting. More labels from more "
              "sources are the way to a better result; keep your current settings unless you see the tuned ones help.")
    else:
        print("Run without --no-cv for an honest estimate before using it.")
    if use_flags:
        print(f"Flags: {len(fl['idx'])} pictures are in {flags_dir}.  To use them:  python -m screenblur tune --install-flags  "
              f"(copies them into feedback\\; your own flags there are not touched; delete the tuned_* pictures to undo)")
    return out


# ============================================================== check against the real code
def verify(data, body, space, rng, n_cfg=12, n_crops=150):
    """The fast evaluator vs blur.py's own pick_face / fused_p / should_blur on random configurations."""
    data.corr = classifier_corrections(data, body, honest=False)
    data.person = person_probabilities(data, body, honest=False)
    ev = Evaluator(data, fixed_settings())
    idx = rng.choice(data.n, min(n_crops, data.n), replace=False)
    saved = {n: getattr(cfg, n) for n in NAMES}
    flags = (cfg.DEBUG_FLIPS,)
    cfg.DEBUG_FLIPS = False
    bad = 0
    try:
        for c in range(n_cfg):
            u = space.u0.copy() if c == 0 else rng.random(len(NAMES))
            P = space.values(u)
            for n, v in P.items():
                setattr(cfg, n, v)
            R = ev.run(P)
            pf_a, pb_a, sec_a = ev.readings(P)
            pf_chk = {int(i): (pf_a[i], pb_a[i], sec_a[i]) for i in idx}
            for i in idx:
                t = track_mod.Track((0, 0, int(data.wb[i]), int(data.hb[i])))
                faces = [(0, 0, data.fw[i, k], data.fh[i, k], data.fp[i, k], data.fdet[i, k]) for k in range(KFACES)
                         if data.fdet[i, k] > 0]
                if data.hw[i] >= cfg.MIN_FACE_PX and data.hh[i] >= cfg.MIN_FACE_PX:
                    f = sections_mod.pick_face(faces, data.wb[i], data.hb[i])
                    if f is not None:
                        t.add_reading(f[0])
                        t.vis = f[1]
                if data.ch[i] >= cfg.BODY_MIN_PX and data.cw[i] >= cfg.BODY_MIN_PX // 2:
                    emb = data.emb[i]
                    t.add_body_reading(body.score(emb))
                    sp = body.style_p(emb)
                    if sp is not None:
                        t.add_style_reading(sp)
                        t.add_style_reading(sp)
                    if body.has_presence:
                        t.add_pres_reading(body.presence(emb))
                    if body.part is not None:
                        t.add_part_reading(float(body.part_p(emb)))
                    if body.person_head is not None and cfg.PERSON_VETO > 0:
                        t.add_person_reading(body.person_p(emb))
                    if data.hw[i] >= cfg.MIN_FACE_PX and data.hh[i] >= cfg.MIN_FACE_PX:
                        for k in range(len(sections_mod.SECTION_KEYS)):
                            if sections_mod.section_weight(k) > 0 and data.sec_cov[i, k] > 0:
                                t.add_section_reading(k, body.score(data.sec_emb[i, k], whole=False), data.sec_cov[i, k])
                if i in pf_chk and True:
                    pf_v, pb_v, sec_v = pf_chk[i]
                    if (t.readings and abs(t.readings[0] - pf_v) > 1e-9) or (not t.readings and not np.isnan(pf_v)) \
                            or (t.body_readings and abs(t.body_readings[0] - pb_v) > 1e-4) or (not t.body_readings and not np.isnan(pb_v)):
                        bad += 1
                        if bad <= 5:
                            print(f"  readings() MISMATCH config {c} crop {data.names[i]}")
                live_out = fusion_mod.should_blur(t)
                live_blur = bool(live_out) and bool(data.ysc[i] >= P["CONF"] or (data.anime_used and data.asc[i] >= P["ANIME_CONF"]))
                if live_blur != bool(R.blur[i]):
                    bad += 1
                    if bad <= 5:
                        print(f"  MISMATCH config {c} crop {data.names[i]}: live {live_blur}, fast {bool(R.blur[i])}, "
                              f"p live {fusion_mod.fused_p(t)} fast {R.p[i]:.4f}")
                else:
                    fp = fusion_mod.fused_p(t)
                    if fp is not None and R.detected[i] and abs(fp - R.p[i]) > 1e-4:     # live embeddings are float32
                        bad += 1
                        if bad <= 5:
                            print(f"  p MISMATCH config {c} crop {data.names[i]}: live {fp:.6f}, fast {R.p[i]:.6f}")
    finally:
        for n, v in saved.items():
            setattr(cfg, n, v)
        cfg.DEBUG_FLIPS, = flags
    print(f"verify: {n_cfg} configurations x {len(idx)} crops: {'all agree' if not bad else f'{bad} MISMATCHES'}")
    return bad == 0


def verify_flags(data, body, space, rng, n_flags=20, n_crops=60):
    """The vectorized flag push vs ClipStage.learned_bias on the real memory code."""
    data.corr = classifier_corrections(data, body, honest=False)
    data.person = person_probabilities(data, body, honest=False)
    ev = Evaluator(data, fixed_settings())
    P = space.values(space.u0)
    saved = (cfg.FEEDBACK_SIM, cfg.FEEDBACK_STRENGTH, body.memory, cfg.DEBUG_FLIPS)
    cfg.DEBUG_FLIPS = False
    bad = 0
    try:
        for sim in (0.82, 0.9):
            cfg.FEEDBACK_SIM, cfg.FEEDBACK_STRENGTH = sim, 10.0
            F = rng.choice(data.n, min(n_flags, data.n), replace=False)
            sg = rng.choice([-1, 1], len(F))
            S = data.emb @ data.emb.T
            sims = S[:, F].copy()
            sims[F, np.arange(len(F))] = -1.0
            learned = flag_effect(sims, sg, sim, 10.0)
            R = ev.run(P, learned)
            for i in rng.choice(data.n, min(n_crops, data.n), replace=False):
                keep = F != i
                body.memory = (data.emb[F[keep]].astype(np.float32), sg[keep].astype(np.float32)) if keep.any() else None
                lb = body.learned_bias(data.emb[i])
                if abs(lb - learned[i]) > 1e-4:
                    bad += 1
                    if bad <= 5:
                        print(f"  flag MISMATCH crop {data.names[i]}: live {lb:.4f}, fast {learned[i]:.4f}")
                t = track_mod.Track((0, 0, int(data.wb[i]), int(data.hb[i])))
                faces = [(0, 0, data.fw[i, k], data.fh[i, k], data.fp[i, k], data.fdet[i, k]) for k in range(KFACES)
                         if data.fdet[i, k] > 0]
                if data.hw[i] >= cfg.MIN_FACE_PX and data.hh[i] >= cfg.MIN_FACE_PX:
                    f = sections_mod.pick_face(faces, data.wb[i], data.hb[i])
                    if f is not None:
                        t.add_reading(f[0])
                        t.vis = f[1]
                if data.ch[i] >= cfg.BODY_MIN_PX and data.cw[i] >= cfg.BODY_MIN_PX // 2:
                    t.add_body_reading(body.score(data.emb[i]))
                    sp = body.style_p(data.emb[i])
                    if sp is not None:
                        t.add_style_reading(sp)
                        t.add_style_reading(sp)
                    if body.has_presence:
                        t.add_pres_reading(body.presence(data.emb[i]))
                    if body.part is not None:
                        t.add_part_reading(float(body.part_p(data.emb[i])))
                    if body.person_head is not None and cfg.PERSON_VETO > 0:
                        t.add_person_reading(body.person_p(data.emb[i]))
                if data.ch[i] >= cfg.BODY_MIN_PX and data.cw[i] >= cfg.BODY_MIN_PX // 2 \
                        and data.hw[i] >= cfg.MIN_FACE_PX and data.hh[i] >= cfg.MIN_FACE_PX:
                    for k in range(len(sections_mod.SECTION_KEYS)):
                        if sections_mod.section_weight(k) > 0 and data.sec_cov[i, k] > 0:
                            t.add_section_reading(k, body.score(data.sec_emb[i, k], whole=False), data.sec_cov[i, k])
                t.learned = lb
                live = bool(fusion_mod.should_blur(t)) and bool(data.ysc[i] >= P["CONF"] or (data.anime_used and data.asc[i] >= P["ANIME_CONF"]))
                if live != bool(R.blur[i]):
                    bad += 1
                    if bad <= 5:
                        print(f"  flag decision MISMATCH crop {data.names[i]}: live {live}, fast {bool(R.blur[i])}")
    finally:
        cfg.FEEDBACK_SIM, cfg.FEEDBACK_STRENGTH, body.memory, cfg.DEBUG_FLIPS = saved
    print(f"verify flags: {'all agree' if not bad else f'{bad} MISMATCHES'}")
    return bad == 0


if __name__ == "__main__":
    main()
