"""Body stage: CLIP (or the PaddleClas fallback), plus the flag memory."""
import json
import os
import shutil
import threading

import cv2
import numpy as np
import onnxruntime as ort

from screenblur import paths
from screenblur.core import classifier, combine
from screenblur import settings as cfg
from screenblur import stats
from screenblur.clock import time
from screenblur.models.sessions import make_session, no_spin


# ---- body stage ---------------------------------------------------------------
class ClipStage:
    """Whole-person classifier: CLIP image embedding vs "woman" / "man" text prompts.

    CLIP was trained on web-scale images including games, illustration and anime, so it copes
    with stylized characters better than models trained on surveillance photos. The image
    encoder and the text embeddings are made once by export_clip.py."""

    def __init__(self, image_model, prompts_file, threads):
        self.sess = make_session(image_model, cfg.CLIP_DEVICE, threads)
        used = self.sess.get_providers()[0]
        print(f"CLIP: {used}, {max(1, cfg.CLIP_VIEWS)} view(s) per reading")
        if cfg.CLIP_DEVICE == "gpu" and not used.startswith("Dml"):
            print("WARNING: the GPU backend did not load for CLIP; it is running on the CPU "
                  "(see the README's GPU check).")
        self.cache_sig = f"views{max(1, cfg.CLIP_VIEWS)}"        # the flag cache is only valid for the same views
        self.name = self.sess.get_inputs()[0].name
        d = np.load(prompts_file)
        self.mean = d["mean"].astype(np.float32)
        self.std = d["std"].astype(np.float32)
        self.size = int(d["size"])
        cls = np.stack([d["female"].mean(axis=0), d["male"].mean(axis=0)]).astype(np.float32)
        self.cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)    # [female, male] embeddings
        self.classifier = classifier.load(paths.CLASSIFIER, self.cls[0] - self.cls[1])
        self.person_head = classifier.load(paths.PERSON_HEAD, self.cls[0] - self.cls[1], "person check")
        if cfg.PERSON_VETO > 0:
            print("person check: " + ("on" if self.person_head else "set, but not trained (python -m screenblur tune)"))
        if cfg.CLIP_CLASSIFIER:
            print("CLIP classifier: " + ("on" if self.classifier else "set, but not trained (python -m screenblur tune)"))
        self.pad = (self.mean * 255).astype(np.uint8)
        # optional "is there a body" prompts (added by add_body_prompts.py)
        self.has_presence = "body" in d.files and "nobody" in d.files
        if self.has_presence:
            pres = np.stack([d["body"].mean(axis=0), d["nobody"].mean(axis=0)]).astype(np.float32)
            self.pres = pres / np.linalg.norm(pres, axis=1, keepdims=True)   # [body, not a body]
        elif cfg.SCAN_BODY_ESTIMATE:
            print("note: no 'is it a body' prompts in clip_prompts.npz (run python -m screenblur build-clip); "
                  "scan-found faces will extend over the body only when it reads feminine")
        self.gear = None                          # optional "helmet / mask / combat gear" prompts
        if "gear" in d.files:
            g = d["gear"].mean(axis=0).astype(np.float32)
            self.gear = g / (np.linalg.norm(g) + 1e-8)
        elif cfg.GEAR_CLASS:
            print("note: no gear prompts in clip_prompts.npz (run python -m screenblur build-clip) - "
                  "covered/armored people are judged like everyone else")
        self.part = None                          # optional "only a hand / arm / foot" vs "a person" prompts
        if "part" in d.files and "whole" in d.files:
            pw = np.stack([d["part"].mean(axis=0), d["whole"].mean(axis=0)]).astype(np.float32)
            self.part = pw / np.linalg.norm(pw, axis=1, keepdims=True)     # [body part, person]
        elif cfg.PART_VETO > 0:
            print("note: no body-part prompts in clip_prompts.npz (run python -m screenblur build-clip) - "
                  "hands can still be taken for people")
        self.style = None                         # optional "real photo vs drawn" prompts
        if "photo" in d.files and "stylized" in d.files:
            st = np.stack([d["photo"].mean(axis=0), d["stylized"].mean(axis=0)]).astype(np.float32)
            self.style = st / np.linalg.norm(st, axis=1, keepdims=True)    # [photo, drawn]
        elif cfg.STYLE_ROUTER:
            print("note: no style prompts in clip_prompts.npz (run python -m screenblur build-clip) - "
                  "drawn and real people are judged the same way")
        self.part_debug = 12 if cfg.DEBUG_RAW else 0
        self.style_debug = 6 if cfg.DEBUG_RAW else 0
        self.presence_debug = 6 if cfg.DEBUG_RAW else 0
        self.debug_left = 4 if cfg.DEBUG_RAW else 0
        self.memory = None                # (embeddings N x D, signs N): +1 blur, -1 don't
        self.mem_files = []               # picture saved for each flag made this session
        self.mem_lock = threading.Lock()
        self.embed_view(np.zeros((self.size, self.size, 3), np.uint8))   # warm-up: the first run is slow
        self.load_memory()

    def embed_view(self, crop_rgb):
        """One CLIP embedding of one picture (unit length)."""
        t_a = time.perf_counter()
        h, w = crop_rgb.shape[:2]
        s = self.size / max(h, w)                                      # fit inside, no cropping
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        img = cv2.resize(crop_rgb, (max(1, round(w * s)), max(1, round(h * s))),
                         interpolation=interp)
        canvas = np.empty((self.size, self.size, 3), np.uint8)
        canvas[:] = self.pad
        y0, x0 = (self.size - img.shape[0]) // 2, (self.size - img.shape[1]) // 2
        canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        x = (canvas.astype(np.float32) / 255.0 - self.mean) / self.std
        blob = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        t_b = time.perf_counter()
        emb = np.asarray(self.sess.run(None, {self.name: blob})[0][0], dtype=np.float32)
        stats.add("models", "  CLIP: resize", (t_b - t_a) * 1000)
        stats.add("models", "  CLIP: model", (time.perf_counter() - t_b) * 1000)
        return emb / (np.linalg.norm(emb) + 1e-8)

    def embed(self, crop_rgb, views=None):
        """CLIP embedding of a crop, averaged over a few views of it (CLIP_VIEWS): the crop, its mirror image and a
        slightly tighter crop. A crop that moves a few pixels from one check to the next gives a slightly
        different reading each time; averaging the views cancels much of that, and the extra views are
        only used when the first reading is not already decisive (CLIP_VIEWS_MARGIN).
        views=1: just the crop (for questions where framing doesn't matter, like 'is there a body')."""
        n = cfg.CLIP_VIEWS if views is None else views
        e = self.embed_view(crop_rgb)
        if n <= 1:
            return e
        if cfg.CLIP_VIEWS_MARGIN > 0 and abs(cfg.CLIP_SCALE * float((self.cls[0] - self.cls[1]) @ e)) >= cfg.CLIP_VIEWS_MARGIN:
            return e
        acc = e + self.embed_view(np.ascontiguousarray(crop_rgb[:, ::-1]))
        if n >= 3:
            h, w = crop_rgb.shape[:2]
            my, mx = int(h * 0.05), int(w * 0.05)
            if h - 2 * my >= 16 and w - 2 * mx >= 16:
                acc = acc + self.embed_view(np.ascontiguousarray(crop_rgb[my:h - my, mx:w - mx]))
        return acc / (np.linalg.norm(acc) + 1e-8)

    def gear_p(self, emb):
        """p(this crop shows someone in a helmet / mask / combat gear): the gear prompts against the
        better of woman / man. 0 when the gear prompts aren't installed or GEAR_CLASS is off."""
        if self.gear is None or not cfg.GEAR_CLASS:
            return 0.0
        f = cfg.CLIP_SCALE * (self.cls @ emb)
        g = cfg.CLIP_SCALE * float(self.gear @ emb)
        return float(combine.gear_probability(f[0], f[1], g, cfg.GEAR_BIAS))

    def style_p(self, emb):
        """p(this crop is drawn: anime, cartoon, illustration), or None when the router is off or the
        style prompts aren't installed."""
        if self.style is None or not cfg.STYLE_ROUTER:
            return None
        logits = cfg.CLIP_SCALE * (self.style @ emb)
        p = float(1.0 / (1.0 + np.exp(-np.clip(logits[1] - logits[0], -50, 50))))
        if self.style_debug:
            print(f"clip style: p(drawn) = {p:.3f}")
            self.style_debug -= 1
        return p

    def part_p(self, emb):
        """p(this crop is only a hand, arm or foot). emb: one embedding, or N x D for the tuner."""
        logits = 100.0 * (emb @ self.part.T)        # fixed scale: tune changes CLIP_SCALE, PART_VETO must not move
        return combine.sig(logits[..., 0] - logits[..., 1])

    def person_p(self, emb):
        """p(this crop is a person at all), from the check tune learned on your labels."""
        return float(combine.sig(self.person_head.correction(emb)))

    def score(self, emb, whole=True):
        """p(female) of one embedding. whole=False for a section of a body: the classifier learned whole crops."""
        logits = cfg.CLIP_SCALE * (self.cls @ emb)                         # [female, male]
        z = logits[0] - logits[1]
        if whole and cfg.CLIP_CLASSIFIER and self.classifier is not None:
            z = z + self.classifier.correction(emb)
        p2 = float(combine.sig(z))
        pg = self.gear_p(emb)
        p = p2 * (1.0 - pg)                                            # gear/covered: counts less as female
        if self.debug_left:
            print(f"clip body reading: p(female) = {p2:.3f}, gear = {pg:.3f} -> {p:.3f}")
            self.debug_left -= 1
        return p

    def presence(self, emb):
        """p(this crop shows a person's body), from CLIP's 'body' vs 'not a body' prompts."""
        logits = cfg.CLIP_SCALE * (self.pres @ emb)
        p = float(1.0 / (1.0 + np.exp(-np.clip(logits[0] - logits[1], -50, 50))))
        if self.presence_debug:
            print(f"clip body presence: p(body) = {p:.3f}")
            self.presence_debug -= 1
        return p

    def learned_bias(self, emb):
        """Log-odds push from flagged examples that look like this embedding (+ blur, - don't)."""
        mem = self.memory
        if mem is None:
            return 0.0
        k = np.clip((mem[0] @ emb - cfg.FEEDBACK_SIM) / (1.0 - cfg.FEEDBACK_SIM), 0.0, 1.0)
        blur = float(k[mem[1] > 0].max()) if (mem[1] > 0).any() else 0.0
        keep = float(k[mem[1] < 0].max()) if (mem[1] < 0).any() else 0.0
        return cfg.FEEDBACK_STRENGTH * (blur - keep)

    def read(self, crop_rgb):
        """(p(female) from CLIP, learned push from the feedback memory)."""
        emb = self.embed(crop_rgb)
        return self.score(emb), self.learned_bias(emb)

    def p_female(self, crop_rgb):
        return self.read(crop_rgb)[0]

    # -- feedback memory --
    def memory_path(self):
        return os.path.join(cfg.FEEDBACK_DIR, "memory.npz")

    def load_memory(self):
        """Rebuild the memory from the pictures in feedback/blur and feedback/unblur at every start.

        The folders are the truth: delete a picture to forget that flag, move it between the folders
        to flip it, or drop in your own picture of a character. memory.npz is rewritten from them.
        feedback/cache.npz remembers the embeddings of pictures that haven't changed, so only new or
        edited pictures cost a CLIP pass."""
        t0 = time.monotonic()
        cache_path = os.path.join(cfg.FEEDBACK_DIR, "cache.npz")
        old, bak = self.memory_path(), self.memory_path() + ".bak"
        if os.path.exists(old) and not os.path.exists(cache_path) and not os.path.exists(bak):
            try:                                # first run of this scheme: keep the old memory once
                shutil.copy2(old, bak)
                print(f"feedback memory: old memory.npz kept as {os.path.basename(bak)}")
            except OSError:
                pass
        items = []                              # (name, path, sign)
        for sub, sign in (("blur", 1.0), ("unblur", -1.0), ("notperson", -1.0)):
            folder = os.path.join(cfg.FEEDBACK_DIR, sub)
            try:
                files = sorted(os.listdir(folder))
            except OSError:
                continue
            items += [(f"{sub}/{f}", os.path.join(folder, f), sign)
                      for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        cache = {}
        try:
            c = np.load(cache_path)
            csig = str(c["sig"]) if "sig" in c.files else "views1"
            if csig != self.cache_sig:
                print(f"feedback memory: embedding settings changed ({csig} -> {self.cache_sig}), "
                      f"reading the pictures again once")
            elif c["embs"].ndim == 2 and c["embs"].shape[1] == self.cls.shape[1]:
                cache = {(str(n), int(st)): e for n, st, e in zip(c["names"], c["stamps"], c["embs"])}
        except Exception:
            pass
        embs, signs, names, stamps, new, bad = [], [], [], [], 0, 0
        for name, path, sign in items:
            try:
                stamp = os.stat(path).st_mtime_ns
                e = cache.get((name, stamp))
                if e is None:
                    img = cv2.imread(path)
                    if img is None:
                        raise ValueError("unreadable picture")
                    e = self.embed(np.ascontiguousarray(img[:, :, ::-1]))    # BGR -> RGB, as when saved
                    new += 1
            except Exception as ex:
                bad += 1
                print(f"feedback memory: skipped {name} ({ex})")
                continue
            embs.append(np.asarray(e, np.float32))
            signs.append(sign)
            names.append(name)
            stamps.append(stamp)
        with self.mem_lock:
            if embs:
                self.memory = (np.stack(embs), np.array(signs, np.float32))
                os.makedirs(cfg.FEEDBACK_DIR, exist_ok=True)
                np.savez(cache_path, names=np.array(names), stamps=np.array(stamps, np.int64),
                         embs=self.memory[0], signs=self.memory[1], sig=np.array(self.cache_sig))
            else:
                self.memory = None
                if os.path.exists(cache_path):
                    os.remove(cache_path)
            self.save_memory()                  # rewrites (or removes) memory.npz
        if embs or bad:
            print(f"feedback memory: {len(embs)} flagged examples from the feedback folder "
                  f"({new} newly read, {len(embs) - new} reused"
                  f"{f', {bad} skipped' if bad else ''}) in {time.monotonic() - t0:.1f} s")

    def save_memory(self):
        os.makedirs(cfg.FEEDBACK_DIR, exist_ok=True)
        tmp = self.memory_path() + ".tmp.npz"
        if self.memory is None:
            if os.path.exists(self.memory_path()):
                os.remove(self.memory_path())
            return
        np.savez(tmp, embs=self.memory[0], signs=self.memory[1])
        os.replace(tmp, self.memory_path())

    def add_example(self, emb, sign, crop_rgb, kind=None, info=None):
        """Remember one flagged person (sign +1 = blur, -1 = don't) and keep a picture of it."""
        folder = os.path.join(cfg.FEEDBACK_DIR, kind or ("blur" if sign > 0 else "unblur"))
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}.jpg")
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(crop_rgb[:, :, ::-1]))
        if ok:
            with open(path, "wb") as f:
                f.write(buf.tobytes())
            if info:
                with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
                    json.dump(info, f)
        with self.mem_lock:
            e, sg = emb[None].astype(np.float32), np.array([sign], np.float32)
            if self.memory is not None and self.memory[0].shape[1] == e.shape[1]:
                e, sg = np.vstack([self.memory[0], e]), np.concatenate([self.memory[1], sg])
            self.memory = (e, sg)
            self.mem_files.append(path)
            self.save_memory()
            return len(sg)

    def undo_example(self):
        """Forget the last flag made in this session. Returns the examples left, or None."""
        with self.mem_lock:
            if not self.mem_files or self.memory is None:
                return None
            path = self.mem_files.pop()
            e, sg = self.memory[0][:-1], self.memory[1][:-1]
            self.memory = (e, sg) if len(sg) else None
            self.save_memory()
            for f in (path, os.path.splitext(path)[0] + ".json"):
                try:
                    os.remove(f)
                except OSError:
                    pass
            return len(sg)


class PaddleBodyStage:
    """PaddleClas PULC person-attribute model (PA100K), converted to ONNX.

    26 attribute outputs; index 22 is Female. Input size is read from the model."""

    def __init__(self, path, threads):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        no_spin(so)
        self.sess = ort.InferenceSession(path, sess_options=so, providers=cfg.CPU_PROVIDERS)
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.h = h if isinstance(h, int) else 256         # fall back to the usual 256x192
        self.w = w if isinstance(w, int) else 192
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self.debug_left = 4 if cfg.DEBUG_RAW else 0

    def p_female(self, crop_rgb):
        img = cv2.resize(crop_rgb, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        blob = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = np.asarray(self.sess.run(None, {self.name: blob})[0][0], dtype=np.float32)
        if len(out) <= cfg.BODY_GENDER_INDEX:
            raise RuntimeError(f"body model has {len(out)} outputs; expected a 26-attribute model")
        v = float(out[cfg.BODY_GENDER_INDEX])
        in_unit_range = bool(np.all((out >= 0.0) & (out <= 1.0)))
        if self.debug_left:
            print(f"paddle body model: {len(out)} outputs, female value {v:.3f}, "
                  f"treated as {'probability' if in_unit_range else 'logit'}")
            self.debug_left -= 1
        if in_unit_range:
            return v
        return float(1.0 / (1.0 + np.exp(np.clip(-v, -50, 50))))      # sigmoid


def make_body_stage():
    if cfg.BODY_BACKEND == "off":
        return None
    clip_ok = os.path.exists(cfg.CLIP_IMAGE_MODEL) and os.path.exists(cfg.CLIP_PROMPTS)
    if cfg.BODY_BACKEND in ("auto", "clip") and clip_ok:
        print("body stage: CLIP")
        return ClipStage(cfg.CLIP_IMAGE_MODEL, cfg.CLIP_PROMPTS, cfg.CLIP_THREADS)
    if cfg.BODY_BACKEND in ("auto", "paddle") and os.path.exists(cfg.BODY_MODEL):
        print("body stage: PaddleClas person-attribute")
        return PaddleBodyStage(cfg.BODY_MODEL, cfg.BODY_THREADS)
    print("WARNING: no body model found (run export_clip.py, see README). People whose face is "
          "not visible will stay 'unknown' and follow BLUR_UNKNOWN "
          f"({'they will be blurred' if cfg.BLUR_UNKNOWN else 'they will not be blurred'}).")
    return None
