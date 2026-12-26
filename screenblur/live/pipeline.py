"""Capture, detection, tracking and worker threads."""
import math
import os
import threading
import traceback

import cv2
import numpy as np

from screenblur import settings as cfg
from screenblur import stats
from screenblur.clock import time
from screenblur.core.checks import body_crop, check_body, check_ext_body, check_person
from screenblur.core.fusion import (body_factor, fused_p, gate_factor, only_part, person_p, scan_blur_box, should_blur,
                                    style_amount, vetoed)
from screenblur.core.geometry import body_box_from_face, expand_box, iou, merge_boxes
from screenblur.core.regions import dedupe, inside_any, jobs_bbox, plan_jobs
from screenblur.core.sections import SECTION_KEYS
from screenblur.core.track import StillGate, Track, update_tracks
from screenblur.live.hotkeys import Hotkeys
from screenblur.live.keys import beep, cursor_pos
from screenblur.live.patches import make_patch
from screenblur.live.recorder import Recorder
from screenblur.live.windows import TargetList, list_windows
from screenblur.models.person import detect


# ---- pipeline threads ---------------------------------------------------------
class Pipeline:
    def __init__(self, person_sess, face_stages, body, scan_stage, emit, anime=None, start=True):
        self.person_sess, self.body, self.emit = person_sess, body, emit
        self.anime = anime                # AnimeDetector or None
        self.anime_res = None             # (boxes, weak boxes, cumulative shift at that time, time finished)
        self.anime_useful_t = 0.0         # last time the anime detector found a box YOLO had nothing near
        self.cum = (0.0, 0.0)             # total scroll shift applied to boxes so far
        self.tracks, self.face_tracks = [], []           # person tracks, scan-found face tracks
        self.grave = []                   # recently dead person tracks (see GRAVE_S)
        self.last_flag = None             # track of the last flag made (for undo)
        self.debug_view = False           # hotkey: draw boxes and evidence on the overlay
        self.had_dbg = False
        self.recorder = None              # hotkey: a Recorder while recording
        self.fps = 0.0
        self.last_blur = []               # boxes blurred in the last processed frame
        self.anime_gate = StillGate(cfg.STILL_DIFF, cfg.STILL_MAX_S)
        self.scan_gate = StillGate(cfg.STILL_DIFF, cfg.STILL_MAX_S)
        self.anime_last = self.scan_last = -1e9
        self.lock = threading.Lock()
        self.latest_frame = None
        self.prev_thumb = self.prev_bbox = None          # scene-cut state
        self.prev_gray = self.prev_gray_bbox = None      # motion state
        self.hann = {}
        self.had_patches = False
        self.paused = False           # hotkey: everything idles and the overlay is cleared
        self.vel = (0.0, 0.0)         # scroll velocity of the scanned area, screen px/s
        self.prev_t0 = None
        self.reveal = False           # hotkey (held): tracking continues, nothing is drawn
        self.pause_cleared = False
        self.windows = []             # target window rects; None = whole screen; [] = scan nothing
        if not start:                     # replay.py drives the pipeline itself, frame by frame
            return
        os.environ["DXCAM_WINRT_BORDER_REQUIRED"] = "0"
        os.environ["DXCAM_WINRT_CURSOR_CAPTURE"] = "0"
        import dxcam                      # only the live program needs screen capture
        self.cam = dxcam.create(output_color="RGB", backend="winrt")
        self.cam.start(target_fps=30)
        threading.Thread(target=self.watcher_loop, daemon=True, name="watcher").start()
        threading.Thread(target=self.detector_loop, daemon=True, name="detector").start()
        for stage in face_stages:
            threading.Thread(target=self.worker_loop, args=(stage,), daemon=True, name="worker").start()
        if scan_stage is not None:
            threading.Thread(target=self.scan_loop, args=(scan_stage,), daemon=True, name="scan").start()
        if anime is not None:
            threading.Thread(target=self.anime_loop, daemon=True, name="anime").start()
        Hotkeys(self).start()

    # -- hotkey actions (run on short-lived threads, never on the latency path) --
    def toggle_pause(self):
        self.paused = not self.paused
        print("PAUSED: no capture processing, no blur" if self.paused else "RESUMED")
        beep(500, 120) if self.paused else beep(1000, 120)

    def toggle_debug(self):
        self.debug_view = not self.debug_view
        print("debug view ON: red = blurred, green = not blurred, grey = undecided, dashed = held (not detected this "
              "loop), white / orange / magenta outlines = raw YOLO / weak / anime detections" if self.debug_view
              else "debug view OFF")
        beep(800, 60) if self.debug_view else beep(600, 60)

    def toggle_record(self):
        if self.recorder is None:
            self.recorder = Recorder(self.windows)
            print(f"RECORDING to {self.recorder.dir} (stops by itself after {cfg.RECORD_MAX_S:.0f} s); "
                  f"{cfg.RECORD_KEY} stops it, {cfg.MARK_KEY} marks a problem")
            beep(900, 80, 1300, 80)
        else:
            rec, self.recorder = self.recorder, None
            threading.Thread(target=rec.finish, daemon=True).start()
            beep(1300, 80, 900, 80)

    def mark_record(self):
        rec = self.recorder
        if rec is not None:
            x, y = cursor_pos()
            rec.mark(x, y)
            print(f"marked at {rec.seconds():.1f} s, cursor ({x}, {y})")
            beep(1500, 40)

    def flag_person(self, sign, not_person=False):
        """Flag the person nearest the cursor: sign +1 = should be blurred, -1 = should not."""
        body = self.body
        if self.paused:
            return
        if not hasattr(body, "add_example"):
            print("flag: needs the CLIP body stage (python -m screenblur build-clip)")
            return
        frame = self.latest_frame
        if frame is None:
            return
        cx, cy = cursor_pos()
        best = None
        with self.lock:
            for t in self.tracks + self.face_tracks:
                if t.miss:
                    continue
                x, y, w, h = t.box
                d = math.hypot(max(x - cx, 0, cx - (x + w)), max(y - cy, 0, cy - (y + h)))
                if d <= cfg.FEEDBACK_MAX_DIST and (best is None or (d, w * h) < best[0]):
                    best = ((d, w * h), t)
        if best is None:
            print(f"flag: no person near the cursor ({cx}, {cy})")
            beep(300, 150)
            return
        t = best[1]
        crop = body_crop(frame, t.face_box if t.face_box is not None else t.box)   # scan faces: the head
        if crop is None:
            print("flag: that person is too small to learn from (see BODY_MIN_PX)")
            beep(300, 150)
            return
        t0 = time.perf_counter()
        emb = body.embed(crop)
        t.pin = cfg.FEEDBACK_STRENGTH * sign                    # takes effect on the next frame, before any disk work
        self.last_flag = t
        t.decision = None
        t1 = time.perf_counter()
        kind = "notperson" if not_person else "blur" if sign > 0 else "unblur"
        info = None
        if t.face_box is None:                              # where the person is in the picture, for tune
            x, y, w, h = t.box
            fh, fw = frame.shape[:2]
            x0, y0 = max(0, x - int(w * 0.05)), max(0, y - int(h * 0.03))
            bx, by = max(0, x), max(0, y)
            info = {"box_in_crop": [int(bx - x0), int(by - y0), int(min(fw, x + w) - bx), int(min(fh, y + h) - by)]}
        n = body.add_example(emb, sign, crop, kind, info)   # saves the picture and the memory (disk)
        t.learned = body.learned_bias(emb)
        print(f"flagged: {'NOT A PERSON' if not_person else 'BLUR' if sign > 0 else 'DON'+chr(39)+'T blur'} ({n} examples remembered; "
              f"embed {(t1 - t0) * 1000:.0f} ms, save {(time.perf_counter() - t1) * 1000:.0f} ms)")
        if sign > 0:
            beep(1200, 50, 1800, 50)                        # flagged BLUR: rising pair
        else:
            beep(1800, 50, 1200, 50)                        # flagged DON'T blur: falling pair

    def undo_flag(self):
        left = self.body.undo_example() if hasattr(self.body, "undo_example") else None
        if left is None:
            print("undo: nothing to undo from this session")
            return
        with self.lock:
            for t in self.tracks + self.face_tracks:
                t.learned, t.decision, t.body_sig = 0.0, None, None   # recomputed at the next body reading
            if self.last_flag is not None:
                self.last_flag.pin = 0.0
                self.last_flag = None
        print(f"undid the last flag ({left} examples remain)")
        beep(700, 70, 700, 70)                              # undo: low double beep

    def is_scene_cut(self, frame, jobs):
        """Scene cut inside the scanned area only (desktop changes elsewhere don't count)."""
        if not jobs:
            self.prev_thumb = self.prev_bbox = None
            return False
        x0, y0, x1, y1 = bbox = jobs_bbox(jobs)
        # every 8th pixel each way is plenty to tell a cut, and far cheaper than averaging the whole screen
        thumb = cv2.resize(frame[y0:y1:8, x0:x1:8], (32, 18),
                           interpolation=cv2.INTER_AREA).astype(np.int16)
        prev, prev_bbox = self.prev_thumb, self.prev_bbox
        self.prev_thumb, self.prev_bbox = thumb, bbox
        # A moved or resized window isn't a cut: the thumbnails wouldn't be comparable.
        return (prev is not None and prev_bbox == bbox and
                float(np.abs(thumb - prev).mean()) > cfg.SCENE_CUT_THRESHOLD)

    def estimate_shift(self, frame, jobs):
        """Dominant translation (dx, dy), in screen pixels, of the scanned area since the last
        frame (a scroll, a pan), or None if there isn't a clean one."""
        if not cfg.MOTION_COMP or not jobs:
            self.prev_gray = self.prev_gray_bbox = None
            return None
        x0, y0, x1, y1 = bbox = jobs_bbox(jobs)
        sw, sh = max(8, (x1 - x0) // cfg.MOTION_SCALE), max(8, (y1 - y0) // cfg.MOTION_SCALE)
        small = cv2.resize(frame[y0:y1, x0:x1], (sw, sh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        prev, prev_bbox = self.prev_gray, self.prev_gray_bbox
        self.prev_gray, self.prev_gray_bbox = gray, bbox
        if prev is None or prev_bbox != bbox or prev.shape != gray.shape:
            return None
        win = self.hann.get(gray.shape)
        if win is None:
            win = self.hann[gray.shape] = cv2.createHanningWindow((sw, sh), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(prev, gray, win)
        dx, dy = dx * cfg.MOTION_SCALE, dy * cfg.MOTION_SCALE
        if (response < cfg.MOTION_MIN_RESPONSE or (abs(dx) < 1 and abs(dy) < 1)
                or abs(dx) > (x1 - x0) / 2 or abs(dy) > (y1 - y0) / 2):
            return None
        return dx, dy

    def detect_jobs(self, frame, jobs):
        """Run the person detector on each planned region; return boxes in screen coordinates."""
        boxes, weak = [], set()
        for (rx, ry, rw, rh), keep in jobs:
            for (x, y, w, h), sc in detect(self.person_sess, frame[ry:ry + rh, rx:rx + rw]):
                box = (x + rx, y + ry, w, h)
                if keep is None or inside_any(box, keep):
                    boxes.append(box)
                    if sc < cfg.CONF:
                        weak.add(box)
        return (dedupe(boxes) if len(jobs) > 1 else boxes), weak

    # -- watcher thread: where are the target windows right now? --
    def watcher_loop(self):
        targets, cache = TargetList(cfg.TARGET_APPS_FILE), {}
        my_pid, last_clear = os.getpid(), time.monotonic()
        while True:
            try:
                if time.monotonic() - last_clear > 30:           # process ids get reused
                    cache.clear()
                    last_clear = time.monotonic()
                apps = targets.refresh()
                if apps:
                    self.windows = [rect for _, rect, _ in list_windows(my_pid, cache, only=apps)]
                else:
                    self.windows = None                          # nothing listed: whole screen
            except Exception:
                traceback.print_exc()
            time.sleep(cfg.WINDOW_POLL_S)

    def process_frame(self, frame, t0):
        """Everything the detector loop does for one captured frame (also used by replay.py)."""
        start = time.perf_counter()
        self.latest_frame = frame
        fh, fw = frame.shape[:2]
        jobs = plan_jobs(self.windows, fw, fh)
        with stats.span("frame", "scene-cut check"):
            cut = self.is_scene_cut(frame, jobs)
        t1 = time.perf_counter()
        shift = self.estimate_shift(frame, jobs)
        dt = (t0 - self.prev_t0) if self.prev_t0 else 0.0
        self.prev_t0 = t0
        self.fps = 1.0 / dt if dt > 0 else 0.0
        if shift and 0.005 < dt < 0.2 and not cut:
            a = 0.6                                  # smooth the speed a little
            self.vel = (a * shift[0] / dt + (1 - a) * self.vel[0],
                        a * shift[1] / dt + (1 - a) * self.vel[1])
        else:                                        # no clean scroll: fade out quickly
            vx, vy = self.vel[0] * 0.4, self.vel[1] * 0.4
            self.vel = (vx if abs(vx) > 20 else 0.0, vy if abs(vy) > 20 else 0.0)
        stats.add("frame", "scroll (motion) estimate", (time.perf_counter() - t1) * 1000)
        boxes, weak = self.detect_jobs(frame, jobs)
        t2 = time.perf_counter()
        extra = set()
        if self.anime is not None:
            if cut:
                self.anime_res = None
            else:
                ab, aweak = self.anime_boxes_now()
                n_yolo = len(boxes)
                boxes = merge_boxes(boxes, ab)
                extra = set(boxes[n_yolo:])
                weak |= aweak & extra
                if any(not any(iou(a, p) > 0.0 for p in boxes[:n_yolo]) for a in extra):
                    self.anime_useful_t = time.monotonic()   # it found someone YOLO had nothing near
        stats.add("frame", "merge anime boxes", (time.perf_counter() - t2) * 1000)
        if cfg.RECOVER:
            with stats.span("frame", "second look at lost people"):
                self.recover(frame, boxes, weak, shift)
        t3 = time.perf_counter()
        with self.lock:
            if cut:                              # new scene: old identities are void
                self.tracks.clear()
                self.face_tracks.clear()
                self.grave.clear()
                if cfg.TIMING:
                    print("scene cut: tracks reset")
            elif shift:                          # scrolling: move boxes with the content
                dx, dy = round(shift[0]), round(shift[1])
                self.cum = (self.cum[0] + dx, self.cum[1] + dy)
                for t in self.tracks + self.face_tracks:
                    t.shift(dx, dy)
            update_tracks(self.tracks, boxes, weak, self.grave, extra)
            to_blur = [t.box for t in self.tracks if should_blur(t)]
            to_blur += [scan_blur_box(t) for t in self.face_tracks if should_blur(t)]
        t4 = time.perf_counter()
        stats.add("frame", "tracking + blur decision", (t4 - t3) * 1000)
        self.last_blur = to_blur
        patches = [] if self.reveal else [p for p in (make_patch(frame, b) for b in to_blur) if p]
        t5 = time.perf_counter()
        stats.add("frame", "make blur patches", (t5 - t4) * 1000)
        dbg = self.debug_items(boxes, weak, extra) if self.debug_view else []
        if patches or dbg or self.had_patches or self.had_dbg:     # nothing to clear and nothing to draw: skip
            self.emit((t0, patches, self.vel if cfg.MOTION_PREDICT else (0.0, 0.0), dbg))
        self.had_patches, self.had_dbg = bool(patches), bool(dbg)
        stats.add("frame", "debug view + send to overlay", (time.perf_counter() - t5) * 1000)
        stats.add("total", "frame received -> sent to overlay", (time.perf_counter() - start) * 1000)

    # -- detector thread (latency path) --
    def detector_loop(self):
        count, last_report = 0, time.perf_counter()
        while True:
            try:
                if self.paused:
                    if not self.pause_cleared:               # drop everything once, then idle
                        with self.lock:
                            self.tracks.clear()
                            self.face_tracks.clear()
                        self.prev_thumb = self.prev_bbox = None
                        self.prev_gray = self.prev_gray_bbox = None
                        self.vel, self.prev_t0 = (0.0, 0.0), None
                        self.anime_res = None
                        self.emit((time.perf_counter(), [], (0.0, 0.0)))
                        self.had_patches = False
                        self.pause_cleared = True
                    time.sleep(0.05)
                    continue
                self.pause_cleared = False
                tw = time.perf_counter()
                frame = self.cam.get_latest_frame()      # waits for a new frame
                if frame is None:
                    continue
                t0 = time.perf_counter()
                stats.add("wait", "waiting for a new frame (idle)", (t0 - tw) * 1000)
                self.process_frame(frame, t0)
                rec = self.recorder
                if rec is not None and not rec.add(frame):       # RECORD_MAX_S reached
                    self.toggle_record()
                count += 1
                if cfg.TIMING and t0 - last_report >= cfg.TIMING_EVERY_S:
                    self.report(count, t0 - last_report)
                    count, last_report = 0, t0
            except Exception:
                traceback.print_exc()
                time.sleep(0.1)

    def report(self, frames, seconds):
        """The timing tables of the last few seconds."""
        parts = [f"\n==== timing, last {seconds:.0f} s: {frames} frames, {len(self.tracks)} people, "
                 f"{len(self.face_tracks)} scan faces ====",
                 stats.table("frame", "FRAME PATH (in order, every frame)", frames),
                 stats.table("total", "WHOLE FRAME"),
                 stats.table("wait", "IDLE (not part of the delay's work)"),
                 stats.table("new", "NEW PERSON, before the first blur (ms since first detected)"),
                 stats.table("models", "MODELS (per run; face / body / scan / anime run beside the frame path)"),
                 stats.table("screen", "ON SCREEN (ms from frame received)")]
        print("\n".join(p for p in parts if p))

    def debug_items(self, boxes, weak, extra):
        """What the debug view draws: [(x, y, w, h, (r, g, b), text, style)], style solid / dash / thin / hud."""
        def m(vals):
            return "-" if not vals else f"{sum(vals) / len(vals):.2f}"
        items = []
        if cfg.DEBUG_VIEW_RAW:
            for b in boxes:
                col = (255, 160, 0) if b in weak else (255, 0, 255) if b in extra else (255, 255, 255)
                items.append((*b, col, "", "thin"))
        tracks, faces = list(self.tracks), list(self.face_tracks)
        for t in tracks + faces:
            p = fused_p(t)
            col = (255, 70, 70) if t.decision else (70, 220, 70) if t.decision is not None else (190, 190, 190)
            tags = []
            if t.miss:
                tags.append(f"HELD {t.miss}")
            if t.weak:
                tags.append("weak")
            if t.extra:
                tags.append("anime")
            if t.face_box is not None:
                tags.append("scan")
            if style_amount(t) > 0:
                tags.append(f"drawn {style_amount(t):.2f}")
            for k, (rd, _c) in sorted(t.sec.items()):
                if rd:
                    tags.append(f"{SECTION_KEYS[k].lower()} {sum(rd) / len(rd):.2f}")
            if only_part(t):
                tags.append("BODY PART")
            if vetoed(t):
                tags.append(f"NOT A PERSON ({person_p(t):.2f})")
            if gate_factor(t) < 0.99:
                tags.append(f"gate x{gate_factor(t):.2f}")
            if t.pin:
                tags.append(f"flag {t.pin:+.0f}")
            if t.learned:
                tags.append(f"mem {t.learned:+.1f}")
            bw = f" x{body_factor(t):.2f}" if (t.vis is not None and t.body_readings) else ""
            text = f"{'-' if p is None else f'{p:.2f}'}  face {m(t.readings)}  body {m(t.body_readings)}{bw}  " + " ".join(tags)
            box = t.face_box if (t.face_box is not None and not t.ext_on) else t.box
            items.append((*box, col, text.strip(), "dash" if t.miss else "solid"))
        hud = [f"debug view | {self.fps:.0f} fps | people {len(tracks)}  scan faces {len(faces)}  remembered {len(self.grave)}",
               f"anime detector: {'off' if self.anime is None else 'fast' if self.anime_wanted() else 'idle'}"]
        rec = self.recorder
        if rec is not None:
            hud.append(f"REC {rec.seconds():.1f} s  frames {rec.n}  marks {len(rec.marks)}")
        items.append((0, 0, 0, 0, (255, 255, 255), "\n".join(hud), "hud"))
        return items

    def recover(self, frame, boxes, weak, shift):
        """Second look at established people the detector just lost: the area around where they were is
        searched again in a zoomed crop (a few times more pixels per person than the full frame). A borderline
        person the full frame misses is usually found there, and only ever keeps the same person alive."""
        sdx, sdy = (round(shift[0]), round(shift[1])) if shift else (0, 0)
        now = time.monotonic()
        with self.lock:
            lost = [t for t in self.tracks if t.hits >= 3 and now - t.last_recover >= 0.1 and
                    not any(iou((t.box[0] + sdx, t.box[1] + sdy, t.box[2], t.box[3]), b) >= 0.3 for b in boxes)]
        fh, fw = frame.shape[:2]
        for t in lost[:cfg.RECOVER_MAX]:
            t.last_recover = now
            x, y, w, h = t.box
            x, y = x + sdx, y + sdy
            px, py = int(w * 0.5), int(h * 0.25)
            rx0, ry0, rx1, ry1 = max(0, x - px), max(0, y - py), min(fw, x + w + px), min(fh, y + h + py)
            if rx1 - rx0 < 48 or ry1 - ry0 < 48:
                continue
            best = None
            for (bx, by, bw, bh), _ in detect(self.person_sess, frame[ry0:ry1, rx0:rx1], timed=False):
                box = (bx + rx0, by + ry0, bw, bh)
                o = iou(box, (x, y, w, h))
                if o >= 0.3 and (best is None or o > best[0]):
                    best = (o, box)
            if best is not None:
                boxes.append(best[1])
                weak.add(best[1])

    def anime_boxes_now(self):
        """The latest anime boxes (and which of them are weak), moved along with any scrolling since the
        frame they came from."""
        res = self.anime_res
        if res is None:
            return [], set()
        boxes, weak, cum0, ts = res
        if time.monotonic() - ts > cfg.ANIME_MAX_AGE_S:
            return [], set()
        dx, dy = round(self.cum[0] - cum0[0]), round(self.cum[1] - cum0[1])
        sh = lambda b: (b[0] + dx, b[1] + dy, b[2], b[3])
        return [sh(b) for b in boxes], {sh(b) for b in weak}

    def anime_wanted(self):
        """The anime detector only earns its CPU when it finds somebody YOLO doesn't, or somebody on screen looks
        drawn. Otherwise it runs at ANIME_IDLE_INTERVAL_S instead of ANIME_INTERVAL_S."""
        if time.monotonic() - self.anime_useful_t < cfg.ANIME_IDLE_AFTER_S:
            return True
        return any(style_amount(t) > 0 for t in list(self.tracks) + list(self.face_tracks))

    def anime_step(self, frame):
        """One pass of the anime detector on this frame (also used by replay.py). Returns how long it took, or
        None when it was skipped (too soon, or nothing moved)."""
        now = time.monotonic()
        if now - self.anime_last < (cfg.ANIME_INTERVAL_S if self.anime_wanted() else cfg.ANIME_IDLE_INTERVAL_S):
            return None
        if self.anime_gate.skip(frame):                  # nothing moved: keep the boxes alive, don't re-detect
            res = self.anime_res
            if res is not None:
                self.anime_res = (res[0], res[1], res[2], now)
            return None
        self.anime_last = now
        cum0 = self.cum
        fh, fw = frame.shape[:2]
        boxes, weak = [], set()
        for (rx, ry, rw, rh), keep in plan_jobs(self.windows, fw, fh):
            for (x, y, w, h), sc in self.anime.detect(frame[ry:ry + rh, rx:rx + rw]):
                box = (x + rx, y + ry, w, h)
                if keep is None or inside_any(box, keep):
                    boxes.append(box)
                    if sc < cfg.ANIME_CONF:
                        weak.add(box)
        self.anime_res = (boxes, weak, cum0, time.monotonic())
        return time.monotonic() - now

    def anime_loop(self):
        last_frame = None
        while True:
            try:
                if self.paused:
                    time.sleep(0.05)
                    continue
                frame = self.latest_frame
                if frame is None or frame is last_frame:
                    time.sleep(0.01)
                    continue
                last_frame = frame
                took = self.anime_step(frame)
                if took is None:
                    time.sleep(0.02)
                    continue
                stats.add("models", "anime detector (whole)", took * 1000)
            except Exception:
                traceback.print_exc()
                time.sleep(0.1)

    # -- worker threads: face checks and body checks, most overdue first --
    def claim_work(self):
        now = time.monotonic()
        best = None                                       # (overdue_seconds, kind, track)
        with self.lock:
            for t in self.tracks:
                if t.busy or t.miss > 0:
                    continue
                n = len(t.readings)
                bonus = 100.0 if not t.readings and not t.body_readings else (-0.3 if t.extra else 0.0)
                if t.pending or 0 < n < cfg.VOTES_NEEDED:
                    gap = cfg.RECHECK_VOTING_S               # still deciding: look again soon
                elif n == 0:
                    gap = cfg.RECHECK_UNKNOWN_S              # no face seen yet
                else:
                    gap = cfg.RECHECK_STABLE_S               # settled: slow re-checks
                over = now - t.last_check - gap
                if over >= 0 and (best is None or over + bonus > best[0]):
                    best = (over + bonus, "face", t)           # people with no reading at all go first
                if self.body:
                    bgap = cfg.BODY_FAST_S if len(t.body_readings) < cfg.VOTES_NEEDED else cfg.BODY_STABLE_S
                    over = now - t.last_body_check - bgap
                    if over >= 0 and (best is None or over + bonus > best[0]):
                        best = (over + bonus, "body", t)
            if self.body and hasattr(self.body, "learned_bias"):    # scan-found faces: memory, gear, body
                for t in self.face_tracks:
                    if t.busy or t.face_box is None:
                        continue
                    bgap = cfg.BODY_FAST_S if t.ext_n < cfg.VOTES_NEEDED else cfg.BODY_STABLE_S
                    over = now - t.last_body_check - bgap
                    if over >= 0 and (best is None or over > best[0]):
                        best = (over, "ext", t)
            if best:
                best[2].busy = True
        return (best[1], best[2]) if best else (None, None)

    def worker_loop(self, stage):
        while True:
            try:
                if self.paused:
                    time.sleep(0.05)
                    continue
                frame = self.latest_frame
                kind, t = self.claim_work() if frame is not None else (None, None)
                if t is None:
                    time.sleep(0.005)
                    continue
                if not t.first_claimed and t.face_box is None:
                    t.first_claimed = True
                    stats.add("new", "waited for a free worker", (time.monotonic() - t.born) * 1000)
                started = time.perf_counter()
                try:
                    if kind == "face":
                        check_person(stage, frame, t)
                    elif kind == "ext":
                        check_ext_body(self.body, frame, t)
                    else:
                        check_body(self.body, frame, t)
                finally:
                    label = {"face": "face check", "body": "body check", "ext": "scan-face body check"}[kind]
                    stats.add("models", label + " (whole)", (time.perf_counter() - started) * 1000)
                    if kind == "face":
                        t.last_check = time.monotonic()
                    else:
                        t.last_body_check = time.monotonic()
                    t.busy = False
            except Exception:
                traceback.print_exc()
                time.sleep(0.1)

    # -- scan thread: faces that have no person box --
    def merge_scan(self, dets, shape, now):
        fh, fw = shape
        person_boxes = [t.box for t in self.tracks if t.miss == 0]
        for (x, y, w, h), p in dets:
            cx, cy = x + w / 2, y + h / 2
            if any(bx <= cx <= bx + bw and by <= cy <= by + bh for bx, by, bw, bh in person_boxes):
                continue                                  # inside a person box: handled there
            if cfg.SCAN_BODY_ESTIMATE:
                box = body_box_from_face(x, y, w, h, fw, fh)
                face_box = expand_box(x, y, w, h, cfg.SCAN_FACE_GROW, fw, fh)
                uy = min(fh, int(y + h))                      # the area below the face
                under = (box[0], uy, box[2], box[1] + box[3] - uy) if box[1] + box[3] > uy else None
            else:
                box = face_box = expand_box(x, y, w, h, cfg.SCAN_EXPAND, fw, fh)
                under = None
            if box[2] < 8 or box[3] < 8:
                continue
            match = max(self.face_tracks, key=lambda t: iou(t.box, box), default=None)
            if match is not None and iou(match.box, box) >= 0.3:
                match.box, match.face_box, match.under_box, match.last_seen = box, face_box, under, now
                match.add_reading(p)
            else:
                t = Track(box)
                t.face_box, t.under_box = face_box, under
                t.last_seen = now
                t.add_reading(p)
                self.face_tracks.append(t)
        self.face_tracks = [t for t in self.face_tracks if now - t.last_seen <= cfg.FACE_TRACK_TTL_S]

    def scan_step(self, stage, frame):
        """One pass of the full-screen face scan on this frame (also used by replay.py). Returns how long it
        took, or None when it was skipped (too soon, or nothing moved)."""
        now = time.monotonic()
        if now - self.scan_last < cfg.SCAN_INTERVAL_S:
            return None
        if self.scan_gate.skip(frame):                   # nothing moved: the faces are still where they were
            with self.lock:
                for t in self.face_tracks:
                    t.last_seen = now
            return None
        self.scan_last = now
        fh, fw = frame.shape[:2]
        dets = []
        for (rx, ry, rw, rh), keep in plan_jobs(self.windows, fw, fh):
            for (x, y, w, h), p in stage.scan(frame[ry:ry + rh, rx:rx + rw]):
                box = (x + rx, y + ry, w, h)
                if keep is None or inside_any(box, keep):
                    dets.append((box, p))
        with self.lock:
            self.merge_scan(dets, frame.shape[:2], now)
        return time.monotonic() - now

    def scan_loop(self, stage):
        last_frame = None
        while True:
            try:
                if self.paused:
                    time.sleep(0.05)
                    continue
                frame = self.latest_frame
                if frame is None or frame is last_frame:
                    time.sleep(0.02)
                    continue
                last_frame = frame
                took = self.scan_step(stage, frame)
                if took is None:
                    time.sleep(0.05)
                    continue
                stats.add("models", "face scan (whole)", took * 1000)
            except Exception:
                traceback.print_exc()
                time.sleep(0.1)
