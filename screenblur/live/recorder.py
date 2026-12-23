"""Saves frames for later replay."""
import json
import os
import queue
import threading

import cv2
import numpy as np

from screenblur import settings as cfg
from screenblur.clock import time


class Recorder:
    """Saves the raw frames the detector sees to RECORD_DIR/<time>/ (numbered JPEGs + meta.json), so that
    replay.py can run the exact same pipeline on them again, offline and deterministically."""

    def __init__(self, windows):
        self.dir = os.path.join(cfg.RECORD_DIR, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.t0 = time.perf_counter()
        self.windows = windows
        self.n, self.dropped, self.size = 0, 0, None
        self.times, self.marks = [], []
        self.q = queue.Queue(maxsize=90)
        self.writer = threading.Thread(target=self.write_loop, daemon=True)
        self.writer.start()

    def seconds(self):
        return time.perf_counter() - self.t0

    def add(self, frame):
        """False once the recording is over (RECORD_MAX_S)."""
        if self.seconds() > cfg.RECORD_MAX_S:
            return False
        try:
            self.q.put_nowait((self.n, frame.copy()))
        except queue.Full:                                # the disk can't keep up: drop, and say so
            self.dropped += 1
            return True
        self.size = [frame.shape[1], frame.shape[0]]
        self.times.append(round(self.seconds(), 4))
        self.n += 1
        return True

    def mark(self, x, y):
        self.marks.append({"frame": max(0, self.n - 1), "t": round(self.seconds(), 3), "cursor": [x, y]})

    def write_loop(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            i, frame = item
            cv2.imwrite(os.path.join(self.dir, f"{i:06d}.jpg"), np.ascontiguousarray(frame[:, :, ::-1]),
                        [cv2.IMWRITE_JPEG_QUALITY, cfg.RECORD_JPEG_QUALITY])

    def finish(self):
        self.q.put(None)
        self.writer.join()
        wins = None if self.windows is None else [list(map(int, w)) for w in self.windows]
        meta = {"frames": self.n, "times": self.times, "windows": wins, "size": self.size,
                "marks": self.marks, "dropped": self.dropped}
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f)
        print(f"recording saved: {self.n} frames ({self.dropped} dropped) in {self.dir}\n"
              f"  replay it with:  python -m screenblur replay \"{self.dir}\"")
