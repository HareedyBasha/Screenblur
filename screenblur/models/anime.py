"""Optional second person detector for drawn characters."""
import cv2
import numpy as np

from screenblur import settings as cfg
from screenblur.models.sessions import make_session


class AnimeDetector:
    """YOLOv8-style person detector trained on anime art (the deepghs anime_person_detection models).

    Same preprocessing as the main detector: RGB, 0-1, channels first, letterboxed. Output
    [1, 4 + classes, N] (centre x, y, w, h, class scores), or [1, N, 6] for end-to-end exports."""

    def __init__(self, path, device, threads):
        self.sess = make_session(path, device, threads)
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        if isinstance(h, int) and isinstance(w, int):
            self.mw, self.mh = w, h                       # fixed-size model
        else:                                             # any size: use the setting
            self.mw, self.mh = cfg.ANIME_IMGSZ
        self.mw, self.mh = max(32, self.mw // 32 * 32), max(32, self.mh // 32 * 32)
        self.debug_left = 3 if cfg.DEBUG_RAW else 0
        used = self.sess.get_providers()[0]
        print(f"anime person detector: {used}, input {self.mw}x{self.mh}")

    def detect(self, rgb):
        """[((x, y, w, h), score)] in the pixels of the given RGB picture."""
        h, w = rgb.shape[:2]
        r = min(self.mw / w, self.mh / h)
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        canvas = np.full((self.mh, self.mw, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh))
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]).astype(np.float32) / 255.0
        out = np.asarray(self.sess.run(None, {self.name: blob})[0])
        arr = out[0]
        if self.debug_left:
            print(f"anime detector raw output: shape {tuple(out.shape)}")
            self.debug_left -= 1
        if arr.ndim == 2 and arr.shape[-1] == 6:          # end-to-end: x0, y0, x1, y1, score, class
            keep = arr[:, 4] > cfg.ANIME_CONF_LOW
            arr = arr[keep]
            boxes = [[int(a / r), int(b / r), int((c - a) / r), int((d - b) / r)]
                     for a, b, c, d in arr[:, :4]]
            scores = arr[:, 4].tolist()
        else:                                             # [4 + classes, N] (or its transpose)
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            scores_all = arr[:, 4:].max(axis=1)
            keep = scores_all > cfg.ANIME_CONF_LOW
            arr, scores = arr[keep], scores_all[keep].tolist()
            boxes = [[int((cx - bw / 2) / r), int((cy - bh / 2) / r), int(bw / r), int(bh / r)]
                     for cx, cy, bw, bh in arr[:, :4]]
        if not boxes:
            return []
        idx = cv2.dnn.NMSBoxes(boxes, scores, cfg.ANIME_CONF_LOW, cfg.ANIME_IOU)
        res = []
        for i in np.array(idx).flatten():
            x, y, bw, bh = boxes[i]
            x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                res.append(((x0, y0, x1 - x0, y1 - y0), float(scores[i])))
        return res
