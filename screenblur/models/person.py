"""Stage 1: the person detector."""
import cv2
import numpy as np

from screenblur import settings as cfg
from screenblur import stats
from screenblur.clock import time
from screenblur.models.sessions import make_session


def make_person_session(path, device, threads):
    sess = make_session(path, device, threads)
    used = sess.get_providers()[0]
    print(f"person detector: {used}" + (f" (adapter {cfg.GPU_ID})" if used.startswith("Dml") else ""))
    if device == "gpu" and not used.startswith("Dml"):
        print("WARNING: the GPU backend did not load; the detector is running on the CPU "
              "(see the README's GPU check).")
    return sess


def preprocess(frame, mh, mw):
    """Fit an RGB frame into the model's mh x mw input. Returns (blob, scale)."""
    h, w = frame.shape[:2]
    r = min(mw / w, mh / h)
    nw, nh = max(1, int(w * r)), max(1, int(h * r))
    canvas = np.full((mh, mw, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))
    return canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0, r


def decode(out, r, conf):
    """Model output (N x 84) to [((x, y, w, h), score)] of people above conf, in frame pixels."""
    scores = out[:, 4]                                   # class 0 = person
    keep = scores > conf
    out, scores = out[keep], scores[keep]
    if len(out) == 0:
        return []
    boxes = [[int((cx - bw / 2) / r), int((cy - bh / 2) / r), int(bw / r), int(bh / r)]
             for cx, cy, bw, bh in out[:, :4]]
    idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(), conf, cfg.IOU)
    return [(tuple(boxes[i]), float(scores[i])) for i in np.array(idx).flatten()]


def detect(sess, frame, timed=True):
    """timed=False: the caller measures the whole call itself (the second look)."""
    t_a = time.perf_counter()
    mh, mw = sess.get_inputs()[0].shape[2:4]             # e.g. 288 x 512 (static export)
    blob, r = preprocess(frame, mh, mw)
    t_b = time.perf_counter()
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].T
    t_c = time.perf_counter()
    found = decode(out, r, cfg.CONF_LOW)
    if timed:
        stats.add("frame", "person detector: resize", (t_b - t_a) * 1000)
        stats.add("frame", "person detector: model (YOLO)", (t_c - t_b) * 1000)
        stats.add("frame", "person detector: decode + NMS", (time.perf_counter() - t_c) * 1000)
    return found
