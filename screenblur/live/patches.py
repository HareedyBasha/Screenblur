"""Builds the blurred picture of one box."""
from PySide6.QtGui import QImage
import cv2
import numpy as np

from screenblur import settings as cfg


def make_patch(frame, box):
    """Shrink the crop and blur it small; Qt scales it back up when painting."""
    fh, fw = frame.shape[:2]
    x, y, w, h = box
    px, py = int(w * cfg.PAD), int(h * cfg.PAD)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(fw, x + w + px), min(fh, y + h + py)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = frame[y0:y1, x0:x1]
    f = max(4, min(crop.shape[:2]) // cfg.BLUR_SHORT_SIDE)
    small = cv2.resize(crop, (max(2, (x1 - x0) // f), max(2, (y1 - y0) // f)),
                       interpolation=cv2.INTER_AREA)
    small = np.ascontiguousarray(cv2.GaussianBlur(small, (5, 5), 0))
    sh, sw = small.shape[:2]
    img = QImage(small.data, sw, sh, 3 * sw, QImage.Format_RGB888).copy()
    return x0, y0, x1 - x0, y1 - y0, img
