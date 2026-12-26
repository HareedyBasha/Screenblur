"""Face detection and gender reading (InsightFace)."""
from insightface.app import FaceAnalysis
import numpy as np
import onnxruntime as ort

from screenblur import settings as cfg
from screenblur import stats
from screenblur.models.sessions import LockedSession, no_spin


# ---- face + gender probability ------------------------------------------------
class RecordingSession:
    """Wraps an onnxruntime session and remembers each output of the gender model, in call order.

    InsightFace only keeps the winning class, so this is how we get the raw scores."""

    def __init__(self, session):
        self._session = session
        self.outputs = []

    def run(self, *args, **kwargs):
        out = self._session.run(*args, **kwargs)
        self.outputs.append(np.array(out[0][0]))          # [female, male, age]
        return out

    def __getattr__(self, name):
        return getattr(self._session, name)


def p_female(raw):
    a, b = float(raw[0]), float(raw[1])                   # index 0 = female, 1 = male
    if 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0 and abs(a + b - 1.0) < 1e-3:
        return a                                          # already probabilities
    return float(1.0 / (1.0 + np.exp(np.clip(b - a, -50, 50))))   # softmax of two logits


class FaceStage:
    def __init__(self, device, threads, det_size=(320, 320)):
        gpu = device == "gpu"
        self.app = FaceAnalysis(name="buffalo_s", allowed_modules=["detection", "genderage"],
                                providers=cfg.GPU_PROVIDERS if gpu else cfg.CPU_PROVIDERS)
        self.app.prepare(ctx_id=0 if gpu else -1, det_size=det_size)
        if gpu:
            for m in self.app.models.values():
                try:
                    if m.session.get_providers()[0].startswith("Dml"):
                        m.session = LockedSession(m.session)
                except Exception:
                    pass
        if not gpu:
            # Best effort: InsightFace doesn't expose thread settings, so rebuild its sessions.
            try:
                so = ort.SessionOptions()
                so.intra_op_num_threads = threads
                no_spin(so)
                for m in self.app.models.values():
                    m.session = ort.InferenceSession(m.model_file, sess_options=so,
                                                     providers=cfg.CPU_PROVIDERS)
            except Exception as e:
                print("warning: could not limit face-model threads:", e)
        attr = next(m for name, m in self.app.models.items() if name != "detection")
        self.rec = RecordingSession(attr.session)
        attr.session = self.rec
        self.debug_left = 4 if cfg.DEBUG_RAW else 0

    def faces_with_p(self, bgr, min_px):
        """[(x, y, w, h, p_female)] for every confident face at least min_px wide."""
        return [f[:5] for f in self.faces_all(bgr, cfg.FACE_CONF) if f[2] >= min_px]

    def faces_all(self, bgr, min_conf):
        """[(x, y, w, h, p_female, det_score)] for every face the detector scores at least min_conf (tune.py
        stores them all and decides FACE_CONF and MIN_FACE_PX itself)."""
        self.rec.outputs.clear()
        with stats.span("models", "  face models only (InsightFace)"):
            faces = self.app.get(bgr)
        out = []
        for i, f in enumerate(faces):
            fw, fh = f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]
            if f.det_score < min_conf or i >= len(self.rec.outputs):
                continue
            raw = self.rec.outputs[i]
            if self.debug_left:
                print("gender model raw output:", np.round(raw, 3))
                self.debug_left -= 1
            out.append((float(f.bbox[0]), float(f.bbox[1]), float(fw), float(fh), p_female(raw), float(f.det_score)))
        return out

    def best_face(self, crop_bgr):
        """(p(female), face width, face height) of the largest confident face in a person's head crop, or None."""
        faces = self.faces_with_p(crop_bgr, cfg.MIN_FACE_PX)
        if not faces:
            return None
        f = max(faces, key=lambda f: f[2] * f[3])
        return f[4], f[2], f[3]

    def best_reading(self, crop_bgr):
        """p(female) for the largest confident face in a person's head crop, or None."""
        f = self.best_face(crop_bgr)
        return None if f is None else f[0]

    def scan(self, frame_rgb):
        """Full-area scan: [((x, y, w, h), p_female)] for every confident face."""
        bgr = np.ascontiguousarray(frame_rgb[:, :, ::-1])
        return [((int(x), int(y), int(w), int(h)), p)
                for x, y, w, h, p in self.faces_with_p(bgr, cfg.SCAN_MIN_FACE_PX)]
