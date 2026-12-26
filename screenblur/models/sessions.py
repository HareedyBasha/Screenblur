"""ONNX Runtime session helpers shared by every model."""
import threading
from time import perf_counter

import onnxruntime as ort

from screenblur import settings as cfg
from screenblur import stats


# ---- stage 1: person detector -------------------------------------------------
DML_LOCK = threading.Lock()


class LockedSession:
    """An onnxruntime session whose Run calls take one lock shared by every DirectML session in this program.
    DirectML allows only ONE thread inside Run per session, and some onnxruntime-directml versions stall or crash when
    several threads run (different) sessions on the same adapter at once. This program has the detector thread, the
    anime thread and the CLIP / face workers, so with more than one model on the GPU (Turbo mode) every GPU call goes
    through this lock. Everything else (get_inputs, get_providers, ...) is passed through."""

    def __init__(self, sess):
        self._sess = sess

    def run(self, *args, **kwargs):
        t = perf_counter()
        with DML_LOCK:
            stats.add("models", f"GPU lock wait ({threading.current_thread().name} thread)", (perf_counter() - t) * 1000)
            return self._sess.run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._sess, name)


# ---- anime person detector (second detector, runs on its own thread) ------------
def no_spin(so):
    """Idle ONNX Runtime threads busy-wait for work by default. With several CPU models running next to a game
    that burns the cores the game and the other models need: turn it off."""
    try:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    except Exception:
        pass


def make_session(path, device, threads, gpu_id=None):
    """An onnxruntime session on "gpu" (DirectML, behind the shared lock) or "cpu" with that many threads."""
    so = ort.SessionOptions()
    if device == "gpu":
        so.enable_mem_pattern = False                    # recommended for DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = cfg.GPU_PROVIDERS if gpu_id is None else \
            [("DmlExecutionProvider", {"device_id": gpu_id}), "CPUExecutionProvider"]
    else:
        so.intra_op_num_threads = threads
        no_spin(so)
        providers = cfg.CPU_PROVIDERS
    sess = ort.InferenceSession(path, sess_options=so, providers=providers)
    if device == "gpu" and sess.get_providers()[0].startswith("Dml"):
        sess = LockedSession(sess)
    return sess
