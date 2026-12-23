"""The live program: loads the models, starts the pipeline and shows the overlay."""
import os
import signal
import sys
import threading

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from screenblur import paths
from screenblur import settings as cfg
from screenblur.clock import time
from screenblur.live.overlay import Overlay
from screenblur.live.pipeline import Pipeline
from screenblur.settings import write_config
from screenblur.live.windows import list_windows
from screenblur.models.loader import load_models


def main():
    paths.ensure_dirs()
    if "--write-config" in sys.argv:                     # helper: a config.json with every current setting
        i = sys.argv.index("--write-config")
        write_config(sys.argv[i + 1] if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--")
                     else paths.CONFIG)
        sys.exit(0)
    if "--list-windows" in sys.argv:                     # helper: find an app's .exe name
        print("Visible windows (put the exe name in target_apps.txt):")
        for exe, (x, y, w, h), title in sorted(list_windows(os.getpid(), {}, with_title=True)):
            if title and w >= cfg.MIN_WINDOW_PX and h >= cfg.MIN_WINDOW_PX:
                print(f"  {exe:<28} {w}x{h}  {title[:60]}")
        sys.exit(0)

    person_sess, face_stages, body, scan_stage, anime = load_models()

    app = QApplication(sys.argv)
    overlay = Overlay()
    pipeline = Pipeline(person_sess, face_stages, body, scan_stage, overlay.patches_ready.emit, anime)

    def shutdown(*_):
        """Hide the overlay at once, stop the capture, and end the process for certain."""
        print("stopping...")
        try:
            overlay.hide()
            threading.Thread(target=pipeline.cam.stop, daemon=True).start()
            time.sleep(0.3)
        finally:
            os._exit(0)                                  # leftover threads can't keep it alive

    # Python only runs signal handlers when it executes bytecode, and Qt's event loop sits in
    # C++ most of the time. This timer wakes Python up regularly so Ctrl+C is noticed.
    signal.signal(signal.SIGINT, shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, shutdown)
    wake = QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(100)
    app.aboutToQuit.connect(shutdown)
    app.exec()
    shutdown()
