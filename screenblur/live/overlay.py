"""The click-through overlay window."""
import ctypes

from PySide6.QtCore import QRectF
from PySide6.QtCore import QTimer
from PySide6.QtCore import QRect
from PySide6.QtCore import Qt
from PySide6.QtCore import Signal
from PySide6.QtGui import QPainter
from PySide6.QtGui import QColor
from PySide6.QtGui import QPen
from PySide6.QtGui import QRegion
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QWidget
from PySide6.QtWidgets import QApplication

from screenblur import settings as cfg
from screenblur.clock import time
from screenblur.live.windows import dwmapi, user32


# what the debug view's legend shows: (colour, box style, text); box style None = a text-only line
LEGEND_ROWS = [
    ((255, 70, 70), "solid", "blurred person"),
    ((70, 220, 70), "solid", "person, not blurred"),
    ((190, 190, 190), "solid", "person, no decision yet"),
    ((190, 190, 190), "dash", "held: not detected in the last loop"),
    ((255, 255, 255), "thin", "raw detection: YOLO"),
    ((255, 160, 0), "thin", "raw detection: weak (can only keep a person alive)"),
    ((255, 0, 255), "thin", "raw detection: anime detector only"),
    (None, None, "label: p(female)  face reading  body reading xN  tags"),
    (None, None, "  xN = how much the body reading counts (low = only a bust / face is in view)"),
    (None, None, "tags: HELD n = n loops missed | weak = kept by a weak detection / second look"),
    (None, None, "      anime = found only by the anime detector | scan = face scan"),
    (None, None, "      drawn = style router (1 = drawn) | gate = person gate (evidence shrunk) | flag = hotkey flag | mem = memory"),
    (None, None, "      chest / stomach / waist / thigh / knee 0.xx = that body section's reading (only sections with a weight)"),
]


# ---- overlay (main thread: painting only) -------------------------------------
class Overlay(QWidget):
    patches_ready = Signal(object)
    
    def __init__(self):
        super().__init__()
        self.patches, self.ts, self.dbg = [], 0.0, []
        self.vel, self.off, self.fresh = (0.0, 0.0), (0, 0), False
        self.paint_ms = self.age_ms = self.age_max = 0.0
        self.paint_n = 0
        # WindowDoesNotAcceptFocus: never becomes the active window, so Windows never draws an
        # active-window border on it. NoDropShadowWindowHint: no shadow around the edges.
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool |
                            Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus |
                            Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setGeometry(QApplication.primaryScreen().geometry())
        self.dpr = self.devicePixelRatioF()
        self.show()
        hwnd = int(self.winId())
        user32.SetWindowDisplayAffinity(hwnd, cfg.WDA_EXCLUDEFROMCAPTURE)
        # square corners, no DWM border colour (the capture border is turned off at the top of the file)
        for attr, value in ((34, 0xFFFFFFFE), (33, 1)):    # BORDER_COLOR = none, CORNERS = square
            v = ctypes.c_uint(value)
            dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))
        self.patches_ready.connect(self.set_patches, Qt.QueuedConnection)
        self.motion_timer = QTimer(self)                  # re-positions the blur between detector updates
        self.motion_timer.setTimerType(Qt.PreciseTimer)
        self.motion_timer.timeout.connect(self.tick)
        self.motion_timer.start(cfg.MOTION_REPAINT_MS)

    def predicted_offset(self):
        """How far the scrolling content has moved since the frame these patches came from."""
        if not cfg.MOTION_PREDICT or not self.ts or self.vel == (0.0, 0.0):
            return (0, 0)
        lead = min(time.perf_counter() - self.ts + cfg.MOTION_LEAD_EXTRA_MS / 1000.0,
                   cfg.MOTION_MAX_LEAD_MS / 1000.0)
        return round(self.vel[0] * lead), round(self.vel[1] * lead)

    def region_of(self, patches, off):
        d, region = self.dpr, QRegion()
        for x, y, w, h, _ in patches:
            region = region.united(QRegion(QRect(int((x + off[0]) / d) - 2, int((y + off[1]) / d) - 2,
                                                 int(w / d) + 5, int(h / d) + 5)))
        return region

    def dbg_region(self, items, off):
        d, region = self.dpr, QRegion()
        for x, y, w, h, _c, text, style in items:
            if style == "hud":
                rows = text.count("\n") + 1 + (len(LEGEND_ROWS) + 1 if cfg.DEBUG_VIEW_LEGEND else 0)
                region = region.united(QRegion(QRect(0, 0, 780, 18 * rows + 30)))
            else:
                region = region.united(QRegion(QRect(int((x + off[0]) / d) - 3, int((y + off[1]) / d) - 22,
                                                     max(int(w / d), 520) + 7, int(h / d) + 28)))
        return region

    def set_patches(self, payload):
        ts, patches, vel = payload[:3]
        dbg = payload[3] if len(payload) > 3 else []
        region = self.region_of(self.patches, self.off).united(self.dbg_region(self.dbg, self.off))   # repaint only where something changed
        self.ts, self.patches, self.vel, self.fresh, self.dbg = ts, patches, vel, True, dbg
        self.off = self.predicted_offset()
        region = region.united(self.region_of(patches, self.off)).united(self.dbg_region(dbg, self.off))
        if not region.isEmpty():
            self.update(region)

    def tick(self):
        """Between detector updates, keep the blur on scrolling content."""
        if (not self.patches and not self.dbg) or self.vel == (0.0, 0.0):
            return
        off = self.predicted_offset()
        if off != self.off:
            region = (self.region_of(self.patches, self.off).united(self.region_of(self.patches, off))
                      .united(self.dbg_region(self.dbg, self.off)).united(self.dbg_region(self.dbg, off)))
            self.off = off
            self.update(region)

    def paint_legend(self, p, fm, y0):
        rh = fm.height() + 2
        bw = max(fm.horizontalAdvance(t) for _c, _s, t in LEGEND_ROWS) + 54
        p.fillRect(QRectF(4, y0, bw, len(LEGEND_ROWS) * rh + 8), QColor(0, 0, 0, 190))
        for k, (col, style, text) in enumerate(LEGEND_ROWS):
            y = y0 + 4 + k * rh
            if col is not None:
                pen = QPen(QColor(*col))
                pen.setWidth(1 if style == "thin" else 2)
                if style == "dash":
                    pen.setStyle(Qt.DashLine)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(10, y + 2, 28, fm.height() - 4))
            p.setPen(QColor(255, 255, 255))
            p.drawText(44 if col is not None else 10, int(y) + fm.ascent() + 1, text)

    def paint_debug(self, p, d, ox, oy):
        p.setFont(QFont("Consolas", 8))
        fm = p.fontMetrics()
        for x, y, w, h, col, text, style in self.dbg:
            if style == "hud":
                lines = text.split("\n")
                bw = max(fm.horizontalAdvance(ln) for ln in lines) + 12
                p.fillRect(QRectF(4, 4, bw, len(lines) * fm.height() + 8), QColor(0, 0, 0, 190))
                p.setPen(QColor(255, 255, 255))
                for k, ln in enumerate(lines):
                    p.drawText(10, 8 + fm.ascent() + k * fm.height(), ln)
                if cfg.DEBUG_VIEW_LEGEND:
                    self.paint_legend(p, fm, 4 + len(lines) * fm.height() + 8 + 6)
                continue
            pen = QPen(QColor(*col))
            pen.setWidth(1 if style == "thin" else 2)
            if style == "dash":
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            bx, by = (x + ox) / d, (y + oy) / d
            p.drawRect(QRectF(bx, by, w / d, h / d))
            if text:
                tw = fm.horizontalAdvance(text) + 8
                ly = max(0.0, by - fm.height() - 2)
                p.fillRect(QRectF(bx, ly, tw, fm.height() + 2), QColor(0, 0, 0, 190))
                p.setPen(QColor(*col))
                p.drawText(int(bx) + 4, int(ly) + fm.ascent() + 1, text)

    def paintEvent(self, _):
        t0 = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        d = self.dpr
        ox, oy = self.off
        for x, y, w, h, img in self.patches:
            p.drawImage(QRectF((x + ox) / d, (y + oy) / d, w / d, h / d), img)
        if self.dbg:
            self.paint_debug(p, d, ox, oy)
        p.end()
        if cfg.TIMING and self.ts and self.fresh:
            self.fresh = False
            now = time.perf_counter()
            age = (now - self.ts) * 1000
            self.paint_ms += (now - t0) * 1000
            self.age_ms += age
            self.age_max = max(self.age_max, age)
            self.paint_n += 1
            if self.paint_n == 60:
                print(f"overlay: paint {self.paint_ms / 60:.1f} ms avg, frame-to-paint "
                      f"{self.age_ms / 60:.0f} ms avg / {self.age_max:.0f} ms max")
                self.paint_ms = self.age_ms = self.age_max = 0.0
                self.paint_n = 0
