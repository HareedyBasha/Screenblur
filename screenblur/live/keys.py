"""Keyboard and cursor state."""
from ctypes import wintypes
import ctypes

from screenblur import settings as cfg
from screenblur.live.windows import user32


# ---- hotkeys (polled, so they work while a game has focus) ----------------------
VK = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "space": 0x20, "tab": 0x09, "pause": 0x13,
      "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23, "pageup": 0x21,
      "pagedown": 0x22, "backspace": 0x08}


VK.update({f"f{i}": 0x6F + i for i in range(1, 25)})


VK.update({c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"})


def parse_chord(text):
    if not text:
        return ()
    try:
        return tuple(VK[k.strip()] for k in text.lower().split("+"))
    except KeyError as e:
        raise SystemExit(f"unknown key {e} in hotkey '{text}' (see the hotkey settings)")


def chord_down(chord):
    return bool(chord) and all(user32.GetAsyncKeyState(vk) & 0x8000 for vk in chord)


def cursor_pos():
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def beep(freq, ms, *more):
    """One beep, or several in a row: beep(f1, ms1, f2, ms2, ...)."""
    if cfg.HOTKEY_BEEP:
        try:
            import winsound
            notes = (freq, ms) + more
            for f, d in zip(notes[::2], notes[1::2]):
                winsound.Beep(f, d)
        except Exception:
            pass
