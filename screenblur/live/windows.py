"""Windows API: visible windows and the target app list."""
from ctypes import wintypes
import ctypes
import os


# ---- per-app scanning: find the windows of the target .exe files ---------------
# Private DLL handles, so the argument types set below can't affect other libraries.
user32 = ctypes.WinDLL("user32")


kernel32 = ctypes.WinDLL("kernel32")


dwmapi = ctypes.WinDLL("dwmapi")


class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]


user32.IsWindowVisible.argtypes = [wintypes.HWND]


user32.IsIconic.argtypes = [wintypes.HWND]


user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]


user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]


user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]


user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]


dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p,
                                         wintypes.DWORD]


dwmapi.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p,
                                         wintypes.DWORD]


kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]


kernel32.OpenProcess.restype = wintypes.HANDLE


kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                ctypes.POINTER(wintypes.DWORD)]


def exe_name(pid, cache):
    name = cache.get(pid)
    if name is None:
        name = ""
        h = kernel32.OpenProcess(0x1000, False, pid)             # PROCESS_QUERY_LIMITED_INFORMATION
        if h:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                name = os.path.basename(buf.value).lower()
            kernel32.CloseHandle(h)
        cache[pid] = name
    return name


def list_windows(my_pid, cache, only=None, with_title=False):
    """[(exe, (x, y, w, h), title)] for visible, non-minimized, non-cloaked top-level windows.

    Coordinates are real screen pixels because Qt makes the process per-monitor DPI aware."""
    found, pid = [], wintypes.DWORD()

    def visit(hwnd, _):
        try:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            cloaked = wintypes.DWORD(0)                          # DWMWA_CLOAKED = 14
            dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
            if cloaked.value:
                return True
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == my_pid:
                return True
            exe = exe_name(pid.value, cache)
            if not exe or (only is not None and exe not in only):
                return True
            r = RECT()                                           # DWMWA_EXTENDED_FRAME_BOUNDS = 9
            if dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(r), ctypes.sizeof(r)) != 0:
                user32.GetWindowRect(hwnd, ctypes.byref(r))
            title = ""
            if with_title:
                buf = ctypes.create_unicode_buffer(256)
                user32.GetWindowTextW(hwnd, buf, 256)
                title = buf.value
            found.append((exe, (r.left, r.top, r.right - r.left, r.bottom - r.top), title))
        except Exception:
            pass
        return True

    user32.EnumWindows(WNDENUMPROC(visit), 0)
    return found


TARGET_TEMPLATE = """# Apps to scan: one .exe name per line (case doesn't matter).
# Lines starting with # are ignored. Edits are picked up while the script runs.
# Leave the list empty to scan the whole screen.
# To find an app's name:  python python -m screenblur run --list-windows
#
# Examples:
# chrome.exe
# vlc.exe
"""


class TargetList:
    """The .exe names in TARGET_APPS_FILE, reloaded whenever the file changes."""

    def __init__(self, path):
        self.path, self.mtime, self.apps = path, None, frozenset()
        if not os.path.exists(path):
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(TARGET_TEMPLATE)
            except OSError:
                pass

    def refresh(self):
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            return self.apps
        if m != self.mtime:
            self.mtime = m
            apps = set()
            try:
                with open(self.path, encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        name = line.split("#", 1)[0].strip().lower()
                        if name:
                            apps.add(name if "." in name else name + ".exe")
            except OSError:
                return self.apps
            if apps != self.apps:
                print("target apps:", ", ".join(sorted(apps)) if apps
                      else "(none: scanning the whole screen)")
            self.apps = frozenset(apps)
        return self.apps


user32.GetAsyncKeyState.restype = ctypes.c_short


user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
