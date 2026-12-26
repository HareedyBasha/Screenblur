"""Start the program in the performance mode you pick.

    python -m screenblur start                  menu (Enter = the mode you used last time)
    python -m screenblur start turbo            start straight in a mode
    python -m screenblur start --list           show the modes and exactly what each changes
    python -m screenblur start --make-bats      write blur_<mode>.bat files you can double-click or pin
    python -m screenblur start performance --base config.tuned.json     start from another settings file
    python -m screenblur start turbo --dry-run  write config.active.json and show the command, don't start

How it works: your own settings (config.json, e.g. what tune.py made) are loaded first, then the mode's
settings are laid on top, and the result is written to config.active.json, which blur.py is started with.
Your config.json is never changed. Anything after the mode name that start.py doesn't know is passed on to blur.py.

The modes live in profiles.json (created on first run). Edit it freely: any setting name from the README's
settings tables works, "yolo" picks the detector size ("HxW", exported on demand), and you can add your own
modes. Delete a mode from the file and it comes back as the built-in one; delete the file to reset everything.
A mode can't be switched while blur.py runs, because models move between GPU and CPU only when they load:
press Ctrl+C, then start again with another mode (start-up takes a few seconds).
"""
import argparse
import json
import math
import os
import subprocess
import sys

from screenblur import paths
from screenblur.install import wizard, yolo

PROFILES_FILE = paths.PROFILES
STATE_FILE = paths.LAUNCH_STATE
SETUP_STATE = paths.SETUP_STATE       # written by setup: your default detector size
PROFILES_VERSION = 2
ACTIVE_FILE = paths.ACTIVE_CONFIG

# "yolo_scale" = detector work (pixel count) compared with YOUR default size, picked from the sizes the setup knows.
BUILTIN = {
    "turbo": {
        "title": "Turbo",
        "about": "Fastest, most complete detection. Everything on the GPU, a detector about 1.5x your default, "
                 "tighter intervals. For light games, video, browsing.",
        "yolo_scale": 1.5,
        "settings": {
            "PERSON_DEVICE": "gpu", "ANIME_DEVICE": "gpu", "CLIP_DEVICE": "gpu",
            "ANIME_INTERVAL_S": 0.05, "ANIME_IDLE_INTERVAL_S": 0.15,
            "SCAN_INTERVAL_S": 0.08, "BODY_FAST_S": 0.08, "BODY_STABLE_S": 0.5,
            "RECOVER_MAX": 4, "FACE_WORKERS": 3,
        },
    },
    "balanced": {
        "title": "Balanced",
        "about": "Your default detector size, and the settings in blur.py and your config. "
                 "Detector on the GPU, CLIP and the anime detector on the CPU.",
        "yolo_scale": 1.0,
        "settings": {},
    },
    "performance": {
        "title": "Performance",
        "about": "For GPU-heavy games. A detector about 0.45x your default, the anime detector and the face scan "
                 "run less often, still frames are skipped more. Only the person detector uses the GPU.",
        "yolo_scale": 0.45,
        "settings": {
            "PERSON_DEVICE": "gpu", "ANIME_DEVICE": "cpu", "CLIP_DEVICE": "cpu",
            "ANIME_INTERVAL_S": 0.20, "ANIME_IDLE_INTERVAL_S": 0.60,
            "SCAN_INTERVAL_S": 0.30, "BODY_STABLE_S": 1.5,
            "RECOVER_MAX": 1, "STILL_DIFF": 2.5, "STILL_MAX_S": 1.5, "MOTION_REPAINT_MS": 16,
        },
    },
    "nogpu": {
        "title": "No-GPU",
        "about": "Leaves the GPU to the game completely: every model on the CPU, a detector about 0.25x your "
                 "default, slow intervals. Costs CPU instead, so use it when the game is GPU-bound but not CPU-bound.",
        "yolo_scale": 0.25,
        "settings": {
            "PERSON_DEVICE": "cpu", "PERSON_THREADS": 4, "ANIME_DEVICE": "cpu", "CLIP_DEVICE": "cpu",
            "ANIME_INTERVAL_S": 0.25, "ANIME_IDLE_INTERVAL_S": 0.80,
            "SCAN_INTERVAL_S": 0.40, "BODY_STABLE_S": 2.0,
            "RECOVER": False, "STILL_DIFF": 2.5, "STILL_MAX_S": 1.5, "MOTION_REPAINT_MS": 16,
        },
    },
}
ORDER = ["turbo", "balanced", "performance", "nogpu"]


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def load_profiles():
    """The user's profiles.json, with any built-in mode that is missing from it added back.
    A file from an older version of this script gets its built-in modes replaced (the old file is kept as .bak)."""
    saved = read_json(PROFILES_FILE)
    if saved is None and os.path.exists(PROFILES_FILE):
        sys.exit(f"{PROFILES_FILE} is not valid JSON. Fix it, or delete it to get the built-in modes back.")
    profiles = dict(saved or {})
    changed = saved is None
    if saved is not None and saved.get("_version") != PROFILES_VERSION:
        os.replace(PROFILES_FILE, PROFILES_FILE + ".bak")
        print("profiles.json was from an older version: the built-in modes were updated "
              "(your old file is kept as profiles.json.bak; copy your own modes back if you made any)")
        profiles = {k: v for k, v in profiles.items() if k not in BUILTIN and not k.startswith("_")}
        changed = True
    for k, v in BUILTIN.items():
        if k not in profiles:
            profiles[k] = v
            changed = True
    for k in [k for k in profiles if k.startswith("_")]:
        profiles.pop(k)
    if changed:
        out = {"_version": PROFILES_VERSION,
               "_help": "Edit settings freely. 'yolo_scale' = detector work relative to your default size "
                        "(from the setup); 'yolo' = an exact size (HxW, multiples of 32) instead; "
                        "neither = keep yolov8n.onnx. Add your own modes here."}
        out.update(profiles)
        write_json(PROFILES_FILE, out)
    return profiles


def mode_order(profiles):
    return [k for k in ORDER if k in profiles] + [k for k in profiles if k not in ORDER and not k.startswith("_")]


def default_size():
    """(h, w) of the detector size the person chose in the setup, else the size of yolov8n.onnx, else 288x512."""
    state = read_json(SETUP_STATE) or {}
    try:
        h, w = (int(v) for v in str(state.get("yolo_default", "")).lower().split("x"))
        return (h, w), True
    except ValueError:
        pass
    live = paths.PERSON_MODEL
    if os.path.exists(live):
        try:
            import onnxruntime as ort
            h, w = ort.InferenceSession(live, providers=["CPUExecutionProvider"]).get_inputs()[0].shape[2:4]
            return (int(h), int(w)), False
        except Exception:
            pass
    return (288, 512), False


def ladder_for(default):
    sizes = list(wizard.SIZES)
    return sorted(set(sizes + [default]), key=lambda s: s[0] * s[1])


def resolve_yolo(profile, default):
    """(size or None, text): the detector size a mode uses. None = leave yolov8n.onnx as it is."""
    if profile.get("yolo"):
        try:
            h, w = (int(v) for v in profile["yolo"].lower().split("x"))
            return (h, w), f"{h}x{w} (fixed)"
        except ValueError:
            return None, f"'{profile['yolo']}' is not HxW: ignored"
    scale = profile.get("yolo_scale")
    if not scale:
        return None, "current size"
    target = default[0] * default[1] * float(scale)
    size = min(ladder_for(default), key=lambda s: abs(math.log(s[0] * s[1] / target)))
    return size, f"{size[0]}x{size[1]} ({size[0] * size[1] / (default[0] * default[1]):.2f}x your default)"


def describe(key, p, default, full=False):
    print(f"  {p.get('title', key)}  ({key})  detector: {resolve_yolo(p, default)[1]}")
    print(f"      {p.get('about', '')}")
    if full:
        s = p.get("settings", {})
        print("      changes: " + (", ".join(f"{k}={v}" for k, v in s.items()) if s else "nothing"))


def find_mode(profiles, text):
    names = mode_order(profiles)
    t = text.strip().lower()
    if t.isdigit() and 1 <= int(t) <= len(names):
        return names[int(t) - 1]
    for n in names:
        if t in (n, profiles[n].get("title", "").lower()):
            return n
    hits = [n for n in names if t and n.startswith(t)]       # 'perf' is enough for 'performance'
    return hits[0] if len(hits) == 1 else None


def pick_mode(profiles, last, default):
    names = mode_order(profiles)
    print("\nScreen blur: choose a mode\n")
    for i, n in enumerate(names, 1):
        mark = "   <- last used" if n == last else ""
        print(f"{i}.", end="")
        describe(n, profiles[n], default)
        if mark:
            print(f"      {mark.strip()}")
    default = last if last in names else "balanced" if "balanced" in names else names[0]
    while True:
        try:
            text = input(f"\nNumber or name [{default}]: ").strip() or default
        except EOFError:
            text = default
        mode = find_mode(profiles, text)
        if mode:
            return mode
        print("  not a mode, try again")


def model_for(size_text, allow_export):
    """Path of the exported detector for 'HxW', exporting it first if the person agrees. None = keep live model."""
    try:
        h, w = (int(v) for v in size_text.lower().split("x"))
        if h % 32 or w % 32:
            raise ValueError
    except ValueError:
        print(f"  warning: yolo size '{size_text}' is not HxW with multiples of 32; keeping the current detector")
        return None
    path = yolo.export_path(paths.PERSON_NET, (h, w))
    if os.path.exists(path):
        return path
    if not allow_export:
        print(f"  warning: no exported detector for {h}x{w}; run the setup or start without --no-export")
        return None
    try:
        ans = input(f"  The {h}x{w} detector isn't exported yet. Export it now (about a minute)? y/n [y]: ").strip()
    except EOFError:
        ans = ""
    if ans.lower().startswith("n"):
        return None
    if wizard.export_size((h, w)) and os.path.exists(path):
        return path
    print("  warning: the export failed; keeping the current detector")
    return None


def build_config(profile, base_path, allow_export, default):
    base = read_json(base_path) if base_path and os.path.exists(base_path) else {}
    if base is None:
        sys.exit(f"{base_path} is not valid JSON")
    cfg = {k: v for k, v in base.items()}
    settings = dict(profile.get("settings", {}))
    for k, v in settings.items():
        if k in base and base[k] != v and not k.startswith("_"):
            print(f"  note: {os.path.basename(base_path)} sets {k} = {base[k]!r}; this mode uses {v!r}")
    cfg.update(settings)
    size, text = resolve_yolo(profile, default)
    print(f"  detector: {text}")
    if size and size != default:                 # the default is the live model itself
        path = model_for(f"{size[0]}x{size[1]}", allow_export)
        if path and check_model(path, size):
            cfg["MODEL"] = path
        else:
            print("  using the current detector instead")
    cfg["_mode"] = profile.get("title", "")
    return cfg


def make_bats(profiles):
    """One .bat per mode. They use full paths for Python and this folder, so they work from anywhere
    (move them to the desktop, pin them). If you move this folder or change Python, run --make-bats again."""
    for n in mode_order(profiles):
        bat = os.path.join(paths.ROOT, f"blur_{n}.bat")
        with open(bat, "w", encoding="utf-8", newline="\r\n") as f:
            f.write(f'@echo off\nchcp 65001 >nul\ncd /d "{paths.ROOT}"\n"{sys.executable}" -m screenblur start {n} %*\npause\n')
        print(f"  wrote {os.path.basename(bat)}")
    print(f"They start the program in {paths.ROOT} with {sys.executable}.\n"
          "Move them anywhere, double-click, or pin them to the taskbar / Start menu.")


def check_model(path, size):
    """True if the exported detector loads and has the input size it should; says why not otherwise."""
    try:
        import onnxruntime as ort
    except ImportError:
        return True
    try:
        shape = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).get_inputs()[0].shape[2:4]
    except Exception as e:
        print(f"  warning: {os.path.basename(path)} can't be loaded ({str(e).splitlines()[0][:90]})")
        return False
    if tuple(shape) != tuple(size):
        print(f"  warning: {os.path.basename(path)} has input {shape[0]}x{shape[1]}, not {size[0]}x{size[1]}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Start the program in a performance mode.", add_help=True)
    ap.add_argument("mode", nargs="?", help="mode name or number (see --list)")
    ap.add_argument("--list", action="store_true", help="show the modes and what they change")
    ap.add_argument("--make-bats", action="store_true", help="write blur_<mode>.bat shortcuts")
    ap.add_argument("--base", help="settings file to start from (default: config.json if it exists)")
    ap.add_argument("--no-export", action="store_true", help="never export a missing detector size")
    ap.add_argument("--dry-run", action="store_true", help="write config.active.json and show the command only")
    args, extra = ap.parse_known_args()

    paths.ensure_dirs()
    profiles = load_profiles()
    default, from_setup = default_size()
    if args.list:
        if not from_setup:
            print("(no default detector size chosen yet: run the setup; using the size of the current detector)\n")
        for n in mode_order(profiles):
            describe(n, profiles[n], default, full=True)
        return
    if args.make_bats:
        make_bats(profiles)
        return
    if not args.dry_run and not os.path.exists(paths.PERSON_MODEL):
        sys.exit(f"{os.path.basename(paths.PERSON_MODEL)} is missing: run  python -m screenblur setup  first")

    state = read_json(STATE_FILE) or {}
    if args.mode:
        mode = find_mode(profiles, args.mode)
        if not mode:
            sys.exit(f"no mode '{args.mode}'. Modes: " + ", ".join(mode_order(profiles)))
    else:
        mode = pick_mode(profiles, state.get("last"), default)
    state["last"] = mode
    write_json(STATE_FILE, state)

    base = args.base or paths.CONFIG
    print(f"\nMode: {profiles[mode].get('title', mode)}")
    cfg = build_config(profiles[mode], base, not args.no_export, default)
    write_json(ACTIVE_FILE, cfg)
    cmd = [sys.executable, "-m", "screenblur", "run", "--config", ACTIVE_FILE] + extra
    if args.dry_run:
        print("dry run: " + " ".join(cmd))
        return
    print("starting the program (Ctrl+C in this window stops it)\n")
    proc = subprocess.Popen(cmd, cwd=paths.ROOT)
    while True:
        try:
            sys.exit(proc.wait())
        except KeyboardInterrupt:                # blur.py handles Ctrl+C itself; keep waiting for it to finish
            continue


if __name__ == "__main__":
    main()
