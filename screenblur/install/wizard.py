"""One command that gets everything blur.py needs, and keeps it up to date.

    python -m screenblur setup            check, fix what is missing or outdated, choose the YOLO resolution
    python -m screenblur setup --check    only report; change nothing

Safe to run at any time. Only the standard library is needed to start it.
It remembers what it built in setup_state.json and keeps exported YOLO sizes in bench_models\\, so
switching back to a size you already had is instant.
"""
import argparse
import hashlib
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile

from screenblur import paths
from screenblur.install import prompts, yolo

STATE_FILE = paths.SETUP_STATE
LIVE_YOLO = paths.PERSON_MODEL

# ---- what the project needs: add new things here ---------------------------------
# (import name, pip name)
PACKAGES = [("numpy", "numpy"), ("cv2", "opencv-python"), ("dxcam", "dxcam[winrt]"),
            ("winrt", "dxcam[winrt]"), ("PySide6", "PySide6"), ("insightface", "insightface"),
            ("ultralytics", "ultralytics"), ("onnx", "onnx"), ("open_clip", "open_clip_torch")]
SIZES = [(224, 384), (288, 512), (384, 672), (480, 864), (576, 1024), (736, 1312), (896, 1600)]


# ---- small helpers ---------------------------------------------------------------
def say(tag, text):
    print(f"  [{tag:^7}] {text}")


def ask(question, default):
    try:
        return input(f"{question} [{default}]: ").strip() or default
    except EOFError:
        return default


def run(args, cwd=paths.ROOT):
    """Run python with these arguments, showing its output. True if it succeeded."""
    print("  > python " + " ".join(a if "\n" not in a else "<code>" for a in args))
    return subprocess.run([sys.executable] + args, cwd=cwd).returncode == 0


def query(code, *args):
    """Run a snippet in a fresh process and return the last line it prints (None if it fails).
    A fresh process sees newly installed packages and doesn't lock their files."""
    r = subprocess.run([sys.executable, "-c", code, *args], cwd=paths.ROOT, capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    return lines[-1] if r.returncode == 0 and lines else None


def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE_FILE)


# ---- packages --------------------------------------------------------------------
def installed(dist):
    try:
        md.version(dist)
        return True
    except md.PackageNotFoundError:
        return False


def missing_packages():
    importlib.invalidate_caches()
    return list(dict.fromkeys(pip for mod, pip in PACKAGES if importlib.util.find_spec(mod) is None))


ORT_PROBE = ("try:\n"
             "    import onnxruntime as o\n"
             "except Exception:\n"
             "    print('broken')\n"
             "else:\n"
             "    print('ok' if 'DmlExecutionProvider' in o.get_available_providers() else 'cpu')")


def onnxruntime_state():
    """What onnxruntime really does when imported (not just what pip says is installed), in a fresh process:
    'ok' (imports, DirectML available), 'cpu' (imports, no DirectML), 'broken' (won't import), 'missing'."""
    importlib.invalidate_caches()
    if importlib.util.find_spec("onnxruntime") is None:
        return "missing"
    return query(ORT_PROBE) or "broken"


def fix_onnxruntime(check):
    """Make onnxruntime import AND offer DirectML. Two packages ('onnxruntime' and 'onnxruntime-directml') share one
    folder, so installing or removing one (ultralytics' export and insightface both can) leaves a mix of the two
    builds: either no GPU support, or an install that won't even import ('cannot import name ...')."""
    if os.name != "nt":
        say("ok", "onnxruntime (DirectML is Windows-only)")
        return True
    state = onnxruntime_state()
    if state == "ok":
        say("ok", "onnxruntime with DirectML (GPU)")
        return True
    why = {"missing": "onnxruntime is not installed",
           "cpu": "onnxruntime has no DirectML (the CPU-only build is installed over it)",
           "broken": "onnxruntime is broken (a mix of two builds: it will not import)"}[state]
    if check:
        say("FIX", why)
        return False
    say("FIX", why + ": reinstalling cleanly (close the blur program and any other Python program first)")
    run(["-m", "pip", "uninstall", "-y", "onnxruntime", "onnxruntime-directml", "onnxruntime-gpu"])
    spec = importlib.util.find_spec("onnxruntime")       # leftovers from the mix survive an uninstall
    for folder in (spec.submodule_search_locations or []) if spec else []:
        shutil.rmtree(folder, ignore_errors=True)
    pins = pinned()                # numpy is pinned too: --force-reinstall would otherwise pull the newest one
    specs = [f"{n}=={pins[n]}" if n in pins else n for n in ("onnxruntime-directml", "numpy")]
    ok = run(["-m", "pip", "install", "--force-reinstall", "--no-cache-dir"] + specs)
    state = onnxruntime_state()
    if ok and state == "ok":
        say("ok", "onnxruntime with DirectML (GPU)")
        return True
    say("FAILED", f"onnxruntime is still '{state}'. Read the pip messages above: if pip says it found no matching "
                  f"distribution, onnxruntime-directml has no build for this Python version (3.12 or 3.13 are safest).")
    return False


REQUIREMENTS = os.path.join(paths.ROOT, "requirements.txt")


def pinned():
    """{pip name: version} for the 'name==version' lines of requirements.txt that apply to this system."""
    pins = {}
    try:
        with open(REQUIREMENTS, encoding="utf-8") as f:
            for line in f:
                spec, _, marker = line.split("#")[0].partition(";")
                name, eq, version = spec.partition("==")
                if eq and ("win32" not in marker or sys.platform == "win32"):
                    pins[name.split("[")[0].strip()] = version.strip()
    except OSError:
        pass
    return pins


def wrong_versions():
    """Pinned packages that are missing or at another version ('+cu128' and the like are ignored)."""
    importlib.invalidate_caches()
    wrong = []
    for name, version in pinned().items():
        have = md.version(name).split("+")[0] if installed(name) else None
        if have != version:
            wrong.append(f"{name} {have or 'missing'} -> {version}")
    return wrong


def check_packages(check):
    print("\nPackages")
    missing = missing_packages()
    wrong = wrong_versions()
    if wrong:
        say("MISSING" if check else "install", ", ".join(wrong))
        if not check:
            if not run(["-m", "pip", "install", "-r", REQUIREMENTS]):
                say("FAILED", "pip could not install requirements.txt: read its messages above")
            missing = missing_packages()
    if not missing and not wrong:
        say("ok", "all installed")
    elif check:
        if missing:
            say("MISSING", ", ".join(missing))
    elif missing:
        say("install", ", ".join(missing))
        run(["-m", "pip", "install"] + missing)
        for name in missing_packages():
            say("FAILED", f"{name} (insightface may need Microsoft C++ Build Tools)")
    fix_onnxruntime(check)


# ---- CLIP files ------------------------------------------------------------------
def fingerprint():
    """Hash of the prompt lists and model name, so comment or code edits don't count."""
    found = {n: getattr(prompts, n) for n in ("MODEL", "PRETRAINED", "FEMALE", "MALE", "TEMPLATES", "BODY", "NOBODY",
                                              "GEAR", "PHOTO", "STYLIZED")}
    return hashlib.sha1(json.dumps(found, sort_keys=True).encode()).hexdigest()


def npz_keys(path):
    try:
        with zipfile.ZipFile(path) as z:
            return {n[:-4] for n in z.namelist()}
    except (OSError, zipfile.BadZipFile):
        return set()


def check_clip(state, check):
    print("\nCLIP body stage")
    now = fingerprint()
    keys = {"female", "male", "body", "nobody", "gear", "photo", "stylized"}
    if not os.path.exists(paths.CLIP_IMAGE_MODEL) or not keys <= npz_keys(paths.CLIP_PROMPTS):
        why = "not built yet"
    elif state.get("clip_build") not in (None, now):
        why = "its prompts or model changed since it was built"
    else:
        state["clip_build"] = now
        say("ok", "CLIP image model and prompts")
        return
    if check:
        say("RUN", f"build-clip: {why}")
        return
    say("run", f"build-clip: {why}")
    if run(["-m", "screenblur.install.prompts"]):
        state["clip_build"] = now
        save_state(state)
    else:
        say("FAILED", "building the CLIP files")


# ---- other models ----------------------------------------------------------------
def check_models(check):
    print("\nOther models")
    if os.path.exists(paths.ANIME_MODEL):
        say("ok", "anime person detector")
    elif check:
        say("MISSING", "anime_person.onnx (optional, recommended for anime)")
    elif ask("  Download the anime person detector? y/n", "y").lower().startswith("y"):
        if not run(["-m", "screenblur.install.anime_model"]):
            say("FAILED", "see the message above")

    face_dir = os.path.join(os.path.expanduser("~"), ".insightface", "models", "buffalo_s")
    if os.path.isdir(face_dir):
        say("ok", "InsightFace face models")
    elif check:
        say("MISSING", "InsightFace buffalo_s (downloaded on first use)")
    else:
        say("get", "InsightFace face models")
        code = ("from insightface.app import FaceAnalysis\n"
                "FaceAnalysis(name='buffalo_s', allowed_modules=['detection','genderage'],"
                " providers=['CPUExecutionProvider'])")
        if not run(["-c", code]):
            say("FAILED", "blur.py will try again when it starts")


# ---- YOLO resolution -------------------------------------------------------------
BENCH_DIR = paths.BENCH_IMAGES      # screenshots used to pick a default size; swap them freely
BENCH_OUT = paths.BENCH_OUT             # annotated pictures, one per size, to check what was found
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
BENCH_KNEE = 0.95        # recommended = smallest size that finds at least this share of what the biggest finds
BUDGET_MS = 30.0         # ...and costs no more than this per detection (capture runs at 30 fps = 33 ms)
BENCH_README = """Screenshots in this folder are used by the setup to find the detector size that suits this PC.

Put 1 to 6 pictures here (.png / .jpg). Replace them with your own whenever you like.
A good one is a real screenshot of the situation that is hard for the detector: a game or window at the size
you actually scan (Win+Shift+S), with several people in it, some of them small or far away.
Pictures with no people in them tell the benchmark nothing.
Then run: python -m screenblur setup --benchmark
"""
BENCH_CODE = """
import sys, json, os
sys.path.insert(0, sys.argv[1])
import numpy as np, cv2
from screenblur.bench import detector as bd
path, out_dir, label, images = sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
dev = 'gpu'
sess = bd.make_session(path, 'gpu', 6, 0)
if sess is None:
    dev = 'cpu'
    sess = bd.make_session(path, 'cpu', 6, 0)
tot, inf, people = [], [], 0
os.makedirs(out_dir, exist_ok=True)
for k, p in enumerate(images):
    bgr = cv2.imread(p)
    if bgr is None:
        continue
    st = bd.bench_one(sess, np.ascontiguousarray(bgr[:, :, ::-1]), 25)
    tot.append(st['total']); inf.append(st['inf']); people += st['n30']
    if k == 0:
        bd.annotate(bgr, st['boxes'], label + '  people=' + str(len(st['boxes'])), os.path.join(out_dir, label + '.jpg'))
if tot:
    print(json.dumps({'ms': sum(tot) / len(tot), 'inf': sum(inf) / len(inf), 'people': people, 'device': dev}))
"""


def size_name(size):
    return f"{size[0]}x{size[1]}"


def parse_size(text):
    h, w = (int(v) for v in text.lower().split("x"))
    return h, w


def pixels(name):
    h, w = parse_size(name)
    return h * w


def cached(size):
    return yolo.export_path(paths.PERSON_NET, size)


def current_size():
    if not os.path.exists(LIVE_YOLO):
        return None
    out = query("import sys, onnxruntime as o\n"
                "s = o.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])\n"
                "print(*s.get_inputs()[0].shape[2:4])", LIVE_YOLO)
    try:
        h, w = (int(v) for v in out.split())
        return h, w
    except (AttributeError, ValueError):
        return None


def list_images(create):
    if create:
        os.makedirs(BENCH_DIR, exist_ok=True)
        readme = os.path.join(BENCH_DIR, "README.txt")
        if not os.path.exists(readme):
            with open(readme, "w", encoding="utf-8") as f:
                f.write(BENCH_README)
    if not os.path.isdir(BENCH_DIR):
        return []
    return sorted(os.path.join(BENCH_DIR, f) for f in os.listdir(BENCH_DIR)
                  if f.lower().endswith(IMAGE_EXT))[:6]


def bench_signature(images):
    parts = [f"{os.path.basename(p)}:{os.path.getsize(p)}:{int(os.path.getmtime(p))}" for p in images]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def export_size(size, repair=True):
    ok = yolo.export(paths.PERSON_NET, size)
    if repair:
        fix_onnxruntime(False)                 # the export may have installed the CPU-only package
    return ok


def recommend(rows):
    """The best-value size: the smallest one that finds nearly as many people as the biggest, within the time budget.
    (People found always rises with size and then flattens, so 'most found per ms' would just pick the smallest.)"""
    best = max((r["people"] for r in rows.values()), default=0)
    if best <= 0:
        return None
    order = sorted(rows, key=pixels)
    enough = [k for k in order if rows[k]["people"] >= BENCH_KNEE * best]
    fast_enough = [k for k in enough if rows[k]["ms"] <= BUDGET_MS]
    if fast_enough:
        return fast_enough[0]
    within = [k for k in order if rows[k]["ms"] <= BUDGET_MS]
    return within[-1] if within else order[0]


def run_benchmark(state, images):
    missing = [s for s in SIZES if not os.path.exists(cached(s))]
    if missing:
        say("export", f"{len(missing)} detector sizes (a minute or so each, only needed once)")
        for s in missing:
            if not export_size(s, repair=False):
                say("FAILED", f"export of {size_name(s)}")
        fix_onnxruntime(False)                 # once, after all exports
    rows = {}
    for s in SIZES:
        if not os.path.exists(cached(s)):
            continue
        print(f"  timing {size_name(s)} on {len(images)} picture(s) ...", flush=True)
        out = query(BENCH_CODE, paths.ROOT, cached(s), BENCH_OUT, size_name(s), json.dumps(images))
        try:
            rows[size_name(s)] = json.loads(out)
        except (TypeError, ValueError):
            say("FAILED", f"could not time {size_name(s)}")
    if rows:
        state["bench"] = {"sig": bench_signature(images), "rows": rows, "recommended": recommend(rows)}
    return rows


def show_table(sizes, ref, rows, rec, default):
    print(f"\n      {'size':<11}{'work vs ' + size_name(ref):<18}{'step from row above':<26}"
          f"{'ms':>7}{'people found':>14}")
    best = max((r["people"] for r in rows.values()), default=0)
    prev = None
    for i, s in enumerate(sizes, 1):
        step = ""
        if prev:
            more = (s[0] * s[1]) / (prev[0] * prev[1]) - 1
            step = f"+{more:.0%} work, {1 - prev[0] / s[0]:.0%} smaller"
        r = rows.get(size_name(s))
        ms = f"{r['ms']:.1f}" if r else "-"
        found = f"{r['people']} ({r['people'] * 100 // best}%)" if r and best else "-"
        tags = ("  <- recommended" if size_name(s) == rec else "") + ("  <- your default" if s == default else "")
        print(f"  {i:>2}. {size_name(s):<11}{f'{(s[0] * s[1]) / (ref[0] * ref[1]):.2f}x':<18}{step:<26}"
              f"{ms:>7}{found:>14}{tags}")
        prev = s
    print("\n  'work' is pixel count, a rough guide to GPU cost; 'ms' is measured on this PC (the whole detection step,")
    print("  including resizing the screenshot). 'people found' is the total over the benchmark pictures at the")
    print("  detector's normal threshold; where it stops rising, a bigger size only costs more.")
    print("  'smaller' is how much smaller a person can be and still cover the same number of model pixels.")


def choose_yolo(state, check, force_bench):
    print("\nPerson detector (YOLOv8n) resolution")
    now = current_size()
    images = list_images(create=not check)
    sig = bench_signature(images) if images else None
    bench = state.get("bench")
    fresh = bool(bench and sig and bench.get("sig") == sig)
    default = parse_size(state["yolo_default"]) if state.get("yolo_default") else None
    if check:
        say("ok" if now else "MISSING", os.path.basename(LIVE_YOLO) + (f": {size_name(now)}" if now else ""))
        if default:
            say("ok", f"default size for the modes in the start menu: {size_name(default)}")
        if not images:
            say("note", f"no screenshot in {os.path.basename(BENCH_DIR)}\\ : the size can't be benchmarked")
        elif not fresh:
            say("RUN", "the benchmark has not been run on these pictures (python -m screenblur setup --benchmark)")
        elif bench.get("recommended"):
            say("ok", f"benchmark recommends {bench['recommended']}")
        return
    if now:
        os.makedirs(paths.SIZES, exist_ok=True)
        shutil.copy2(LIVE_YOLO, cached(now))   # keep it, so you can switch back
    if not images:
        say("note", f"no screenshot in {os.path.basename(BENCH_DIR)}\\ : add one (see README.txt in it) to get a recommendation")
    elif force_bench or not fresh:
        why = "forced" if force_bench else "never run on these pictures" if not bench else "the pictures changed"
        if ask(f"  Run the detector benchmark ({why}; exports any missing sizes first)? y/n", "y").lower().startswith("y"):
            run_benchmark(state, images)
            save_state(state)
    bench = state.get("bench") or {}
    rows, rec = bench.get("rows", {}), bench.get("recommended")
    sizes = sorted(set(SIZES + [s for s in (now, default) if s]), key=lambda s: s[0] * s[1])
    ref = default or (parse_size(rec) if rec else now or (288, 512))
    show_table(sizes, ref, rows, rec, default)
    if rec:
        print(f"\n  Recommended: {rec}: the smallest size that finds at least {BENCH_KNEE:.0%} of the people the biggest "
              f"size finds, within {BUDGET_MS:.0f} ms.")
        print(f"  Check {os.path.basename(BENCH_OUT)}\\ to see what each size found, since extra boxes may be false.")
    elif rows:
        print("\n  No recommendation: no people were found in the pictures. Add a screenshot with people in it.")
    pick = default or (parse_size(rec) if rec else now or (288, 512))
    while True:
        choice = ask("\n  Your default size: choose a number (Enter = " + size_name(pick) + ")", str(sizes.index(pick) + 1))
        if choice.isdigit() and 1 <= int(choice) <= len(sizes):
            break
        print(f"  type a number from 1 to {len(sizes)}")
    size = sizes[int(choice) - 1]
    if size != now:
        if not os.path.exists(cached(size)) and not export_size(size):
            say("FAILED", f"export of {size_name(size)}; your current model is unchanged")
            return
        shutil.copy2(cached(size), LIVE_YOLO)
        say("ok", f"{os.path.basename(LIVE_YOLO)} is now {size_name(size)}. Restart blur.py to use it.")
        if now and os.path.exists(paths.CONFIG):
            print("  Your config.json may hold a CONF tuned at the old size: collect new crops and run tune again.")
    else:
        say("ok", f"keeping {size_name(size)}")
    state["yolo_default"] = size_name(size)
    print("  The modes in the start menu (Turbo, Performance, ...) are sized relative to this default.")


def check_ffmpeg():
    if shutil.which("ffmpeg"):
        say("ok", "ffmpeg (audio and good encoding for video export)")
    else:
        say("note", "ffmpeg not found: video export would be silent (install: winget install Gyan.FFmpeg)")


def main():
    ap = argparse.ArgumentParser(description="Check and set up everything blur.py needs.")
    ap.add_argument("--check", action="store_true", help="only report, change nothing")
    ap.add_argument("--benchmark", action="store_true", help="run the detector size benchmark again")
    args = ap.parse_args()
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed")
    if os.name != "nt":
        print("warning: the program only runs on Windows")
    paths.ensure_dirs()
    state = load_state()
    check_packages(args.check)
    check_ffmpeg()
    if missing_packages() and not args.check:
        sys.exit("\nSome packages did not install. Fix that and run this again.")
    check_clip(state, args.check)
    check_models(args.check)
    choose_yolo(state, args.check, args.benchmark)
    if not args.check:
        save_state(state)
    print("\nFinished. Read any FAILED / MISSING / NEW? lines above. Start the program with: python -m screenblur run")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nstopped; run it again any time")
