"""All settings, and the config file that overrides them. Read them as cfg.NAME so overrides apply everywhere."""
import json
import os
import sys

from screenblur import paths



# ---- settings ---------------------------------------------------------------
HERE = paths.ROOT
MODEL = paths.PERSON_MODEL   # rectangular export (see README); size read from model
PERSON_DEVICE = "gpu"         # "gpu" (DirectML) or "cpu": benchmark both on your machine
GPU_ID = 0                    # DirectML adapter index (0 = Windows' default adapter, usually the one that
                              # drives the primary display). With two GPUs try 1 too: python -m screenblur bench-detector --gpu-ids 0 1
FACE_DEVICE = "cpu"           # "cpu" keeps the GPU free for games
PERSON_THREADS = 6            # only used when PERSON_DEVICE = "cpu"
FACE_WORKERS = 2              # parallel worker threads (face + body checks)
FACE_THREADS = 3              # CPU threads per worker's face models

CONF, IOU = 0.30, 0.50        # person detector thresholds (lower CONF finds more game characters)
PAD = 0.08                    # grow blur box by 8%
HOLD = 4                      # detector loops to keep a person after they vanish (minimum)...
HOLD_S = 0.6                  # ...and at least this many seconds, whatever the loop speed
GRAVE_S = 3.0                 # a track that died is remembered this long; a new box on the same spot inherits
                              # its readings, flag and decision instead of starting from nothing
CONF_LOW = 0.15               # weak detections (CONF_LOW..CONF) can only keep an existing person alive, never
                              # create one: a borderline detector score no longer makes people blink out
PERSON_GATE_MIN = 1.0         # CLIP also asks 'is this a person at all?' (needs add_body_prompts.py). The less a crop looks like one,
                              # the more ALL its face + body evidence is shrunk toward 'no information', down to this share of
                              # it. 1.0 = off. Text, cars and UI squares that get a confident reading are what this is for;
                              # tune.py chooses it from your labeled crops
PERSON_GATE_LO = 0.30         # p(person) at or below this counts as 'surely not a person'
PERSON_GATE_HI = 0.70         # at or above this counts as a person; in between the shrinking ramps
PART_VETO = 0.80              # a box with no face that CLIP rates above this as only a hand / arm / foot is never
                              # blurred (needs build-clip). Lower rejects more; 0 = off. Tuned by tune.
PERSON_VETO = 0.0             # 'not a person' check learned from your W/M/N labels (user\person.npz, made by tune):
                              # a box it rates below this is never blurred (UI, text, cars, scenery). A flag beats
                              # it. 0 = off; tune chooses it
SECOND_FACE_SHARE = 0.5       # one box can hold two people: a face at least this share of the largest face's area
                              # that reads clearly female counts instead of the largest. 1.0 = largest face only
UNBLUR_EXTRA_Z = 0.4          # a blurred person needs this much more 'not female' evidence than usual to be
                              # cleared (a turned back or a bad frame doesn't un-blur a woman). 0 = symmetric
BODY_W_CHEST = 0.0            # Each body SECTION gets its own CLIP reading and its own weight (0 = not used, and costs nothing).
BODY_W_STOMACH = 0.0          # Sections are placed from the face: below the chin, in face heights (BODY_SECTION_EDGES),
BODY_W_WAIST = 0.0            # so a bust only has a chest and a full body has them all. A section counts for its weight
BODY_W_THIGH = 0.0            # times how much of it is inside the person's box. Each section in use adds one CLIP
BODY_W_KNEE = 0.0             # pass to a body check. A face is 1.0, the whole-body reading is BODY_WEIGHT. tune.py sets these
BODY_SECTION_EDGES = "0.3,1.8,2.8,3.8,5.6,8.5"   # chest, stomach, waist, thigh, knee-down: band edges below the chin, in face heights
SECTION_FACE_CONF = 0.30      # a face this sure is enough to place the sections (separate from FACE_CONF; not tuned)
SECTION_MIN_COV = 0.35        # a section needs at least this much of its band inside the box to be read
SECTION_PAD = 0.25            # context added above and below a section's band, in face heights
UNCERTAIN_Z_FACE = 0.2        # the same band for people with a face reading: a face is real evidence, even a weak one
UNCERTAIN_Z = 0.6             # log-odds band around BLUR_THRESHOLD where the evidence is too weak to decide:
                              # inside it the previous decision stays (new people: BLUR_UNKNOWN)
HOLD_ESTABLISHED_S = 1.5      # a person seen in 8+ detector loops is held this long (instead of HOLD_S) after vanishing
RECOVER = True                # a person the detector just lost gets a second look in a zoomed crop around where they were
RECOVER_MAX = 2               # at most this many second looks per detector loop
BODY_SKIP_DIFF = 2.0          # a body / head crop that differs from the last checked one by less than this (mean, 0-255,
                              # on a 12x12 thumbnail) is not read again: the model would say the same thing
DEBUG_FLIPS = True            # print why a person's decision changed (face / body / style / gear / flag)
BLUR_SHORT_SIDE = 32          # blur patch is shrunk to ~this many px on its short side

# anime person detector: a second, anime-trained detector that runs next to YOLO and adds the boxes
# YOLO misses (flat 2D anime art). Its boxes go through the same tracker, face, body and fusion stages.
# Needs anime_person.onnx next to this file: python -m screenblur get-anime-model
ANIME_DETECTOR = True
ANIME_MODEL = paths.ANIME_MODEL
ANIME_CONF = 0.30             # its detection threshold. Lower finds more, with more false boxes
ANIME_IOU = 0.50              # its own overlap suppression
ANIME_IMGSZ = (640, 352)      # model input (width, height), multiples of 32. Only used when the model accepts
                              # any size; a model with a fixed size keeps it. Bigger sees smaller characters
ANIME_DEVICE = "cpu"          # "cpu" or "gpu" (DirectML)
ANIME_THREADS = 2             # CPU threads for it
ANIME_INTERVAL_S = 0.10       # minimum seconds between its runs (it runs on its own thread, off the latency path)
ANIME_MAX_AGE_S = 0.60        # its boxes older than this are dropped
ANIME_DUP_IOU = 0.40          # an anime box this similar to a YOLO box is a duplicate and is dropped...
ANIME_DUP_INSIDE = 0.80       # ...or when this much of it lies inside a YOLO box
ANIME_CONF_LOW = 0.15        # weak anime detections (this..ANIME_CONF) only keep an existing person alive, like CONF_LOW
ANIME_IDLE_INTERVAL_S = 0.35  # seconds between its runs while it isn't finding anything YOLO misses...
ANIME_IDLE_AFTER_S = 3.0      # ...i.e. when it added no standalone box for this long and nobody on screen looks drawn
STILL_DIFF = 1.5              # a picture that differs from the last processed one by less than this (mean, 0-255,
                              # on a 64x36 thumbnail) counts as 'nothing moved': the anime detector and the face
                              # scan skip it instead of re-detecting the same pixels
STILL_MAX_S = 0.8             # ...but never skip for longer than this

# blur policy
BLUR_THRESHOLD = 0.50         # blur when fused p(female) >= this. Lower = blur more when unsure
HYSTERESIS = 0.05             # once decided, p must cross the threshold by this much to flip
BLUR_UNKNOWN = False           # blur people with no reading of any kind yet
FACE_WEIGHT = 1.0             # how much face evidence counts
BODY_VIS_BUST = 3.0           # box size / face height at or below this = a bust or a face: the body reading counts least
BODY_VIS_FULL = 6.0           # at or above this (about knees up) the body reading counts fully; in between it ramps up
BODY_MIN_W = 0.20             # share of BODY_WEIGHT a body reading keeps when almost no body is in view (never 0:
                              # a masked bust can still be read from the chest). 1.0 = off, every body reading counts fully
BODY_WEIGHT = 1.0             # how much body evidence counts (raise it if you trust bodies more)

# face stage
FACE_CONF = 0.50              # min face detection score
MIN_FACE_PX = 24              # ignore faces smaller than this (per-person check)
HEAD_FRACTION = 0.45          # top part of the person box searched for a face
VOTES_NEEDED = 3              # readings before a person is treated as settled
WINDOW = 8                    # rolling window of recent readings per person
RECHECK_UNKNOWN_S = 0.20      # seconds between face searches for a person with no face reading
RECHECK_VOTING_S = 0.10       # seconds between face readings while collecting the first few
RECHECK_STABLE_S = 1.50       # seconds between face re-checks once a person is settled
CONFLICT_DELTA = 0.60         # a face reading this far from the average counts as a conflict
CONFLICT_COUNT = 2            # conflicting readings in a row that replace the old average

# body stage
BODY_BACKEND = "auto"         # "auto" (CLIP if its files exist, else Paddle), "clip", "paddle", "off"
CLIP_IMAGE_MODEL = paths.CLIP_IMAGE_MODEL     # made by export_clip.py
CLIP_PROMPTS = paths.CLIP_PROMPTS        # made by export_clip.py
CLIP_THREADS = 3              # CPU threads for the CLIP model (shared by all workers)
CLIP_DEVICE = "cpu"           # "cpu" or "gpu" (DirectML). Compare with: python -m screenblur bench-clip
CLIP_VIEWS = 1                # CLIP reads each crop this many ways and averages them: 1 = the crop only (off), 2 = + mirrored,
                              # 3 = + a slightly tighter crop. Off by default: readings are already averaged over time and
                              # unchanged crops are skipped. Try it with replay.py --sweep CLIP_VIEWS=1,2,3 before using it
CLIP_VIEWS_MARGIN = 3.0       # skip the extra views when the first reading is already this decisive (woman-vs-man logit
                              # gap), so only ambiguous people cost more. 0 = always use every view
CLIP_CLASSIFIER = False       # add what `tune` learned from your labels to CLIP's woman / man score
CLIP_SCALE = 100.0            # CLIP's logit scale; higher = more decisive probabilities
GEAR_CLASS = True             # CLIP also asks "is this someone in a helmet / mask / combat gear?"; the more
                              # it looks like that, the less a "female" reading counts. Needs the gear prompts
                              # in clip_prompts.npz (python -m screenblur build-clip)
GEAR_BIAS = 0.0               # logit shift for that question. Negative: gear has to be more obvious to count
                              # (try -3 if ordinary people get missed), positive: counts sooner
STYLE_ROUTER = True           # CLIP also asks "is this a real photo / realistic render, or drawn (anime, cartoon)?"
                              # On drawn people the face model (trained on real faces) counts for less.
                              # Needs the style prompts: python -m screenblur build-clip. Without them, or with
                              # False, nothing changes at all
STYLE_MIN_P = 0.60            # p(drawn) below this counts as a photo: behaviour exactly as before
STYLE_FULL_P = 0.90           # p(drawn) at or above this: the full effect below (in between: gradual)
STYLE_FACE_CUT = 0.85         # share of FACE_WEIGHT removed at full effect (1.0 = ignore the face model)
STYLE_HEAD_READING = True     # scan-found faces (no body box): on drawn heads, CLIP's reading of the head
                              # stands in for the body reading
BODY_MODEL = paths.PADDLE_MODEL     # PaddleClas fallback backend
BODY_THREADS = 2              # CPU threads for the Paddle model
BODY_GENDER_INDEX = 22        # output index of the Female attribute in the PULC model
BODY_FAST_S = 0.15            # seconds between body readings while collecting the first few
BODY_STABLE_S = 1.00          # seconds between body readings afterwards
BODY_MIN_PX = 64              # skip people shorter than this (too small to classify)

# full-screen face scan (faces with no person box: close-ups, cropped heads, missed characters)
SCAN_ENABLED = True
SCAN_DET_SIZE = 640           # face detector input for the scan
SCAN_THREADS = 4              # CPU threads for the scan models
SCAN_INTERVAL_S = 0.15        # minimum seconds between scans
SCAN_MIN_FACE_PX = 40         # ignore faces smaller than this in the scan
SCAN_BODY_ESTIMATE = True     # may extend the blur down over a guessed body under a scan-found face
SCAN_FACE_GROW = 1.6          # a scan-found face is blurred on its own: face box grown by this factor
SCAN_BODY_PRESENT_P = 0.50    # ...and extended down over the body when CLIP says the area under the face is
                              # a body (whatever its gender rating). Needs the "is it a body" prompts:
                              # run python -m screenblur build-clip once. Lower = extend more often
SCAN_BODY_MIN_P = 0.50        # fallback without those prompts (or with the Paddle body model): extend only
                              # if the body reads at least this feminine
SCAN_BODY_WIDTH = 3.2         # body estimate width, in face widths
SCAN_BODY_DEPTH = 4.5         # body estimate bottom edge, in face heights below the face's top
SCAN_EXPAND = 2.2             # when SCAN_BODY_ESTIMATE is off: face box grown by this factor
FACE_TRACK_TTL_S = 1.20       # keep a scan-found face this long after it was last seen

# per-app scanning: only look inside the windows of the .exe files you list
TARGET_APPS_FILE = paths.TARGET_APPS   # one .exe per line; empty = whole screen
TARGET_MODE = "auto"          # "auto", "union" (one box around all windows) or "each" (scan each window)
UNION_MAX_RATIO = 1.5         # auto: one combined box if it's at most this much bigger than the windows
MAX_SEPARATE = 4              # auto: more windows than this -> one combined box
WINDOW_POLL_S = 0.20          # how often to look for the target windows
MIN_WINDOW_PX = 120           # ignore windows smaller than this

# scrolling / motion: move boxes with the content between detections
MOTION_COMP = True
MOTION_SCALE = 4              # estimate motion on a picture this many times smaller
MOTION_MIN_RESPONSE = 0.30    # how clean the motion must look (1.0 = pure scroll, ~0 = unrelated)
# scroll prediction: the drawn blur is moved ahead by (scroll speed x its delay), and re-positioned
# between detector updates, so it stays on the content instead of trailing behind it
MOTION_PREDICT = True
MOTION_LEAD_EXTRA_MS = 10     # delay beyond the frame's own age (compositor/display). Blur trails the
                              # content when scrolling: raise it. Blur runs ahead of it: lower it.
MOTION_MAX_LEAD_MS = 80       # never extrapolate further ahead than this
MOTION_REPAINT_MS = 8         # how often the overlay re-positions the blur between detector updates

# scene cuts
SCENE_CUT_THRESHOLD = 45      # mean pixel change (0-255) on a tiny thumbnail that resets tracks

TIMING = True                 # print loop/scan/overlay timings and scene cuts
TIMING_EVERY_S = 5.0          # seconds between the timing tables
DEBUG_RAW = True              # print the first few raw model outputs (checks the output scales)

# hotkeys: polled, so they work while a game has focus. A chord is keys joined by "+":
# ctrl, alt, shift, a-z, 0-9, f1-f24, space, tab, pause, insert, delete, home, end, pageup, pagedown
PAUSE_KEY = "ctrl+alt+b"      # press: pause / resume everything (overlay cleared, models idle)
REVEAL_KEY = "f9"             # hold: no blur while held (tracking keeps running, so it returns at once)
FLAG_UNBLUR_KEY = "ctrl+alt+u"  # person under the cursor was blurred wrongly: stop, and learn it
FLAG_BLUR_KEY = "ctrl+alt+j"    # person under the cursor should be blurred: start, and learn it
FLAG_NOT_PERSON_KEY = "ctrl+alt+n"   # the box under the cursor isn't a person (UI, text, object)
UNDO_FLAG_KEY = "ctrl+alt+y"    # undo the last flag made in this session
DEBUG_VIEW_KEY = "ctrl+alt+d"  # toggle the on-screen debug view: boxes, evidence, held / weak / anime markers
DEBUG_VIEW_LEGEND = True      # in the debug view, list what the colours and tags mean under the status panel
DEBUG_VIEW_RAW = True         # in the debug view, also outline every raw detection (white YOLO, orange weak, magenta anime)
RECORD_KEY = "ctrl+alt+r"     # start / stop recording the raw frames the detector sees (replay them with replay.py)
MARK_KEY = "ctrl+alt+m"       # while recording: mark 'something went wrong here' (saves the cursor position too)
RECORD_DIR = paths.RECORDINGS
RECORD_MAX_S = 20.0           # a recording stops by itself after this many seconds
RECORD_JPEG_QUALITY = 95
HOTKEY_BEEP = True            # short beeps confirm pause / resume / flag (handy inside a game)

# feedback memory: flagged people are remembered as CLIP embeddings (no training needed).
# A person who looks like a flagged one gets a log-odds push toward the flagged answer.
FEEDBACK_DIR = paths.FEEDBACK   # memory.npz + the flagged crops as pictures
FEEDBACK_STRENGTH = 10.0      # log-odds push for a near-identical look; beats any single stage
FEEDBACK_SIM = 0.85           # CLIP cosine similarity where a flag starts to count (1.0 = identical)
FEEDBACK_MAX_DIST = 80        # px: the cursor may be this far outside a person's box and still pick them


# ---- config file ---------------------------------------------------------------
# Every simple setting above can be overridden from a JSON file, so tuned values don't have to be edited into this
# file: {"CONF": 0.27, "BODY_MIN_W": 0.3, ...}. The file is config.json next to blur.py, or the path given with
# --config PATH, or the BLUR_CONFIG environment variable. Keys starting with _ are ignored (tune.py writes notes there).
# `python -m screenblur run --write-config` writes a config.json holding all current values, to edit.
CONFIG_SKIP = {"HERE", "WDA_EXCLUDEFROMCAPTURE"}
CONFIG_LOADED = None


def settings_snapshot():
    """{name: value} of every simple UPPER_CASE setting defined so far (numbers, switches, short texts)."""
    return {k: v for k, v in globals().items()
            if k.isupper() and k not in CONFIG_SKIP and isinstance(v, (bool, int, float, str, type(None)))}


SETTINGS_DEFAULTS = settings_snapshot()               # the values written in this file, before any config file


def apply_config(cfg, source="config"):
    """Override settings from a dict. Unknown names and values of the wrong type are reported and ignored."""
    g, applied, bad = globals(), [], []
    for name, val in cfg.items():
        if name.startswith("_"):
            continue
        if name not in SETTINGS_DEFAULTS:
            bad.append(f"{name} (no such setting)")
            continue
        d = SETTINGS_DEFAULTS[name]
        if isinstance(d, bool):
            ok = isinstance(val, bool)
        elif isinstance(d, int):
            ok = isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == int(val)
            val = int(val) if ok else val
        elif isinstance(d, float):
            ok = isinstance(val, (int, float)) and not isinstance(val, bool)
            val = float(val) if ok else val
        elif isinstance(d, str):
            ok = isinstance(val, str)
        else:
            ok = isinstance(val, (bool, int, float, str, type(None)))
        if not ok:
            bad.append(f"{name} = {val!r} (expected {type(d).__name__})")
            continue
        g[name] = val
        applied.append(name)
    if "GPU_ID" in g:
        g["GPU_PROVIDERS"] = [("DmlExecutionProvider", {"device_id": g["GPU_ID"]}), "CPUExecutionProvider"]
    return applied, bad


def config_path():
    for i, a in enumerate(sys.argv):
        if a == "--config" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    if os.environ.get("BLUR_CONFIG"):
        return os.environ["BLUR_CONFIG"]
    p = paths.CONFIG
    return p if os.path.exists(p) else None


def load_config(path):
    global CONFIG_LOADED
    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        applied, bad = apply_config(cfg, path)
    except (OSError, ValueError) as e:
        print(f"config: could not read {path} ({e}); using the built-in settings")
        return
    CONFIG_LOADED = path
    print(f"config: {len(applied)} settings from {path}")
    for b in bad:
        print(f"config: ignored {b}")


def write_config(path):
    """Write every current simple setting (except file paths) as JSON, to edit."""
    cfg = {k: v for k, v in settings_snapshot().items()
           if not (isinstance(v, str) and (os.sep in v or "/" in v or v.endswith(".onnx")))}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    print(f"wrote {len(cfg)} settings to {path}")


_cp = config_path()
if _cp:
    load_config(_cp)

WDA_EXCLUDEFROMCAPTURE = 0x11
GPU_PROVIDERS = [("DmlExecutionProvider", {"device_id": GPU_ID}), "CPUExecutionProvider"]
CPU_PROVIDERS = ["CPUExecutionProvider"]
