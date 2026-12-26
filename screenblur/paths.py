"""Every folder and data file the program uses. Change a location here and nowhere else."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = os.path.join(ROOT, "models")           # downloaded / exported model files (not in git)
SIZES = os.path.join(MODELS, "sizes")           # person detector exported at other input sizes
USER = os.path.join(ROOT, "user")               # your settings, flags and saved choices
DATA = os.path.join(ROOT, "data")               # recordings, datasets, benchmark pictures

DETECTOR_NAMES = r"yolo(v8|11|26)[nsmlx]"


def person_model(name):
    return os.path.join(MODELS, name + ".onnx")


def chosen_detector(file):
    """The detector picked with `python -m screenblur detector`, else the original yolov8n."""
    try:
        with open(file, encoding="utf-8") as f:
            name = f.read().strip()
    except OSError:
        return "yolov8n"
    return name if re.fullmatch(DETECTOR_NAMES, name) and os.path.exists(person_model(name)) else "yolov8n"


DETECTOR_FILE = os.path.join(USER, "detector.txt")
PERSON_NET = chosen_detector(DETECTOR_FILE)
PERSON_MODEL = person_model(PERSON_NET)
ANIME_MODEL = os.path.join(MODELS, "anime_person.onnx")
CLIP_IMAGE_MODEL = os.path.join(MODELS, "clip_image.onnx")
CLIP_PROMPTS = os.path.join(MODELS, "clip_prompts.npz")
PADDLE_MODEL = os.path.join(MODELS, "person_attribute.onnx")

CONFIG = os.path.join(USER, "config.json")
ACTIVE_CONFIG = os.path.join(USER, "config.active.json")
TUNED_CONFIG = os.path.join(USER, "config.tuned.json")
PROFILES = os.path.join(USER, "profiles.json")
CLASSIFIER = os.path.join(USER, "classifier.npz")
PERSON_HEAD = os.path.join(USER, "person.npz")
TARGET_APPS = os.path.join(USER, "target_apps.txt")
FEEDBACK = os.path.join(USER, "feedback")
SETUP_STATE = os.path.join(USER, "setup_state.json")
LAUNCH_STATE = os.path.join(USER, "launch_state.json")
VIDEO_STATE = os.path.join(USER, "video_state.json")

RECORDINGS = os.path.join(DATA, "recordings")
DATASET = os.path.join(DATA, "dataset")
EVAL = os.path.join(DATA, "eval")
BENCH_IMAGES = os.path.join(DATA, "benchmark_images")
BENCH_OUT = os.path.join(DATA, "bench_out")


def ensure_dirs():
    for d in (MODELS, SIZES, USER, DATA):
        os.makedirs(d, exist_ok=True)
