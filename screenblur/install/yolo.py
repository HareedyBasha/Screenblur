"""Exports a YOLOv8 person detector at a given input size into models/sizes/."""
import os
import subprocess
import sys

from screenblur import paths


def export_path(name, size):
    return os.path.join(paths.SIZES, f"{name}_{size[0]}x{size[1]}.onnx")


def export(name, size, simplify=False):
    """Export (and on first use download) the model. True on success. Ultralytics may install the CPU-only
    onnxruntime while doing it: call wizard.fix_onnxruntime() when you are done exporting."""
    os.makedirs(paths.SIZES, exist_ok=True)
    extra = ", simplify=True" if simplify else ""
    code = ("from ultralytics import YOLO\n"
            f"print(YOLO('{name}.pt').export(format='onnx', imgsz=({size[0]}, {size[1]}){extra}))")
    made = os.path.join(paths.SIZES, f"{name}.onnx")
    print(f"exporting {name} at {size[0]}x{size[1]} ...", flush=True)
    ok = subprocess.run([sys.executable, "-c", code], cwd=paths.SIZES).returncode == 0 and os.path.exists(made)
    if ok:
        os.replace(made, export_path(name, size))
    return ok
