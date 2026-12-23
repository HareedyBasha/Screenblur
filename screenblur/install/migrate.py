"""Moves the files of the old flat folder into the new layout. Nothing is overwritten or deleted.

    python -m screenblur migrate "C:\\path\\to\\old folder" --dry-run    show what would move
    python -m screenblur migrate "C:\\path\\to\\old folder"              move it
"""
import argparse
import glob
import os
import shutil

from screenblur import paths

# old name (relative to the old folder; * allowed) -> new folder
MOVES = [
    (("yolov8n.onnx", "anime_person.onnx", "clip_image.onnx", "clip_prompts.npz", "clip_prompts.npz.bak",
      "person_attribute.onnx"), paths.MODELS),
    (("bench_models/*.onnx", "bench_models/*.pt", "preblur_models/*.onnx", "preblur_models/*.pt", "yolov8*.pt"),
     paths.SIZES),
    (("config.json", "config.tuned.json", "profiles.json", "target_apps.txt", "setup_state.json", "launch_state.json",
      "feedback", "flags_tuned"), paths.USER),
    (("recordings", "dataset", "eval", "benchmark_images", "bench_out"), paths.DATA),
]
RENAMES = {"preblur_state.json": paths.VIDEO_STATE}


def plan(old):
    jobs = []
    for names, folder in MOVES:
        for name in names:
            for src in sorted(glob.glob(os.path.join(glob.escape(old), *name.split("/")))):
                jobs.append((src, os.path.join(folder, os.path.basename(src))))
    for name, dst in RENAMES.items():
        if os.path.exists(os.path.join(old, name)):
            jobs.append((os.path.join(old, name), dst))
    return jobs


def main():
    ap = argparse.ArgumentParser(description="Move an old installation's files into the new folders.")
    ap.add_argument("old", help="the folder that has blur.py and the model files now")
    ap.add_argument("--dry-run", action="store_true", help="only show what would move")
    args = ap.parse_args()
    jobs = plan(os.path.abspath(args.old))
    if not jobs:
        print("nothing to move")
        return
    if not args.dry_run:
        paths.ensure_dirs()
    for src, dst in jobs:
        if os.path.exists(dst):
            print(f"  skip (already there): {dst}")
            continue
        print(f"  {src}\n      -> {dst}")
        if not args.dry_run:
            shutil.move(src, dst)
    print("dry run: nothing was moved" if args.dry_run else "done. Now run: python -m screenblur setup")
