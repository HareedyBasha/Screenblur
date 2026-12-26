"""One entry point:  python -m screenblur <command> [options]     (-h after a command shows its options)"""
import importlib
import sys

COMMANDS = {
    "setup": ("install.wizard", "install and check everything"),
    "start": ("install.modes", "pick a performance mode and run"),
    "run": ("live.app", "run with your config as it is (--list-windows, --write-config)"),
    "video": ("offline.video", "blur a video file"),
    "replay": ("offline.replay", "replay a recording and report flicker"),
    "collect": ("tuning.collect", "tuning step 1: collect crops"),
    "label": ("tuning.label", "tuning step 2: label them"),
    "tune": ("tuning.tune", "tuning step 3: find better settings"),
    "eval-style": ("tuning.eval_style", "measure the drawn / real router"),
    "detector": ("install.detector", "choose the person detector (e.g. yolo26n), if it is no slower"),
    "bench-detector": ("bench.detector", "time the person detector"),
    "bench-clip": ("bench.clip", "time the CLIP model"),
    "build-clip": ("install.prompts", "rebuild the CLIP files after editing prompts"),
    "get-anime-model": ("install.anime_model", "download the anime detector"),
    "migrate": ("install.migrate", "move files from the old flat folder into the new layout"),
}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "start"
    if name not in COMMANDS:
        print("usage: python -m screenblur <command> [options]\n")
        for cmd, (_, about) in COMMANDS.items():
            print(f"  {cmd:<17}{about}")
        sys.exit(0 if name in ("-h", "--help", "help") else 2)
    sys.argv = [f"screenblur {name}"] + sys.argv[2:]     # settings reads --config from here when first imported
    importlib.import_module("screenblur." + COMMANDS[name][0]).main()


if __name__ == "__main__":
    main()
