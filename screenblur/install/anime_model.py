"""Downloads the anime person detector for blur.py and saves it as anime_person.onnx next to this file.

    python -m screenblur get-anime-model             (the small 'n' model: a good start)
    python -m screenblur get-anime-model --size s    (bigger and a bit more accurate, slower: n < s < m < x)

The models come from the deepghs/anime_person_detection repository on Hugging Face (YOLOv8 models trained
on anime art). Check the licence on that page before you use them. Nothing but the standard library is
needed to download; onnxruntime (already installed for blur.py) is used to check the file afterwards.

If the download fails, get the file by hand (see the README, 'Anime person detector') and save it as
anime_person.onnx next to blur.py.
"""
import argparse
import os
import sys
import urllib.request

from screenblur import paths

REPO = "deepghs/anime_person_detection"
OUT = paths.ANIME_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="n", choices=["n", "s", "m", "x"])
    ap.add_argument("--version", default="v1.1", help="model version folder: v0, v1 or v1.1")
    ap.add_argument("--url", help="download from this address instead (any anime YOLOv8 .onnx)")
    args = ap.parse_args()

    name = f"person_detect_{args.version}_{args.size}"
    url = args.url or f"https://huggingface.co/{REPO}/resolve/main/{name}/model.onnx"
    print(f"downloading {url}")
    paths.ensure_dirs()
    tmp = OUT + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f"download failed ({e}).\nDownload it by hand: open\n"
                 f"  https://huggingface.co/{REPO}/tree/main/{name}\n"
                 f"click the download icon next to model.onnx and save it as\n  {OUT}")

    import onnxruntime as ort
    try:
        sess = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"])
        inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
        meta = sess.get_modelmeta().custom_metadata_map
    except Exception as e:
        os.remove(tmp)
        sys.exit(f"the downloaded file is not a usable ONNX model ({e}); nothing was saved")
    os.replace(tmp, OUT)
    print(f"saved {OUT}")
    print(f"  input {inp.name} {inp.shape}, output {out.name} {out.shape}")
    print(f"  names: {meta.get('names')}  imgsz: {meta.get('imgsz')}")
    print("done. Start the program; it prints 'anime person detector: ...' when it loads the model.")


if __name__ == "__main__":
    main()
