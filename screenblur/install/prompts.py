"""Builds the two CLIP files of the body stage in one go:

  models/clip_image.onnx    the image encoder
  models/clip_prompts.npz   text embeddings of every prompt set below, and the image preprocessing values

    python -m screenblur build-clip

The first run downloads the CLIP weights (about 600 MB). Run it again after editing a prompt list.
"""
import os
import shutil

import numpy as np

from screenblur import paths

MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"    # a good speed/accuracy balance on CPU

# Matching subjects and templates for both classes, so neither side is favored by wording.
FEMALE = ["a woman", "a girl", "a female character", "a female video game character",
          "an anime girl"]
MALE = ["a man", "a boy", "a male character", "a male video game character", "an anime boy"]
TEMPLATES = ["a photo of {}", "an illustration of {}"]

# the crop shown to CLIP is the area below a detected face: neck, shoulders, chest, torso
BODY = [
    "a photo of a person's body",
    "a person's neck, shoulders and chest",
    "a person's torso wearing clothes",
    "a person's shoulders and arms",
    "a woman's body",
    "a man's body",
    "the upper body of a character in a video game",
    "the body of an anime character",
]
NOBODY = [
    "a screenshot of text and menus",
    "a game user interface",
    "an empty background",
    "scenery and landscape",
    "a wall or furniture",
    "a blurry background",
    "a plain colored surface",
    "an object on a table",
    "an animal",
    "a web page",
]


# fully covered or armored people, where nothing reliable about the person is visible
GEAR = [
    "a soldier wearing a helmet and a gas mask",
    "a person in full tactical gear and body armor",
    "a person wearing night vision goggles and a helmet",
    "a masked operator in a dark room",
    "the back of a helmeted head and a tactical vest",
    "a figure in a respirator and combat gear",
    "a swat team member in riot gear",
    "a person in a protective suit and a mask",
    "a dark silhouette of a person in low light",
]

PHOTO = [
    "a photograph of a person",
    "a photo of a real person",
    "a realistic photo of a woman",
    "a realistic photo of a man",
    "a realistic 3D video game character",
    "a screenshot of a realistic video game with a human character",
    "a still frame from a live action movie",
    "a candid photo of people",
    "a news photo of a person",
]
STYLIZED = [
    "an anime character",
    "an anime screenshot",
    "a drawing of an anime girl",
    "a drawing of an anime boy",
    "manga artwork",
    "a cartoon character",
    "a 2D illustration of a person",
    "digital anime art",
    "a cel shaded anime style character",
    "a visual novel character sprite",
]

# is the box only a piece of somebody? (the detector counts a lone hand as a person)
PART = [
    "a close-up of a hand",
    "a close-up of fingers",
    "a hand holding an object",
    "first person view of hands holding a weapon in a video game",
    "a close-up of an arm",
    "a close-up of feet or shoes",
]
WHOLE = [
    "a photo of a person",
    "a person standing",
    "the upper body of a person",
    "a person's head and shoulders",
    "a person seen from behind",
    "a person sitting down",
    "a video game character",
    "an anime character",
]

OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


def main():
    import onnxruntime as ort
    import open_clip
    import torch

    class ImageEncoder(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m.encode_image(x)

    paths.ensure_dirs()
    print(f"loading {MODEL} ({PRETRAINED}) ...")
    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL)

    def encode(prompts):
        with torch.no_grad():
            e = model.encode_text(tokenizer(prompts)).float()
            e = e / (e.norm(dim=-1, keepdim=True) + 1e-8)
        return e.cpu().numpy().astype(np.float32)

    def with_templates(subjects):
        return [t.format(s) for s in subjects for t in TEMPLATES]

    cfg_ = getattr(model.visual, "preprocess_cfg", None) or {}
    mean = np.array(cfg_.get("mean", OPENAI_MEAN), np.float32)
    std = np.array(cfg_.get("std", OPENAI_STD), np.float32)
    size = cfg_.get("size", 224)
    size = int(size[0] if isinstance(size, (tuple, list)) else size)

    encoder = ImageEncoder(model).eval()
    dummy = torch.randn(1, 3, size, size)
    tmp_model = paths.CLIP_IMAGE_MODEL + ".tmp"
    kwargs = dict(input_names=["image"], output_names=["embedding"], opset_version=17)
    with torch.no_grad():
        try:
            torch.onnx.export(encoder, dummy, tmp_model, dynamo=False, **kwargs)
        except TypeError:                    # older torch versions have no 'dynamo' argument
            torch.onnx.export(encoder, dummy, tmp_model, **kwargs)

    sess = ort.InferenceSession(tmp_model, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = encoder(dummy).numpy()[0]
    out = sess.run(None, {"image": dummy.numpy()})[0][0]
    cos = float(ref @ out / (np.linalg.norm(ref) * np.linalg.norm(out)))
    del sess
    print(f"export check: cosine similarity with the original = {cos:.5f} (should be about 1.0)")
    if cos < 0.999:
        os.remove(tmp_model)
        raise SystemExit("the exported model differs from the original; nothing was changed")

    sets = {"female": with_templates(FEMALE), "male": with_templates(MALE), "body": BODY, "nobody": NOBODY,
            "gear": GEAR, "photo": PHOTO, "stylized": STYLIZED,
            "part": PART, "whole": WHOLE}
    data = {name: encode(prompts) for name, prompts in sets.items()}
    if os.path.exists(paths.CLIP_PROMPTS):
        shutil.copy2(paths.CLIP_PROMPTS, paths.CLIP_PROMPTS + ".bak")
    tmp = paths.CLIP_PROMPTS + ".tmp.npz"
    np.savez(tmp, mean=mean, std=std, size=np.array(size), **data)
    os.replace(tmp_model, paths.CLIP_IMAGE_MODEL)
    os.replace(tmp, paths.CLIP_PROMPTS)
    print("done: wrote the CLIP image model and all prompt sets")


if __name__ == "__main__":
    main()
