"""Hotkey flags as training data for `tune`. The feedback folders are the labels:
blur = W, unblur = M, notperson = N, so moving or deleting a picture changes the label too.

They only help the woman / man classifier and the person check to LEARN. Scores and thresholds are still measured
on your labelled crops alone, because flags are mostly mistakes. Your dataset is never written to.
"""
import json
import os
import shutil

import numpy as np

from screenblur import paths, settings as cfg

FOLDERS = {"blur": "W", "unblur": "M", "notperson": "N"}
SAME = 0.985                # two flags of one kind this alike are one example (a long look at one character)


def export(dest):
    """Lay the flags out like a small dataset in dest. Returns how many there are.

    Only pictures with a .json note beside them are used: flags from before this feature can't say man or
    not-a-person, and a scan-found head isn't a whole box. Those still work live, as before."""
    entries, labels = [], {}
    crops = os.path.join(dest, "crops")
    for sub, lab in FOLDERS.items():
        folder = os.path.join(cfg.FEEDBACK_DIR, sub)
        for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            stem, ext = os.path.splitext(f)
            note = os.path.join(folder, stem + ".json")
            if ext.lower() != ".jpg" or not os.path.exists(note):
                continue
            with open(note, encoding="utf-8") as fh:
                info = json.load(fh)
            name = f"{sub}_{stem}"
            os.makedirs(crops, exist_ok=True)
            shutil.copy2(os.path.join(folder, f), os.path.join(crops, name + ".jpg"))
            bx, by, bw, bh = info["box_in_crop"]
            entries.append({"name": name, "source": "flag", "frame": len(entries), "box": [bx, by, bw, bh],
                            "frame_size": [bw, bh], "box_in_crop": [bx, by, bw, bh], "yolo": 1.0, "anime": 0.0})
            labels[name] = lab
    if entries:
        with open(os.path.join(dest, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"entries": entries, "head_fraction": cfg.HEAD_FRACTION, "anime_used": False}, fh)
        with open(os.path.join(dest, "labels.json"), "w", encoding="utf-8") as fh:
            json.dump(labels, fh)
    return len(entries)


def distinct(data):
    """Indices of the flags to train on, near-identical ones of one label dropped."""
    e = data.emb / np.maximum(np.linalg.norm(data.emb, axis=1, keepdims=True), 1e-9)
    keep = []
    for i in range(data.n):
        if not any(data.lab[j] == data.lab[i] and float(e[i] @ e[j]) > SAME for j in keep):
            keep.append(i)
    return np.array(keep, int)


def load():
    """The flags as tune's Data, or None when there are none."""
    dest = os.path.join(paths.DATA, "flagged")
    if not export(dest):
        return None
    from screenblur.tuning import tune
    with open(os.path.join(dest, "meta.json"), encoding="utf-8") as fh:
        entries = json.load(fh)["entries"]
    data, _ = tune.build_data(dest, entries=entries)        # by name: a handful of flags is fine
    data = data.subset(distinct(data))
    counts = ", ".join(f"{int((data.lab == i).sum())} {n}" for i, n in enumerate("WMN"))
    print(f"flags added to training: {counts} (near-duplicates merged)")
    return data
