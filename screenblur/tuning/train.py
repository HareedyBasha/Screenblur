"""Trains the classifier on your labeled crops and says honestly whether it helps.

    python -m screenblur train                           (train on data\\dataset and report)
    python -m screenblur train --test data\\heldout       (also judge it on sources kept out of everything)

W is "female"; M and N are "not female". Every number in the report comes from sources the model did not train on:
the sources are split into up to --folds groups, each group is judged by a model trained on the others, and the
strength of the pull toward the text prompts is chosen inside those others.

The result is saved to user\\classifier.npz and is NOT used until you set "CLIP_CLASSIFIER": true in
user\\config.json.
"""
import argparse
import sys

import numpy as np

from screenblur import paths
from screenblur import settings as cfg
from screenblur.core import classifier
from screenblur.tuning import tune

LAMBDAS = [None] + [float(v) for v in np.logspace(4, -2, 13)]      # strongest pull first; None = bias only


def split_sources(groups, female, folds):
    """Fold number of each crop. Whole sources stay together; the female crops are spread as evenly as possible."""
    ids = np.unique(groups)
    n = min(folds, len(ids))
    order = sorted(ids, key=lambda g: (-int(female[groups == g].sum()), -int((groups == g).sum())))
    load_w, load_n, of = [0] * n, [0] * n, {}
    for g in order:
        k = min(range(n), key=lambda i: (load_w[i], load_n[i]))
        of[g] = k
        load_w[k] += int(female[groups == g].sum())
        load_n[k] += int((groups == g).sum())
    return np.array([of[g] for g in groups])


def balanced(y):
    """Weights that make all W together count as much as all the others together."""
    return np.where(y == 1, 0.5 / max(1, (y == 1).sum()), 0.5 / max(1, (y == 0).sum()))


def choose_lambda(X, off, y, grp, scale, folds):
    """The pull strength with the lowest loss on sources held out from each fit."""
    fold = split_sources(grp, y == 1, folds)
    losses = []
    for lam in LAMBDAS:
        z = off.copy()
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            w, b = classifier.fit(X[tr], off[tr], y[tr], balanced(y[tr]), scale, lam)
            z[te] = off[te] + X[te] @ w + b
        losses.append(classifier.log_loss(z, y, balanced(y)))
    return LAMBDAS[int(np.argmin(losses))]


def ranks_right(z, female):
    a, b = z[female], z[~female]
    if not len(a) or not len(b):
        return float("nan")
    d = a[:, None] - b[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def decisions(data, P, corr):
    data.corr = corr
    return tune.Evaluator(data, tune.fixed_settings()).run(P).blur


def report(title, data, P, corr, off, use):
    """Full blur decisions (face, body, everything) with and without the correction."""
    lab = data.lab
    before, after = decisions(data, P, np.zeros(data.n)), decisions(data, P, corr)
    print(f"\n{title}")
    print(f"{'':<34}{'prompts only':>14}{'with classifier':>17}")
    female = lab[use] == 0
    for name, k, wrong in (("body alone at 0.5: women missed", 0, False), ("body alone at 0.5: men as women", 1, True)):
        rows = use & (lab == k)
        print(f"{name:<34}{int(((off[rows] > 0) == wrong).sum()):>14}{int((((off + corr)[rows] > 0) == wrong).sum()):>17}")
    print(f"{'CLIP body alone: ranks right':<34}{ranks_right(off[use], female):>14.0%}"
          f"{ranks_right((off + corr)[use], female):>17.0%}")
    for name, k, wrong in (("women not blurred", 0, False), ("men blurred", 1, True), ("non-people blurred", 2, True)):
        rows = lab == k
        a, b = int((before[rows] == wrong).sum()), int((after[rows] == wrong).sum())
        print(f"{name + f' (of {int(rows.sum())})':<34}{a:>14}{b:>17}")
    w = lab == 0
    print(f"women newly caught: {int((w & ~before & after).sum())}, newly lost: {int((w & before & ~after).sum())}")
    return before, after


def load_crops(folder):
    data, body = tune.build_data(folder)
    P = {name: getattr(cfg, name) for name in dir(cfg) if name.isupper()}
    S = P["CLIP_SCALE"]
    off = S * (data.f0 - data.f1)
    use = data.hb >= P["BODY_MIN_PX"]                    # the live program reads no smaller bodies
    return data, body, P, off.astype(np.float64), use


def main():
    ap = argparse.ArgumentParser(description="Train the classifier on your labeled crops.")
    ap.add_argument("--dir", default=paths.DATASET)
    ap.add_argument("--test", help="a labeled folder that is never trained or tuned on, for the final check")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    cfg.CLIP_CLASSIFIER = False                          # the baseline is the prompts alone
    data, body, P, off, use = load_crops(args.dir)
    X, S = np.asarray(data.emb, np.float64), P["CLIP_SCALE"]
    y, grp = (data.lab == 0).astype(np.float64), data.grp
    n_src = len(np.unique(grp[use]))
    if n_src < 3 or y[use].sum() < 20 or (y[use] == 0).sum() < 20:
        sys.exit("needs at least 3 sources, 20 W and 20 M / N crops")
    print(f"training on {use.sum()} crops ({int(y[use].sum())} W) from {n_src} sources")

    idx = np.flatnonzero(use)
    fold = split_sources(grp[idx], y[idx] == 1, args.folds)
    honest = np.zeros(data.n)
    for k in np.unique(fold):
        tr, te = idx[fold != k], idx[fold == k]
        lam = choose_lambda(X[tr], off[tr], y[tr], grp[tr], S, args.folds)
        w, b = classifier.fit(X[tr], off[tr], y[tr], balanced(y[tr]), S, lam)
        honest[te] = X[te] @ w + b
        held = sorted({data.group_names[g] for g in grp[te]})
        print(f"  held out {len(held)} source(s), pull = {'bias only' if lam is None else f'{lam:g}'}: "
              + ", ".join(h[:30] for h in held))

    before, after = report("On sources it did not train on:", data, P, honest, off, use)
    print("\nper source, women not blurred (prompts only -> with classifier):")
    for g, name in enumerate(data.group_names):
        rows = (grp == g) & (data.lab == 0)
        if rows.any():
            print(f"  {int((rows & ~before).sum()):>3} -> {int((rows & ~after).sum()):<3} of {int(rows.sum()):<4} {name[:50]}")

    lam = choose_lambda(X[idx], off[idx], y[idx], grp[idx], S, args.folds)
    w, b = classifier.fit(X[idx], off[idx], y[idx], balanced(y[idx]), S, lam)
    model = classifier.Classifier(w, b, body.cls[0] - body.cls[1], [data.names[i] for i in idx], honest[idx])
    paths.ensure_dirs()
    model.save(paths.CLASSIFIER)
    print(f"\nsaved {paths.CLASSIFIER} (pull = {'bias only' if lam is None else f'{lam:g}'})")

    if args.test:
        test, _, TP, toff, tuse = load_crops(args.test)
        same = set(test.group_names) & set(data.group_names)
        if same:
            print("WARNING: these test sources were also trained on: " + ", ".join(sorted(same)))
        corr = np.where(tuse, model.correction(np.asarray(test.emb, np.float64)), 0.0)
        report("On the held-back folder:", test, TP, corr, toff, tuse)

    print('\nTo try it, add "CLIP_CLASSIFIER": true to user\\config.json, then run tune again (the thresholds were '
          "chosen\nfor the prompts alone). Keep it only if women not blurred goes down without the others rising much.")


if __name__ == "__main__":
    main()
