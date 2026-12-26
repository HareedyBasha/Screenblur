"""The learned stages of `tune`.

Person check (first): is there a person in the box at all? Learned from your W and M crops against your N crops
(text, UI, cars, scenery). It answers its own question, so the woman / man correction below no longer has to.

The classifier stage of `tune`: is a classifier trained on your labels better than the text prompts alone?

For each group of sources, the settings are tuned on all the OTHER sources twice, once without and once with the
classifier, and both results are judged on the group neither saw. Both start from the built-in defaults, because your
own config may already have been tuned on these very crops. W is "female"; M is "not female". N crops are left to the
person check; without one (too few N labels) they count as "not female" too.
"""
import numpy as np

from screenblur import settings as cfg
from screenblur.core import classifier
from screenblur.tuning import tune

LAMBDAS = [None] + [float(v) for v in np.logspace(4, -2, 13)]      # strongest pull first; None = bias only
MIN_GAIN = 0.01                    # match rate it must add on unseen sources to be used


def split_sources(groups, female, folds):
    """Fold number of each crop. Whole sources stay together; the female crops are spread as evenly as possible.
    Depends only on the data, so the same crops are always split the same way."""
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


class Trainer:
    def __init__(self, data, body, folds, target="female", without_n=False, extra=None):
        self.data, self.body, self.folds = data, body, folds
        self.scale = cfg.CLIP_SCALE
        self.X = np.asarray(data.emb, np.float64)
        self.readable = data.hb >= cfg.BODY_MIN_PX                               # the live program reads no smaller
        if target == "person":
            self.off = np.zeros(data.n)                                          # no text prompt to lean on
            self.y = (data.lab != 2).astype(np.float64)
            self.spread = data.lab == 2                                          # every fold needs some N
            self.use = self.readable
        else:
            self.off = np.asarray(self.scale * (data.f0 - data.f1), np.float64)  # what the prompts say
            self.y = (data.lab == 0).astype(np.float64)
            self.spread = data.lab == 0
            self.use = self.readable & (data.lab != 2) if without_n else self.readable
        # flags: added to every fit, never to a test, so scores stay measured on the labelled crops
        self.extra = None
        if extra is not None:
            ok = extra.hb >= cfg.BODY_MIN_PX
            if target == "person":
                off, y = np.zeros(extra.n), extra.lab != 2
            else:
                off, y = self.scale * (extra.f0 - extra.f1), extra.lab == 0
                if without_n:
                    ok = ok & (extra.lab != 2)
            self.extra = (np.asarray(extra.emb, np.float64)[ok], np.asarray(off, np.float64)[ok],
                          y.astype(np.float64)[ok])

    def enough(self):
        u = self.use
        return (len(np.unique(self.data.grp[u])) >= 3 and self.y[u].sum() >= 20 and (self.y[u] == 0).sum() >= 20)

    def fit(self, rows, lam):
        X, off, y = self.X[rows], self.off[rows], self.y[rows]
        if self.extra is not None:
            X, off, y = (np.concatenate([a, b]) for a, b in zip((X, off, y), self.extra))
        return classifier.fit(X, off, y, balanced(y), self.scale, lam)

    def choose_lambda(self, rows):
        """The pull strength with the lowest loss on sources held out from each fit."""
        fold = split_sources(self.data.grp[rows], self.spread[rows], self.folds)
        losses = []
        for lam in LAMBDAS:
            z = self.off[rows].copy()
            for k in np.unique(fold):
                w, b = self.fit(rows[fold != k], lam)
                z[fold == k] += self.X[rows[fold == k]] @ w + b
            losses.append(classifier.log_loss(z, self.y[rows], balanced(self.y[rows])))
        return LAMBDAS[int(np.argmin(losses))]

    def out_of_fold(self, rows):
        """Corrections for `rows`, each from a model that didn't see its source. Returns (all crops, lambda)."""
        lam = self.choose_lambda(rows)
        fold = split_sources(self.data.grp[rows], self.spread[rows], self.folds)
        out = np.zeros(self.data.n)
        for k in np.unique(fold):
            w, b = self.fit(rows[fold != k], lam)
            out[rows[fold == k]] = self.X[rows[fold == k]] @ w + b
        return out, lam

    def unseen(self, train_mask):
        """What a fit on the training crops gives: honest values for them, the model's values for all others."""
        rows = np.flatnonzero(train_mask & self.use)
        corr, lam = self.out_of_fold(rows)
        w, b = self.fit(rows, lam)
        rest = self.readable.copy()
        rest[rows] = False
        corr[rest] = self.X[rest] @ w + b
        return corr

    def final(self):
        """(classifier trained on everything, the honest correction of every crop)."""
        rows = np.flatnonzero(self.use)
        honest, lam = self.out_of_fold(rows)
        w, b = self.fit(rows, lam)
        model = classifier.Classifier(w, b, self.body.cls[0] - self.body.cls[1],
                                      [self.data.names[i] for i in rows], honest[rows])
        everything = np.where(self.use, honest, model.correction(self.X))
        return model, everything

    def compare(self, active, fixed, budget, fp_weight, n_weight, tols, prune_tol):
        """The test described at the top. Returns (blur decisions without, with) over all crops."""
        data = self.data
        base = {n: getattr(cfg, n) if n not in active else cfg.SETTINGS_DEFAULTS.get(n, getattr(cfg, n))
                for n in tune.NAMES}
        search = (budget[3], budget[4], budget[5], 0, 0, 0)
        fold = split_sources(data.grp, self.spread, self.folds)
        blur = [np.zeros(data.n, bool), np.zeros(data.n, bool)]
        rate = lambda rows, arm: tune.match_rate(data.lab[rows], blur[arm][rows], fp_weight, n_weight)
        saved = data.corr
        for k in np.unique(fold):
            test, train = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
            for arm, corr in enumerate((np.zeros(data.n), self.unseen(fold != k))):
                data.corr = corr
                space = tune.Space(base, active)
                sub = tune.Evaluator(data.subset(train), fixed, fp_weight, n_weight)
                u, _, objective = tune.optimize(sub, space, search, np.random.default_rng(0),
                                                log=lambda *_: None, tag="")
                u, _ = tune.prune(objective, u, space.u0, space.active, prune_tol, tols)
                everything = tune.Evaluator(data, fixed, fp_weight, n_weight)
                blur[arm][test] = everything.run(space.values(u)).blur[test]
            names = ", ".join(data.group_names[g][:25] for g in sorted(set(data.grp[test])))
            print(f"  held out {names[:60]}: off {rate(test, 0):.1%} -> on {rate(test, 1):.1%}")
        data.corr = saved
        return blur


def person_stage(data, body, args, extra=None):
    """Train the person check. Returns (model, p(person) of every crop, each from a model that never saw its source,
    whether it is good enough to be left on), or None without enough labels."""
    trainer = Trainer(data, body, args.folds, target="person", extra=extra)
    u = trainer.use
    people, junk = u & (data.lab != 2), u & (data.lab == 2)
    if len(np.unique(data.grp[u])) < 3 or people.sum() < 20 or junk.sum() < 20:
        print(f"\nperson check: skipped (needs 3 sources, 20 W / M and 20 N crops at least {cfg.BODY_MIN_PX} px tall; "
              f"you have {int(people.sum())} and {int(junk.sum())})")
        return None
    print("\nperson check: learning 'is this a person?' from your W / M against your N crops ...")
    model, logits = trainer.final()
    p = classifier._sig(logits)
    women = u & (data.lab == 0)
    print(f"  {'threshold':>10} {'keeps women':>12} {'keeps men':>10} {'rejects N':>10}   (on sources it did not learn from)")
    for thr in (0.1, 0.25, 0.5):
        share = lambda m: f"{(p[m] >= thr).mean():.1%}" if m.any() else "-"
        print(f"  {thr:>10.2f} {share(women):>12} {share(u & (data.lab == 1)):>10} {(p[junk] < thr).mean():>10.1%}")
    # good enough: at the cut that keeps 99 % of the people, it still removes half of the junk
    cut = np.quantile(p[people], 0.01)
    reliable = bool((p[junk] < cut).mean() >= 0.5)
    print("  -> " + ("reliable: it is left on unless it costs matches" if reliable else
                    "weak on unseen sources: used only if it clearly helps (more N labels from more sources fix this)"))
    return model, p, reliable


def stage(data, body, active, fixed, budget, args, tols, without_n=False, extra=None):
    """Runs the comparison and prints it. Returns (use it, model, honest corrections), or None without enough data."""
    trainer = Trainer(data, body, args.folds, without_n=without_n, extra=extra)
    if not trainer.enough():
        print("\nclassifier: skipped (needs 3 sources, 20 W and 20 M / N crops)")
        return None
    print("\nclassifier: tuning each held-out group twice, without and with it (this takes a while) ...")
    off, on = trainer.compare(active, fixed, budget, args.fp_weight, args.n_weight, tols, args.prune_tol)
    lab = data.lab
    rate = lambda b: tune.match_rate(lab, b, args.fp_weight, args.n_weight)
    print(f"\n  {'on sources not tuned on':<32}{'classifier off':>16}{'classifier on':>16}")
    print(f"  {'match with your labels':<32}{rate(off):>16.1%}{rate(on):>16.1%}")
    for name, k, wrong in (("women not blurred", 0, False), ("men blurred", 1, True), ("non-people blurred", 2, True)):
        rows = lab == k
        print(f"  {name + f' (of {int(rows.sum())})':<32}{int((off[rows] == wrong).sum()):>16}"
              f"{int((on[rows] == wrong).sum()):>16}")
    gain = rate(on) - rate(off)
    use = args.classifier == "on" or gain >= MIN_GAIN
    print(f"  -> {100 * gain:+.1f} points: " + ("the classifier is used for the rest of this run" if use else
                                               "not enough to be worth it, so it stays off"))
    model, honest = trainer.final()
    return use, model, honest
