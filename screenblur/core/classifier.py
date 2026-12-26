"""A small correction to CLIP's woman / man score, learned from your own labeled crops (python -m screenblur tune).

    female log-odds = what the text prompts say + (embedding . w) + b

w and b are all that is learned. Training pulls them toward zero, i.e. toward the prompts alone, and only lets the
labels move them as far as that helps on sources the training didn't see.
"""
import os

import numpy as np


class Classifier:
    def __init__(self, w, b, direction, names=(), honest=()):
        self.w, self.b = np.asarray(w, np.float32), float(b)
        self.direction = np.asarray(direction, np.float32)          # the prompts it was trained against
        self.honest = dict(zip(names, honest))       # crop -> correction from a model that never saw its source

    def correction(self, emb):
        """Log-odds to add, for one embedding or a row of them."""
        return emb @ self.w + self.b

    def matches(self, direction):
        """False after the prompts or the CLIP model changed: the correction then means nothing."""
        return direction.shape == self.direction.shape and bool(np.allclose(direction, self.direction, atol=1e-4))

    def save(self, path):
        tmp = path + ".tmp.npz"
        np.savez(tmp, w=self.w, b=self.b, direction=self.direction, names=np.array(list(self.honest), str),
                 honest=np.array(list(self.honest.values()), np.float32))
        os.replace(tmp, path)


def load(path, direction, what="classifier"):
    """The saved classifier, or None when there is none or it was trained with other prompts."""
    if not os.path.exists(path):
        return None
    with np.load(path) as f:
        c = Classifier(f["w"], f["b"], f["direction"], [str(n) for n in f["names"]], f["honest"])
    if not c.matches(direction):
        print(f"note: the {what} was trained with other prompts or another CLIP model: run tune again")
        return None
    return c


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def log_loss(z, y, weight):
    return float((weight * (np.logaddexp(0.0, z) - y * z)).sum() / weight.sum())


def fit(X, offset, y, weight, scale, lam):
    """Weighted logistic regression on top of `offset` (the prompts' log-odds): z = offset + scale * X.v + b.
    lam penalises |v|^2, so a large lam keeps the prompts as they are. lam = None learns only the bias b."""
    X = np.asarray(X, np.float64)
    A = np.ones((len(y), 1)) if lam is None else np.hstack([scale * X, np.ones((len(y), 1))])
    s = weight / weight.sum()
    ridge = np.full(A.shape[1], 1e-4 if lam is None else lam)
    ridge[-1] = 1e-3

    def loss(t):
        z = offset + A @ t
        return float((s * (np.logaddexp(0.0, z) - y * z)).sum() + 0.5 * (ridge * t * t).sum())

    t = np.zeros(A.shape[1])
    cur = loss(t)
    for _ in range(60):                                             # damped Newton
        p = _sig(offset + A @ t)
        grad = A.T @ (s * (p - y)) + ridge * t
        hess = (A * (s * p * (1.0 - p))[:, None]).T @ A + np.diag(ridge)
        step = np.linalg.solve(hess, grad)
        size = 1.0
        while size > 1e-6 and loss(t - size * step) > cur:
            size *= 0.5
        t = t - size * step
        new = loss(t)
        done = cur - new < 1e-10
        cur = new
        if done:
            break
    w = np.zeros(X.shape[1]) if lam is None else scale * t[:-1]
    return w, float(t[-1])
