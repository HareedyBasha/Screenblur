import unittest

import numpy as np

from screenblur.core import classifier


class Fit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 16))
        self.X = X / np.linalg.norm(X, axis=1, keepdims=True)
        self.y = (self.X[:, 3] > 0).astype(float)          # the truth is a direction the "prompts" don't know

    def fit(self, lam):
        n = len(self.y)
        return classifier.fit(self.X, np.zeros(n), self.y, np.ones(n), 50.0, lam)

    def test_it_learns_what_the_labels_say(self):
        w, b = self.fit(0.1)
        self.assertGreater(((self.X @ w + b > 0) == self.y).mean(), 0.95)

    def test_a_strong_pull_stays_near_the_prompts(self):
        self.assertLess(np.linalg.norm(self.fit(1e6)[0]), 0.01 * np.linalg.norm(self.fit(0.1)[0]))
        self.assertEqual(float(np.abs(self.fit(None)[0]).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
