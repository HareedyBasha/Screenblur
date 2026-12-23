"""The shared formulas must give the same answer for one person and for an array of people."""
import unittest

import numpy as np

from screenblur.core import combine


class OneAndManyAgree(unittest.TestCase):
    def test_weighted_average(self):
        face, body = np.array([0.9, 0.2, 0.5]), np.array([0.6, 0.1, 0.99])
        has_face = np.array([True, False, True])
        many, _ = combine.weighted_log_odds([(2.0, face, has_face), (1.0, body, True)])
        for i in range(3):
            one, _ = combine.weighted_log_odds([(2.0, face[i], has_face[i]), (1.0, body[i], True)])
            self.assertAlmostEqual(float(one), float(many[i]))

    def test_no_evidence(self):
        z, has = combine.weighted_log_odds([(1.0, 0.9, False)])
        self.assertEqual((float(z), bool(has)), (0.0, False))

    def test_uncertain_band_keeps_the_fallback(self):
        out = combine.decide(np.array([1.0, -1.0, 0.1]), 0.5, False)
        self.assertEqual(out.tolist(), [True, False, False])
        self.assertTrue(combine.decide(0.1, 0.5, True))


if __name__ == "__main__":
    unittest.main()
