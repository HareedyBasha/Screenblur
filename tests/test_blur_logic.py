"""The person check, the gate, two people in one box, and how hard it is to un-blur someone."""
import unittest

from screenblur import settings as cfg
from screenblur.core import combine, fusion
from screenblur.core.sections import pick_face
from screenblur.core.track import Track

NAMES = ["PERSON_VETO", "SECOND_FACE_SHARE", "UNBLUR_EXTRA_Z", "BLUR_THRESHOLD", "PERSON_GATE_MIN",
         "STYLE_ROUTER", "DEBUG_FLIPS", "UNCERTAIN_Z_FACE", "UNCERTAIN_Z", "BLUR_UNKNOWN"]


class Rules(unittest.TestCase):
    def setUp(self):
        self.saved = {n: getattr(cfg, n) for n in NAMES}
        cfg.PERSON_VETO, cfg.SECOND_FACE_SHARE, cfg.UNBLUR_EXTRA_Z = 0.3, 0.5, 0.4
        cfg.BLUR_THRESHOLD, cfg.PERSON_GATE_MIN, cfg.BLUR_UNKNOWN = 0.5, 1.0, False
        cfg.UNCERTAIN_Z_FACE, cfg.UNCERTAIN_Z = 0.2, 0.6
        cfg.STYLE_ROUTER = cfg.DEBUG_FLIPS = False

    def tearDown(self):
        for n, v in self.saved.items():
            setattr(cfg, n, v)

    def person(self, face=None, person=None, decision=None):
        t = Track((0, 0, 100, 300))
        if face is not None:
            t.add_reading(face)
        if person is not None:
            t.add_person_reading(person)
        t.decision = decision
        return t

    def test_not_a_person_is_never_blurred_unless_flagged(self):
        t = self.person(face=0.99, person=0.05, decision=True)
        self.assertFalse(fusion.should_blur(t))
        t.pin = 10.0
        self.assertTrue(fusion.should_blur(t))
        self.assertTrue(fusion.should_blur(self.person(face=0.99, person=0.9)))

    def test_a_gated_box_is_not_blurred_at_a_low_threshold(self):
        cfg.PERSON_GATE_MIN, cfg.BLUR_THRESHOLD = 0.0, 0.25
        t = self.person(face=0.5)
        t.add_pres_reading(0.0)                         # surely not a person
        self.assertFalse(fusion.should_blur(t))

    def test_a_woman_beside_a_man_counts(self):
        man, woman = (0, 0, 60, 60, 0.02, 0.9), (60, 0, 48, 48, 0.97, 0.9)
        self.assertEqual(pick_face([man, woman], 200, 400)[0], 0.97)
        self.assertEqual(pick_face([man, woman[:4] + (0.6, 0.9)], 200, 400)[0], 0.02)     # not clearly female
        cfg.SECOND_FACE_SHARE = 1.0
        self.assertEqual(pick_face([man, woman], 200, 400)[0], 0.02)

    def test_clearing_takes_more_than_blurring(self):
        leaning_male = 0.40                             # -0.41 log-odds: past the 0.2 band, inside 0.2 + 0.4
        self.assertTrue(fusion.should_blur(self.person(face=leaning_male, decision=True)))
        self.assertFalse(fusion.should_blur(self.person(face=leaning_male)))
        self.assertFalse(fusion.should_blur(self.person(face=0.05, decision=True)))

    def test_shrinking_goes_to_the_threshold(self):
        self.assertAlmostEqual(float(combine.shrink_to_threshold(3.0, 0.0, 0.25)), float(combine.logit(0.25)))
        self.assertEqual(float(combine.shrink_to_threshold(3.0, 1.0, 0.25)), 3.0)


if __name__ == "__main__":
    unittest.main()
