"""The parts that need no Windows and no models. Run:  python -m unittest discover tests"""
import unittest

from screenblur import settings as cfg
from screenblur.core import fusion, geometry, sections, track


class Geometry(unittest.TestCase):
    def test_duplicate_anime_box_is_dropped_and_a_new_one_kept(self):
        primary = [(0, 0, 100, 200)]
        self.assertEqual(geometry.merge_boxes(primary, [(2, 2, 96, 196)]), primary)
        self.assertEqual(len(geometry.merge_boxes(primary, [(400, 0, 100, 200)])), 2)

    def test_iou_of_a_box_with_itself(self):
        self.assertAlmostEqual(geometry.iou((5, 5, 10, 10), (5, 5, 10, 10)), 1.0)


class Fusion(unittest.TestCase):
    def test_no_evidence_is_unknown(self):
        self.assertIsNone(fusion.fused_p(track.Track((0, 0, 100, 200))))

    def test_readings_move_the_result(self):
        for p, check in ((0.95, self.assertGreater), (0.05, self.assertLess)):
            t = track.Track((0, 0, 100, 200))
            t.add_reading(p)
            t.add_body_reading(p)
            check(fusion.fused_p(t), 0.5)

    def test_every_body_section_has_a_weight_setting(self):
        for k in range(len(sections.SECTION_KEYS)):
            self.assertGreaterEqual(sections.section_weight(k), 0.0)


class Settings(unittest.TestCase):
    def test_wrong_type_is_rejected(self):
        before = cfg.CONF
        applied, bad = cfg.apply_config({"CONF": "high"})
        self.assertEqual((applied, len(bad), cfg.CONF), ([], 1, before))


if __name__ == "__main__":
    unittest.main()
