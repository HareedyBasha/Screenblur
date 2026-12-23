"""The tracker and the keep-the-previous-decision rule. No Windows, no models."""
import unittest

from screenblur import settings as cfg
from screenblur.core import fusion, track

BOX = (100, 100, 80, 200)


class Tracking(unittest.TestCase):
    def test_a_moved_box_is_the_same_person(self):
        tracks = []
        track.update_tracks(tracks, [BOX])
        first = tracks[0]
        track.update_tracks(tracks, [(110, 105, 80, 200)])
        self.assertEqual(len(tracks), 1)
        self.assertIs(tracks[0], first)
        self.assertEqual((first.hits, first.miss), (1, 0))

    def test_a_weak_box_keeps_a_person_but_never_creates_one(self):
        tracks = []
        track.update_tracks(tracks, [BOX], weak={BOX})
        self.assertEqual(tracks, [])
        track.update_tracks(tracks, [BOX])
        track.update_tracks(tracks, [BOX], weak={BOX})
        self.assertEqual(tracks[0].miss, 0)

    def test_a_returning_person_keeps_what_was_learned(self):
        old = track.Track(BOX)
        old.add_body_reading(0.9)
        old.add_section_reading(0, 0.8, 1.0)
        old.decision, old.pin = True, 2.0
        grave = [(track.time.monotonic(), old)]
        tracks = []
        track.update_tracks(tracks, [BOX], grave=grave)
        new = tracks[0]
        self.assertEqual((new.body_readings, new.sec, new.decision, new.pin), ((0.9,), old.sec, True, 2.0))
        self.assertEqual(grave, [])

    def test_adding_a_section_leaves_a_loop_over_the_old_ones_alone(self):
        t = track.Track(BOX)
        t.add_section_reading(0, 0.8, 1.0)
        for _ in t.sec.items():
            t.add_section_reading(1, 0.7, 1.0)
        self.assertEqual(sorted(t.sec), [0, 1])


class Decision(unittest.TestCase):
    def test_weak_evidence_keeps_the_previous_decision(self):
        for previous in (True, False):
            t = track.Track(BOX)
            t.add_body_reading(cfg.BLUR_THRESHOLD)     # exactly on the line: inside the uncertain band
            t.decision = previous
            self.assertEqual(fusion.should_blur(t), previous)


if __name__ == "__main__":
    unittest.main()
