"""Hotkey polling thread."""
import threading
import traceback

from screenblur import settings as cfg
from screenblur.clock import time
from screenblur.live.keys import chord_down, parse_chord


class Hotkeys(threading.Thread):
    def __init__(self, pipeline):
        super().__init__(daemon=True)
        self.p = pipeline
        self.actions = [(parse_chord(cfg.PAUSE_KEY), pipeline.toggle_pause),
                        (parse_chord(cfg.FLAG_UNBLUR_KEY), lambda: pipeline.flag_person(-1)),
                        (parse_chord(cfg.FLAG_BLUR_KEY), lambda: pipeline.flag_person(+1)),
                        (parse_chord(cfg.FLAG_NOT_PERSON_KEY), lambda: pipeline.flag_person(-1, not_person=True)),
                        (parse_chord(cfg.UNDO_FLAG_KEY), pipeline.undo_flag),
                        (parse_chord(cfg.DEBUG_VIEW_KEY), pipeline.toggle_debug),
                        (parse_chord(cfg.RECORD_KEY), pipeline.toggle_record),
                        (parse_chord(cfg.MARK_KEY), pipeline.mark_record)]
        self.reveal = parse_chord(cfg.REVEAL_KEY)
        self.was_down = {}

    def run(self):
        print(f"hotkeys: pause {cfg.PAUSE_KEY} | hold {cfg.REVEAL_KEY} to reveal | "
              f"flag under cursor: unblur {cfg.FLAG_UNBLUR_KEY}, blur {cfg.FLAG_BLUR_KEY}, not a person {cfg.FLAG_NOT_PERSON_KEY}, undo {cfg.UNDO_FLAG_KEY} | "
              f"debug view {cfg.DEBUG_VIEW_KEY} | record {cfg.RECORD_KEY}, mark {cfg.MARK_KEY}")
        while True:
            try:
                for chord, fn in self.actions:
                    down = chord_down(chord)
                    if down and not self.was_down.get(chord):
                        threading.Thread(target=fn, daemon=True).start()   # never stall polling
                    self.was_down[chord] = down
                self.p.reveal = chord_down(self.reveal)
            except Exception:
                traceback.print_exc()
            time.sleep(0.02)
