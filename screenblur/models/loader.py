"""Loads every model the pipeline needs."""
import os

from screenblur import settings as cfg
from screenblur.models.anime import AnimeDetector
from screenblur.models.clip import make_body_stage
from screenblur.models.face import FaceStage
from screenblur.models.person import make_person_session


def load_models():
    """Everything blur.py loads at start: (person session, face stages, body stage, scan stage, anime detector)."""
    person_sess = make_person_session(cfg.MODEL, cfg.PERSON_DEVICE, cfg.PERSON_THREADS)
    face_stages = [FaceStage(cfg.FACE_DEVICE, cfg.FACE_THREADS) for _ in range(cfg.FACE_WORKERS)]
    body = make_body_stage()
    anime = None
    if cfg.ANIME_DETECTOR:
        if os.path.exists(cfg.ANIME_MODEL):
            anime = AnimeDetector(cfg.ANIME_MODEL, cfg.ANIME_DEVICE, cfg.ANIME_THREADS)
        else:
            print("note: no anime_person.onnx in models/ (run python -m screenblur get-anime-model) - "
                  "only the main person detector is used")
    scan_stage = None
    if cfg.SCAN_ENABLED:
        scan_stage = FaceStage(cfg.FACE_DEVICE, cfg.SCAN_THREADS, det_size=(cfg.SCAN_DET_SIZE, cfg.SCAN_DET_SIZE))
    return person_sess, face_stages, body, scan_stage, anime
