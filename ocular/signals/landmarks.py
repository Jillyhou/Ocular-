"""
Face landmark extraction.

Wraps the MediaPipe Tasks API `FaceLandmarker`. This module's single job
is: frame in, landmark array out. It knows nothing about blinks, strain,
or signals — that separation is deliberate, so every Signal consumes the
same landmark array independently.

The model file (~3 MB) is auto-downloaded on first use and cached.

Lifted from the proven CircadiaDerm implementation; the Tasks API was
chosen because Google deprecated the legacy `mp.solutions` API.
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import MODEL_PATH, MODEL_URL

log = logging.getLogger(__name__)


def _ensure_model() -> Path:
    """Download the FaceLandmarker model on first use; cache thereafter."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000:
        return MODEL_PATH
    log.info("Downloading FaceLandmarker model (~3 MB)…")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(MODEL_PATH)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    log.info("Model cached at %s", MODEL_PATH)
    return MODEL_PATH


class LandmarkExtractor:
    """
    Frame -> face landmark array.

    `extract(frame_bgr, timestamp)` returns an (478, 2) array of pixel
    coordinates, or None if no face was detected.
    """

    def __init__(self) -> None:
        self._landmarker = self._build()

    @staticmethod
    def _build():
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = _ensure_model()
        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def extract(
        self, frame_bgr: np.ndarray, timestamp: float
    ) -> Optional[np.ndarray]:
        """Return (N, 2) pixel-coordinate landmarks, or None if no face."""
        import mediapipe as mp

        h, w, _ = frame_bgr.shape
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        ts_ms = int(timestamp * 1000)
        try:
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as e:
            log.debug("FaceLandmarker error: %s", e)
            return None

        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        return np.array([(lm.x * w, lm.y * h) for lm in lms], dtype=np.float32)

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
