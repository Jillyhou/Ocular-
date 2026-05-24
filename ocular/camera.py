"""
Camera capture.

OpenCV-only implementation. An earlier project (CircadiaDerm) tried the
native AVFoundation path via PyObjC and hit intractable cross-version
framework-binding bugs; OpenCV's AVFoundation backend does the same job
in C++ and just hands us BGR numpy arrays. Manual white-balance/exposure
control on macOS is best-effort through OpenCV — the personalization
layer's artifact rejection compensates for the residual drift.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .config import CaptureConfig

log = logging.getLogger(__name__)


@dataclass
class Frame:
    bgr: np.ndarray
    timestamp: float


class Camera:
    """OpenCV camera capture with best-effort manual control on macOS."""

    def __init__(self, cfg: CaptureConfig) -> None:
        import cv2
        self.cv2 = cv2
        self.cfg = cfg

        self.cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            log.warning("AVFoundation backend hint failed, trying default")
            self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError(
                "Could not open camera 0. Check no other app is using the "
                "camera, and that the terminal/IDE has Camera permission in "
                "System Settings -> Privacy & Security."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)

        for prop, enabled in (
            (cv2.CAP_PROP_AUTO_EXPOSURE, cfg.lock_exposure),
            (cv2.CAP_PROP_AUTOFOCUS, cfg.lock_focus),
            (cv2.CAP_PROP_AUTO_WB, cfg.lock_white_balance),
        ):
            if enabled:
                try:
                    # 0.25 is the OpenCV "manual" magic value for exposure;
                    # 0 disables autofocus / auto-WB.
                    self.cap.set(prop, 0.25 if prop == cv2.CAP_PROP_AUTO_EXPOSURE else 0)
                except Exception:
                    pass

        # Warm up: discard the first few frames (often black / balancing).
        for _ in range(5):
            self.cap.read()

    def frames(self) -> Iterator[Frame]:
        target_dt = 1.0 / self.cfg.target_fps_ac
        last_emit = 0.0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.time()
            if (now - last_emit) >= target_dt:
                last_emit = now
                yield Frame(bgr=frame, timestamp=now)

    def close(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


def open_camera(cfg: CaptureConfig) -> Camera:
    return Camera(cfg)


@contextmanager
def camera_session(cfg: CaptureConfig):
    cam = open_camera(cfg)
    try:
        yield cam
    finally:
        cam.close()
