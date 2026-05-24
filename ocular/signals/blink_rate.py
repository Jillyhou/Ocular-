"""
Blink rate signal.

The one fully-implemented signal in this scaffold. Blink completeness and
squint will be added later as additional `Signal` implementations — this
file is the worked example of how a signal plugs into the architecture.

Method:
  - Per frame, compute Eye Aspect Ratio (EAR) from the six canonical
    eye landmarks of each eye, average the two eyes.
  - A run of >= `ear_min_blink_frames` consecutive frames below
    `ear_blink_threshold` counts as one blink (debounce).
  - Blink *rate* is the count of blinks within a sliding time window,
    scaled to blinks-per-minute.

Strain direction: DOWN. Concentrated screen work suppresses blink rate;
a sustained drop below the personal baseline is the strain correlate.

The EAR math and blink debounce are lifted unchanged from the validated
CircadiaDerm implementation (covered by the test suite).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..config import SignalConfig
from .base import DeviationDirection, Signal


def eye_aspect_ratio(landmarks: np.ndarray, idx: Tuple[int, ...]) -> float:
    """
    Standard 6-point EAR:
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Returns 0.0 if the eye is degenerate (zero horizontal extent).
    """
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in idx)
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / horizontal)


class BlinkRateSignal(Signal):
    """Blinks per minute over a sliding window."""

    NAME = "blink_rate"

    def __init__(self, cfg: SignalConfig) -> None:
        super().__init__(self.NAME, DeviationDirection.DOWN)
        self.cfg = cfg
        self._below_run = 0            # consecutive sub-threshold frames
        self._blink_times: List[float] = []  # timestamps of counted blinks

    def reset(self) -> None:
        self._below_run = 0
        self._blink_times.clear()

    def _extract(
        self, landmarks: Optional[np.ndarray], timestamp: float
    ) -> Optional[float]:
        if landmarks is None:
            # No face: don't advance blink state, just report "no value".
            return None

        ear = self._mean_ear(landmarks)

        # Debounced blink detection.
        if ear < self.cfg.ear_blink_threshold:
            self._below_run += 1
        else:
            if self._below_run >= self.cfg.ear_min_blink_frames:
                self._blink_times.append(timestamp)
            self._below_run = 0

        # Trim sliding window.
        cutoff = timestamp - self.cfg.blink_rate_window_s
        self._blink_times = [t for t in self._blink_times if t >= cutoff]

        # Scale count to blinks/minute.
        return len(self._blink_times) * (60.0 / self.cfg.blink_rate_window_s)

    def _mean_ear(self, landmarks: np.ndarray) -> float:
        left = eye_aspect_ratio(landmarks, self.cfg.left_eye_landmarks)
        right = eye_aspect_ratio(landmarks, self.cfg.right_eye_landmarks)
        return (left + right) / 2.0
