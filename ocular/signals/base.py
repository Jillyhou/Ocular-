"""
The Signal interface — the core abstraction of ocular.

Everything downstream (personalization, detection, evaluation) is written
against this interface, never against a specific signal. That is what
makes the architecture signal-agnostic: blink rate today, blink
completeness and squint tomorrow, all plug in the same way.

A Signal is a named, time-stamped scalar stream extracted from face
landmarks. Each Signal declares:

  - `name`: stable identifier, used as a dict key and CSV column.
  - `deviation_direction`: whether *strain* corresponds to this signal
    going UP or DOWN relative to the personal baseline. Blink rate goes
    DOWN under strain; squint intensity goes UP. The detection layer
    needs this to know which way a deviation is "bad".
  - `update(landmarks, timestamp) -> SignalSample`: consume one frame's
    landmarks, return the current value (or None if not measurable this
    frame, e.g. no face).

Signals may be *stateful* (a blink rate needs a sliding window of recent
blinks), so `update` is a method on an instance, not a pure function.
"""
from __future__ import annotations

import abc
import enum
from dataclasses import dataclass
from typing import Optional

import numpy as np


class DeviationDirection(enum.Enum):
    """Which way a signal moves, relative to baseline, when strain rises."""
    UP = "up"      # strain pushes the signal above baseline (e.g. squint)
    DOWN = "down"  # strain pushes the signal below baseline (e.g. blink rate)


@dataclass
class SignalSample:
    """One signal reading at one instant."""
    name: str
    timestamp: float
    value: Optional[float]   # None == not measurable this frame (e.g. no face)

    @property
    def is_valid(self) -> bool:
        return self.value is not None


class Signal(abc.ABC):
    """
    Abstract base for every ocular signal.

    Subclasses implement `_extract`. They get `name` and
    `deviation_direction` for free via the constructor, and `update`
    wraps `_extract` into a `SignalSample`.
    """

    def __init__(self, name: str, deviation_direction: DeviationDirection) -> None:
        self._name = name
        self._deviation_direction = deviation_direction

    # -- declared metadata ------------------------------------------------ #
    @property
    def name(self) -> str:
        return self._name

    @property
    def deviation_direction(self) -> DeviationDirection:
        return self._deviation_direction

    # -- per-frame update ------------------------------------------------- #
    def update(self, landmarks: Optional[np.ndarray], timestamp: float) -> SignalSample:
        """
        Consume one frame.

        `landmarks` is an (N, 2) array of pixel coordinates from the face
        mesh, or None if no face was detected this frame. Returns a
        SignalSample; value is None when the signal can't be measured.
        """
        value = self._extract(landmarks, timestamp)
        return SignalSample(name=self._name, timestamp=timestamp, value=value)

    @abc.abstractmethod
    def _extract(
        self, landmarks: Optional[np.ndarray], timestamp: float
    ) -> Optional[float]:
        """
        Compute this signal's scalar value for the current frame.

        Return None if the signal cannot be measured (no face, occlusion,
        not enough history yet, etc.). Subclasses own any internal state.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """
        Clear internal state. Default is a no-op; stateful signals
        (sliding windows, counters) override this. Called e.g. when the
        user has been away long enough that old state is meaningless.
        """
        return None
