"""
Personalization core — the N-of-1 heart of ocular.

A `PersonalBaseline` learns one individual's normal value for one signal
and reports, at any moment, how far the current reading deviates from
that personal normal. It is entirely signal-agnostic: it consumes scalar
`(value, timestamp)` pairs and knows nothing about blinks or strain.

Design (lifted and generalised from CircadiaDerm's continuous-learning
baseline, which was covered by tests):

  1. No calibration phase. The first valid sample seeds the baseline.
  2. Warmup: for the first `warmup_seconds`, the EMA half-life is short
     so the baseline locks onto real values fast. `is_warming_up()`
     reports this; detection stays silent until warmup ends.
  3. After warmup, the half-life ramps geometrically to its long
     steady-state value, so the baseline tracks slow drift but treats
     acute deviations as signal, not noise.
  4. Artifact rejection: a >`artifact_jump_fraction` jump within ~1s
     freezes the baseline for `artifact_freeze_s` (lighting/pose jump).

The deviation is reported as a *signed fraction* of baseline, plus a
direction-aware "strain-ward" magnitude the detector can threshold.
"""
from __future__ import annotations

import logging
from typing import Optional

from ..config import PersonalizationConfig
from ..signals.base import DeviationDirection

log = logging.getLogger(__name__)


class PersonalBaseline:
    """Per-user, per-signal adaptive baseline with deviation reporting."""

    def __init__(
        self,
        cfg: PersonalizationConfig,
        deviation_direction: DeviationDirection,
        seed: Optional[float] = None,
        seed_time: Optional[float] = None,
    ) -> None:
        self.cfg = cfg
        self.direction = deviation_direction
        self._baseline: Optional[float] = seed
        self._first_sample_time: Optional[float] = seed_time
        self._last_ts: Optional[float] = None
        self._frozen_until: float = 0.0
        self._sample_count: int = 0

    # -- state inspection ------------------------------------------------- #
    @property
    def value(self) -> Optional[float]:
        """Current baseline estimate, or None if not yet seeded."""
        return self._baseline

    @property
    def is_seeded(self) -> bool:
        return self._baseline is not None

    def is_warming_up(self, now: float) -> bool:
        if self._first_sample_time is None:
            return True
        return (now - self._first_sample_time) < self.cfg.warmup_seconds

    def warmup_progress(self, now: float) -> float:
        """0.0 -> 1.0 fraction of the warmup window elapsed."""
        if self._first_sample_time is None:
            return 0.0
        elapsed = now - self._first_sample_time
        return min(1.0, elapsed / max(self.cfg.warmup_seconds, 1e-6))

    def is_frozen(self, now: float) -> bool:
        return now < self._frozen_until

    # -- update ----------------------------------------------------------- #
    def update(self, value: float, ts: float) -> Optional[float]:
        """Feed one sample. Returns the current baseline (or None)."""
        # Bootstrap on the first sample.
        if self._baseline is None:
            self._baseline = value
            self._first_sample_time = ts
            self._last_ts = ts
            self._sample_count = 1
            return self._baseline

        # Artifact detection — only when not already frozen.
        if (
            not self.is_frozen(ts)
            and self._last_ts is not None
            and abs(self._baseline) > 1e-9
            and abs(value - self._baseline) / abs(self._baseline)
                > self.cfg.artifact_jump_fraction
            and (ts - self._last_ts) < 1.5
        ):
            self._frozen_until = ts + self.cfg.artifact_freeze_s
            log.debug(
                "Artifact jump (baseline=%.3f value=%.3f) — freeze %.1fs",
                self._baseline, value, self.cfg.artifact_freeze_s,
            )

        # EMA update with time-varying half-life — skipped while frozen.
        if not self.is_frozen(ts):
            dt = max(0.0, ts - self._last_ts) if self._last_ts else 0.0
            half_life_s = self._current_half_life_s(ts)
            a = 0.5 ** (dt / max(half_life_s, 1e-6))
            self._baseline = self._baseline * a + value * (1.0 - a)

        self._last_ts = ts
        self._sample_count += 1
        return self._baseline

    # -- deviation reporting --------------------------------------------- #
    def signed_deviation(self, value: float) -> Optional[float]:
        """
        (value - baseline) / baseline. Positive = above baseline.
        None if not seeded.
        """
        if self._baseline is None or abs(self._baseline) < 1e-9:
            return None
        return (value - self._baseline) / self._baseline

    def strain_deviation(self, value: float) -> Optional[float]:
        """
        Direction-aware deviation magnitude: how far `value` has moved
        *toward strain*, as a positive fraction of baseline. Zero or
        negative means "not in the strain direction".

        For a DOWN signal (blink rate), strain = value below baseline,
        so strain_deviation = -signed_deviation. For an UP signal
        (squint), strain = value above baseline.
        """
        signed = self.signed_deviation(value)
        if signed is None:
            return None
        if self.direction is DeviationDirection.DOWN:
            return -signed
        return signed

    # -- internals -------------------------------------------------------- #
    def _current_half_life_s(self, now: float) -> float:
        """
        Geometrically interpolate the half-life from the short warmup
        value to the long steady-state value over the warmup window.
        """
        progress = self.warmup_progress(now)
        warmup_s = self.cfg.warmup_half_life_minutes * 60.0
        steady_s = self.cfg.steady_half_life_minutes * 60.0
        if warmup_s <= 0 or steady_s <= 0:
            return max(warmup_s, steady_s, 1.0)
        return warmup_s * ((steady_s / warmup_s) ** progress)
