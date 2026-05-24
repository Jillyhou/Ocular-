"""
Detection layer.

Turns personalized deviations into discrete "you may want to rest"
events. Signal-agnostic: it asks each `PersonalBaseline` for the
direction-aware `strain_deviation` and fires when that stays above a
threshold long enough.

A detector fires when:
    strain_deviation >= deviation_threshold   (signal moved toward strain)
    held continuously for >= sustain_s
    and (now - last_fired) >= cooldown_s

Detection is suppressed while the baseline is warming up or frozen — the
caller checks `PersonalizationManager.is_warming_up`, and this layer
checks `is_frozen` per signal.

HONESTY NOTE: a fired event means "this ocular signal has stayed
deviated from your personal normal" — a *correlate* of possible strain.
It is not a measurement of eye strain and not a diagnosis.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from .config import DetectionConfig
from .personalization.manager import PersonalizationManager
from .signals.base import SignalSample

log = logging.getLogger(__name__)


@dataclass
class DetectionEvent:
    """A fired detection — one signal stayed strain-deviated."""
    signal_name: str
    timestamp: float
    strain_deviation: float   # how far toward strain, as fraction of baseline
    message: str


@dataclass
class _DetectorState:
    deviated_since: Optional[float] = None
    last_fired_at: float = 0.0


# Per-signal human-readable messages. New signals add an entry here.
_MESSAGES: Dict[str, str] = {
    "blink_rate": "Your blink rate has stayed low — a short look into the "
                  "distance may help your eyes.",
}
_DEFAULT_MESSAGE = "An ocular signal has stayed away from your normal — "\
                   "consider a brief eye rest."


class Detector:
    """
    Sustained-deviation detector across all registered signals.

    `deviation_threshold` is the fraction-of-baseline a signal must move
    toward strain to count as deviated. It is a single tunable; the
    *personalization* is what makes it meaningful (the baseline is the
    user's own normal), so one threshold works across people.
    """

    def __init__(
        self,
        cfg: DetectionConfig,
        deviation_threshold: float = 0.30,
    ) -> None:
        self.cfg = cfg
        self.deviation_threshold = deviation_threshold
        self._state: Dict[str, _DetectorState] = {}

    def evaluate(
        self,
        samples: List[SignalSample],
        manager: PersonalizationManager,
        now: Optional[float] = None,
    ) -> List[DetectionEvent]:
        """Evaluate all current signal samples; return any fired events."""
        now = now if now is not None else time.time()
        events: List[DetectionEvent] = []

        for sample in samples:
            st = self._state.setdefault(sample.name, _DetectorState())

            # Invalid sample (no face etc.) resets the sustain timer.
            if not sample.is_valid:
                st.deviated_since = None
                continue

            baseline = manager.baseline(sample.name)
            if baseline is None or not baseline.is_seeded:
                st.deviated_since = None
                continue

            # Suppress while the baseline is frozen (artifact window).
            if baseline.is_frozen(now):
                st.deviated_since = None
                continue

            strain_dev = baseline.strain_deviation(sample.value)
            deviated = (
                strain_dev is not None
                and strain_dev >= self.deviation_threshold
            )

            ev = self._tick(sample.name, deviated, strain_dev or 0.0, now, st)
            if ev:
                events.append(ev)

        return events

    def _tick(
        self,
        name: str,
        deviated: bool,
        strain_dev: float,
        now: float,
        st: _DetectorState,
    ) -> Optional[DetectionEvent]:
        if not deviated:
            st.deviated_since = None
            return None

        if st.deviated_since is None:
            st.deviated_since = now
            log.debug("Signal %s entered strain-deviated state", name)
            return None

        if (now - st.deviated_since) < self.cfg.sustain_s:
            return None
        if (now - st.last_fired_at) < self.cfg.cooldown_s:
            return None

        st.last_fired_at = now
        st.deviated_since = now  # avoid instant re-fire after cooldown
        return DetectionEvent(
            signal_name=name,
            timestamp=now,
            strain_deviation=strain_dev,
            message=_MESSAGES.get(name, _DEFAULT_MESSAGE),
        )
