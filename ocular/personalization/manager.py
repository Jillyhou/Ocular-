"""
Personalization manager.

Owns one `PersonalBaseline` per registered signal, routes incoming
`SignalSample`s to the right baseline, and persists/restores state so a
restart within `state_max_age_s` skips the warmup period.

This is the object the rest of the app talks to. It stays signal-
agnostic: you register signals by handing it `Signal` instances, and it
reads `name` and `deviation_direction` off them.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional

from ..config import STATE_PATH, PersonalizationConfig
from ..signals.base import Signal, SignalSample
from .baseline import PersonalBaseline

log = logging.getLogger(__name__)


@dataclass
class PersonalState:
    """Serialisable snapshot of all baselines, persisted across runs."""
    baselines: Dict[str, float] = field(default_factory=dict)
    saved_at: float = 0.0

    def is_recent(self, max_age_s: float) -> bool:
        return self.saved_at > 0 and (time.time() - self.saved_at) < max_age_s

    def save(self, path: Path = STATE_PATH) -> None:
        path.write_text(json.dumps(
            {"baselines": self.baselines, "saved_at": self.saved_at},
            indent=2,
        ))

    @classmethod
    def load(cls, path: Path = STATE_PATH) -> "PersonalState":
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text())
            return cls(
                baselines=dict(data.get("baselines", {})),
                saved_at=float(data.get("saved_at", 0.0)),
            )
        except Exception as e:
            log.warning("Could not load personal state (%s); starting fresh", e)
            return cls()


class PersonalizationManager:
    """One adaptive baseline per signal, with persistence."""

    def __init__(
        self,
        cfg: PersonalizationConfig,
        signals: Iterable[Signal],
        state_path: Path = STATE_PATH,
    ) -> None:
        self.cfg = cfg
        self._state_path = state_path
        self._signals = {s.name: s for s in signals}

        # Restore prior state if fresh enough — lets a restart skip warmup.
        state = PersonalState.load(state_path)
        restored = state.is_recent(cfg.state_max_age_s)
        seed_time = time.time() if restored else None
        if restored:
            log.info("Restored personal baselines from previous run")
        else:
            log.info("No recent state — warmup will run")

        self._baselines: Dict[str, PersonalBaseline] = {}
        for name, sig in self._signals.items():
            self._baselines[name] = PersonalBaseline(
                cfg,
                deviation_direction=sig.deviation_direction,
                seed=state.baselines.get(name) if restored else None,
                seed_time=seed_time,
            )

        self._last_save = time.time()

    # -- access ----------------------------------------------------------- #
    def baseline(self, signal_name: str) -> Optional[PersonalBaseline]:
        return self._baselines.get(signal_name)

    def is_warming_up(self, now: float) -> bool:
        """True while ANY baseline is still warming up."""
        return any(b.is_warming_up(now) for b in self._baselines.values())

    def warmup_progress(self, now: float) -> float:
        """Overall warmup progress = the least-warmed-up signal's progress."""
        if not self._baselines:
            return 1.0
        return min(b.warmup_progress(now) for b in self._baselines.values())

    # -- update ----------------------------------------------------------- #
    def update(self, sample: SignalSample) -> None:
        """Route one signal sample into its baseline."""
        if not sample.is_valid:
            return
        baseline = self._baselines.get(sample.name)
        if baseline is None:
            log.debug("No baseline registered for signal %s", sample.name)
            return
        baseline.update(sample.value, sample.timestamp)

    def maybe_persist(self, now: float) -> None:
        """Persist state every `state_save_interval_s`."""
        if (now - self._last_save) < self.cfg.state_save_interval_s:
            return
        self._save(now)
        self._last_save = now

    def persist_now(self, now: Optional[float] = None) -> None:
        """Force a state save (e.g. on shutdown)."""
        self._save(now if now is not None else time.time())

    def _save(self, now: float) -> None:
        baselines = {
            name: b.value
            for name, b in self._baselines.items()
            if b.value is not None
        }
        if baselines:
            PersonalState(baselines=baselines, saved_at=now).save(self._state_path)
