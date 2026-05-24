"""
Power source detection.

Shells out to `pmset -g batt` and caches the result briefly — power
state does not change every frame. Used to drop the capture frame rate
when on battery.
"""
from __future__ import annotations

import logging
import subprocess
import time

log = logging.getLogger(__name__)


class PowerMonitor:
    def __init__(self, cache_s: float = 5.0) -> None:
        self._cache_s = cache_s
        self._last_check: float = 0.0
        self._on_battery: bool = False

    def on_battery(self) -> bool:
        now = time.time()
        if (now - self._last_check) > self._cache_s:
            self._on_battery = self._query()
            self._last_check = now
        return self._on_battery

    @staticmethod
    def _query() -> bool:
        try:
            out = subprocess.run(
                ["pmset", "-g", "batt"],
                capture_output=True, text=True, timeout=1.0,
            ).stdout
            return "Battery Power" in out
        except Exception as e:
            log.debug("pmset query failed: %s", e)
            return False
