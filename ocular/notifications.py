"""
macOS notifications.

Uses `osascript` to post native banner notifications — no dependencies,
works regardless of Python/venv layout. (An earlier project tried richer
notification libraries and menu-bar frameworks; both were fragile under
uv-managed venvs. osascript is boring and reliable.)

Note: if macOS Do Not Disturb / a Focus mode is active, banners are
silently suppressed by the OS — that is expected behaviour, not a bug.
"""
from __future__ import annotations

import logging
import subprocess
import time
from typing import Optional

log = logging.getLogger(__name__)


class Notifier:
    """Posts native macOS banner notifications, with snooze support."""

    def __init__(self, app_name: str = "ocular") -> None:
        self.app_name = app_name
        self._snoozed_until: float = 0.0

    def snooze(self, seconds: float) -> None:
        self._snoozed_until = time.time() + seconds
        log.info("Notifications snoozed for %.0fs", seconds)

    def is_snoozed(self) -> bool:
        return time.time() < self._snoozed_until

    def notify(self, title: str, message: str,
               subtitle: Optional[str] = None) -> None:
        if self.is_snoozed():
            log.debug("Notification suppressed (snoozed)")
            return

        def esc(s: str) -> str:
            return s.replace('"', '\\"')

        script = f'display notification "{esc(message)}" with title "{esc(title)}"'
        if subtitle:
            script += f' subtitle "{esc(subtitle)}"'

        try:
            subprocess.run(
                ["osascript", "-e", script],
                check=False, capture_output=True, timeout=2.0,
            )
        except Exception as e:
            log.warning("osascript notification failed: %s", e)
