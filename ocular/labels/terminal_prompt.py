"""
Terminal-prompt label provider.

Periodically (every `prompt_interval_s`) offers a one-key self-report:

    eyes? [f]ine  [t]ired  [s]trained   (enter to skip)

The challenge: the main loop must never block waiting for input — the
camera pipeline has to keep running. So input is read on a background
daemon thread that pushes answers into a queue. `poll()` just drains the
queue, which is instant.

Behaviour:
  - Every `prompt_interval_s`, a prompt line is printed.
  - The user has `prompt_timeout_s` to answer; after that the prompt is
    considered skipped (no label) and we wait for the next interval.
  - Answering is optional. Skips are fine and expected. The detector
    never depends on labels.
  - `f`/`t`/`s` (any case) map to FINE/TIRED/STRAINED. Anything else,
    or empty input, is a skip.
"""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from typing import Optional

from ..config import LabelConfig
from .base import Label, LabelProvider, StrainReport

log = logging.getLogger(__name__)

_KEY_MAP = {
    "f": StrainReport.FINE,
    "t": StrainReport.TIRED,
    "s": StrainReport.STRAINED,
}


class TerminalPromptLabelProvider(LabelProvider):
    """Non-blocking periodic terminal self-report."""

    def __init__(self, cfg: LabelConfig) -> None:
        self.cfg = cfg
        self._answers: "queue.Queue[str]" = queue.Queue()
        self._stop = threading.Event()
        self._prompt_active = False
        self._prompt_shown_at: float = 0.0
        # First prompt one interval from startup, not immediately.
        self._next_prompt_at: float = time.time() + cfg.prompt_interval_s

        self._reader = threading.Thread(
            target=self._read_loop, name="ocular-label-input", daemon=True,
        )
        self._reader.start()

    # -- background input thread ----------------------------------------- #
    def _read_loop(self) -> None:
        """Blocking stdin reads, isolated on this daemon thread."""
        while not self._stop.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if line == "":  # EOF
                break
            self._answers.put(line.strip())

    # -- polled from main loop ------------------------------------------- #
    def poll(self, now: float) -> Optional[Label]:
        # Time to show a new prompt?
        if not self._prompt_active and now >= self._next_prompt_at:
            self._show_prompt()

        # Prompt timed out unanswered?
        if (
            self._prompt_active
            and (now - self._prompt_shown_at) > self.cfg.prompt_timeout_s
        ):
            self._prompt_active = False
            self._next_prompt_at = now + self.cfg.prompt_interval_s
            print("  (no answer — skipped)")

        # Any answer waiting?
        try:
            raw = self._answers.get_nowait()
        except queue.Empty:
            return None

        # An answer only counts if a prompt is currently active.
        if not self._prompt_active:
            return None

        self._prompt_active = False
        self._next_prompt_at = now + self.cfg.prompt_interval_s

        report = _KEY_MAP.get(raw.lower()[:1]) if raw else None
        if report is None:
            print("  (skipped)")
            return None

        print(f"  recorded: {report.value}")
        return Label(timestamp=now, report=report)

    def _show_prompt(self) -> None:
        self._prompt_active = True
        self._prompt_shown_at = time.time()
        print(
            "\n  eyes?  [f]ine  [t]ired  [s]trained   "
            "(enter to skip)"
        )

    def close(self) -> None:
        self._stop.set()
