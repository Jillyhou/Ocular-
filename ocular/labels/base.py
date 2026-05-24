"""
Label provider interface.

Labels are the ground truth that makes evaluation possible: occasional
moments where the user reports how their eyes actually feel. The
detection system runs fine without labels (unsupervised) — labels are
what let you *prove* whether detections were correct.

A `LabelProvider` is polled once per loop iteration. Almost always it
returns None (no label this tick). Occasionally it returns a `Label`.
The implementation decides *when* and *how* to ask; the rest of the app
just records whatever comes back.

This file defines the interface and the `Label` type. The concrete
terminal implementation lives in `terminal_prompt.py`.
"""
from __future__ import annotations

import abc
import enum
from dataclasses import dataclass
from typing import Optional


class StrainReport(enum.Enum):
    """The user's self-reported eye state."""
    FINE = "fine"
    TIRED = "tired"
    STRAINED = "strained"

    @property
    def ordinal(self) -> int:
        """Ordered severity, useful for evaluation/correlation."""
        return {"fine": 0, "tired": 1, "strained": 2}[self.value]


@dataclass
class Label:
    """One self-report at one instant."""
    timestamp: float
    report: StrainReport


class LabelProvider(abc.ABC):
    """
    Abstract source of self-report labels.

    `poll(now)` is called every loop iteration and must be non-blocking
    or near-instant. It returns a `Label` only on the rare ticks when
    the user has just answered a prompt; otherwise None.
    """

    @abc.abstractmethod
    def poll(self, now: float) -> Optional[Label]:
        raise NotImplementedError

    def close(self) -> None:
        """Release any resources (threads, prompts). Default no-op."""
        return None
