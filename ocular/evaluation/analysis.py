"""
Evaluation scaffold.

This module will eventually answer the question the whole project is
built around: *does personalized detection agree with the user's own
reported eye strain, and does it beat a fixed-interval (20-20-20)
baseline?*

That analysis needs accumulated paired data — detections on one side,
self-report labels on the other — over many sessions. So this is
deliberately a **scaffold**: the data structures and the interface are
defined now, the statistical analysis is filled in once real logged
data exists (next phase of work).

What is defined here:
  - `EvaluationRecord`: the joined unit of (detection-or-not, label).
  - `EvaluationDataset`: a collection of records loaded from the logs.
  - `Evaluator`: the interface; `summarise()` is intentionally a stub.

What is NOT done here yet (next phase):
  - Loading and time-aligning signals.csv with labels.csv.
  - Agreement metrics (precision/recall of detections vs. STRAINED
    reports, lead time, etc.).
  - The fixed-interval baseline comparison.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from ..labels.base import StrainReport

log = logging.getLogger(__name__)


@dataclass
class EvaluationRecord:
    """
    One time-aligned unit of evidence: was there a detection near this
    moment, and what did the user report?
    """
    timestamp: float
    detection_fired: bool
    reported: Optional[StrainReport]   # None if no label near this time

    @property
    def has_label(self) -> bool:
        return self.reported is not None


@dataclass
class EvaluationDataset:
    """A collection of evaluation records, ready for analysis."""
    records: List[EvaluationRecord] = field(default_factory=list)

    @property
    def labelled_records(self) -> List[EvaluationRecord]:
        return [r for r in self.records if r.has_label]

    def __len__(self) -> int:
        return len(self.records)


@dataclass
class EvaluationSummary:
    """Headline results. Fields fleshed out in the analysis phase."""
    n_records: int = 0
    n_labelled: int = 0
    notes: str = "analysis not yet implemented — scaffold only"


class Evaluator:
    """
    Compares personalized detections against self-report ground truth.

    SCAFFOLD: the interface is fixed; `summarise` is a stub that the
    analysis phase will implement once logged data is available.
    """

    def __init__(self, dataset: EvaluationDataset) -> None:
        self.dataset = dataset

    def summarise(self) -> EvaluationSummary:
        """
        Stub. Returns dataset sizes only.

        Planned implementation: precision/recall of detections against
        STRAINED/TIRED reports, detection lead time relative to reports,
        and a comparison against a fixed 20-minute-interval baseline.
        """
        return EvaluationSummary(
            n_records=len(self.dataset),
            n_labelled=len(self.dataset.labelled_records),
        )
