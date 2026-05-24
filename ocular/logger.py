"""
CSV logging.

Two independent logs, both daily-rotating:

  - signals.csv : one row per processed frame — every signal's value,
    its personal baseline, its strain deviation, plus whether a
    detection fired. This is the stream the evaluation phase consumes.
  - labels.csv  : one row per self-report — timestamp + reported state.

The two are joined later, by timestamp, in the evaluation module. Keeping
them separate keeps each writer simple and append-only.
"""
from __future__ import annotations

import csv
import datetime as dt
import logging
from pathlib import Path
from typing import IO, Dict, List, Optional

from .config import LOG_DIR

log = logging.getLogger(__name__)


class _RotatingCsv:
    """Append-only CSV that rotates to a new file each calendar day."""

    def __init__(self, log_dir: Path, stem: str, fields: List[str]) -> None:
        self.log_dir = log_dir
        self.stem = stem
        self.fields = fields
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._fp: Optional[IO[str]] = None
        self._writer: Optional[csv.DictWriter] = None
        self._date: Optional[str] = None

    def _ensure(self, ts: float) -> None:
        date = dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        if date == self._date and self._fp is not None:
            return
        self.close()
        path = self.log_dir / f"{self.stem}-{date}.csv"
        new = not path.exists()
        self._fp = path.open("a", newline="")
        self._writer = csv.DictWriter(self._fp, fieldnames=self.fields)
        if new:
            self._writer.writeheader()
        self._date = date

    def write(self, row: Dict) -> None:
        ts = row.get("timestamp")
        if ts is None:
            return
        self._ensure(ts)
        assert self._writer is not None and self._fp is not None
        self._writer.writerow({k: row.get(k, "") for k in self.fields})
        self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.close()
            except Exception:
                pass
        self._fp = None
        self._writer = None
        self._date = None


# Column schema for the per-frame signal log. `signal_columns` are filled
# dynamically per registered signal (value/baseline/deviation triplet).
_SIGNAL_BASE_FIELDS = ["timestamp", "iso_time", "face_present", "warming_up"]
_LABEL_FIELDS = ["timestamp", "iso_time", "report"]


class SignalLogger:
    """Logs one row per frame across all signals."""

    def __init__(self, signal_names: List[str], log_dir: Path = LOG_DIR) -> None:
        self.signal_names = signal_names
        fields = list(_SIGNAL_BASE_FIELDS)
        for name in signal_names:
            fields += [f"{name}_value", f"{name}_baseline", f"{name}_strain_dev"]
        fields.append("detections")
        self._csv = _RotatingCsv(log_dir, "signals", fields)

    def write(self, row: Dict) -> None:
        ts = row.get("timestamp")
        if ts is not None:
            row = dict(row)
            row["iso_time"] = dt.datetime.fromtimestamp(ts).isoformat(
                timespec="seconds")
        self._csv.write(row)

    def close(self) -> None:
        self._csv.close()


class LabelLogger:
    """Logs one row per self-report label."""

    def __init__(self, log_dir: Path = LOG_DIR) -> None:
        self._csv = _RotatingCsv(log_dir, "labels", _LABEL_FIELDS)

    def write(self, timestamp: float, report: str) -> None:
        self._csv.write({
            "timestamp": timestamp,
            "iso_time": dt.datetime.fromtimestamp(timestamp).isoformat(
                timespec="seconds"),
            "report": report,
        })

    def close(self) -> None:
        self._csv.close()
