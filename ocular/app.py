"""
ocular — main application.

Pipeline, single-threaded main loop (label input runs on its own daemon
thread inside the label provider):

  camera frame
    -> landmark extraction
    -> each Signal.update(landmarks)            [signals/]
    -> PersonalizationManager.update(sample)    [personalization/]
    -> Detector.evaluate(samples, manager)      [detection]
    -> notify + log
  label provider polled each tick               [labels/]

Detection is silent during warmup. Everything is logged to CSV for the
evaluation phase.

Run:
    python -m ocular.app
    python -m ocular.app --test     # short warmup + fast detection
    python -m ocular.app --quiet    # no per-tick status lines

HONESTY: ocular detects sustained deviations of ocular *correlates* from
your personal baseline. It does not measure eye strain directly and is
not a medical device.
"""
from __future__ import annotations

import argparse
import logging
import signal as signal_module
import sys
import time
from dataclasses import replace
from typing import List, Optional

from .camera import camera_session
from .config import CONFIG
from .detection import Detector
from .labels.terminal_prompt import TerminalPromptLabelProvider
from .logger import LabelLogger, SignalLogger
from .notifications import Notifier
from .personalization.manager import PersonalizationManager
from .power import PowerMonitor
from .signals.base import Signal
from .signals.blink_rate import BlinkRateSignal
from .signals.landmarks import LandmarkExtractor

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ANSI colours
# ---------------------------------------------------------------------------
class C:
    RESET = "\033[0m"; DIM = "\033[2m"; BOLD = "\033[1m"
    GREEN = "\033[32m"; YELLOW = "\033[33m"; RED = "\033[31m"
    CYAN = "\033[36m"; MAGENTA = "\033[35m"; GREY = "\033[90m"


STATUS_INTERVAL_S = 5.0


def _build_signals() -> List[Signal]:
    """
    The registered signal set. Blink rate today; blink completeness and
    squint slot in here later as additional Signal implementations.
    """
    return [BlinkRateSignal(CONFIG.signal)]


# ---------------------------------------------------------------------------
# Status line
# ---------------------------------------------------------------------------
def _format_status(
    now: float,
    samples: List,
    manager: PersonalizationManager,
    face_present: bool,
    warming_up: bool,
) -> str:
    ts = time.strftime("%H:%M:%S")
    if warming_up:
        word, colour = "learning", C.CYAN
    elif not face_present:
        word, colour = "no face", C.GREY
    else:
        word, colour = "watching", C.GREEN

    parts = [f"{C.DIM}{ts}{C.RESET}", f"{colour}{C.BOLD}{word:<9}{C.RESET}",
             f"face={'y' if face_present else 'n'}"]

    for s in samples:
        baseline = manager.baseline(s.name)
        val = f"{s.value:.1f}" if s.is_valid else "—"
        base = (f"{baseline.value:.1f}"
                if baseline and baseline.value is not None else "—")
        parts.append(f"{s.name}={val}(base {base})")

    if warming_up:
        parts.append(f"{C.CYAN}warmup {manager.warmup_progress(now)*100:.0f}%{C.RESET}")
    return "  ".join(parts)


def _format_detection(signal_name: str, message: str) -> str:
    ts = time.strftime("%H:%M:%S")
    return (f"{C.DIM}{ts}{C.RESET}  {C.BOLD}{C.MAGENTA}⚠  REST SUGGESTED "
            f"({signal_name}){C.RESET}  {C.MAGENTA}{message}{C.RESET}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run(quiet: bool = False) -> int:
    signals = _build_signals()
    signal_names = [s.name for s in signals]

    extractor_holder = {"value": None}  # set inside camera session
    manager = PersonalizationManager(CONFIG.personalization, signals)
    detector = Detector(CONFIG.detection)
    notifier = Notifier()
    power = PowerMonitor()
    signal_logger = SignalLogger(signal_names)
    label_logger = LabelLogger()
    label_provider = TerminalPromptLabelProvider(CONFIG.label)

    print(f"\n{C.BOLD}{C.CYAN}ocular{C.RESET} — personalized eye-strain detection")
    print(f"{C.DIM}measures ocular correlates of strain — not a medical device{C.RESET}")
    print(f"{C.DIM}press Ctrl-C to quit{C.RESET}\n")

    running = {"value": True}
    def _stop(*_): running["value"] = False
    signal_module.signal(signal_module.SIGINT, _stop)
    signal_module.signal(signal_module.SIGTERM, _stop)

    with camera_session(CONFIG.capture) as cam:
        extractor = LandmarkExtractor()
        extractor_holder["value"] = extractor

        last_status = 0.0
        warmup_done_announced = False
        frame_idx = 0

        for frame in cam.frames():
            if not running["value"]:
                break

            on_battery = power.on_battery()
            frame_idx += 1
            if on_battery and (frame_idx % 2 == 0):
                continue

            now = frame.timestamp
            landmarks = extractor.extract(frame.bgr, now)
            face_present = landmarks is not None

            # Run every signal, feed personalization.
            samples = []
            for s in signals:
                sample = s.update(landmarks, now)
                samples.append(sample)
                manager.update(sample)

            warming_up = manager.is_warming_up(now)
            if not warming_up and not warmup_done_announced:
                warmup_done_announced = True
                print(f"{C.GREEN}{C.BOLD}✓ baselines ready — "
                      f"detection now active.{C.RESET}")

            # Detection (silent during warmup).
            detections = []
            if not warming_up:
                detections = detector.evaluate(samples, manager, now)
                for ev in detections:
                    notifier.notify("ocular — rest suggested", ev.message)
                    if not quiet:
                        print(_format_detection(ev.signal_name, ev.message))

            # Self-report label.
            label = label_provider.poll(now)
            if label is not None:
                label_logger.write(label.timestamp, label.report.value)

            # Persist personalization state periodically.
            manager.maybe_persist(now)

            # Log this frame.
            row = {
                "timestamp": now,
                "face_present": face_present,
                "warming_up": warming_up,
                "detections": "|".join(d.signal_name for d in detections),
            }
            for s in samples:
                baseline = manager.baseline(s.name)
                row[f"{s.name}_value"] = s.value if s.is_valid else ""
                row[f"{s.name}_baseline"] = (
                    baseline.value if baseline and baseline.value is not None else "")
                strain_dev = (
                    baseline.strain_deviation(s.value)
                    if baseline and s.is_valid else None)
                row[f"{s.name}_strain_dev"] = (
                    strain_dev if strain_dev is not None else "")
            signal_logger.write(row)

            # Status line.
            if not quiet and (now - last_status) >= STATUS_INTERVAL_S:
                print(_format_status(now, samples, manager, face_present, warming_up))
                last_status = now

        extractor.close()

    # Clean shutdown.
    manager.persist_now()
    signal_logger.close()
    label_logger.close()
    label_provider.close()
    print(f"\n{C.DIM}shutting down…{C.RESET}")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="ocular — personalized eye-strain detection")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-tick status lines.")
    parser.add_argument("--test", action="store_true",
                        help="Short warmup + fast detection for verification.")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.test:
        CONFIG.personalization = replace(
            CONFIG.personalization,
            warmup_seconds=30.0,
            warmup_half_life_minutes=0.5,
        )
        CONFIG.detection = replace(
            CONFIG.detection, sustain_s=10.0, cooldown_s=30.0)
        CONFIG.label = replace(CONFIG.label, prompt_interval_s=60.0)
        print(f"{C.YELLOW}{C.BOLD}[TEST MODE]{C.RESET} "
              f"30s warmup, 10s sustain, 60s label prompts")

    try:
        return run(quiet=args.quiet)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
