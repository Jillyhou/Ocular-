"""
ocular — unit tests for the pure-logic layers.

Covered: EAR math, BlinkRateSignal, PersonalBaseline (seeding, warmup,
half-life ramp, artifact freeze, deviation reporting), Personalization
manager + state persistence, Detector (sustain + cooldown + direction),
StrainReport ordering.

Camera, MediaPipe, and the terminal label thread need a real machine —
not covered here.

Run:  python -m unittest tests.test_logic
"""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from ocular.config import (
    DetectionConfig,
    LabelConfig,
    PersonalizationConfig,
    SignalConfig,
)
from ocular.detection import Detector
from ocular.labels.base import StrainReport
from ocular.personalization.baseline import PersonalBaseline
from ocular.personalization.manager import PersonalState, PersonalizationManager
from ocular.signals.base import DeviationDirection, SignalSample
from ocular.signals.blink_rate import BlinkRateSignal, eye_aspect_ratio


# ---------------------------------------------------------------------------
class TestEAR(unittest.TestCase):
    def test_open_eye_higher_than_closed(self):
        open_eye = np.array([
            [0.0, 0.0], [1.0, -0.4], [2.0, -0.4],
            [3.0, 0.0], [2.0, 0.4], [1.0, 0.4],
        ], dtype=np.float32)
        closed = open_eye.copy()
        closed[[1, 2], 1] = -0.05
        closed[[4, 5], 1] = 0.05
        idx = (0, 1, 2, 3, 4, 5)
        self.assertGreater(
            eye_aspect_ratio(open_eye, idx), eye_aspect_ratio(closed, idx))

    def test_degenerate_eye_safe(self):
        pts = np.zeros((6, 2), dtype=np.float32)
        self.assertEqual(eye_aspect_ratio(pts, (0, 1, 2, 3, 4, 5)), 0.0)


# ---------------------------------------------------------------------------
class TestBlinkRateSignal(unittest.TestCase):
    def _landmarks_with_ear(self, target_ear: float) -> np.ndarray:
        """
        Build a 478-landmark array where both eyes have approximately
        `target_ear`. Only the eye indices matter; rest can be zero.
        """
        cfg = SignalConfig()
        pts = np.zeros((478, 2), dtype=np.float32)
        # Horizontal extent 2.0 -> EAR = vertical_sum / 4.0.
        # Set vertical so EAR matches: vertical_sum = target_ear * 4.0.
        v = target_ear * 4.0 / 2.0  # split across the two vertical pairs
        for idx in (cfg.left_eye_landmarks, cfg.right_eye_landmarks):
            p1, p2, p3, p4, p5, p6 = idx
            pts[p1] = [0.0, 0.0]
            pts[p4] = [2.0, 0.0]
            pts[p2] = [0.7, -v / 2]
            pts[p6] = [0.7, v / 2]
            pts[p3] = [1.3, -v / 2]
            pts[p5] = [1.3, v / 2]
        return pts

    def test_signal_metadata(self):
        sig = BlinkRateSignal(SignalConfig())
        self.assertEqual(sig.name, "blink_rate")
        self.assertIs(sig.deviation_direction, DeviationDirection.DOWN)

    def test_no_face_returns_none(self):
        sig = BlinkRateSignal(SignalConfig())
        sample = sig.update(None, 0.0)
        self.assertIsInstance(sample, SignalSample)
        self.assertFalse(sample.is_valid)

    def test_blinks_counted_and_rate_scaled(self):
        cfg = SignalConfig(ear_blink_threshold=0.21, ear_min_blink_frames=2,
                           blink_rate_window_s=60.0)
        sig = BlinkRateSignal(cfg)
        open_lm = self._landmarks_with_ear(0.30)
        closed_lm = self._landmarks_with_ear(0.10)
        t = 0.0
        # Three blinks: each = open, 2x closed, open.
        for _ in range(3):
            for lm in (open_lm, closed_lm, closed_lm, open_lm):
                t += 0.05
                sample = sig.update(lm, t)
        # 3 blinks in a 60s window -> 3 * (60/60) = 3.0 / min.
        self.assertAlmostEqual(sample.value, 3.0, places=5)

    def test_single_frame_dip_not_a_blink(self):
        cfg = SignalConfig(ear_blink_threshold=0.21, ear_min_blink_frames=2)
        sig = BlinkRateSignal(cfg)
        open_lm = self._landmarks_with_ear(0.30)
        closed_lm = self._landmarks_with_ear(0.10)
        t = 0.0
        for lm in (open_lm, closed_lm, open_lm, open_lm):
            t += 0.05
            sample = sig.update(lm, t)
        self.assertEqual(sample.value, 0.0)


# ---------------------------------------------------------------------------
class TestPersonalBaseline(unittest.TestCase):
    def setUp(self):
        self.cfg = PersonalizationConfig(
            warmup_seconds=2.0,
            warmup_half_life_minutes=0.02,
            steady_half_life_minutes=0.05,
            artifact_jump_fraction=0.25,
            artifact_freeze_s=2.0,
        )

    def test_first_sample_seeds(self):
        b = PersonalBaseline(self.cfg, DeviationDirection.DOWN)
        self.assertFalse(b.is_seeded)
        b.update(15.0, 0.0)
        self.assertTrue(b.is_seeded)
        self.assertEqual(b.value, 15.0)

    def test_warmup_window(self):
        b = PersonalBaseline(self.cfg, DeviationDirection.DOWN)
        b.update(1.0, 0.0)
        self.assertTrue(b.is_warming_up(1.5))
        self.assertFalse(b.is_warming_up(2.5))

    def test_drifts_toward_input(self):
        b = PersonalBaseline(self.cfg, DeviationDirection.DOWN)
        t = 0.0
        for _ in range(200):
            t += 0.1
            b.update(2.0, t)
        self.assertAlmostEqual(b.value, 2.0, places=2)

    def test_artifact_jump_freezes(self):
        b = PersonalBaseline(self.cfg, DeviationDirection.DOWN)
        t = 0.0
        for _ in range(30):
            t += 0.1
            b.update(1.0, t)
        t += 0.1
        b.update(1.5, t)  # 50% jump > 25% threshold
        self.assertTrue(b.is_frozen(t))
        before = b.value
        for _ in range(5):
            t += 0.1
            b.update(1.5, t)
        self.assertAlmostEqual(b.value, before, places=2)

    def test_strain_deviation_down_signal(self):
        # DOWN signal: value below baseline => positive strain deviation.
        b = PersonalBaseline(self.cfg, DeviationDirection.DOWN,
                             seed=10.0, seed_time=0.0)
        # value 7.0, baseline 10.0 -> signed -0.3 -> strain +0.3.
        self.assertAlmostEqual(b.strain_deviation(7.0), 0.30, places=5)
        # value above baseline -> negative strain (not strain-ward).
        self.assertLess(b.strain_deviation(12.0), 0.0)

    def test_strain_deviation_up_signal(self):
        # UP signal: value above baseline => positive strain deviation.
        b = PersonalBaseline(self.cfg, DeviationDirection.UP,
                             seed=10.0, seed_time=0.0)
        self.assertAlmostEqual(b.strain_deviation(13.0), 0.30, places=5)
        self.assertLess(b.strain_deviation(8.0), 0.0)


# ---------------------------------------------------------------------------
class TestPersonalizationManager(unittest.TestCase):
    def test_routes_samples_to_baselines(self):
        sig = BlinkRateSignal(SignalConfig())
        cfg = PersonalizationConfig(warmup_seconds=0.0)
        with tempfile.TemporaryDirectory() as d:
            mgr = PersonalizationManager(cfg, [sig], state_path=Path(d) / "s.json")
            mgr.update(SignalSample("blink_rate", 0.0, 15.0))
            self.assertEqual(mgr.baseline("blink_rate").value, 15.0)

    def test_invalid_sample_ignored(self):
        sig = BlinkRateSignal(SignalConfig())
        cfg = PersonalizationConfig(warmup_seconds=0.0)
        with tempfile.TemporaryDirectory() as d:
            mgr = PersonalizationManager(cfg, [sig], state_path=Path(d) / "s.json")
            mgr.update(SignalSample("blink_rate", 0.0, None))
            self.assertIsNone(mgr.baseline("blink_rate").value)

    def test_state_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.json"
            PersonalState(baselines={"blink_rate": 14.2},
                          saved_at=time.time()).save(path)
            loaded = PersonalState.load(path)
            self.assertAlmostEqual(loaded.baselines["blink_rate"], 14.2)
            self.assertTrue(loaded.is_recent(86400.0))

    def test_stale_state_not_recent(self):
        s = PersonalState(baselines={"x": 1.0}, saved_at=time.time() - 90000)
        self.assertFalse(s.is_recent(86400.0))


# ---------------------------------------------------------------------------
class TestDetector(unittest.TestCase):
    def setUp(self):
        self.cfg = DetectionConfig(sustain_s=2.0, cooldown_s=5.0)

    def _manager_with_seeded_blink(self, baseline_value=15.0):
        sig = BlinkRateSignal(SignalConfig())
        pcfg = PersonalizationConfig(
            warmup_seconds=0.0, artifact_jump_fraction=0.99)
        # Isolated temp state path so no stale machine state leaks in.
        self._tmpdir = tempfile.TemporaryDirectory()
        mgr = PersonalizationManager(
            pcfg, [sig], state_path=Path(self._tmpdir.name) / "s.json")
        mgr.baseline("blink_rate").update(baseline_value, 0.0)
        return mgr

    def tearDown(self):
        if hasattr(self, "_tmpdir"):
            self._tmpdir.cleanup()

    def test_fires_after_sustained_deviation(self):
        det = Detector(self.cfg, deviation_threshold=0.30)
        mgr = self._manager_with_seeded_blink(15.0)
        # Blink rate 9.0 vs baseline 15.0 -> DOWN signal strain dev = 0.40.
        t = 100.0
        s = SignalSample("blink_rate", t, 9.0)
        self.assertEqual(det.evaluate([s], mgr, t), [])  # starts timer
        t += 3.0
        s = SignalSample("blink_rate", t, 9.0)
        events = det.evaluate([s], mgr, t)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].signal_name, "blink_rate")

    def test_cooldown_blocks_refire(self):
        det = Detector(self.cfg, deviation_threshold=0.30)
        mgr = self._manager_with_seeded_blink(15.0)
        t = 100.0
        det.evaluate([SignalSample("blink_rate", t, 9.0)], mgr, t)
        t += 3.0
        det.evaluate([SignalSample("blink_rate", t, 9.0)], mgr, t)  # fires
        t += 0.5
        events = det.evaluate([SignalSample("blink_rate", t, 9.0)], mgr, t)
        self.assertEqual(events, [])  # within cooldown

    def test_no_fire_when_within_normal(self):
        det = Detector(self.cfg, deviation_threshold=0.30)
        mgr = self._manager_with_seeded_blink(15.0)
        t = 100.0
        # Blink rate 14.0 vs 15.0 -> strain dev ~0.067, below threshold.
        for _ in range(40):
            t += 0.1
            events = det.evaluate([SignalSample("blink_rate", t, 14.0)], mgr, t)
            self.assertEqual(events, [])

    def test_invalid_sample_resets_timer(self):
        det = Detector(self.cfg, deviation_threshold=0.30)
        mgr = self._manager_with_seeded_blink(15.0)
        t = 100.0
        for _ in range(15):
            t += 0.1
            det.evaluate([SignalSample("blink_rate", t, 9.0)], mgr, t)
        # Face lost.
        t += 0.1
        det.evaluate([SignalSample("blink_rate", t, None)], mgr, t)
        # Deviation resumes — should NOT instantly fire.
        t += 0.1
        events = det.evaluate([SignalSample("blink_rate", t, 9.0)], mgr, t)
        self.assertEqual(events, [])


# ---------------------------------------------------------------------------
class TestStrainReport(unittest.TestCase):
    def test_ordinal_ordering(self):
        self.assertLess(StrainReport.FINE.ordinal, StrainReport.TIRED.ordinal)
        self.assertLess(StrainReport.TIRED.ordinal, StrainReport.STRAINED.ordinal)


if __name__ == "__main__":
    unittest.main()
