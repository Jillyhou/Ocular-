"""
ocular — central configuration.

All tunable parameters and paths in one place. This is an N-of-1 system:
every threshold here is a *starting point* that the personalization layer
adapts per-user. Nothing here is a population claim.

IMPORTANT (honesty rail): ocular measures ocular *correlates* of eye
strain — blink behaviour, lid closure, squinting. It does not and cannot
measure eye strain directly. No value in this file should be read as a
diagnostic threshold.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
APP_NAME = "ocular"
APP_DIR = Path(os.path.expanduser(f"~/Library/Application Support/{APP_NAME}"))
APP_DIR.mkdir(parents=True, exist_ok=True)

# Personalization state (per-signal baselines) persisted here.
STATE_PATH = APP_DIR / "personal_state.json"

# Logs.
LOG_DIR = APP_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SIGNAL_LOG_PATH = LOG_DIR / "signals.csv"
LABEL_LOG_PATH = LOG_DIR / "labels.csv"

# MediaPipe face landmarker model (auto-downloaded on first run).
MODEL_PATH = APP_DIR / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CaptureConfig:
    target_fps_ac: int = 15          # eye signals benefit from higher fps
    target_fps_battery: int = 8
    frame_width: int = 1280
    frame_height: int = 720
    lock_white_balance: bool = True
    lock_exposure: bool = True
    lock_focus: bool = True


# ---------------------------------------------------------------------------
# Signal extraction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SignalConfig:
    """Parameters for the eye-signal extractors."""
    # MediaPipe Face Mesh eye landmark indices (refined-landmark model).
    left_eye_landmarks: tuple = (33, 160, 158, 133, 153, 144)
    right_eye_landmarks: tuple = (362, 385, 387, 263, 373, 380)

    # Eye aspect ratio: a frame with EAR below this is a "closed" frame.
    ear_blink_threshold: float = 0.21
    # Consecutive closed frames required to count one blink (debounce).
    ear_min_blink_frames: int = 2

    # Sliding window over which blink *rate* is computed.
    blink_rate_window_s: float = 60.0


# ---------------------------------------------------------------------------
# Personalization
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PersonalizationConfig:
    """How per-user baselines learn and adapt."""
    # Silent observation period before the system is confident enough to
    # detect deviations. During warmup, no detection fires.
    warmup_seconds: float = 300.0
    # During warmup, baselines lock on quickly.
    warmup_half_life_minutes: float = 5.0
    # After warmup, baselines drift slowly so acute events stand out.
    steady_half_life_minutes: float = 20.0

    # A raw sample jumping more than this fraction of baseline within
    # ~1s is treated as an artifact (lighting change, pose jump): the
    # baseline freezes briefly and detection is suppressed.
    artifact_jump_fraction: float = 0.25
    artifact_freeze_s: float = 10.0

    # Persist baselines this often so a restart doesn't lose warmup.
    state_save_interval_s: float = 60.0
    # State older than this is considered stale; warmup restarts.
    state_max_age_s: float = 86400.0


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DetectionConfig:
    """When a sustained deviation becomes a notification."""
    # A signal must stay deviated this long before detection fires.
    sustain_s: float = 120.0
    # Minimum gap between repeated notifications for the same detector.
    cooldown_s: float = 600.0


# ---------------------------------------------------------------------------
# Labels (self-report ground truth)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LabelConfig:
    """Periodic, optional, skippable self-report for evaluation labels."""
    # How often to offer a self-report prompt.
    prompt_interval_s: float = 1800.0  # 30 min
    # Seconds to wait for an answer before treating the prompt as skipped.
    prompt_timeout_s: float = 30.0


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
@dataclass
class AppConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    personalization: PersonalizationConfig = field(default_factory=PersonalizationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    label: LabelConfig = field(default_factory=LabelConfig)


CONFIG = AppConfig()
