# ocular

**Personalized (N-of-1) detection of screen-induced eye strain.**

`ocular` watches for *your* signs of eye strain using a webcam and tells
you when to rest — instead of a fixed "every 20 minutes" rule that
ignores how your eyes are actually doing.

> **What it is, honestly:** ocular measures *ocular correlates* of eye
> strain — blink behaviour, and (planned) lid-closure completeness and
> squinting. It does **not** measure eye strain directly, and it is
> **not** a medical device. A "rest suggested" alert means a signal has
> stayed away from *your personal normal* — a correlate, not a diagnosis.

---

## The idea

The standard advice — the 20-20-20 rule — is a fixed population
heuristic. But the *right* moment to rest is individual and depends on
your current state, not a stopwatch. `ocular` is built around one
question:

> Can a system learn one person's normal ocular behaviour, and detect
> when they have drifted toward strain — better than a fixed timer?

This is an **N-of-1** approach: there is no population model. The system
learns *you*, continuously, and flags *your* deviations.

---

## How it works

```
camera frame
  → face landmark extraction        (MediaPipe Tasks API)
  → signals: scalar streams          ocular/signals/
  → personalization: per-signal,     ocular/personalization/
    per-user adaptive baselines
  → detection: sustained deviation   ocular/detection.py
    from personal baseline → alert
  → self-report labels (optional)    ocular/labels/
  → everything logged to CSV         → evaluation/
```

**Signals** are scalar streams extracted from face landmarks. Each
declares which direction means "strain" (blink rate goes *down*; squint
goes *up*). Currently implemented: **blink rate**. Planned: **blink
completeness** (continuous lid-closure ratio per blink — the technical
centerpiece) and **squint**.

**Personalization** learns one baseline per signal. No calibration
screen — it starts immediately, observes silently during a warmup
window while baselines stabilise, then begins detecting. Baselines drift
slowly to track genuine change but treat sudden jumps as artifacts
(lighting, pose) and briefly freeze.

**Detection** fires when a signal stays deviated *toward strain*, beyond
a threshold, for long enough — then posts a macOS notification.

**Labels** are optional self-reports (`fine` / `tired` / `strained`)
collected via an occasional terminal prompt. The detector never depends
on them — they exist so the **evaluation** layer can eventually answer
"were the detections actually right?"

---

## Status

This is an early, honestly-scoped scaffold.

**Working now:** the full pipeline end-to-end with blink rate as the one
live signal — capture, landmarks, personalization, detection,
notification, CSV logging, self-report labels.

**Scaffolded (interfaces defined, implementation next):**
- `signals/` — blink completeness and squint will be added as new
  `Signal` implementations.
- `evaluation/` — the analysis comparing detections against self-report
  (and against a fixed-interval baseline) is defined but not yet
  implemented; it needs accumulated logged data first.

---

## Install & run

macOS, Python 3.12 (MediaPipe has no 3.13/3.14 wheels yet).

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

python -m ocular.app           # normal: 5-min warmup
python -m ocular.app --test    # fast: 30s warmup, 10s detection
python -m ocular.app --quiet   # no per-tick status lines
```

First launch downloads the face landmarker model (~3 MB) and triggers a
macOS camera-permission prompt.

> Note: if macOS Do Not Disturb / a Focus mode is on, notification
> banners are silently suppressed by the OS.

## Tests

The pure-logic layers (signals, personalization, detection, labels) are
unit-tested:

```bash
python -m unittest tests.test_logic
```

Camera and MediaPipe paths require a real machine and are not unit-tested.

---

## Roadmap

1. **Blink completeness** as a first-class signal — a continuous
   lid-closure ratio per blink, not a binary count. Incomplete blinking
   is clinically linked to dryness and strain and is largely absent from
   consumer tools.
2. **Temporal fusion** — model how the signals co-evolve over time as
   strain builds, rather than thresholding each one alone.
3. **Evaluation** — implement the analysis: does personalized detection
   agree with self-report better than the 20-20-20 baseline?
4. **Prediction** (later) — shift from detecting strain to predicting
   it, so a rest can be suggested *before* strain sets in.

---

## Acknowledgements

The camera, personalization, and signal-extraction code evolved from an
earlier prototype (CircadiaDerm). ocular is the focused, honestly-scoped
successor: one problem, measured carefully.
