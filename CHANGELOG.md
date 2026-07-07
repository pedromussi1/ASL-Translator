# Changelog

All notable changes to this project are documented here, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Each `0.0.x` tag marks a development milestone during Phase 1; **0.1.0** is Phase 1 shipped and
deployed. The architectural rationale behind these changes lives in
[`docs/DECISIONS.md`](docs/DECISIONS.md) (an ADR log); this file is the chronological summary.

## [0.1.0] - 2026-07-07 — Phase 1 shipped + live demo

Phase 1 (on-device fingerspelling A–Z) packaged and made public.

### Added
- **Live demo** on Vercel (free Hobby tier, auto-deploy on push):
  [asl-translator-rosy.vercel.app](https://asl-translator-rosy.vercel.app/).
- A live-demo badge/callout in the README and a **Related projects** section cross-linking
  [FingerCounter](https://github.com/pedromussi1/FingerCounter) and
  [VolumeCV](https://github.com/pedromussi1/VolumeCV).
- This `CHANGELOG.md`, reconstructed from the real commit history + the ADR log.

## [0.0.4] - 2026-05-04 — Motion suppression, fingerspelling-focused

Made the static and motion letters coexist cleanly, and narrowed Phase 1 to fingerspelling.

### Added
- **`MotionMonitor`** — suppresses static-letter commits while the hand is in motion, so an `I`
  can't sneak through ahead of a `J` (ADR-012). Later tightened to be "surgical" (only around
  genuine motion) so normal letters still commit promptly.

### Changed
- Lowered the static-letter confidence threshold so real letters commit reliably without
  triggering false J/Z, and removed the debug scores HUD.

### Removed
- **Face landmarks** and the signs **YES / HELLO / THANK YOU** — dropped as unreliable in
  practice; Phase 1 is now fingerspelling-focused (A–Z plus the motion letters J and Z) (ADR-007).

## [0.0.3] - 2026-04-30 — Motion letters (J, Z) + dynamic-sign experiments

Added the two letters that require motion, which a static classifier can't capture.

### Added
- **Heuristic detector for the motion letters J and Z** — hand-shape + landmark-trajectory
  matching, deliberately chosen over an LSTM to ship faster and avoid a self-recording UX
  (ADR-006, ADR-011).
- A live debug HUD showing motion state and matcher scores.

### Experimental (added here, later reverted in 0.0.4)
- Face landmarks anchoring **YES / HELLO / THANK YOU** to head position. Tried, measured, and
  removed as unreliable (ADR-007).

## [0.0.2] - 2026-04-29 — Trained classifier: fingerspelling A–Z end-to-end

The core recognition pipeline: a real trained model driving letters → words → speech.

### Added
- **Trained static-letter classifier** — a 2-layer MLP trained from scratch on the Kaggle ASL
  Alphabet dataset (**98% test accuracy**), exported to ONNX and run in-browser via
  `onnxruntime-web` (WASM EP) (ADR-004).
- **Wrist-relative, scale-invariant, left-hand-mirrored feature normalization** (`normalize.ts`),
  shared verbatim between the browser and the Python trainer.
- **Online data augmentation** in training — random 3D rotation ±15°, scale ±10%, per-landmark
  Gaussian noise — for cross-signer robustness (ADR-008).
- **5-frame temporal `PredictionSmoother`** between the classifier and the word buffer to drop
  single-frame flicker (ADR-010).
- **Word-buffer state machine** — letters → words with a 200 ms release threshold for repeated
  letters (HELLO, BOOK).
- **Python training pipeline** (`training/`): `synthetic_warmup.py`, `extract_landmarks.py`,
  `train_alphabet.py`.

### Removed
- **Personal per-user calibration** (a nearest-prototype classifier, then a manual grid UI) —
  added and reverted the same day; a more diverse training set beat per-user fine-tuning (ADR-009).

## [0.0.1] - 2026-04-29 — Foundation: camera + hand tracking + TTS scaffold

The skeleton everything else plugs into.

### Added
- Next.js (App Router) + TypeScript + Tailwind scaffold with independent `recognition`, `tts`,
  and `camera` modules (ADR-001, ADR-002).
- **Camera capture** via `getUserMedia` with a brightness check.
- **In-browser hand tracking** — a wrapper around `@mediapipe/tasks-vision` `HandLandmarker`
  (GPU delegate, CPU fallback) plus a canvas landmark overlay (ADR-003).
- **Web Speech API TTS** behind a pluggable `TTSProvider` interface (with barge-in).

---

_Testing note: the recognition logic (normalize / smoother / motionMonitor / dynamicDetector /
wordBuffer) is covered by 36 Vitest unit tests throughout._
