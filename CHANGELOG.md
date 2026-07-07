# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The architectural rationale behind these changes lives in [`docs/DECISIONS.md`](docs/DECISIONS.md)
(an ADR log); this file is the chronological summary.

## [0.1.0] - 2026-07-07

First tagged milestone: **Phase 1 — on-device fingerspelling A–Z**, now deployed live at
[asl-translator-rosy.vercel.app](https://asl-translator-rosy.vercel.app/).

### Added
- **In-browser hand tracking** via `@mediapipe/tasks-vision` `HandLandmarker` (GPU delegate,
  CPU fallback), wrapped in a browser-only engine (ADR-003).
- **Trained static-letter classifier** — a 2-layer MLP trained from scratch on the Kaggle ASL
  Alphabet dataset (**98% test accuracy**), exported to ONNX and run in the browser via
  `onnxruntime-web` (WASM EP) (ADR-004). Wrist-relative, scale-invariant, left-hand-mirrored
  feature normalization shared between the Python trainer and the browser (`normalize.ts`).
- **Online data augmentation** in training (random 3D rotation ±15°, scale ±10%, per-landmark
  Gaussian noise) for cross-signer robustness (ADR-008).
- **Heuristic detector for the two motion letters J and Z** — hand-shape + landmark trajectory
  matching, deliberately chosen over an LSTM to ship faster and avoid a self-recording UX
  (ADR-006, ADR-011).
- **`MotionMonitor`** — suppresses static-letter commits while the hand is in motion so an `I`
  can't sneak through ahead of a `J` (ADR-012).
- **5-frame temporal `PredictionSmoother`** between the classifier and the word buffer to drop
  single-frame flicker (ADR-010).
- **Word-buffer state machine** — letters → words with a 200 ms release threshold for repeated
  letters (HELLO, BOOK).
- **Web Speech API TTS** behind a pluggable `TTSProvider` interface, with barge-in.
- **Python training pipeline** (`training/`): `synthetic_warmup.py` (stub ONNX to wire the
  pipeline early), `extract_landmarks.py` (MediaPipe over the dataset → `landmarks.npz`),
  `train_alphabet.py` (augmented MLP → self-contained ONNX).
- **36 Vitest unit tests** across normalize / smoother / motionMonitor / dynamicDetector /
  wordBuffer, plus an ADR decision log.
- **Live demo** on Vercel (free Hobby tier, auto-deploy on push) + gesture-family cross-links
  to [FingerCounter](https://github.com/pedromussi1/FingerCounter) and
  [VolumeCV](https://github.com/pedromussi1/VolumeCV).

### Changed
- Tightened motion suppression to be "surgical" (only around genuine motion) and lowered the
  static-letter confidence threshold so real letters commit without false J/Z triggers.

### Removed / reverted (tried, measured, and pulled — kept in git history)
- **Personal per-user calibration** (nearest-prototype classifier, then a manual grid UI) —
  reverted; a more diverse training set beat per-user fine-tuning (ADR-009).
- **Face landmarks** anchoring the signs YES / HELLO / THANK YOU — added, then dropped as
  unreliable in practice; Phase 1 is now fingerspelling-focused (ADR-007).

### Notes
- All inference is on-device; no camera frames leave the browser. Privacy is a product feature,
  not a footnote.
- This is a personal learning project; see the README's phased roadmap for Phases 2–3
  (vocabulary signs, desktop/mobile wrappers, continuous ASL).
