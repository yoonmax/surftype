# Changelog

All notable changes. Dates are UTC.

## [Unreleased]
### Added
- A user-level installer with locked dependencies, a camera-free calibration report for each hand,
  and a detector configuration check in `surftype doctor`.
- Optional Conv1D/GRU tap detector with shared online and training windows, local numeric weight files,
  explicit model selection and a held-out benchmark. The rule detector remains the default.
- Keep raw world landmarks in local recordings and use them for depth reliability and tap timing.
  Added synthetic tracker-filter and idle benchmarks. Older landmark recordings still replay.
- M4 `surftype train` aligns timed keys and weak blank-surface prompts, fits local Gaussian key distributions
  and compares a separate held-out set against the default layout. New model paths are unique and opt-in.
- Preserve the initial calibration frames when recording fast replay. Report unstable depth in the UI.
  Source listing now requires explicit `--probe` to open a webcam, regardless of OS authorization.
- M5 optional app-owned Ollama startup and shutdown, loopback-only requests with no HTTP redirects or proxies,
  service telemetry and a hardware-marked local question-to-speech test with no audible playback.
- M3 explicit live activation, camera release on Stop, scoped ScreenCaptureKit call selection and restart
  tests. Restricted the UI to loopback and same-origin browser requests. Suppress gesture controls during recording.
- M2 motion compensation using the other fingertips, timestamp-based aim, distal bone jitter rejection and
  revised press thresholds. Added `surftype eval`, privacy-conscious recording reports and a reproducible
  held-out synthetic benchmark, including high-noise failures.
- M1 (`fe8bc1c`) capture, MediaPipe tracking, recording, runtime, local UI, assistant client and speech queue.
- M2 recovered marker-free calibration, press detection, probabilistic mapping, controls, local word decoding,
  simulator and offline metrics. Integrated keyboard and tap telemetry. Added file replay tests through the real
  tracker and session, including synthetic motion and a MediaPipe photo fixture.
- Require review of ambiguous words before submission and observed reopening after a two-fist submit.
- M0: environment inspection, prior-art research (RESEARCH.md), architecture and stage contracts
  (`src/surftype/core/`), project specification and agent-handoff documentation, uv/Python 3.12 project setup.
