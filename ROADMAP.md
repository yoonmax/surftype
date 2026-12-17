# Roadmap

Legend: ✅ done · 🟡 in progress / partial · ⬜ not started · 🔒 blocked on user hardware action

| milestone | status | notes |
|---|---|---|
| **M0** Research & feasibility | ✅ | Environment inspected; prior art and licences documented (RESEARCH.md); architecture and contracts defined; public repo created |
| **M1** Camera & hand tracking | 🟡 | Webcam, file-replay and ScreenCaptureKit window sources; MediaPipe tracker; runtime; UI. M1 checkpoint verified on replay and a dedicated ScreenCaptureKit window. Webcam H1 pending |
| **M2** Basic invisible keyboard | 🟡 | Rule-based calibration, tap detector, key mapper, gestures, beam-search decoder. Integrated with capture, tracker, session and debug telemetry. Synthetic trials measured with and without tracker smoothing. Pre-filter stability checks reject noisy idle motion. High noise prevents calibration. H2 and real held-out results needed |
| **M3** Meta glasses connection | 🔒 🟡 | Explicit window selection and live capture controls implemented. ScreenCaptureKit verified. Awaiting Adventurer POV and a live call to a second account |
| **M4** Personalised typing model | 🟡 | Gaussian key fitting and an optional Conv1D/GRU tap detector trained and compared synthetically. Needs personal data and real held-out evaluation |
| **M5** AI + audio loop | 🟡 | Local qwen3:8b answer and macOS speech-to-file verified. Call routing via BlackHole and playback on glasses pending |
| **M6** Optimisation & polish | 🟡 | Locked user-level CLI installer and offline calibration diagnostics added. Installed command verified with local services. Remaining work includes latency, robustness, UI polish, iPhone/DAT re-evaluation (needs full Xcode; DAT does not list Adventurer) |

## Next concrete tasks
See HANDOFF.md → "Next actions" (kept authoritative there).

## Model choice for the assistant (M5)

The configured `qwen3:8b` has been pulled and tested locally. A single arithmetic check establishes connectivity and synthesis. Broader answer quality and latency comparisons remain open.
24 GB unified memory must also host MediaPipe + UI. Candidates from the Ollama library (sizes as listed on ollama.com,
2026-12-17): `qwen3.5:4b` (4.0 GB, candidate — fast spoken answers, run with thinking disabled), `qwen3.5:9b` (7.6 GB,
higher quality), `gemma4:12b` (7.7 GB). Final choice after measuring first-token latency and answer quality locally
(TESTING.md §AI). Larger models (qwen3.6/3.8 27B+, ≥18 GB) are excluded for memory headroom.
