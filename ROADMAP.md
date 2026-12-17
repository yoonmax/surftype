# Roadmap

Legend: ✅ done · 🟡 in progress / partial · ⬜ not started · 🔒 blocked on user hardware action

| milestone | status | notes |
|---|---|---|
| **M0** Research & feasibility | ✅ | Environment inspected; prior art and licences documented (RESEARCH.md); architecture and contracts defined; public repo created |
| **M1** Camera & hand tracking | 🟡 | Webcam, file-replay and ScreenCaptureKit window sources; MediaPipe tracker; runtime; UI. Live webcam/screen verification needs the user's Camera/Screen Recording permission |
| **M2** Basic invisible keyboard | 🟡 | Rule-based calibration, tap detector, key mapper, gestures, beam-search decoder. Synthetic baseline measured; real-footage baseline needs user recordings |
| **M3** Meta glasses connection | 🔒 ⬜ | WhatsApp POV call → ScreenCaptureKit. Needs: user confirms Adventurer supports WhatsApp POV video calls; second WhatsApp account on the Mac; Screen Recording permission |
| **M4** Personalised typing model | ⬜ | Recorder and training UI first (M1/M2), then Conv1D+GRU tap/finger model, personal key Gaussians, weak labels, held-out evaluation |
| **M5** AI + audio loop | 🟡 | Ollama client, session, `say` speaker, BlackHole routing implemented; needs Ollama install + model pull, BlackHole install, and verification on the glasses' speakers |
| **M6** Optimisation & polish | ⬜ | Throughput, latency, robustness, UI polish (creative pass), one-command startup, iPhone/DAT re-evaluation (needs full Xcode; DAT does not list Adventurer) |

## Next concrete tasks
See HANDOFF.md → "Next actions" (kept authoritative there).

## Model choice for the assistant (provisional, M5)
24 GB unified memory must also host MediaPipe + UI. Candidates from the Ollama library (sizes as listed on ollama.com,
2026-12-17): `qwen3.5:4b` (4.0 GB, default — fast spoken answers, run with thinking disabled), `qwen3.5:9b` (7.6 GB,
higher quality), `gemma4:12b` (7.7 GB). Final choice after measuring first-token latency and answer quality locally
(TESTING.md §AI). Larger models (qwen3.6/3.8 27B+, ≥18 GB) are excluded for memory headroom.
