# SurfType handoff

Updated 2026-12-17. Work is on `main`. Read [AGENTS.md](AGENTS.md), [spec](PROJECT_SPEC.md),
[architecture](ARCHITECTURE.md), [roadmap](ROADMAP.md) and [testing](TESTING.md) before changing the pipeline.

## Recovery and current state

- M0 foundation and M1 `fe8bc1c` were already pushed. Verified the GitHub tip and isolated M1 archive
  (105 tests passed, one hardware test excluded). No separate branches, stashes or linked worktrees were found.
- Recovered the untracked recognition, gesture, decoding, simulator and evaluation modules plus configuration in
  the main checkout. The existing runtime factories now load them. The overlay receives engine state, stale
  observations cannot complete calibration, and an ambiguous word blocks submission until reviewed.
- M2 integration checkpoint verified with 116 tests passing, one hardware test deselected and Ruff clean. This
  includes actual MediaPipe on a photo in file replay and a separate synthetic landmark sequence through the
  tracker filters and session. Neither establishes real typing accuracy. Noise, drift and missed taps need work.
- M1 inference on the cached two-hand image measured 5.31 ms p50 and 5.46 ms p95. A dedicated AppKit test
  window delivered 13 changing frames via ScreenCaptureKit. No user camera, chat window or glasses were captured.

- M2 integration pushed as `21c7c30`. Subsequent tuning used only TUNING sentences. On the first four at
  30 WPM, seeds 0–3, low noise, mean synthetic raw CER went from 46.4% to 15.1% egocentric and 28.3% to
  15.3% facing. Combined suite passed 123 tests with one hardware exclusion, plus Ruff. The separate 160-run held-out benchmark is in TESTING.md. All high-noise cases failed to
  calibrate. Use `uv run surftype eval sim` or `uv run surftype eval RECORDING_DIR` to reproduce a trial.
- Ollama has been installed locally and a model pull started. Verify availability before testing answers.

## Next actions

1. Prioritize real data collection and high-noise robustness. Avoid tuning on HELDOUT.
2. Validate explicit capture activation and stopping, safe selection of a call window and reconnects for M3.
3. Use the existing Gaussian fitter with aligned physical and prompt labels for M4. Compare on separate sessions.
4. Keep the answer path local, test speech routing and exercise the assistant with a local model when available.

## Verification still needed

- H1/H2 require deliberate webcam permission and the owner's blank-desk typing. Start a recording **before**
  resting at home row to include calibration. No personal recording is present here.
- H3 requires confirming Adventurer supports POV calling, an active call to a second account on the Mac and
  selection of the call video. A single-window transport test cannot confirm Adventurer compatibility.
- H4 requires local Ollama with a pulled model and optionally BlackHole 2ch (admin install) for the call.
  Neither was available at recovery. `say` lists 184 voices. The configured default is `qwen3:8b`.
- Native iPhone/DAT feasibility remains open. See [research](RESEARCH.md) before drawing device conclusions.

## Resume

```sh
uv sync --locked
uv run surftype doctor
uv run pytest -ra
uv run ruff check src tests scripts
uv run surftype
```
