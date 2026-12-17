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
  window delivered 13 changing frames via ScreenCaptureKit. This test used only its own window.

- M2 integration pushed as `21c7c30`. Subsequent tuning used only TUNING sentences. On the first four at
  30 WPM, seeds 0–3, low noise, mean synthetic raw CER went from 46.4% to 15.1% egocentric and 28.3% to
  15.3% facing. Combined suite passed 123 tests with one hardware exclusion, plus Ruff. The separate 160-run held-out benchmark is in TESTING.md. All high-noise cases failed to
  calibrate. Use `uv run surftype eval sim` or `uv run surftype eval RECORDING_DIR` to reproduce a trial.
- Published the synthetic evaluation checkpoint as `67d0053`. M3 live capture now waits for activation in
  the UI, releases on Stop, and pins the selected call by process and window. Start/restart passed the
  hardware-marked test on its own generated window. 126 default tests passed, two hardware exclusions.
- M3 capture checkpoint `938f1ee`. Installed Ollama and verified qwen3:8b (5.2 GB). The app now starts
  its own local-only Ollama process when needed on the default port. Existing servers are left alone.
  Real local answer and AIFF synthesis passed twice with synthetic keys. First run 3.20 s to first chunk,
  second 1.01 s. 134 default tests and all three opt-in checks passed. No audio was played.

- Local assistant checkpoint `b983eda`. The actual run command and local WebSocket were checked with capture
  off. All three components loaded, preview returned HTTP 204, both services reported ready, and exit closed
  the app-owned server. Leave the webcam off without explicit activation. Previous source listing attempted
  to probe authorized cameras. Listing is now metadata-only unless explicitly invoked with `--probe`.
- M4 `surftype train` supports separate timed and prompted recordings, unique local Gaussian model files
  and opt-in held-out comparisons. Tests exercise synthetic recordings only. No personal model was trained.
  At this checkpoint the default suite passed 139 tests,
  with 3 hardware checks excluded. The hardware suite passed separately. Ruff and JS syntax checks passed.

- Published training and opt-in probing as `af92395`. Tracker observations now include optional raw world
  landmarks for stability checks and short presses. The updated suite passed 142 tests with three hardware
  exclusions and Ruff clean. See TESTING.md for 160 synthetic filtered typing trials and 80 idle trials.
  High noise still fails calibration. Installed the existing locked PyTorch extra for offline M4 work.

- Published the tracker-filter fix as `cf4cbe0`. Added opt-in Conv1D/GRU training and inference. Tested on
  temporary synthetic models only. The comparison in TESTING.md shows lower corrected CER in all four
  low-noise conditions, with an extra 33 ms of tap delay. No model was installed as the default.
  The full suite with the train extra passed 148 tests, Ruff passed, and all three hardware checks passed
  separately without webcam access. Local speech was synthesized to a temporary file without playback.

- Published the optional temporal detector as `bde6b6b`. The installed `surftype` command uses a user-level
  editable uv environment with locked Python 3.12 dependencies and the train extra. Installation and startup
  outside the checkout were verified with capture off. Both local services became ready, zero frames were
  processed and the app-owned server exited cleanly. The passive doctor check returned 13 OK, two warnings
  (no idle Ollama listener and BlackHole absent), zero failures. No shell profile changes.
- `surftype calibrate sim --require-both` checks calibration without a camera. With a recording directory in
  place of `sim`, it reports per-hand tracking counts, unstable depth and first readiness without prompt text.
  `surftype doctor` now validates the selected detector and explains automatic local assistant startup.

Final verification for this package passed 152 default tests with the train extra and all three separate
hardware checks. Ruff passed. The separate checks cover ScreenCaptureKit and qwen3:8b through speech to a
temporary file. No webcam access or speaker playback was required.

## Next actions

1. Prioritize real data collection and high-noise robustness. Avoid tuning on HELDOUT.
2. Verify the actual Adventurer call in H3 with `uv run surftype --window-id ID --view egocentric`.
3. Compare personal models on separate sessions using `uv run surftype train TRAIN_DIR --holdout TEST_DIR`.
   For timed labels, also compare `uv run --extra train surftype train --temporal TRAIN_DIR --holdout TEST_DIR`.
   Follow TESTING.md. Do not turn on the webcam without new explicit activation.
4. Test speech routing on the actual glasses and assess local model quality on more than a smoke test.

## Verification still needed

- H1/H2 require the owner's deliberate activation and blank-desk typing. Start a recording **before**
  resting at home row to include calibration. No personal recording is present here.
- H3 requires confirming Adventurer supports POV calling, an active call to a second account on the Mac and
  selection of the call video. A single-window transport test cannot confirm Adventurer compatibility.
- H4 still requires a call audio route, e.g. BlackHole 2ch (admin install). macOS `say` lists 184 voices.
  Doctor runs a passive check. If the app is closed, an idle Ollama server can legitimately be absent.
- Native iPhone/DAT feasibility remains open. See [research](RESEARCH.md) before drawing device conclusions.

## Resume

```sh
uv sync --locked --extra train
uv run surftype doctor
uv run --extra train pytest -ra
uv run ruff check src tests scripts
uv run surftype
```
