# Testing & Evaluation

## 1. Automated tests

```bash
uv run pytest -q                 # unit + integration (no hardware)
uv run pytest -q -m hardware     # needs camera / screen permission / audio / Ollama (run from your own terminal)
uv run ruff check src tests
```

Test areas: camera sources (fakes and synthesized videos), tracker (MediaPipe on images), runtime wiring,
simulator geometry, calibration, tap detector, key mapper, gestures, decoder, metrics, session flow, Ollama client
(fake server), speaker (mocked subprocess), UI server (HTTP + WebSocket).

## 2. Benchmarks

| command | measures |
|---|---|
| `uv run python scripts/sim_benchmark.py` | **synthetic** tap P/R/F1, CER raw/corrected, WER, WPM on held-out sentences, two views, two noise levels, two speeds |
| `uv run surftype bench-tracking --file VIDEO` | tracker ms/frame p50/p95, unique frames, hand-detection ratio |
| `surftype calibrate RECORDING_DIR --require-both` | offline per-hand tracking counts, unstable depth and first calibration time. No labels needed |
| `uv run surftype eval RECORDING_DIR` | real-recording tap P/R, CER/WER (needs labelled recording) |

Simulator results validate plumbing and catch regressions. **They are not real-world accuracy.**

### Synthetic held-out results, 2026-12-17

`uv run python scripts/sim_benchmark.py` uses 20 held-out sentences per condition, seeds 100–119,
30 FPS simulated landmarks and default settings. Means include failures. Ready counts sentences reaching
calibration on at least one hand. The WPM setting controls the simulated schedule. The median measured input
rates were 19.01 and 38.02 WPM. No video inference or physical typing is involved in this benchmark.

| View | Noise | WPM setting | Ready | Tap precision | Recall | F1 | Raw CER | Corrected CER | Corrected WER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Facing | Low | 20 | 20/20 | 99.0% | 92.4% | 95.5% | 18.2% | 14.5% | 51.0% |
| Facing | Low | 40 | 20/20 | 98.9% | 84.9% | 90.2% | 25.9% | 23.6% | 60.9% |
| Egocentric | Low | 20 | 20/20 | 94.8% | 94.1% | 94.4% | 16.1% | 14.1% | 51.7% |
| Egocentric | Low | 40 | 20/20 | 97.0% | 91.9% | 94.3% | 17.6% | 13.8% | 45.9% |
| Both views | High | 20 and 40 | 0/80 | — | 0% | 0% | 100% | 100% | 100% |

In low noise, median per-sentence engine p50 was 0.25 ms and p95 was 0.32–0.34 ms. These times exclude
tracking and decoding. High noise exceeded stillness or bone stability limits. With no predictions the script
reports zero precision by convention. No condition demonstrated the 90% corrected character target.

For a single trial use `uv run surftype eval sim --view egocentric --noise low --seed 0`. On a recording,
`eval` prints metrics only unless you pass `--show-text`. A prompt alone provides no contact timestamps, so
tap metrics and measured WPM are unavailable. Timed labels use first-to-last key intervals and exclude the first
character from WPM. Keep personal test prompts and recordings separate from tuning and training.

### Synthetic tracker-filter comparison

`uv run python scripts/sim_benchmark.py --tracker-filters` runs the same 160 synthetic trials through the
One Euro image and world filters. This models the smoothing stage only. No MediaPipe inference is involved.
The baseline omits the optional `raw_world` field after filtering, matching the earlier tracker contract.
Tuning used separate TUNING prompts. The following means include all trials.

| View | Noise | WPM | Baseline corrected CER | Current corrected CER | Current tap precision | Recall | Current corrected WER |
|---|---|---:|---:|---:|---:|---:|---:|
| Facing | Low | 20 | 27.7% | 16.6% | 100.0% | 89.0% | 61.9% |
| Facing | Low | 40 | 43.5% | 25.5% | 99.3% | 83.3% | 72.1% |
| Egocentric | Low | 20 | 23.9% | 13.9% | 98.0% | 91.0% | 46.9% |
| Egocentric | Low | 40 | 39.9% | 19.3% | 99.5% | 85.6% | 55.3% |
| Both | High | 20 and 40 | 95.4–99.3% | 100% | — | 0% | 100% |

`uv run python scripts/sim_benchmark.py --tracker-filters --idle` runs 20 stationary trials per view and noise
level, each with 20 seconds of rest and the simulator tail. Both versions calibrated in all 40 low-noise trials
and produced zero taps. With high noise, the baseline produced 23 false taps facing and 43 egocentric.
Checking pre-filter bone stability prevented calibration in all 40 high-noise idle trials and all 80 high-noise
typing trials. There were zero false idle taps at the cost of rejecting that input entirely.

### Synthetic temporal comparison

`uv run --extra train python scripts/temporal_benchmark.py` fits temporary weights on all 12 TUNING sentences
in both views (24 sequences, seeds 0–23, speeds cycling 20/30/40 WPM, eight epochs, 110,426 finger windows,
1,838 positive). The same 20 HELDOUT prompts per view and speed, seeds 100–119, run through both detectors.
Low noise and tracker filters are enabled throughout. This comparison reuses the synthetic regression set.
Model fitting and motion checks used only tuning prompts and stationary sequences.

| View | WPM | Rule corrected CER | Learned corrected CER | Learned raw CER | Learned corrected WER | Learned tap precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Facing | 20 | 16.6% | 12.9% | 16.3% | 48.9% | 100.0% | 91.8% |
| Facing | 40 | 25.5% | 24.4% | 26.2% | 68.4% | 99.5% | 83.8% |
| Egocentric | 20 | 13.9% | 11.2% | 13.7% | 46.2% | 99.3% | 92.1% |
| Egocentric | 40 | 19.3% | 16.6% | 20.0% | 46.8% | 99.3% | 88.6% |

Median per-sentence engine p50 was 0.50–0.51 ms for the learned detector (one CPU thread), versus
0.26–0.27 ms for the rule baseline. Estimated contact to emitted tap took around 267 ms versus 233 ms.
The initial learned detector produced seven false taps in ten egocentric low-noise idle trials. After
requiring a sustained press and rebound, it produced zero on those same trials. On seeds 10–19, both
views had zero false taps, with all 20 low-noise idle trials calibrated and all 20 high-noise trials rejected.
High-noise typing remains unsupported. No evaluation on a physical keyboard or blank desk has been performed.

### Personal model checks

`uv run --extra train pytest tests/test_training.py tests/test_temporal.py` uses temporary synthetic fixtures for timed and weak alignment, extra
and missed taps, covariance validation, model round-trip and train/test leakage checks. For personal evaluation
run `uv run surftype train TRAIN_DIR... --holdout TEST_DIR...` with separate unseen prompts and compare the raw
and corrected CER/WER pairs. Omit `--holdout` only for an unscored fit. Only the fitted key distributions are
saved in the model. Personal improvement and the 90% target are untested.

## 3. Hardware verification procedures (need the user)

### H1 — Webcam live tracking (M1)
1. In your own Terminal: `cd ~/Developer/surftype && uv run surftype preview`
2. macOS asks for Camera permission for your terminal app → Allow (System Settings › Privacy & Security › Camera).
3. Hold both hands over the desk in typing posture. Expect landmarks on both hands and an FPS readout.
4. Report: FPS shown, whether left/right labels are correct, any lag.

### H2 — Blank-surface typing with webcam (M2)
1. `uv run surftype` → browser opens the control UI. Click **Start**, rest both hands on the desk in home-row posture
   until calibration shows "calibrated".
2. Type the prompt words shown on the Training tab slowly on the bare desk; thumbs for space.
3. Review uncertain words. Submit deliberately with Enter or hold both fists for about one second.
4. For evaluation start a separate recording from Training **before** resting still for two seconds.
   Type the shown prompt and leave a one-second tail. Stop recording. Gesture controls are disabled while
   recording. Only the focused training field accepts physical key labels. Video saving is opt-in.

### H3 — Glasses video via WhatsApp (M3)
1. Install WhatsApp on the Mac with a second account (or use WhatsApp Desktop linked to another number).
2. From the glasses/phone, start a WhatsApp video call to that account; switch the call to the glasses camera.
3. Grant Screen Recording to your terminal app. Run `uv run surftype sources` to confirm the WhatsApp window is listed.
4. Identify the call window ID, never a chat window. Set `camera.screen_crop` to the video region if necessary.
   Run `uv run surftype --window-id ID --view egocentric` with that number. Choose Start and check the preview.
   The UI shows unique FPS and latency. Stop releases capture and ends recording. A replacement call window
   needs a new selection. No physical call has been verified.

### H4 — Speech to glasses (M5)
1. Install BlackHole 2ch (free, needs admin password): `brew install blackhole-2ch` or the .pkg from existential.audio.
2. In the WhatsApp call on the Mac, set Microphone → "BlackHole 2ch".
3. Set `[audio] output_device = "BlackHole 2ch"` in `~/.surftype/config.toml`; run `uv run surftype doctor`.
4. Submit a question; confirm you hear the answer in the glasses' speakers.

## 4. Results log

| date | test | input | result | status |
|---|---|---|---|---|
| 2026-12-17 | MediaPipe model load + inference | this Mac, CPU/XNNPACK | loads; detect_for_video runs | ✅ verified-here |
| 2026-12-17 | M1 `fe8bc1c` isolated archive | default pytest selection | 105 passed, one hardware test deselected | verified |
| 2026-12-17 | M1 inference only | cached MediaPipe two-hand photo, 10 warm-ups then 100 frames, CPU | p50 5.31 ms, p95 5.46 ms | verified |
| 2026-12-17 | M1 ScreenCaptureKit | dedicated changing-color AppKit window, matched by PID and title | 13 unique frames via SCStream | verified, no call involved |
| 2026-12-17 | ScreenCaptureKit open, stop and reopen | own AppKit color window | both streams produced changing frames from the bound window | verified |
| 2026-12-17 | Installed editable uv command with train extra | invoked outside checkout with a temporary config and inactive screen source | UI, tracker, engine, session, model and speech ready. Preview HTTP 204. Zero frames processed. Clean shutdown | verified |
| 2026-12-17 | Run command and local UI | no browser, capture off | all components loaded, zero frames, preview HTTP 204, model and speech ready, app-owned server exited cleanly | verified |
| 2026-12-17 | Local answer and synthesis | explicit fixed synthetic key sequence, qwen3:8b, macOS say to temporary AIFF | correct arithmetic, 3.20 s to first chunk, 3.34 s to answer, 72,304 audio bytes | verified once, no speaker output |
| 2026-12-17 | Webcam permissions | macOS AVFoundation | authorization granted. Live hand-tracking check deferred. Listing now requires explicit --probe to open devices | H1 untested |

Targets (PROJECT_SPEC §14) — status:

| target | status |
|---|---|
| Reliable single-letter recognition (real) | not yet tested |
| Simple unseen sentences (real) | not yet tested |
| ≥ 90 % corrected char accuracy, controlled personalised | not yet tested |
| Responsive recognition | not yet tested on live input |
| Spoken answer through glasses | not yet tested |
