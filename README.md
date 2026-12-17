# SurfType

**Turn any surface into a keyboard.**

SurfType turns fingertip motion on a blank desk into text. Review the draft, submit it to a local language
model and hear the answer using macOS speech. The goal is to use Meta Adventurer glasses for both the
camera and audio, with no physical keyboard, printed layout or paid service.

> **Prototype.** Capture, hand tracking, a rule-based keyboard and local decoding run together.
> Blank-desk accuracy, Meta Adventurer POV calling and audio delivery on the glasses remain unverified.
> See [verification results](TESTING.md), [roadmap](ROADMAP.md) and [handoff](HANDOFF.md).

## Run on macOS

With uv installed, run these commands in the checkout to put the `surftype` command on your user PATH.

```sh
uv run --no-project --python 3.12 python scripts/install_cli.py --train
surftype doctor
surftype
```

The installer uses the versions in `uv.lock` and an editable uv tool environment. Keep the checkout in place.
Omit `--train` for a smaller install without PyTorch. If the uv tool directory is outside your shell PATH,
use the command path printed by the installer. No shell configuration is edited.

For development, use `uv sync --locked` and `uv run surftype` in the repository. The first tracker launch
fetches the free MediaPipe hand model. The English lexicon comes from the installed wordfreq package. Personal data stays under
`~/.surftype/`. Copy [config.example.toml](config.example.toml) to that directory as `config.toml` to customize it.

- `surftype calibrate sim --require-both` checks synthetic home-row calibration with the camera off.
  Replace `sim` with a landmark recording directory to inspect tracking, unstable depth and time to calibration.
  This diagnostic leaves the live calibration unchanged.
- `uv run surftype eval sim --view egocentric` checks the engine offline with synthetic landmarks.
  `uv run surftype eval RECORDING_DIR` scores your labelled recording without contacting the assistant.
- `uv run surftype preview` checks your webcam and hand labels. Grant Camera access only for your own session.
- `uv run surftype` opens the control UI with live capture off. Click Start and rest your hands in home-row posture on a blank desk until calibrated.
  Tap with a thumb for space. Compare raw and corrected text, review uncertain words and press Enter to submit.
  Two closed fists held together also submit. Ctrl-C exits capture and the local server.
- `uv run surftype --file PATH --view egocentric` replays your own imported POV video.
- For a supported Adventurer POV call, identify your own WhatsApp **call** with `uv run surftype sources`.
  Use `uv run surftype --window-id ID --view egocentric` and select Start. Stop releases the live source.
- Answers use [Ollama](https://ollama.com/) and the configured local model (default
  [qwen3:8b](https://ollama.com/library/qwen3:8b)). Install Ollama and pull the model once. SurfType can
  start its own local-only server on launch and stops it on exit. If you run your own server, enable
  [local-only mode](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features).
  Speech uses macOS `say`. See [hardware tests](TESTING.md) for optional BlackHole call routing.

## Personalize key positions locally

Start capture in Compose, then choose a prompt in Training. Start recording, rest for two seconds, type the
prompt and pause for one second before stopping. Use the focused training field for physical-key labels,
or type on the blank desk for prompt alignment. Video is optional. Save several separate sessions and reserve
different prompts for testing.

```sh
uv run surftype train TRAIN_DIR ANOTHER_TRAIN_DIR --holdout TEST_DIR
```

Use your own recording directories in place of those arguments. Compare the baseline and personal character
and word error rates. To enable a model, set `personal_key_model_path` in the `[recognition]` section of
`~/.surftype/config.toml` to the reported path, then restart. Each run creates a separate local file.
Real personalized accuracy is untested. See [synthetic results](TESTING.md#synthetic-held-out-results-2026-12-17).

### Experimental temporal detector

For recordings with timed key or tap labels, train the optional local PyTorch detector and compare on
separate prompts. A prompt alone cannot supply contact times.

```sh
uv run --extra train surftype train --temporal TRAIN_DIR ANOTHER_TRAIN_DIR --holdout TEST_DIR
```

Review tap precision, recall and text error rates. To try the model, set `detector = "learned"` and
`learned_model_path` to the reported NPZ path in `[recognition]`, then launch with
`uv run --extra train surftype`. Set `detector = "rule"` to return to the default. No weights are bundled.
The detector has only been evaluated on synthetic data.

Documentation: [PROJECT_SPEC.md](PROJECT_SPEC.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [RESEARCH.md](RESEARCH.md) ·
[TESTING.md](TESTING.md) · [AGENTS.md](AGENTS.md)
