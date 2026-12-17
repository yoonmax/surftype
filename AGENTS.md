# AGENTS.md — instructions for any coding assistant (Codex, Claude Code, others)

## Start here
1. Read `HANDOFF.md` (current state, next actions), then `PROJECT_SPEC.md` (requirements), then `ARCHITECTURE.md`
   (interfaces and algorithms). `RESEARCH.md` explains why; `TESTING.md` says how to verify.
2. Continue from the current milestone in `ROADMAP.md`. Do not rebuild existing subsystems; preserve working behaviour.

## Environment
- Python 3.12 via uv: `uv sync` (add `--extra train` for PyTorch). Run everything with `uv run …`.
- App: `uv run surftype` (or `surftype` after `uv tool install --editable .`). Health check: `uv run surftype doctor`.
- Tests: `uv run pytest -q`. Lint: `uv run ruff check src tests`. Hardware tests are marked `hardware` and skipped by default.
- Personal data lives in `~/.surftype/` (config, models, recordings, cache) — never in the repo.

## Rules
- The highest priority is invisible-typing recognition quality. Polish is secondary.
- Contracts are in `src/surftype/core/` (types, interfaces, config, events, serialization). Changing one is an interface
  change: update `ARCHITECTURE.md` and all consumers in the same change.
- Stages talk only through those contracts and the event bus; no cross-stage imports of implementations.
- Free and local only: no paid APIs, cloud services, or subscriptions. The LLM (Ollama) receives only submitted questions.
- Never fabricate results. Synthetic (simulator) numbers must be labelled synthetic. Hardware claims need hardware evidence.
- Never commit recordings, training data, transcripts, model weights, secrets, `.env`, or assistant-personal config
  (`.claude/`, `.studio/`, `.codex/`). Check `git status`/`git diff --cached` before every commit.
- Git: use the user's configured identity. **No AI co-author trailers, no "Generated with …" footers.** No force-push,
  no history rewriting. Commit meaningful checkpoints at work-package/milestone boundaries; keep `main` runnable
  (use a `wip/<topic>` branch for broken intermediate states and record it in HANDOFF.md).
- Update `HANDOFF.md` after every completed work package and before starting another substantial one; record changes in
  `CHANGELOG.md`; update milestone status in `ROADMAP.md`.
- Respect third-party licences; record attributions in `THIRD_PARTY_NOTICES.md`. 0Keys has no licence: ideas only.
- Privacy: only the user's own deliberate typing; explicit activation; no hidden recording; no permission bypass.

## Layout
```
src/surftype/
  core/         contracts: types, interfaces, config, events, serialization
  camera/       FrameSource impls: webcam, video file, ScreenCaptureKit window (WhatsApp)
  tracking/     MediaPipe hand landmarker wrapper, One Euro smoothing, handedness
  recognition/  calibration, drift, tap detector, key mapper, personal key model, engine
  controls/     fist-hold gestures → ControlEvents
  decoding/     lexicon (wordfreq), trie, beam search, WordDecoder
  assistant/    Ollama client, optional LLM repair
  audio/        macOS `say` speaker, device routing (BlackHole), earcons
  app/          runtime (Pipeline / AppController), session (submit flow)
  ui/           local aiohttp server + static web UI
  training/     recorder, dataset/labels, learned models (M4)
  eval/         metrics, offline evaluation harness
  sim/          synthetic two-hand typing simulator (tests, tuning)
tests/          pytest suite
scripts/        benchmarks and utilities
```
