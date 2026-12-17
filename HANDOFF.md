# HANDOFF — current state (keep this current)

_Last updated: 2026-12-17 (during M1/M2 implementation)._

## Current milestone
M1 (camera + tracking) and M2 (rule-based invisible keyboard) are being implemented in parallel, along with the
session, assistant, audio and UI skeleton. M0 is complete and pushed (`main` @ initial commit).

## Completed
- M0: environment inspection, research (RESEARCH.md), architecture (ARCHITECTURE.md), contracts in
  `src/surftype/core/`, spec and docs, public repo https://github.com/yoonmax/surftype with topics.

## In progress (uncommitted work packages)
| WP | scope | files |
|---|---|---|
| WP1 | camera sources, MediaPipe tracker, runtime Pipeline, recorder, CLI | camera/, tracking/, app/runtime.py, training/recorder.py, cli.py |
| WP2 | simulator, calibration, tap detector, key mapper, gestures, decoder, eval | sim/, recognition/, controls/, decoding/, eval/, scripts/sim_benchmark.py |
| WP3 | session, Ollama client, `say` speaker, web UI | app/session.py, assistant/, audio/, ui/ |

## Next actions
1. Integrate WP1–WP3 (factories wired in `app/runtime.py`), run the full test suite, commit M1/M2.
2. Ask the user to run hardware checks H1/H2 (TESTING.md) and record a labelled session.
3. Install Ollama + pull `qwen3.5:4b` (user approval), verify the answer loop; BlackHole for glasses audio (H4).

## Known blockers (need the user)
- Camera / Screen Recording permission for the user's terminal app (agent shell cannot grant or use it).
- Confirm Meta Adventurer supports WhatsApp POV video calls; second WhatsApp account on the Mac.
- Ollama and BlackHole installs (BlackHole requires admin password).
- Meta Wearables DAT does not list Adventurer; iPhone app path also needs full Xcode installed.

## Setup / launch / test
```bash
cd ~/Developer/surftype
uv sync                    # Python 3.12 venv
uv run surftype doctor     # environment checklist
uv run surftype            # app + local UI at http://127.0.0.1:8765
uv run pytest -q
```

## Hardware verification status
Nothing verified on the glasses yet. MediaPipe inference verified on this Mac (CPU). Webcam not accessible from the
agent shell.

## Important decisions
See ARCHITECTURE.md §10 (D1–D8).

## Decisions awaiting the user
- None blocking code. Hardware steps above are required for M3/M5 verification.
