# Third-Party Notices

SurfType is MIT-licensed (see LICENSE). It depends on, downloads at runtime, or draws ideas from the following.

## Runtime dependencies (installed via pip/uv, not vendored)
| component | licence | use |
|---|---|---|
| MediaPipe (google-ai-edge/mediapipe) | Apache-2.0 | hand landmark detection |
| MediaPipe Hand Landmarker model (`hand_landmarker.task`) | Apache-2.0 | downloaded on first run to `~/.surftype/models/`; not redistributed |
| OpenCV (opencv-python) | Apache-2.0 | video I/O, image processing |
| NumPy | BSD-3-Clause | numerics |
| aiohttp | Apache-2.0 | local UI server |
| wordfreq (rspeer/wordfreq) | code Apache-2.0; data CC BY-SA 4.0 | English word frequencies for the decoder lexicon. Word frequency data © Robyn Speer and contributors, from wordfreq, licensed CC BY-SA 4.0 (https://github.com/rspeer/wordfreq) |
| PyObjC (ScreenCaptureKit, Quartz, AVFoundation bindings) | MIT | macOS window capture |
| PyTorch (optional `[train]` extra) | BSD-3-Clause | personal model training |

## External tools used, not bundled
| tool | licence | use |
|---|---|---|
| Ollama | MIT | local LLM runtime (user installs separately) |
| [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B) | Apache-2.0 | local model, downloaded separately via Ollama, no weights in this repo |
| LLM weights pulled via Ollama | per-model licence (see model card) | question answering; never committed |
| BlackHole 2ch (ExistentialAudio) | GPL-3.0 | virtual audio device used to route speech into a WhatsApp call; SurfType only selects it as an output device and does not link to or redistribute it |
| macOS `say`, `afplay`, ScreenCaptureKit | Apple system software | speech, earcons, window capture |

## Prior work (ideas, re-implemented; no code copied)
- **inKey** — © 2026 Irvan Smith, MIT License (https://github.com/Mr-vero/inKey). Palm-relative tap detection, aim-point
  key selection, Gaussian tap likelihoods with dictionary scoring, and the Conv1D+GRU trainer design informed SurfType's
  implementation. No inKey source is included.
- **0Keys** (https://github.com/lilithCode/0Keys) — no licence published; only general ideas (press/rebound state
  machine, rival-finger suppression) were considered; no code used.
- **pjchess** (https://www.reverse.dev/pjchess) — glasses → WhatsApp → Mac → `say` → BlackHole architecture.
- Research: TypeNet (Maman et al., WACV 2022), StegoType (UIST 2024), TouchInsight (arXiv:2410.05940),
  Sensors 26(4):1087 (2026). See RESEARCH.md.
