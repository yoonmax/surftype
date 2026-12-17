# SurfType Architecture

Status: living document. Interfaces here are contracts; change them only together with every consumer.
Canonical requirements: [PROJECT_SPEC.md](PROJECT_SPEC.md). Research basis: [RESEARCH.md](RESEARCH.md).

## 1. Pipeline

```
FrameSource ──Frame──▶ HandTracker ──HandFrame──▶ RecognitionEngine ──KeyCandidates──▶ Session ──▶ TextDecoder
 (webcam,               (MediaPipe,                (calibration, drift,      │ ControlEvent        │
  file replay,           One Euro smoothing,        tap detector, key        ▼                     ▼
  screen/WhatsApp)       handedness, gap fill)      mapper, gestures)     submit ──question──▶ LLMClient ──answer──▶ Speaker
                                                                                               (Ollama, local)      (macOS `say`,
                                                                                                                     BlackHole → call → glasses)
                    every stage publishes on the EventBus ──▶ local web UI (aiohttp, 127.0.0.1) + recorder
```

* **Contracts** live in `src/surftype/core/`: `types.py` (data), `interfaces.py` (Protocols), `events.py` (bus topics),
  `layout.py` (shared mathematical QWERTY layout), `config.py` (typed config, `~/.surftype/config.toml`), `serialization.py` (recording format).
* Hand, control, tracking and calibration enums use Python 3.12 `StrEnum`. Their wire values are unchanged.
* Stages never import each other's implementations. `app/runtime.py` wires them through factories:
  `camera.make_source(cfg)`, `tracking.make_tracker(cfg)`, `recognition.make_engine(cfg)`,
  `decoding.make_decoder(cfg)`, `assistant.make_llm(cfg)`, `audio.make_speaker(cfg)`, `app.session.SurfSession(...)`.
* The recognition engine never sees pixels, only landmark streams. It can be developed and evaluated
  entirely from recordings and from the synthetic hand simulator (`sim/`), so it does not depend on WhatsApp,
  a particular camera, or the assistant.
* The LLM receives only the submitted, decoded question. It never sees frames.

## 2. Threads and timing

| thread | does | queue policy |
|---|---|---|
| capture (per source) | pulls frames from the device/OS, rejects duplicates (thumbnail diff), stamps `t_capture`, `seq` | single-slot "latest frame" for live sources (stale frames dropped and counted); blocking FIFO for replay |
| processing | tracker → engine → session.handle_* ; publishes `hands`, `tap`, `keys`, `control`, `text` | runs as fast as frames arrive |
| assistant worker | Ollama streaming request | one in-flight question |
| speech worker | `say` subprocess queue; interrupt kills current process | FIFO, cleared on interrupt |
| UI (asyncio) | aiohttp server; WebSocket telemetry ≤ 30 Hz; JPEG preview ≤ `ui.preview_fps` | drops if the client is slow |
| stats (2 Hz) | unique FPS, processing FPS, latency percentiles, tracking/calibration/audio/LLM status → `stats` topic (includes `engine_debug` for the optional keyboard overlay and `tap_latency_ms` percentiles) | |

Latency definitions (reported in `stats` and TESTING.md):
`capture→landmarks` = `HandFrame.t_processed − Frame.t_capture`; `tap latency` = `TapEvent.t_detected − TapEvent.t`;
`answer latency` = first answer chunk − submit; `speech latency` = speech start − answer done (or first sentence).

## 3. Camera sources (`camera/`)

All implement `FrameSource`. Each returns unique frames only, and keeps `seq` strictly increasing.

* The live UI defers opening the camera or screen until Start or Calibrate. Stop closes live capture, clears
  the preview and recognizer state, and stops recording. A source generation counter discards in-flight reads.
  Headless capture, preview, recording and replay are explicit CLI actions.
* `webcam.py`: OpenCV AVFoundation backend. Background reader thread, latest-frame slot, reconnect with backoff,
  optional mirror and rotate. Needs macOS Camera permission for the terminal app.
* `video_file.py`: replays a file using its own timestamps (`CAP_PROP_POS_MSEC`), either paced in real time or as fast
  as possible (`is_live=False`, nothing dropped). Use it for glasses footage imported for development and training.
* `screen.py`: ScreenCaptureKit (`pyobjc`) capture of a single window owned by `camera.screen_app` (default WhatsApp),
  selected by `camera.screen_window_id` (CLI `--window-id`) or a unique `screen_window_title` substring.
  The exact app name must match. Reconnect stays pinned to the same process and window. `screen_crop` can
  restrict the delivered pixels to the video area. It requests 30 FPS at native resolution. SCK reports idle (unchanged) frames,
  and these are not delivered. Fallback: a `screencapture -l <windowID>` loop, at low FPS and flagged as such in stats.
  Needs macOS Screen Recording permission. This is the pjchess transport, upgraded from about 1 screenshot/s to a
  continuous stream.
* Duplicate detection: mean absolute difference of a 64×36 grayscale thumbnail below `camera.dedup_threshold`.
  Video-call renderers often repaint identical frames, so "unique FPS" is the honest measure.

## 4. Hand tracking (`tracking/`)

* MediaPipe Tasks `HandLandmarker` (mediapipe ≥ 0.10.20 / 1.x API), `RunningMode.VIDEO`, 2 hands. Timestamps are
  strictly increasing integer milliseconds derived from `t_capture`. The model `hand_landmarker.task` (Apache-2.0) is
  downloaded on first run to `~/.surftype/models/` and never committed.
* Output per hand: image landmarks (normalized) and world landmarks (metres, hand-centred), each smoothed with a
  One Euro filter per coordinate (`tracking.smoothing_*`). Tracked observations also carry `raw_image` and optional
  `raw_world` (21×3 metres before filtering). Explicit local landmark recordings preserve both. The additive
  version-1 field is absent on predictions and older recordings, which retain the smoothed-only path.
* Handedness: the model label, made stable by frame-to-frame continuity (matching hands by nearest wrist), with a
  position fallback by `tracking.view` (`facing`: the user's left hand appears on the image right; `egocentric`: on
  the image left), plus a manual `handedness_swap`. Never two hands with the same label in one frame.
* Gap fill: a hand missing for up to `max_gap_s` is reported as its last observation with `tracked=False`.
  Recognition ignores untracked observations for tap onset, but the hand keeps its calibration.
* `TrackingState`: no_hands / one_hand / tracking / degraded (mean score < 0.6, or landmark jitter above threshold).

## 5. Recognition (`recognition/`, `controls/`): the core

The baseline is fully rule-based and interpretable. The learned detector (Milestone 4) plugs in behind the same
`RecognitionEngine` interface (`recognition.detector = "learned"`).

### 5.1 Per-hand geometry, computed every frame from one `HandObservation`

* `palm_width_w` = ‖world[5] − world[17]‖ (index MCP to pinky MCP, metres). All 3D distances are divided by it.
* Palm plane (world): points wrist 0, index MCP 5, pinky MCP 17. Normal `n = (w5 − w0) × (w17 − w0)`, flipped for
  the right hand in the camera's right-handed coordinate system and checked against the resting pose so that `n` always points **dorsally** (toward the back of the hand / away from the table).
* Image palm frame (2D, pixels = normalized × frame_size): anchor `A` = mean of image[5, 9, 13, 17];
  forward axis `ŷ` = unit(image[9] − image[0]) (wrist → middle MCP, i.e. "away from the user");
  lateral axis `x̂` = (−ŷ_y, ŷ_x) so that +x points to the user's right. Scale `pw_img` = ‖image[5] − image[17]‖ in pixels.

### 5.2 Calibration (no markers)

`start_calibration()` → COLLECTING. Both hands (or one) must be visible, tracked, not fists, and still
(all smoothed palm-relative fingertip speeds < 0.15 `pw_img`/s) for `calibration_still_s`. Then, per hand, store:

* `A0`, `ŷ0`, `x̂0`, `pw_img0`, `palm_width_w0`.
* Rest vector of each finger: `r_f = tip_f − A0`, expressed in the palm frame (x̂0, ŷ0) and divided by `pw_img0`.
* **Key pitch** in palm-frame units: `pitch = mean lateral spacing of adjacent fingertips (index…pinky) at rest`
  (≈ 1 key). Sanity-clamp to [0.18, 0.45] palm widths, otherwise fall back to 0.3.
* **Foreshortening** `fy`: the ratio of projected lateral to forward scale after compensating for the assumed
  resting palm pitch (`desk_pitch_rad`, 0.2 radians). It corrects the forward axis when the camera views the desk obliquely (a facing laptop webcam). Clamp to [1, 4].
* The home key of each finger: left pinky `a`, ring `s`, middle `d`, index `f`; right index `j`, middle `k`, ring `l`,
  pinky `;`; both thumbs `space`.

Auto-calibration: if `recognition.auto_recalibrate` is set and the engine is UNCALIBRATED, it calibrates on the first
qualifying stillness. Re-anchoring while CALIBRATED: whenever a hand rests still on the home row for ≥ 1.5 s and all
its fingertips are within 0.5 key of their rest positions, the drift anchor is refreshed. This compensates for drift.

The offline `calibrate` command replays unlabelled or labelled handframes through this same calibration path.
It uses the rule detector without personal weights so it works before training. It prints per-hand counts,
first readiness and final calibration status only. It never opens a source, starts the assistant, prints prompt text
or applies a recording's camera geometry to a new session.

### 5.3 Drift and head motion

* Per hand, a baseline anchor `B(t)` = EMA of `A(t)` with time constant `drift_time_constant_s`. It is not updated
  while any finger of that hand is mid-press.
* Each frame, the current palm frame (ŷ, x̂, pw_img) is used instead of the calibration frame. Camera rotation and
  zoom (head motion with glasses) therefore cancel. Hand translation relative to the slowly moving baseline remains,
  and that is the reach toward non-home keys.

### 5.4 Tap detector (rule-based baseline)

Per finger (index…pinky, and thumb as `space`), three channels are computed each frame:

1. `h3` **height**: height along the smoothed desk normal relative to the mean of the four knuckles,
   in palm widths. Blend the tip (75%) with the adjacent joint (25%) to reduce isolated landmark noise. It decreases
   when the finger presses down. When available, use 70% raw and 30% filtered height for press timing. This
   preserves brief peaks through the detector's own low-pass filter. Use filtered landmarks for aim and posture.
2. `flex` **flexion**: the sum of the angles at MCP, PIP and DIP, from world landmarks (radians). It increases on
   a press.
3. `d2` **2D dip**: the tip's forward coordinate in the image palm frame minus its rest value, divided by pw_img
   (projected motion; inKey's `relY`).

**Press depth** is a smoothed weighted mean of signed changes from idle baselines, in palm widths.
Default h3/flex/dip weights are 1/0/0.6. Flexion stays available as a feature but reach contaminates it.
The 2D channel changes sign with camera angle. Quiet-frame absolute deviations set noise floors for peak
prominence and velocity. Defaults are 0.074 palm widths and 0.52 widths/s, scaled by `thumb_threshold_scale`
for thumbs. The detector measures prominence over a trailing 250 ms window. For each hand, the median
standard deviation of five distal bone lengths over 10–20 frames must stay below `max_bone_jitter` (0.075
palm widths). Measure lengths before smoothing when possible so filtering cannot mask unstable estimates.
Excessive jitter interrupts presses and calibration. `engine_debug.hands` reports this state.

State machine per finger (adapted from inKey's TapDetector and 0Keys' press state machine, re-implemented):

```
IDLE ──v > v_on──▶ PRESSING (record onset time and frame)
PRESSING: track peak depth P and t_peak
  ├─ depth falls ≥ tap_rebound_fraction·P after the peak, and P ≥ depth_on  ─▶ CANDIDATE(t = t_peak)
  ├─ elapsed > tap_max_duration_s                                              ─▶ IDLE (slow motion / rest; reject)
  └─ hand untracked                                                            ─▶ IDLE
CANDIDATE is held in a per-hand coupling buffer for 70 ms (100 ms for thumb isolation), then resolved:
  sympathetic suppression: within ±60 ms on the same hand, keep the strongest tap;
  drop others whose P < sympathetic_ratio · P_max (neighbouring fingers co-move).
  The refractory period `tap_refractory_s` applies per finger.
```

`v_on` and `depth_on` are adaptive: `max(config minimum, tap_noise_k · σ)`. Confidence = a logistic function of the
margin of `P` over `depth_on` and `v` over `v_on`. TapEvent.features carries `P`, `v`, the per-channel depths,
duration and hand speed, for the learned model and for debugging.

#### Optional learned detector

With `recognition.detector = "learned"`, the same engine uses a per-hand temporal detector and a shared
local model. Both fitting and inference call the same window builder after calibration, validity checks and
gesture suppression. It discards incomplete windows, missing observations and gaps longer than 100 ms.
Each 15-sample window is resampled at 30 Hz. Contact is sample 10 (zero-based), leaving four samples for
release. Each finger supplies changes in height, flexion and projected dip plus height and dip relative to
the hand mean. A shared Conv1D (16 channels, kernel 3) and GRU (12 hidden units) produce five sigmoid scores,
one per finger. Scores are model outputs, without a probability calibration guarantee.

A candidate needs a local maximum of at least 0.90, positive descent and rebound, and sufficient motion
across multiple samples. Average the height changes before and after contact, combine with projected dip
using weights 1 and 0.6, and require 80% of the rule detector's minimum depth and half its minimum velocity.
Apply the shared refractory, multi-finger and thumb checks. Aim estimation, key distributions and all control
events use the existing pipeline. The model is optional. A missing or invalid configured model fails visibly.

### 5.5 Key mapping (TouchInsight-style probabilistic)

* Layout (`core/layout.py`): QWERTY key centres in key-pitch units. The `a` key is at (0, 0); `+x` points
  right, `+y` points away from the user. Home row y=0: `a s d f g h j k l ; '` at x = 0…10. Top row y=1:
  `q w e r t y u i o p [ ]` at x = −0.25…10.75. Bottom row y=−1: `z x c v b n m , . /` at x = 0.5…9.5.
  Number row y=2: `1…0 - =` at x = −0.75…10.25. Enter is at (11.5, 0). Space is a thumb-only virtual key.
* Standard touch-typing finger assignment (left pinky `q a z 1`; ring `w s x 2`; middle `e d c 3`; index
  `r f v t g b 4 5`; right index `y h n u j m 6 7`; middle `i k , 8`; ring `o l . 9`; pinky `p ; / [ ' ] 0 - = enter`).
* Tap offset (key units): `o = M · (aim − (B(t) + R_f))`. Here `R_f` is the finger's rest vector mapped into the
  current palm frame, and `M` converts pixels to key pitches (lateral: `1/(pitch·pw_img)`; forward:
  `fy/(pitch·pw_img)`).
* Compensate for one frame of depth smoothing (up to 40 ms) when estimating contact. Take the median
  offset of the three pre-contact samples closest to 95 ms before contact. In each sample subtract 85% of
  the median non-striking fingertip displacement to cancel shared camera movement while retaining palm reach.
* Likelihood for key k typed by finger f: `log N(o; μ_k − home_f, Σ_k)`. The default `Σ = key_sigma²·I`; a fitted
  personal model may replace μ and Σ per (hand, finger, key). Other same-hand keys not assigned to the finger receive
  `other_finger_logprob` on top of their spatial likelihood (this models finger-identification error). Results are
  normalised with logsumexp. The top candidates (log p > −12) are returned as `KeyCandidates`.
* A thumb tap gives `space` with log p ≈ 0.
* Personalised key model: `recognition/personal.py` fits μ and Σ (shrunk toward the defaults) from labelled taps
  and saves them as JSON under `~/.surftype/models/`.

### 5.6 Gestures (`controls/gestures.py`), emitted as `ControlEvent` by the engine

* `curl(hand)` = mean over index…pinky of ‖world[tip] − world[0]‖ / ‖world[9] − world[0]‖. A fist has a low curl.
  The threshold is `gestures.fist_curl_threshold`, tuned in `sim/` and on recordings.
* Both fists held for `submit_hold_s` → SUBMIT (once, then the hands must open before it can re-arm).
* Right fist only, held `backspace_hold_s` → BACKSPACE, repeating every `backspace_repeat_s` while held.
* Left fist only, held `clear_hold_s` → CLEAR.
* No taps are detected while either hand is in a fist, or for 0.3 s after one opens. Typing never produces a held
  fist, so normal typing cannot trigger these.
* Development controls: the UI buttons and hotkeys go through `AppController.command()` and follow the same path.

## 6. Decoding (`decoding/`)

* Lexicon: the top `decoder.lexicon_size` English words from `wordfreq` (Apache-2.0 code; data CC BY-SA 4.0,
  attributed in THIRD_PARTY_NOTICES.md), filtered to `[a-z']+`, stored as `log10` frequencies in
  `~/.surftype/cache/`. A character trie supports the beam search.
* Word decoding: taps between spaces form one word. Beam search over the trie, scored as
  `Σ log p(char | tap) + lm_weight·log P(word) + literal_bonus·[word == raw]`. Edit operations: skip a tap (false
  tap, `insertion_penalty`) and insert a letter with no tap (missed tap, `deletion_penalty`, at most 1 per word).
  Only candidate letters advance the trie. A word must match at least one observed letter.
* OOV: if the best dictionary word scores below the raw literal string (`Σ best log p` plus an OOV penalty) and
  `allow_oov_literal` is set, the literal string is kept. Text is never invented without typing evidence: every
  output letter is backed by a tap, apart from at most one penalised insertion per word.
* `TextState.raw` is the per-tap argmax string. `corrected` holds the committed decoded words plus the current
  best partial. When the margin between the top two hypotheses is below `ambiguity_margin`, the word is marked
  `ambiguous`, and `TextState.alternatives` tracks the first unresolved word, even after further typing. CONFIRM selects
  the first option and REJECT selects the second. Submission waits for all ambiguities to be resolved and a new submit.
* Punctuation: `, . / ; '` taps whose best candidate has probability > 0.6 at the end of a word are emitted
  literally after the word.
* An optional LLM sentence repair at submit (`assistant.correct_question_with_llm`) produces a third, separately
  displayed string. The raw and corrected strings are always preserved.

## 7. Session, assistant and audio (`app/session.py`, `assistant/`, `audio/`)

* `SurfSession` owns the decoder, the conversation history, the submit flow and the speech triggers. Partial text
  is never sent to the LLM. Submit = `decoder.finalize()` → check for unresolved ambiguity → publish `question` → stream the answer from the LLM →
  speak it sentence by sentence as the chunks arrive (lower perceived latency).
* The run command can start an app-owned `ollama serve` on the default loopback port with
  `OLLAMA_NO_CLOUD=1`. Disable via `assistant.auto_start_ollama = false`. A running service remains under
  its owner's control. The client only accepts loopback HTTP endpoints, rejects cloud model tags, and
  bypasses proxies and redirects. The stats thread checks assistant and audio availability every five seconds.
* `assistant/ollama.py`: an HTTP client for the Ollama REST API (`/api/chat`, streaming) using the standard
  library or aiohttp. No API keys. The system prompt asks for short spoken answers. History is kept to
  `keep_context_turns`.
* `audio/say.py`: macOS `say` with `-v voice -r rate`, and `-a <device>` to route to "BlackHole 2ch" (WhatsApp
  microphone → call → glasses speakers). It can optionally mirror playback to the local output. Interrupting kills
  the process and clears the queue; `repeat_last` is supported. Earcons use `afplay` with system sounds.
* Feedback isolation: SurfType never records audio. When speech is routed into a call through BlackHole, the call's
  audio returning from the glasses is not captured by SurfType, so there is no feedback loop into recognition.

## 8. UI (`ui/`)

A loopback-only aiohttp server with same-origin browser checks at `127.0.0.1:{ui.port}`. It serves static HTML, CSS and JS, a WebSocket for telemetry and
commands, and `/preview.jpg` frames. The browser draws the landmark and keyboard overlays on a canvas from JSON
(normalized coordinates), so overlays cost the pipeline nothing. It is used for setup, debugging and training;
normal use needs no screen.

## 9. Training and evaluation (`training/`, `eval/`, `sim/`)

* The recording format is defined in `core/serialization.py`. Recordings are always local
  (`~/.surftype/recordings/`) and git-ignored.
* `uv run surftype train TRAIN_DIR... --holdout TEST_DIR...` replays each recording independently with a fresh
  rule engine and no prior personal model. It never opens a camera or contacts the assistant. It rejects duplicate
  landmark files, shared train/test prompts and mixtures of marked synthetic and recorded data. Training creates a
  new randomly named JSON file under the local models directory, with no raw text or frames. Its optional
  held-out report compares mean CER and WER before and after fitting. Users opt into a model by setting
  `recognition.personal_key_model_path`. Invalid models fail visibly. The detector remains rule-based.
* Physical-keyboard label capture: the UI's training page records keydown timestamps in the browser (no global key
  logging). Each keystroke is aligned one-to-one to the nearest compatible tap (±120 ms), which gives (tap features, key)
  pairs.
* Blank-surface prompts: a known prompt text gives weak labels. Weighted edit distance aligns the detected
  key distributions to the prompt, skipping missed or extra presses. Require a compatible finger and a candidate
  for each match. Discard the alignment below 60% coverage of the longer sequence. Thumbs delimit words but
  do not train Gaussian key offsets. Timestamped labels take precedence over the prompt for fitting.
* `train --temporal` requires contact times. Annotated taps can specify the active finger. Keyboard labels
  use the QWERTY finger assignment. A space with unknown thumb side excludes both thumbs near that contact.
  Positives are within 40 ms of contact. The surrounding band out to 100 ms is ignored for the affected finger.
  Training uses weighted binary cross entropy and AdamW for eight epochs by default. The versioned NPZ
  contains only numeric parameters. Pickle loading is disabled. Check names, shapes, dtypes and finiteness
  before inference. PyTorch is imported lazily through the optional `train` extra. The comparison runs both
  detectors with the same decoder and without personal Gaussian adaptation to isolate the detector change.
* `sim/` is a kinematic two-hand simulator. It produces realistic 21-landmark world and image streams for typing a
  given text from a chosen camera view (`facing` / `egocentric`), with noise, dropouts, drift and head motion, and
  with ground-truth taps. Use it for regression tests and for tuning. **Synthetic accuracy is never reported as
  real-world accuracy.**
* `eval/metrics.py` covers CER, WER, WPM and tap precision/recall (±80 ms matching). `surftype eval <recording|sim>`
  prints a report.

## 10. Decisions log

| # | decision | why |
|---|---|---|
| D1 | Python 3.12 (uv-managed venv), not system 3.15 | MediaPipe, PyObjC and torch wheels are reliable on 3.12 |
| D2 | Rule-based recognition first, learned second | interpretable baseline; no public pretrained weights exist (RESEARCH.md) |
| D3 | Recognition is landmark-only; no raw pixels | fast and testable from recordings; revisit if accuracy plateaus (pixel crops near fingertips for contact) |
| D4 | WhatsApp call + ScreenCaptureKit for glasses video | Meta Adventurer is not listed as supported by the Wearables Device Access Toolkit; a WhatsApp call needs no SDK and no paid account |
| D5 | Local web UI (aiohttp) instead of Qt | light dependency; the browser renders overlays; no build step |
| D6 | wordfreq lexicon | free, attributable licence; no network needed at runtime |
| D7 | Ollama for answers, separate from typing decoding | spec: the LLM only sees submitted questions |
| D8 | Fist-hold gestures for submit, backspace and clear | very unlikely during typing; distinct in landmarks; configurable |
