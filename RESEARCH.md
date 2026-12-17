# Research Findings

Compiled 2026-12-17 (Milestone 0). Confidence labels: **documented** (primary source), **third-party** (retailer,
blog or search snippet), **unverified** (could not confirm), **verified-here** (tested on this machine).

## 1. Development environment (verified-here)

| item | value |
|---|---|
| Mac | Apple M4 Pro, 14 cores, 24 GB RAM, ~470 GB free |
| OS | macOS 26.7.3 (arm64) |
| Python | system 3.15.2; project uses a uv-managed **3.12** venv (MediaPipe, PyObjC and torch wheels are solid there) |
| Tools | uv, Homebrew, git, gh (authenticated as `yoonmax`), ffmpeg, Swift (Command Line Tools only, no full Xcode) |
| Apps | WhatsApp installed. Ollama **not** installed. BlackHole **not** installed |
| MediaPipe | 1.4.0 (Tasks API only; legacy `mp.solutions` is gone). Hand Landmarker float16 model loads on CPU/XNNPACK |
| Permissions | The agent shell has **no Camera / Screen Recording permission**. Live capture must be verified by the user from their own terminal |

Consequences: building the iPhone companion app needs full Xcode (free) to be installed. Ollama and BlackHole need
user-approved installs (BlackHole asks for an admin password).

## 2. Meta Adventurer glasses

* Product page: https://www.meta.com/ai-glasses/meta-glasses/adventurer/. The page could not be read by our tools
  (only its title was returned). **Unverified** from Meta.
* Camera (third-party, UK retailers Currys/EE): 12 MP ultra-wide, ~100° FOV; video at 3K@30, 1080p@30/60 and
  720p@120. That is capture spec, **not** what reaches a video call or SDK stream.
* WhatsApp/Messenger POV video calling: Meta's help article documents it for its glasses line (tap "Glasses" during
  a call, or double-press the capture button to switch). Adventurer-specific support is **unverified** and must be
  checked by the user on the device.
* **Meta Wearables Device Access Toolkit (DAT)** (https://developers.meta.com/wearables/,
  https://github.com/meta/meta-wearables-dat-ios, Android: https://github.com/facebook/meta-wearables-dat-android):
  * The supported-device list in the docs names Ray-Ban Meta (Gen 1/2) and Meta Ray-Ban Display, and the FAQ
    snippet also names Oakley HSTN and Vanguard. **Adventurer is not listed** (documented absence as of this research).
  * Status: developer preview per the README. A FAQ snippet mentions a 1.0 rollout from 2026-09-30 (third-party,
    unverified). Stream resolution and FPS are not documented. Audio: "synchronized PCM audio through Camera Stream
    (experimental)".
  * It requires a Meta developer account and organisation registration. Whether a free Apple personal team can
    sideload a DAT app is **unverified**.
* **Decision (D4):** the Mac prototype uses the pjchess transport (WhatsApp video call → Mac), which needs no SDK and
  no paid account. DAT is re-evaluated if Meta lists Adventurer.

## 3. pjchess (https://www.reverse.dev/pjchess), architecture reference

Third-party write-up. No public repository or licence was found, so **no code is reused**.

* The glasses join a WhatsApp video call with a second WhatsApp account on the Mac. A double-tap on the capture
  button shares the POV camera.
* Frames: `screencapture -x -o -l <windowId>` saves a JPEG (2576 px) about once per second, or every 3 s. That is far
  too slow for typing. **SurfType instead streams the WhatsApp window through ScreenCaptureKit at up to 30 FPS**, with
  duplicate-frame rejection and real unique-FPS measurement.
* Audio back: `say -a "BlackHole 2ch" …`, with BlackHole selected as WhatsApp's call microphone, so the speech plays in
  the glasses speakers. SurfType adopts this routing (`audio.output_device = "BlackHole 2ch"`).
* BlackHole (https://github.com/ExistentialAudio/BlackHole) is GPL-3.0, free, and installed via its .pkg or Homebrew.
  SurfType only *uses* it as an audio device (no linking or redistribution), so its GPL does not affect SurfType's
  licence.

## 4. inKey (https://github.com/Mr-vero/inKey). MIT, Kotlin/Android + Python trainer

Licence: MIT (`LICENSE`, © 2026 Irvan Smith). It bundles the MediaPipe model (Apache-2.0) and Norvig word lists
(underlying data licence unverified; **not reused**). Its code could be reused with the notice, but SurfType
**re-implements** the ideas in Python instead of copying (different language and architecture), and credits inKey in
THIRD_PARTY_NOTICES.md.

* MediaPipe Hand Landmarker, LIVE_STREAM, 2 hands, confidences 0.5, strictly increasing timestamps.
* Tap signal: `relY = tip.y − mean(palm landmarks 0,5,9,13,17).y`, smoothed velocity, press velocity 0.22 view-h/s,
  stop 0.08, min dip 0.010, max press 250 ms, finger cooldown 200 ms, hand cooldown 120 ms. The key is taken from the
  **aim point at press onset**, not the landing point (adopted).
* One Euro smoothing on fingertips (min cutoff 1.2 Hz, β 0.01) (adopted; tuned).
* Per-letter axis-aligned Gaussian tap likelihood (σ = 0.65 key) and word scoring of 0.7·ln(count) + Σ log-lik +
  0.4·ln(bigram) + a literal bonus (adopted, as beam search with edits, rather than an exhaustive scan).
* Weaknesses: keys are drawn on the phone screen (not a blank surface); translation-only calibration; thresholds in
  screen units; no finger identity in decoding; the learned model is not wired in.
* Learned model (trainer only): 15-frame windows of 2×(presence + 21×3) wrist-centred, scale-normalised landmarks;
  Conv1D(96)×2 → GRU(96) → tap sigmoid + 28-way key softmax; ±60 ms labels from keystrokes. **This is our template
  for the M4 learned detector.**

## 5. 0Keys (https://github.com/lilithCode/0Keys)

**No licence file** (grep-verified), so the code is all rights reserved. **Ideas only, no code.**

* Four-corner homography calibration onto a blank table (requires clicking corners). SurfType calibrates from hand
  posture instead, with no corners.
* Press state machine: start, peak, rebound to ≤ 45 % of the peak; noise-adaptive thresholds; positions normalised
  by palm width; rival-finger suppression when a neighbour's peak is > 85 % (adopted conceptually as sympathetic
  suppression).
* Fixed home-row finger map, thumbs for space only (same as ours). A personal nearest-neighbour motion classifier
  (16 resampled points) is also included. No accuracy claims.

## 6. Papers

| work | method | results | public artefacts |
|---|---|---|---|
| **TypeNet** (Maman et al., WACV 2022) | single camera; classifies hand configuration over time; trains on physical-keyboard video, then self-refines on flat-surface video (weak supervision); language-assisted decoding | snippet: 93.5 % char accuracy for known users, 85.7 % for unseen users (unverified; the PDF returned 403 to our tools) | github.com/benadar293/typeNet is **"Coming soon!"**, has no licence, weights or data. Dataset "TypingHands26" is mentioned but no download link was found. **Not available** |
| **StegoType** (UIST 2024) | egocentric headset hand tracking → deep model + end-to-end text decoder; diverse training data for drift and occlusion | 42.4 WPM, 7 % UER online (n=18) | PDF and video only. No code or data |
| **TouchInsight** (arXiv 2410.05940) | 41-frame windows of 10 fingers × 3 keypoints; TransformerXL finger ID (11-way incl. blank, CTC+CE); per-frame 2D Gaussian contact location trained with β-NLL; decoding = LM prior × ∫ sensing Gaussian × key Gaussian (closed form ρ = N(μ_H; μ_y, Σ_H+Σ_y)); beam 20, 6-gram char LM + word trigram | touch F1 0.99, finger-ID F1 0.96, 37 WPM, 2.9 % UER | No code |
| **Sensors 26(4):1087** (2026) | word-level contactless QWERTY: MediaPipe, 3-segment temporal split, direction-aware displacement features, multi-prototype nearest neighbour with online updates | single user: 200 words 78 % → 96 % after 4 passes; flat-surface transfer 62 → 80 % | No code. A possible later **complementary word-shape signal** for frequent words |

Other leads (not yet reviewed in depth): Meta's "Decoding Surface Touch Typing from Hand Tracking" (UIST 2020);
arXiv 2309.00174 (two-stage landmark → keystroke on an AR headset); a CVPR 2026 single-RGB fingertip-contact
supplement. None had code links.

**No pretrained typing-recognition weights are publicly available.** That justifies a rule-based baseline first,
followed by a personal model trained on the user's own data (D2).

## 7. Techniques incorporated into SurfType

1. Palm-plane–relative fingertip **height**, joint **flexion** and 2D palm-relative **dip**, fused with adaptive
   noise thresholds (inKey, 0Keys; extended to 3D world landmarks for viewpoint robustness).
2. Press/peak/rebound state machine with per-finger refractory and sympathetic-finger suppression (0Keys, inKey).
3. Aim-point key selection at press onset (inKey).
4. Per-key Gaussian likelihoods with a finger-assignment prior, normalised (TouchInsight/inKey), personalised by
   refitting μ and Σ from labelled taps.
5. Word-level beam search over a lexicon trie with edit operations (missed and false taps), a frequency prior and a
   literal bonus; ambiguity flagged rather than guessed (TouchInsight decoding, simplified).
6. Calibration from home-row resting posture, plus slow EMA drift tracking and re-anchoring at rest.
7. M4: Conv1D+GRU tap/finger model over landmark windows (inKey trainer), keystroke-aligned labels (±60–120 ms),
   and DTW/edit-distance weak labels from prompted blank-surface typing (TypeNet idea).
8. Later options: TouchInsight-style uncertainty head (β-NLL), and word-shape prototypes (Sensors 2026).
