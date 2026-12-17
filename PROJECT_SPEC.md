# SurfType — Project Specification (canonical)

> Turn any surface into a keyboard.

This is the canonical product specification. Other documents reference it rather than restating it. Changes to
requirements belong here.

## 1. Objective

SurfType lets the user type naturally on an entirely blank physical surface while wearing **Meta Adventurer** AI glasses
(Meta's own Gen 3 eyewear line, which is **not** Ray-Ban Meta, Oakley Meta, Meta Quest or Meta Ray-Ban Display).
The glasses camera observes the user's hands. SurfType recognises the typing movements, reconstructs the intended
text, sends the completed input to a local AI assistant, and speaks the answer through the glasses' speakers.

This must be a real, working application, not a concept, simulation or placeholder demo.

The experience requires none of the following: a physical, printed or projected keyboard; visible keys, markings,
outlines or stickers; extra wearable hardware; microphone dictation as a substitute for typing; or paid APIs or
subscriptions.

Identity: the app name is **SurfType**. The directory, repository, Python package and CLI are all `surftype`. The
GitHub repository is public at `github.com/yoonmax/surftype`. Tagline: "Turn any surface into a keyboard."

## 2. Hardware and environment

* Meta Adventurer glasses (product page: https://www.meta.com/ai-glasses/meta-glasses/adventurer/), an iPhone, and an
  Apple Silicon Mac (verified: M4 Pro, 24 GB, macOS 26). Project path: `~/Developer/surftype`.
* Never assume that Ray-Ban Meta or Quest capabilities apply to Adventurer. Always distinguish documented
  capabilities from capabilities verified on the user's hardware.

## 3. Cost (non-negotiable)

The project is free to develop and operate on the existing hardware. It may not use paid cloud AI, vision or TTS APIs;
paid databases or hosting; subscriptions or auto-converting trials; anything requiring a payment method; or the paid
Apple Developer Program. Local processing (Ollama or equivalent) is preferred. The application must not depend on
Claude Code or Codex at runtime. Make no purchases or enrolments.

## 4. Prior art to study and reuse responsibly

pjchess (glasses → WhatsApp call → Mac capture → TTS → BlackHole → glasses), 0Keys, inKey (MIT), TypeNet (WACV 2022),
StegoType (UIST 2024), TouchInsight, and Sensors 26(4):1087 (word-level motion), plus newer work. Findings, licences
and adopted techniques are recorded in [RESEARCH.md](RESEARCH.md). Never copy code without permission (respect each
licence), and never claim that weights or datasets exist unless verified.

## 5. Architecture requirements

A modular pipeline: camera input → video processing/stabilisation → hand landmarks → tap recognition → character and
word decoding → sentence reconstruction/correction → intentional submission → local AI → speech synthesis → audio to
the glasses. Every major component has a clear interface and can be replaced. Recognition must not depend on WhatsApp,
on a particular camera, or on a particular AI model. Details are in [ARCHITECTURE.md](ARCHITECTURE.md).

## 6. Camera integration

* **Primary prototype (macOS):** the glasses' live video arrives over a supported WhatsApp video call. The continuously
  updating video area is captured efficiently (ScreenCaptureKit, not repeated screenshot commands). Target 24–30 FPS
  where the source permits. Measure the *unique* frame rate, timestamp every frame, and handle latency, drops, resizing
  and disconnections. Never capture unrelated screen areas.
* **Secondary sources:** a built-in or external webcam, prerecorded video replay, and manually imported glasses footage.
* **Native:** investigate the Meta Wearables Device Access Toolkit (Adventurer support, free Apple account
  feasibility), and later a Swift/SwiftUI iPhone companion app. This must not take priority over working recognition.
* Use only supported, ordinary device features. Never bypass permissions, recording indicators or platform
  protections. Process only the user's own sessions, with explicit activation.

## 7. Invisible typing recognition (highest priority)

The surface stays blank. A virtual keyboard may exist mathematically, and may be visualised in an optional debug UI.

* **A. Hand tracking:** MediaPipe Hand Landmarker (or a demonstrably better free alternative). Two hands, joints,
  handedness, timestamped histories, confidence, wrist- and palm-relative coordinates, smoothing, occlusion recovery,
  and unreliable-tracking detection. Evaluate whether raw-image features are needed.
* **B. Calibration:** from natural home-row hand placement (hand size, finger spacing, wrists, palm orientation,
  surface geometry). No markers. Progress toward minimal calibration. Compensate for drift and changes in camera
  perspective.
* **C. Tap recognition:** a temporal detector that distinguishes intentional presses from ordinary motion (velocity,
  acceleration, joint angles, trajectories, press and release, palm-relative motion, multi-frame patterns, contact
  estimation, head motion, concurrent fingers, repeated letters, pauses). Build a rule-based baseline first, then
  compare learned models (TCN/GRU/LSTM). Account for monocular depth uncertainty.
* **D. Character recognition:** from virtual key location, the active finger, movement direction and magnitude, hand
  configuration, motion history and personal behaviour. At minimum: 26 letters, space and basic editing. Numbers,
  punctuation, capitals and controls follow incrementally.
* **E. Probabilistic decoding:** confidence-weighted candidates, beam search, word frequencies, dictionary
  autocorrection, lightweight LMs and context. Prefer deterministic, lightweight correction; use the local LLM for
  complex reconstruction. Keep raw and corrected text distinguishable. **Never silently invent text.** Ask for
  confirmation, or offer correction, when input is ambiguous.
* **F. Personalisation:** an optional training mode (prompts; physical-keyboard and blank-surface recordings;
  synchronised or weak labels; corrections; local retraining). Adapt pretrained models where possible. All training
  data stays local and is never committed.

## 8. Interaction model

Activate → look at the desk → home-row posture → type → reconstruct → **intentional submit** → local AI → spoken
answer through the glasses. Activation and submission are configurable. Use distinct gestures that normal typing
cannot trigger, plus a keyboard shortcut and on-screen control for development. Controls: start/stop, submit, clear,
backspace/undo, repeat, interrupt speech, and confirm/reject uncertain input. Partial text is never sent to the AI by
default.

## 9. Local AI assistant

Ollama (or equivalent), with the model chosen after checking memory, speed, quality, licence and storage. The model is
configurable, and no API keys are used. Supports conversational context, concise spoken answers, follow-ups and a
configurable length. The assistant receives only the recognised question. Do not use a vision LLM per frame.

## 10. Audio

On the Mac prototype: macOS TTS, BlackHole 2ch, WhatsApp audio routing, and direct Bluetooth where applicable.
Responses are queued automatically. Voice, rate and volume are adjustable; interrupt, repeat and optional earcons are
supported. Speech must never feed back into recognition. For the iPhone app, use native TTS with Bluetooth routing.
**Verify output on the glasses themselves.**

## 11. Control interface

A lightweight, professional macOS control UI for setup, debugging, training and monitoring. Style: minimal typography,
near-black charcoal, subtle teal or cool-blue accent, clean layouts and purposeful motion; no heavy gradients or
generic AI-dashboard look. Contents: live preview, landmark and keyboard overlays, tap indicators, raw and corrected
text, response history, current source, effective FPS, confidence, latency, tracking status, audio status, model
configuration, calibration and training modes, and start/stop. It is optional during normal use. Polish comes after
recognition works.

## 12. Stack

Python, OpenCV, MediaPipe, NumPy, PyTorch (training), Ollama, macOS TTS + BlackHole, Swift/SwiftUI (later iPhone app),
and a light local UI. Pin versions and keep setup reproducible. Avoid heavy frameworks and needless complexity.

## 13. Milestones

M0 research and feasibility · M1 camera and hand tracking · M2 basic invisible keyboard · M3 Meta glasses connection ·
M4 personalised model · M5 full AI and audio loop · M6 optimisation, polish, installation, iPhone investigation.
Every milestone ends runnable, with documentation updated, tests run, and a git checkpoint pushed. Status is tracked in
[ROADMAP.md](ROADMAP.md).

## 14. Testing and evaluation

Measure CER (before and after correction), WER, WPM, tap precision and recall, false and missed taps, camera and
processing FPS, end-to-end, AI and audio latency, and robustness to head motion and drift. Keep training and evaluation
data separate. Compare webcam, recorded glasses footage and live glasses footage, across surfaces, lighting and speeds.
Initial targets: reliable single letters, simple unseen sentences, ≥ 90 % corrected character accuracy in controlled
personalised tests, responsive recognition, and spoken answers through the glasses. Report every target as achieved,
missed or untested. **Never fabricate results.** Procedures are in [TESTING.md](TESTING.md).

## 15. Agents and interoperability

Development may switch between Claude Code (Studio framework) and OpenAI Codex. All project knowledge lives in
README.md, AGENTS.md, CLAUDE.md, PROJECT_SPEC.md, ARCHITECTURE.md, RESEARCH.md, ROADMAP.md, HANDOFF.md, TESTING.md and
CHANGELOG.md. HANDOFF.md is updated after every work package. Any assistant must be able to resume from AGENTS.md +
PROJECT_SPEC.md + HANDOFF.md. The application never depends on assistant runtime features.

## 16. Repository and Git

Public repo `yoonmax/surftype`, default branch `main`. Description: "A camera-powered invisible keyboard and wearable AI
assistant for typing on ordinary surfaces." Topics cover CV, hand tracking, ML, wearables, accessibility, Meta glasses
and HCI. Use the user's existing git identity. **No AI co-author trailers, "Generated with" footers or AI contributor
identities.** No force-push or history rewriting. Never commit personal recordings, training data, transcripts,
weights, secrets, `.env`, venvs, caches, device identifiers or personal assistant configuration. Inspect staged files
before every push. Maintain THIRD_PARTY_NOTICES.md. The README must be portfolio quality and must never present planned
features as working.

## 17. Privacy

SurfType recognises only the user's own intentional typing. No recognition of other people's typing, no credential
capture, no hidden recording, no permission bypass. Capture starts only on deliberate activation, there is a clear way
to stop it, and personal data stays local.

## 18. Deliverables

A working app launched with `surftype`; reproducible install; modular recognition engine; live glasses camera where
supported; personalised training; local assistant; spoken answers; professional UI; automated tests; benchmarks;
complete docs; a continuously updated handoff; and a public repo with meaningful history. The startup should
eventually need no manually launched helper scripts or services.

## 19. Usage-limit handoff

Checkpoint frequently. On an approaching usage limit or a handoff request: stop starting new work, finish or preserve
the current package (use a WIP branch if `main` would break), update HANDOFF.md, ROADMAP.md and the architecture docs,
check staged files for sensitive content, then commit and push using the user's identity, verify the remote, and give
resume instructions. The same applies when switching back from Codex.
