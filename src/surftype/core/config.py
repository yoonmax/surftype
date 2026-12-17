"""Configuration: typed defaults, overridden by a TOML file.

Lookup order: ``--config PATH`` > ``$SURFTYPE_CONFIG`` > ``~/.surftype/config.toml``.
All personal data (recordings, models, calibration, transcripts) lives under
``data_dir`` (default ``~/.surftype``), never inside the repository.

Each section is owned by one subsystem; add fields there, with defaults, and
mirror them in ``config.example.toml``.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class CameraConfig:
    source: str = "webcam"  # webcam | file | screen
    webcam_index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: float = 30.0
    file_path: str = ""  # for source = "file"
    file_realtime: bool = True  # replay at recorded speed (False = as fast as possible)
    file_loop: bool = False
    screen_app: str = "WhatsApp"  # for source = "screen": owning app of the window
    screen_window_id: int | None = None  # choose the exact call window from surftype sources
    screen_window_title: str = ""  # optional substring filter
    screen_crop: tuple[float, float, float, float] | None = None  # x, y, w, h (0-1) of window
    mirror: bool = False  # horizontally flip frames (selfie view)
    rotate: int = 0  # 0, 90, 180, 270 degrees clockwise
    dedup_threshold: float = 0.5  # mean abs pixel diff (0-255) on a thumbnail below which a frame is a duplicate


@dataclass
class TrackingConfig:
    model_variant: str = "float16"
    max_hands: int = 2
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    smoothing_min_cutoff: float = 1.5  # One Euro filter (Hz)
    smoothing_beta: float = 0.02
    smoothing_d_cutoff: float = 1.0
    max_gap_s: float = 0.15  # predict through dropouts shorter than this
    process_width: int = 0  # downscale frames to this width before tracking (0 = no resize)
    # Camera viewpoint, used to resolve/verify handedness from image position:
    #   "egocentric" (glasses / overhead, user's left hand appears on image left)
    #   "facing"     (laptop webcam facing the user, user's left hand appears on image right)
    view: str = "facing"
    handedness_mode: str = "auto"  # model | position | auto (model, corrected by position + continuity)
    handedness_swap: bool = False  # manual override if labels come out inverted


@dataclass
class RecognitionConfig:
    detector: str = "rule"  # rule | learned
    learned_model_path: str = ""
    calibration_still_s: float = 1.0  # hands must rest this long to calibrate
    auto_recalibrate: bool = True
    drift_time_constant_s: float = 4.0
    # Rule-based tap detector (units: palm widths, seconds). See ARCHITECTURE.md.
    tap_min_depth: float = 0.074
    tap_min_velocity: float = 0.52
    tap_max_duration_s: float = 0.35
    tap_refractory_s: float = 0.12
    tap_rebound_fraction: float = 0.4
    tap_noise_k: float = 3.0  # adaptive threshold = max(min, k * noise_sigma)
    sympathetic_ratio: float = 0.72  # suppress neighbour-finger taps below this fraction of the strongest
    key_sigma: float = 0.45  # default per-key Gaussian std (key pitch units)
    other_finger_logprob: float = -4.0  # prior penalty for a key not assigned to the finger
    personal_key_model_path: str = ""
    # --- detector internals added by the recognition work package (see recognition/tap_detector.py)
    calibration_still_speed: float = 0.15  # max fingertip speed (palm widths / s) counted as "still"
    reanchor_still_s: float = 1.5
    baseline_tau_s: float = 0.4  # idle-baseline time constant of the press-depth channels
    depth_weights: tuple[float, float, float] = (1.0, 0.0, 0.6)  # h3, flexion, 2D dip (flexion off: reach-contaminated in sim)
    flex_scale: float = 0.8  # radians of flexion -> palm-width-equivalent units
    coupling_hold_s: float = 0.07  # candidate hold for sympathetic suppression
    multi_finger_reject: int = 3  # this many fingers of one hand "tapping" together is not typing
    thumb_threshold_scale: float = 1.0  # relative to the minimum depth and velocity for other fingers
    max_bone_jitter: float = 0.075  # distal bone length variability (palm widths)
    desk_pitch_rad: float = 0.2  # assumed palm pitch (fingers down) while typing, used for the forward foreshortening
    rare_key_logprob: float = -3.0  # prior for digits / symbols versus letters


@dataclass
class GestureConfig:
    enabled: bool = True
    submit_hold_s: float = 0.8  # both fists held
    backspace_hold_s: float = 0.4  # right fist only
    backspace_repeat_s: float = 0.35
    clear_hold_s: float = 1.5  # left fist only
    fist_curl_threshold: float = 0.95  # mean fingertip-to-wrist / palm-length ratio below which a hand is a fist (sim: fist 0.75, typing 1.6)
    reopen_guard_s: float = 0.3  # no taps this long after a fist opens


@dataclass
class DecoderConfig:
    language: str = "en"
    lexicon_size: int = 50000
    beam_width: int = 32
    lm_weight: float = 0.6  # weight of log word frequency
    literal_bonus: float = 2.0  # bonus when hypothesis equals the raw argmax string
    insertion_penalty: float = -3.5  # skipping a (false) tap
    deletion_penalty: float = -4.0  # inserting a letter with no tap (missed tap)
    ambiguity_margin: float = 1.0  # log-score margin below which a word is "ambiguous"
    allow_oov_literal: bool = True
    oov_penalty: float = -8.0  # score offset of the literal (out-of-vocabulary) hypothesis
    max_alternatives: int = 4


@dataclass
class AssistantConfig:
    backend: str = "ollama"
    auto_start_ollama: bool = True  # launch a local-only child for the default server when absent
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:8b"
    max_answer_sentences: int = 3
    temperature: float = 0.4
    keep_context_turns: int = 6
    system_prompt: str = (
        "You are SurfType, a concise voice assistant. The user typed their question on an "
        "invisible keyboard, so it may contain small typos; infer the intended meaning. "
        "Answer in plain spoken English with no markdown, lists or code unless asked. "
        "Keep answers to at most {max_sentences} short sentences unless the user asks for more."
    )
    correct_question_with_llm: bool = False  # optional LLM sentence repair before answering
    connect_timeout_s: float = 3.0
    request_timeout_s: float = 60.0  # max silence between streamed chunks
    persist_history: bool = False  # keep conversation history in memory only unless set


@dataclass
class AudioConfig:
    backend: str = "say"  # say | none
    voice: str = ""  # macOS voice name, "" = system default
    rate_wpm: int = 190
    volume: float = 1.0  # 0-1, applied where the backend supports it
    output_device: str = ""  # "" = system default; e.g. "BlackHole 2ch" to route into a call
    also_play_locally: bool = False  # mirror speech to the default device when routing to a call
    earcons: bool = True
    earcon_tap_ack: bool = False  # short tick on every detected tap (off: noisy)
    local_device: str = ""  # device for the local mirror ("" = system default)


@dataclass
class UIConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8765
    open_browser: bool = True
    preview_fps: float = 15.0
    preview_width: int = 960
    telemetry_hz: float = 30.0  # max rate of 'hands' messages over the WebSocket


@dataclass
class SurfTypeConfig:
    data_dir: str = "~/.surftype"
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    # ----- paths -----------------------------------------------------------
    @property
    def root(self) -> Path:
        return Path(os.path.expanduser(self.data_dir))

    def path(self, *parts: str) -> Path:
        """``data_dir/parts...``, creating the parent directory."""
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_dir(self) -> Path:
        return self.path("models", ".keep").parent

    @property
    def recordings_dir(self) -> Path:
        return self.path("recordings", ".keep").parent

    @property
    def cache_dir(self) -> Path:
        return self.path("cache", ".keep").parent


def _merge(obj: Any, data: dict[str, Any], prefix: str = "") -> None:
    valid = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in valid:
            raise ValueError(f"Unknown config key: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"Config section {prefix}{key} must be a table")
            _merge(current, value, f"{prefix}{key}.")
        else:
            if isinstance(value, list):
                value = tuple(value)
            setattr(obj, key, value)


def default_config_path() -> Path:
    env = os.environ.get("SURFTYPE_CONFIG")
    if env:
        return Path(env).expanduser()
    return Path("~/.surftype/config.toml").expanduser()


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> SurfTypeConfig:
    cfg = SurfTypeConfig()
    p = Path(path).expanduser() if path else default_config_path()
    if p.exists():
        with p.open("rb") as fh:
            _merge(cfg, tomllib.load(fh))
    if overrides:
        _merge(cfg, overrides)
    return cfg
