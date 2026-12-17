"""Locate / download the MediaPipe ``hand_landmarker.task`` model (Apache-2.0, never committed)."""

from __future__ import annotations

import logging
import os
import tempfile
import urllib.request
from pathlib import Path

from ..core.config import SurfTypeConfig

log = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/{variant}/latest/"
    "hand_landmarker.task"
)
MIN_MODEL_BYTES = 1_000_000


class ModelError(RuntimeError):
    pass


def model_path(cfg: SurfTypeConfig) -> Path:
    """Where the model lives (it may not exist yet). ``$SURFTYPE_HAND_MODEL`` overrides."""
    env = os.environ.get("SURFTYPE_HAND_MODEL")
    if env:
        return Path(env).expanduser()
    suffix = "" if cfg.tracking.model_variant == "float16" else f"_{cfg.tracking.model_variant}"
    return cfg.models_dir / f"hand_landmarker{suffix}.task"


def verify_model(path: Path) -> None:
    """Raise ModelError unless MediaPipe can load the model file."""
    from mediapipe.tasks.python import BaseOptions, vision

    try:
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.VIDEO
        )
        vision.HandLandmarker.create_from_options(opts).close()
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"hand landmarker model at {path} failed to load: {exc}") from exc


def ensure_model(cfg: SurfTypeConfig, *, download: bool = True) -> Path:
    """Return the model path, downloading it (atomic write, then verified) on first use."""
    path = model_path(cfg)
    if path.exists() and path.stat().st_size >= MIN_MODEL_BYTES:
        return path
    if not download:
        raise ModelError(f"hand landmarker model not found at {path}")
    url = MODEL_URL.format(variant=cfg.tracking.model_variant)
    log.info("downloading hand landmarker model from %s", url)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".hand_landmarker-", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
            while chunk := resp.read(1 << 16):
                out.write(chunk)
        if tmp.stat().st_size < MIN_MODEL_BYTES:
            raise ModelError(f"downloaded model is suspiciously small ({tmp.stat().st_size} bytes)")
        verify_model(tmp)
        os.replace(tmp, path)
    except ModelError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelError(
            f"could not download the hand landmarker model from {url}: {exc}. "
            f"Download it manually and save it as {path}."
        ) from exc
    finally:
        tmp.unlink(missing_ok=True)
    return path
