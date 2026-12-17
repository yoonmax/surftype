"""Landmark noise presets for the simulator (all values are synthetic assumptions)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Noise:
    image: float = 0.0  # normalised image xy sigma (x 1280 px)
    image_z: float = 0.0
    world: float = 0.0  # metres, xy (camera axes)
    world_z: float = 0.0  # metres, depth axis (larger)
    rho: float = 0.5  # temporal correlation (the tracker smooths)
    dropout_rate: float = 0.0  # dropout events per second per hand


NOISE_NONE = Noise(rho=0.0)
NOISE_LOW = Noise(image=0.0008, image_z=0.002, world=0.0015, world_z=0.003, dropout_rate=0.1)
NOISE_HIGH = Noise(image=0.0025, image_z=0.006, world=0.004, world_z=0.009, dropout_rate=0.5)
PRESETS = {"none": NOISE_NONE, "low": NOISE_LOW, "high": NOISE_HIGH}


def resolve(noise: Noise | str | None) -> Noise:
    if noise is None:
        return NOISE_LOW
    if isinstance(noise, str):
        return PRESETS[noise]
    return noise
