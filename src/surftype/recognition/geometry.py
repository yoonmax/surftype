"""Per-hand geometry computed from one HandObservation (ARCHITECTURE.md 5.1).

Conventions (see core/types.py): world landmarks are metres in camera-aligned axes
(x right, y down, z away from the camera, a right-handed system). Image landmarks are
normalised; pixel coordinates are ``normalised * frame_size``.

Dorsal normal: ``n = (w5 - w0) x (w17 - w0)``. In a right-handed frame this points toward the
back of the hand for the *left* hand and toward the palm for the *right* hand (the thumb side
is mirrored), so the sign is flipped for the **right** hand. Calibration additionally verifies the sign from the resting posture.

Image palm frame: forward axis ŷ = unit(img[9] - img[0]) (wrist to middle MCP, away from the
user); lateral axis x̂ = (-ŷ_y, ŷ_x), which points to the user's right in both the facing view
(ŷ points down the image, x̂ points image-left) and the egocentric view (ŷ up, x̂ image-right).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import Handedness, HandObservation

TIPS = np.array([4, 8, 12, 16, 20])
BASES = np.array([1, 5, 9, 13, 17])  # thumb CMC and the finger MCPs
# wrist + (mcp/cmc, pip/mcp, dip/ip, tip) chains per finger, thumb first
CHAINS = np.array(
    [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
)
_PALM_IMG_IDX = np.array([5, 9, 13, 17])
_CURL_TIPS = TIPS[1:]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def palm_width_world(world: np.ndarray) -> float:
    return float(np.linalg.norm(world[5] - world[17]))


def palm_normal(world: np.ndarray, hand: Handedness, sign: float = 1.0) -> np.ndarray:
    """Unit palm-plane normal pointing dorsally (away from the table for a hand resting palm-down)."""
    n = np.cross(world[5] - world[0], world[17] - world[0])
    n = _unit(n)
    if hand is Handedness.RIGHT:
        n = -n
    return n * sign


def image_palm_frame(img_px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(A, x̂, ŷ, pw_img) from pixel coordinates of 21 landmarks (only the xy columns are used)."""
    a = img_px[_PALM_IMG_IDX, :2].mean(axis=0)
    yh = _unit(img_px[9, :2] - img_px[0, :2])
    xh = np.array([-yh[1], yh[0]])
    pw_img = float(np.linalg.norm(img_px[5, :2] - img_px[17, :2]))
    return a, xh, yh, pw_img


def finger_heights(world: np.ndarray, n: np.ndarray, pw: float) -> np.ndarray:
    """h3 per finger (thumb..pinky): height of the tip above its own base joint (thumb CMC / finger
    MCP) along the vertical ``n``, in palm widths. Measuring from the finger's own MCP removes the large height change that a forward
    or backward reach causes relative to a pitched palm plane."""
    return (world[TIPS] - world[BASES]) @ n / pw


def finger_flexion(world: np.ndarray) -> np.ndarray:
    """Sum of the three joint angles (radians) per finger, thumb..pinky."""
    pts = world[CHAINS]  # (5, 5, 3)
    seg = pts[:, 1:] - pts[:, :-1]  # (5, 4, 3)
    seg = seg / np.maximum(np.linalg.norm(seg, axis=2, keepdims=True), 1e-9)
    cosang = np.clip((seg[:, :-1] * seg[:, 1:]).sum(axis=2), -1.0, 1.0)  # (5, 3)
    return np.arccos(cosang).sum(axis=1)


def curl(world: np.ndarray) -> float:
    """Mean over index..pinky of |tip - wrist| / |mid_mcp - wrist|. A fist is low."""
    d = np.linalg.norm(world[_CURL_TIPS] - world[0], axis=1)
    return float(d.mean() / max(float(np.linalg.norm(world[9] - world[0])), 1e-9))


@dataclass(slots=True)
class HandGeometry:
    pw: float  # world palm width (m)
    n: np.ndarray  # (3,) dorsal palm normal
    nd: np.ndarray  # (3,) estimated desk normal (up), from the palm normal and the assumed palm pitch
    A: np.ndarray  # (2,) palm anchor, pixels
    xhat: np.ndarray  # (2,)
    yhat: np.ndarray  # (2,)
    pw_img: float  # pixels
    tips_px: np.ndarray  # (5, 2) fingertip pixels
    tips_palm: np.ndarray  # (5, 2) fingertips in the palm frame (lateral, forward), pixels
    h3: np.ndarray  # (5,)
    flex: np.ndarray  # (5,)
    curl: float
    fy_obs: float  # forward-axis foreshortening of the keyboard plane (see foreshortening())


def desk_normal(w: np.ndarray, n: np.ndarray, desk_pitch: float) -> np.ndarray:
    f = _unit(w[9] - w[0])
    f = _unit(f - (f @ n) * n)
    return _unit(np.cos(desk_pitch) * n - np.sin(desk_pitch) * f)


def foreshortening(w: np.ndarray, n: np.ndarray, desk_pitch: float) -> float:
    """Forward-axis foreshortening of the keyboard plane relative to the lateral axis (>= 1 when the
    camera looks obliquely). The desk is assumed to be the palm plane pitched back by ``desk_pitch``
    (fingers normally point slightly down while typing), so the palm's own foreshortening would
    otherwise over-state the forward scale."""
    f = _unit(w[9] - w[0])
    f = _unit(f - (f @ n) * n)
    fd = np.cos(desk_pitch) * f + np.sin(desk_pitch) * n
    lat = _unit(w[17] - w[5])
    kf = float(np.linalg.norm(fd[:2]))
    kl = float(np.linalg.norm(lat[:2]))
    return kl / max(kf, 1e-3)


def compute_geometry(
    obs: HandObservation,
    frame_size: tuple[int, int],
    n_sign: float = 1.0,
    desk_pitch: float = 0.0,
    n_ref: np.ndarray | None = None,
) -> HandGeometry:
    w = np.asarray(obs.world, dtype=np.float64)
    px = np.asarray(obs.image, dtype=np.float64)[:, :2] * np.array(frame_size, dtype=np.float64)
    pw = max(palm_width_world(w), 1e-6)
    n = palm_normal(w, obs.handedness, n_sign)
    a, xh, yh, pw_img = image_palm_frame(px)
    pw_img = max(pw_img, 1e-6)
    fy_obs = foreshortening(w, n, desk_pitch)
    nd = desk_normal(w, n, desk_pitch)
    nv = nd if n_ref is None else n_ref
    tips = px[TIPS]
    d = tips - a
    return HandGeometry(
        pw=pw,
        n=n,
        nd=nd,
        A=a,
        xhat=xh,
        yhat=yh,
        pw_img=pw_img,
        tips_px=tips,
        tips_palm=np.stack([d @ xh, d @ yh], axis=1),
        h3=finger_heights(w, nv, pw),
        flex=finger_flexion(w),
        curl=curl(w),
        fy_obs=fy_obs,
    )
