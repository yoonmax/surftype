"""Kinematic hand model: 21 MediaPipe-convention landmarks from joint angles, plus a vectorised
planar finger IK. Everything is batched over a leading time axis.

Palm-local frame (right-hand convention): lambda = lateral (pinky side positive), y = forward
(along the fingers), h = dorsal normal. Left hands are produced by mirroring lambda.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COUPLE = 0.67  # DIP flexion = COUPLE * PIP flexion

# (lambda, y) of the MCP joints in the palm frame, wrist at the origin
MCP_XY = np.array([[-0.0375, 0.092], [-0.0125, 0.096], [0.0125, 0.091], [0.0375, 0.080]])
SEG_LEN = np.array(
    [
        [0.040, 0.023, 0.020],  # index
        [0.044, 0.027, 0.021],  # middle
        [0.041, 0.025, 0.021],  # ring
        [0.033, 0.018, 0.018],  # pinky
    ]
)
THUMB_BASE = np.array([-0.020, 0.018, -0.003])  # CMC
THUMB_LEN = np.array([0.046, 0.034, 0.028])
THUMB_BASE_TO_WRIST = 0.0  # CMC landmark itself is index 1


def _table(lens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    th2 = np.linspace(0.0, 2.1, 400)
    s = lens[0] + lens[1] * np.exp(-1j * th2) + lens[2] * np.exp(-1j * (1 + COUPLE) * th2)
    return th2, np.abs(s), np.angle(s)


def solve_planar(lens: np.ndarray, u: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """lens = the three segment lengths. Returns (theta1, theta2) for in-plane target (u, h)."""
    th2, r_tab, a_tab = _table(lens)
    r = np.hypot(u, h)
    r = np.clip(r, r_tab[-1] + 1e-4, r_tab[0] - 1e-4)
    gamma = np.arctan2(h, u)
    # r_tab is decreasing in th2: interpolate on the reversed table
    t2 = np.interp(r, r_tab[::-1], th2[::-1])
    arg = np.interp(t2, th2, a_tab)
    return arg - gamma, t2


def planar_points(lens: np.ndarray, th1: np.ndarray, th2: np.ndarray) -> np.ndarray:
    """(…, 3) complex-plane positions (u + i h) of joint 2, joint 3 and the tip relative to the base."""
    t3 = COUPLE * th2
    p1 = lens[0] * np.exp(-1j * th1)
    p2 = p1 + lens[1] * np.exp(-1j * (th1 + th2))
    p3 = p2 + lens[2] * np.exp(-1j * (th1 + th2 + t3))
    return np.stack([p1, p2, p3], axis=-1)


@dataclass
class HandShape:
    scale: float = 1.0
    mcp_xy: np.ndarray = field(default_factory=lambda: MCP_XY.copy())
    seg_len: np.ndarray = field(default_factory=lambda: SEG_LEN.copy())
    thumb_base: np.ndarray = field(default_factory=lambda: THUMB_BASE.copy())
    thumb_len: np.ndarray = field(default_factory=lambda: THUMB_LEN.copy())

    def scaled(self) -> HandShape:
        s = self.scale
        return HandShape(s, self.mcp_xy * s, self.seg_len * s, self.thumb_base * s, self.thumb_len * s)


# fist posture: (theta1, theta2) per finger index..pinky, thumb abduction + angles
FIST_ANGLES = np.array([[1.45, 1.75], [1.50, 1.80], [1.50, 1.80], [1.45, 1.75]])
FIST_THUMB = (0.9, 0.55, 0.9)  # phi, th1, th2


def build_landmarks(
    shape: HandShape,
    phi: np.ndarray,  # (N, 5) abduction: index..pinky, thumb
    th1: np.ndarray,  # (N, 5)
    th2: np.ndarray,  # (N, 5)
) -> np.ndarray:
    """(N, 21, 3) landmarks in the (lambda, y, h) palm frame (right-hand convention)."""
    n = phi.shape[0]
    lm = np.zeros((n, 21, 3))
    for i in range(4):
        base = np.array([shape.mcp_xy[i, 0], shape.mcp_xy[i, 1], 0.0])
        pts = planar_points(shape.seg_len[i], th1[:, i], th2[:, i])  # (N,3) complex
        lm[:, 5 + 4 * i, :] = base
        for j in range(3):
            u, h = pts[:, j].real, pts[:, j].imag
            lm[:, 6 + 4 * i + j, 0] = base[0] + u * np.sin(phi[:, i])
            lm[:, 6 + 4 * i + j, 1] = base[1] + u * np.cos(phi[:, i])
            lm[:, 6 + 4 * i + j, 2] = h
    base = shape.thumb_base
    pts = planar_points(shape.thumb_len, th1[:, 4], th2[:, 4])
    lm[:, 1, :] = base
    for j in range(3):
        u, h = pts[:, j].real, pts[:, j].imag
        lm[:, 2 + j, 0] = base[0] + u * np.sin(phi[:, 4])
        lm[:, 2 + j, 1] = base[1] + u * np.cos(phi[:, 4])
        lm[:, 2 + j, 2] = base[2] + h
    return lm


def solve_hand(
    shape: HandShape, targets: np.ndarray, fist: np.ndarray, press: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IK for all five tips. targets: (N, 5, 3) tip targets in palm frame, order index..pinky, thumb.
    fist: (N,) blend 0..1. press: (N, 5) press depth in metres. Returns phi, th1, th2 each (N, 5)."""
    n = targets.shape[0]
    phi = np.zeros((n, 5))
    t1 = np.zeros((n, 5))
    t2 = np.zeros((n, 5))
    for i in range(5):
        base = np.array([shape.mcp_xy[i, 0], shape.mcp_xy[i, 1], 0.0]) if i < 4 else shape.thumb_base
        d = targets[:, i, :] - base
        phi[:, i] = np.arctan2(d[:, 0], np.maximum(d[:, 1], 1e-3))
        u = np.hypot(d[:, 0], np.maximum(d[:, 1], 1e-3))
        lens = shape.seg_len[i] if i < 4 else shape.thumb_len
        t1[:, i], t2[:, i] = solve_planar(lens, u, d[:, 2])
        t1[:, i] += press[:, i] / np.maximum(np.hypot(u, d[:, 2]), 0.03)  # press = rotation about the MCP
    # blend toward the fist posture
    fp = np.zeros(5)
    f1 = np.zeros(5)
    f2 = np.zeros(5)
    f1[:4], f2[:4] = FIST_ANGLES[:, 0], FIST_ANGLES[:, 1]
    fp[4], f1[4], f2[4] = FIST_THUMB
    b = fist[:, None]
    return (1 - b) * phi + b * fp, (1 - b) * t1 + b * f1, (1 - b) * t2 + b * f2
