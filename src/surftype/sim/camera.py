"""Pinhole cameras for the simulator.

Desk frame: x = user's right, y = forward (away from the user), z = up, metres.
Camera frame: x = image right, y = image down, z = optical axis (right-handed, like OpenCV and
like MediaPipe's camera-aligned world axes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_SIZE = (1280, 720)


@dataclass(frozen=True)
class CameraSpec:
    pos: tuple[float, float, float]
    target: tuple[float, float, float]
    focal_px: float


VIEWS: dict[str, CameraSpec] = {
    # laptop webcam beyond the keyboard looking back at the user's hands (left hand on image right)
    "facing": CameraSpec((0.0, 0.50, 0.26), (0.0, -0.07, 0.03), 900.0),
    # glasses camera at eye height behind the hands, looking down ~50 degrees
    "egocentric": CameraSpec((0.0, -0.33, 0.40), (0.0, -0.06, 0.02), 800.0),
}


def look_at(pos: np.ndarray, target: np.ndarray, up: tuple[float, float, float] = (0, 0, 1)) -> np.ndarray:
    """Rows = (right, down, forward) of the camera in desk coordinates."""
    f = target - pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, dtype=float))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


def rot_xyz(ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> np.ndarray:
    """(N,3,3) rotation from small/any angles about x, y, z (applied z, then y, then x)."""
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    n = ax.shape[0]
    rx = np.zeros((n, 3, 3))
    ry = np.zeros((n, 3, 3))
    rz = np.zeros((n, 3, 3))
    rx[:, 0, 0] = 1
    rx[:, 1, 1], rx[:, 1, 2], rx[:, 2, 1], rx[:, 2, 2] = cx, -sx, sx, cx
    ry[:, 1, 1] = 1
    ry[:, 0, 0], ry[:, 0, 2], ry[:, 2, 0], ry[:, 2, 2] = cy, sy, -sy, cy
    rz[:, 2, 2] = 1
    rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1] = cz, -sz, sz, cz
    return rx @ ry @ rz


def camera_rotation(view: str) -> np.ndarray:
    spec = VIEWS[view]
    return look_at(np.array(spec.pos), np.array(spec.target))


def project(
    pts: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    focal: float,
    size: tuple[int, int] = FRAME_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """pts (N,K,3) desk -> (camera-frame points (N,K,3), MediaPipe-style image landmarks (N,K,3))."""
    cam = np.einsum("nkj,nij->nki", pts - cam_pos[:, None, :], cam_rot)
    w, h = size
    zc = np.maximum(cam[..., 2], 1e-3)
    img = np.empty_like(cam)
    img[..., 0] = (w / 2 + focal * cam[..., 0] / zc) / w
    img[..., 1] = (h / 2 + focal * cam[..., 1] / zc) / h
    z0 = zc[:, :1]
    img[..., 2] = (zc - z0) * focal / (z0 * w)
    return cam, img
