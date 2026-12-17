"""Two-hand synthetic typing simulator producing HandFrame streams with ground truth.

This is a plumbing / regression harness. All accuracy measured on its output is *synthetic*.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.layout import HOME_KEY, KEY_FINGER, key_pos
from ..core.types import Finger, Handedness, HandFrame, HandObservation
from . import camera as cam_mod
from .hand_model import HandShape, build_landmarks, solve_hand
from .noise import Noise, resolve

KEY_PITCH = 0.0195  # m
X_CENTRE = 4.5
Z_REST = 0.012  # fingertip hover height above the surface
WRIST_BACK = 0.150  # wrist is this far behind the home row
WRIST_Z = 0.062
PALM_PITCH = 0.26  # rad, fingers pointing down
# finger order used internally: index, middle, ring, pinky, thumb
_FINGERS = [Finger.INDEX, Finger.MIDDLE, Finger.RING, Finger.PINKY, Finger.THUMB]
_FIDX = {f: i for i, f in enumerate(_FINGERS)}
_COUPLING = np.array([0.30, 0.30, 0.42, 0.40])  # sympathetic amplitude per finger (neighbour of a press)


@dataclass
class SimResult:
    handframes: list[HandFrame]
    taps: list[dict]  # {t, hand: 'left'|'right', finger: int, key: str}
    text: str
    gestures: list[dict] = field(default_factory=list)  # {t0, t1, hands: [..]}
    meta: dict = field(default_factory=dict)


@dataclass
class _Tap:
    t: float
    hand: Handedness
    finger: Finger
    key: str
    xy: np.ndarray  # world position of the aimed key (m), incl. motor noise
    depth: float
    td: float
    tu: float
    dwell: float
    margin: float


def key_world(key: str) -> np.ndarray:
    kx, ky = key_pos(key)
    return np.array([(kx - X_CENTRE) * KEY_PITCH, ky * KEY_PITCH])


def _ss(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def _bump(t: np.ndarray, tc: float, td: float, tu: float, dwell: float) -> np.ndarray:
    a, b, c = tc - dwell / 2 - td, tc - dwell / 2, tc + dwell / 2
    out = np.where(t < b, _ss((t - a) / td), 1.0)
    out = np.where(t > c, 1.0 - _ss((t - c) / tu), out)
    return out


def _ar1(rng: np.random.Generator, n: int, shape: tuple, rho: float, sigma: float) -> np.ndarray:
    out = np.zeros((n, *shape))
    if sigma <= 0:
        return out
    out[0] = rng.normal(0, sigma, shape)
    k = sigma * np.sqrt(max(1 - rho * rho, 0.0))
    eps = rng.normal(0, 1, (n, *shape))
    for i in range(1, n):
        out[i] = rho * out[i - 1] + k * eps[i]
    return out


def _lag(x: np.ndarray, dt: float, tau: float) -> np.ndarray:
    a = dt / (tau + dt)
    y = np.zeros_like(x)
    cur = x[0].copy()
    for i in range(len(x)):
        cur = cur + a * (x[i] - cur)
        y[i] = cur
    return y


# ---------------------------------------------------------------------------
# scheduling
# ---------------------------------------------------------------------------


def _schedule_text(
    text: str, t0: float, wpm: float, rng: np.random.Generator, aim_noise: float
) -> list[_Tap]:
    base = 60.0 / (5.0 * max(wpm, 1.0))
    taps: list[_Tap] = []
    t = t0
    last_by_finger: dict[tuple[Handedness, Finger], float] = {}
    prev: tuple[Handedness, Finger] | None = None
    speed = (30.0 / max(wpm, 1.0)) ** 0.4
    for ch in text.lower():
        if ch == " ":
            hand = Handedness.RIGHT if rng.random() < 0.8 else Handedness.LEFT
            hf = (hand, Finger.THUMB)
            key = "space"
            xy = np.zeros(2)
        elif ch in KEY_FINGER:
            hf = KEY_FINGER[ch]
            key = ch
            xy = key_world(ch) + rng.normal(0, aim_noise * KEY_PITCH, 2)
        else:
            continue
        iki = base * float(np.clip(rng.lognormal(0, 0.25), 0.55, 2.0))
        if prev is not None:
            if prev[0] == hf[0]:
                iki *= 1.12 if prev[1] != hf[1] else 1.35
            else:
                iki *= 0.9
        t += iki
        t = max(t, last_by_finger.get(hf, -9.0) + 0.24)
        td = float(np.clip(0.085 * speed * rng.lognormal(0, 0.15), 0.05, 0.14))
        taps.append(
            _Tap(
                t=t,
                hand=hf[0],
                finger=hf[1],
                key=key,
                xy=xy,
                depth=float(np.clip(rng.normal(0.016, 0.003), 0.008, 0.026)),
                td=td,
                tu=td * float(rng.uniform(1.1, 1.6)),
                dwell=float(rng.uniform(0.01, 0.04)),
                margin=float(rng.uniform(0.02, 0.07)),
            )
        )
        last_by_finger[hf] = t
        prev = hf
    return taps


def _fist_blend(t: np.ndarray, intervals: list[tuple[float, float]], ramp: float = 0.14) -> np.ndarray:
    b = np.zeros_like(t)
    for a, c in intervals:
        b = np.maximum(b, _ss((t - a) / ramp) * (1 - _ss((t - c) / ramp)))
    return b


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def _finger_xy(t: np.ndarray, home: np.ndarray, taps: list[_Tap]) -> np.ndarray:
    """(N,2) fingertip xy target for one finger: reach keyframes with smoothstep easing."""
    if not taps:
        return np.tile(home, (len(t), 1))
    taps = sorted(taps, key=lambda x: x.t)
    kt: list[float] = [t[0] - 1.0]
    kp: list[np.ndarray] = [home]
    prev_end = None
    for tp in taps:
        arr = tp.t - tp.dwell / 2 - tp.td - tp.margin
        dep = tp.t + tp.dwell / 2 + tp.tu * 0.6
        if prev_end is not None:
            pe_t, pe_p = prev_end
            if arr - pe_t > 0.5:
                kt += [pe_t + 0.18, arr - 0.2]
                kp += [home, home]
            arr = max(arr, pe_t + 0.02)
        elif arr - kt[-1] > 0.4:
            kt.append(arr - 0.2)
            kp.append(home)
        kt += [arr, dep]
        kp += [tp.xy, tp.xy]
        prev_end = (dep, tp.xy)
    kt += [prev_end[0] + 0.2, t[-1] + 1.0]  # type: ignore[index]
    kp += [home, home]
    kt_a = np.array(kt)
    order = np.argsort(kt_a, kind="stable")
    kt_a = np.maximum.accumulate(kt_a[order] + np.arange(len(kt_a)) * 1e-6)
    kp_a = np.array(kp)[order]
    idx = np.clip(np.searchsorted(kt_a, t, side="right") - 1, 0, len(kt_a) - 2)
    t0, t1 = kt_a[idx], kt_a[idx + 1]
    s = _ss((t - t0) / np.maximum(t1 - t0, 1e-6))[:, None]
    return kp_a[idx] + (kp_a[idx + 1] - kp_a[idx]) * s


def _palm_rot(yaw: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    z = np.zeros_like(yaw)
    return cam_mod.rot_xyz(z, z, yaw) @ cam_mod.rot_xyz(-pitch, z, z) @ cam_mod.rot_xyz(z, roll, z)


def _render_hand(
    hand: Handedness,
    t: np.ndarray,
    taps: list[_Tap],
    fist: np.ndarray,
    rng: np.random.Generator,
    dt: float,
    drift: float,
    sympathy: float,
    lift: float,
    shape: HandShape,
) -> np.ndarray:
    """Desk-frame landmarks (N,21,3) for one hand."""
    n = len(t)
    m = -1.0 if hand is Handedness.LEFT else 1.0
    homes = np.array([key_world(HOME_KEY[(hand, f)]) for f in _FINGERS[:4]])  # (4,2)
    centre_x = float(homes[:, 0].mean())
    beta = np.array([rng.uniform(0.2, 0.4), rng.uniform(0.35, 0.6)])
    # --- fingertip xy and height
    xy = np.zeros((n, 4, 2))
    z = np.zeros((n, 5))
    bias = rng.normal(0, 0.0015, 5)
    wander = _ar1(rng, n, (5,), np.exp(-dt / 1.5), 0.0012)
    z[:] = Z_REST + bias + wander
    pr = np.zeros((n, 5))  # press depth (m), realised as extra MCP flexion
    for i, f in enumerate(_FINGERS):
        ftaps = [tp for tp in taps if tp.hand is hand and tp.finger is f]
        if i < 4:
            xy[:, i] = _finger_xy(t, homes[i], ftaps)
        for tp in ftaps:
            lo, hi = np.searchsorted(t, [tp.t - tp.td - 0.2, tp.t + tp.tu + 0.2])
            seg = t[lo:hi]
            prof = _bump(seg, tp.t, tp.td, tp.tu, tp.dwell)
            pre = lift * np.exp(-(((seg - (tp.t - tp.td - 0.03)) / 0.05) ** 2))
            pr[lo:hi, i] += tp.depth * prof
            z[lo:hi, i] += pre
            if i < 4 and sympathy > 0:
                for j in (i - 1, i + 1):
                    if 0 <= j < 4:
                        kap = sympathy * _COUPLING[j] * rng.uniform(0.6, 1.1)
                        pr[lo:hi, j] += kap * tp.depth * _bump(seg - 0.01, tp.t, tp.td, tp.tu, tp.dwell)
    # --- hand translation follows (part of) the finger reach, then slow drift
    disp = xy - homes[None]
    far = np.argmax(np.linalg.norm(disp, axis=2), axis=1)
    big = disp[np.arange(n), far]
    shift = _lag(big * beta, dt, 0.10)
    drift_xy = _ar1(rng, n, (2,), np.exp(-dt / 6.0), 0.004 * drift) if drift > 0 else np.zeros((n, 2))
    wrist = np.zeros((n, 3))
    wrist[:, 0] = centre_x + shift[:, 0] + drift_xy[:, 0]
    wrist[:, 1] = -WRIST_BACK + shift[:, 1] + drift_xy[:, 1]
    wrist[:, 2] = WRIST_Z
    yaw0 = rng.normal(0, 0.05) + (0.05 if hand is Handedness.LEFT else -0.05)
    yaw = yaw0 + _ar1(rng, n, (), np.exp(-dt / 6), 0.03 * drift)
    pitch = PALM_PITCH + rng.normal(0, 0.03) + _ar1(rng, n, (), np.exp(-dt / 6), 0.02 * drift)
    roll = rng.normal(0, 0.03) + _ar1(rng, n, (), np.exp(-dt / 6), 0.03 * drift)
    rot = _palm_rot(yaw, pitch, roll)
    # --- targets in palm frame
    tips_w = np.zeros((n, 5, 3))
    tips_w[:, :4, :2] = xy + drift_xy[:, None, :]
    tips_w[:, :4, 2] = z[:, :4]
    local = np.einsum("nji,nkj->nki", rot, tips_w - wrist[:, None, :])  # R^T (p - W)
    targets = np.zeros((n, 5, 3))
    targets[:, :4] = local[:, :4]
    targets[:, :4, 0] *= m
    # thumb: fixed in palm frame, pressing along world -z
    r0 = _palm_rot(np.array([0.0]), np.array([PALM_PITCH]), np.array([0.0]))[0]
    th_y = 0.064
    th_h = (0.016 - WRIST_Z + th_y * np.sin(PALM_PITCH)) / np.cos(PALM_PITCH)
    th_home = np.array([-0.044, th_y, th_h])
    del r0
    targets[:, 4] = th_home[None]
    phi, th1, th2 = solve_hand(shape, targets, fist, pr)
    lm = build_landmarks(shape, phi, th1, th2)
    lm[..., 0] *= m
    return wrist[:, None, :] + np.einsum("nij,nkj->nki", rot, lm)


def _head_motion(rng: np.random.Generator, n: int, dt: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    if scale <= 0:
        return np.zeros((n, 3)), np.zeros((n, 3))
    rho = np.exp(-dt / 2.5)
    return _ar1(rng, n, (3,), rho, 0.008 * scale), _ar1(rng, n, (3,), rho, 0.003 * scale)


def render(
    taps: list[_Tap],
    fists: dict[Handedness, list[tuple[float, float]]],
    t_end: float,
    *,
    view: str,
    noise: Noise,
    fps: float,
    seed: int,
    head_motion: float | None,
    drift: float,
    sympathy: float,
    lift: float,
    t0: float,
) -> list[HandFrame]:
    rng = np.random.default_rng(seed + 7919)
    dt = 1.0 / fps
    n = int(np.ceil((t_end - t0) * fps)) + 1
    t_rel = np.arange(n) * dt
    ts = t0 + t_rel
    shape = HandShape()
    pts = []
    for hand in (Handedness.LEFT, Handedness.RIGHT):
        fb = _fist_blend(ts, fists.get(hand, []))
        pts.append(_render_hand(hand, ts, taps, fb, rng, dt, drift, sympathy, lift, shape))
    spec = cam_mod.VIEWS[view]
    base_rot = cam_mod.look_at(np.array(spec.pos), np.array(spec.target))
    hm = (1.0 if view == "egocentric" else 0.0) if head_motion is None else head_motion
    ang, trans = _head_motion(rng, n, dt, hm)
    zeros = np.zeros(n)
    cam_rot = cam_mod.rot_xyz(ang[:, 0], ang[:, 1], ang[:, 2] + zeros) @ base_rot
    cam_pos = np.array(spec.pos)[None] + trans
    w, h = cam_mod.FRAME_SIZE
    out: dict[Handedness, tuple[np.ndarray, np.ndarray]] = {}
    for hand, p in zip((Handedness.LEFT, Handedness.RIGHT), pts, strict=True):
        cam, img = cam_mod.project(p, cam_pos, cam_rot, spec.focal_px)
        world = cam - cam.mean(axis=1, keepdims=True)
        if noise.world > 0:
            wn = _ar1(rng, n, (21, 3), noise.rho, 1.0)
            world = world + wn * np.array([noise.world, noise.world, noise.world_z])
        if noise.image > 0:
            inn = _ar1(rng, n, (21, 3), noise.rho, 1.0)
            img = img + inn * np.array([noise.image, noise.image * w / h, noise.image_z])
        out[hand] = (img.astype(np.float32), world.astype(np.float32))
    # dropouts
    present = {hd: np.ones(n, dtype=np.int8) for hd in out}  # 1 tracked, 0 predicted, -1 absent
    if noise.dropout_rate > 0:
        for hd in out:
            i = 0
            while i < n:
                if rng.random() < noise.dropout_rate / fps:
                    d = int(rng.integers(1, 4)) if rng.random() < 0.8 else int(rng.integers(6, 13))
                    for k in range(d):
                        if i + k < n:
                            present[hd][i + k] = 0 if k < 4 else -1
                    i += d
                else:
                    i += 1
    frames: list[HandFrame] = []
    last: dict[Handedness, HandObservation] = {}
    for i in range(n):
        hands: dict[Handedness, HandObservation] = {}
        for hd, (img, world) in out.items():
            st = present[hd][i]
            if st == 1:
                ob = HandObservation(hd, img[i], world[i], 0.9, True)
                last[hd] = ob
                hands[hd] = ob
            elif st == 0 and hd in last:
                lo = last[hd]
                hands[hd] = HandObservation(hd, lo.image, lo.world, 0.5, False)
        frames.append(
            HandFrame(
                t=float(ts[i] + rng.normal(0, 0.0004)),
                seq=i,
                frame_size=(w, h),
                hands=hands,
                t_processed=float(ts[i]),
            )
        )
    return frames


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

Script = list[tuple]


def simulate_script(
    script: Script,
    view: str = "egocentric",
    wpm: float = 30.0,
    seed: int = 0,
    noise: Noise | str | None = "low",
    fps: float = 30.0,
    *,
    aim_noise: float = 0.2,
    head_motion: float | None = None,
    drift: float = 1.0,
    sympathy: float = 1.0,
    lift: float = 0.003,
    t0: float = 100.0,
) -> SimResult:
    """Script items: ("rest", s) | ("type", text) | ("fist", "both"|"left"|"right", s)."""
    if view not in cam_mod.VIEWS:
        raise ValueError(f"unknown view {view!r}")
    rng = np.random.default_rng(seed)
    cursor = t0
    taps: list[_Tap] = []
    fists: dict[Handedness, list[tuple[float, float]]] = {Handedness.LEFT: [], Handedness.RIGHT: []}
    gestures: list[dict] = []
    text = ""
    for item in script:
        kind = item[0]
        if kind == "rest":
            cursor += float(item[1])
        elif kind == "type":
            new = _schedule_text(item[1], cursor + 0.25, wpm, rng, aim_noise)
            taps += new
            text += item[1].lower()
            if new:
                cursor = new[-1].t + 0.4
        elif kind == "fist":
            who, dur = item[1], float(item[2])
            hs = [Handedness.LEFT, Handedness.RIGHT] if who == "both" else [Handedness(who)]
            for hd in hs:
                fists[hd].append((cursor, cursor + dur))
            gestures.append({"t0": cursor, "t1": cursor + dur, "hands": [h.value for h in hs]})
            cursor += dur
        else:
            raise ValueError(f"unknown script item {item!r}")
    cursor += 0.3
    frames = render(
        taps,
        fists,
        cursor,
        view=view,
        noise=resolve(noise),
        fps=fps,
        seed=seed,
        head_motion=head_motion,
        drift=drift,
        sympathy=sympathy,
        lift=lift,
        t0=t0,
    )
    truth = [
        {"t": tp.t, "hand": tp.hand.value, "finger": int(tp.finger), "key": tp.key}
        for tp in sorted(taps, key=lambda x: x.t)
    ]
    return SimResult(frames, truth, text, gestures, {"view": view, "wpm": wpm, "seed": seed, "fps": fps})


def simulate_typing(
    text: str,
    view: str = "egocentric",
    wpm: float = 30.0,
    seed: int = 0,
    noise: Noise | str | None = "low",
    fps: float = 30.0,
    *,
    lead_in_s: float = 1.8,
    tail_s: float = 0.4,
    **kw,
) -> SimResult:
    """Type ``text`` (lower-cased; characters outside the layout are skipped) after a still lead-in."""
    res = simulate_script(
        [("rest", lead_in_s), ("type", text), ("rest", tail_s)], view, wpm, seed, noise, fps, **kw
    )
    res.text = "".join(c for c in text.lower() if c == " " or c in KEY_FINGER)
    return res


def simulate_gestures(
    sequence: list[tuple],
    view: str = "egocentric",
    seed: int = 0,
    noise: Noise | str | None = "low",
    fps: float = 30.0,
    **kw,
) -> SimResult:
    """Convenience wrapper: a still lead-in followed by ``sequence`` (see simulate_script)."""
    return simulate_script(
        [("rest", 1.8), *sequence, ("rest", 0.5)], view, kw.pop("wpm", 30.0), seed, noise, fps, **kw
    )
