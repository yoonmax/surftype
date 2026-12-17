"""QWERTY layout in key-pitch units and touch-typing finger assignment (ARCHITECTURE.md 5.5).

Coordinates: the ``a`` key is at (0, 0); +x points to the user's right, +y away from the user.
"""

from __future__ import annotations

from .types import SPACE, Finger, Handedness

L, R = Handedness.LEFT, Handedness.RIGHT

_ROWS: list[tuple[str, float, float]] = [
    ("1234567890-=", -0.75, 2.0),
    ("qwertyuiop[]", -0.25, 1.0),
    ("asdfghjkl;'", 0.0, 0.0),
    ("zxcvbnm,./", 0.5, -1.0),
]

KEY_POS: dict[str, tuple[float, float]] = {}
for _chars, _x0, _y in _ROWS:
    for _i, _c in enumerate(_chars):
        KEY_POS[_c] = (_x0 + _i, _y)
ENTER_POS = (11.5, 0.0)

FINGER_KEYS: dict[tuple[Handedness, Finger], tuple[str, ...]] = {
    (L, Finger.PINKY): tuple("qaz1"),
    (L, Finger.RING): tuple("wsx2"),
    (L, Finger.MIDDLE): tuple("edc3"),
    (L, Finger.INDEX): tuple("rfvtgb45"),
    (R, Finger.INDEX): tuple("yhnujm67"),
    (R, Finger.MIDDLE): tuple("ik,8"),
    (R, Finger.RING): tuple("ol.9"),
    (R, Finger.PINKY): tuple("p;/['" + "]0-="),
    (L, Finger.THUMB): (SPACE,),
    (R, Finger.THUMB): (SPACE,),
}

HOME_KEY: dict[tuple[Handedness, Finger], str] = {
    (L, Finger.PINKY): "a",
    (L, Finger.RING): "s",
    (L, Finger.MIDDLE): "d",
    (L, Finger.INDEX): "f",
    (R, Finger.INDEX): "j",
    (R, Finger.MIDDLE): "k",
    (R, Finger.RING): "l",
    (R, Finger.PINKY): ";",
    (L, Finger.THUMB): SPACE,
    (R, Finger.THUMB): SPACE,
}

# Position of the (virtual) space key: below the bottom row, centred between the hands.
SPACE_POS = (4.5, -2.2)

KEY_FINGER: dict[str, tuple[Handedness, Finger]] = {}
for (_h, _f), _keys in FINGER_KEYS.items():
    if _f is Finger.THUMB:
        continue
    for _k in _keys:
        KEY_FINGER[_k] = (_h, _f)

# Keys the mapper may return (everything typeable on the four rows, no enter / space).
MAPPER_KEYS: tuple[str, ...] = tuple(k for k in KEY_POS if k in KEY_FINGER)

LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")
PUNCT = frozenset(",./;'")


def key_pos(key: str) -> tuple[float, float]:
    if key == SPACE:
        return SPACE_POS
    if key == "enter":
        return ENTER_POS
    return KEY_POS[key]


def home_pos(hand: Handedness, finger: Finger) -> tuple[float, float]:
    return key_pos(HOME_KEY[(hand, finger)])


def key_hand_finger(key: str) -> tuple[Handedness, Finger] | None:
    return KEY_FINGER.get(key)


def keys_of_hand(hand: Handedness) -> list[str]:
    return [k for k, (h, _f) in KEY_FINGER.items() if h is hand]
