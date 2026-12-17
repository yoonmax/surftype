"""macOS permission helpers (camera / screen recording). Safe to import anywhere."""

from __future__ import annotations

import os
import sys

IS_MACOS = sys.platform == "darwin"

_TERM_NAMES = {
    "Apple_Terminal": "Terminal",
    "iTerm.app": "iTerm",
    "vscode": "Visual Studio Code",
    "WarpTerminal": "Warp",
    "ghostty": "Ghostty",
    "WezTerm": "WezTerm",
    "Hyper": "Hyper",
}


def terminal_app_name() -> str:
    """Best-effort name of the app that macOS attributes permissions to."""
    term = os.environ.get("TERM_PROGRAM", "")
    return _TERM_NAMES.get(term, term or "your terminal app")


def camera_permission() -> str:
    """'authorized' | 'denied' | 'restricted' | 'not_determined' | 'unknown'."""
    if not IS_MACOS:
        return "unknown"
    try:
        import AVFoundation as av

        status = int(av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo))
    except Exception:
        return "unknown"
    return {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}.get(status, "unknown")


def screen_permission() -> str:
    """'authorized' | 'denied' | 'unknown' (preflight only; never prompts)."""
    if not IS_MACOS:
        return "unknown"
    try:
        import Quartz

        return "authorized" if Quartz.CGPreflightScreenCaptureAccess() else "denied"
    except Exception:
        return "unknown"


def camera_hint(status: str | None = None) -> str:
    status = status or camera_permission()
    app = terminal_app_name()
    base = f"grant Camera permission to {app} in System Settings › Privacy & Security › Camera, then restart it"
    if status in ("denied", "restricted"):
        return f"Camera access is {status}: {base}."
    if status == "not_determined":
        return f"Camera permission not yet granted: accept the macOS prompt, or {base}."
    return f"Could not open the camera. If it is blocked, {base}; otherwise check another app is not using it."


def screen_hint() -> str:
    app = terminal_app_name()
    return (
        f"Screen capture is not permitted: grant Screen Recording permission to {app} in "
        "System Settings › Privacy & Security › Screen & System Audio Recording, then restart it."
    )
