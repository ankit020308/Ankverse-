"""
Module: notifications.py
Purpose: Routes mentor messages to macOS Notification Center when terminal is not frontmost.
Owned by: ANKVERSE Interface
Dependencies: logging, subprocess
Thread safety: Yes; functions are stateless and safe from daemon callback threads.
"""
from __future__ import annotations

import logging
import subprocess

from core.utils import log_exception


logger = logging.getLogger(__name__)

TERMINAL_APPS = {
    "Terminal",
    "iTerm2",
    "iTerm",
    "Warp",
    "Alacritty",
    "kitty",
}


def _applescript_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def frontmost_app() -> str:
    """Return the current frontmost macOS app.

    Args:
        None.

    Returns:
        str: App name, or an empty string on failure.

    Raises:
        None: AppleScript failures are logged and return "".
    """
    script = (
        'tell application "System Events" to get name of '
        "first application process whose frontmost is true"
    )
    try:
        r = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if r.returncode != 0:
            logger.debug("frontmost app error: %s", r.stderr.strip())
            return ""
        return r.stdout.strip()
    except subprocess.TimeoutExpired as exc:
        log_exception(logger, "frontmost app", exc)
    except OSError as exc:
        log_exception(logger, "frontmost app", exc)
    except Exception as exc:
        log_exception(logger, "frontmost app", exc)
    return ""


def terminal_is_frontmost() -> bool:
    """Check whether a known terminal app is frontmost.

    Args:
        None.

    Returns:
        bool: True when terminal is frontmost.

    Raises:
        None.
    """
    app = frontmost_app()
    return app in TERMINAL_APPS


def notify(message: str, title: str = "ANKVERSE") -> bool:
    """Send a macOS notification.

    Args:
        message: Notification body.
        title: Notification title.

    Returns:
        bool: True when osascript exits successfully.

    Raises:
        None: Notification failures are logged and return False.
    """
    clean = " ".join(str(message).split())
    if not clean:
        return False
    script = (
        f'display notification "{_applescript_escape(clean[:240])}" '
        f'with title "{_applescript_escape(title)}"'
    )
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            logger.debug("macOS notification error: %s", result.stderr.strip())
        return result.returncode == 0
    except subprocess.TimeoutExpired as exc:
        log_exception(logger, "macOS notification", exc)
    except OSError as exc:
        log_exception(logger, "macOS notification", exc)
    except Exception as exc:
        log_exception(logger, "macOS notification", exc)
    return False


def notify_mentor(message: str) -> bool:
    """Notify only when terminal is not frontmost.

    Args:
        message: Mentor message body.

    Returns:
        bool: True when a notification was sent.

    Raises:
        None.
    """
    if terminal_is_frontmost():
        return False
    return notify(message, title="ANKVERSE")
