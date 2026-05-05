"""
Module: utils.py
Purpose: Owns shared defensive helpers used across ANKVERSE modules.
Owned by: ANKVERSE Core
Dependencies: json, logging, pathlib, time, typing
Thread safety: Yes; helpers are stateless and safe to call from daemon threads.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, TypeVar


T = TypeVar("T")


def safe_json_parse(text: str) -> dict | None:
    """Parse a JSON object from text.

    Args:
        text: Raw text that may contain a JSON object.

    Returns:
        dict | None: Parsed object, or None when no valid object exists.

    Raises:
        None: JSON parsing failures are swallowed by design.
    """
    try:
        raw = text.strip()
        if not raw:
            return None
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start == -1 or end == 0:
            return None
        parsed = json.loads(raw[start:end])
        return parsed if isinstance(parsed, dict) else None
    except (TypeError, json.JSONDecodeError):
        return None


def truncate(text: str, max_chars: int) -> str:
    """Trim text to a maximum number of characters.

    Args:
        text: Input text.
        max_chars: Maximum returned character count.

    Returns:
        str: Original text or an ellipsized version.

    Raises:
        None: Invalid values return a safe empty or trimmed string.
    """
    value = "" if text is None else str(text)
    if max_chars <= 0:
        return ""
    if len(value) <= max_chars:
        return value
    if max_chars <= 1:
        return value[:max_chars]
    return value[: max_chars - 1].rstrip() + "…"


def format_timestamp(ts: float) -> str:
    """Format a Unix timestamp in local time.

    Args:
        ts: Unix timestamp in seconds.

    Returns:
        str: Readable local timestamp.

    Raises:
        None: Invalid timestamps return "unknown time".
    """
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ts)))
    except (TypeError, ValueError, OSError):
        return "unknown time"


def log_exception(logger: logging.Logger, label: str, exc: Exception) -> None:
    """Log an exception with traceback using consistent formatting.

    Args:
        logger: Logger that should receive the exception.
        label: Human-readable operation label.
        exc: Exception instance.

    Returns:
        None: The exception is only logged.

    Raises:
        None: Logging failures are ignored.
    """
    try:
        logger.exception("%s failed: %s", label, exc)
    except Exception:
        pass


def safe_read_file(path: str | Path, encoding: str = "utf-8") -> str:
    """Read a text file when it exists, otherwise return an empty string."""
    try:
        if not os.path.exists(path):
            return ""
        with open(path, encoding=encoding) as fh:
            return fh.read()
    except Exception:
        return ""


def retry(fn: Callable[[], T], attempts: int, delay: float) -> T:
    """Run a callable with retry and fixed delay.

    Args:
        fn: Zero-argument callable to execute.
        attempts: Number of attempts before re-raising the last exception.
        delay: Delay in seconds between attempts.

    Returns:
        Any: Return value from fn.

    Raises:
        Exception: Re-raises the last exception when all attempts fail.
    """
    if attempts <= 0:
        attempts = 1
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1 and delay > 0:
                time.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("retry called without executing function")


def ensure_dir(path: Path) -> None:
    """Create a directory when it does not already exist.

    Args:
        path: Directory path.

    Returns:
        None: Directory exists after successful call.

    Raises:
        OSError: Propagates filesystem creation failures.
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def human_duration(seconds: float) -> str:
    """Convert seconds into a compact human-readable duration.

    Args:
        seconds: Duration in seconds.

    Returns:
        str: Duration such as "2h 14m", "4m 03s", or "45s".

    Raises:
        None: Invalid values return "0s".
    """
    try:
        total = max(0, int(seconds))
    except (TypeError, ValueError):
        return "0s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"
