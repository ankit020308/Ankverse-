"""
Module: screen.py
Purpose: Captures the macOS screen, OCRs visible text, and summarizes active work.
Owned by: ANKVERSE Ingestion
Dependencies: logging, pathlib, subprocess, tempfile, time, PIL, pytesseract
Thread safety: Yes; runs on one ingestion source thread and stores no shared mutable state outside the instance.
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
import time
from pathlib import Path

from core.llm import LLM_INSTANCE
from core.utils import log_exception, truncate
from ingestion.pipeline import BaseSource
from memory.schema import Episode

try:
    import pytesseract
    from PIL import Image

    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


logger = logging.getLogger(__name__)

SUBPROCESS_TIMEOUT_SECONDS = 10
OCR_MIN_CHARS = 50
OCR_IMAGE_SIZE = (1920, 1080)
OCR_PROMPT_LIMIT = 3000
CONTENT_LIMIT = 1000
FALLBACK_SUMMARY_LIMIT = 200
SCREEN_IMPORTANCE = 0.45

ACTIVE_APP_SCRIPT = """tell application "System Events"
set a to name of first application process whose frontmost is true
set w to ""
try
  tell process a
    set w to name of front window
  end tell
end try
return a & "|||" & w
end tell"""

SCREEN_SUMMARIZE = """The following text was OCR-extracted from a user's screen.
Active app: {app}
Window title: {window}

Summarize in 1-2 sentences what the user is doing. Be specific.
Name files, functions, URLs, or topics visible. Skip generic UI text.

OCR TEXT:
{text}

Summary:"""


def _get_active_app() -> tuple[str, str]:
    try:
        result = subprocess.run(
            ["osascript", "-e", ACTIVE_APP_SCRIPT],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0:
            logger.debug("active app script error: %s", result.stderr.strip())
            return "unknown", ""
        raw = result.stdout.strip()
        if "|||" in raw:
            app, window = raw.split("|||", 1)
            return app.strip(), window.strip()
    except subprocess.TimeoutExpired as exc:
        log_exception(logger, "active app script", exc)
    except OSError as exc:
        log_exception(logger, "active app script", exc)
    except Exception as exc:
        log_exception(logger, "active app script", exc)
    return "unknown", ""


class ScreenSource(BaseSource):
    """Screen OCR ingestion source.

    Created by IngestionPipeline and run on the ingest-screen daemon thread.
    It must not store memory directly or block beyond subprocess timeouts.
    """

    name = "screen"

    def __init__(self):
        """Initialize screen source dedupe state.

        Args:
            None.

        Returns:
            None: Source is ready for collection.

        Raises:
            None.
        """
        self._last_summary = ""

    def collect(self) -> list[Episode]:
        """Capture the screen and return one OCR summary episode.

        Args:
            None.

        Returns:
            list[Episode]: One screen episode, or [] when capture/OCR has no useful text.

        Raises:
            None: All capture, OCR, and LLM failures are logged and return [].
        """
        try:
            if not OCR_AVAILABLE:
                logger.debug("OCR dependencies unavailable; screen source skipped")
                return []
            app, window = _get_active_app()
            text = self._capture_text()
            if len(text) < OCR_MIN_CHARS:
                return []
            summary = self._summarize(app, window, text)
            if summary == self._last_summary:
                return []
            self._last_summary = summary
            return [
                Episode(
                    id=None,
                    timestamp=time.time(),
                    source="screen",
                    content=truncate(text, CONTENT_LIMIT),
                    summary=summary,
                    tags=["screen", "activity", app.lower().replace(" ", "_")],
                    importance=SCREEN_IMPORTANCE,
                    metadata={
                        "active_app": app,
                        "window_title": window,
                        "ocr_chars": len(text),
                    },
                )
            ]
        except Exception as exc:
            log_exception(logger, "screen collect", exc)
            return []

    def _capture_text(self) -> str:
        target = Path(tempfile.gettempdir()) / "ankverse_screen_capture.png"
        try:
            result = subprocess.run(
                ["screencapture", "-x", "-t", "png", str(target)],
                capture_output=True,
                text=True,
                timeout=SUBPROCESS_TIMEOUT_SECONDS,
                check=False,
            )
            if result.returncode != 0:
                logger.debug("screen capture error: %s", result.stderr.strip())
                return ""
            with Image.open(target) as image:
                image.thumbnail(OCR_IMAGE_SIZE)
                return pytesseract.image_to_string(image).strip()
        except subprocess.TimeoutExpired as exc:
            log_exception(logger, "screen capture", exc)
            return ""
        except Exception as exc:
            log_exception(logger, "screen OCR", exc)
            return ""
        finally:
            try:
                target.unlink(missing_ok=True)
            except OSError as exc:
                log_exception(logger, "screen capture cleanup", exc)

    def _summarize(self, app: str, window: str, text: str) -> str:
        prompt = SCREEN_SUMMARIZE.format(
            app=app,
            window=window or "none",
            text=truncate(text, OCR_PROMPT_LIMIT),
        )
        summary = LLM_INSTANCE.complete(prompt, temperature=0.3).strip()
        if summary:
            return summary
        return f"[{app}] {truncate(text, FALLBACK_SUMMARY_LIMIT)}"
