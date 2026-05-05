"""
Module: camera.py
Purpose: Captures webcam frames and converts visual behavior into camera episodes.
Owned by: ANKVERSE Ingestion
Dependencies: base64, logging, subprocess, threading, time, cv2, requests
Thread safety: Yes; state transitions are protected by a lock on the source thread.
"""
from __future__ import annotations

import base64
import logging
import os
import subprocess
import threading
import time
from collections import deque
from typing import Optional

import requests

from core.config import CONFIG
from core.utils import log_exception, safe_json_parse, truncate
from ingestion.pipeline import BaseSource
from memory.schema import Episode

os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_AVFOUNDATION", "1")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_FFMPEG", "0")


try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from interface.notifications import notify_mentor
except Exception:
    notify_mentor = None


logger = logging.getLogger(__name__)

DEFAULT_VISION_MODEL = "llava:7b"
MODEL_CHECK_TIMEOUT_SECONDS = 5
SUBPROCESS_TIMEOUT_SECONDS = 10
VISION_TIMEOUT_SECONDS = 180
JPEG_QUALITY = 82
CAMERA_WARMUP_FRAMES = 4
RAW_OUTPUT_LIMIT = 240
SUMMARY_LIMIT = 140
HIGH_IMPORTANCE = 0.85
FOCUS_IMPORTANCE = 0.6
DEFAULT_IMPORTANCE = 0.4
ABSENT_IMPORTANCE = 0.5

VISION_ANALYSIS_PROMPT = """Analyze this image of a person at their computer. Return ONLY a JSON object.

{
  "present": true/false,
  "emotional_state": one of ["focused", "stressed", "tired", "distracted", "calm", "frustrated", "confused", "absent", "unknown"],
  "physical_signals": ["furrowed_brow", "tense_jaw", "leaning_in", "eyes_darting", "heavy_eyelids", "head_dropping", "slouching", "looking_away", "looking_at_phone", "rubbing_eyes", "leaning_back", "upright_engaged"],
  "attention": one of ["on_screen", "off_screen", "eyes_closed", "away"],
  "environment": ["dark_room", "bright_light", "late_night_lighting", "messy_desk", "clean_desk", "multiple_screens"],
  "confidence": 0.0-1.0,
  "raw_description": "one sentence factual description of what you see"
}

No hedging. No markdown. Return ONLY the JSON object."""


def _model_name() -> str:
    return DEFAULT_VISION_MODEL


def _installed_models() -> set[str]:
    try:
        response = requests.get(f"{CONFIG.llm.base_url}/api/tags", timeout=MODEL_CHECK_TIMEOUT_SECONDS)
        response.raise_for_status()
        return {model.get("name", "") for model in response.json().get("models", [])}
    except requests.RequestException as exc:
        log_exception(logger, "camera model list", exc)
        return set()


def _ensure_model(model: str) -> None:
    if model in _installed_models():
        return
    try:
        result = subprocess.run(
            ["ollama", "pull", model],
            capture_output=True,
            text=True,
            check=False,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            logger.debug("camera pull model %s failed: %s", model, result.stderr.strip())
    except subprocess.TimeoutExpired as exc:
        log_exception(logger, f"camera pull model {model}", exc)
    except OSError as exc:
        log_exception(logger, f"camera pull model {model}", exc)
    except Exception as exc:
        log_exception(logger, f"camera pull model {model}", exc)


def _frame_to_b64(frame) -> Optional[str]:
    try:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return None
        return base64.b64encode(encoded.tobytes()).decode("ascii")
    except Exception as exc:
        log_exception(logger, "camera frame encode", exc)
        return None


def _state_from_text(text: str) -> str:
    low = text.lower()
    mapping = {
        "stress": "stressed",
        "stressed": "stressed",
        "tired": "tired",
        "fatigue": "tired",
        "exhausted": "tired",
        "distracted": "distracted",
        "frustrated": "frustrated",
        "confused": "confused",
        "focused": "focused",
        "calm": "calm",
        "away": "absent",
        "absent": "absent",
    }
    for key, state in mapping.items():
        if key in low:
            return state
    return "unknown"


def _signals_from_text(text: str) -> list[str]:
    low = text.lower()
    signals = []
    if "phone" in low:
        signals.append("looking_at_phone")
    if "away" in low or "looking away" in low:
        signals.append("looking_away")
    if "slouch" in low:
        signals.append("slouching")
    if "tired" in low or "heavy eyelid" in low or "rubbing" in low:
        signals.append("heavy_eyelids")
    if "stress" in low or "tense" in low:
        signals.append("tense_jaw")
    return signals


def _normalize_analysis(raw: str) -> dict:
    parsed = safe_json_parse(raw)
    if parsed is None:
        return {
            "present": "absent" not in raw.lower(),
            "emotional_state": _state_from_text(raw),
            "physical_signals": _signals_from_text(raw),
            "attention": "away" if "away" in raw.lower() else "unknown",
            "environment": [],
            "confidence": 0.4,
            "raw_description": raw.strip(),
        }

    parsed["present"] = bool(parsed.get("present", True))
    parsed["emotional_state"] = str(parsed.get("emotional_state") or "unknown").lower()
    parsed["physical_signals"] = list(parsed.get("physical_signals") or [])
    parsed["attention"] = str(parsed.get("attention") or "unknown").lower()
    parsed["environment"] = list(parsed.get("environment") or [])
    parsed["confidence"] = float(parsed.get("confidence") or 0.5)
    parsed["raw_description"] = str(parsed.get("raw_description") or raw).strip()
    return parsed


def _stress_response() -> str:
    return "[ANKVERSE OBSERVES] You look stressed right now. Name the real pressure before you keep pushing."


def _distracted_response(minutes: int) -> str:
    return (
        f"[ANKVERSE OBSERVES] You've been away or distracted for {minutes} minutes. "
        "Are you resting, avoiding, or unclear on the next step?"
    )


def _tired_response() -> str:
    timestamp = time.strftime("%H:%M")
    return f"[ANKVERSE OBSERVES] It's {timestamp} and you look tired. Decide what still deserves energy tonight."


def _absent_return_response(absent_minutes: int) -> str:
    return f"[ANKVERSE OBSERVES] You were away for {absent_minutes} minutes. Return cleanly, or take the break deliberately."


def _focus_block_response(minutes: int) -> str:
    return f"[ANKVERSE OBSERVES] You've been locked in for {minutes} minutes. Good. Protect the thread."


def _phone_response(count: int, window_minutes: int) -> str:
    return (
        f"[ANKVERSE OBSERVES] You've checked your phone {count} times "
        f"in the last {window_minutes} minutes. Is it useful, or is it pulling you out?"
    )


def _confused_response() -> str:
    return "[ANKVERSE OBSERVES] You look confused. Say the unclear part out loud and reduce the problem."


class CameraStateTracker:
    """Tracks behavior state across camera frames.

    Created by CameraSource and destroyed with the source instance. It runs
    only on the camera ingestion thread unless tested directly. It must not
    call LLMs, write memory, or perform notifications.
    """

    FOCUS_THRESHOLD_MINUTES = 25
    DISTRACTION_THRESHOLD_MINUTES = 4
    ABSENT_THRESHOLD_MINUTES = 10
    PHONE_WINDOW_MINUTES = 15
    PHONE_COUNT_THRESHOLD = 3
    STRESS_NOTIFY_COOLDOWN_SECONDS = 600.0
    TIRED_NOTIFY_COOLDOWN_SECONDS = 3600.0
    CONFUSED_NOTIFY_COOLDOWN_SECONDS = 600.0

    def __init__(self):
        """Initialize rolling state windows.

        Args:
            None.

        Returns:
            None: State tracker is empty and ready.

        Raises:
            None.
        """
        self._lock = threading.Lock()
        self._frames: deque[tuple[float, dict]] = deque(maxlen=60)
        self._focus_start: Optional[float] = None
        self._focus_notified_at: Optional[float] = None
        self._distracted_start: Optional[float] = None
        self._distracted_notified = False
        self._absent_start: Optional[float] = None
        self._absent_notified = False
        self._was_absent = False
        self._phone_checks: deque[float] = deque()
        self._phone_notified_count = 0
        self._stress_notified_at: Optional[float] = None
        self._tired_notified_at: Optional[float] = None
        self._confused_notified_at: Optional[float] = None

    def push(self, ts: float, analysis: dict) -> list[str]:
        """Add one frame analysis and return mentor messages.

        Args:
            ts: Unix timestamp for the frame.
            analysis: Normalized camera analysis dictionary.

        Returns:
            list[str]: Mentor messages generated by sustained patterns.

        Raises:
            None: State failures are logged and return [].
        """
        try:
            with self._lock:
                self._frames.append((ts, analysis))
                self._gc_phone_checks(ts)
                return self._messages_for_state(ts, analysis)
        except Exception as exc:
            log_exception(logger, "camera state push", exc)
            return []

    @staticmethod
    def _cooldown_ready(now: float, previous: Optional[float], cooldown: float) -> bool:
        return previous is None or now - previous >= cooldown

    def _messages_for_state(self, ts: float, analysis: dict) -> list[str]:
        messages: list[str] = []
        present = bool(analysis.get("present", False))
        state = str(analysis.get("emotional_state", "unknown")).lower()
        attention = str(analysis.get("attention", "unknown")).lower()
        signals = set(analysis.get("physical_signals") or [])

        if not present or state == "absent" or attention == "away":
            self._track_absence(ts)
            return messages

        if self._was_absent and self._absent_start is not None:
            messages.append(_absent_return_response(int((ts - self._absent_start) / 60.0)))
            self._was_absent = False
        self._absent_start = None
        self._absent_notified = False

        self._track_focus(ts, state, attention, messages)
        self._track_distraction(ts, state, attention, messages)
        self._track_stress(ts, state, signals, messages)
        self._track_tired(ts, state, signals, messages)
        self._track_confusion(ts, state, messages)
        self._track_phone(ts, signals, messages)
        return messages

    def _track_absence(self, ts: float) -> None:
        if self._absent_start is None:
            self._absent_start = ts
            self._was_absent = False
            self._absent_notified = False
        absent_duration = (ts - self._absent_start) / 60.0
        if absent_duration >= self.ABSENT_THRESHOLD_MINUTES and not self._absent_notified:
            self._absent_notified = True
            self._was_absent = True
        self._focus_start = None
        self._focus_notified_at = None
        self._distracted_start = None
        self._distracted_notified = False

    def _track_focus(self, ts: float, state: str, attention: str, messages: list[str]) -> None:
        if state in ("focused", "calm") and attention == "on_screen":
            if self._focus_start is None:
                self._focus_start = ts
                self._focus_notified_at = None
            focused_min = (ts - self._focus_start) / 60.0
            if focused_min >= self.FOCUS_THRESHOLD_MINUTES:
                last_min = (
                    (self._focus_notified_at - self._focus_start) / 60.0
                    if self._focus_notified_at else 0.0
                )
                if focused_min - last_min >= self.FOCUS_THRESHOLD_MINUTES:
                    messages.append(_focus_block_response(int(focused_min)))
                    self._focus_notified_at = ts
            self._distracted_start = None
            self._distracted_notified = False
            return
        self._focus_start = None
        self._focus_notified_at = None

    def _track_distraction(self, ts: float, state: str, attention: str, messages: list[str]) -> None:
        if attention in ("off_screen", "eyes_closed") or state == "distracted":
            if self._distracted_start is None:
                self._distracted_start = ts
                self._distracted_notified = False
            distracted_min = (ts - self._distracted_start) / 60.0
            if distracted_min >= self.DISTRACTION_THRESHOLD_MINUTES and not self._distracted_notified:
                self._distracted_notified = True
                messages.append(_distracted_response(int(distracted_min)))
            return
        self._distracted_start = None
        self._distracted_notified = False

    def _track_stress(self, ts: float, state: str, signals: set[str], messages: list[str]) -> None:
        stress_signals = {"furrowed_brow", "tense_jaw", "leaning_in", "eyes_darting"}
        if state in ("stressed", "frustrated") or len(stress_signals & signals) >= 2:
            if self._cooldown_ready(ts, self._stress_notified_at, self.STRESS_NOTIFY_COOLDOWN_SECONDS):
                messages.append(_stress_response())
                self._stress_notified_at = ts

    def _track_tired(self, ts: float, state: str, signals: set[str], messages: list[str]) -> None:
        tired_signals = {"heavy_eyelids", "head_dropping", "slouching", "rubbing_eyes"}
        hour = int(time.strftime("%H"))
        is_late = hour >= 22 or hour <= 5
        if state == "tired" or len(tired_signals & signals) >= 2 or (is_late and tired_signals & signals):
            if self._cooldown_ready(ts, self._tired_notified_at, self.TIRED_NOTIFY_COOLDOWN_SECONDS):
                messages.append(_tired_response())
                self._tired_notified_at = ts

    def _track_confusion(self, ts: float, state: str, messages: list[str]) -> None:
        if state == "confused" and self._cooldown_ready(
            ts,
            self._confused_notified_at,
            self.CONFUSED_NOTIFY_COOLDOWN_SECONDS,
        ):
            messages.append(_confused_response())
            self._confused_notified_at = ts

    def _track_phone(self, ts: float, signals: set[str], messages: list[str]) -> None:
        if "looking_at_phone" not in signals:
            return
        self._phone_checks.append(ts)
        recent_count = len(self._phone_checks)
        if recent_count >= self.PHONE_COUNT_THRESHOLD and recent_count > self._phone_notified_count:
            messages.append(_phone_response(recent_count, self.PHONE_WINDOW_MINUTES))
            self._phone_notified_count = recent_count

    def _gc_phone_checks(self, now: float) -> None:
        window = self.PHONE_WINDOW_MINUTES * 60.0
        while self._phone_checks and now - self._phone_checks[0] > window:
            self._phone_checks.popleft()
        if not self._phone_checks:
            self._phone_notified_count = 0


class CameraSource(BaseSource):
    """OpenCV webcam source for behavioral observation.

    Created by IngestionPipeline and run on the ingest-camera daemon thread.
    It must not persist memory directly or block indefinitely; collect() returns
    Episode objects and handles camera/model failures safely.

    The VideoCapture device is opened once and kept open to avoid repeatedly
    hammering the macOS AVFoundation stack, which causes system-level crashes.
    """

    name = "camera"

    def __init__(self):
        self._state = CameraStateTracker()
        self._model = _model_name()
        self._model_checked = False
        self.on_mentor_message = None
        self._camera_unavail_warned = False
        self._cap: Optional[object] = None  # persistent VideoCapture

    def _open_camera(self) -> bool:
        """Open the camera device once and keep it open. Returns True on success."""
        if not CV2_AVAILABLE:
            return False
        for index in (0, 1):
            cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                # Drain warmup frames so the sensor is ready
                for _ in range(CAMERA_WARMUP_FRAMES):
                    cap.read()
                self._cap = cap
                self._camera_unavail_warned = False
                logger.info("Camera opened on index %d", index)
                return True
            cap.release()
        if not self._camera_unavail_warned:
            logger.warning("Camera index 0 and 1 unavailable; backend conflict or permission issue")
            self._camera_unavail_warned = True
        return False

    def close(self) -> None:
        """Release the camera device."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def collect(self) -> list[Episode]:
        """Capture, analyze, and return one camera episode.

        Args:
            None.

        Returns:
            list[Episode]: A single camera episode, or [] when unavailable.

        Raises:
            None: All camera and Ollama failures are logged and return [].
        """
        try:
            b64 = self._capture_frame_b64()
            if b64 is None:
                return []
            analysis = self._analyze(b64)
            if analysis is None:
                return []
            return [self._episode_from_analysis(analysis)]
        except Exception as exc:
            log_exception(logger, "camera collect", exc)
            return []

    def _capture_frame_b64(self) -> Optional[str]:
        if not CV2_AVAILABLE:
            logger.debug("OpenCV is not available; camera source disabled for this cycle")
            return None

        # Re-open only if not already open
        if self._cap is None or not self._cap.isOpened():
            if not self._open_camera():
                return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            logger.debug("Camera frame capture failed; will re-open next cycle")
            self.close()
            return None
        return _frame_to_b64(frame)

    def _analyze(self, b64: str) -> Optional[dict]:
        if not self._model_checked:
            _ensure_model(self._model)
            self._model_checked = True
        try:
            response = requests.post(
                f"{CONFIG.llm.base_url}/api/chat",
                json={
                    "model": self._model,
                    "messages": [
                        {
                            "role": "user",
                            "content": VISION_ANALYSIS_PROMPT,
                            "images": [b64],
                        }
                    ],
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=VISION_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            raw = response.json().get("message", {}).get("content", "").strip()
            if not raw:
                return None
            analysis = _normalize_analysis(raw)
            analysis["_raw_vision_output"] = raw
            return analysis
        except requests.RequestException as exc:
            log_exception(logger, "camera vision request", exc)
            return None
        except ValueError as exc:
            log_exception(logger, "camera vision parse", exc)
            return None

    def _route_mentor_message(self, msg: str) -> None:
        logger.info("Mentor message generated from camera: %s", msg)
        if self.on_mentor_message:
            try:
                self.on_mentor_message(msg)
            except Exception as exc:
                log_exception(logger, "camera mentor callback", exc)
        if notify_mentor is not None:
            try:
                notify_mentor(msg)
            except Exception as exc:
                log_exception(logger, "camera mentor notification", exc)

    def _episode_from_analysis(self, analysis: dict) -> Episode:
        timestamp = time.time()
        mentor_messages = self._state.push(timestamp, analysis)
        for message in mentor_messages:
            self._route_mentor_message(message)

        state = analysis.get("emotional_state", "unknown")
        attention = analysis.get("attention", "unknown")
        signals = analysis.get("physical_signals", [])
        raw_description = analysis.get("raw_description", "")
        present = analysis.get("present", False)
        importance = self._importance_for_state(str(state), str(attention), bool(present))

        content_parts = [raw_description]
        if signals:
            content_parts.append(f"Signals: {', '.join(signals)}")
        if analysis.get("_raw_vision_output"):
            content_parts.append(f"Raw: {truncate(analysis['_raw_vision_output'], RAW_OUTPUT_LIMIT)}")
        if mentor_messages:
            content_parts.append(f"Mentor: {' | '.join(mentor_messages)}")

        return Episode(
            id=None,
            timestamp=timestamp,
            source="camera",
            content=" | ".join(part for part in content_parts if part),
            summary=f"[{state}/{attention}] {truncate(raw_description, SUMMARY_LIMIT)}",
            tags=["camera", str(state), str(attention)] + list(signals[:6]),
            importance=importance,
            metadata={
                "emotional_state": state,
                "attention": attention,
                "physical_signals": signals,
                "environment": analysis.get("environment", []),
                "present": present,
                "confidence": analysis.get("confidence", 0.5),
                "mentor_messages": mentor_messages,
                "raw_vision_output": analysis.get("_raw_vision_output", ""),
                "vision_model": self._model,
            },
        )

    @staticmethod
    def _importance_for_state(state: str, attention: str, present: bool) -> float:
        if state in ("stressed", "tired", "frustrated", "confused"):
            return HIGH_IMPORTANCE
        if state == "focused" and attention == "on_screen":
            return FOCUS_IMPORTANCE
        if not present or state == "absent":
            return ABSENT_IMPORTANCE
        return DEFAULT_IMPORTANCE
