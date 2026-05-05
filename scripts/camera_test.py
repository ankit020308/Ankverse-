#!/usr/bin/env python3
"""
Standalone ANKVERSE camera bootstrap.
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import requests


ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "data" / "camera_test_log.jsonl"
OLLAMA_BASE_URL = "http://localhost:11434"
VISION_MODEL = "llava:7b"
ANALYSIS_INTERVAL_SECONDS = 60

VISION_PROMPT = (
    "You are observing a person at their computer. Describe in one\n"
    "   sentence: their emotional state, their posture, and what they\n"
    "   appear to be doing. Be direct. No hedging. No 'it appears'.\n"
    "   State what you see as fact."
)

SIGNALS = (
    "stress",
    "tired",
    "distracted",
    "frustrated",
    "phone",
    "away",
    "confused",
)


def _ollama_ready() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _installed_models() -> set[str]:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        r.raise_for_status()
        return {m.get("name", "") for m in r.json().get("models", [])}
    except requests.RequestException:
        return set()


def _ensure_llava() -> None:
    if not _ollama_ready():
        raise RuntimeError("Ollama is not running. Start it with: brew services start ollama")

    installed = _installed_models()
    if VISION_MODEL in installed:
        return

    print(f"Pulling {VISION_MODEL}...", flush=True)
    result = subprocess.run(
        ["ollama", "pull", VISION_MODEL],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ollama pull {VISION_MODEL} failed")


def _frame_to_b64(frame) -> str:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Could not encode camera frame")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _analyze(frame) -> str:
    b64 = _frame_to_b64(frame)
    r = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": VISION_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": VISION_PROMPT,
                    "images": [b64],
                }
            ],
            "stream": False,
            "options": {"temperature": 0.1},
        },
        timeout=180,
    )
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "").strip()


def _detect_signal(text: str) -> Optional[str]:
    low = text.lower()
    for signal in SIGNALS:
        if signal in low:
            return signal
    if "stressed" in low:
        return "stress"
    if "fatigue" in low or "exhausted" in low:
        return "tired"
    if "looking at a phone" in low or "holding a phone" in low:
        return "phone"
    return None


def _emotional_state(text: str) -> str:
    low = text.lower()
    states = (
        "stressed",
        "tired",
        "distracted",
        "frustrated",
        "confused",
        "focused",
        "calm",
        "neutral",
        "away",
    )
    for state in states:
        if state in low:
            return state
    if "stress" in low:
        return "stressed"
    return "unknown"


def _mentor_followup(signal: str) -> str:
    return {
        "stress": "Name the pressure instead of carrying it silently.",
        "tired": "You need to decide what still deserves energy tonight.",
        "distracted": "Are you avoiding the task, or has the task gone unclear?",
        "frustrated": "Step back before the frustration starts making decisions.",
        "phone": "Is the phone helping you, or pulling you out of your own work?",
        "away": "Return cleanly, or take the break deliberately.",
        "confused": "Say the unclear part out loud and reduce the problem.",
    }.get(signal, "Pay attention to what this moment is telling you.")


def _mentor_box(observation: str, signal: str) -> str:
    one_sentence = observation.strip().replace("\n", " ")
    if "." in one_sentence:
        one_sentence = one_sentence.split(".", 1)[0].strip() + "."
    return (
        "╔══ ANKVERSE ══╗\n"
        f"{one_sentence}\n"
        f"{_mentor_followup(signal)}\n"
        "╚══════════════╝"
    )


def _log(raw_output: str, mentor_message: Optional[str], emotional_state: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "raw_vision_output": raw_output,
        "mentor_message_if_any": mentor_message,
        "emotional_state": emotional_state,
    }
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise RuntimeError("Could not open MacBook camera")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def _read_frame(cap: cv2.VideoCapture):
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Could not capture camera frame")
    return frame


def _analyze_and_print(frame) -> None:
    raw = _analyze(frame)
    print(raw, flush=True)
    signal = _detect_signal(raw)
    mentor = _mentor_box(raw, signal) if signal else None
    if mentor:
        print(mentor, flush=True)
    _log(raw, mentor, _emotional_state(raw))


def main() -> int:
    _ensure_llava()
    cap = _open_camera()
    cv2.namedWindow("ANKVERSE Camera Test", cv2.WINDOW_NORMAL)

    try:
        for _ in range(10):
            frame = _read_frame(cap)
            cv2.imshow("ANKVERSE Camera Test", frame)
            cv2.waitKey(60)

        frame = _read_frame(cap)
        cv2.imshow("ANKVERSE Camera Test", frame)
        cv2.waitKey(1)
        _analyze_and_print(frame)

        next_analysis = time.time() + ANALYSIS_INTERVAL_SECONDS
        while True:
            frame = _read_frame(cap)
            cv2.imshow("ANKVERSE Camera Test", frame)
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                break

            now = time.time()
            if now >= next_analysis:
                _analyze_and_print(frame)
                next_analysis = now + ANALYSIS_INTERVAL_SECONDS
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as exc:
        print(f"camera_test error: {exc}", file=sys.stderr)
        raise SystemExit(1)
