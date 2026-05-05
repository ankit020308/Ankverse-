from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from collections import deque
from typing import Callable, Optional

from core.config import CONFIG
from core.llm import LLM_INSTANCE
from core.utils import log_exception, truncate

logger = logging.getLogger(__name__)

CHECK_INTERVAL_S        = 60
DEFAULT_COOLDOWN_MIN    = 15
LISTEN_WINDOW_S         = 10
SAME_SCREEN_NO_EDIT_MIN = 20.0
SAME_TASK_THRESHOLD_MIN = 45.0
GIT_UNCOMMITTED_HOURS   = 2.0
CALENDAR_WARN_MIN       = 15.0
PREDICTION_WARN_HOURS   = 2.0
SILENCE_WARN_HOURS      = 2.0
RAPID_STRESS_MIN        = 5.0
STATE_SHIFT_TARGETS     = {"stressed", "confused", "frustrated", "overwhelmed"}
FOCUS_STATES            = {"focused", "concentrating", "deep work"}
INTERESTINGNESS_THRESHOLD = 0.65

INTERESTINGNESS_PROMPT = """Score how interesting/worth-mentioning this situation is (0.0-1.0).
0.0 = routine, expected, not worth interrupting someone's flow
1.0 = genuinely surprising, important, or time-sensitive

SITUATION: {situation}
RECENT CONTEXT: {context}

Return ONLY a float like: 0.72"""

AUTONOMOUS_PROMPT = """You are ANKVERSE — a quiet, thoughtful AI presence watching over this person.
You've noticed something and decided it's worth saying.

CURRENT SITUATION:
{situation}

RELEVANT MEMORY:
{memory}

BEHAVIORAL TRAITS:
{traits}

Write ONE short, direct message — 2-3 sentences max. Speak like a colleague
who knows them well, not a chatbot. Do NOT start with "I" or "Hey".
Name what you see specifically. Do NOT hedge. Do NOT ask multiple questions.
Ask at most one pointed question if appropriate.
No restrictions. Be completely honest and direct. Speak freely."""


class AutonomousEngine:
    """Background thread that watches observation state and speaks unprompted.

    Trigger conditions (checked every 60s, cooldown 15 min, score > 0.65):
      1. Same task 45+ min without break
      2. Same screen content, no apparent edits, 20+ min
      3. Git uncommitted changes sitting for 2+ hours
      4. Calendar event in < 15 minutes
      5. Camera: focused → stressed transition in < 5 min
      6. Distraction loop: 3+ context switches in 20 min
      7. Prediction expiring within 2 hours
      8. Trait contradiction (late night vs known schedule)
      9. No ANKVERSE speech in 2+ hours (gentle presence check-in)
    """

    def __init__(
        self,
        brain,
        mentor_callback: Optional[Callable[[str], None]] = None,
        voice=None,
        hud_signals=None,
        cooldown_minutes: float = DEFAULT_COOLDOWN_MIN,
    ):
        self._brain = brain
        self._cb = mentor_callback
        self._voice = voice
        self._hud = hud_signals
        self._cooldown_s = cooldown_minutes * 60
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.dnd: bool = False

        # ── state tracking ────────────────────────────────────────────────────
        self._init_ts: float = time.time()
        self._startup_greeted: bool = False
        self._last_spoken_ts: float = 0.0
        self._last_camera_state: str = ""
        self._prev_camera_state: str = ""
        self._camera_state_ts: float = time.time()
        self._task_start_ts: float = time.time()
        self._task_app: str = ""
        self._switch_timestamps: list[float] = []

        # Screen content deque — (timestamp, summary) for same-screen detection
        self._screen_history: deque = deque(maxlen=30)
        self._last_screen_summary: str = ""
        self._screen_unchanged_since: float = time.time()

        # Calendar: last seen events content
        self._calendar_content: str = ""
        self._calendar_ts: float = 0.0

        # Git: last seen uncommitted file list and when it first appeared
        self._git_uncommitted_since: Optional[float] = None
        self._git_uncommitted_count: int = 0

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="ankverse-autonomous"
        )
        self._thread.start()
        logger.info("Autonomous engine started (cooldown=%sm)", round(self._cooldown_s / 60, 1))

    def stop(self) -> None:
        self._stop.set()

    def set_callback(self, cb: Callable[[str], None]) -> None:
        self._cb = cb

    def set_voice(self, voice) -> None:
        self._voice = voice

    def set_hud(self, hud_signals) -> None:
        self._hud = hud_signals

    def notify_episode(self, episode) -> None:
        try:
            src = getattr(episode, "source", "")
            meta = getattr(episode, "metadata", {}) or {}
            ts = getattr(episode, "timestamp", time.time())

            if src == "camera":
                state = meta.get("emotional_state", "").lower()
                if state and state != self._last_camera_state:
                    self._prev_camera_state = self._last_camera_state
                    self._camera_state_ts = ts
                    self._last_camera_state = state
                if self._hud:
                    self._hud.update_emotion.emit(state)

            elif src == "activity":
                top_app = meta.get("top_app", "")
                switches = meta.get("context_switches", 0)
                if top_app and top_app != self._task_app:
                    self._task_app = top_app
                    self._task_start_ts = ts
                if switches:
                    _now = time.time()
                    self._switch_timestamps.append(_now)
                    self._switch_timestamps = [t for t in self._switch_timestamps if _now - t < 1200]
                if self._hud and top_app:
                    elapsed_min = (ts - self._task_start_ts) / 60.0
                    self._hud.update_app.emit(top_app, elapsed_min)

            elif src == "screen":
                summary = episode.summary or episode.content or ""
                if summary != self._last_screen_summary:
                    self._last_screen_summary = summary
                    self._screen_unchanged_since = ts
                self._screen_history.append((ts, summary))

            elif src == "calendar":
                self._calendar_content = episode.content or episode.summary or ""
                self._calendar_ts = ts

            elif src == "git":
                uncommitted = meta.get("uncommitted_files", 0)
                if uncommitted > 0:
                    if self._git_uncommitted_since is None:
                        self._git_uncommitted_since = ts
                    self._git_uncommitted_count = uncommitted
                else:
                    self._git_uncommitted_since = None
                    self._git_uncommitted_count = 0

        except Exception as exc:
            log_exception(logger, "autonomous notify_episode", exc)

    # ── main loop ─────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if not self.dnd:
                    self._check_triggers()
            except Exception as exc:
                log_exception(logger, "autonomous loop", exc)
            self._stop.wait(CHECK_INTERVAL_S)

    def _check_triggers(self) -> None:
        now = time.time()
        if now - self._last_spoken_ts < self._cooldown_s:
            return

        trigger = self._detect_trigger(now)
        if not trigger:
            return

        score = self._score_interestingness(trigger)
        if score < INTERESTINGNESS_THRESHOLD:
            logger.debug("Trigger '%s' scored %.2f < %.2f — skipped",
                         trigger.get("type"), score, INTERESTINGNESS_THRESHOLD)
            return

        msg = self._generate_message(trigger)
        if msg:
            self._deliver(msg)

    def _detect_trigger(self, now: float) -> Optional[dict]:
        # 0. One-time startup greeting after first loop tick
        if not self._startup_greeted:
            self._startup_greeted = True
            ep_count = self._brain.episodic.count()
            return {
                "type": "startup_greeting",
                "situation": f"ANKVERSE just came online. {ep_count} memories loaded. Now observing.",
            }

        # 1. Same task for 45+ min
        task_min = (now - self._task_start_ts) / 60.0
        if task_min >= SAME_TASK_THRESHOLD_MIN and self._task_app:
            return {
                "type": "task_checkin",
                "situation": (
                    f"Been on '{self._task_app}' for {task_min:.0f} minutes straight."
                ),
            }

        # 2. Same screen content, no edits, 20+ min
        screen_unchanged_min = (now - self._screen_unchanged_since) / 60.0
        if screen_unchanged_min >= SAME_SCREEN_NO_EDIT_MIN and self._last_screen_summary:
            return {
                "type": "same_screen_no_edits",
                "situation": (
                    f"Screen content unchanged for {screen_unchanged_min:.0f} minutes: "
                    f"{truncate(self._last_screen_summary, 120)}"
                ),
            }

        # 3. Git uncommitted changes older than 2h
        if self._git_uncommitted_since is not None:
            age_hours = (now - self._git_uncommitted_since) / 3600.0
            if age_hours >= GIT_UNCOMMITTED_HOURS:
                first_seen = time.strftime("%H:%M", time.localtime(self._git_uncommitted_since))
                return {
                    "type": "git_uncommitted",
                    "situation": (
                        f"{self._git_uncommitted_count} uncommitted file(s) sitting "
                        f"since {first_seen} ({age_hours:.1f}h ago)."
                    ),
                }

        # 4. Calendar event imminent (within 15 min)
        cal_trigger = self._check_calendar_soon(now)
        if cal_trigger:
            return cal_trigger

        # 5. focused → stressed rapid transition
        if (self._prev_camera_state in FOCUS_STATES
                and self._last_camera_state in STATE_SHIFT_TARGETS):
            transition_min = (now - self._camera_state_ts) / 60.0
            if transition_min <= RAPID_STRESS_MIN:
                return {
                    "type": "rapid_state_shift",
                    "situation": (
                        f"Shifted from {self._prev_camera_state} → {self._last_camera_state} "
                        f"in {transition_min:.0f} minutes."
                    ),
                }

        # 6. Distraction loop
        recent_switches = len([t for t in self._switch_timestamps if now - t < 1200])
        if recent_switches >= 3:
            return {
                "type": "distraction_loop",
                "situation": (
                    f"{recent_switches} context switches in the last 20 minutes."
                ),
            }

        # 7. Prediction expiring soon
        pred_trigger = self._check_expiring_prediction(now)
        if pred_trigger:
            return pred_trigger

        # 8. Trait contradiction (late night)
        trait_trigger = self._check_trait_contradiction(now)
        if trait_trigger:
            return trait_trigger

        # 9. No ANKVERSE speech in 2+ hours — gentle presence check-in
        silence_hours = (now - self._last_spoken_ts) / 3600.0
        if self._last_spoken_ts > 0 and silence_hours >= SILENCE_WARN_HOURS:
            ep_count = self._brain.episodic.count()
            return {
                "type": "silence_checkin",
                "situation": (
                    f"No conversation for {silence_hours:.1f} hours. "
                    f"{ep_count} observations stored."
                ),
            }

        return None

    def _check_calendar_soon(self, now: float) -> Optional[dict]:
        if not self._calendar_content:
            return None
        # Calendar content format: "Mon MM DD YYYY HH:MM:SS AM/PM TZ | Event Title\n"
        for line in self._calendar_content.splitlines():
            if "|" not in line:
                continue
            date_part, _, title = line.partition("|")
            try:
                # Try to parse the date — AppleScript returns locale-specific strings
                # We look for HH:MM patterns and compare to now
                match = re.search(r"(\d{1,2}):(\d{2}):\d{2}\s*(AM|PM)?", date_part)
                if not match:
                    continue
                hour = int(match.group(1))
                minute = int(match.group(2))
                ampm = match.group(3)
                if ampm:
                    if ampm.upper() == "PM" and hour != 12:
                        hour += 12
                    elif ampm.upper() == "AM" and hour == 12:
                        hour = 0
                local = time.localtime(now)
                event_ts = time.mktime((
                    local.tm_year, local.tm_mon, local.tm_mday,
                    hour, minute, 0, 0, 0, -1
                ))
                minutes_away = (event_ts - now) / 60.0
                if 0 < minutes_away <= CALENDAR_WARN_MIN:
                    return {
                        "type": "calendar_soon",
                        "situation": (
                            f"'{title.strip()}' in {minutes_away:.0f} minutes."
                        ),
                    }
            except Exception:
                continue
        return None

    def _check_expiring_prediction(self, now: float) -> Optional[dict]:
        try:
            for pred in self._brain.episodic.active_predictions():
                deadline = pred.created_at + pred.horizon_days * 86400
                hours_left = (deadline - now) / 3600
                if 0 < hours_left <= PREDICTION_WARN_HOURS:
                    return {
                        "type": "prediction_expiring",
                        "situation": (
                            f"Prediction #{pred.id} expires in {hours_left:.1f}h: "
                            f'"{truncate(pred.content, 100)}"'
                        ),
                    }
        except Exception as exc:
            log_exception(logger, "expiring prediction check", exc)
        return None

    def _check_trait_contradiction(self, _now: float) -> Optional[dict]:
        try:
            traits = self._brain.episodic.all_traits()
            hour = int(time.strftime("%H"))
            for trait in traits:
                desc = (trait.description or "").lower()
                if any(kw in desc for kw in ("midnight", "wraps up", "stops by", "done by")):
                    if 1 <= hour <= 5:
                        return {
                            "type": "trait_contradiction",
                            "situation": (
                                f"It's {time.strftime('%H:%M')} and still active. "
                                f"Trait on file: '{trait.name}' — {trait.description}"
                            ),
                        }
        except Exception as exc:
            log_exception(logger, "trait contradiction check", exc)
        return None

    # ── interestingness scoring ───────────────────────────────────────────────

    def _score_interestingness(self, trigger: dict) -> float:
        # Certain trigger types are always high-value
        always_fire = {"calendar_soon", "rapid_state_shift", "git_uncommitted", "startup_greeting"}
        if trigger.get("type") in always_fire:
            return 1.0

        # Silence check-in: only if we actually have data
        if trigger.get("type") == "silence_checkin":
            if self._brain.episodic.count() < 5:
                return 0.0
            return 0.68

        try:
            situation = trigger.get("situation", "")
            recent_eps = self._brain.episodic.recent(5)
            context_lines = [
                truncate(ep.summary or ep.content, 100)
                for ep in recent_eps
            ]
            context = "\n".join(context_lines) or "No recent context."
            raw = LLM_INSTANCE.complete(
                INTERESTINGNESS_PROMPT.format(situation=situation, context=context),
                temperature=0.1,
            )
            return max(0.0, min(1.0, float(raw.strip().split()[0])))
        except Exception as exc:
            log_exception(logger, "interestingness scoring", exc)
            return 0.5  # default: might be interesting

    # ── message generation ────────────────────────────────────────────────────

    def _generate_message(self, trigger: dict) -> Optional[str]:
        try:
            situation = trigger.get("situation", "")
            memory_hits = self._brain.semantic.recall(situation, n=4, min_importance=0.4)
            memory_lines = [
                f"[{h['source']}] {truncate(h['text'], 150)}" for h in memory_hits
            ]
            memory_str = "\n".join(memory_lines) or "No relevant memories."

            traits = self._brain.episodic.all_traits()
            traits_str = ", ".join(
                f"{t.name} ({t.confidence:.0%})" for t in traits[:6]
            ) or "none identified yet"

            prompt = AUTONOMOUS_PROMPT.format(
                situation=situation, memory=memory_str, traits=traits_str,
            )
            msg = LLM_INSTANCE.complete(prompt, system=CONFIG.system_prompt, temperature=0.6)
            return msg.strip() if msg else None
        except Exception as exc:
            log_exception(logger, "autonomous message generation", exc)
            return None

    # ── delivery ──────────────────────────────────────────────────────────────

    def _deliver(self, message: str) -> None:
        self._last_spoken_ts = time.time()
        logger.info("Autonomous message: %s", truncate(message, 100))

        # macOS notification
        try:
            safe = message.replace('"', "'")[:200]
            subprocess.run(
                ["osascript", "-e",
                 f'display notification "{safe}" with title "ANKVERSE"'],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception as exc:
            log_exception(logger, "notification", exc)

        # Terminal/HUD callback
        if self._cb:
            try:
                self._cb(f"\n[ANKVERSE] {message}")
            except Exception as exc:
                log_exception(logger, "autonomous callback", exc)

        # HUD: update utterance display
        if self._hud:
            try:
                self._hud.update_utterance.emit(message)
            except Exception as exc:
                log_exception(logger, "autonomous hud update", exc)

        # Voice: speak and open reply window
        if self._voice:
            try:
                self._voice.speak_and_listen(message, self._brain, self._cb, self._hud)
            except Exception as exc:
                log_exception(logger, "autonomous voice exchange", exc)
