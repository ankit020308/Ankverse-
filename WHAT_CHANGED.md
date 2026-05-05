# WHAT CHANGED — ANKVERSE v0.3.0

## 1. Default mode is now voice-first autonomous — no keyboard required

`main.py` no longer starts a terminal input loop by default.

On `python main.py`:
- Qt app boots, tray icon appears, HUD slides in
- TTS announces "ANKVERSE online. Observing."
- Background threads start: ingestion, synthesis, anomaly, autonomous, always-on VAD
- Process blocks on `app.exec()` — the Qt event loop, not a terminal prompt

`--cli` flag restores the legacy keyboard REPL. `--daemon` runs headless with voice only.

---

## 2. Native macOS desktop UI — `interface/tray.py` + `interface/ui_hud.py`

**`interface/tray.py` — `SystemTray`**
- PyQt6 `QSystemTrayIcon` with a pulsing colored dot icon drawn via `QPainter`/`QRadialGradient`
- Three states: green (observing), amber (speaking), red (DND)
- Pulse animation via `QTimer` at 80ms — alpha cycles via `sin()` for a smooth breathe
- Right-click menu: Show/Hide HUD, DND, Mute Mic, Quit
- Click icon → toggle HUD
- All state changes emitted via `TraySignals(QObject)` for thread-safe wiring

**`interface/ui_hud.py` — `HUD`**
- `Qt.WindowType.WindowStaysOnTopHint | FramelessWindowHint | Tool` — always on top, no chrome
- `setWindowOpacity(0.88)`, `WA_TranslucentBackground` — semi-transparent dark glass style
- `WA_ShowWithoutActivating` — never steals focus
- Docked bottom-right with `availableGeometry()` — respects the Dock
- Slides in on launch via `QPropertyAnimation` on geometry + opacity (400ms, `OutCubic`)
- Displays: emotion icon + state, active app + minutes on task, session clock, last ANKVERSE utterance
- Utterance text fades to 30% opacity after 30 seconds via `QTimer`
- Speaking: border pulses amber via `QTimer` toggling between `STYLE_BASE` and `STYLE_SPEAKING`
- Listening: pulsing green dot `●` shown when VAD is recording
- Mute + DND toggle buttons wired bidirectionally to voice and autonomous engine
- All updates via `HUDSignals(QObject)` pyqtSignals — safe to emit from any background thread

---

## 3. Always-on VAD loop — `interface/voice.py`

**Replaced**: the old `VoiceChat` that only listened when explicitly called.

**New `VoiceChat`**:
- `start()` spawns a permanent `ankverse-vad` daemon thread
- VAD loop: records in 0.4s chunks, detects RMS > 0.003, accumulates until 1.6s trailing silence
- `_speaking` threading.Event pauses recording while TTS plays (prevents mic feedback loop)
- Transcribes with `faster-whisper tiny.en`
- Wake words: `"hey verse"`, `"hey ankverse"`, `"ankverse"`, `"hey ank"` — detected in lowercased transcript
- On wake word: strips the trigger phrase, routes remaining speech (or opens fresh listen window)
- On ambient speech: routes to `_on_user_speech` callback → `brain.chat_sync()` → speak response

**`speak_and_listen(text, brain, cb, hud)`**:
- Speaks text via macOS `say` (primary) or `pyttsx3` (fallback)
- Opens a 10-second reply window by setting `_reply_deadline`
- VAD loop deposits captured speech into `_reply_queue` during the window
- Up to `MAX_EXCHANGES = 5` conversational turns
- Each turn (both sides) stored in episodic memory with tag `voice_exchange`
- After max exchanges or silence → exits conversation, resets state

All voice exchanges are stored as `Episode(source="voice", tags=["voice_exchange", role])`.

TTS: macOS `say` is the primary engine (reliable across threads). `pyttsx3` is a fallback for non-macOS.

---

## 4. Smarter autonomous triggers — `core/autonomous.py`

**New: interestingness scoring before speaking**

Before generating a message, every trigger is scored 0–1 by the LLM:
> "Score how interesting/worth-mentioning this situation is (0.0–1.0)"

Only triggers scoring > 0.65 proceed to message generation. This eliminates false positives
(e.g. routine task check-ins when the person is clearly in flow).

Hardcoded exceptions that always fire (score = 1.0): `calendar_soon`, `rapid_state_shift`, `git_uncommitted`.

**New trigger conditions** (all respect 15-min cooldown and DND):

| Trigger | Condition |
|---|---|
| `same_screen_no_edits` | Screen summary unchanged for 20+ min → "Still on the same spot — want to rubber duck it?" |
| `git_uncommitted` | Git has uncommitted files since 2+ hours ago → "You've got changes sitting since HH:MM. Intentional?" |
| `calendar_soon` | Parses calendar episode content for HH:MM patterns within 15 min of now |
| `rapid_state_shift` | Camera: focused → stressed/confused in < 5 min → "Something just changed. What happened?" |
| `silence_checkin` | No ANKVERSE speech for 2+ hours → "Still here. Anything worth noting?" |

**Previous triggers retained**: `task_checkin` (45 min), `distraction_loop` (3+ switches/20 min), `prediction_expiring` (2h), `trait_contradiction` (late night vs known schedule).

**New delivery path**: autonomous messages now:
1. Send macOS `osascript` notification
2. Call the mentor callback (HUD update)
3. Call `hud_signals.update_utterance.emit()` directly
4. Call `voice.speak_and_listen()` for the full conversational exchange

**`notify_episode()`** now also tracks:
- `_screen_history` / `_screen_unchanged_since` for the same-screen trigger
- `_git_uncommitted_since` / `_git_uncommitted_count` for the git trigger
- `_calendar_content` for the calendar trigger
- `_prev_camera_state` + `_camera_state_ts` for rapid state shift detection
- Emits HUD signals on camera + activity episodes directly

---

## 5. `main.py` — Qt launch sequence

New `_run_qt_mode()` function:
- Creates `QApplication`, `HUD`, `SystemTray`
- Wires all signals bidirectionally: tray ↔ hud ↔ voice ↔ daemon.autonomous
- Sets `_mentor_cb` that updates HUD utterance + briefly sets tray to amber (speaking)
- Sets `_user_spoke` callback: ambient VAD speech → `brain.chat_sync()` → speak response
- `QTimer.singleShot(600, _announce)` → speaks startup message after Qt loop is running
- `app.exec()` is the blocking main loop — no `signal.pause()`, no `while True`
- SIGINT/SIGTERM call `app.quit()` cleanly

`--cli` flag: legacy terminal REPL unchanged.
`--daemon` flag: headless, blocks on `while not stop`, voice-only (no Qt).

---

## 6. `requirements.txt`

Added:
- `PyQt6>=6.6.0` — native macOS desktop UI

Previously added (v0.2.0, carried forward):
- `soundfile>=0.12.0`
- `pyttsx3>=2.90`

---

## What is NOT changed

- All memory modules (episodic, semantic, working, schema) — untouched
- All ingestion sources (11 sources) — untouched
- Prediction engine + evaluator + resolver — untouched
- Self-improvement + versioning — untouched
- Anomaly detector — untouched
- Cross-source synthesizer — untouched
- `--cli` terminal interface — still fully functional, all commands work
- Config structure — untouched (VoiceConfig, AutonomousConfig carried from v0.2.0)
- Review scripts — untouched
- Scheduler — untouched
