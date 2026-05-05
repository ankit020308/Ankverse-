from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from typing import Callable, Optional

logger = logging.getLogger(__name__)

try:
    import numpy as np
    _NP_AVAILABLE = True
except ImportError:
    _NP_AVAILABLE = False

try:
    import sounddevice as sd
    import soundfile as sf
    _SD_AVAILABLE = True
except ImportError:
    _SD_AVAILABLE = False

try:
    from faster_whisper import WhisperModel
    _WHISPER_AVAILABLE = True
except ImportError:
    _WHISPER_AVAILABLE = False

try:
    import pyttsx3 as _pyttsx3_mod
    _PYTTSX3_AVAILABLE = True
except ImportError:
    _PYTTSX3_AVAILABLE = False

SAMPLE_RATE        = 16_000
CHANNELS           = 1
CHUNK_S            = 0.4           # VAD poll granularity
MAX_RECORD_S       = 25            # hard cap per utterance
SILENCE_S          = 1.6           # trailing silence → end utterance
ENERGY_THRESHOLD   = 0.003
WHISPER_MODEL      = "tiny.en"
TTS_RATE           = 185
TTS_VOLUME         = 0.9
WAKE_WORDS         = {"hey verse", "hey ankverse", "ankverse", "hey ank"}
MAX_EXCHANGES      = 5             # multi-turn conversation cap
REPLY_WINDOW_S     = 10            # how long to wait for user reply after speaking

# Tags for episodic memory storage
VOICE_TAG = "voice_exchange"


class VoiceChat:
    """Always-on voice layer: VAD → Whisper STT → brain → macOS TTS.

    Architecture
    ─────────────
    One background thread (_vad_thread) runs continuously:
      • While _speaking is set → pause (avoid mic feedback)
      • Listen in CHUNK_S chunks, detect RMS > ENERGY_THRESHOLD
      • On speech start: accumulate until trailing silence
      • Transcribe with Whisper
      • Check for wake word → enter conversation session
      • If in reply window → route as reply
      • Otherwise → route as ambient observation

    speak_and_listen(text, brain, cb, hud):
      • Speak the text (blocks while TTS plays)
      • Open a REPLY_WINDOW_S listening window
      • Up to MAX_EXCHANGES conversational turns
      • Each exchange stored in episodic memory
    """

    AVAILABLE = _SD_AVAILABLE and _WHISPER_AVAILABLE and _NP_AVAILABLE

    def __init__(self, rate: int = TTS_RATE, volume: float = TTS_VOLUME):
        self._rate = rate
        self._volume = volume
        self._whisper: Optional[object] = None
        self._tts_lock = threading.Lock()
        self._tts_engine: Optional[object] = None

        self._speaking = threading.Event()   # set while TTS is playing
        self._muted = False
        self._stop = threading.Event()
        self._vad_thread: Optional[threading.Thread] = None
        self._audio_boot_thread: Optional[threading.Thread] = None
        self._audio_available = False
        self._audio_error_count = 0

        # Reply window state
        self._reply_deadline: float = 0.0
        self._reply_queue: deque = deque(maxlen=1)   # last captured user utterance
        self._in_conversation: bool = False
        self._exchange_count: int = 0

        # Callbacks wired by main.py
        self._on_user_speech: Optional[Callable[[str], None]] = None
        self._hud_signals = None

        self._init_tts()

    # ── public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start always-on VAD background thread."""
        if not self.AVAILABLE:
            logger.debug("VoiceChat.start(): sounddevice/whisper unavailable; voice disabled")
            return
        if self._audio_boot_thread and self._audio_boot_thread.is_alive():
            return
        self._audio_boot_thread = threading.Thread(
            target=self._start_audio,
            daemon=True,
            name="ankverse-audio-init",
        )
        self._audio_boot_thread.start()

    def _start_audio(self) -> None:
        """Initialize audio off the main thread and start VAD only if available."""
        if not self._probe_audio():
            logger.debug("Microphone not accessible; VAD disabled")
            return
        self._audio_available = True
        self._load_whisper()
        if self._whisper is None:
            return
        if self._stop.is_set():
            return
        self._vad_thread = threading.Thread(
            target=self._vad_loop, daemon=True, name="ankverse-vad"
        )
        self._vad_thread.start()
        logger.info("Always-on VAD started")

    def _probe_audio(self) -> bool:
        """Return True if the mic is accessible. Opens a real stream to trigger macOS TCC dialog."""
        if not _SD_AVAILABLE or not _NP_AVAILABLE:
            return False
        try:
            with self._suppress_coreaudio_stderr():
                with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32"):
                    pass
            return True
        except Exception as exc:
            logger.debug("audio probe failed: %s", exc)
            return False


    def stop(self) -> None:
        self._stop.set()

    @property
    def muted(self) -> bool:
        return self._muted

    def set_muted(self, val: bool) -> None:
        self._muted = val

    def set_user_speech_callback(self, cb: Callable[[str], None]) -> None:
        """Called with transcribed user speech that isn't a wake word or reply."""
        self._on_user_speech = cb

    def set_hud(self, hud_signals) -> None:
        self._hud_signals = hud_signals

    def speak(self, text: str) -> None:
        """Speak text via TTS. Blocks until done. Thread-safe."""
        if not text.strip():
            return
        spoken = self._trim_for_voice(text)
        self._speaking.set()
        if self._hud_signals:
            try:
                self._hud_signals.set_speaking.emit(True)
            except Exception:
                pass
        try:
            self._do_tts(spoken)
        finally:
            self._speaking.clear()
            if self._hud_signals:
                try:
                    self._hud_signals.set_speaking.emit(False)
                except Exception:
                    pass

    def speak_and_listen(
        self,
        text: str,
        brain,
        cb: Optional[Callable[[str], None]],
        hud_signals=None,
    ) -> None:
        """Speak text then open a conversational reply window (up to MAX_EXCHANGES turns).

        Each exchange is stored in episodic memory with tag voice_exchange.
        Runs on the calling thread (autonomous engine thread).
        """
        from memory.schema import Episode

        self.speak(text)
        self._in_conversation = True
        self._exchange_count = 0

        # Store ANKVERSE's opening utterance
        self._store_exchange(brain, "assistant", text)

        for _ in range(MAX_EXCHANGES):
            # Open reply window
            self._reply_deadline = time.time() + REPLY_WINDOW_S
            self._reply_queue.clear()

            # Wait for user reply (VAD loop deposits into _reply_queue)
            waited = 0.0
            while waited < REPLY_WINDOW_S + 1.0:
                time.sleep(0.2)
                waited += 0.2
                if self._reply_queue:
                    break

            if not self._reply_queue:
                break  # no reply — end conversation

            reply = self._reply_queue.popleft().strip()
            if not reply:
                break

            # Store user turn
            self._store_exchange(brain, "user", reply)

            # Generate response
            try:
                response = brain.chat_sync(reply)
            except Exception as exc:
                logger.warning("speak_and_listen chat_sync failed: %s", exc)
                break

            if not response.strip():
                break

            # Store and speak ANKVERSE response
            self._store_exchange(brain, "assistant", response)

            if cb:
                try:
                    cb(f"[ANKVERSE] {response}")
                except Exception:
                    pass
            if hud_signals:
                try:
                    hud_signals.update_utterance.emit(response)
                except Exception:
                    pass

            self.speak(response)
            self._exchange_count += 1

        self._in_conversation = False
        self._reply_deadline = 0.0

    def listen_once(self, timeout: float = 20.0) -> str:
        """Blocking single-utterance capture for wake-word sessions."""
        if not self.AVAILABLE or not self._audio_available or self._muted:
            return ""
        try:
            audio = self._record_utterance(timeout)
            if audio is None:
                return ""
            return self._transcribe(audio)
        except Exception as exc:
            logger.warning("listen_once failed: %s", exc)
            return ""

    # ── VAD loop ─────────────────────────────────────────────────────────────

    def _vad_loop(self) -> None:
        while not self._stop.is_set():
            # Pause while TTS is speaking to avoid mic feedback
            if self._speaking.is_set():
                time.sleep(0.3)
                continue
            if self._muted:
                time.sleep(0.5)
                continue
            if not self._audio_available:
                time.sleep(5.0)
                continue

            if self._hud_signals:
                try:
                    self._hud_signals.set_listening.emit(True)
                except Exception:
                    pass

            try:
                audio = self._record_utterance(MAX_RECORD_S)
            except Exception as exc:
                logger.debug("VAD record error: %s", exc)
                # Back off longer on hardware/CoreAudio errors to avoid spam
                time.sleep(5.0)
                continue
            finally:
                if self._hud_signals:
                    try:
                        self._hud_signals.set_listening.emit(False)
                    except Exception:
                        pass

            if audio is None:
                continue

            text = self._transcribe(audio)
            if not text:
                continue

            # Check for wake word
            lower = text.lower().strip()
            if any(w in lower for w in WAKE_WORDS):
                logger.info("Wake word detected")
                # Strip wake word and treat rest as utterance, or open fresh listen
                for w in WAKE_WORDS:
                    lower = lower.replace(w, "").strip()
                if lower:
                    self._route_speech(lower)
                else:
                    # Empty after wake word removal — open a fresh listen
                    more = self.listen_once(timeout=15)
                    if more:
                        self._route_speech(more)
                continue

            self._route_speech(text)

    def _route_speech(self, text: str) -> None:
        """Route a transcribed utterance to the right handler."""
        if self._in_conversation and time.time() < self._reply_deadline:
            # This is a reply to an ongoing ANKVERSE-initiated conversation
            self._reply_queue.append(text)
        elif self._on_user_speech:
            # Ambient user speech — route to brain via callback
            try:
                self._on_user_speech(text)
            except Exception as exc:
                logger.warning("user speech callback failed: %s", exc)

    # ── recording ─────────────────────────────────────────────────────────────

    @staticmethod
    def _suppress_coreaudio_stderr():
        """Context manager: redirect C-level stderr to /dev/null during sd.rec().

        PaMacCore (AUHAL) writes directly to fd 2, bypassing Python's logging.
        This silences those messages without affecting Python logging output.
        """
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            saved_fd = os.dup(2)
            os.dup2(devnull_fd, 2)
            try:
                yield
            finally:
                os.dup2(saved_fd, 2)
                os.close(saved_fd)
                os.close(devnull_fd)

        return _ctx()

    def _record_utterance(self, timeout: float):
        if not _SD_AVAILABLE or not _NP_AVAILABLE or not self._audio_available:
            return None
        chunk_samples = int(CHUNK_S * SAMPLE_RATE)
        accumulated = []
        speech_started = False
        silent_chunks = 0
        max_silent = int(SILENCE_S / CHUNK_S)
        max_chunks = int(timeout / CHUNK_S)

        for _ in range(max_chunks):
            if self._stop.is_set() or self._speaking.is_set() or self._muted:
                break
            try:
                with self._suppress_coreaudio_stderr():
                    chunk = sd.rec(chunk_samples, samplerate=SAMPLE_RATE,
                                   channels=CHANNELS, dtype="float32")
                    sd.wait()
                self._audio_error_count = 0
            except Exception as exc:
                logger.debug("audio record error: %s", exc)
                self._audio_error_count += 1
                if self._audio_error_count >= 5:
                    logger.warning("5 consecutive audio errors; disabling mic for this session")
                    self._audio_available = False
                else:
                    time.sleep(2.0)
                return None

            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms > ENERGY_THRESHOLD:
                speech_started = True
                silent_chunks = 0
                accumulated.append(chunk.copy())
            elif speech_started:
                accumulated.append(chunk.copy())
                silent_chunks += 1
                if silent_chunks >= max_silent:
                    break

        if not accumulated:
            return None
        return np.concatenate(accumulated, axis=0)

    # ── transcription ──────────────────────────────────────────────────────────

    def _load_whisper(self) -> None:
        if self._whisper is None and _WHISPER_AVAILABLE:
            try:
                self._whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
                logger.info("Whisper model loaded: %s", WHISPER_MODEL)
            except Exception as exc:
                logger.warning("Whisper load failed: %s", exc)

    def _transcribe(self, audio) -> str:
        if self._whisper is None or not _SD_AVAILABLE:
            return ""
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp = f.name
            sf.write(tmp, audio, SAMPLE_RATE)
            segments, _ = self._whisper.transcribe(tmp, language="en")
            return " ".join(s.text.strip() for s in segments).strip()
        except Exception as exc:
            logger.warning("Transcription failed: %s", exc)
            return ""
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    # ── TTS ───────────────────────────────────────────────────────────────────

    def _init_tts(self) -> None:
        if not _PYTTSX3_AVAILABLE:
            return
        try:
            engine = _pyttsx3_mod.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            self._tts_engine = engine
        except Exception as exc:
            logger.warning("pyttsx3 init failed: %s", exc)

    def _do_tts(self, text: str) -> None:
        # macOS say is more reliable in multi-threaded contexts than pyttsx3
        safe = text.replace('"', "'")
        try:
            subprocess.run(
                ["say", safe],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            return
        except FileNotFoundError:
            pass  # not macOS, fall through to pyttsx3
        except Exception as exc:
            logger.warning("say command failed: %s", exc)

        if _PYTTSX3_AVAILABLE:
            with self._tts_lock:
                try:
                    if self._tts_engine is None:
                        self._init_tts()
                    if self._tts_engine:
                        self._tts_engine.say(text)
                        self._tts_engine.runAndWait()
                except Exception as exc:
                    logger.warning("pyttsx3 speak failed: %s", exc)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _trim_for_voice(text: str, max_chars: int = 400) -> str:
        if len(text) <= max_chars:
            return text
        truncated = text[:max_chars]
        for sep in (".", "!", "?", ";", ","):
            idx = truncated.rfind(sep)
            if idx > max_chars // 2:
                return truncated[:idx + 1]
        return truncated + "…"

    @staticmethod
    def _store_exchange(brain, role: str, content: str) -> None:
        try:
            from memory.schema import Episode
            ep = Episode(
                id=None,
                timestamp=time.time(),
                source="voice",
                content=content,
                summary=f"[voice/{role}] {content[:80]}",
                tags=[VOICE_TAG, role],
                importance=0.65,
                metadata={"role": role},
            )
            brain.ingest(ep)
        except Exception as exc:
            logger.warning("Failed to store voice exchange: %s", exc)
