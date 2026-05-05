#!/usr/bin/env python3
# ANKVERSE is not a chatbot. It is not a productivity tool.
# It is not a journaling app. It is not a life tracker.
#
# It is the first local-first, self-improving, multimodal
# operating layer for a human life — running entirely on
# consumer hardware, owned completely by one person, with
# no cloud, no vendor, no subscription, no data leaving
# the machine.
#
# It watches. It remembers. It predicts. It intervenes.
# It rewrites itself to serve you better.
# Over months it builds a model of who you actually are —
# not who you think you are.
#
# This is infrastructure for self-knowledge at a resolution
# that has never been available to an individual before.
from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Do NOT set OPENCV_AVFOUNDATION_SKIP_AUTH here — it prevents the permission
# dialog from appearing. core.macos_permissions requests access via AVFoundation
# first, then sets the flag only after the user has granted permission.
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_AVFOUNDATION", "1")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_FFMPEG", "0")

# Suppress Objective-C duplicate class warnings and prevent related crashes
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

# Suppress HuggingFace telemetry noise
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# av (PyAV) and cv2 both bundle libavdevice. Importing av first lets its newer
# version register AVFFrameReceiver/AVFAudioReceiver. When cv2 loads its older
# version the classes are already registered and the conflict is silent.
# If av is missing the camera still works; if cv2 loads first the AUHAL audio
# backend can crash with "err='what'".
try:
    import av  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ImportError:
    pass

# Filter remaining objc[] lines (C-level writes bypass Python's stderr wrapper).
class _ObjcFilter:
    def __init__(self, stream):
        self._s = stream
    def write(self, msg):
        if not msg.startswith("objc[") and not msg.startswith("||PaMacCore"):
            self._s.write(msg)
    def flush(self):
        self._s.flush()
    def __getattr__(self, name):
        return getattr(self._s, name)

sys.stderr = _ObjcFilter(sys.stderr)

import requests
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from core.utils import ensure_dir, log_exception
from core.macos_permissions import request_permissions as _request_macos_permissions

ROOT     = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LOGS_DIR = DATA_DIR / "logs"
ANKVERSE_LOG = LOGS_DIR / "ankverse.log"

OLLAMA_BASE_URL          = "http://localhost:11434"
OLLAMA_TAGS_URL          = f"{OLLAMA_BASE_URL}/api/tags"
OLLAMA_RETRIES           = 3
OLLAMA_RETRY_DELAY_SECONDS = 10
SUBPROCESS_TIMEOUT_SECONDS = 10
REQUIRED_MODELS = (
    "qwen2.5:3b-instruct",
    "nomic-embed-text",
    "llava:7b",
)
SCREEN_PERMISSION_HELP = (
    "System Settings → Privacy & Security → Screen & System Audio Recording → "
    "enable access for Terminal / your Python launcher"
)

ensure_dir(LOGS_DIR)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(ANKVERSE_LOG),
        logging.StreamHandler(sys.stderr),
    ],
)
logger = logging.getLogger(__name__)
console = Console()


# ── boot checks ───────────────────────────────────────────────────────────────

def _ollama_tags() -> dict | None:
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=SUBPROCESS_TIMEOUT_SECONDS)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as exc:
        log_exception(logger, "ollama tags", exc)
        return None


def _check_ollama() -> tuple[bool, str]:
    for attempt in range(1, OLLAMA_RETRIES + 1):
        if _ollama_tags() is not None:
            return True, "Ollama reachable"
        if attempt < OLLAMA_RETRIES:
            console.print(f"[yellow]Ollama not reachable; retrying in {OLLAMA_RETRY_DELAY_SECONDS}s...[/yellow]")
            time.sleep(OLLAMA_RETRY_DELAY_SECONDS)
    return False, "Ollama unreachable. Run: brew services start ollama"


def _pull_model(model: str) -> bool:
    try:
        result = subprocess.run(
            ["ollama", "pull", model],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        if result.returncode == 0:
            return True
        logger.debug("ollama pull %s failed: %s", model, result.stderr.strip())
    except Exception as exc:
        log_exception(logger, f"ollama pull {model}", exc)
    return False


def _check_models() -> tuple[bool, str]:
    tags = _ollama_tags()
    if tags is None:
        return False, "Could not list Ollama models"
    installed = {m.get("name", "") for m in tags.get("models", [])}
    missing = [m for m in REQUIRED_MODELS if m not in installed]
    if not missing:
        return True, "All required models present"
    for model in missing:
        console.print(f"[dim]Pulling missing model: {model}[/dim]")
        if not _pull_model(model):
            return False, f"Could not pull model: {model}"
    return True, f"Pulled: {', '.join(missing)}"


def _check_data_dir() -> tuple[bool, str]:
    try:
        ensure_dir(DATA_DIR)
        probe = DATA_DIR / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True, "data/ writable"
    except OSError as exc:
        log_exception(logger, "data dir writable", exc)
        return False, "data/ not writable"


def _check_screencapture() -> tuple[bool, str]:
    target = Path(tempfile.gettempdir()) / "ankverse_boot_screen.png"
    try:
        result = subprocess.run(
            ["screencapture", "-x", "-t", "png", str(target)],
            capture_output=True,
            text=True,
            check=False,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            logger.debug("screencapture check failed: %s", result.stderr.strip())
            return False, SCREEN_PERMISSION_HELP
        ok = target.exists() and target.stat().st_size > 0
        target.unlink(missing_ok=True)
        return (True, "Screen capture OK") if ok else (False, SCREEN_PERMISSION_HELP)
    except Exception as exc:
        log_exception(logger, "screencapture check", exc)
        return False, SCREEN_PERMISSION_HELP
    finally:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass


def _check_python_version() -> tuple[bool, str]:
    v = sys.version_info
    ok = v.major == 3 and v.minor >= 11
    return ok, f"Python {v.major}.{v.minor}.{v.micro}"


def _check_microphone() -> tuple[bool, str]:
    try:
        import sounddevice as sd
        sd.default.device = None
        devs = sd.query_devices()
        inputs = [d for d in devs if d.get("max_input_channels", 0) > 0]
        if not inputs:
            return False, "No input devices found — grant Microphone in System Settings → Privacy"
        return True, f"Microphone OK ({inputs[0]['name']})"
    except Exception as exc:
        return False, f"Microphone unavailable: {exc} — grant Microphone in System Settings → Privacy"


def _run_boot_checks() -> bool:
    checks = [
        ("Ollama",          True,  _check_ollama),
        ("Models",          True,  _check_models),
        ("Data directory",  True,  _check_data_dir),
        ("Screen capture",  False, _check_screencapture),
        ("Microphone",      False, _check_microphone),
        ("Python version",  False, _check_python_version),
    ]
    rows: list[tuple[str, bool, bool, str]] = []
    critical_ok = True
    for name, critical, fn in checks:
        try:
            ok, message = fn()
        except Exception as exc:
            log_exception(logger, f"boot check {name}", exc)
            ok, message = False, str(exc)
        rows.append((name, critical, ok, message))
        if critical and not ok:
            critical_ok = False

    table = Table(title="ANKVERSE Boot Checklist")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Result")
    for name, critical, ok, message in rows:
        sym = "✓" if ok else "✗"
        style = "green" if ok else ("red" if critical else "yellow")
        table.add_row(name, f"[{style}]{sym}[/{style}]", message)
    console.print(table)
    return critical_ok


# ── argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ANKVERSE Personal AI")
    p.add_argument("--daemon",  action="store_true", help="Headless daemon mode (no UI)")
    p.add_argument("--cli",     action="store_true", help="Legacy terminal CLI mode")
    p.add_argument("--no-chat", action="store_true", help="Disable background ingestion")
    p.add_argument("--debug",   action="store_true", help="Enable debug logging")
    return p.parse_args()


# ── legacy CLI mode ───────────────────────────────────────────────────────────

def _run_cli_mode(brain, daemon) -> None:
    """Terminal-only fallback (--cli flag). Not the default."""
    from interface.cli import CLI
    cli = CLI(brain)
    if daemon and hasattr(daemon, "anomaly") and daemon.anomaly:
        cli.set_anomaly_detector(daemon.anomaly)
    cli.run(daemon=daemon)


# ── Qt UI mode (default) ──────────────────────────────────────────────────────

def _run_qt_mode(brain, daemon, voice) -> int:
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        console.print("[red]PyQt6 not installed. Install with: pip install PyQt6[/red]")
        console.print("[dim]Falling back to terminal CLI mode.[/dim]")
        _run_cli_mode(brain, daemon)
        return 0

    from interface.tray import SystemTray
    from interface.ui_hud import HUD

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("ANKVERSE")

    # ── HUD ───────────────────────────────────────────────────────────────────
    hud = HUD()

    # Wire HUD mute/DND button signals to voice and autonomous engine
    if voice:
        voice.set_hud(hud.signals)
        hud.signals.set_muted.connect(lambda m: voice.set_muted(m))

    if daemon and daemon.autonomous:
        daemon.autonomous.set_hud(hud.signals)
        hud.signals.set_dnd.connect(lambda d: setattr(daemon.autonomous, "dnd", d))

    # ── system tray ───────────────────────────────────────────────────────────
    tray = SystemTray()
    tray.show()

    tray.signals.show_hud_changed.connect(lambda visible: hud.show() if visible else hud.hide())
    tray.signals.dnd_changed.connect(lambda d: (
        setattr(daemon.autonomous, "dnd", d) if daemon and daemon.autonomous else None
    ))
    tray.signals.mute_changed.connect(lambda m: voice.set_muted(m) if voice else None)
    tray.signals.quit_requested.connect(app.quit)

    # ── mentor callback → HUD + tray state ────────────────────────────────────
    def _mentor_cb(msg: str) -> None:
        clean = msg.strip().lstrip("[ANKVERSE]").strip()
        if hud.signals:
            hud.signals.update_utterance.emit(clean)
        tray.set_state("speaking")
        # Reset tray to observing after short delay
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(4000, lambda: tray.set_state("observing"))

    if daemon:
        daemon.set_mentor_callback(_mentor_cb)

    # ── wire voice user-speech callback to brain ──────────────────────────────
    if voice:
        def _user_spoke(text: str) -> None:
            if not text.strip():
                return
            logger.info("User speech detected: %s", text[:80])
            try:
                response = brain.chat_sync(text)
                if response:
                    _mentor_cb(response)
                    if voice:
                        voice.speak_and_listen(response, brain, _mentor_cb, hud.signals)
            except Exception as exc:
                log_exception(logger, "user speech handler", exc)

        voice.set_user_speech_callback(_user_spoke)

    # ── start background work ─────────────────────────────────────────────────
    if daemon:
        daemon.set_voice(voice)
        daemon.start()
    if voice:
        voice.start()

    # ── startup announcement ──────────────────────────────────────────────────
    def _announce() -> None:
        if voice:
            voice.speak("ANKVERSE online. Observing.")
        try:
            subprocess.run(
                ["osascript", "-e",
                 'display notification "Observing." with title "ANKVERSE online"'],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception:
            pass

    from PyQt6.QtCore import QTimer
    QTimer.singleShot(600, _announce)

    # ── graceful shutdown ──────────────────────────────────────────────────────
    def _shutdown():
        if daemon:
            daemon.stop()
        if voice:
            voice.stop()
        app.quit()

    signal.signal(signal.SIGINT,  lambda *_: _shutdown())
    signal.signal(signal.SIGTERM, lambda *_: _shutdown())

    return app.exec()


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> int:
    args = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # Request camera and mic permissions on the main thread before any
    # background threads or cv2/sounddevice calls are made.
    _request_macos_permissions()

    if not _run_boot_checks():
        console.print(Panel(
            "[bold red]Boot blocked.[/bold red]\n"
            "Fix the issues above then re-run ANKVERSE.",
            border_style="red",
        ))
        return 1

    from core.brain import Brain
    from interface.daemon import Daemon
    from interface.voice import VoiceChat

    brain  = Brain()
    daemon = Daemon(brain) if not args.no_chat else None
    voice  = VoiceChat()

    if args.daemon:
        # Headless: start everything and block on signal
        if daemon:
            daemon.set_voice(voice)
            daemon.start()
        voice.start()
        voice.speak("ANKVERSE online. Observing.")
        console.print("[dim]Running in daemon mode. Send SIGTERM to stop.[/dim]")

        stop = False
        def _stop(*_):
            nonlocal stop
            stop = True
            if daemon:
                daemon.stop()
            voice.stop()

        signal.signal(signal.SIGINT,  _stop)
        signal.signal(signal.SIGTERM, _stop)
        while not stop:
            time.sleep(1)
        return 0

    if args.cli:
        if daemon:
            daemon.set_voice(voice)
            daemon.start()
        return _run_cli_mode(brain, daemon) or 0

    # Default: native Qt UI
    return _run_qt_mode(brain, daemon, voice)


if __name__ == "__main__":
    if os.environ.get("ANKVERSE_RUNNING") == "1":
        logger.warning("ANKVERSE_RUNNING is already set; skipping nested relaunch")
        raise SystemExit(0)
    os.environ["ANKVERSE_RUNNING"] = "1"
    raise SystemExit(main())
