"""
Module: cli.py
Purpose: Provides the Rich terminal interface for chat, memory, predictions, and daemon status.
Owned by: ANKVERSE Interface
Dependencies: rich, sys, threading, time, core.brain, core.config, self_improvement.versioning
Thread safety: Partially; mentor messages are queued through a lock from daemon callback threads.
"""
from __future__ import annotations

import logging
import sys
import threading
import time

from rich.markup import escape
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from core.brain import Brain
from core.config import CONFIG
from core.utils import log_exception
from self_improvement.versioning import VersionManager

try:
    from interface.voice import VoiceChat
    _VOICE_IMPORT_OK = True
except Exception:
    _VOICE_IMPORT_OK = False

logger = logging.getLogger(__name__)
console = Console()

BANNER = r"""
 █████╗ ███╗   ██╗██╗  ██╗██╗   ██╗███████╗██████╗ ███████╗███████╗
██╔══██╗████╗  ██║██║ ██╔╝██║   ██║██╔════╝██╔══██╗██╔════╝██╔════╝
███████║██╔██╗ ██║█████╔╝ ██║   ██║█████╗  ██████╔╝███████╗█████╗
██╔══██║██║╚██╗██║██╔═██╗ ╚██╗ ██╔╝██╔══╝  ██╔══██╗╚════██║██╔══╝
██║  ██║██║ ╚████║██║  ██╗ ╚████╔╝ ███████╗██║  ██║███████║███████╗
╚═╝  ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝  ╚═══╝  ╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝
"""

COMMANDS = {
    "/status":              "System status, memory counts, prediction accuracy",
    "/predict":             "Generate new predictions about your near future",
    "/insight":             "Surface the most important thing you're missing right now",
    "/traits":              "List behavioral traits identified so far",
    "/predictions":         "Show active predictions",
    "/resolve <id> <y/n>":  "Mark a prediction accurate (y) or inaccurate (n)",
    "/camera":              "Show recent camera observations and emotional state history",
    "/memory <query>":      "Search semantic memory for a specific topic",
    "/eval":                "Prediction accuracy report — calibration, trend, stale",
    "/improve":             "Manually trigger a self-improvement cycle",
    "/schedule":            "Show scheduled daily, weekly, prediction, and improvement jobs",
    "/versions":            "List self-improvement version history",
    "/rollback <id>":       "Roll back to a previous system version",
    "/voice":               "Toggle voice mode on/off (mic → Whisper STT + pyttsx3 TTS)",
    "/dnd":                 "Toggle do-not-disturb — silence autonomous proactive messages",
    "/anomaly":             "Show current anomaly detector state (breaks, distraction, stress)",
    "/help":                "Show this help",
    "/exit":                "Quit",
}


class CLI:
    """Rich terminal interface for ANKVERSE.

    Created by main.py after Brain startup and destroyed when the process exits.
    It runs on the main thread. It must not run ingestion work or scheduled jobs;
    those belong to Daemon and Scheduler.
    """

    def __init__(self, brain: Brain):
        """Initialize CLI state.

        Args:
            brain: Shared Brain instance.

        Returns:
            None: CLI is ready to run.

        Raises:
            None.
        """
        self.brain = brain
        self._versioner = VersionManager()
        self._mentor_queue: list[str] = []
        self._mentor_lock = threading.Lock()
        self._daemon = None
        # Voice chat (lazy init on first /voice toggle)
        self._voice: "VoiceChat | None" = None
        self._anomaly_detector = None   # set by daemon wiring

    def set_mentor_callback(self):
        """Create a mentor callback for daemon threads.

        Args:
            None.

        Returns:
            Callable[[str], None]: Thread-safe callback for mentor messages.

        Raises:
            None.
        """
        def _cb(msg: str):
            with self._mentor_lock:
                self._mentor_queue.append(msg)
        return _cb

    def _flush_mentor_messages(self):
        try:
            with self._mentor_lock:
                msgs = list(self._mentor_queue)
                self._mentor_queue.clear()
            for msg in msgs:
                console.print(f"\n[bold yellow]{escape(msg)}[/bold yellow]")
        except Exception as exc:
            log_exception(logger, "flush mentor messages", exc)

    def set_anomaly_detector(self, detector) -> None:
        self._anomaly_detector = detector

    def run(self, daemon=None):
        """Run the interactive terminal loop.

        Args:
            daemon: Optional Daemon instance for callbacks and schedule state.

        Returns:
            None: Loop exits through /exit, EOF, or signal shutdown.

        Raises:
            None: Per-command failures are logged and the loop continues.
        """
        self._daemon = daemon
        cb = self.set_mentor_callback()
        if daemon is not None:
            daemon.set_mentor_callback(cb)

        console.clear()
        console.print(BANNER, style="bold cyan")
        console.print(
            Panel(
                f"[bold white]Personal AI Life Navigator[/bold white]\n"
                f"[dim]Model: {CONFIG.llm.model}  |  Fully local, fully private[/dim]",
                border_style="cyan",
                padding=(0, 2),
            )
        )
        status = self.brain.status()
        console.print(
            f"[dim]  Memory: {status['episodes']} episodes, "
            f"{status['semantic_memories']} semantic items, "
            f"{status['interactions']} interactions logged\n"
            f"  Prediction accuracy: {status['prediction_accuracy']}[/dim]\n"
        )
        console.print("[dim]Type [white]/help[/white] for commands or just start talking.[/dim]\n")

        while True:
            self._flush_mentor_messages()
            try:
                # Voice mode: listen via mic instead of keyboard
                if self._voice and self._voice.active:
                    console.print("[dim cyan]  🎤 Listening…[/dim cyan]", end="\r")
                    user_input = self._voice.listen_once()
                    if not user_input:
                        continue
                    console.print(f"[bold cyan]You (voice)[/bold cyan] {user_input}")
                else:
                    user_input = Prompt.ask("[bold cyan]You[/bold cyan]", console=console)
            except (KeyboardInterrupt, EOFError):
                self._exit()
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            if user_input.startswith("/"):
                try:
                    self._handle_command(user_input)
                except Exception as exc:
                    log_exception(logger, f"CLI command {user_input}", exc)
                    console.print("[red]Command failed. See data/logs/ankverse.log.[/red]")
            else:
                self._chat(user_input)

    def _chat(self, user_input: str):
        console.print()
        console.print("[bold magenta]ANKVERSE[/bold magenta]", end=" ")

        buffer = []
        try:
            with Live(Text(""), console=console, auto_refresh=True, refresh_per_second=20) as live:
                for token in self.brain.chat(user_input):
                    buffer.append(token)
                    live.update(Text("".join(buffer)))
        except Exception as e:
            console.print(f"\n[red]Error: {e}[/red]")

        console.print("\n")
        # Speak response if voice mode is active
        full_response = "".join(buffer)
        if self._voice and self._voice.active and full_response:
            try:
                self._voice.speak(full_response)
            except Exception as exc:
                log_exception(logger, "voice speak response", exc)

    def _handle_command(self, cmd: str):
        parts = cmd.split(maxsplit=1)
        name = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        dispatch = {
            "/help":        lambda: self._show_help(),
            "/status":      lambda: self._show_status(),
            "/predict":     lambda: self._run_predict(),
            "/insight":     lambda: self._run_insight(),
            "/traits":      lambda: self._show_traits(),
            "/predictions": lambda: self._show_predictions(),
            "/eval":        lambda: self._show_eval(),
            "/improve":     lambda: self._run_improve(),
            "/schedule":    lambda: self._show_schedule(),
            "/versions":    lambda: self._show_versions(),
            "/voice":       lambda: self._toggle_voice(),
            "/dnd":         lambda: self._toggle_dnd(),
            "/anomaly":     lambda: self._show_anomaly(),
        }

        if name in dispatch:
            dispatch[name]()
        elif name == "/resolve":
            self._resolve(arg)
        elif name == "/rollback":
            self._rollback(arg)
        elif name == "/camera":
            self._show_camera()
        elif name == "/memory":
            self._search_memory(arg)
        elif name == "/exit":
            self._exit()
            sys.exit(0)
        else:
            console.print(f"[red]Unknown command: {name}[/red]  Type /help for commands.")

    def _show_help(self):
        t = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
        t.add_column(style="cyan bold", no_wrap=True)
        t.add_column(style="dim")
        for cmd, desc in COMMANDS.items():
            t.add_row(cmd, desc)
        console.print(Panel(t, title="Commands", border_style="dim"))

    def _show_status(self):
        s = self.brain.status()
        t = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
        t.add_column(style="dim")
        t.add_column(style="white")
        for k, v in s.items():
            t.add_row(k.replace("_", " ").title(), str(v))
        console.print(Panel(t, title="System Status", border_style="cyan"))

    def _run_predict(self):
        console.print("[dim]Generating predictions...[/dim]")
        preds = self.brain.prediction.generate(n=3)
        if not preds:
            console.print("[yellow]Not enough data yet to generate predictions.[/yellow]")
            return
        t = Table(box=box.ROUNDED, title="Predictions", border_style="magenta")
        t.add_column("ID", width=5)
        t.add_column("Horizon", style="dim", width=8)
        t.add_column("Confidence", width=10)
        t.add_column("Prediction")
        t.add_column("Basis", style="dim")
        for p in preds:
            col = "green" if p.confidence > 0.7 else "yellow" if p.confidence > 0.4 else "red"
            t.add_row(
                str(p.id),
                f"{p.horizon_days}d",
                f"[{col}]{p.confidence:.0%}[/{col}]",
                p.content,
                p.basis[:80],
            )
        console.print(t)

    def _run_insight(self):
        console.print("[dim]Analyzing...[/dim]")
        insight = self.brain.prediction.get_urgent_insight()
        if not insight:
            console.print("[yellow]Not enough data yet for deep insight.[/yellow]")
            return
        console.print(Panel(
            escape(insight),
            title="[bold magenta]Insight[/bold magenta]",
            border_style="magenta",
            padding=(1, 2),
        ))

    def _show_traits(self):
        traits = self.brain.episodic.all_traits()
        if not traits:
            console.print("[dim]No traits identified yet.[/dim]")
            return
        t = Table(box=box.SIMPLE, title="Behavioral Traits", border_style="cyan")
        t.add_column("Trait", style="bold")
        t.add_column("Confidence", width=10)
        t.add_column("Evidence", width=8)
        t.add_column("Description")
        for tr in traits:
            c = tr.confidence
            col = "green" if c > 0.7 else "yellow" if c > 0.4 else "dim"
            t.add_row(tr.name, f"[{col}]{c:.0%}[/{col}]", str(tr.evidence_count), tr.description)
        console.print(t)

    def _show_predictions(self):
        preds = self.brain.episodic.active_predictions()
        if not preds:
            console.print("[dim]No active predictions.[/dim]")
            return
        t = Table(box=box.SIMPLE, title="Active Predictions", border_style="magenta")
        t.add_column("ID", width=5)
        t.add_column("Horizon", width=8)
        t.add_column("Confidence", width=10)
        t.add_column("Prediction")
        for p in preds[:20]:
            t.add_row(str(p.id), f"{p.horizon_days}d", f"{p.confidence:.0%}", p.content)
        console.print(t)

    def _resolve(self, arg: str):
        parts = arg.split()
        if len(parts) != 2 or parts[1].lower() not in ("y", "n", "yes", "no"):
            console.print("[red]Usage: /resolve <prediction_id> <y/n>[/red]")
            return
        try:
            pid = int(parts[0])
        except ValueError:
            console.print("[red]Prediction ID must be an integer.[/red]")
            return
        accurate = parts[1].lower() in ("y", "yes")
        self.brain.prediction.mark_outcome(pid, "manually resolved", accurate)
        acc = self.brain.episodic.prediction_accuracy()
        label = "[green]accurate[/green]" if accurate else "[red]inaccurate[/red]"
        acc_str = f"{acc:.1%}" if acc is not None else "N/A"
        console.print(f"Prediction {pid} marked {label}. Rolling accuracy: [cyan]{acc_str}[/cyan]")

    def _show_camera(self):
        eps = self.brain.episodic.recent(20, source="camera")
        if not eps:
            console.print("[dim]No camera observations yet. Is enable_camera=true in config?[/dim]")
            return
        t = Table(box=box.SIMPLE, title="Camera Observations", border_style="cyan")
        t.add_column("Time", width=8)
        t.add_column("State", width=12)
        t.add_column("Attention", width=12)
        t.add_column("Signals")
        t.add_column("Summary", style="dim")
        for ep in reversed(eps):
            meta = ep.metadata
            state = meta.get("emotional_state", "?")
            attention = meta.get("attention", "?")
            signals = ", ".join(meta.get("physical_signals", [])[:3])
            ts = time.strftime("%H:%M:%S", time.localtime(ep.timestamp))
            state_col = {
                "stressed": "red", "tired": "yellow", "frustrated": "red",
                "focused": "green", "calm": "green", "distracted": "yellow",
            }.get(state, "white")
            t.add_row(
                ts,
                f"[{state_col}]{state}[/{state_col}]",
                attention,
                signals,
                (ep.summary or "")[:60],
            )
        console.print(t)

    def _search_memory(self, query: str):
        if not query.strip():
            console.print("[red]Usage: /memory <search query>[/red]")
            return
        console.print(f"[dim]Searching memory for: {query}[/dim]")
        hits = self.brain.semantic.recall(query, n=8, min_importance=0.0)
        if not hits:
            console.print("[dim]No results.[/dim]")
            return
        t = Table(box=box.SIMPLE, title=f'Memory: "{query}"', border_style="dim")
        t.add_column("Date", width=11)
        t.add_column("Source", width=12)
        t.add_column("Sim", width=5)
        t.add_column("Content")
        for h in hits:
            dt = time.strftime("%Y-%m-%d", time.localtime(h["timestamp"]))
            t.add_row(dt, h["source"], f"{h['similarity']:.2f}", h["text"][:120])
        console.print(t)

    def _show_eval(self):
        report = self.brain.evaluator.report()
        t = Table(box=box.SIMPLE, title="Prediction Accuracy Report", border_style="magenta")
        t.add_column(style="dim", no_wrap=True)
        t.add_column(style="white")

        overall = report["overall_accuracy"]
        rolling = report["rolling_accuracy_last20"]
        trend = report["trend_label"]
        trend_col = {"improving": "green", "degrading": "red", "flat": "yellow"}.get(trend, "white")

        t.add_row("Overall accuracy",
                  f"{overall:.1%}" if overall is not None else "N/A")
        t.add_row("Rolling (last 20)",
                  f"{rolling:.1%}" if rolling is not None else "N/A")
        t.add_row("Trend", f"[{trend_col}]{trend}[/{trend_col}]")
        t.add_row("Resolved / total",
                  f"{report['total_resolved']} / {report['total_predictions']}")

        if report["by_horizon"]:
            for horizon, acc in sorted(report["by_horizon"].items()):
                t.add_row(f"  Horizon {horizon}d", f"{acc:.1%}")

        if report["calibration"]:
            for bucket, data in report["calibration"].items():
                cal = "[green]✓[/green]" if data.get("calibrated") else "[red]✗[/red]"
                t.add_row(
                    f"  Conf bucket {bucket}",
                    f"{data['accuracy']:.1%}  ({data['count']} samples)  calibrated: {cal}",
                )

        console.print(Panel(t, border_style="magenta"))

        stale = report["stale"]
        if stale:
            console.print(f"[yellow]{report['stale_count']} stale predictions (horizon passed):[/yellow]")
            for s in stale[:5]:
                console.print(
                    f"  [dim]#{s['id']}[/dim] overdue {s['overdue_days']}d — {s['content'][:80]}"
                )
            console.print("[dim]Run /improve to auto-resolve stale predictions.[/dim]")

    def _run_improve(self):
        console.print("[dim]Running self-improvement cycle...[/dim]")
        result = self.brain.trigger_self_improvement()
        if not result:
            console.print("[yellow]Could not complete self-improvement cycle.[/yellow]")
            return
        if result.get("error"):
            console.print(f"[red]Error: {result['error']}[/red]")
            return
        console.print(Panel(
            f"[bold]Snapshot:[/bold] {result.get('version_snapshot')}\n"
            f"[bold]Analysis:[/bold] {result.get('analysis', 'N/A')}\n"
            f"[bold]Changes:[/bold] {'Yes' if result.get('changes_applied') else 'No'}\n"
            f"[bold]Notes:[/bold] {result.get('improvement_notes', 'N/A')}",
            title="[cyan]Self-Improvement Complete[/cyan]",
            border_style="cyan",
        ))

    def _show_schedule(self):
        if self._daemon is None:
            console.print("[dim]Scheduler unavailable in chat-only mode.[/dim]")
            return
        rows = self._daemon.next_scheduled()
        if not rows:
            console.print("[dim]No scheduled jobs available.[/dim]")
            return
        table = Table(box=box.SIMPLE, title="Schedule", border_style="cyan")
        table.add_column("Job", style="bold")
        table.add_column("Next Run")
        table.add_column("Last Run")
        table.add_column("Status")
        for row in rows:
            table.add_row(
                str(row.get("name", "")),
                str(row.get("next_run_str", "")),
                str(row.get("last_run_str", "never")),
                str(row.get("status", "")),
            )
        console.print(table)

    def _show_versions(self):
        versions = self._versioner.list_versions()
        if not versions:
            console.print("[dim]No versions yet.[/dim]")
            return
        t = Table(box=box.SIMPLE, title="Version History", border_style="dim")
        t.add_column("ID", style="cyan")
        t.add_column("Date")
        t.add_column("Reason")
        for v in versions[:20]:
            dt = time.strftime("%Y-%m-%d %H:%M", time.localtime(v["timestamp"]))
            t.add_row(v["id"], dt, v.get("reason", "")[:80])
        console.print(t)

    def _rollback(self, version_id: str):
        if not version_id:
            console.print("[red]Usage: /rollback <version_id>[/red]")
            return
        success = self._versioner.rollback(version_id)
        if success:
            console.print(f"[green]Rolled back to {version_id}[/green]")
        else:
            console.print(f"[red]Version '{version_id}' not found.[/red]")

    def _toggle_voice(self):
        if not _VOICE_IMPORT_OK:
            console.print("[red]Voice dependencies not installed. Run: pip install pyttsx3 sounddevice soundfile faster-whisper[/red]")
            return
        from interface.voice import VoiceChat
        if self._voice is None:
            self._voice = VoiceChat(
                rate=CONFIG.voice.tts_rate,
                volume=CONFIG.voice.tts_volume,
            )
            # Pass voice handle to daemon so autonomous messages can be spoken
            if self._daemon and hasattr(self._daemon, "set_voice"):
                self._daemon.set_voice(self._voice)
        state = self._voice.toggle()
        label = "[green]ON[/green]" if state else "[yellow]OFF[/yellow]"
        console.print(f"Voice mode: {label}")
        if state and not VoiceChat.VOICE_AVAILABLE:
            console.print("[yellow]  Warning: sounddevice or faster-whisper not available — mic input disabled.[/yellow]")
            console.print("[dim]  TTS-only mode: ANKVERSE will speak but won't listen via mic.[/dim]")

    def _toggle_dnd(self):
        if self._daemon and hasattr(self._daemon, "autonomous"):
            eng = self._daemon.autonomous
            if eng:
                eng.dnd = not eng.dnd
                state = "[yellow]ON (autonomous messages silenced)[/yellow]" if eng.dnd else "[green]OFF[/green]"
                console.print(f"Do-not-disturb: {state}")
                return
        # Fallback: update config directly
        CONFIG.autonomous.dnd = not CONFIG.autonomous.dnd
        state = "[yellow]ON[/yellow]" if CONFIG.autonomous.dnd else "[green]OFF[/green]"
        console.print(f"Do-not-disturb: {state}")

    def _show_anomaly(self):
        if self._anomaly_detector is None:
            console.print("[dim]Anomaly detector not initialised.[/dim]")
            return
        s = self._anomaly_detector.summary()
        t = Table(box=box.SIMPLE, title="Anomaly Detector State", border_style="yellow")
        t.add_column(style="dim")
        t.add_column(style="white")

        break_h = s.get("hours_since_break", 0)
        break_col = "red" if break_h >= 6 else "yellow" if break_h >= 4 else "green"
        t.add_row("Hours since last break", f"[{break_col}]{break_h:.1f}h[/{break_col}]")

        dist = s.get("distraction_spikes_today", 0)
        dist_col = "red" if dist >= 3 else "yellow" if dist >= 2 else "green"
        t.add_row("Distraction spikes today", f"[{dist_col}]{dist}[/{dist_col}]")

        stress = s.get("stress_duration_min", 0)
        stress_col = "red" if stress >= 20 else "yellow" if stress >= 10 else "green"
        t.add_row("Sustained stress (min)", f"[{stress_col}]{stress:.0f}[/{stress_col}]")

        switches = s.get("recent_app_switches", 0)
        sw_col = "red" if switches >= 8 else "yellow" if switches >= 5 else "green"
        t.add_row("App switches (5m window)", f"[{sw_col}]{switches}[/{sw_col}]")

        console.print(Panel(t, border_style="yellow"))

    def _exit(self):
        console.print("\n[dim]ANKVERSE shutting down. Memory persisted.[/dim]")
