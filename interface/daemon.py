"""
Module: daemon.py
Purpose: Runs ingestion and scheduled maintenance while the CLI remains responsive.
Owned by: ANKVERSE Interface
Dependencies: logging, threading, time, core.brain, ingestion.pipeline, scheduler.cron
Thread safety: Yes; daemon loop uses thread-safe pipeline queues and stop events.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

from core.brain import Brain
from core.utils import log_exception, truncate
from ingestion.pipeline import IngestionPipeline

try:
    from scheduler.cron import Scheduler
except Exception:
    Scheduler = None

try:
    from core.anomaly import AnomalyDetector
    _ANOMALY_OK = True
except Exception:
    _ANOMALY_OK = False

try:
    from core.autonomous import AutonomousEngine
    _AUTONOMOUS_OK = True
except Exception:
    _AUTONOMOUS_OK = False

try:
    from core.synthesis import CrossSourceAnalyzer
    _SYNTHESIS_OK = True
except Exception:
    _SYNTHESIS_OK = False

try:
    from prediction.resolver import PredictionResolver
    _RESOLVER_OK = True
except Exception:
    _RESOLVER_OK = False


logger = logging.getLogger(__name__)

DAEMON_DRAIN_INTERVAL_SECONDS = 15
DAEMON_ERROR_SLEEP_SECONDS = 5
DAEMON_DRAIN_MAX_ITEMS = 10
INGEST_DEBUG_LIMIT = 80


class Daemon:
    """Background runtime for ANKVERSE.

    Created by main.py during startup and destroyed on process shutdown.
    It runs on an ankverse-daemon thread plus source threads created by the
    ingestion pipeline. It must not own CLI rendering or direct user prompts.
    """

    def __init__(self, brain: Brain, on_mentor_message: Optional[Callable[[str], None]] = None):
        """Initialize daemon dependencies.

        Args:
            brain: Shared Brain instance.
            on_mentor_message: Optional callback for mentor messages.

        Returns:
            None: Daemon is ready to start.

        Raises:
            None.
        """
        self.brain = brain
        self.pipeline = IngestionPipeline()
        self.scheduler = Scheduler(brain, None) if Scheduler is not None else None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._on_mentor_message = on_mentor_message

        # ── new subsystems ────────────────────────────────────────────────────
        self.anomaly: Optional[object] = (
            AnomalyDetector() if _ANOMALY_OK else None
        )
        self.autonomous: Optional[object] = (
            AutonomousEngine(brain, cooldown_minutes=15.0) if _AUTONOMOUS_OK else None
        )
        self._synthesizer: Optional[object] = (
            CrossSourceAnalyzer() if _SYNTHESIS_OK else None
        )
        self._resolver: Optional[object] = (
            PredictionResolver(brain.episodic, brain.prediction) if _RESOLVER_OK else None
        )
        # Resolver runs every N drain cycles, not every cycle (LLM calls are expensive)
        self._resolver_cycle: int = 0
        self._resolver_every: int = 4   # check predictions every 4th drain (≈ 60s)

    def set_mentor_callback(self, cb: Callable[[str], None]) -> None:
        """Register or replace the mentor message callback.

        Args:
            cb: Callback accepting one mentor message string.

        Returns:
            None: Callback is installed on daemon, pipeline, anomaly detector,
                  and autonomous engine.

        Raises:
            None: Callback assignment cannot fail.
        """
        self._on_mentor_message = cb
        self.pipeline.on_mentor_message = cb
        if self.anomaly:
            self.anomaly.set_callback(cb)
        if self.autonomous:
            self.autonomous.set_callback(cb)

    def set_voice(self, voice) -> None:
        """Pass a VoiceChat instance to the autonomous engine so it can speak."""
        if self.autonomous:
            self.autonomous.set_voice(voice)

    def start(self) -> None:
        """Start ingestion, scheduler, and the daemon drain loop.

        Args:
            None.

        Returns:
            None: Background threads are running.

        Raises:
            None: Start failures are logged and swallowed.
        """
        try:
            if self._on_mentor_message:
                self.pipeline.on_mentor_message = self._on_mentor_message
                if self.anomaly:
                    self.anomaly.set_callback(self._on_mentor_message)
                if self.autonomous:
                    self.autonomous.set_callback(self._on_mentor_message)
            self.pipeline.start()
            if self.scheduler is not None:
                self.scheduler.start()
            if self.autonomous:
                self.autonomous.start()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="ankverse-daemon")
            self._thread.start()
            logger.info("Daemon started")
        except Exception as exc:
            log_exception(logger, "daemon start", exc)

    def stop(self) -> None:
        """Stop daemon-owned background work.

        Args:
            None.

        Returns:
            None: Stop events are set.

        Raises:
            None: Stop failures are logged and swallowed.
        """
        try:
            self._stop.set()
            self.pipeline.stop()
            if self.scheduler is not None:
                self.scheduler.stop()
            if self.autonomous:
                self.autonomous.stop()
        except Exception as exc:
            log_exception(logger, "daemon stop", exc)

    def next_scheduled(self) -> list[dict]:
        """Return scheduler state for CLI display.

        Args:
            None.

        Returns:
            list[dict]: Scheduled job state records.

        Raises:
            None: Scheduler failures are logged and return [].
        """
        if self.scheduler is None:
            return []
        try:
            return self.scheduler.next_scheduled()
        except Exception as exc:
            log_exception(logger, "daemon scheduler state", exc)
            return []

    def _loop(self) -> None:
        """Drain ingestion episodes into Brain on the daemon thread.

        Args:
            None.

        Returns:
            None: Loop exits when stop event is set.

        Raises:
            None: All failures are logged; loop sleeps briefly and continues.
        """
        while not self._stop.is_set():
            try:
                episodes = self.pipeline.drain(max_items=DAEMON_DRAIN_MAX_ITEMS)
                for episode in episodes:
                    self._ingest_episode(episode)

                # Cross-source synthesis over this batch
                if episodes and self._synthesizer:
                    try:
                        self._synthesizer.analyze(episodes, self.brain)
                    except Exception as exc:
                        log_exception(logger, "cross-source synthesis", exc)

                # Prediction auto-resolution (throttled)
                self._resolver_cycle += 1
                if self._resolver and self._resolver_cycle >= self._resolver_every:
                    self._resolver_cycle = 0
                    try:
                        self._resolver.run_cycle()
                    except Exception as exc:
                        log_exception(logger, "prediction resolver", exc)

            except Exception as exc:
                log_exception(logger, "daemon drain loop", exc)
                self._stop.wait(DAEMON_ERROR_SLEEP_SECONDS)
            self._stop.wait(DAEMON_DRAIN_INTERVAL_SECONDS)

    def _ingest_episode(self, episode) -> None:
        try:
            self.brain.ingest(episode)
            logger.debug(
                "Ingested episode [%s] %s",
                episode.source,
                truncate(episode.summary or episode.content, INGEST_DEBUG_LIMIT),
            )
            # Notify anomaly detector and autonomous engine about the new episode
            if self.anomaly:
                try:
                    self.anomaly.push_episode(episode)
                except Exception as exc:
                    log_exception(logger, "anomaly push", exc)
            if self.autonomous:
                try:
                    self.autonomous.notify_episode(episode)
                except Exception as exc:
                    log_exception(logger, "autonomous notify", exc)
        except Exception as exc:
            log_exception(logger, f"ingest episode {getattr(episode, 'source', 'unknown')}", exc)
            time.sleep(DAEMON_ERROR_SLEEP_SECONDS)
