"""
Module: pipeline.py
Purpose: Runs ingestion sources in isolated daemon threads and queues normalized episodes.
Owned by: ANKVERSE Ingestion
Dependencies: logging, queue, threading, time, core.config, core.utils, memory.schema
Thread safety: Yes; Queue and Event coordinate source threads safely.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

from core.config import CONFIG
from core.utils import log_exception
from memory.schema import Episode


logger = logging.getLogger(__name__)

QUEUE_MAX_SIZE = 500
DRAIN_DEFAULT_MAX_ITEMS = 20
SOURCE_ERROR_BACKOFF_SECONDS = 5


class IngestionPipeline:
    """Threaded ingestion orchestrator.

    Created by Daemon during startup and stopped when Daemon stops.
    Source objects run on individual daemon threads named ingest-<source>.
    It must not perform analysis or memory writes; it only collects episodes
    and routes mentor callbacks.
    """

    def __init__(self):
        """Initialize the source queue and stop event.

        Args:
            None.

        Returns:
            None: Pipeline is ready to start.

        Raises:
            None.
        """
        self._queue: queue.Queue[Episode] = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self.on_mentor_message = None

    def start(self) -> None:
        """Start all enabled ingestion source threads.

        Args:
            None.

        Returns:
            None: Enabled sources are running in background threads.

        Raises:
            None: Source import or start failures are logged and skipped.
        """
        for source, interval in self._build_sources():
            try:
                thread = threading.Thread(
                    target=self._run_source,
                    args=(source, interval),
                    daemon=True,
                    name=f"ingest-{source.name}",
                )
                thread.start()
                self._threads.append(thread)
                logger.info("Started ingestion source %s every %ss", source.name, interval)
            except Exception as exc:
                log_exception(logger, f"start ingestion source {source.name}", exc)

    def stop(self) -> None:
        """Signal all source threads to stop.

        Args:
            None.

        Returns:
            None: Stop event is set; daemon threads exit on next interval.

        Raises:
            None.
        """
        self._stop.set()

    def drain(self, max_items: int = DRAIN_DEFAULT_MAX_ITEMS) -> list[Episode]:
        """Drain available episodes without blocking.

        Args:
            max_items: Maximum episodes to drain.

        Returns:
            list[Episode]: Episodes available at call time.

        Raises:
            None: Queue failures are logged and return already drained items.
        """
        episodes: list[Episode] = []
        try:
            for _ in range(max_items):
                try:
                    episodes.append(self._queue.get_nowait())
                except queue.Empty:
                    break
        except Exception as exc:
            log_exception(logger, "pipeline drain", exc)
        return episodes

    def _build_sources(self) -> list[tuple["BaseSource", float]]:
        """Create enabled source instances and intervals.

        Args:
            None.

        Returns:
            list[tuple[BaseSource, float]]: Enabled source/interval pairs.

        Raises:
            None: Import failures are logged and omitted.
        """
        cfg = CONFIG.ingestion
        sources: list[tuple[BaseSource, float]] = []
        self._append_source(sources, "screen", cfg.enable_screen, cfg.screen_interval_seconds)
        self._append_source(sources, "audio", cfg.enable_audio, cfg.audio_chunk_seconds)
        self._append_source(sources, "camera", cfg.enable_camera, cfg.camera_interval_seconds)
        self._append_source(sources, "calendar", cfg.enable_calendar, cfg.calendar_sync_minutes * 60)
        self._append_source(sources, "messages", cfg.enable_messages, cfg.messages_sync_minutes * 60)
        self._append_source(sources, "notes", cfg.enable_notes, cfg.notes_sync_minutes * 60)
        self._append_source(sources, "activity", cfg.enable_activity, cfg.activity_interval_seconds)
        self._append_source(sources, "filesystem", cfg.enable_filesystem, cfg.filesystem_interval_seconds)
        self._append_source(sources, "health", getattr(cfg, "enable_health", True), 3600)
        self._append_source(sources, "git", getattr(cfg, "enable_git", True), 300)
        self._append_source(sources, "ios_bridge", getattr(cfg, "enable_ios_bridge", True), 300)
        return sources

    def _append_source(
        self,
        sources: list[tuple["BaseSource", float]],
        source_name: str,
        enabled: bool,
        interval: float,
    ) -> None:
        """Append one source by module name when enabled.

        Args:
            sources: Mutable source list.
            source_name: Ingestion module name.
            enabled: Whether the source is enabled.
            interval: Collection interval in seconds.

        Returns:
            None: Source is appended when import succeeds.

        Raises:
            None: Import and construction failures are logged and swallowed.
        """
        if not enabled:
            return
        try:
            source = self._source_factory(source_name)
            if source is None:
                return
            if source.name == "camera":
                source.on_mentor_message = self._on_mentor_message
            sources.append((source, interval))
        except Exception as exc:
            log_exception(logger, f"append source {source_name}", exc)

    def _source_factory(self, source_name: str) -> "BaseSource | None":
        """Construct a source instance by known source name.

        Args:
            source_name: Source module key.

        Returns:
            BaseSource | None: Source instance, or None when unavailable.

        Raises:
            None: Import failures are logged and return None.
        """
        try:
            if source_name == "screen":
                from ingestion.screen import ScreenSource

                return ScreenSource()
            if source_name == "audio":
                from ingestion.audio import AudioSource

                return AudioSource()
            if source_name == "camera":
                from ingestion.camera import CameraSource

                return CameraSource()
            if source_name == "calendar":
                from ingestion.calendar import CalendarSource

                return CalendarSource()
            if source_name == "messages":
                from ingestion.messages import MessagesSource

                return MessagesSource()
            if source_name == "notes":
                from ingestion.notes import NotesSource

                return NotesSource()
            if source_name == "activity":
                from ingestion.activity import ActivitySource

                return ActivitySource()
            if source_name == "filesystem":
                from ingestion.filesystem import FilesystemSource

                return FilesystemSource()
            if source_name == "health":
                from ingestion.health import HealthSource

                return HealthSource()
            if source_name == "git":
                from ingestion.git import GitSource

                return GitSource()
            if source_name == "ios_bridge":
                from ingestion.ios_bridge import IOSBridgeSource

                return IOSBridgeSource()
        except ImportError as exc:
            log_exception(logger, f"source import {source_name}", exc)
        return None

    def _on_mentor_message(self, msg: str) -> None:
        """Route mentor messages to the daemon or CLI callback.

        Args:
            msg: Mentor message text.

        Returns:
            None: Callback is invoked when present.

        Raises:
            None: Callback failures are logged and swallowed.
        """
        if not self.on_mentor_message:
            return
        try:
            self.on_mentor_message(msg)
        except Exception as exc:
            log_exception(logger, "mentor callback", exc)

    def _run_source(self, source: "BaseSource", interval: float) -> None:
        """Run one source collection loop on a daemon thread.

        Args:
            source: Source instance.
            interval: Collection interval in seconds.

        Returns:
            None: Loop exits when stop event is set.

        Raises:
            None: Source failures are logged and loop continues.
        """
        while not self._stop.is_set():
            cycle_started = time.time()
            try:
                episodes = source.collect()
                for episode in episodes:
                    if self._queue.full():
                        logger.warning("Ingestion queue full; dropping %s episode", source.name)
                        break
                    self._queue.put(episode)
            except Exception as exc:
                log_exception(logger, f"{source.name} collect at {cycle_started}", exc)
                self._stop.wait(SOURCE_ERROR_BACKOFF_SECONDS)
            self._stop.wait(max(0.1, interval))


class BaseSource:
    """Base contract for ingestion sources.

    Source subclasses are created by IngestionPipeline and run on their own
    daemon source thread. They must not write memory directly or raise from
    collect(); collect() returns normalized Episode objects only.
    """

    name: str = "base"

    def collect(self) -> list[Episode]:
        """Collect new source observations.

        Args:
            None.

        Returns:
            list[Episode]: Newly observed episodes.

        Raises:
            NotImplementedError: Base class must be overridden.
        """
        raise NotImplementedError
