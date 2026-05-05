"""
Module: cron.py
Purpose: Runs ANKVERSE daily, weekly, prediction, and self-improvement jobs in-process.
Owned by: ANKVERSE Scheduler
Dependencies: datetime, logging, pathlib, subprocess, threading, time
Thread safety: Yes; scheduler state is protected by a lock and runs on one daemon thread.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from core.utils import ensure_dir, format_timestamp, log_exception, truncate
from interface.notifications import notify


logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
LOGS_DIR = ROOT / "data" / "logs"
DAILY_REPORTS_PATH = LOGS_DIR / "daily_reports.md"
WEEKLY_REPORTS_PATH = LOGS_DIR / "weekly_reports.md"
SCHEDULER_WAKE_SECONDS = 60
SUBPROCESS_TIMEOUT_SECONDS = 10
NOTIFICATION_LIMIT = 500
PREDICTION_INTERVAL_SECONDS = 6 * 3600
SELF_IMPROVEMENT_INTERVAL_SECONDS = 24 * 3600
DAILY_REVIEW_HOUR = 8
WEEKLY_REVIEW_HOUR = 9
SUNDAY_WEEKDAY = 6


class Scheduler:
    """In-process scheduler for recurring ANKVERSE jobs.

    Created by Daemon and stopped during daemon shutdown. It runs on the
    ankverse-scheduler daemon thread. It must not own ingestion or CLI state;
    it only invokes bounded callbacks and subprocess review scripts.
    """

    def __init__(self, brain, config):
        """Initialize scheduler state.

        Args:
            brain: Shared Brain instance.
            config: Reserved scheduler config object.

        Returns:
            None: Scheduler is ready to start.

        Raises:
            None.
        """
        self.brain = brain
        self.config = config
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._started_at = time.time()
        now = datetime.now()
        self._jobs = {
            "daily_review": self._job_record("daily_review", self._next_daily(now), self._run_daily_review),
            "weekly_review": self._job_record("weekly_review", self._next_weekly(now), self._run_weekly_review),
            "self_improvement": self._job_record(
                "self_improvement",
                datetime.fromtimestamp(self._started_at + SELF_IMPROVEMENT_INTERVAL_SECONDS),
                self._run_self_improvement,
            ),
            "predictions": self._job_record(
                "predictions",
                datetime.fromtimestamp(self._started_at + PREDICTION_INTERVAL_SECONDS),
                self._run_predictions,
            ),
        }

    def start(self) -> None:
        """Start the scheduler daemon thread.

        Args:
            None.

        Returns:
            None: Scheduler loop is running.

        Raises:
            None: Thread start failures are logged.
        """
        try:
            ensure_dir(LOGS_DIR)
            self._thread = threading.Thread(target=self._loop, daemon=True, name="ankverse-scheduler")
            self._thread.start()
            logger.info("Scheduler started")
        except Exception as exc:
            log_exception(logger, "scheduler start", exc)

    def stop(self) -> None:
        """Stop the scheduler loop.

        Args:
            None.

        Returns:
            None: Stop event is set.

        Raises:
            None.
        """
        self._stop.set()

    def next_scheduled(self) -> list[dict]:
        """Return current job schedule state.

        Args:
            None.

        Returns:
            list[dict]: Jobs with next run, last run, and status.

        Raises:
            None: State failures are logged and return [].
        """
        try:
            with self._lock:
                rows = []
                for job in self._jobs.values():
                    rows.append(
                        {
                            "name": job["name"],
                            "next_run_str": job["next_run"].strftime("%Y-%m-%d %H:%M"),
                            "last_run_str": format_timestamp(job["last_run"]) if job["last_run"] else "never",
                            "status": job["status"],
                        }
                    )
                return rows
        except Exception as exc:
            log_exception(logger, "scheduler next scheduled", exc)
            return []

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                now = datetime.now()
                due = []
                with self._lock:
                    for job in self._jobs.values():
                        if now >= job["next_run"]:
                            due.append(job)
                for job in due:
                    self._run_job(job)
            except Exception as exc:
                log_exception(logger, "scheduler loop", exc)
                self._stop.wait(5)
            self._stop.wait(SCHEDULER_WAKE_SECONDS)

    def _run_job(self, job: dict) -> None:
        try:
            with self._lock:
                job["status"] = "running"
            job["callback"]()
            with self._lock:
                job["last_run"] = time.time()
                job["status"] = "ok"
                job["next_run"] = self._next_run_for(job["name"], datetime.now())
        except Exception as exc:
            log_exception(logger, f"scheduler job {job['name']}", exc)
            with self._lock:
                job["last_run"] = time.time()
                job["status"] = "error"
                job["next_run"] = self._next_run_for(job["name"], datetime.now())

    def _run_daily_review(self) -> None:
        output = self._run_script("daily_review.py")
        if output:
            notify(truncate(output, NOTIFICATION_LIMIT), title="ANKVERSE Daily Review")
            self._append_report(DAILY_REPORTS_PATH, "Daily Review", output)

    def _run_weekly_review(self) -> None:
        output = self._run_script("week_review.py")
        if output:
            notify(truncate(output, NOTIFICATION_LIMIT), title="ANKVERSE Weekly Review")
            self._append_report(WEEKLY_REPORTS_PATH, "Weekly Review", output)

    def _run_self_improvement(self) -> None:
        self.brain.trigger_self_improvement()

    def _run_predictions(self) -> None:
        self.brain.generate_predictions()

    @staticmethod
    def _run_script(script_name: str) -> str:
        script_path = SCRIPTS_DIR / script_name
        try:
            result = subprocess.run(
                ["python3", str(script_path)],
                capture_output=True,
                text=True,
                timeout=SUBPROCESS_TIMEOUT_SECONDS,
                check=False,
                cwd=str(ROOT),
            )
            if result.returncode != 0:
                logger.debug(
                    "scheduler script %s exited %s: %s",
                    script_name,
                    result.returncode,
                    result.stderr.strip(),
                )
                return ""
            return (result.stdout or result.stderr).strip()
        except subprocess.TimeoutExpired as exc:
            log_exception(logger, f"scheduler script {script_name}", exc)
        except OSError as exc:
            log_exception(logger, f"scheduler script {script_name}", exc)
        except Exception as exc:
            log_exception(logger, f"scheduler script {script_name}", exc)
        return ""

    @staticmethod
    def _append_report(path: Path, title: str, output: str) -> None:
        try:
            ensure_dir(path.parent)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(f"\n\n## {title} — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
                fh.write(output.strip() + "\n")
        except OSError as exc:
            log_exception(logger, f"append report {path}", exc)

    @staticmethod
    def _job_record(name: str, next_run: datetime, callback) -> dict:
        return {
            "name": name,
            "next_run": next_run,
            "last_run": None,
            "status": "scheduled",
            "callback": callback,
        }

    @staticmethod
    def _next_daily(now: datetime) -> datetime:
        target = now.replace(hour=DAILY_REVIEW_HOUR, minute=0, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return target

    @staticmethod
    def _next_weekly(now: datetime) -> datetime:
        days_until = (SUNDAY_WEEKDAY - now.weekday()) % 7
        target = (now + timedelta(days=days_until)).replace(
            hour=WEEKLY_REVIEW_HOUR,
            minute=0,
            second=0,
            microsecond=0,
        )
        if target <= now:
            target += timedelta(days=7)
        return target

    def _next_run_for(self, name: str, now: datetime) -> datetime:
        if name == "daily_review":
            return self._next_daily(now)
        if name == "weekly_review":
            return self._next_weekly(now)
        if name == "self_improvement":
            return now + timedelta(seconds=SELF_IMPROVEMENT_INTERVAL_SECONDS)
        if name == "predictions":
            return now + timedelta(seconds=PREDICTION_INTERVAL_SECONDS)
        return now + timedelta(seconds=SCHEDULER_WAKE_SECONDS)
