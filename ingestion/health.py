"""
Module: health.py
Purpose: Parses Apple Health export.xml into daily sleep, heart, step, and calorie episodes.
Owned by: ANKVERSE Ingestion
Dependencies: collections, datetime, logging, pathlib, time, xml.etree.ElementTree
Thread safety: Yes; runs on one health ingestion thread with instance-local parse state.
"""
from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ElementTree
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.utils import log_exception
from ingestion.pipeline import BaseSource
from memory.schema import Episode


logger = logging.getLogger(__name__)

HEALTH_EXPORT_PATHS = [
    Path.home() / "Health" / "export.xml",
    Path.home() / "Library" / "Health" / "export.xml",
    Path.home() / "Desktop" / "export.xml",
]
STEP_TYPE = "HKQuantityTypeIdentifierStepCount"
HEART_RATE_TYPE = "HKQuantityTypeIdentifierHeartRate"
RESTING_HEART_RATE_TYPE = "HKQuantityTypeIdentifierRestingHeartRate"
SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
ACTIVE_ENERGY_TYPE = "HKQuantityTypeIdentifierActiveEnergyBurned"
SLEEP_VALUES = {
    "HKCategoryValueSleepAnalysisInBed",
    "HKCategoryValueSleepAnalysisAsleep",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
}
MAX_DAYS_PER_COLLECT = 7
HEALTH_IMPORTANCE = 0.7
DATE_FORMAT = "%Y-%m-%d %H:%M:%S %z"


class HealthSource(BaseSource):
    """Apple Health XML ingestion source.

    Created by IngestionPipeline and run on the ingest-health daemon thread.
    It must not require HealthKit APIs or modify export files; it only parses
    local XML exports when present.
    """

    name = "health"

    def __init__(self):
        """Initialize export state.

        Args:
            None.

        Returns:
            None: Source is ready to parse when an export exists.

        Raises:
            None.
        """
        self._disabled = False
        self._missing_warned = False
        self._last_mtime = 0.0
        self._emitted_dates: set[str] = set()
        self._last_sleep_hours: Optional[float] = None

    def collect(self) -> list[Episode]:
        """Parse Apple Health export data.

        Args:
            None.

        Returns:
            list[Episode]: Daily health episodes not emitted before.

        Raises:
            None: Missing or malformed exports are logged and return [].
        """
        try:
            if self._disabled:
                return []
            export_path = self._export_path()
            if export_path is None:
                self._missing_warned = True
                self._disabled = True
                return []
            mtime = export_path.stat().st_mtime
            if mtime <= self._last_mtime and self._emitted_dates:
                return []
            daily = self._parse_export(export_path)
            self._last_mtime = mtime
            return self._episodes_from_daily(daily)
        except Exception as exc:
            log_exception(logger, "health collect", exc)
            return []

    def last_sleep_hours(self) -> Optional[float]:
        """Return the most recent sleep duration.

        Args:
            None.

        Returns:
            float | None: Last sleep duration in hours, if parsed.

        Raises:
            None.
        """
        return self._last_sleep_hours

    def _export_path(self) -> Optional[Path]:
        for path in HEALTH_EXPORT_PATHS:
            if path.exists():
                return path
        return None

    def _parse_export(self, path: Path) -> dict[str, dict]:
        daily: dict[str, dict] = defaultdict(lambda: {
            "sleep_seconds": 0.0,
            "steps": 0.0,
            "resting_hr": [],
            "heart_rate": [],
            "calories": 0.0,
        })
        try:
            for _, elem in ElementTree.iterparse(path, events=("end",)):
                if elem.tag != "Record":
                    elem.clear()
                    continue
                record_type = elem.attrib.get("type", "")
                if record_type not in {STEP_TYPE, HEART_RATE_TYPE, RESTING_HEART_RATE_TYPE, SLEEP_TYPE, ACTIVE_ENERGY_TYPE}:
                    elem.clear()
                    continue
                date_key = self._record_date(elem.attrib)
                if not date_key:
                    elem.clear()
                    continue
                value = elem.attrib.get("value", "")
                if record_type == SLEEP_TYPE and value in SLEEP_VALUES:
                    daily[date_key]["sleep_seconds"] += self._duration_seconds(elem.attrib)
                elif record_type == STEP_TYPE:
                    daily[date_key]["steps"] += self._float_value(value)
                elif record_type == RESTING_HEART_RATE_TYPE:
                    daily[date_key]["resting_hr"].append(self._float_value(value))
                elif record_type == HEART_RATE_TYPE:
                    daily[date_key]["heart_rate"].append(self._float_value(value))
                elif record_type == ACTIVE_ENERGY_TYPE:
                    daily[date_key]["calories"] += self._float_value(value)
                elem.clear()
        except ElementTree.ParseError as exc:
            log_exception(logger, "health XML parse", exc)
        return daily

    def _episodes_from_daily(self, daily: dict[str, dict]) -> list[Episode]:
        episodes = []
        for date_key in sorted(daily.keys())[-MAX_DAYS_PER_COLLECT:]:
            if date_key in self._emitted_dates:
                continue
            row = daily[date_key]
            sleep_hours = round(row["sleep_seconds"] / 3600, 2)
            resting_hr = self._average(row["resting_hr"])
            steps = int(row["steps"])
            calories = int(row["calories"])
            self._last_sleep_hours = sleep_hours if sleep_hours > 0 else self._last_sleep_hours
            content = (
                f"Sleep: {sleep_hours:.1f}h | Resting HR: "
                f"{resting_hr:.0f}bpm | Steps: {steps:,} | Calories: {calories}kcal"
            )
            episodes.append(
                Episode(
                    id=None,
                    timestamp=time.time(),
                    source="health",
                    content=content,
                    summary=f"Health {date_key}: sleep {sleep_hours:.1f}h, steps {steps:,}",
                    tags=["health", "sleep", "steps"],
                    importance=HEALTH_IMPORTANCE,
                    metadata={
                        "date": date_key,
                        "sleep_hours": sleep_hours,
                        "resting_heart_rate": resting_hr,
                        "steps": steps,
                        "active_energy_kcal": calories,
                    },
                )
            )
            self._emitted_dates.add(date_key)
        return episodes

    @staticmethod
    def _record_date(attrs: dict) -> str:
        raw = attrs.get("startDate") or attrs.get("creationDate")
        parsed = HealthSource._parse_date(raw)
        return parsed.strftime("%Y-%m-%d") if parsed else ""

    @staticmethod
    def _duration_seconds(attrs: dict) -> float:
        start = HealthSource._parse_date(attrs.get("startDate"))
        end = HealthSource._parse_date(attrs.get("endDate"))
        if not start or not end:
            return 0.0
        return max(0.0, (end - start).total_seconds())

    @staticmethod
    def _parse_date(value: Optional[str]) -> Optional[datetime]:
        if not value:
            return None
        try:
            return datetime.strptime(value, DATE_FORMAT)
        except ValueError:
            return None

    @staticmethod
    def _float_value(value: str) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _average(values: list[float]) -> float:
        clean = [value for value in values if value > 0]
        return sum(clean) / len(clean) if clean else 0.0
