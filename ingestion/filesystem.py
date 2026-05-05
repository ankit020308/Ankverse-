"""
Module: filesystem.py
Purpose: Polls watched directories for recent file changes and summarizes work activity.
Owned by: ANKVERSE Ingestion
Dependencies: collections, logging, os, pathlib, time
Thread safety: Yes; runs on one filesystem ingestion thread with instance-local scan state.
"""
from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from pathlib import Path

from core.utils import format_timestamp, log_exception
from ingestion.pipeline import BaseSource
from memory.schema import Episode


logger = logging.getLogger(__name__)

WATCHED_DIRS = [
    Path.home() / "Desktop",
    Path.home() / "Documents",
    Path.home() / "Downloads",
    Path.home() / "Developer",
    Path.home() / "Projects",
    Path.home() / "Code",
    Path.home() / "repos",
]

CATEGORY_MAP = {
    "code": {
        ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".cpp", ".h",
        ".java", ".kt", ".swift", ".rb", ".php", ".sh", ".bash", ".zsh", ".sql",
        ".html", ".css", ".scss", ".vue", ".svelte",
    },
    "data": {".csv", ".json", ".xml", ".yaml", ".yml", ".toml", ".parquet", ".db", ".sqlite", ".xlsx", ".xls"},
    "writing": {".md", ".txt", ".rst", ".tex", ".docx", ".doc", ".rtf", ".pages"},
    "design": {".fig", ".sketch", ".xd", ".psd", ".ai", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"},
    "notebook": {".ipynb"},
    "config": {".env", ".cfg", ".ini", ".conf", ".plist", ".lock"},
}

EXT_TO_CATEGORY: dict[str, str] = {
    extension: category for category, extensions in CATEGORY_MAP.items() for extension in extensions
}

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".tox",
    "dist",
    "build",
    ".cache",
    ".DS_Store",
    "Library",
    "Music",
    "Movies",
    "Pictures",
}

MAX_DEPTH = 4
MAX_FILES_PER_COLLECT = 60
INITIAL_LOOKBACK_SECONDS = 300.0
FILESYSTEM_BASE_IMPORTANCE = 0.55
FILESYSTEM_CODE_IMPORTANCE = 0.65
FILESYSTEM_BUSY_BONUS = 0.1
FILESYSTEM_BUSY_THRESHOLD = 20
FILESYSTEM_MAX_IMPORTANCE = 0.8


def _scan(directory: Path, since_ts: float, depth: int = 0) -> list[tuple[Path, float]]:
    if depth > MAX_DEPTH:
        return []
    results: list[tuple[Path, float]] = []
    try:
        for entry in os.scandir(directory):
            if entry.name.startswith(".") or entry.name in IGNORE_DIRS:
                continue
            try:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    results.extend(_scan(path, since_ts, depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    modified_ts = entry.stat().st_mtime
                    if modified_ts >= since_ts:
                        results.append((path, modified_ts))
            except (PermissionError, OSError):
                continue
    except (PermissionError, OSError):
        return results
    return results


class FilesystemSource(BaseSource):
    """Filesystem polling ingestion source.

    Created by IngestionPipeline and run on the ingest-filesystem daemon thread.
    It must not watch the entire home directory or read file contents; it only
    records bounded metadata about recently modified files.
    """

    name = "filesystem"

    def __init__(self):
        """Initialize scan cursor.

        Args:
            None.

        Returns:
            None: First scan looks back five minutes.

        Raises:
            None.
        """
        self._last_scan_ts = time.time() - INITIAL_LOOKBACK_SECONDS

    def collect(self) -> list[Episode]:
        """Scan watched directories for recently modified files.

        Args:
            None.

        Returns:
            list[Episode]: One filesystem episode, or [] when no changes exist.

        Raises:
            None: Scan failures are logged and return [].
        """
        try:
            now = time.time()
            since = self._last_scan_ts
            all_files = self._collect_files(since)
            self._last_scan_ts = now
            if not all_files:
                return []
            all_files.sort(key=lambda item: -item[1])
            all_files = all_files[:MAX_FILES_PER_COLLECT]
            by_category, uncategorized = self._group_files(all_files)
            primary_category = max(by_category, key=lambda c: len(by_category[c])) if by_category else "misc"
            most_recent_path, _ = all_files[0]
            total = len(all_files)
            content = self._content(since, total, by_category, uncategorized, most_recent_path)
            importance = self._importance(primary_category, total)
            return [
                Episode(
                    id=None,
                    timestamp=now,
                    source="filesystem",
                    content=content,
                    summary=f"{total} files modified | primary work: {primary_category} | latest: {most_recent_path.name}",
                    tags=["filesystem", primary_category, "files"],
                    importance=importance,
                    metadata={
                        "total_files": total,
                        "primary_category": primary_category,
                        "categories": {category: len(paths) for category, paths in by_category.items()},
                        "most_recent_file": most_recent_path.name,
                        "most_recent_dir": str(most_recent_path.parent),
                        "recent_paths": [str(path) for path, _ in all_files[:10]],
                    },
                )
            ]
        except Exception as exc:
            log_exception(logger, "filesystem collect", exc)
            return []

    def _collect_files(self, since_ts: float) -> list[tuple[Path, float]]:
        all_files: list[tuple[Path, float]] = []
        for directory in WATCHED_DIRS:
            try:
                if directory.exists():
                    all_files.extend(_scan(directory, since_ts))
            except OSError as exc:
                log_exception(logger, f"filesystem directory scan {directory}", exc)
        return all_files

    def _group_files(self, files: list[tuple[Path, float]]) -> tuple[dict[str, list[Path]], list[Path]]:
        by_category: dict[str, list[Path]] = defaultdict(list)
        uncategorized: list[Path] = []
        for path, _ in files:
            category = EXT_TO_CATEGORY.get(path.suffix.lower())
            if category:
                by_category[category].append(path)
            else:
                uncategorized.append(path)
        return by_category, uncategorized

    def _content(
        self,
        since_ts: float,
        total: int,
        by_category: dict[str, list[Path]],
        uncategorized: list[Path],
        most_recent_path: Path,
    ) -> str:
        lines = []
        for category, paths in sorted(by_category.items()):
            names = [path.name for path in paths[:6]]
            lines.append(f"  {category} ({len(paths)}): {', '.join(names)}")
        if uncategorized:
            names = [path.name for path in uncategorized[:4]]
            lines.append(f"  other ({len(uncategorized)}): {', '.join(names)}")
        return (
            f"File activity since {format_timestamp(since_ts)} ({total} files modified):\n"
            + "\n".join(lines)
            + f"\n\nMost recently modified: {most_recent_path.name} ({most_recent_path.parent.name}/)"
        )

    @staticmethod
    def _importance(primary_category: str, total: int) -> float:
        importance = FILESYSTEM_BASE_IMPORTANCE
        if primary_category in ("code", "notebook"):
            importance = FILESYSTEM_CODE_IMPORTANCE
        if total > FILESYSTEM_BUSY_THRESHOLD:
            importance = min(FILESYSTEM_MAX_IMPORTANCE, importance + FILESYSTEM_BUSY_BONUS)
        return importance
