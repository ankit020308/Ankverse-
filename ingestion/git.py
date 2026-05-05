"""
Module: git.py
Purpose: Reads nearby Git repository state to sharpen coding-session context.
Owned by: ANKVERSE Ingestion
Dependencies: logging, pathlib, re, subprocess, time
Thread safety: Yes; runs on one git ingestion thread with instance-local repo cache.
"""
from __future__ import annotations

import logging
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

from core.utils import log_exception
from ingestion.pipeline import BaseSource
from memory.episodic import EpisodicMemory
from memory.schema import Episode


logger = logging.getLogger(__name__)

GIT_TIMEOUT_SECONDS = 15
MAX_COMMITS = 3
PATH_PATTERN = re.compile(r"(/Users/[^\s\"']+)")
CODE_APPS = {"Code", "Visual Studio Code", "PyCharm", "IntelliJ IDEA", "Xcode", "Terminal", "iTerm2"}
GIT_IMPORTANCE = 0.68


class GitSource(BaseSource):
    """Git repository context ingestion source.

    Created by IngestionPipeline and run on the ingest-git daemon thread.
    It must not mutate repositories; it only runs read-only git commands with
    strict timeouts.
    """

    name = "git"

    def __init__(self):
        """Initialize Git source memory and cache.

        Args:
            None.

        Returns:
            None: Source is ready for collection.

        Raises:
            None.
        """
        self._episodic = EpisodicMemory()
        self._last_repo: Optional[Path] = None
        self._last_digest = ""

    def collect(self) -> list[Episode]:
        """Collect Git state for the active coding repository.

        Args:
            None.

        Returns:
            list[Episode]: One git episode, or [] when no repository is found.

        Raises:
            None: Git and memory failures are logged and return [].
        """
        try:
            repo = self._detect_repo()
            if repo is None:
                return []
            state = self._repo_state(repo)
            if not state:
                return []
            digest = f"{repo}:{state['branch']}:{state['status_count']}:{state['commits']}"
            if digest == self._last_digest:
                return []
            self._last_digest = digest
            self._last_repo = repo
            content = (
                f"Repo: {repo.name} | Branch: {state['branch']}\n"
                f"Commits: {' / '.join(state['commits'])}\n"
                f"Uncommitted: {state['status_count']} files | "
                f"+{state['insertions']} -{state['deletions']} lines"
            )
            return [
                Episode(
                    id=None,
                    timestamp=time.time(),
                    source="git",
                    content=content,
                    summary=f"{repo.name} on {state['branch']} with {state['status_count']} changed files",
                    tags=["git", "code", repo.name],
                    importance=GIT_IMPORTANCE,
                    metadata={
                        "repo": repo.name,
                        "repo_path": str(repo),
                        "branch": state["branch"],
                        "commits": state["commits"],
                        "uncommitted_files": state["status_count"],
                        "insertions": state["insertions"],
                        "deletions": state["deletions"],
                    },
                )
            ]
        except Exception as exc:
            log_exception(logger, "git collect", exc)
            return []

    def _detect_repo(self) -> Optional[Path]:
        for candidate in self._candidate_paths():
            repo = self._nearest_repo(candidate)
            if repo is not None:
                return repo
        if self._last_repo and (self._last_repo / ".git").exists():
            return self._last_repo
        return None

    def _candidate_paths(self) -> list[Path]:
        paths = []
        for episode in self._episodic.recent(5, source="screen"):
            app = str(episode.metadata.get("active_app", ""))
            if app and app not in CODE_APPS:
                continue
            paths.extend(Path(match) for match in PATH_PATTERN.findall(episode.content))
        for episode in self._episodic.recent(3, source="filesystem"):
            for path in episode.metadata.get("recent_paths", []) or []:
                paths.append(Path(path))
            recent_dir = episode.metadata.get("most_recent_dir")
            if recent_dir:
                paths.append(Path(recent_dir))
        return paths

    @staticmethod
    def _nearest_repo(path: Path) -> Optional[Path]:
        current = path if path.is_dir() else path.parent
        for parent in [current, *current.parents]:
            if (parent / ".git").exists():
                return parent
        return None

    def _repo_state(self, repo: Path) -> dict:
        branch = self._git(repo, ["branch", "--show-current"]) or "unknown"
        commits_raw = self._git(repo, ["log", "--oneline", f"-{MAX_COMMITS}"])
        status_raw = self._git(repo, ["status", "--short"])
        diff_stat = self._git(repo, ["diff", "--stat", "HEAD"])
        commits = [line.strip() for line in commits_raw.splitlines() if line.strip()][:MAX_COMMITS]
        status_count = len([line for line in status_raw.splitlines() if line.strip()])
        insertions, deletions = self._parse_diff_stat(diff_stat)
        return {
            "branch": branch.strip(),
            "commits": commits or ["no commits"],
            "status_count": status_count,
            "insertions": insertions,
            "deletions": deletions,
        }

    @staticmethod
    def _git(repo: Path, args: list[str]) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(repo), *args],
                capture_output=True,
                text=True,
                timeout=GIT_TIMEOUT_SECONDS,
                check=False,
            )
            if result.returncode != 0:
                logger.debug("git %s: exit %s", " ".join(args), result.returncode)
                return ""
            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            logger.debug("git %s: timeout", " ".join(args))
        except OSError as exc:
            logger.debug("git %s: %s", " ".join(args), exc)
        except Exception as exc:
            logger.debug("git %s: %s", " ".join(args), exc)
        return ""

    @staticmethod
    def _parse_diff_stat(diff_stat: str) -> tuple[int, int]:
        insertions = 0
        deletions = 0
        for line in diff_stat.splitlines():
            if "insertion" in line:
                match = re.search(r"(\d+) insertion", line)
                insertions = int(match.group(1)) if match else 0
            if "deletion" in line:
                match = re.search(r"(\d+) deletion", line)
                deletions = int(match.group(1)) if match else 0
        return insertions, deletions
