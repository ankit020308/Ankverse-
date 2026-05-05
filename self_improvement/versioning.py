"""
Version-controlled snapshots of the system's own configuration and prompt architecture.
Every self-improvement cycle creates a versioned snapshot before applying changes.
Rollback is always possible.
"""
import json
import time
import shutil
from pathlib import Path
from typing import Optional

from core.config import CONFIG, VERSIONS_DIR, DATA_DIR


class VersionManager:
    def __init__(self, versions_dir: Optional[Path] = None):
        self._dir = versions_dir or VERSIONS_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    def _snapshot_id(self) -> str:
        return time.strftime("v%Y%m%d_%H%M%S")

    def snapshot(self, reason: str = "") -> str:
        """Save current system config as a versioned snapshot. Returns snapshot id."""
        vid = self._snapshot_id()
        snap = {
            "id": vid,
            "timestamp": time.time(),
            "reason": reason,
            "config": {
                "version": CONFIG.version,
                "system_prompt": CONFIG.system_prompt,
                "llm": {
                    "model": CONFIG.llm.model,
                    "temperature": CONFIG.llm.temperature,
                    "memory_top_k": CONFIG.llm.memory_top_k,
                    "context_window": CONFIG.llm.context_window,
                },
                "memory": {
                    "working_memory_size": CONFIG.memory.working_memory_size,
                    "semantic_threshold": CONFIG.memory.semantic_threshold,
                },
                "self_improvement": {
                    "eval_trigger_interactions": CONFIG.self_improvement.eval_trigger_interactions,
                },
            },
        }
        path = self._dir / f"{vid}.json"
        path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        self._prune()
        return vid

    def _prune(self):
        versions = sorted(self._dir.glob("v*.json"), key=lambda p: p.stat().st_mtime)
        max_keep = CONFIG.self_improvement.max_versions
        for old in versions[:-max_keep]:
            old.unlink(missing_ok=True)

    def list_versions(self) -> list[dict]:
        versions = sorted(self._dir.glob("v*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        result = []
        for p in versions:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                result.append({
                    "id": data["id"],
                    "timestamp": data["timestamp"],
                    "reason": data.get("reason", ""),
                })
            except Exception:
                pass
        return result

    def rollback(self, version_id: str) -> bool:
        path = self._dir / f"{version_id}.json"
        if not path.exists():
            return False
        snap = json.loads(path.read_text(encoding="utf-8"))
        cfg = snap["config"]
        CONFIG.system_prompt = cfg["system_prompt"]
        CONFIG.llm.model = cfg["llm"]["model"]
        CONFIG.llm.temperature = cfg["llm"]["temperature"]
        CONFIG.llm.memory_top_k = cfg["llm"]["memory_top_k"]
        CONFIG.memory.working_memory_size = cfg["memory"]["working_memory_size"]
        CONFIG.memory.semantic_threshold = cfg["memory"]["semantic_threshold"]
        CONFIG.save()
        return True

    def latest(self) -> Optional[dict]:
        versions = self.list_versions()
        return versions[0] if versions else None
