"""
Module: semantic.py
Purpose: Stores and recalls vector memories through a self-healing ChromaDB index.
Owned by: ANKVERSE Memory
Dependencies: chromadb, hashlib, logging, pathlib, shutil, threading, time
Thread safety: Yes; ChromaDB access is serialized through an instance lock.
"""
from __future__ import annotations

import hashlib
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings

from core.config import CONFIG
from core.llm import LLM_INSTANCE
from core.utils import ensure_dir, log_exception


logger = logging.getLogger(__name__)

COLLECTION_NAME = "life_memories"
HASH_LENGTH = 16
SECONDS_PER_DAY = 86400
LOW_IMPORTANCE_CUTOFF = 0.4


class SemanticMemory:
    """ChromaDB-backed semantic recall store.

    Created once by Brain at startup and used throughout process lifetime.
    It must not decide memory importance or own episodic records; it only
    embeds, stores, recalls, counts, and prunes semantic documents.
    """

    def __init__(self, path: Optional[str] = None):
        """Initialize or repair the ChromaDB collection.

        Args:
            path: Optional ChromaDB directory override.

        Returns:
            None: Collection is ready when initialization succeeds.

        Raises:
            None: Initialization failures are logged and operations return safe defaults.
        """
        self.path = Path(path or CONFIG.memory.chroma_path)
        self._lock = threading.Lock()
        self._client = None
        self._col = None
        self._initialize()

    def store(
        self,
        text: str,
        source: str,
        timestamp: Optional[float] = None,
        tags: Optional[list[str]] = None,
        importance: float = 0.5,
        episode_id: Optional[int] = None,
    ) -> None:
        """Store or update one semantic memory.

        Args:
            text: Memory text.
            source: Memory source.
            timestamp: Event timestamp.
            tags: Optional tag list.
            importance: Importance score.
            episode_id: Optional linked episode id.

        Returns:
            None: Memory is stored when possible.

        Raises:
            None: Embedding and ChromaDB failures are logged and swallowed.
        """
        if not text.strip() or self._col is None:
            return
        try:
            embedding = self._embed(text)
            if not embedding:
                return
            metadata = {
                "source": source,
                "timestamp": timestamp or time.time(),
                "importance": importance,
                "tags": ",".join(tags or []),
            }
            if episode_id is not None:
                metadata["episode_id"] = episode_id
            with self._lock:
                self._col.upsert(
                    ids=[self._uid(text, source)],
                    embeddings=[embedding],
                    documents=[text],
                    metadatas=[metadata],
                )
        except Exception as exc:
            log_exception(logger, "semantic store", exc)
            self._heal()

    def recall(
        self,
        query: str,
        n: int = 10,
        source_filter: Optional[str] = None,
        min_importance: float = 0.0,
    ) -> list[dict]:
        """Recall memories by vector similarity.

        Args:
            query: Search query.
            n: Maximum number of results.
            source_filter: Optional source filter.
            min_importance: Minimum importance.

        Returns:
            list[dict]: Ranked memory results.

        Raises:
            None: ChromaDB failures are logged and return [].
        """
        if not query.strip() or self._col is None:
            return []
        try:
            embedding = self._embed(query)
            if not embedding:
                return []
            where = {}
            if source_filter:
                where["source"] = source_filter
            if min_importance > 0.0:
                where["importance"] = {"$gte": min_importance}

            with self._lock:
                count = self._safe_count_locked()
                if count <= 0:
                    return []
                results = self._col.query(
                    query_embeddings=[embedding],
                    n_results=min(n, count),
                    where=where if where else None,
                    include=["documents", "metadatas", "distances"],
                )
            return self._format_results(results)
        except Exception as exc:
            log_exception(logger, "semantic recall", exc)
            self._heal()
            return []

    def count(self) -> int:
        """Count semantic memories.

        Args:
            None.

        Returns:
            int: Number of vector memories, or 0 on failure.

        Raises:
            None: ChromaDB failures are logged and return 0.
        """
        if self._col is None:
            return 0
        try:
            with self._lock:
                return self._safe_count_locked()
        except Exception as exc:
            log_exception(logger, "semantic count", exc)
            self._heal()
            return 0

    def delete_old(self, older_than_days: int = 730) -> None:
        """Delete old low-importance memories.

        Args:
            older_than_days: Age cutoff in days.

        Returns:
            None: Matching records are deleted when possible.

        Raises:
            None: ChromaDB failures are logged and swallowed.
        """
        if self._col is None:
            return
        try:
            cutoff = time.time() - older_than_days * SECONDS_PER_DAY
            with self._lock:
                self._col.delete(
                    where={
                        "timestamp": {"$lt": cutoff},
                        "importance": {"$lt": LOW_IMPORTANCE_CUTOFF},
                    }
                )
        except Exception as exc:
            log_exception(logger, "semantic delete old", exc)
            self._heal()

    def _initialize(self) -> None:
        """Create the ChromaDB client and collection.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: Initialization failures are logged.
        """
        try:
            ensure_dir(self.path)
            self._client = chromadb.PersistentClient(
                path=str(self.path),
                settings=Settings(anonymized_telemetry=False),
            )
            self._col = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            log_exception(logger, "semantic initialize", exc)
            self._client = None
            self._col = None

    def _heal(self) -> None:
        """Delete and reinitialize a corrupt vector store.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: Filesystem and ChromaDB failures are logged.
        """
        try:
            with self._lock:
                self._client = None
                self._col = None
                if self.path.exists():
                    shutil.rmtree(self.path)
                self._initialize()
                logger.warning("Semantic vector store was reset and reinitialized")
        except Exception as exc:
            log_exception(logger, "semantic self-heal", exc)

    def _embed(self, text: str) -> list[float]:
        """Create an embedding for text.

        Args:
            text: Text to embed.

        Returns:
            list[float]: Embedding vector, or [] on failure.

        Raises:
            None: LLM failures are logged by the LLM client.
        """
        return LLM_INSTANCE.embed(text)

    def _uid(self, text: str, source: str) -> str:
        """Build a stable document id.

        Args:
            text: Document text.
            source: Memory source.

        Returns:
            str: Stable short hash id.

        Raises:
            None.
        """
        return hashlib.sha256(f"{source}:{text}".encode("utf-8")).hexdigest()[:HASH_LENGTH]

    def _safe_count_locked(self) -> int:
        """Count collection rows while the caller holds the lock.

        Args:
            None.

        Returns:
            int: Collection count.

        Raises:
            Exception: ChromaDB count failures propagate to caller.
        """
        if self._col is None:
            return 0
        return int(self._col.count())

    def _format_results(self, results: dict) -> list[dict]:
        """Convert raw ChromaDB query results into memory records.

        Args:
            results: Raw ChromaDB query result.

        Returns:
            list[dict]: Filtered and sorted memory records.

        Raises:
            None: Malformed results return [].
        """
        try:
            threshold = 1.0 - CONFIG.memory.semantic_threshold
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            items = []
            for document, metadata, distance in zip(documents, metadatas, distances):
                if distance <= threshold:
                    items.append(
                        {
                            "text": document,
                            "source": metadata.get("source"),
                            "timestamp": metadata.get("timestamp"),
                            "importance": metadata.get("importance", 0.5),
                            "similarity": round(1.0 - distance, 3),
                        }
                    )
            items.sort(key=lambda item: -item["similarity"])
            return items
        except Exception as exc:
            log_exception(logger, "semantic result formatting", exc)
            return []
