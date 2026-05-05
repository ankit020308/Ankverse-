"""
Module: synthesis.py
Purpose: Cross-source episode synthesizer.

After every observation batch the CrossSourceAnalyzer correlates episodes from
different sources that arrived within a short time window and asks the LLM to
produce a richer, unified interpretation — one that no individual source can see.

Example synthesis:
  camera:   "slouching, looks frustrated"
  screen:   "staring at a stack trace"
  activity: "4th context switch in 10 minutes"
  time:     2:18 AM
  → synthesis: "Debugging spiral at 2am — mounting frustration, no forward momentum"

Synthesised episodes are stored with source='cross_synthesis' at elevated
importance so they surface prominently in chat context and autonomous triggers.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from core.config import CONFIG
from core.llm import LLM_INSTANCE
from core.utils import log_exception, truncate
from memory.schema import Episode

logger = logging.getLogger(__name__)

# Sources to correlate together.  At least MIN_SOURCES must be present in the
# window for a synthesis to be attempted.
CORRELATED_SOURCES = {"camera", "screen", "activity", "git", "audio"}
MIN_SOURCES        = 2          # need at least this many distinct sources
WINDOW_SECONDS     = 180        # episodes within 3 minutes count as "same moment"

SYNTHESIS_PROMPT = """You are correlating observations from multiple simultaneous sources
about one person to form a richer, unified understanding of what's actually happening.

OBSERVATIONS (all within the last {window_min} minutes):
{observations}

Current time: {time_str}

Write ONE synthesis sentence that captures what is REALLY going on — the pattern
that only becomes visible when you see all sources together.
Be specific.  Name apps, files, emotional states.  No hedging.  Max 2 sentences.
"""


class CrossSourceAnalyzer:
    """Correlates multi-source episodes and stores synthesis episodes.

    One instance lives inside the Daemon.  Call analyze(recent_episodes, brain)
    after each batch drain to produce synthesis episodes when enough correlated
    signals are present.
    """

    def __init__(self):
        # Track which (timestamp_bucket, frozenset_of_sources) combos we've already
        # synthesized so we don't re-run for the same cluster.
        self._seen_clusters: set[tuple] = set()

    def analyze(self, recent_episodes: list, brain) -> int:
        """Attempt synthesis over recent episodes.

        Args:
            recent_episodes: The last N episodes drained from the pipeline.
            brain: Brain instance used to ingest the resulting synthesis episode.

        Returns:
            int: Number of synthesis episodes created.
        """
        if not recent_episodes:
            return 0
        try:
            clusters = self._cluster(recent_episodes)
            created = 0
            for cluster in clusters:
                sources = frozenset(ep.source for ep in cluster)
                if len(sources) < MIN_SOURCES:
                    continue
                # Use the latest timestamp in the cluster as the bucket key
                bucket = int(max(ep.timestamp for ep in cluster) / WINDOW_SECONDS)
                key = (bucket, sources)
                if key in self._seen_clusters:
                    continue
                self._seen_clusters.add(key)
                syn = self._synthesize(cluster)
                if syn:
                    brain.ingest(syn)
                    created += 1
            return created
        except Exception as exc:
            log_exception(logger, "cross-source analyze", exc)
            return 0

    # ── internal ──────────────────────────────────────────────────────────────

    def _cluster(self, episodes: list) -> list[list]:
        """Group episodes that fall within WINDOW_SECONDS of each other."""
        if not episodes:
            return []
        sorted_eps = sorted(episodes, key=lambda e: e.timestamp)
        clusters: list[list] = []
        current: list = [sorted_eps[0]]
        for ep in sorted_eps[1:]:
            if ep.timestamp - current[0].timestamp <= WINDOW_SECONDS:
                current.append(ep)
            else:
                clusters.append(current)
                current = [ep]
        clusters.append(current)
        return clusters

    def _synthesize(self, cluster: list) -> Optional[Episode]:
        """Ask LLM to produce a unified synthesis of the cluster."""
        try:
            obs_lines = []
            for ep in cluster:
                if ep.source not in CORRELATED_SOURCES:
                    continue
                text = truncate(ep.summary or ep.content, 200)
                obs_lines.append(f"[{ep.source}] {text}")
            if len(obs_lines) < MIN_SOURCES:
                return None

            window_min = round(WINDOW_SECONDS / 60, 1)
            time_str = time.strftime("%H:%M", time.localtime(cluster[-1].timestamp))
            prompt = SYNTHESIS_PROMPT.format(
                window_min=window_min,
                observations="\n".join(obs_lines),
                time_str=time_str,
            )
            synthesis_text = LLM_INSTANCE.complete(prompt, temperature=0.4)
            if not synthesis_text or len(synthesis_text.strip()) < 10:
                return None

            tags = sorted({ep.source for ep in cluster if ep.source in CORRELATED_SOURCES})

            return Episode(
                id=None,
                timestamp=cluster[-1].timestamp,
                source="cross_synthesis",
                content=synthesis_text.strip(),
                summary=synthesis_text.strip(),
                tags=tags,
                # High importance: these are richer signals than any single source
                importance=0.85,
                metadata={
                    "sources": tags,
                    "cluster_size": len(cluster),
                    "window_seconds": WINDOW_SECONDS,
                },
            )
        except Exception as exc:
            log_exception(logger, "cross-source synthesize", exc)
            return None
