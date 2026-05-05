"""
Module: engine.py
Purpose: Generates falsifiable predictions from episodic, semantic, trait, and health context.
Owned by: ANKVERSE Core
Dependencies: json, logging, time, core.config, core.llm, core.utils, memory.schema
Thread safety: Partially; uses shared memory stores that provide their own operation-level safety.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Optional

from core.config import CONFIG
from core.llm import LLM_INSTANCE
from core.utils import log_exception, truncate
from memory.schema import Prediction

logger = logging.getLogger(__name__)


PREDICTION_PROMPT = """You are analyzing the life patterns of a specific individual.
Based on the memory context below, generate {n} concrete, falsifiable predictions
about what this person will likely do, decide, or experience.

For each prediction return JSON in this exact format (array):
[
  {{
    "content": "clear, specific prediction",
    "horizon_days": <1, 7, or 30>,
    "confidence": <0.0-1.0>,
    "basis": "which patterns/memories led to this prediction"
  }},
  ...
]

MEMORY CONTEXT:
{context}

BEHAVIORAL TRAITS:
{traits}

RECENT INTERACTIONS SUMMARY:
{recent}

Generate predictions now. Return ONLY the JSON array, no other text.
"""

INSIGHT_PROMPT = """Based on this person's memory and patterns, identify the single most
important insight they are currently missing about themselves or their situation.
Be specific, direct, and honest. No hedging.

CONTEXT:
{context}

Respond in 2-4 sentences. Be direct. Name the pattern clearly.
"""


class PredictionEngine:
    """Prediction generation and outcome tracking.

    Created by Brain and used for the process lifetime. It must not resolve
    predictions without evaluator/user input or write non-prediction memory.
    """

    def __init__(self, episodic_mem, semantic_mem):
        self._ep = episodic_mem
        self._sem = semantic_mem

    def _build_context(self) -> tuple[str, str, str]:
        recent_eps = self._ep.recent(20)
        context_lines = []
        for ep in recent_eps[-10:]:
            ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(ep.timestamp))
            context_lines.append(f"[{ts}] ({ep.source}) {truncate(ep.content, 200)}")
        health_eps = self._ep.recent(1, source="health")
        if health_eps:
            sleep_hours = health_eps[-1].metadata.get("sleep_hours")
            if sleep_hours is not None:
                context_lines.append(f"Last night sleep: {sleep_hours:.1f}h")
        context = "\n".join(context_lines) or "No recent observations yet."

        traits = self._ep.all_traits()
        traits_str = "\n".join(
            f"• {t.name} ({t.confidence:.0%} confident): {t.description}"
            for t in traits
        ) or "No stable traits identified yet."

        recent_ints = self._ep.recent_interactions(10)
        recent_str = "\n".join(
            f"[{i['role']}] {truncate(i['content'], 120)}" for i in recent_ints
        ) or "No interactions yet."

        return context, traits_str, recent_str

    # ── prediction generation ────────────────────────────────────────────────

    def generate(self, n: int = 3) -> list[Prediction]:
        context, traits_str, recent_str = self._build_context()
        prompt = PREDICTION_PROMPT.format(
            n=n, context=context, traits=traits_str, recent=recent_str
        )
        try:
            raw = LLM_INSTANCE.complete(prompt, temperature=0.4)
            start = raw.find("[")
            end = raw.rfind("]") + 1
            if start == -1 or end == 0:
                return []
            items = json.loads(raw[start:end])
        except (json.JSONDecodeError, ValueError) as exc:
            log_exception(logger, "prediction generation parse", exc)
            return []

        predictions = []
        for item in items[:n]:
            p = Prediction(
                id=None,
                created_at=time.time(),
                horizon_days=item.get("horizon_days", 7),
                content=item.get("content", ""),
                confidence=float(item.get("confidence", 0.5)),
                outcome=None,
                accurate=None,
                basis=item.get("basis", ""),
            )
            pid = self._ep.store_prediction(p)
            p.id = pid
            predictions.append(p)

        return predictions

    # ── proactive insight ────────────────────────────────────────────────────

    def get_urgent_insight(self) -> Optional[str]:
        """Surface the most important thing the user is missing right now."""
        context, traits_str, _ = self._build_context()
        if not context.strip() or context == "No recent observations yet.":
            return None
        try:
            return LLM_INSTANCE.complete(
                INSIGHT_PROMPT.format(context=context + "\n\nTRAITS:\n" + traits_str),
                temperature=0.6,
            )
        except Exception as exc:
            log_exception(logger, "urgent insight", exc)
            return None

    # ── accuracy tracking ────────────────────────────────────────────────────

    def mark_outcome(self, prediction_id: int, outcome: str, accurate: bool):
        self._ep.resolve_prediction(prediction_id, outcome, accurate)

    def accuracy_score(self) -> Optional[float]:
        return self._ep.prediction_accuracy()

    def active(self) -> list[Prediction]:
        return self._ep.active_predictions()
