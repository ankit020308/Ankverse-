"""
Module: resolver.py
Purpose: LLM-powered prediction auto-resolution.  After each observation batch
         the resolver checks open predictions against recent episodic memory and
         decides whether each one came true (yes / no / uncertain).

Predictions marked 'uncertain' at or after their expiry horizon are auto-marked
inaccurate by the existing evaluator.auto_resolve_stale() path — so we only need
to handle definitive yes/no decisions here.

Manual /resolve always takes precedence and is never overridden.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from core.config import CONFIG
from core.llm import LLM_INSTANCE
from core.utils import log_exception, truncate
from memory.schema import Prediction

logger = logging.getLogger(__name__)

# Only check predictions that were created at least this many hours ago
# so they have time to gather supporting observations.
MIN_AGE_HOURS = 2

RESOLVER_PROMPT = """You are verifying whether a prediction about someone's behaviour came true.

PREDICTION: {content}
MADE: {made_ago} hours ago  |  HORIZON: {horizon_days} days  |  CONFIDENCE: {confidence:.0%}

RECENT OBSERVATIONS (newest first):
{observations}

Based ONLY on the observations above, decide:
- "yes"       — there is clear evidence the prediction came true
- "no"        — there is clear evidence it did NOT come true
- "uncertain" — not enough evidence either way yet

Return ONLY valid JSON:
{{"verdict": "yes"|"no"|"uncertain", "reasoning": "one sentence citing specific observation"}}
"""


class PredictionResolver:
    """Checks open predictions against episodic memory after every observation batch.

    Created by the Daemon and called from the daemon loop.  It never resolves
    predictions that were already resolved manually.
    """

    def __init__(self, episodic_mem, prediction_engine=None):
        self._ep = episodic_mem
        self._engine = prediction_engine
        # Track which predictions we attempted this session to avoid spam
        self._attempted: set[int] = set()

    def run_cycle(self, recent_episodes_override: Optional[list] = None) -> int:
        """Check all open predictions and resolve definitive ones.

        Args:
            recent_episodes_override: If provided, use this episode list instead
                of fetching from DB (useful for testing).

        Returns:
            int: Number of predictions resolved in this cycle.
        """
        try:
            active = self._ep.active_predictions()
            if not active:
                return 0

            # Fetch the last 20 episodes as observation context
            recent = recent_episodes_override or self._ep.recent(20)
            if not recent:
                return 0

            obs_lines = []
            for ep in reversed(recent):  # newest first
                ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(ep.timestamp))
                text = truncate(ep.summary or ep.content, 180)
                obs_lines.append(f"[{ts}] ({ep.source}) {text}")
            observations = "\n".join(obs_lines) or "No observations yet."

            resolved = 0
            for prediction in active:
                if prediction.id in self._attempted:
                    continue
                if not self._old_enough(prediction):
                    continue
                verdict = self._check_prediction(prediction, observations)
                if verdict in ("yes", "no"):
                    accurate = verdict == "yes"
                    self._ep.resolve_prediction(
                        prediction.id,
                        outcome=f"auto-resolved: {verdict}",
                        accurate=accurate,
                    )
                    logger.info(
                        "Auto-resolved prediction %s as %s: %s",
                        prediction.id, verdict, truncate(prediction.content, 80)
                    )
                    resolved += 1
                # Mark attempted regardless of verdict to avoid re-checking uncertain ones every cycle
                self._attempted.add(prediction.id)

            return resolved
        except Exception as exc:
            log_exception(logger, "prediction resolver cycle", exc)
            return 0

    def _old_enough(self, prediction: Prediction) -> bool:
        age_hours = (time.time() - prediction.created_at) / 3600
        return age_hours >= MIN_AGE_HOURS

    def _check_prediction(self, prediction: Prediction, observations: str) -> str:
        """Ask the LLM whether this prediction came true.  Returns 'yes', 'no', or 'uncertain'."""
        try:
            made_ago = round((time.time() - prediction.created_at) / 3600, 1)
            prompt = RESOLVER_PROMPT.format(
                content=prediction.content,
                made_ago=made_ago,
                horizon_days=prediction.horizon_days,
                confidence=prediction.confidence,
                observations=observations,
            )
            result = LLM_INSTANCE.complete_json(prompt, temperature=0.1)
            if not result:
                return "uncertain"
            verdict = str(result.get("verdict", "uncertain")).lower().strip()
            if verdict not in ("yes", "no", "uncertain"):
                return "uncertain"
            return verdict
        except Exception as exc:
            log_exception(logger, f"check prediction {prediction.id}", exc)
            return "uncertain"
