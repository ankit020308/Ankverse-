"""
Module: meta.py
Purpose: Evaluates ANKVERSE behavior and safely applies prompt/config improvements.
Owned by: ANKVERSE Core
Dependencies: logging, time, core.config, core.llm, core.utils, self_improvement.versioning
Thread safety: No; intended to run from the daemon scheduler or chat thread one cycle at a time.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from core.config import CONFIG
from core.llm import LLM_INSTANCE
from core.utils import log_exception, truncate
from self_improvement.versioning import VersionManager


logger = logging.getLogger(__name__)

INTERACTION_CONTEXT_LIMIT = 150
INTERACTION_CONTEXT_COUNT = 50
ACTIVE_PREDICTION_LIMIT = 10
SECONDS_PER_HOUR = 3600

META_EVAL_PROMPT = """You are performing a deep self-evaluation of your own cognitive performance.
You are ANKVERSE — a personal AI life mentor.

Your task: review the data below and propose concrete improvements to your own system.

=== PERFORMANCE METRICS ===
Prediction accuracy: {acc}
Total interactions: {n_interactions}
Interactions since last eval: {n_since}

=== RECENT INTERACTIONS (last {window} exchanges) ===
{interactions}

=== CURRENT SYSTEM PROMPT ===
{system_prompt}

=== CURRENT BEHAVIORAL TRAITS YOU'VE IDENTIFIED ===
{traits}

=== ACTIVE PREDICTIONS ===
{predictions}

=== YOUR TASK ===
Analyze your performance. Identify:
1. Where are your predictions weakest? What patterns are you missing?
2. Is your system prompt causing you to miss anything important?
3. Are your memory retrieval settings optimal?
4. What behavioral patterns in this user are you not yet modeling well?

Then propose improvements. Return ONLY valid JSON:
{{
  "analysis": "2-3 sentence honest critique of your current performance",
  "system_prompt_update": "full revised system prompt, or null if no change needed",
  "parameter_updates": {{
    "temperature": <float or null>,
    "memory_top_k": <int or null>,
    "semantic_threshold": <float or null>
  }},
  "new_traits_to_track": [
    {{"name": "trait name", "description": "description", "confidence": 0.0-1.0}},
    ...
  ],
  "improvement_notes": "what changed and why",
  "predicted_improvement": "what specific metric should improve next cycle"
}}
"""


class MetaCognition:
    """Self-improvement coordinator for prompt and parameter tuning.

    Created by Brain and used for the process lifetime. It may be triggered
    by chat maintenance or Scheduler. It must not execute arbitrary code or
    mutate source files; it only updates config, traits, and version snapshots.
    """

    def __init__(self, episodic_mem, semantic_mem, evaluator=None):
        """Initialize self-improvement dependencies.

        Args:
            episodic_mem: EpisodicMemory instance.
            semantic_mem: SemanticMemory instance.
            evaluator: Optional PredictionEvaluator instance.

        Returns:
            None: Evaluator is ready.

        Raises:
            None.
        """
        self._ep = episodic_mem
        self._sem = semantic_mem
        self._evaluator = evaluator
        self._versioner = VersionManager()
        self._last_eval_ts = 0.0
        self._last_eval_n = 0

    def should_run(self) -> bool:
        """Decide whether automatic self-improvement should run.

        Args:
            None.

        Returns:
            bool: True when interaction or wall-clock triggers are met.

        Raises:
            None: Memory failures are logged and return False.
        """
        try:
            interaction_count = self._ep.interaction_count()
            trigger_n = CONFIG.self_improvement.eval_trigger_interactions
            trigger_hours = CONFIG.self_improvement.eval_trigger_hours
            since_last_n = interaction_count - self._last_eval_n
            since_last_hours = (time.time() - self._last_eval_ts) / SECONDS_PER_HOUR
            return (
                (since_last_n >= trigger_n and interaction_count > 0)
                or (since_last_hours >= trigger_hours and self._last_eval_ts > 0 and interaction_count > 0)
            )
        except Exception as exc:
            log_exception(logger, "self-improvement trigger check", exc)
            return False

    def evaluate_and_improve(self) -> Optional[dict]:
        """Run one self-improvement cycle.

        Args:
            None.

        Returns:
            dict | None: Cycle result, or None when no valid LLM result exists.

        Raises:
            None: All failures are logged and returned as error dictionaries when useful.
        """
        try:
            interaction_count = self._ep.interaction_count()
            accuracy = self._ep.prediction_accuracy()
            prompt = self._build_prompt(interaction_count, accuracy)
            result = LLM_INSTANCE.complete_json(prompt, temperature=0.3)
            if not result:
                return {"error": "self-improvement produced no JSON result"}
            version_id = self._versioner.snapshot(reason=result.get("improvement_notes", "auto-eval"))
            params = self._apply_result(result)
            self._store_traits(result)
            self._ep.record_score(accuracy, notes=result.get("analysis", ""))
            self._last_eval_ts = time.time()
            self._last_eval_n = interaction_count
            return {
                "version_snapshot": version_id,
                "analysis": result.get("analysis"),
                "changes_applied": bool(result.get("system_prompt_update") or params),
                "improvement_notes": result.get("improvement_notes"),
            }
        except Exception as exc:
            log_exception(logger, "self-improvement cycle", exc)
            return {"error": str(exc)}

    def _build_prompt(self, interaction_count: int, accuracy: Optional[float]) -> str:
        interactions = self._ep.recent_interactions(CONFIG.self_improvement.eval_window)
        traits = self._ep.all_traits()
        active_predictions = self._ep.active_predictions()
        accuracy_text = self._accuracy_text(accuracy)
        interactions_text = "\n".join(
            f"[{item['role']}] {truncate(item['content'], INTERACTION_CONTEXT_LIMIT)}"
            for item in interactions[-INTERACTION_CONTEXT_COUNT:]
        ) or "None yet."
        traits_text = "\n".join(f"• {trait.name}: {trait.description}" for trait in traits) or "None identified yet."
        predictions_text = "\n".join(
            f"• (h={prediction.horizon_days}d, conf={prediction.confidence:.0%}) {prediction.content}"
            for prediction in active_predictions[:ACTIVE_PREDICTION_LIMIT]
        ) or "None active."
        return META_EVAL_PROMPT.format(
            acc=accuracy_text,
            n_interactions=interaction_count,
            n_since=interaction_count - self._last_eval_n,
            window=CONFIG.self_improvement.eval_window,
            interactions=interactions_text,
            system_prompt=CONFIG.system_prompt,
            traits=traits_text,
            predictions=predictions_text,
        )

    def _accuracy_text(self, accuracy: Optional[float]) -> str:
        if self._evaluator is None:
            return f"{accuracy:.1%}" if accuracy is not None else "not yet measured"
        try:
            report = self._evaluator.report()
            accuracy_text = report["summary"]
            if report.get("by_horizon"):
                accuracy_text += " | by horizon: " + ", ".join(
                    f"{horizon}d={value:.0%}" for horizon, value in report["by_horizon"].items()
                )
            if report.get("trend_label"):
                accuracy_text += f" | trend: {report['trend_label']}"
            return accuracy_text
        except Exception as exc:
            log_exception(logger, "self-improvement accuracy report", exc)
            return f"{accuracy:.1%}" if accuracy is not None else "not yet measured"

    # ── parameter schema ─────────────────────────────────────────────────────
    # Each entry: (type, min_value, max_value).  None means no bound.
    _PARAM_SCHEMA: dict = {
        "temperature":        (float, 0.0,  2.0),
        "memory_top_k":       (int,   1,    200),
        "semantic_threshold": (float, 0.0,  1.0),
    }

    def _validate_params(self, params: dict) -> tuple[dict, list[str]]:
        """Validate LLM-proposed parameter updates against the schema.

        Returns a (clean_params, errors) tuple.  Only clean_params should be
        applied; errors are logged and reported back to the next eval cycle.
        """
        clean: dict = {}
        errors: list[str] = []
        for key, value in (params or {}).items():
            if value is None:
                continue
            if key not in self._PARAM_SCHEMA:
                errors.append(f"unknown param '{key}' — skipped")
                continue
            expected_type, lo, hi = self._PARAM_SCHEMA[key]
            try:
                cast = expected_type(value)
            except (TypeError, ValueError):
                errors.append(f"param '{key}' could not be cast to {expected_type.__name__} (got {value!r}) — skipped")
                continue
            if lo is not None and cast < lo:
                errors.append(f"param '{key}'={cast} below minimum {lo} — skipped")
                continue
            if hi is not None and cast > hi:
                errors.append(f"param '{key}'={cast} above maximum {hi} — skipped")
                continue
            clean[key] = cast
        return clean, errors

    def _apply_result(self, result: dict) -> dict:
        if result.get("system_prompt_update"):
            # Guard: system prompt must be a non-empty string
            new_sp = result["system_prompt_update"]
            if isinstance(new_sp, str) and len(new_sp.strip()) > 50:
                CONFIG.system_prompt = new_sp
            else:
                logger.warning("self-improvement: proposed system_prompt too short or invalid — skipped")

        raw_params = result.get("parameter_updates", {}) or {}
        clean_params, errors = self._validate_params(raw_params)

        if errors:
            # Store errors so the next eval cycle can see them in interaction context
            logger.warning("self-improvement param validation errors: %s", "; ".join(errors))
            result.setdefault("_validation_errors", errors)

        try:
            if clean_params.get("temperature") is not None:
                CONFIG.llm.temperature = clean_params["temperature"]
            if clean_params.get("memory_top_k") is not None:
                CONFIG.llm.memory_top_k = clean_params["memory_top_k"]
            if clean_params.get("semantic_threshold") is not None:
                CONFIG.memory.semantic_threshold = clean_params["semantic_threshold"]
            CONFIG.save()
        except Exception as exc:
            log_exception(logger, "self-improvement config update", exc)
        return clean_params

    def _store_traits(self, result: dict) -> None:
        for trait in result.get("new_traits_to_track", []) or []:
            if not isinstance(trait, dict):
                continue
            name = str(trait.get("name", "")).strip()
            description = str(trait.get("description", "")).strip()
            if not name or not description:
                continue
            try:
                self._ep.upsert_trait(name, description, float(trait.get("confidence", 0.5)))
            except Exception as exc:
                log_exception(logger, "self-improvement trait store", exc)
