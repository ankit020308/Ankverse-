"""
Module: brain.py
Purpose: Coordinates memory, prediction, ingestion intake, and chat context.
Owned by: ANKVERSE Core
Dependencies: json, logging, time, core.llm, memory, prediction, self_improvement
Thread safety: Partially; ingestion may call ingest from daemon threads while chat runs on main thread.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Generator, Optional

from core.config import CONFIG
from core.llm import LLMError, LLM_INSTANCE
from core.utils import format_timestamp, log_exception, truncate
from memory.episodic import EpisodicMemory
from memory.schema import Episode
from memory.semantic import SemanticMemory
from memory.working import WorkingMemory
from prediction.engine import PredictionEngine
from prediction.evaluator import PredictionEvaluator
from self_improvement.meta import MetaCognition


logger = logging.getLogger(__name__)

IMPORTANCE_TEXT_LIMIT = 400
SEMANTIC_CONTEXT_LIMIT = 200
RECENT_EPISODE_LIMIT = 8
RECENT_TRAIT_LIMIT = 8
TRAIT_EXTRACTION_EPISODE_LIMIT = 40
TRAIT_EXTRACTION_TEXT_LIMIT = 150
DEFAULT_IMPORTANCE = 0.5
SHORT_TEXT_IMPORTANCE = 0.3
CAMERA_SOURCE = "camera"
HEALTH_SOURCE = "health"
ACTIVITY_SOURCE = "activity"

IMPORTANCE_PROMPT = """Rate the importance of this observation for understanding this person (0.0-1.0).
Consider: does it reveal a behavioral pattern, decision, emotion, goal, or relationship?
Return ONLY a float like: 0.7

Observation: {text}"""

TRAIT_EXTRACTION_PROMPT = """You are analyzing observations of one person's behavior, work, and emotions.
Based on the observations below, identify 2-4 stable behavioral traits or patterns about this person.
Only state traits that have clear evidence across multiple observations.

Return ONLY a JSON array:
[
  {{"name": "short trait name", "description": "1 sentence description with evidence", "confidence": 0.0-1.0}},
  ...
]

OBSERVATIONS:
{observations}

Return ONLY the JSON array."""

CONTEXT_INJECTION = """
=== RIGHT NOW ===
{live_state}

=== MEMORY CONTEXT ===
{semantic_memories}

=== RECENT LIFE EVENTS ===
{recent_episodes}

=== WHO YOU'RE TALKING TO ===
Behavioral traits: {traits}
Prediction accuracy: {acc}
======================
"""


class Brain:
    """Central coordinator for all ANKVERSE cognition.

    Created once during process startup and destroyed when the process exits.
    It owns memory handles, prediction engines, and self-improvement state.
    It must not perform long-running ingestion work directly; ingestion belongs
    to daemon-managed source threads.
    """

    def __init__(self):
        """Initialize memory, prediction, and self-improvement components.

        Args:
            None.

        Returns:
            None: The instance is ready for chat and ingestion.

        Raises:
            Exception: Component constructors may raise during unrecoverable boot failures.
        """
        self.episodic = EpisodicMemory()
        self.semantic = SemanticMemory()
        self.working = WorkingMemory()
        self.prediction = PredictionEngine(self.episodic, self.semantic)
        self.evaluator = PredictionEvaluator()
        self.meta = MetaCognition(self.episodic, self.semantic, self.evaluator)
        self._last_prediction_ts: float = 0.0
        self._prediction_interval: float = 3600.0
        self._last_trait_extraction_count: int = 0
        self._trait_extraction_interval: int = 20
        self._last_stale_check_ts: float = 0.0
        self._stale_check_interval: float = 3600.0

    def ingest(self, episode: Episode) -> None:
        """Store one observed episode in episodic and semantic memory.

        Args:
            episode: Normalized observation from an ingestion source.

        Returns:
            None: The episode is stored when possible; failures are logged.

        Raises:
            None: Storage failures are caught so the daemon can continue.
        """
        try:
            text = episode.summary or episode.content
            if episode.source != CAMERA_SOURCE:
                episode.importance = self._score_importance(text)
            episode_id = self.episodic.store(episode)
            self.semantic.store(
                text=text,
                source=episode.source,
                timestamp=episode.timestamp,
                tags=episode.tags,
                importance=episode.importance,
                episode_id=episode_id,
            )
            self._maybe_extract_traits()
        except Exception as exc:
            log_exception(logger, "brain ingest", exc)

    def chat(self, user_input: str) -> Generator[str, None, None]:
        """Stream an assistant response grounded in memory context.

        Args:
            user_input: User message text.

        Returns:
            Generator[str, None, None]: Token stream from the local LLM.

        Raises:
            None: LLM and memory failures are converted into safe response text.
        """
        start_ts = time.time()
        response_parts: list[str] = []
        try:
            context = self._build_context(user_input)
            self.working.set_context("memory_context", context)
            enriched_system = CONFIG.system_prompt + "\n\n" + context
            messages = [{"role": "system", "content": enriched_system}]

            for turn in list(self.working._turns):
                if turn.role in ("user", "assistant"):
                    messages.append({"role": turn.role, "content": turn.content})

            messages.append({"role": "user", "content": user_input})
            self.working.push("user", user_input)
            self.episodic.log_interaction("user", user_input)

            try:
                for token in LLM_INSTANCE.chat_stream(messages):
                    response_parts.append(token)
                    yield token
            except LLMError as exc:
                log_exception(logger, "chat stream", exc)
                error_msg = "\n[ANKVERSE error: local model unavailable]"
                response_parts.append(error_msg)
                yield error_msg
        except Exception as exc:
            log_exception(logger, "chat setup", exc)
            error_msg = "\n[ANKVERSE error: context assembly failed]"
            response_parts.append(error_msg)
            yield error_msg
        finally:
            response = "".join(response_parts)
            latency_ms = int((time.time() - start_ts) * 1000)
            try:
                self.working.push("assistant", response)
                self.episodic.log_interaction("assistant", response, latency_ms=latency_ms)
                self.semantic.store(
                    text=f"User asked: {user_input}\nAssistant responded: {truncate(response, 300)}",
                    source="conversation",
                    importance=0.6,
                )
            except Exception as exc:
                log_exception(logger, "chat memory persistence", exc)
            self._safe_periodic_triggers()

    def chat_sync(self, user_input: str) -> str:
        """Return a full assistant response without streaming.

        Args:
            user_input: User message text.

        Returns:
            str: Complete assistant response text.

        Raises:
            None: Failures are represented in the returned text.
        """
        return "".join(self.chat(user_input))

    def recent_camera_state(self) -> Optional[str]:
        """Return a compact summary of recent camera observations.

        Args:
            None.

        Returns:
            str | None: Recent state summary, or None when no camera data exists.

        Raises:
            None: Memory failures are logged and treated as no data.
        """
        try:
            episodes = self.episodic.recent(5, source=CAMERA_SOURCE)
            if not episodes:
                return None
            states = []
            for episode in episodes:
                meta = episode.metadata
                state = meta.get("emotional_state", "unknown")
                attention = meta.get("attention", "unknown")
                timestamp = time.strftime("%H:%M", time.localtime(episode.timestamp))
                states.append(f"[{timestamp}] {state}/{attention}")
            return "Recent camera states: " + ", ".join(states)
        except Exception as exc:
            log_exception(logger, "recent camera state", exc)
            return None

    def status(self) -> dict:
        """Return current system counts and health signals.

        Args:
            None.

        Returns:
            dict: Status fields for CLI and dashboard callers.

        Raises:
            None: Individual failures are logged and replaced with safe defaults.
        """
        try:
            accuracy = self.episodic.prediction_accuracy()
            return {
                "episodes": self.episodic.count(),
                "semantic_memories": self.semantic.count(),
                "interactions": self.episodic.interaction_count(),
                "traits": len(self.episodic.all_traits()),
                "active_predictions": len(self.episodic.active_predictions()),
                "prediction_accuracy": f"{accuracy:.1%}" if accuracy is not None else "N/A",
                "model": CONFIG.llm.model,
                "camera_state": self.recent_camera_state() or "no data",
            }
        except Exception as exc:
            log_exception(logger, "brain status", exc)
            return {
                "episodes": 0,
                "semantic_memories": 0,
                "interactions": 0,
                "traits": 0,
                "active_predictions": 0,
                "prediction_accuracy": "N/A",
                "model": CONFIG.llm.model,
                "camera_state": "unavailable",
            }

    def trigger_self_improvement(self) -> dict | None:
        """Run one self-improvement cycle on demand.

        Args:
            None.

        Returns:
            dict | None: Improvement result, or None when no result is available.

        Raises:
            None: Failures are logged and return None.
        """
        try:
            result = self.meta.evaluate_and_improve()
            if result:
                LLM_INSTANCE.reload_model()
            return result
        except Exception as exc:
            log_exception(logger, "manual self-improvement", exc)
            return None

    def generate_predictions(self, n: int = 3) -> list:
        """Generate near-future predictions on demand.

        Args:
            n: Number of predictions requested.

        Returns:
            list: Prediction objects returned by the prediction engine.

        Raises:
            None: Failures are logged and return an empty list.
        """
        try:
            predictions = self.prediction.generate(n=n)
            self._last_prediction_ts = time.time()
            return predictions or []
        except Exception as exc:
            log_exception(logger, "manual prediction generation", exc)
            return []

    def _score_importance(self, text: str) -> float:
        """Score observation importance using the local LLM.

        Args:
            text: Observation text.

        Returns:
            float: Importance score between 0.0 and 1.0.

        Raises:
            None: LLM failures return a default score.
        """
        if len(text) < 30:
            return SHORT_TEXT_IMPORTANCE
        try:
            raw = LLM_INSTANCE.complete(
                IMPORTANCE_PROMPT.format(text=truncate(text, IMPORTANCE_TEXT_LIMIT)),
                temperature=0.1,
            )
            value = float(raw.strip().split()[0])
            return max(0.0, min(1.0, value))
        except Exception as exc:
            log_exception(logger, "importance scoring", exc)
            return DEFAULT_IMPORTANCE

    def _build_context(self, query: str) -> str:
        """Assemble memory context for a chat or reasoning prompt.

        Args:
            query: User query for semantic recall.

        Returns:
            str: Context block injected into LLM prompts.

        Raises:
            None: Memory failures are logged and represented as empty context.
        """
        try:
            semantic_memories = self._semantic_context(query)
            recent_episodes = self._recent_episode_context()
            traits = self._trait_context()
            accuracy = self.episodic.prediction_accuracy()
            accuracy_text = f"{accuracy:.1%}" if accuracy is not None else "not yet measured"
            return CONTEXT_INJECTION.format(
                live_state=self._live_state_block() or "no live observations yet",
                semantic_memories=semantic_memories,
                recent_episodes=recent_episodes,
                traits=traits,
                acc=accuracy_text,
            )
        except Exception as exc:
            log_exception(logger, "context assembly", exc)
            return CONTEXT_INJECTION.format(
                live_state="context unavailable",
                semantic_memories="No relevant memories yet.",
                recent_episodes="No recent events.",
                traits="none identified yet",
                acc="not yet measured",
            )

    def _semantic_context(self, query: str) -> str:
        """Format semantic recall hits.

        Args:
            query: Semantic search query.

        Returns:
            str: Context lines or an empty-memory message.

        Raises:
            None: Recall failures are logged and return an empty-memory message.
        """
        try:
            hits = self.semantic.recall(query, n=CONFIG.llm.memory_top_k, min_importance=0.3)
            lines = []
            for hit in hits:
                timestamp = time.strftime("%Y-%m-%d", time.localtime(hit["timestamp"]))
                lines.append(
                    f"[{timestamp}] ({hit['source']}, sim={hit['similarity']}) "
                    f"{truncate(hit['text'], SEMANTIC_CONTEXT_LIMIT)}"
                )
            return "\n".join(lines) or "No relevant memories yet."
        except Exception as exc:
            log_exception(logger, "semantic context", exc)
            return "No relevant memories yet."

    def _recent_episode_context(self) -> str:
        """Format recent episodic memory for prompt injection.

        Args:
            None.

        Returns:
            str: Recent episode lines or an empty-memory message.

        Raises:
            None: Memory failures are logged and return an empty-memory message.
        """
        try:
            lines = []
            for episode in self.episodic.recent(RECENT_EPISODE_LIMIT):
                timestamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(episode.timestamp))
                lines.append(
                    f"[{timestamp}] ({episode.source}) "
                    f"{truncate(episode.summary or episode.content, SEMANTIC_CONTEXT_LIMIT)}"
                )
            return "\n".join(lines) or "No recent events."
        except Exception as exc:
            log_exception(logger, "recent episode context", exc)
            return "No recent events."

    def _trait_context(self) -> str:
        """Format inferred traits for prompt injection.

        Args:
            None.

        Returns:
            str: Trait summary or a no-traits message.

        Raises:
            None: Memory failures are logged and return a no-traits message.
        """
        try:
            traits = self.episodic.all_traits()
            return ", ".join(
                f"{trait.name} ({trait.confidence:.0%})" for trait in traits[:RECENT_TRAIT_LIMIT]
            ) or "none identified yet"
        except Exception as exc:
            log_exception(logger, "trait context", exc)
            return "none identified yet"

    def _safe_periodic_triggers(self) -> None:
        """Run periodic maintenance safely after chat turns.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: All trigger failures are logged and swallowed.
        """
        try:
            self._maybe_predict()
            self._maybe_improve()
            self._maybe_resolve_stale()
        except Exception as exc:
            log_exception(logger, "periodic triggers", exc)
            time.sleep(5)

    def _maybe_predict(self) -> None:
        """Generate predictions when the configured interval has elapsed.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: Prediction failures are logged and swallowed.
        """
        try:
            if time.time() - self._last_prediction_ts > self._prediction_interval:
                self.generate_predictions(n=3)
        except Exception as exc:
            log_exception(logger, "periodic prediction", exc)
            time.sleep(5)

    def _maybe_improve(self) -> None:
        """Run self-improvement when configured triggers are met.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: Self-improvement failures are logged and swallowed.
        """
        try:
            if self.meta.should_run():
                result = self.trigger_self_improvement()
                if result:
                    logger.info("Self-improvement cycle complete: %s", result.get("version_snapshot"))
        except Exception as exc:
            log_exception(logger, "periodic self-improvement", exc)
            time.sleep(5)

    def _maybe_resolve_stale(self) -> None:
        """Resolve stale predictions when the configured interval has elapsed.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: Evaluation failures are logged and swallowed.
        """
        try:
            if time.time() - self._last_stale_check_ts > self._stale_check_interval:
                resolved = self.evaluator.auto_resolve_stale(self.episodic)
                if resolved:
                    logger.info("Auto-resolved %s stale predictions", resolved)
                self._last_stale_check_ts = time.time()
        except Exception as exc:
            log_exception(logger, "stale prediction resolution", exc)
            time.sleep(5)

    def _maybe_extract_traits(self) -> None:
        """Extract behavioral traits when enough new episodes exist.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: Trait extraction failures are logged and swallowed.
        """
        try:
            current_count = self.episodic.count()
            since_last = current_count - self._last_trait_extraction_count
            if since_last >= self._trait_extraction_interval and current_count >= self._trait_extraction_interval:
                self._extract_traits()
                self._last_trait_extraction_count = current_count
        except Exception as exc:
            log_exception(logger, "trait extraction trigger", exc)

    def _extract_traits(self) -> None:
        """Extract stable traits from recent observations.

        Args:
            None.

        Returns:
            None.

        Raises:
            None: LLM and parsing failures are logged and swallowed.
        """
        try:
            lines = []
            for episode in self.episodic.recent(TRAIT_EXTRACTION_EPISODE_LIMIT):
                timestamp = format_timestamp(episode.timestamp)
                lines.append(
                    f"[{timestamp}] ({episode.source}) "
                    f"{truncate(episode.summary or episode.content, TRAIT_EXTRACTION_TEXT_LIMIT)}"
                )
            observations = "\n".join(lines)
            if not observations.strip():
                return
            raw = LLM_INSTANCE.complete(
                TRAIT_EXTRACTION_PROMPT.format(observations=observations),
                temperature=0.3,
            )
            start = raw.find("[")
            end = raw.rfind("]") + 1
            if start == -1 or end == 0:
                return
            traits = json.loads(raw[start:end])
            if not isinstance(traits, list):
                return
            for trait in traits:
                if not isinstance(trait, dict):
                    continue
                name = str(trait.get("name", "")).strip()
                description = str(trait.get("description", "")).strip()
                confidence = float(trait.get("confidence", 0.5))
                if name and description:
                    self.episodic.upsert_trait(name, description, confidence)
        except Exception as exc:
            log_exception(logger, "trait extraction", exc)

    def _live_state_block(self) -> str:
        """Build compact live state context for every LLM prompt.

        Args:
            None.

        Returns:
            str: Current camera, health, activity, and evaluator context.

        Raises:
            None: Failures are logged and omitted from the block.
        """
        lines = []
        try:
            camera_episodes = self.episodic.recent(3, source=CAMERA_SOURCE)
            if camera_episodes:
                latest = camera_episodes[-1]
                meta = latest.metadata
                state = meta.get("emotional_state", "unknown")
                attention = meta.get("attention", "unknown")
                timestamp = time.strftime("%H:%M", time.localtime(latest.timestamp))
                lines.append(f"Current state [{timestamp}]: {state}, attention={attention}")
        except Exception as exc:
            log_exception(logger, "camera live state", exc)

        try:
            health_episodes = self.episodic.recent(1, source=HEALTH_SOURCE)
            if health_episodes:
                sleep_hours = health_episodes[-1].metadata.get("sleep_hours")
                if sleep_hours is not None:
                    lines.append(f"Last night sleep: {sleep_hours:.1f}h")
        except Exception as exc:
            log_exception(logger, "health live state", exc)

        try:
            activity_episodes = self.episodic.recent(1, source=ACTIVITY_SOURCE)
            if activity_episodes:
                lines.append(f"Active work: {truncate(activity_episodes[-1].summary or '', 120)}")
        except Exception as exc:
            log_exception(logger, "activity live state", exc)

        try:
            report = self.evaluator.report()
            if report["total_resolved"] > 0:
                lines.append(
                    f"Prediction accuracy: {report['summary']} "
                    f"(trend: {report['trend_label']})"
                )
        except Exception as exc:
            log_exception(logger, "evaluation live state", exc)

        return "\n".join(lines)
