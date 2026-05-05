"""
Module: llm.py
Purpose: Provides a defensive Ollama HTTP client for chat, completion, and embeddings.
Owned by: ANKVERSE Core
Dependencies: json, logging, requests, time
Thread safety: Yes for independent calls; no mutable request state is shared between threads.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Generator, Optional

import requests

from core.config import CONFIG
from core.utils import log_exception


logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 120
EMBED_TIMEOUT_SECONDS = 30
AVAILABILITY_TIMEOUT_SECONDS = 3
OLLAMA_POLL_SECONDS = 1
DEFAULT_CONTEXT_WINDOW = 8192


class LLMError(RuntimeError):
    """Recoverable local LLM client error.

    Created when callers need an exception type for compatibility.
    It must not be used to crash daemon loops; public LLM methods return safe
    defaults instead of raising it during normal operation.
    """


class LLM:
    """Defensive wrapper around Ollama's HTTP API.

    Created once as LLM_INSTANCE during import and kept for process lifetime.
    It owns only model names and base URL, and must not store conversation
    state or memory records.
    """

    def __init__(self):
        """Initialize model names from live configuration.

        Args:
            None.

        Returns:
            None: Client is ready for requests.

        Raises:
            None.
        """
        self.base_url = CONFIG.llm.base_url
        self.model = CONFIG.llm.model
        self.embed_model = CONFIG.llm.embed_model
        self.vision_model = CONFIG.llm.vision_model

    def is_available(self) -> bool:
        """Check whether Ollama responds to /api/tags.

        Args:
            None.

        Returns:
            bool: True when Ollama is reachable.

        Raises:
            None: Network failures are logged and return False.
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=AVAILABILITY_TIMEOUT_SECONDS)
            return response.status_code == 200
        except requests.RequestException as exc:
            log_exception(logger, "ollama availability check", exc)
            return False

    def wait_for_ollama(self, timeout: int = 30) -> bool:
        """Wait for Ollama to become reachable.

        Args:
            timeout: Maximum seconds to wait.

        Returns:
            bool: True when Ollama becomes reachable, False on timeout.

        Raises:
            None: Availability failures are logged and converted to False.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.is_available():
                return True
            time.sleep(OLLAMA_POLL_SECONDS)
        logger.error("Ollama not reachable after %ss", timeout)
        return False

    def chat(
        self,
        messages: list[dict],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        stream: bool = False,
    ) -> str:
        """Send chat messages to Ollama and return the full text response.

        Args:
            messages: OpenAI-style chat message dictionaries.
            model: Optional model override.
            temperature: Optional sampling temperature.
            stream: Whether to request streaming from Ollama.

        Returns:
            str: Assistant content, or an empty string on failure.

        Raises:
            None: Request failures are logged and return an empty string.
        """
        payload = self._chat_payload(messages, model=model, temperature=temperature, stream=stream)
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=REQUEST_TIMEOUT_SECONDS,
                stream=stream,
            )
            response.raise_for_status()
            if stream:
                return self._collect_stream(response)
            return response.json().get("message", {}).get("content", "")
        except (requests.RequestException, KeyError, ValueError) as exc:
            log_exception(logger, "ollama chat", exc)
            return ""

    def chat_stream(
        self,
        messages: list[dict],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Generator[str, None, None]:
        """Stream chat tokens from Ollama.

        Args:
            messages: OpenAI-style chat message dictionaries.
            model: Optional model override.
            temperature: Optional sampling temperature.

        Returns:
            Generator[str, None, None]: Token generator; emits one safe error message on failure.

        Raises:
            None: Request and stream parsing failures are logged and swallowed.
        """
        payload = self._chat_payload(messages, model=model, temperature=temperature, stream=True)
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=REQUEST_TIMEOUT_SECONDS,
                stream=True,
            )
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break
        except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
            log_exception(logger, "ollama chat stream", exc)
            yield "[ANKVERSE local model unavailable]"

    def embed(self, text: str) -> list[float]:
        """Create an embedding for text using the configured local model.

        Args:
            text: Text to embed.

        Returns:
            list[float]: Embedding vector, or an empty list on failure.

        Raises:
            None: Request failures are logged and return an empty vector.
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=EMBED_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            embedding = response.json().get("embedding", [])
            return embedding if isinstance(embedding, list) else []
        except (requests.RequestException, ValueError) as exc:
            log_exception(logger, "ollama embedding", exc)
            return []

    def complete(self, prompt: str, system: Optional[str] = None, **kwargs) -> str:
        """Run a single-turn completion through the chat API.

        Args:
            prompt: User prompt.
            system: Optional system message.
            **kwargs: Chat options forwarded to chat().

        Returns:
            str: Completion text, or an empty string on failure.

        Raises:
            None: Failures are logged by chat().
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs)

    def complete_json(self, prompt: str, system: Optional[str] = None, **kwargs) -> dict:
        """Run a completion and parse a JSON object from the response.

        Args:
            prompt: User prompt.
            system: Optional system message.
            **kwargs: Chat options forwarded to complete().

        Returns:
            dict: Parsed JSON object, or an empty dict on failure.

        Raises:
            None: Parsing failures are logged and return an empty dict.
        """
        raw = self.complete(prompt, system=system, **kwargs)
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start == -1 or end == 0:
            logger.warning("No JSON object found in LLM response")
            return {}
        try:
            parsed = json.loads(raw[start:end])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError as exc:
            log_exception(logger, "completion JSON parse", exc)
            return {}

    def reload_model(self) -> None:
        """Reload model names from live configuration.

        Args:
            None.

        Returns:
            None: Instance attributes are updated.

        Raises:
            None.
        """
        self.model = CONFIG.llm.model
        self.embed_model = CONFIG.llm.embed_model
        self.vision_model = CONFIG.llm.vision_model

    def _chat_payload(
        self,
        messages: list[dict],
        *,
        model: Optional[str],
        temperature: Optional[float],
        stream: bool,
    ) -> dict:
        """Build an Ollama chat payload.

        Args:
            messages: Chat messages.
            model: Optional model override.
            temperature: Optional temperature override.
            stream: Streaming flag.

        Returns:
            dict: JSON payload for Ollama.

        Raises:
            None.
        """
        return {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature if temperature is not None else CONFIG.llm.temperature,
                "num_ctx": getattr(CONFIG.llm, "context_window", DEFAULT_CONTEXT_WINDOW),
            },
        }

    def _collect_stream(self, response) -> str:
        """Collect a streaming Ollama response into one string.

        Args:
            response: requests streaming response.

        Returns:
            str: Concatenated response content.

        Raises:
            None: Stream parse failures are logged and return collected text.
        """
        parts = []
        try:
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                parts.append(chunk.get("message", {}).get("content", ""))
                if chunk.get("done"):
                    break
        except (json.JSONDecodeError, ValueError) as exc:
            log_exception(logger, "ollama stream collection", exc)
        return "".join(parts)


LLM_INSTANCE = LLM()
