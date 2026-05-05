"""
Working memory — short-term in-process context buffer.
Holds the last N chat turns + recent observations for immediate LLM context.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
import time

from core.config import CONFIG


@dataclass
class Turn:
    role: str    # "user" | "assistant" | "system" | "observation"
    content: str
    timestamp: float = field(default_factory=time.time)
    source: Optional[str] = None


class WorkingMemory:
    def __init__(self, size: Optional[int] = None):
        self._size = size or CONFIG.memory.working_memory_size
        self._turns: deque[Turn] = deque(maxlen=self._size)
        self._current_context: dict = {}   # scratch pad for brain

    def push(self, role: str, content: str, source: Optional[str] = None):
        self._turns.append(Turn(role=role, content=content, source=source))

    def to_messages(self, system_prompt: str) -> list[dict]:
        """Format buffer as Ollama-compatible messages list."""
        msgs = [{"role": "system", "content": system_prompt}]
        for t in self._turns:
            if t.role == "observation":
                msgs.append({
                    "role": "user",
                    "content": f"[Background observation from {t.source or 'system'}]: {t.content}",
                })
            else:
                msgs.append({"role": t.role, "content": t.content})
        return msgs

    def last_user_message(self) -> Optional[str]:
        for t in reversed(self._turns):
            if t.role == "user":
                return t.content
        return None

    def clear(self):
        self._turns.clear()

    def set_context(self, key: str, value):
        self._current_context[key] = value

    def get_context(self, key: str, default=None):
        return self._current_context.get(key, default)

    def summary(self) -> str:
        lines = [f"[{t.role}] {t.content[:80]}" for t in list(self._turns)[-6:]]
        return "\n".join(lines)
