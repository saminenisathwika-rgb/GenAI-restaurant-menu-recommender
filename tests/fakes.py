"""A scripted stand-in for the Groq client so pipeline tests run offline."""
from __future__ import annotations

from src.llm import LLMError


class FakeLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, *, temperature: float = 0.0) -> dict:
        self.calls.append((system, user))
        if not self.responses:
            raise LLMError("no more scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
