"""Groq API wrapper. The LLM is ONLY ever called through this module."""
from __future__ import annotations

import json
import re
from typing import Protocol


class LLMError(Exception):
    """Any problem talking to the model. ``str(error)`` is safe to show in the UI."""


class LLMOutputError(LLMError):
    """The model answered, but not with valid JSON."""


class JSONLLM(Protocol):
    def complete_json(self, system: str, user: str, *, temperature: float = 0.0) -> dict: ...


def parse_json_object(text: str) -> dict:
    """Parse a JSON object from model text, tolerating code fences / stray prose."""
    if not text or not text.strip():
        raise LLMOutputError("The AI returned an empty answer.")
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise LLMOutputError("The AI did not return a JSON object.")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"The AI returned invalid JSON ({exc.msg}).") from exc
    if not isinstance(data, dict):
        raise LLMOutputError("The AI returned JSON, but not an object.")
    return data


class GroqLLM:
    def __init__(self, api_key: str, model: str, timeout: float = 30.0, max_tokens: int = 2000):
        if not api_key:
            raise LLMError("GROQ_API_KEY is missing. Add it to .env (local) or app Secrets (Streamlit Cloud).")
        from groq import Groq  # imported here so tests do not need the package

        self.model = model
        self.max_tokens = max_tokens
        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=2)

    def complete_json(self, system: str, user: str, *, temperature: float = 0.0) -> dict:
        import groq

        kwargs: dict = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        if self.model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = "low"  # keep latency/cost down for a simple task

        try:
            response = self._client.chat.completions.create(**kwargs)
        except groq.AuthenticationError as exc:
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.") from exc
        except groq.RateLimitError as exc:
            raise LLMError("Groq rate limit reached. Wait a few seconds and try again.") from exc
        except groq.APITimeoutError as exc:
            raise LLMError("The AI took too long to answer. Please try again.") from exc
        except groq.APIConnectionError as exc:
            raise LLMError("Could not reach the Groq API. Check your internet connection.") from exc
        except groq.BadRequestError as exc:
            # e.g. the model produced JSON Groq could not validate, or the model id is wrong
            raise LLMOutputError(f"Groq could not produce valid JSON / rejected the request: {getattr(exc, 'message', exc)}") from exc
        except groq.NotFoundError as exc:
            raise LLMError(f"Model '{self.model}' was not found on Groq. Set GROQ_MODEL to a current model.") from exc
        except groq.APIStatusError as exc:
            raise LLMError(f"Groq API error ({exc.status_code}). Please try again.") from exc

        try:
            text = response.choices[0].message.content or ""
        except (AttributeError, IndexError) as exc:
            raise LLMOutputError("The AI response was empty.") from exc
        return parse_json_object(text)
