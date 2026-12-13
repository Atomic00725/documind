"""Provider-agnostic LLM layer.

Groq, Ollama, Gemini (and OpenAI, vLLM, LM Studio, ...) all expose the OpenAI
chat-completions protocol, so one small client covers every backend; switching provider
is a config change, not a code change.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from documind.config import Settings

Message = dict[str, str]


class LLM(Protocol):
    model: str

    def stream(self, messages: list[Message]) -> Iterator[str]: ...

    def complete(self, messages: list[Message]) -> str: ...


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        timeout: float = 60.0,
    ):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=3)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def _params(self, messages: list[Message]) -> dict:
        params: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        # only reasoning models (e.g. gpt-oss) accept this; other models would reject it
        if self.reasoning_effort and "gpt-oss" in self.model:
            params["reasoning_effort"] = self.reasoning_effort
        return params

    def stream(self, messages: list[Message]) -> Iterator[str]:
        for event in self.client.chat.completions.create(**self._params(messages), stream=True):
            if event.choices and (delta := event.choices[0].delta.content):
                yield delta

    def complete(self, messages: list[Message]) -> str:
        resp = self.client.chat.completions.create(**self._params(messages))
        return resp.choices[0].message.content or ""


class FakeLLM:
    """Deterministic offline LLM for tests and demos without an API key."""

    model = "fake-llm"

    def __init__(self, answer: str = "Based on the sources, this is the answer [1]."):
        self.answer = answer
        self.calls: list[list[Message]] = []

    def stream(self, messages: list[Message]) -> Iterator[str]:
        self.calls.append(messages)
        for word in self.answer.split(" "):
            yield word + " "

    def complete(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        return self.answer


def build_llm(settings: Settings) -> LLM:
    return OpenAICompatibleLLM(
        base_url=settings.resolved_base_url,
        api_key=settings.resolved_api_key,
        model=settings.resolved_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_reasoning_effort,
    )
