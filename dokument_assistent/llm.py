"""A small wrapper so the rest of the code can say "give me JSON that fits this
schema" without caring whether Gemini or Claude answers.

- Gemini: "structured output". We pass a JSON Schema as `response_json_schema`
  and the API guarantees the reply parses and fits it.
- Claude: we define one tool whose input schema is our JSON Schema and force
  the model to call it. The tool's input is our JSON.

Answers can be cached on disk (data/cache/llm/). The key is a hash of the
model, prompts and schema, so the same document is never paid for twice.
That lets you rerun the evaluation after changing validators without
spending your free daily quota.

API keys come from the environment (.env): GEMINI_API_KEY or ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import config


@dataclass
class LLMReply:
    data: dict
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


class LLM:
    """Base class: subclasses implement `_call`. `json()` adds caching."""

    model: str = "unknown"

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir

    def json(self, system: str, prompt: str, schema: dict) -> LLMReply:
        key = hashlib.sha256(json.dumps([self.model, system, prompt, schema], sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMReply(data, self.model, cached=True)
        reply = self._call(system, prompt, schema)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(reply.data, ensure_ascii=False), encoding="utf-8")
        return reply

    def _call(self, system: str, prompt: str, schema: dict) -> LLMReply:
        raise NotImplementedError


class GeminiLLM(LLM):
    def __init__(self, model: str | None = None, cache_dir: Path | None = None):
        super().__init__(cache_dir)
        from google import genai
        from google.genai import types

        self.types = types
        self.model = model or config.GEMINI_MODEL
        # The free tier often answers "503 high demand" or "429 rate limit"; retry with growing waits.
        self.client = genai.Client(http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(
            attempts=5, initial_delay=2.0, max_delay=60.0, http_status_codes=[429, 500, 503, 504])))

    def _call(self, system: str, prompt: str, schema: dict) -> LLMReply:
        cfg = self.types.GenerateContentConfig(
            system_instruction=system, temperature=0,
            response_mime_type="application/json", response_json_schema=schema)
        response = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        if response.parsed is not None and isinstance(response.parsed, dict):
            data = response.parsed
        else:
            data = json.loads(response.text)
        usage = response.usage_metadata
        return LLMReply(data, self.model,
                        input_tokens=(usage.prompt_token_count or 0) if usage else 0,
                        output_tokens=((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0)


class ClaudeLLM(LLM):
    def __init__(self, model: str | None = None, cache_dir: Path | None = None):
        super().__init__(cache_dir)
        import anthropic

        self.model = model or config.CLAUDE_MODEL
        self.client = anthropic.Anthropic(max_retries=4)

    def _call(self, system: str, prompt: str, schema: dict) -> LLMReply:
        tool = {"name": "record_result", "description": "Record the result in the required structure.",
                "input_schema": schema}
        msg = self.client.messages.create(
            model=self.model, max_tokens=4096, system=system, tools=[tool],
            tool_choice={"type": "tool", "name": "record_result"},
            messages=[{"role": "user", "content": prompt}])
        block = next(b for b in msg.content if b.type == "tool_use")
        return LLMReply(dict(block.input), self.model, msg.usage.input_tokens, msg.usage.output_tokens)


class FakeLLM(LLM):
    """For tests: answers with a Python function instead of a model. No network, no key."""

    def __init__(self, answer: Callable[[str, str, dict], dict], model: str = "fake"):
        super().__init__(None)
        self.answer, self.model, self.calls = answer, model, 0

    def _call(self, system: str, prompt: str, schema: dict) -> LLMReply:
        self.calls += 1
        return LLMReply(self.answer(system, prompt, schema), self.model)


def make_llm(provider: str | None = None, model: str | None = None, cache: bool = True) -> LLM:
    provider = (provider or config.PROVIDER).lower()
    cache_dir = config.DATA_DIR / "cache" / "llm" if cache else None
    if provider == "gemini":
        return GeminiLLM(model, cache_dir)
    if provider == "claude":
        return ClaudeLLM(model, cache_dir)
    raise ValueError(f"Unknown provider {provider!r}: use 'gemini' or 'claude'")


def sleep_between_calls(seconds: float) -> None:
    """Free tiers limit requests per minute; the eval waits between documents."""
    if seconds > 0:
        time.sleep(seconds)
