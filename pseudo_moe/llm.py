"""LLM client used by every pipeline stage.

All stages ask for structured output: they pass a Pydantic model and get back a
validated instance. `LLM` is the interface; `ClaudeLLM` is the default backend and
`FakeLLM` is for tests (no network). Add another backend by implementing `structured`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass
class CallRecord:
    stage: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    seconds: float = 0.0


@dataclass
class Usage:
    calls: list[CallRecord] = field(default_factory=list)

    def totals(self) -> dict:
        return {
            "calls": len(self.calls),
            "input_tokens": sum(c.input_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "cache_read_tokens": sum(c.cache_read_tokens for c in self.calls),
            "seconds": round(sum(c.seconds for c in self.calls), 2),
        }


class LLMRefusal(RuntimeError):
    pass


class LLM(Protocol):
    usage: Usage

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T: ...


class ClaudeLLM:
    """Claude via the Anthropic SDK.

    Credentials: `ant auth login`, or set ANTHROPIC_API_KEY.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.usage = Usage()

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T:
        t0 = time.perf_counter()
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=max_tokens,
            # Put long, stable content (component table, chunk lists) in `system`
            # so the prefix is cached across queries.
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
            # Server-side refusal fallback: reruns a declined request on another model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        u = resp.usage
        self.usage.calls.append(CallRecord(
            stage=stage, model=resp.model,
            input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            seconds=time.perf_counter() - t0,
        ))
        if resp.stop_reason == "refusal":
            raise LLMRefusal(f"{stage}: model declined ({resp.stop_details})")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"{stage}: output truncated at max_tokens={max_tokens}")
        if resp.parsed_output is None:
            raise RuntimeError(f"{stage}: no structured output returned")
        return resp.parsed_output


class OllamaLLM:
    """Local model served by Ollama (default: Qwen). Structured output via Ollama's
    JSON-schema `format`, validated again with Pydantic.

    num_ctx matters: Ollama's default context is small, and the Stage 1 prompt holds
    the full 331-row component table (~10k tokens). Set it well above the prompt size.
    """

    def __init__(self, model: str = "qwen3.6:35b", host: str | None = None, num_ctx: int = 32768,
                 think: bool | str = False, temperature: float = 0.0, keep_alive: str = "30m",
                 think_budget: int = 16000):
        import ollama
        self.client = ollama.Client(host=host)
        self.model = model
        self.num_ctx = num_ctx
        self.think = think            # False, True, or "low" / "medium" / "high"
        # Greedy decoding makes Qwen's reasoning repetitive; use Qwen's recommended 0.6 when thinking.
        self.temperature = 0.6 if think else temperature
        self.keep_alive = keep_alive
        self.think_budget = think_budget  # extra num_predict room: reasoning tokens count against it
        self.usage = Usage()

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T:
        t0 = time.perf_counter()
        num_predict = max_tokens + (self.think_budget if self.think else 0)
        resp = self.client.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            format=schema.model_json_schema(),
            think=self.think,
            options={"num_ctx": self.num_ctx, "num_predict": num_predict, "temperature": self.temperature},
            keep_alive=self.keep_alive,
        )
        self.usage.calls.append(CallRecord(
            stage=stage, model=self.model,
            input_tokens=resp.prompt_eval_count or 0, output_tokens=resp.eval_count or 0,
            seconds=time.perf_counter() - t0,
        ))
        if (resp.prompt_eval_count or 0) >= self.num_ctx:
            raise RuntimeError(f"{stage}: prompt filled the {self.num_ctx}-token context; raise num_ctx")
        if resp.done_reason == "length":
            raise RuntimeError(f"{stage}: output truncated at num_predict={num_predict}")
        return schema.model_validate_json(resp.message.content)


def make_llm(settings) -> LLM:
    """Build the backend named by settings.llm_backend ("ollama" or "claude")."""
    if settings.llm_backend == "ollama":
        return OllamaLLM(settings.ollama_model, settings.ollama_host, settings.ollama_num_ctx,
                         think=settings.ollama_think)
    if settings.llm_backend == "claude":
        return ClaudeLLM(settings.claude_model, settings.claude_effort)
    raise ValueError(f"unknown llm_backend {settings.llm_backend!r}")


class FakeLLM:
    """Test double: `responder(stage, system, user, schema)` returns the schema instance."""

    def __init__(self, responder: Callable[[str, str, str, type], BaseModel]):
        self.responder = responder
        self.usage = Usage()
        self.prompts: list[dict] = []

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T:
        self.prompts.append({"stage": stage, "system": system, "user": user})
        self.usage.calls.append(CallRecord(stage=stage, model="fake"))
        out = self.responder(stage, system, user, schema)
        return out if isinstance(out, schema) else schema.model_validate(out)
