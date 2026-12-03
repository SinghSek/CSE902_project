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
