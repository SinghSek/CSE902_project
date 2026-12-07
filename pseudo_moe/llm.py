"""LLM client used by every pipeline stage.

All stages ask for structured output: they pass a Pydantic model and get back a
validated instance. `LLM` is the interface; `ClaudeLLM` is the default backend and
`FakeLLM` is for tests (no network). Add another backend by implementing `structured`.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, TypeVar

from pydantic import BaseModel

# Schema type each call returns
T = TypeVar("T", bound=BaseModel)


# Usage of one LLM call
@dataclass
class CallRecord:
    stage: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    seconds: float = 0.0
    cached: bool = False


# All calls of one LLM client
@dataclass
class Usage:
    calls: list[CallRecord] = field(default_factory=list)

    def totals(self) -> dict:
        return {
            "calls": len(self.calls),
            "cached_calls": sum(c.cached for c in self.calls),
            "input_tokens": sum(c.input_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "cache_read_tokens": sum(c.cache_read_tokens for c in self.calls),
            "seconds": round(sum(c.seconds for c in self.calls), 2),
        }


# Raised when Claude declines a request
class LLMRefusal(RuntimeError):
    pass


# Interface every backend implements
class LLM(Protocol):
    usage: Usage

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T: ...


class ClaudeLLM:
    """Claude via the Anthropic SDK.

    Credentials: `ant auth login`, or set ANTHROPIC_API_KEY.
    """

    # Client and usage tracking
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.usage = Usage()

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T:
        # Structured-output request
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
        # Record usage
        u = resp.usage
        self.usage.calls.append(CallRecord(
            stage=stage, model=resp.model,
            input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            seconds=time.perf_counter() - t0,
        ))
        # Fail loudly on refusal, truncation or missing output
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
        # Client and sampling settings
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
        # Thinking tokens count against num_predict, so add headroom
        num_predict = max_tokens + (self.think_budget if self.think else 0)
        options = {"num_ctx": self.num_ctx, "num_predict": num_predict, "temperature": self.temperature}
        # Call; on truncation retry once with more room
        for attempt in range(2):
            resp = self.client.chat(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                format=schema.model_json_schema(),
                think=self.think,
                options=options,
                keep_alive=self.keep_alive,
            )
            if resp.done_reason != "length" or attempt == 1:
                break
            # Occasional runaway/looping explanations: retry once with more room, a repeat penalty
            # and some sampling temperature (greedy decoding tends to re-enter the same loop).
            num_predict *= 2
            options = options | {"num_predict": num_predict, "repeat_penalty": 1.15,
                                 "temperature": max(self.temperature, 0.6)}
        # Record usage
        self.usage.calls.append(CallRecord(
            stage=stage, model=self.model,
            input_tokens=resp.prompt_eval_count or 0, output_tokens=resp.eval_count or 0,
            seconds=time.perf_counter() - t0,
        ))
        # Fail loudly on context overflow or truncation
        if (resp.prompt_eval_count or 0) >= self.num_ctx:
            raise RuntimeError(f"{stage}: prompt filled the {self.num_ctx}-token context; raise num_ctx")
        if resp.done_reason == "length":
            raise RuntimeError(f"{stage}: output truncated at num_predict={num_predict}")
        # Validate against the schema
        return schema.model_validate_json(resp.message.content)


class CachedLLM:
    """Dev-only disk cache around any backend: an identical request returns the saved answer
    instantly. The key covers the backend config (`tag`), prompts, schema and max_tokens, so
    editing a prompt or switching models misses the cache. Never use it for evaluation runs.
    """

    def __init__(self, inner: LLM, cache_dir: str | Path, tag: str):
        # Wrap a backend; share its usage record
        self.inner = inner
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.usage = inner.usage          # cached hits are recorded here too, with cached=True
        self.hits = self.misses = 0

    # Cache key: backend tag + prompts + schema + max_tokens
    def _key(self, system: str, user: str, schema: type[BaseModel], max_tokens: int) -> str:
        blob = json.dumps([self.tag, system, user, schema.model_json_schema(), max_tokens], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T:
        # Hit: return the saved answer
        path = self.dir / f"{self._key(system, user, schema, max_tokens)}.json"
        if path.exists():
            self.hits += 1
            self.usage.calls.append(CallRecord(stage=stage, model=f"cache:{self.tag}", cached=True))
            return schema.model_validate_json(json.loads(path.read_text())["output"])
        # Miss: call the backend and save atomically
        self.misses += 1
        out = self.inner.structured(system=system, user=user, schema=schema, stage=stage, max_tokens=max_tokens)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"tag": self.tag, "stage": stage, "output": out.model_dump_json()}))
        tmp.replace(path)
        return out


def make_llm(settings) -> LLM:
    """Build the backend named by settings.llm_backend ("ollama" or "claude"),
    wrapped in the dev response cache when settings.llm_cache is on."""
    # Pick backend; tag identifies its config for the cache
    if settings.llm_backend == "ollama":
        llm: LLM = OllamaLLM(settings.ollama_model, settings.ollama_host, settings.ollama_num_ctx,
                             think=settings.ollama_think)
        tag = f"ollama|{settings.ollama_model}|think={settings.ollama_think}|ctx={settings.ollama_num_ctx}"
    elif settings.llm_backend == "claude":
        llm = ClaudeLLM(settings.claude_model, settings.claude_effort)
        tag = f"claude|{settings.claude_model}|effort={settings.claude_effort}"
    else:
        raise ValueError(f"unknown llm_backend {settings.llm_backend!r}")
    # Optionally wrap in the dev cache
    return CachedLLM(llm, settings.llm_cache_dir, tag) if settings.llm_cache else llm


class FakeLLM:
    """Test double: `responder(stage, system, user, schema)` returns the schema instance."""

    def __init__(self, responder: Callable[[str, str, str, type], BaseModel]):
        # Responder plus a log of prompts for assertions
        self.responder = responder
        self.usage = Usage()
        self.prompts: list[dict] = []

    def structured(self, *, system: str, user: str, schema: type[T], stage: str,
                   max_tokens: int = 16000) -> T:
        # Record, respond, validate
        self.prompts.append({"stage": stage, "system": system, "user": user})
        self.usage.calls.append(CallRecord(stage=stage, model="fake"))
        out = self.responder(stage, system, user, schema)
        return out if isinstance(out, schema) else schema.model_validate(out)
