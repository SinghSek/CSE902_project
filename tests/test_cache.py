"""Offline tests for the dev response cache."""
from pydantic import BaseModel

from pseudo_moe.config import Settings
from pseudo_moe.llm import CachedLLM, FakeLLM, OllamaLLM, make_llm


# Two schemas that differ, to test schema-keyed caching
class A(BaseModel):
    x: int


class B(BaseModel):
    x: int
    y: str = ""


# FakeLLM that returns its call count, plus the counter
def _counter():
    n = {"calls": 0}

    def responder(stage, system, user, schema):
        n["calls"] += 1
        return {"x": n["calls"]}
    return FakeLLM(responder), n


def test_identical_request_is_served_from_disk(tmp_path):
    # Second identical call is a hit
    inner, n = _counter()
    llm = CachedLLM(inner, tmp_path, tag="m1")
    first = llm.structured(system="s", user="u", schema=A, stage="t")
    again = llm.structured(system="s", user="u", schema=A, stage="t")
    assert first.x == again.x == 1 and n["calls"] == 1
    assert (llm.hits, llm.misses) == (1, 1)
    assert inner.usage.totals()["cached_calls"] == 1
    # survives a new process / new wrapper
    assert CachedLLM(_counter()[0], tmp_path, tag="m1").structured(system="s", user="u", schema=A, stage="t").x == 1


def test_any_change_misses(tmp_path):
    # Each change below is a new key
    inner, n = _counter()
    llm = CachedLLM(inner, tmp_path, tag="m1")
    llm.structured(system="s", user="u", schema=A, stage="t")
    llm.structured(system="s2", user="u", schema=A, stage="t")           # prompt edit
    llm.structured(system="s", user="u", schema=B, stage="t")            # schema change
    llm.structured(system="s", user="u", schema=A, stage="t", max_tokens=5)
    CachedLLM(inner, tmp_path, tag="m2").structured(system="s", user="u", schema=A, stage="t")  # other model
    assert n["calls"] == 5


def test_make_llm_cache_is_opt_in(tmp_path):
    # Off -> raw backend; on -> wrapped
    assert isinstance(make_llm(Settings(llm_cache=False)), OllamaLLM)
    cached = make_llm(Settings(llm_cache=True, llm_cache_dir=tmp_path))
    assert isinstance(cached, CachedLLM) and "qwen" in cached.tag
