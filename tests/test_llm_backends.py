"""Offline tests for backend selection and the Ollama adapter (stubbed client)."""
from types import SimpleNamespace

import pytest

from pseudo_moe.config import Settings
from pseudo_moe.llm import OllamaLLM, make_llm
from pseudo_moe.orchestrator import ComponentSelection

# Canned Ollama reply
JSON = '{"components": [{"component": "N2", "in_table": true, "reason": "r", "confidence": "high", "description": ""}]}'


# Stands in for ollama.Client; records the request
class StubClient:
    def __init__(self, done_reason="stop", prompt_tokens=100):
        self.kwargs, self.done_reason, self.prompt_tokens = None, done_reason, prompt_tokens

    def chat(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(prompt_eval_count=self.prompt_tokens, eval_count=20, done_reason=self.done_reason,
                               message=SimpleNamespace(content=JSON, thinking=None))


# OllamaLLM with the stub client
def _llm(client, **kw):
    llm = OllamaLLM(**kw)
    llm.client = client
    return llm


def test_make_llm_defaults_to_ollama_qwen():
    llm = make_llm(Settings(llm_backend="ollama"))
    assert isinstance(llm, OllamaLLM) and llm.model.startswith("qwen")


def test_structured_sends_schema_and_context_and_parses():
    # Default call: schema, context, no thinking
    client = StubClient()
    out = _llm(client, num_ctx=32768).structured(system="s", user="u", schema=ComponentSelection,
                                                 stage="t", max_tokens=4000)
    assert out.components[0].component == "N2"
    assert client.kwargs["format"] == ComponentSelection.model_json_schema()
    assert client.kwargs["options"]["num_ctx"] == 32768
    assert client.kwargs["options"]["num_predict"] == 4000 and client.kwargs["think"] is False


def test_thinking_adds_headroom_and_temperature():
    # Thinking: num_predict headroom and T=0.6
    client = StubClient()
    _llm(client, think="low", think_budget=16000).structured(system="s", user="u", schema=ComponentSelection,
                                                            stage="t", max_tokens=4000)
    assert client.kwargs["options"]["num_predict"] == 20000
    assert client.kwargs["options"]["temperature"] == 0.6 and client.kwargs["think"] == "low"


# Truncated output and full context both raise
@pytest.mark.parametrize("client", [StubClient(done_reason="length"), StubClient(prompt_tokens=32768)])
def test_truncation_and_context_overflow_raise(client):
    with pytest.raises(RuntimeError):
        _llm(client, num_ctx=32768).structured(system="s", user="u", schema=ComponentSelection, stage="t")
