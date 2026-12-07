"""Offline tests for Stage 3 (assigner), Stage 4/5 (experts, aggregator) and the baseline answerer."""
import numpy as np

from pseudo_moe.answering import (AggregateOpen, ExpertMCQ, MCQAnswer, Question, aggregate, answer_direct,
                                  run_experts)
from pseudo_moe.assigner import ChunkJudgement, assign
from pseudo_moe.llm import FakeLLM
from pseudo_moe.orchestrator import IdentifiedComponent
from pseudo_moe.retrieval import Chunk


# Chunk with a unit-norm 2-D vector
def chunk(i, vec):
    v = np.asarray(vec, dtype="float32")
    v = v / np.linalg.norm(v)
    return Chunk(id=f"c{i}", spec="23.501", version="18.0.0", release=18, clause=f"5.{i}", clause_title="t",
                 section_path="p", context=f"TS 23.501 | 5.{i}", text=f"text {i}", source_file="f",
                 page_start=1, page_end=1, vector=list(v))


# Embeds AMF on the x axis, everything else on y; search returns fixed extras
class FakeRetriever:
    def __init__(self, extra=None):
        self.extra = extra or []
        self.searches = []
        import threading
        self._lock = threading.Lock()

    def embed_queries(self, texts, instruction=None):
        # component "AMF" -> x axis, anything else -> y axis
        return np.asarray([[1.0, 0.0] if t.startswith("AMF") else [0.0, 1.0] for t in texts], dtype="float32")

    def search(self, query, k=10, release=None):
        self.searches.append(query)
        return self.extra


# Two components on different axes
COMP_AMF = IdentifiedComponent("AMF", "Network entity", "mobility", "r", "high", True)
COMP_UDM = IdentifiedComponent("UDM", "Network entity", "subscriber data", "r", "high", True)


def test_assign_prefilters_by_description_and_keeps_judged_top():
    # Six x-axis chunks and six y-axis chunks
    pool = [chunk(i, [1.0, 0.05 * i]) for i in range(6)] + [chunk(10 + i, [0.05 * i, 1.0]) for i in range(6)]

    def responder(stage, system, user, schema):
        assert schema is ChunkJudgement
        # score candidate 1 high, 2 useful, rest unrelated
        return {"scores": [{"index": 1, "relevance": 3}, {"index": 2, "relevance": 2}]}

    # Each component keeps only its own axis; score-0 chunks dropped
    out = assign("q", [COMP_AMF, COMP_UDM], pool, FakeLLM(responder), FakeRetriever(), per_component=5,
                 candidates=4, workers=2)
    amf, udm = out
    assert all(c.id.startswith("c") and int(c.id[1:]) < 10 for c in amf.chunks)    # x-axis chunks only
    assert all(int(c.id[1:]) >= 10 for c in udm.chunks)                            # y-axis chunks only
    assert amf.scores == [3, 2] and len(amf.chunks) == 2                           # score-0 dropped
    assert not amf.used_fallback


def test_assign_uses_fallback_when_too_few_good_chunks():
    # All pool chunks score 1, so the fallback search runs and its chunk wins
    pool = [chunk(i, [1.0, 0.0]) for i in range(3)]
    extra = [chunk(50, [1.0, 0.1])]
    calls = []

    def responder(stage, system, user, schema):
        calls.append(user)
        if "text 50" in user:
            return {"scores": [{"index": 1, "relevance": 3}]}
        return {"scores": [{"index": 1, "relevance": 1}]}

    r = FakeRetriever(extra=extra)
    [a] = assign("q", [COMP_AMF], pool, FakeLLM(responder), r, candidates=3)
    assert a.used_fallback and r.searches and a.chunks[0].id == "c50"


# MCQ with gold option b
MCQ = Question("q1", "Which?", "mcq", ["a", "b", "c"], "b", 1)


def test_answer_direct_maps_one_based_options():
    # Option 2 -> index 1; out-of-range option -> None
    llm = FakeLLM(lambda *a: MCQAnswer(reasoning="r", answer_option=2))
    p = answer_direct(llm, MCQ, None, "baseline.norag")
    assert p.answer_index == 1 and p.answer_text == "b"
    bad = answer_direct(FakeLLM(lambda *a: MCQAnswer(reasoning="r", answer_option=9)), MCQ, None, "x")
    assert bad.answer_index is None


def test_experts_and_aggregator_mcq_and_open():
    from pseudo_moe.assigner import Assignment
    # MCQ: two experts vote option 3, aggregator agrees
    a = Assignment(COMP_AMF, [chunk(1, [1, 0])], [3])
    llm = FakeLLM(lambda st, sy, u, sc: ExpertMCQ(covered=True, reasoning="[1]", answer_option=3, confidence="high")
                  if sc is ExpertMCQ else MCQAnswer(reasoning="agg", answer_option=3))
    experts = run_experts(llm, MCQ, [a, a], workers=2)
    assert [e["answer_index"] for e in experts] == [2, 2] and "AMF" in llm.prompts[0]["system"]
    pred = aggregate(llm, MCQ, experts)
    assert pred.answer_index == 2 and pred.detail["expert_votes"] == [2, 2]

    # Open: an expert with no passages, then the aggregator
    open_q = Question("q2", "Explain", "open")
    llm2 = FakeLLM(lambda st, sy, u, sc: AggregateOpen(answer="final", disagreements=["x"])
                   if sc is AggregateOpen else {"covered": False, "answer": "part", "confidence": "low"})
    ex = run_experts(llm2, open_q, [Assignment(COMP_UDM, [], [])])
    assert ex[0]["covered"] is False and "(no passages found)" in llm2.prompts[0]["system"]
    assert aggregate(llm2, open_q, ex).answer_text == "final"


def test_prefilter_handles_no_components_and_pipeline_uses_generalist():
    # No components -> empty pre-filter
    from pseudo_moe.assigner import prefilter
    assert prefilter([], [chunk(1, [1, 0])], FakeRetriever(), "q", 5) == []

    from pseudo_moe.config import Settings
    from pseudo_moe.orchestrator import ComponentSelection
    from pseudo_moe.pipeline import GENERALIST, PseudoMoE

    # Stage 1 returns nothing; other stages answer normally
    def responder(stage, system, user, schema):
        if schema is ComponentSelection:
            return {"components": []}
        if schema is ChunkJudgement:
            return {"scores": [{"index": 1, "relevance": 3}]}
        if schema is ExpertMCQ:
            return ExpertMCQ(covered=True, reasoning="r", answer_option=2, confidence="high")
        return MCQAnswer(reasoning="r", answer_option=2)

    # Pipeline falls back to the generalist expert
    pm = PseudoMoE(Settings(), llm=FakeLLM(responder), retriever=FakeRetriever())
    pred, trace = pm.answer(MCQ, broad=[chunk(1, [0.0, 1.0]), chunk(2, [0.0, 1.0])])
    assert trace.stages["1_components"]["fallback_generalist"] is True
    assert trace.stages["3_assign"]["assignments"][0]["component"] == GENERALIST.name
    assert pred.answer_index == 1
