"""Answer generation: Stage 4 (pseudo-experts), Stage 5 (aggregator), and the
single-call answerer used by the baselines.

Questions are either multiple choice (`mcq`, TeleQnA) or open-ended (`open`, DeepSpecs).
Options are shown only at generation time, never to retrieval or the orchestrator
(as in Chat3GPP / Telco-oRAG / DeepSpecs).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from .assigner import MAX_CHARS_PER_CHUNK, Assignment
from .llm import LLM
from .retrieval import Chunk

OPEN_WORDS = 180   # answer length cap for open questions (keeps judge and runtime bounded)


# A question from either dataset
@dataclass
class Question:
    id: str
    text: str
    format: Literal["mcq", "open"]
    options: list[str] | None = None
    answer: str | None = None          # gold, never shown to the system
    answer_index: int | None = None

    # Build from a processed QA jsonl row
    @classmethod
    def from_record(cls, r: dict) -> "Question":
        return cls(r["id"], r["question"], r["format"], r.get("options"), r.get("answer"), r.get("answer_index"))

    # '1) ...' lines for the prompt
    def options_block(self) -> str:
        return "\n".join(f"{i}) {o}" for i, o in enumerate(self.options or [], 1))


# --- schemas -------------------------------------------------------------------

# Baseline / aggregator MCQ output
class MCQAnswer(BaseModel):
    reasoning: str = Field(description="At most 3 sentences")
    answer_option: int = Field(description="Number of the correct option, starting at 1")


# Baseline open output
class OpenAnswer(BaseModel):
    answer: str = Field(description=f"The answer, at most {OPEN_WORDS} words")


# Expert outputs: answer plus whether its passages covered the question
class ExpertMCQ(BaseModel):
    covered: bool = Field(description="True if your passages contain information that bears on the question")
    reasoning: str = Field(description="At most 3 sentences, citing passages as [n]")
    answer_option: int = Field(description="Your best option number, starting at 1")
    confidence: Literal["high", "medium", "low"]


class ExpertOpen(BaseModel):
    covered: bool = Field(description="True if your passages contain information that bears on the question")
    answer: str = Field(description="Your component's contribution to the answer, at most 120 words, citing passages as [n]")
    confidence: Literal["high", "medium", "low"]


# Aggregator open output
class AggregateOpen(BaseModel):
    answer: str = Field(description=f"Final answer, at most {OPEN_WORDS} words")
    disagreements: list[str] = Field(description="Points where experts contradict each other; empty if none")


# --- helpers -------------------------------------------------------------------

# Numbered, truncated passages for a prompt
def render_passages(chunks: list[Chunk]) -> str:
    out = []
    for i, c in enumerate(chunks, 1):
        body = c.text if len(c.text) <= MAX_CHARS_PER_CHUNK else c.text[:MAX_CHARS_PER_CHUNK] + " ..."
        out.append(f"[{i}] {c.context}\n{body}")
    return "\n\n".join(out)


# Question text, plus options for MCQ
def _q_block(q: Question) -> str:
    s = f"Question: {q.text}"
    if q.format == "mcq":
        s += f"\n\nOptions:\n{q.options_block()}"
    return s


# 1-based option number -> 0-based index (None if out of range)
def _opt_index(q: Question, n: int) -> int | None:
    return n - 1 if q.options and 1 <= n <= len(q.options) else None


# What a system answered
@dataclass
class Prediction:
    answer_index: int | None = None     # mcq, 0-based
    answer_text: str = ""               # open answer, or the chosen option text
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --- baseline / single-call answerer --------------------------------------------------

# Baseline prompt; passages (if any) go in system
DIRECT_SYSTEM = """You are a 3GPP (4G/5G) standards expert. Answer the question accurately.
{ctx_rule}"""


def answer_direct(llm: LLM, q: Question, chunks: list[Chunk] | None, stage: str) -> Prediction:
    # Passages or no-retrieval instruction
    if chunks:
        system = DIRECT_SYSTEM.format(ctx_rule="Use the specification passages below when they are relevant; "
                                               "otherwise rely on your own knowledge.\n\nPassages:\n\n"
                                               + render_passages(chunks))
    else:
        system = DIRECT_SYSTEM.format(ctx_rule="Use your own knowledge.")
    # MCQ: pick an option
    if q.format == "mcq":
        r = llm.structured(system=system, user=_q_block(q), schema=MCQAnswer, stage=stage, max_tokens=1500)
        idx = _opt_index(q, r.answer_option)
        return Prediction(idx, q.options[idx] if idx is not None else "", {"reasoning": r.reasoning})
    # Open: free-text answer
    r = llm.structured(system=system, user=_q_block(q) + f"\n\nAnswer in at most {OPEN_WORDS} words.",
                       schema=OpenAnswer, stage=stage, max_tokens=1500)
    return Prediction(None, r.answer)


# --- Stage 4: pseudo-experts ----------------------------------------------------------

# Expert prompt: component identity + crib sheet
EXPERT_SYSTEM = """You are a temporary expert on one 3GPP system component:
  {name} ({category}): {description}
Your knowledge for this question is the specification passages below (your crib sheet).
Answer from your component's point of view, grounded in the passages; cite them as [n].
If the passages do not bear on the question, set covered=false and give your best guess
with low confidence.

Passages:

{passages}"""


def run_expert(llm: LLM, q: Question, a: Assignment) -> dict:
    # Build the crib-sheet prompt
    c = a.component
    system = EXPERT_SYSTEM.format(name=c.name, category=c.category, description=c.description,
                                  passages=render_passages(a.chunks) if a.chunks else "(no passages found)")
    # MCQ expert: option vote
    if q.format == "mcq":
        r = llm.structured(system=system, user=_q_block(q), schema=ExpertMCQ, stage="expert", max_tokens=1500)
        idx = _opt_index(q, r.answer_option)
        return {"component": c.name, "covered": r.covered and bool(a.chunks), "confidence": r.confidence,
                "answer_index": idx, "reasoning": r.reasoning,
                "citations": [ch.citation for ch in a.chunks]}
    # Open expert: component's partial answer
    r = llm.structured(system=system, user=_q_block(q), schema=ExpertOpen, stage="expert", max_tokens=1500)
    return {"component": c.name, "covered": r.covered and bool(a.chunks), "confidence": r.confidence,
            "answer": r.answer, "citations": [ch.citation for ch in a.chunks]}


def run_experts(llm: LLM, q: Question, assignments: list[Assignment], workers: int = 4) -> list[dict]:
    # One expert per component, in parallel
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(ex.map(lambda a: run_expert(llm, q, a), assignments))


# --- Stage 5: aggregator ----------------------------------------------------------------

# Aggregator prompt
AGG_SYSTEM = """You coordinate a panel of 3GPP component experts. Each expert read only the
specification passages about their own component. Combine their reports into one answer.
Weigh experts whose passages cover the question (covered=true, higher confidence) more than
experts who are guessing. Use your own 3GPP knowledge only to resolve conflicts or gaps."""


# One line per expert for the aggregator
def _expert_reports(q: Question, experts: list[dict]) -> str:
    lines = []
    for e in experts:
        head = f"- Expert on {e['component']} (covered={e['covered']}, confidence={e['confidence']})"
        if q.format == "mcq":
            opt = e["answer_index"] + 1 if e.get("answer_index") is not None else "none"
            lines.append(f"{head}: chose option {opt}. {e['reasoning']}")
        else:
            lines.append(f"{head}: {e['answer']}")
    return "\n".join(lines)


def aggregate(llm: LLM, q: Question, experts: list[dict]) -> Prediction:
    # Question + expert reports
    user = f"{_q_block(q)}\n\nExpert reports:\n{_expert_reports(q, experts)}"
    # MCQ: final option, keep expert votes for analysis
    if q.format == "mcq":
        r = llm.structured(system=AGG_SYSTEM, user=user, schema=MCQAnswer, stage="aggregator", max_tokens=1500)
        idx = _opt_index(q, r.answer_option)
        votes = [e["answer_index"] for e in experts if e.get("answer_index") is not None]
        return Prediction(idx, q.options[idx] if idx is not None else "",
                          {"reasoning": r.reasoning, "expert_votes": votes})
    # Open: merged answer + disagreements
    r = llm.structured(system=AGG_SYSTEM, user=user + f"\n\nWrite the final answer in at most {OPEN_WORDS} words.",
                       schema=AggregateOpen, stage="aggregator", max_tokens=2000)
    return Prediction(None, r.answer, {"disagreements": r.disagreements})
