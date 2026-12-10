"""LLM-as-judge for open-ended questions (DeepSpecs real-world QA).

1. Pairwise win rate vs. the no-retrieval answer (as DeepSpecs does vs. its base model):
   the judge sees the question, the reference answer and two answers, and picks A, B or tie.
   Every pair is judged twice with the order swapped; win = 1, tie = 0.5, loss = 0, averaged.
2. Rubric score 0-5 for each answer's correctness against the reference.
3. Head-to-head: Pseudo-MoE vs. RAG-25 directly, same pairwise prompt and both orders. More sensitive
   than comparing two win rates against No-RAG.

The judge here is the same local Qwen that generates the answers (DeepSpecs used GPT-4o);
self-preference bias applies equally to all systems but must be stated in the report.
"""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Systems compared pairwise against norag, and all systems with open answers
log = logging.getLogger("eval")
SYSTEMS_VS_BASE = ["rag5", "rag10", "rag25", "pmoe"]
ALL_OPEN_SYSTEMS = ["norag", "rag5", "rag10", "rag25", "pmoe"]
HEAD_TO_HEAD = [("pmoe", "rag25")]     # (system, opponent), kind "h2h"


# Judge output schemas
class PairVerdict(BaseModel):
    reasoning: str = Field(description="At most 3 sentences")
    winner: Literal["A", "B", "tie"]


class RubricScore(BaseModel):
    reasoning: str = Field(description="At most 2 sentences")
    score: int = Field(description="0-5")


# Pairwise prompt
PAIR_SYSTEM = """You are an expert 3GPP/telecom engineer grading answers to a technical question.
You are given the question, a reference answer written by a human expert, and two candidate
answers. Decide which candidate answers the question better: technically correct and consistent
with the reference, covering its key points, without errors. Length alone is not quality.
Answer "tie" only if they are equally good."""

# Rubric prompt
RUBRIC_SYSTEM = """You are an expert 3GPP/telecom engineer grading an answer against a reference answer.
Score 0-5: 5 = fully correct and covers all key points of the reference; 4 = correct, minor
omissions; 3 = mostly correct, some gaps; 2 = partially correct with notable errors or gaps;
1 = mostly incorrect; 0 = wrong or irrelevant."""


# (qid, system) -> open answer, skipping failed rows
def _load_answers(out: Path) -> dict[tuple[str, str], str]:
    ans = {}
    for line in (out / "results.jsonl").open():
        r = json.loads(line)
        if r.get("format") == "open" and not r.get("error"):
            ans[(r["qid"], r["system"])] = r["pred_text"]
    return ans


def run_judging(out: Path, llm, open_questions, workers: int = 4) -> None:
    # Resume: skip judgments already written
    path = out / "judgments.jsonl"
    done = set()
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            done.add((r["kind"], r["qid"], r["system"], r.get("order", "")))
    # Build the job list: pairs in both orders, plus a rubric per answer
    ans = _load_answers(out)
    lock = threading.Lock()
    jobs = []
    for q in open_questions:
        for s in SYSTEMS_VS_BASE:
            if (q.id, s) in ans and (q.id, "norag") in ans:
                for order in ("sys_first", "base_first"):
                    if ("pair", q.id, s, order) not in done:
                        jobs.append(("pair", q, s, order))
        for s, opp in HEAD_TO_HEAD:
            if (q.id, s) in ans and (q.id, opp) in ans:
                for order in ("sys_first", "base_first"):
                    if ("h2h", q.id, s, order) not in done:
                        jobs.append(("h2h", q, s, order))
        for s in ALL_OPEN_SYSTEMS:
            if (q.id, s) in ans and ("rubric", q.id, s, "") not in done:
                jobs.append(("rubric", q, s, ""))
    log.info("judging: %d calls", len(jobs))

    def one(job):
        # Run one judgment and append it
        kind, q, s, order = job
        try:
            # Pairwise: system vs. norag (pair) or vs. its head-to-head opponent (h2h), in the given order
            if kind in ("pair", "h2h"):
                base = "norag" if kind == "pair" else dict(HEAD_TO_HEAD)[s]
                a, b = (ans[(q.id, s)], ans[(q.id, base)]) if order == "sys_first" else \
                       (ans[(q.id, base)], ans[(q.id, s)])
                user = (f"Question: {q.text}\n\nReference answer: {q.answer}\n\n"
                        f"Answer A:\n{a}\n\nAnswer B:\n{b}")
                v = llm.structured(system=PAIR_SYSTEM, user=user, schema=PairVerdict, stage="judge.pair",
                                   max_tokens=1200)
                # Convert the verdict to the system's score (win 1, tie 0.5, loss 0)
                sys_label = "A" if order == "sys_first" else "B"
                value = 0.5 if v.winner == "tie" else float(v.winner == sys_label)
                rec = {"kind": kind, "qid": q.id, "system": s, "opponent": base, "order": order, "winner": v.winner,
                       "system_score": value, "reasoning": v.reasoning}
            else:
                # Rubric: score one answer 0-5
                user = f"Question: {q.text}\n\nReference answer: {q.answer}\n\nAnswer to grade:\n{ans[(q.id, s)]}"
                v = llm.structured(system=RUBRIC_SYSTEM, user=user, schema=RubricScore, stage="judge.rubric",
                                   max_tokens=1000)
                rec = {"kind": "rubric", "qid": q.id, "system": s, "order": "",
                       "score": max(0, min(5, v.score)), "reasoning": v.reasoning}
        except Exception as e:
            log.error("judge %s %s %s failed: %r", kind, q.id, s, e)
            return
        # Append under a lock (parallel workers)
        with lock:
            with path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Judge in parallel
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, jobs))
    log.info("judging done")
