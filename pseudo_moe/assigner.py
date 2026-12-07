"""Stage 3: filter the broad retrieval (~100 chunks) to ~5 chunks per component.

Per the whiteboard, relevance to a component is judged from the component's
*description* (by embedding similarity + an LLM), never from chunk metadata.

  1. Pre-filter (cheap): embed "name: description" with the query-side instruction and
     rank the pool by cosine similarity to each chunk's stored embedding. Keep the top
     `candidates` per component.
  2. LLM judge: one call per component scores each candidate 0-3 for usefulness to an
     expert on that component answering the question. Calls run in parallel.
  3. Fallback: if fewer than `min_good` candidates score >= 2, run a targeted search
     (query + component name + description), judge those too, and merge.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from .llm import LLM
from .orchestrator import IdentifiedComponent
from .retrieval import Chunk, Retriever

# Embedding instruction for component descriptions
COMPONENT_INSTRUCTION = ("Given a 3GPP system component and its description, retrieve specification "
                         "passages that specify this component's behaviour")
MAX_CHARS_PER_CHUNK = 1500   # bound prompt size; chunks are <=512 tokens anyway


# LLM judge output schema
class ChunkScore(BaseModel):
    index: int = Field(description="Candidate number as shown, e.g. 3 for [3]")
    relevance: int = Field(description="0 = unrelated, 1 = mentions it, 2 = useful, 3 = directly answers for this component")


class ChunkJudgement(BaseModel):
    scores: list[ChunkScore]


# Judge prompt (fixed, so it is cached)
JUDGE_SYSTEM = """You select specification passages for a domain expert.
The expert is responsible for exactly one 3GPP system component and will answer one
question using only the passages you select. Score every candidate passage:
  3 = directly specifies what this component does for the question
  2 = useful background on this component for the question
  1 = mentions the component but does not help with the question
  0 = unrelated to this component or the question
Judge by the component's description and the passage content. Return a score for every candidate."""


# Stage 3 result for one component
@dataclass
class Assignment:
    component: IdentifiedComponent
    chunks: list[Chunk]
    scores: list[int]
    used_fallback: bool = False
    candidates: list[dict] = field(default_factory=list)   # trace: all judged candidates

    def to_trace(self) -> dict:
        return {"component": self.component.name, "used_fallback": self.used_fallback,
                "selected": [{"citation": c.citation, "relevance": s, "id": c.id}
                             for c, s in zip(self.chunks, self.scores)],
                "candidates": self.candidates}


# Numbered candidate list for the judge prompt
def _render_candidates(chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        body = c.text if len(c.text) <= MAX_CHARS_PER_CHUNK else c.text[:MAX_CHARS_PER_CHUNK] + " ..."
        parts.append(f"[{i}] {c.context}\n{body}")
    return "\n\n".join(parts)


# Chunk embeddings as a matrix, embedding any that lack a stored vector
def _chunk_matrix(chunks: list[Chunk], retriever: Retriever) -> np.ndarray:
    missing = [i for i, c in enumerate(chunks) if c.vector is None]
    if missing:   # FTS-only rows may lack vectors: embed their stored text document-side
        from Embeddings import Embed
        with retriever._lock:
            vecs = Embed.encode(retriever.model, [f"{chunks[i].context}\n\n{chunks[i].text}" for i in missing], 8)
        for i, v in zip(missing, vecs):
            chunks[i].vector = list(v)
    return np.asarray([c.vector for c in chunks], dtype="float32")


def prefilter(components: list[IdentifiedComponent], chunks: list[Chunk], retriever: Retriever,
              query: str, candidates: int) -> list[list[tuple[Chunk, float]]]:
    """Top `candidates` chunks per component by cosine(component description, chunk)."""
    if not chunks or not components:
        return [[] for _ in components]
    # Cosine of each component description against every chunk
    mat = _chunk_matrix(chunks, retriever)
    texts = [f"{c.name} ({c.category}): {c.description}. Question context: {query}" for c in components]
    qv = retriever.embed_queries(texts, COMPONENT_INSTRUCTION)
    sims = qv @ mat.T
    out = []
    # Top candidates per component
    for row in sims:
        order = np.argsort(-row)[:candidates]
        out.append([(chunks[j], float(row[j])) for j in order])
    return out


def judge(llm: LLM, query: str, comp: IdentifiedComponent, cands: list[Chunk]) -> list[int]:
    # Ask the LLM to score each candidate
    if not cands:
        return []
    user = (f"Component: {comp.name} ({comp.category}): {comp.description}\n"
            f"Question: {query}\n\nCandidate passages:\n\n{_render_candidates(cands)}")
    res = llm.structured(system=JUDGE_SYSTEM, user=user, schema=ChunkJudgement,
                         stage="assigner.judge", max_tokens=1500)
    # Map scores back to candidates; ignore bad indices, clamp to 0-3
    scores = [0] * len(cands)
    for s in res.scores:
        if 1 <= s.index <= len(cands):
            scores[s.index - 1] = max(0, min(3, int(s.relevance)))
    return scores


def assign(query: str, components: list[IdentifiedComponent], chunks: list[Chunk], llm: LLM,
           retriever: Retriever, *, per_component: int = 5, candidates: int = 10, min_good: int = 2,
           release: list[int] | None = None, workers: int = 4) -> list[Assignment]:
    # Pre-filter all components in one embedding call
    pre = prefilter(components, chunks, retriever, query, candidates)

    # Per component: judge, maybe fall back, keep the best
    def work(i: int) -> Assignment:
        comp = components[i]
        cands = [c for c, _ in pre[i]]
        sims = {c.id: s for c, s in pre[i]}
        scores = judge(llm, query, comp, cands)
        used_fb = False
        # Fallback: targeted search when too few good candidates
        if sum(s >= 2 for s in scores) < min_good:
            seen = {c.id for c in cands}
            extra = [c for c in retriever.search(f"{comp.name}: {comp.description}. {query}", k=candidates,
                                                 release=release) if c.id not in seen]
            if extra:
                used_fb = True
                scores += judge(llm, query, comp, extra)
                cands += extra
        # Rank by score, then cosine; keep up to per_component with score >= 1
        ranked = sorted(range(len(cands)), key=lambda j: (-scores[j], -sims.get(cands[j].id, 0.0)))
        keep = [j for j in ranked if scores[j] >= 1][:per_component]
        return Assignment(
            component=comp, chunks=[cands[j] for j in keep], scores=[scores[j] for j in keep],
            used_fallback=used_fb,
            candidates=[{"citation": c.citation, "relevance": s, "cosine": round(sims.get(c.id, 0.0), 4)}
                        for c, s in zip(cands, scores)])

    # Components run in parallel
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(ex.map(work, range(len(components))))
