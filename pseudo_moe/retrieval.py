"""Stage 2: broad ("naive") retrieval over the LanceDB index.

Wraps the hybrid search in Embeddings/Embed.py, loading the embedder once and
returning typed Chunk objects. The DB location comes from Settings.db_path
(env PSEUDO_MOE_DB).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

from Embeddings import Embed


# One retrieved spec chunk
@dataclass
class Chunk:
    id: str
    spec: str
    version: str
    release: int
    clause: str
    clause_title: str
    section_path: str
    context: str          # header prepended at embed time (spec | clause path)
    text: str
    source_file: str
    page_start: int
    page_end: int
    score: float = 0.0
    matched_by: list[str] = field(default_factory=list)
    vector: list[float] | None = field(default=None, repr=False)   # normalised doc embedding

    # e.g. 'TS 23.501 v18.12.0 §5.2'
    @property
    def citation(self) -> str:
        return f"TS {self.spec} v{self.version} §{self.clause}"

    # Build from an Embed.hybrid_search result
    @classmethod
    def from_hit(cls, entry: dict) -> "Chunk":
        h = entry["hit"]
        return cls(id=h["id"], spec=h["spec"], version=h["version"], release=h["release"],
                   clause=h["clause"], clause_title=h["clause_title"], section_path=h["section_path"],
                   context=h["context"], text=h["text"], source_file=h["source_file"],
                   page_start=h["page_start"], page_end=h["page_end"],
                   score=entry["score"], matched_by=list(entry["via"]),
                   vector=list(h["vector"]) if h.get("vector") is not None else None)

    def brief(self) -> dict:
        """Trace-friendly summary (no text, no vector)."""
        return {"id": self.id, "citation": self.citation, "score": round(self.score, 5),
                "matched_by": self.matched_by, "context": self.context}


# Loads the embedder and table once; used by Stages 2 and 3
class Retriever:
    def __init__(self, db_path: str | Path, device: str = "auto"):
        # Check the index exists before the 8 GB model load
        self.db_path = Path(db_path).expanduser().resolve()
        if not (self.db_path / Embed.META_FILE).exists():
            raise FileNotFoundError(
                f"No index at {self.db_path} (missing {Embed.META_FILE}). "
                "Set PSEUDO_MOE_DB to the directory holding chunks.lance/ and index_meta.json.")
        self.meta, self.preset, self.model, self.tbl = Embed.load_search_model(self.db_path, device)
        self._lock = threading.Lock()   # the embedder (MPS/CUDA) is not safe to call from parallel threads

    def search(self, query: str, k: int = 100, *, spec: list[str] | None = None,
               release: list[int] | None = None, clause: str | None = None,
               hybrid: bool = True) -> list[Chunk]:
        # Filters to a LanceDB where-clause, then hybrid (dense + BM25) search
        where = Embed.build_where_from(spec, release, clause)
        with self._lock:
            ranked = Embed.hybrid_search(self.tbl, self.model, self.meta, self.preset, query,
                                         pool=max(k * 2, 20), where=where, hybrid=hybrid)
        # Keep the top k
        return [Chunk.from_hit(e) for e in ranked[:k]]

    def embed_queries(self, texts: list[str], instruction: str | None = None):
        """Normalised query-side embeddings (numpy, shape [n, dim]). Qwen3 embeddings are
        instruction-aware: pass a task instruction or reuse the index's query prompt."""
        prompt = (f"Instruct: {instruction}\nQuery: " if instruction
                  else self.meta.get("query_prompt", self.preset.query_prompt))
        with self._lock:
            return Embed.encode(self.model, [prompt + t for t in texts], batch_size=8)
