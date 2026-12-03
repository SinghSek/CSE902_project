"""End-to-end driver. Stages 3-5 are not implemented yet (see CLAUDE.md).

    python -m pseudo_moe.pipeline "How does the AMF select an SMF during PDU session establishment?"
    python -m pseudo_moe.pipeline "..." --mode two_hop --no-retrieval
"""
from __future__ import annotations

import argparse
import logging
import os
from dataclasses import asdict

from .components import ComponentTable
from .config import Settings
from .llm import make_llm
from .orchestrator import identify_components
from .trace import Trace


def run(query: str, settings: Settings, *, mode: str = "single", retrieval: bool = True) -> Trace:
    table = ComponentTable.load(settings.component_table)
    llm = make_llm(settings)
    trace = Trace(query, config={k: str(v) for k, v in asdict(settings).items()} | {"mode": mode})

    with trace.stage("1_components") as rec:
        comps = identify_components(query, table, llm, max_components=settings.max_components, mode=mode)
        rec["components"] = [c.to_dict() for c in comps]

    if retrieval:
        from .retrieval import Retriever  # heavy import (torch), only when needed
        with trace.stage("2_broad_retrieval") as rec:
            chunks = Retriever(settings.db_path, settings.device).search(
                query, k=settings.broad_k, release=settings.release_filter)
            rec["chunks"] = [{"id": c.id, "citation": c.citation, "score": c.score,
                              "matched_by": c.matched_by, "context": c.context} for c in chunks]

    # TODO Stage 3: assigner.assign(chunks, comps) -> ~5 chunks per component
    # TODO Stage 4: experts.build/run per component
    # TODO Stage 5: aggregator
    trace.llm_usage = llm.usage.totals()
    return trace


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pseudo-MoE 3GPP pipeline")
    ap.add_argument("query")
    ap.add_argument("--mode", choices=["single", "two_hop"], default="single")
    ap.add_argument("--no-retrieval", action="store_true", help="Run Stage 1 only (no DB needed)")
    ap.add_argument("--release", type=int, action="append", help="Only use chunks from this release")
    ap.add_argument("--backend", choices=["ollama", "claude"], help="Override PSEUDO_MOE_BACKEND")
    ap.add_argument("--model", help="Model name for the chosen backend")
    ap.add_argument("--cache", action="store_true",
                    help="Dev: reuse saved LLM answers for identical prompts (never for evaluation)")
    ap.add_argument("--dev", action="store_true", help="Dev preset: --cache and at most 5 components")
    ap.add_argument("--max-components", type=int, help="Stage 1 cap (default 8)")
    ap.add_argument("--think", nargs="?", const="low", choices=["low", "medium", "high"],
                    help="Ollama: let Qwen reason first (default level: low; slower)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    settings = Settings()
    if args.release:
        settings.release_filter = args.release
    if args.backend:
        settings.llm_backend = args.backend
    if args.model:
        setattr(settings, "ollama_model" if settings.llm_backend == "ollama" else "claude_model", args.model)
    if args.think:
        settings.ollama_think = args.think
    if args.cache or args.dev:
        settings.llm_cache = True
    if args.dev:
        settings.max_components = 5
    if args.max_components:
        settings.max_components = args.max_components
    trace = run(args.query, settings, mode=args.mode, retrieval=not args.no_retrieval)

    print("\nComponents:")
    for c in trace.stages["1_components"]["components"]:
        flag = "" if c["in_table"] else "  [not in table]"
        print(f"  - {c['name']} ({c['category']}, {c['confidence']}): {c['reason']}{flag}")
    if "2_broad_retrieval" in trace.stages:
        chunks = trace.stages["2_broad_retrieval"]["chunks"]
        print(f"\nRetrieved {len(chunks)} chunks; top 5:")
        for ch in chunks[:5]:
            print(f"  - {ch['citation']}  {ch['context'][:100]}")
    path = trace.save(settings.trace_dir)
    print(f"\nTrace: {path}")


if __name__ == "__main__":
    main()
