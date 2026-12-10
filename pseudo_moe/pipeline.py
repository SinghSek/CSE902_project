"""End-to-end pipeline (Stages 1-5) and CLI.

    python -m pseudo_moe.pipeline --name amf_smf "How does the AMF select an SMF?"
    python -m pseudo_moe.pipeline --name x "..." --no-retrieval   # Stage 1 only
    python -m pseudo_moe.pipeline --name x "..." --dev            # cached LLM answers, 5 components

Every run is named; the trace goes to results/<name>/. Scripted runs with every parameter
stated live in runs/.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import asdict

from .answering import Prediction, Question, aggregate, run_experts
from .assigner import assign
from .components import ComponentTable
from .config import Settings, add_study_args, apply_study_args, git_state
from .llm import LLM, make_llm
from .orchestrator import IdentifiedComponent, identify_components
from .retrieval import Chunk, Retriever
from .trace import Trace


# Used when Stage 1 picks nothing
GENERALIST = IdentifiedComponent(
    "3GPP generalist", "Fallback", "General 3GPP specification knowledge relevant to the question",
    "Stage 1 returned no components", "low", False)


class PseudoMoE:
    """Holds the loaded models so many questions can be answered in one process."""

    def __init__(self, settings: Settings, llm: LLM | None = None, retriever: Retriever | None = None,
                 mode: str | None = None, workers: int = 4):
        # Load the table, LLM and embedder once
        self.s = settings
        self.table = ComponentTable.load(settings.component_table)
        self.llm = llm or make_llm(settings)
        self.retriever = retriever or Retriever(settings.db_path, settings.device)
        self.mode = mode or settings.mode
        self.workers = workers

    def answer(self, q: Question, broad: list[Chunk] | None = None) -> tuple[Prediction, Trace]:
        """Run Stages 1-5. `broad` lets a caller reuse a Stage 2 result it already has."""
        # Fresh trace; remember where this question's LLM calls start
        s = self.s
        trace = Trace(q.text, config={k: str(v) for k, v in asdict(s).items()} | {"mode": self.mode})
        n_calls = len(self.llm.usage.calls)

        # Stage 1: pick components
        with trace.stage("1_components") as rec:
            comps = identify_components(q.text, self.table, self.llm, max_components=s.max_components,
                                        mode=self.mode)
            if not comps:   # orchestrator found nothing: one generalist expert over the broad retrieval
                comps = [GENERALIST]
                rec["fallback_generalist"] = True
            rec["components"] = [c.to_dict() for c in comps]

        # Stage 2: broad retrieval (reused if the caller passes it)
        with trace.stage("2_broad_retrieval") as rec:
            if broad is None:
                broad = self.retriever.search(q.text, k=s.broad_k, release=s.release_filter)
            rec["n_chunks"] = len(broad)
            rec["top10"] = [c.brief() for c in broad[:10]]

        # Stage 3: crib sheet per component
        with trace.stage("3_assign") as rec:
            assignments = assign(q.text, comps, broad, self.llm, self.retriever,
                                 per_component=s.chunks_per_expert, candidates=s.prefilter_k,
                                 release=s.release_filter,
                                 workers=self.workers)
            rec["assignments"] = [a.to_trace() for a in assignments]

        # Stage 4: pseudo-experts
        with trace.stage("4_experts") as rec:
            experts = run_experts(self.llm, q, assignments, workers=self.workers)
            rec["experts"] = experts

        # Stage 5: aggregate
        with trace.stage("5_aggregate") as rec:
            pred = aggregate(self.llm, q, experts)
            rec["prediction"] = pred.to_dict()

        # LLM usage for this question only
        calls = self.llm.usage.calls[n_calls:]
        trace.llm_usage = {"calls": len(calls), "cached_calls": sum(c.cached for c in calls),
                           "input_tokens": sum(c.input_tokens for c in calls),
                           "output_tokens": sum(c.output_tokens for c in calls)}
        return pred, trace


def main(argv: list[str] | None = None) -> None:
    # Arguments: run name, dev switches, study parameters
    ap = argparse.ArgumentParser(description="Pseudo-MoE 3GPP pipeline")
    ap.add_argument("query")
    ap.add_argument("--name", required=True,
                    help="Run name; the trace is saved under results/<name>/ (no anonymous runs)")
    ap.add_argument("--no-retrieval", action="store_true", help="Run Stage 1 only (no DB needed)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel LLM calls in Stages 3-4")
    ap.add_argument("--cache", action="store_true",
                    help="Dev: reuse saved LLM answers for identical prompts (never for evaluation)")
    ap.add_argument("--dev", action="store_true", help="Dev preset: --cache and at most 5 components")
    add_study_args(ap, required=False)
    args = ap.parse_args(argv)
    if not args.name.strip() or "/" in args.name:
        ap.error("--name must be a non-empty name without '/'")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Settings: defaults, then dev preset, then explicit flags
    settings = Settings()
    if args.cache or args.dev:
        settings.llm_cache = True
    if args.dev:
        settings.max_components = 5
    apply_study_args(settings, args)      # explicit flags win over --dev

    # Run Stage 1 only, or the full pipeline
    q = Question(id="cli", text=args.query, format="open")
    if args.no_retrieval:
        llm = make_llm(settings)
        trace = Trace(q.text, config={k: str(v) for k, v in asdict(settings).items()})
        with trace.stage("1_components") as rec:
            comps = identify_components(q.text, ComponentTable.load(settings.component_table), llm,
                                        max_components=settings.max_components, mode=settings.mode)
            rec["components"] = [c.to_dict() for c in comps]
        trace.llm_usage = llm.usage.totals()
    else:
        t0 = time.perf_counter()
        _, trace = PseudoMoE(settings, workers=args.workers).answer(q)
        trace.stages["total_seconds"] = {"seconds": round(time.perf_counter() - t0, 1)}

    # Print components, crib sheets, answer
    print("\nComponents:")
    for c in trace.stages["1_components"]["components"]:
        flag = "" if c["in_table"] else "  [not in table]"
        print(f"  - {c['name']} ({c['category']}, {c['confidence']}): {c['reason']}{flag}")
    if "3_assign" in trace.stages:
        print("\nCrib sheets:")
        for a in trace.stages["3_assign"]["assignments"]:
            fb = " (fallback search)" if a["used_fallback"] else ""
            print(f"  - {a['component']}: {', '.join(x['citation'] for x in a['selected']) or 'none'}{fb}")
        print("\nAnswer:\n" + trace.stages["5_aggregate"]["prediction"]["answer_text"])
        dis = trace.stages["5_aggregate"]["prediction"]["detail"].get("disagreements")
        if dis:
            print("\nExpert disagreements:\n" + "\n".join(f"  - {d}" for d in dis))
        print("\nStage times: " + ", ".join(f"{k}={v['seconds']}s" for k, v in trace.stages.items()))
    # Save the trace under results/<name>/ with run metadata
    trace.config |= {"run_name": args.name, "no_retrieval": str(args.no_retrieval),
                     "workers": str(args.workers), "git": git_state()}
    path = trace.save(settings.trace_dir / args.name)
    print(f"\nTrace: {path}")


if __name__ == "__main__":
    main()
