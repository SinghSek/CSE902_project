"""Overnight evaluation: Pseudo-MoE vs. baselines on TeleQnA Rel-18 (MCQ) and DeepSpecs
real-world QA (open), then pairwise judging and the IEEE report.

Systems
  norag   Qwen with no retrieval
  rag5    naive RAG: top-5 chunks of the Stage 2 hybrid retrieval
  rag25   naive RAG with the same chunk budget as Pseudo-MoE (5 chunks x 5 experts)
  pmoe    the full pipeline (Stages 1-5)

Every study is named and every parameter is a required flag: no defaults, no env vars. Run it
through a script in runs/ (e.g. `bash runs/overnight.sh`), which states each value.

Results go to results/<name>/. results.jsonl gets one line per (question, system), so the run
can be stopped and resumed: finished pairs are skipped. The first run writes study.json with
the study's parameters; a later run under the same name with different parameters is refused,
so one directory never mixes two configurations. Each invocation is appended to
invocations.jsonl (time, argv, git commit).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pseudo_moe.answering import Question, answer_direct  # noqa: E402
from pseudo_moe.config import Settings, add_study_args, apply_study_args, git_state  # noqa: E402
from pseudo_moe.llm import make_llm  # noqa: E402
from pseudo_moe.pipeline import PseudoMoE  # noqa: E402
from pseudo_moe.retrieval import Retriever  # noqa: E402

# Data files and systems
QA = REPO / "cse902_project_QAData" / "processed"
MCQ_FILE = QA / "telco_orag" / "3gpp_standard_rel18.jsonl"     # = chat3gpp/teleqna_rel18.jsonl (same 780)
OPEN_FILE = QA / "deepspecs" / "real_world_qa.jsonl"
BASELINES = ["norag", "rag5", "rag10", "rag25"]
RAG_K = {"rag5": 5, "rag10": 10, "rag25": 25}   # chunks given to each naive-RAG baseline
log = logging.getLogger("eval")


def load_sample(path: Path, n: int, seed: int) -> list[Question]:
    # Seeded shuffle; first n rows (smaller n = prefix of larger n)
    rows = [json.loads(l) for l in path.open()]
    random.Random(seed).shuffle(rows)
    return [Question.from_record(r) for r in rows[:n]]


def interleave(a: list, b: list) -> list:
    """a0, a1, a2, b0, a3, a4, a5, b1, ...: keeps the open/MCQ ratio even if the run is cut short."""
    # How many MCQ per open question
    out, ratio = [], max(1, round(len(a) / max(1, len(b))))
    ia = ib = 0
    while ia < len(a) or ib < len(b):
        for _ in range(ratio):
            if ia < len(a):
                out.append(a[ia]); ia += 1
        if ib < len(b):
            out.append(b[ib]); ib += 1
    return out


# Append-only results file; tracks finished (qid, system) pairs
class Store:
    def __init__(self, path: Path):
        # Load finished pairs (errors are retried)
        self.path = path
        self.lock = threading.Lock()
        self.done: set[tuple[str, str]] = set()
        if path.exists():
            for line in path.open():
                try:
                    r = json.loads(line)
                    if not r.get("error"):
                        self.done.add((r["qid"], r["system"]))
                except json.JSONDecodeError:
                    pass

    def add(self, rec: dict) -> None:
        # Append one record
        with self.lock:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            if not rec.get("error"):
                self.done.add((rec["qid"], rec["system"]))


# MCQ correctness; open answers are judged later
def score(q: Question, pred) -> dict:
    if q.format == "mcq":
        return {"correct": pred.answer_index == q.answer_index}
    return {}


# Ollama server URL from OLLAMA_HOST (machine-specific, like the DB path), default localhost:11434
def ollama_url() -> str:
    host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    return host if host.startswith("http") else f"http://{host}"


# Ollama health check
def ollama_alive() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(f"{ollama_url()}/api/version", timeout=3)
        return True
    except Exception:
        return False


# Block until Ollama answers (it may restart mid-run)
def wait_for_ollama(max_wait: int = 600) -> None:
    t0 = time.time()
    while not ollama_alive():
        if time.time() - t0 > max_wait:
            raise RuntimeError("Ollama server unreachable")
        log.warning("Ollama unreachable; waiting...")
        time.sleep(15)


def run_baselines(questions, llm, retriever, settings, store, broad_cache, workers):
    # All baselines for one question
    def one(q: Question):
        for system in BASELINES:
            if (q.id, system) in store.done:
                continue
            t0 = time.perf_counter()
            try:
                wait_for_ollama()
                chunks = None
                # RAG baselines share one broad retrieval per question
                if system != "norag":
                    if q.id not in broad_cache:
                        broad_cache[q.id] = retriever.search(q.text, k=settings.broad_k,
                                                             release=settings.release_filter)
                    chunks = broad_cache[q.id][: RAG_K[system]]
                # Answer and record
                pred = answer_direct(llm, q, chunks, stage=f"baseline.{system}")
                rec = {"qid": q.id, "format": q.format, "system": system, **score(q, pred),
                       "pred_index": pred.answer_index, "pred_text": pred.answer_text,
                       "gold_index": q.answer_index, "gold_text": q.answer,
                       "chunks": [c.citation for c in chunks] if chunks else [],
                       "seconds": round(time.perf_counter() - t0, 2)}
            # Record the failure so it is retried next run
            except Exception as e:
                rec = {"qid": q.id, "format": q.format, "system": system, "error": repr(e),
                       "tb": traceback.format_exc()[-1500:], "seconds": round(time.perf_counter() - t0, 2)}
                log.error("baseline %s %s failed: %r", system, q.id, e)
            store.add(rec)

    # Questions in parallel
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, questions), 1):
            if i % 10 == 0:
                log.info("baselines: %d/%d questions", i, len(questions))


def run_pmoe(questions, pmoe: PseudoMoE, store, broad_cache, deadline: datetime, out: Path):
    # Traces go under results/<name>/traces/
    traces = out / "traces"
    traces.mkdir(exist_ok=True)
    for i, q in enumerate(questions, 1):
        # Skip finished questions; stop at the deadline
        if (q.id, "pmoe") in store.done:
            continue
        if datetime.now() >= deadline:
            log.warning("deadline reached; stopping Pseudo-MoE after %d questions", i - 1)
            return
        t0 = time.perf_counter()
        try:
            wait_for_ollama()
            # Run the pipeline (reusing the baseline retrieval) and save its trace
            pred, trace = pmoe.answer(q, broad=broad_cache.get(q.id))
            tpath = traces / f"{q.id.replace(':', '_')}.json"
            tpath.write_text(json.dumps({"query": trace.query, "stages": trace.stages,
                                         "llm_usage": trace.llm_usage}, ensure_ascii=False, default=str))
            # Summarise the trace into one results record
            comps = trace.stages["1_components"]["components"]
            assigns = trace.stages["3_assign"]["assignments"]
            rec = {"qid": q.id, "format": q.format, "system": "pmoe", **score(q, pred),
                   "pred_index": pred.answer_index, "pred_text": pred.answer_text,
                   "gold_index": q.answer_index, "gold_text": q.answer,
                   "components": [c["name"] for c in comps],
                   "n_components": len(comps),
                   "fallbacks": sum(a["used_fallback"] for a in assigns),
                   "chunks": sorted({x["citation"] for a in assigns for x in a["selected"]}),
                   "n_unique_chunks": len({x["id"] for a in assigns for x in a["selected"]}),
                   "expert_votes": pred.detail.get("expert_votes"),
                   "disagreements": pred.detail.get("disagreements"),
                   "stage_seconds": {k: v["seconds"] for k, v in trace.stages.items()},
                   "llm_usage": trace.llm_usage,
                   "seconds": round(time.perf_counter() - t0, 2)}
            log.info("pmoe %d/%d %s %.0fs %s", i, len(questions), q.id, rec["seconds"],
                     ("correct" if rec.get("correct") else "wrong") if q.format == "mcq" else "open")
        # Record the failure so it is retried next run
        except Exception as e:
            rec = {"qid": q.id, "format": q.format, "system": "pmoe", "error": repr(e),
                   "tb": traceback.format_exc()[-1500:], "seconds": round(time.perf_counter() - t0, 2)}
            log.error("pmoe %s failed: %r", q.id, e)
        store.add(rec)


# Flags that define what a study measures (not how or when it runs).
# The DB path is left out (it differs between machines); invocations.jsonl still records it.
STUDY_KEYS = ["n_mcq", "n_open", "seed", "components", "backend", "model", "think", "num_ctx",
              "effort", "mode", "max_components", "broad_k", "chunks_per_expert", "prefilter_k", "release"]
# Parameters added after a study was recorded: their value before they were configurable
LEGACY_DEFAULTS = {"prefilter_k": 10}


def check_study(out: Path, settings: Settings, args) -> None:
    """Write study.json on the first run; refuse to add results to a study with other parameters."""
    # Parameters that define this study
    study = {k: getattr(args, k) for k in STUDY_KEYS}
    study["release"] = settings.release_filter        # [] ("all") and None both mean no filter
    # Existing study: parameters must match
    path = out / "study.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get(k, LEGACY_DEFAULTS.get(k)), study[k]) for k in STUDY_KEYS
                if old.get(k, LEGACY_DEFAULTS.get(k)) != study[k]}
        if diff:
            sys.exit(f"results/{args.name} was run with other parameters (old, new): {diff}\n"
                     f"Use a new --name for a new study.")
    # New study (or one from before study.json): record them
    else:
        if (out / "results.jsonl").exists():
            log.warning("results/%s has results but no study.json (run before parameters were recorded); "
                        "recording the current parameters now. Check them against config.json.", args.name)
        path.write_text(json.dumps(study, indent=2))


def main() -> None:
    # Arguments: run, study parameters (all required), steps
    ap = argparse.ArgumentParser(description="Pseudo-MoE evaluation. Use a script in runs/.")
    run = ap.add_argument_group("run (all required)")
    run.add_argument("--name", required=True, help="Study name; output goes to results/<name>/")
    run.add_argument("--n-mcq", type=int, required=True)
    run.add_argument("--n-open", type=int, required=True)
    run.add_argument("--seed", type=int, required=True, help="Sampling seed for the questions")
    run.add_argument("--deadline", required=True, help="HH:MM local; Pseudo-MoE starts no new question after it")
    run.add_argument("--workers", type=int, required=True, help="Parallel LLM calls (match OLLAMA_NUM_PARALLEL)")
    add_study_args(ap, required=True)
    steps = ap.add_argument_group("steps")
    steps.add_argument("--skip-baselines", action="store_true")
    steps.add_argument("--skip-pmoe", action="store_true")
    steps.add_argument("--no-judge", action="store_true")
    steps.add_argument("--no-report", action="store_true")
    steps.add_argument("--retry-errors-only", action="store_true",
                       help="Pseudo-MoE: only redo questions whose earlier attempt failed (baselines always "
                            "redo only missing/failed pairs)")
    args = ap.parse_args()
    if not args.name.strip() or "/" in args.name:
        ap.error("--name must be a non-empty name without '/'")

    # Output directory and logging
    out = REPO / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(out / "run.log"), logging.StreamHandler()])
    for noisy in ("httpx", "httpcore", "sentence_transformers", "transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Deadline: next occurrence of HH:MM
    hh, mm = map(int, args.deadline.split(":"))
    now = datetime.now()
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)

    # Settings from flags; guard and log the study
    settings = apply_study_args(Settings(), args)
    settings.llm_cache = False                     # evaluation always calls the model fresh
    check_study(out, settings, args)
    git = git_state()
    with (out / "invocations.jsonl").open("a") as f:
        f.write(json.dumps({"time": now.isoformat(timespec="seconds"), "argv": sys.argv, "git": git}) + "\n")
    if git["dirty"]:
        log.warning("working tree has uncommitted changes; commit %s does not fully describe this run",
                    git["commit"][:8])
    # Question sample and run config
    mcq = load_sample(MCQ_FILE, args.n_mcq, args.seed)
    opn = load_sample(OPEN_FILE, args.n_open, args.seed)
    order = interleave(mcq, opn)
    (out / "sample.json").write_text(json.dumps({"seed": args.seed, "mcq": [q.id for q in mcq],
                                                 "open": [q.id for q in opn], "order": [q.id for q in order]}))
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(settings).items()} |
                                                {"args": vars(args), "deadline": deadline.isoformat(), "git": git}, indent=2))
    log.info("sample: %d MCQ + %d open; Pseudo-MoE deadline %s", len(mcq), len(opn), deadline)

    # Load models once
    store = Store(out / "results.jsonl")
    wait_for_ollama()
    llm = make_llm(settings)
    retriever = Retriever(settings.db_path, settings.device)
    broad_cache: dict = {}

    # Baselines
    if not args.skip_baselines:
        t0 = time.time()
        run_baselines(order, llm, retriever, settings, store, broad_cache, args.workers)
        log.info("baselines done in %.1f min", (time.time() - t0) / 60)
    # Pseudo-MoE (optionally only the questions that failed before)
    if not args.skip_pmoe:
        pmoe = PseudoMoE(settings, llm=llm, retriever=retriever, workers=args.workers)
        pm_order = order
        if args.retry_errors_only:
            tried = {json.loads(l)["qid"] for l in (out / "results.jsonl").open()
                     if '"pmoe"' in l and json.loads(l)["system"] == "pmoe"}
            pm_order = [q for q in order if q.id in tried]
        run_pmoe(pm_order, pmoe, store, broad_cache, deadline, out)
        log.info("Pseudo-MoE phase finished")
    # Token usage
    usage_file = out / ("llm_usage_retry.json" if args.retry_errors_only else "llm_usage.json")
    usage_file.write_text(json.dumps(llm.usage.totals(), indent=2))

    # Judge and report
    if not args.no_judge:
        from judge import run_judging
        run_judging(out, llm, opn, workers=args.workers)
    if not args.no_report:
        from make_report import build_report
        build_report(out, REPO / "report")
    log.info("ALL DONE")


if __name__ == "__main__":
    main()
