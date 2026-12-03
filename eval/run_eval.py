"""Overnight evaluation: Pseudo-MoE vs. baselines on TeleQnA Rel-18 (MCQ) and DeepSpecs
real-world QA (open), then pairwise judging and the IEEE report.

Systems
  norag   Qwen with no retrieval
  rag5    naive RAG: top-5 chunks of the Stage 2 hybrid retrieval
  rag25   naive RAG with the same chunk budget as Pseudo-MoE (5 chunks x 5 experts)
  pmoe    the full pipeline (Stages 1-5)

Results are appended to <out>/results.jsonl, one line per (question, system), so the run
can be stopped and resumed (`--resume` is the default: finished pairs are skipped).

    python eval/run_eval.py --out results/overnight --n-mcq 100 --n-open 30 --deadline 06:00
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
from pseudo_moe.config import Settings  # noqa: E402
from pseudo_moe.llm import make_llm  # noqa: E402
from pseudo_moe.pipeline import PseudoMoE  # noqa: E402
from pseudo_moe.retrieval import Retriever  # noqa: E402

QA = REPO / "cse902_project_QAData" / "processed"
MCQ_FILE = QA / "telco_orag" / "3gpp_standard_rel18.jsonl"     # = chat3gpp/teleqna_rel18.jsonl (same 780)
OPEN_FILE = QA / "deepspecs" / "real_world_qa.jsonl"
BASELINES = ["norag", "rag5", "rag25"]
log = logging.getLogger("eval")


def load_sample(path: Path, n: int, seed: int) -> list[Question]:
    rows = [json.loads(l) for l in path.open()]
    random.Random(seed).shuffle(rows)
    return [Question.from_record(r) for r in rows[:n]]


def interleave(a: list, b: list) -> list:
    """a0, a1, a2, b0, a3, a4, a5, b1, ...: keeps the open/MCQ ratio even if the run is cut short."""
    out, ratio = [], max(1, round(len(a) / max(1, len(b))))
    ia = ib = 0
    while ia < len(a) or ib < len(b):
        for _ in range(ratio):
            if ia < len(a):
                out.append(a[ia]); ia += 1
        if ib < len(b):
            out.append(b[ib]); ib += 1
    return out


class Store:
    def __init__(self, path: Path):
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
        with self.lock:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            if not rec.get("error"):
                self.done.add((rec["qid"], rec["system"]))


def score(q: Question, pred) -> dict:
    if q.format == "mcq":
        return {"correct": pred.answer_index == q.answer_index}
    return {}


def ollama_alive() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=3)
        return True
    except Exception:
        return False


def wait_for_ollama(max_wait: int = 600) -> None:
    t0 = time.time()
    while not ollama_alive():
        if time.time() - t0 > max_wait:
            raise RuntimeError("Ollama server unreachable")
        log.warning("Ollama unreachable; waiting...")
        time.sleep(15)


def run_baselines(questions, llm, retriever, settings, store, broad_cache, workers):
    def one(q: Question):
        for system in BASELINES:
            if (q.id, system) in store.done:
                continue
            t0 = time.perf_counter()
            try:
                wait_for_ollama()
                chunks = None
                if system != "norag":
                    if q.id not in broad_cache:
                        broad_cache[q.id] = retriever.search(q.text, k=settings.broad_k,
                                                             release=settings.release_filter)
                    chunks = broad_cache[q.id][: 5 if system == "rag5" else 25]
                pred = answer_direct(llm, q, chunks, stage=f"baseline.{system}")
                rec = {"qid": q.id, "format": q.format, "system": system, **score(q, pred),
                       "pred_index": pred.answer_index, "pred_text": pred.answer_text,
                       "gold_index": q.answer_index, "gold_text": q.answer,
                       "chunks": [c.citation for c in chunks] if chunks else [],
                       "seconds": round(time.perf_counter() - t0, 2)}
            except Exception as e:
                rec = {"qid": q.id, "format": q.format, "system": system, "error": repr(e),
                       "tb": traceback.format_exc()[-1500:], "seconds": round(time.perf_counter() - t0, 2)}
                log.error("baseline %s %s failed: %r", system, q.id, e)
            store.add(rec)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, questions), 1):
            if i % 10 == 0:
                log.info("baselines: %d/%d questions", i, len(questions))


def run_pmoe(questions, pmoe: PseudoMoE, store, broad_cache, deadline: datetime, out: Path):
    traces = out / "traces"
    traces.mkdir(exist_ok=True)
    for i, q in enumerate(questions, 1):
        if (q.id, "pmoe") in store.done:
            continue
        if datetime.now() >= deadline:
            log.warning("deadline reached; stopping Pseudo-MoE after %d questions", i - 1)
            return
        t0 = time.perf_counter()
        try:
            wait_for_ollama()
            pred, trace = pmoe.answer(q, broad=broad_cache.get(q.id))
            tpath = traces / f"{q.id.replace(':', '_')}.json"
            tpath.write_text(json.dumps({"query": trace.query, "stages": trace.stages,
                                         "llm_usage": trace.llm_usage}, ensure_ascii=False, default=str))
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
        except Exception as e:
            rec = {"qid": q.id, "format": q.format, "system": "pmoe", "error": repr(e),
                   "tb": traceback.format_exc()[-1500:], "seconds": round(time.perf_counter() - t0, 2)}
            log.error("pmoe %s failed: %r", q.id, e)
        store.add(rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "overnight"))
    ap.add_argument("--n-mcq", type=int, default=100)
    ap.add_argument("--n-open", type=int, default=30)
    ap.add_argument("--seed", type=int, default=902)
    ap.add_argument("--deadline", default="06:00", help="HH:MM local; Pseudo-MoE starts no new question after it")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--skip-pmoe", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--retry-errors-only", action="store_true",
                    help="Pseudo-MoE: only redo questions whose earlier attempt failed (baselines always "
                         "redo only missing/failed pairs)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(out / "run.log"), logging.StreamHandler()])
    for noisy in ("httpx", "httpcore", "sentence_transformers", "transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    hh, mm = map(int, args.deadline.split(":"))
    now = datetime.now()
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)

    settings = Settings()
    settings.release_filter = [18]
    settings.llm_cache = False                     # evaluation always calls the model fresh
    mcq = load_sample(MCQ_FILE, args.n_mcq, args.seed)
    opn = load_sample(OPEN_FILE, args.n_open, args.seed)
    order = interleave(mcq, opn)
    (out / "sample.json").write_text(json.dumps({"seed": args.seed, "mcq": [q.id for q in mcq],
                                                 "open": [q.id for q in opn], "order": [q.id for q in order]}))
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(settings).items()} |
                                                {"args": vars(args), "deadline": deadline.isoformat()}, indent=2))
    log.info("sample: %d MCQ + %d open; Pseudo-MoE deadline %s", len(mcq), len(opn), deadline)

    store = Store(out / "results.jsonl")
    wait_for_ollama()
    llm = make_llm(settings)
    retriever = Retriever(settings.db_path, settings.device)
    broad_cache: dict = {}

    if not args.skip_baselines:
        t0 = time.time()
        run_baselines(order, llm, retriever, settings, store, broad_cache, args.workers)
        log.info("baselines done in %.1f min", (time.time() - t0) / 60)
    if not args.skip_pmoe:
        pmoe = PseudoMoE(settings, llm=llm, retriever=retriever, workers=args.workers)
        pm_order = order
        if args.retry_errors_only:
            tried = {json.loads(l)["qid"] for l in (out / "results.jsonl").open()
                     if '"pmoe"' in l and json.loads(l)["system"] == "pmoe"}
            pm_order = [q for q in order if q.id in tried]
        run_pmoe(pm_order, pmoe, store, broad_cache, deadline, out)
        log.info("Pseudo-MoE phase finished")
    usage_file = out / ("llm_usage_retry.json" if args.retry_errors_only else "llm_usage.json")
    usage_file.write_text(json.dumps(llm.usage.totals(), indent=2))

    if not args.no_judge:
        from judge import run_judging
        run_judging(out, llm, opn, workers=args.workers)
    if not args.no_report:
        from make_report import build_report
        build_report(out, REPO / "report")
    log.info("ALL DONE")


if __name__ == "__main__":
    main()
