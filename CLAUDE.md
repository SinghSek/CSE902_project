# CLAUDE.md

CSE 902 course project: **Pseudo-Mixture of Experts through Knowledge-Informed Adaptive Retrieval**,
applied to 3GPP (5G) specifications. Builds on the DeepSpecs idea. The proposal is in
`Project Proposal Document.pdf`.

The idea: no fine-tuned experts. An orchestrator LLM picks the system components a query
involves. Each component gets a temporary **pseudo-expert**: an LLM whose system prompt is a
crib sheet of about 5 retrieved spec chunks about that component.

## Pipeline (from the whiteboard design)

| Stage | Module | Status |
|---|---|---|
| 1. Component ID: query + component table → LLM → component list | `pseudo_moe/orchestrator.py` | done (`single` and `two_hop` modes); run with local Qwen, about 25 s per query |
| 2. Broad retrieval: query → hybrid RAG → about 100 chunks | `pseudo_moe/retrieval.py` | done; 14 s model load, 1–4 s per query |
| 3. Filter: 100 chunks → about 5 per component, LLM judges by **component description, not chunk metadata** | `pseudo_moe/assigner.py` | done: description-embedding pre-filter (top 10) → parallel LLM judge 0–3 → targeted fallback search if < 2 score ≥ 2 |
| 4. Pseudo-experts: one system prompt (crib sheet) per component, run in parallel | `pseudo_moe/answering.py` | done |
| 5. Aggregator: merge expert answers or return them per component; list disagreements | `pseudo_moe/answering.py` | done (MCQ option / open answer + disagreements) |
| Evaluation: baselines (no-RAG, RAG-5, RAG-10 matched to Pseudo-MoE's ~10 distinct chunks, RAG-25), judge, IEEE report | `eval/` | done; first full run 2026-12-02 overnight (`results/overnight`) |

`PseudoMoE` (`pseudo_moe/pipeline.py`) runs Stages 1–5 with models loaded once; the CLI and
the evaluation both use it. Real questions select 1–4 components; about 85 s per question
(Stage 3 is the most expensive part). Stages 3 and 4 run up to 4 LLM calls in parallel.

## Evaluation (`eval/`)

- Data: `cse902_project_QAData/` (gitignored, 638 MB; see its README). We use
  `processed/telco_orag/3gpp_standard_rel18.jsonl` (780 TeleQnA Rel-18 MCQ, the same set as
  `chat3gpp/teleqna_rel18.jsonl`) and `processed/deepspecs/real_world_qa.jsonl` (573 open).
  MCQ options go only to generation, never to retrieval or the orchestrator.
- **Run studies through `runs/*.sh`** (see `runs/README.md`). Each script states every parameter;
  `eval/run_eval.py` requires all of them as flags (`--name`, `--n-mcq`, …, `--release`) and writes to
  `results/<name>/`. `study.json` pins the parameters; resuming a name with different ones is refused.
  `invocations.jsonl` records argv + git commit. No anonymous or default-parameter studies.
- Run several studies back to back with `runs/queue.sh` (each study runs twice; the second pass retries failures).
- `bash runs/overnight.sh`: random sample (seed 902), baselines first, then Pseudo-MoE interleaved MCQ/open until the
  deadline, then `judge.py` (pairwise win rate vs. no-RAG in both orders + 0–5 rubric, judge =
  same Qwen), then the report. Results are appended to `results.jsonl`; rerunning resumes.
  The cache is always off for evaluation.
- **Expert vote** (majority of the experts' MCQ options, no aggregator; ties → first Stage 1 component) is
  a derived MCQ system in the report (`expert_vote` in `eval/make_report.py`). It is scored from the
  Pseudo-MoE results' `expert_votes`, so it needs no extra run. It is MCQ only.
- `bash runs/report.sh` builds the report from several studies: MCQ and pipeline statistics from `overnight`,
  open questions from `open_full` (all 573), the crib-sheet ablation from `chunks10` / `chunks10_open`.
  Open questions are also judged head-to-head, Pseudo-MoE vs. RAG-25 (`h2h` in `judgments.jsonl`).
  Re-running the identical No-RAG baseline changed 12.5% of MCQ answers (Ollama batching is nondeterministic
  even at temperature 0), so MCQ differences of a few points are noise.
- `python eval/make_report.py results/<name>` [--open DIR --ablation-mcq DIR --ablation-open DIR] (main path required) rebuilds `report/report.pdf` (IEEEtran via
  `tectonic` in the conda env). Numbers come from `report/generated/*.tex` macros; the prose is
  in `report/report.tex` (copied from `eval/report_template.tex` only if missing, so hand edits survive).
- `results/` and `report/` are gitignored.

## Layout

- `Embeddings/Embed.py`: PDF → chunks → Qwen3 embeddings → LanceDB (+ BM25). Also the
  `search` CLI. `load_search_model`, `hybrid_search` and `build_where_from` are the library
  entry points that `pseudo_moe/retrieval.py` uses. Keep the CLI and the library on the same code.
- `Component_table/3gpp_quickref.{csv,json,md}`: 331 components, columns
  `component, category, description`. Categories: Network entity (104), Interface (79),
  Protocol (48), Procedure (100). The CSV is the source used in code.
- `pseudo_moe/`: the agentic pipeline. `config.py` (settings from env vars), `llm.py`
  (LLM interface, `OllamaLLM`, `ClaudeLLM`, `CachedLLM`, `FakeLLM`), `components.py`, `orchestrator.py`,
  `retrieval.py`, `assigner.py`, `answering.py` (experts, aggregator, baseline answerer), `trace.py`, `pipeline.py`.
- `scripts/fetch-release-pdfs/`: Rel-18 PDF downloader + scraped URL list.
- `data/3gpp_index/`: the LanceDB index (about 1.1 GB). **Not in git** (gitignored); share it outside
  the repo. `data/specs/rel18_pdfs/` (source PDFs) is gitignored too. Never commit DB files.
- `runs/`: one run script per study (`smoke.sh`, `overnight.sh`, `ablation_two_hop.sh`, `question.sh`)
  plus `_preflight.sh` (env, DB, Ollama >= 0.40 checks). Only `*.sh` and `README.md` are tracked.
  All output (eval results, CLI traces) goes to `results/<name>/`.

## Index / DB

- The LanceDB index is directory `3gpp_index/` with `chunks.lance/` and `index_meta.json`.
  Model: `Qwen/Qwen3-Embedding-4B`, dim 2560. About 105.8k chunks from 486 specs.
- Default location is `data/3gpp_index` (local, untracked). Override with `PSEUDO_MOE_DB=/path/to/3gpp_index`
  for a copy elsewhere. Never hard-code paths.
- LanceDB warns about 486 small fragments; `optimize()` would compact them but rewrites the data files.
- `source_path` in the index holds
  the indexer's machine paths and is informational only; chunk text is stored in the DB.
- Query embedding loads the 4B model (about 8 GB fp16). Load it once per process (`Retriever`).
- Duplicate releases: 23.501 is indexed as v16.6.0 **and** v18.12.0, and 23.167 as v17.2.0 **and** v18.2.0. Use
  `--release` / `Settings.release_filter` or remove duplicates per spec so experts don't get conflicting versions.

## Commands

```bash
conda activate cse902-project
pip install -r requirements.txt

python -m pytest -q tests                                 # offline, no DB, no API
bash runs/question.sh <name> "question"                  # one question, all parameters stated
bash runs/smoke.sh                                       # 5-question end-to-end eval
python -m pseudo_moe.pipeline "question" --name x --no-retrieval   # dev: Stage 1 only
python -m pseudo_moe.pipeline "question" --name x --dev            # dev: cached, 5 components
python Embeddings/Embed.py search "SUCI concealment" --db data/3gpp_index -k 5
```

### LLM backend

Default: **local Qwen via Ollama** (`PSEUDO_MOE_BACKEND=ollama`, model `qwen3.6:35b`).
- Needs Ollama **>= 0.40** (0.18 can't pull qwen3.6). The `/Applications` copy on the shared Mac is
  0.18 and owned by another account, so 0.40.19 runs from `~/Applications/Ollama.app`.
- `~/.zshrc` has `alias ollama="$HOME/Applications/Ollama.app/Contents/Resources/ollama"`, so
  `ollama` in an interactive terminal is the new version. **Aliases don't apply in scripts or
  non-interactive shells** (including Claude Code's Bash tool). There, `ollama` on PATH is still the
  old 0.18 binary (`/usr/local/bin/ollama`). Use the full path, or just talk to the server over HTTP
  as the Python client does. Check with `ollama --version` (should print 0.40.19).
- Start the server: `OLLAMA_NUM_PARALLEL=4 ollama serve` (logs: `~/.ollama/logs/`). Four parallel
  slots gave 2.25× throughput on the M1 Max; Stages 3–4 and the eval rely on it. It is not set to start at login,
  so after a reboot start it again before running the pipeline. Check: `curl localhost:11434/api/version`.
  Don't launch `/Applications/Ollama.app`; it starts the old 0.18 server on the same port. If it is already
  running (and can't be stopped), start the new server on another port with `OLLAMA_HOST=127.0.0.1:11435` and
  export the same `OLLAMA_HOST` for the run scripts; the code, preflight and health check all follow it.
- Context window is set explicitly (`PSEUDO_MOE_NUM_CTX`, default 32768). Ollama's default is too
  small for the full component table, and an overflow is silently truncated (the backend raises if it fills up).
- Thinking is **off by default**. `--think [low|medium|high]` / `PSEUDO_MOE_THINK=low` turns it on.
  Measured on Stage 1 (M1 Max, warm model): off takes about 25 s and was correct on the test
  questions after the "include named components" rule. `low` takes about 50 s. Plain on
  (`PSEUDO_MOE_THINK=1`) over-deliberates and ran past 20k tokens without answering.
  Thinking tokens count against `num_predict`; the backend adds `think_budget` headroom.
- Other models: `--model qwen3.8:27b`, or `PSEUDO_MOE_OLLAMA_MODEL`.
- **Model choice (measured, Stage 1, 2 test questions):** `qwen3.6:35b` got 14/14 components at
  10–27 s. `qwen3.5:9b` got 11/14 at 11–46 s, and `qwen3.5:4b` 7/14 at 9–28 s. The 35B is a
  mixture-of-experts model (about 3B active per token), so smaller dense models are *not* faster. Stay
  on the 35B. Only consider the 9B if memory gets tight (35B + embedder is about 31 GB of 64 GB).

### Dev speed-ups

- `--dev` = `--cache` + `--max-components 5`. Use it while building stages; **never for evaluation
  or quality tuning.** The cap drops real components (SIDF and ARPF on the auth question).
- `--cache` / `PSEUDO_MOE_CACHE=1`: `CachedLLM` saves each structured answer under `.llm_cache/`
  (gitignored), keyed by backend/model/think/num_ctx + prompts + schema + max_tokens. A repeated
  run of an unchanged stage takes ~0 s (22 s → 0.6 s on Stage 1). Editing a prompt or switching models
  misses automatically. Clear it with `rm -rf .llm_cache`. Traces record `cached_calls`.
- `PSEUDO_MOE_MAX_COMPONENTS` / `--max-components N` sets the Stage 1 cap on its own.

Alternative: `--backend claude` (`claude-opus-5-5`; credentials from `ant auth login` or `ANTHROPIC_API_KEY`).

## Conventions

- Every LLM call goes through `LLM.structured(system=..., user=..., schema=PydanticModel, stage=...)`.
  It returns a validated object and records tokens and latency by stage. Write new stages
  against the `LLM` interface and test them with `FakeLLM`. Tests must stay offline.
- Put long, stable prompt content (component table, chunk lists) in `system` and the
  per-query part in `user`, so prompt caching works. Keep table order stable.
- Match LLM-produced component names to the table with `ComponentTable.resolve`; never trust raw names.
- Every stage writes its inputs and outputs into the `Trace` (`with trace.stage("n_name") as rec:`).
  Evaluation reads these traces.
- The whiteboard numbers (`max_components=8`, `broad_k=100`, `chunks_per_expert=5`, `prefilter_k=10` Stage 3
  candidates judged per component) live in
  `Settings`. Treat them as experiment parameters, not constants.
