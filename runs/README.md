# runs/

One script per study. Each script states every parameter that affects a result; nothing comes
from defaults or `PSEUDO_MOE_*` env vars (except the index location, `PSEUDO_MOE_DB`). The
Python entry points enforce this: `eval/run_eval.py` requires every flag, and both it and
`pseudo_moe.pipeline` require a `--name`.

| Script | Study | Size |
|---|---|---|
| `smoke.sh` | End-to-end check, all stages + judge | 3 MCQ + 2 open |
| `overnight.sh` | Main study: Pseudo-MoE vs. no-RAG / RAG-5 / RAG-25; builds `report/` | 200 MCQ + 50 open |
| `ablation_two_hop.sh` | Stage 1 `two_hop` instead of `single` | 50 MCQ + 15 open |
| `question.sh <name> "<question>"` | One question, prints components, crib sheets, answer | 1 |

```bash
bash runs/smoke.sh                                         # run or resume
bash runs/overnight.sh --skip-baselines --retry-errors-only  # redo failed Pseudo-MoE questions
bash runs/question.sh amf_smf "How does the AMF select an SMF?"
```

Only step flags (`--skip-baselines --skip-pmoe --no-judge --retry-errors-only`) may be passed
to an eval script. To change a parameter, copy the script, give it a new `NAME`, and edit it.

Output goes to `results/<NAME>/`. The first run writes `study.json`. A rerun under the same
name with different parameters is refused, so one directory never mixes two configurations.
Every invocation is appended to `invocations.jsonl` with its argv and git commit.

Same `SEED` = same question order, so a study with smaller `N_MCQ`/`N_OPEN` uses a prefix of
`overnight`'s sample and is directly comparable on those questions.

Before running: `OLLAMA_NUM_PARALLEL=4 ~/Applications/Ollama.app/Contents/Resources/ollama serve`
(>= 0.40; the preflight refuses the old 0.18 server).
