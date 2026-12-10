#!/usr/bin/env bash
# Study: open_full
# All 573 DeepSpecs real-world open questions: Pseudo-MoE vs. no-RAG / RAG-5 / RAG-25, judged.
# Same parameters and seed as overnight, so its first 50 open questions are overnight's 50.
# About 25 h (baselines ~5 h, Pseudo-MoE ~10 h, judge ~10 h). Does not touch report/.
# Output: results/open_full/  (study.json, results.jsonl, judgments.jsonl, traces/, run.log, invocations.jsonl)
# Resumable: rerun this script to continue. Changing a study parameter below needs a new NAME.
source "$(dirname "$0")/_preflight.sh"

# ---- run ----------------------------------------------------------------------------------
NAME="open_full"
N_MCQ=0                   # TeleQnA Rel-18 MCQ (of 780); MCQ comes from overnight
N_OPEN=573                # DeepSpecs real-world open questions (all)
SEED=902                  # question sampling; same seed = same question order across studies
DEADLINE="08:00"          # HH:MM local; Pseudo-MoE starts no new question after this
WORKERS=4                 # parallel LLM calls; must match OLLAMA_NUM_PARALLEL

# ---- study parameters ---------------------------------------------------------------------
DB="${PSEUDO_MOE_DB:-data/3gpp_index}"  # index location (machine-specific, not part of the study)
COMPONENTS="Component_table/3gpp_quickref.csv"
BACKEND="ollama"
MODEL="qwen3.6:35b"
THINK="off"               # off | low | medium | high
NUM_CTX=32768
EFFORT="medium"           # Claude only; ignored for ollama
MODE="single"             # Stage 1: single | two_hop
MAX_COMPONENTS=8          # Stage 1 cap
BROAD_K=100               # Stage 2 chunks
CHUNKS_PER_EXPERT=5       # Stage 3 crib-sheet size
PREFILTER_K=10            # Stage 3 candidates per component judged by the LLM
RELEASE="18"              # 'all' | '18' | '17,18'

preflight "$BACKEND" "$DB" "$COMPONENTS"

# Baselines, Pseudo-MoE, judge (every parameter passed explicitly)
"$PY" eval/run_eval.py \
    --name "$NAME" --n-mcq "$N_MCQ" --n-open "$N_OPEN" --seed "$SEED" \
    --deadline "$DEADLINE" --workers "$WORKERS" \
    --db "$DB" --components "$COMPONENTS" \
    --backend "$BACKEND" --model "$MODEL" --think "$THINK" --num-ctx "$NUM_CTX" --effort "$EFFORT" \
    --mode "$MODE" --max-components "$MAX_COMPONENTS" --broad-k "$BROAD_K" \
    --chunks-per-expert "$CHUNKS_PER_EXPERT" --prefilter-k "$PREFILTER_K" --release "$RELEASE" \
    --no-report ${STEP_FLAGS[@]+"${STEP_FLAGS[@]}"}
# The report (report/) is built from overnight; this study's numbers are merged in separately.
