#!/usr/bin/env bash
# Study: chunks10_open
# chunks10's parameters on all 573 open questions, to compare with open_full (same questions, 5 / 10 / 100).
# About 36 h (baselines ~5 h, Pseudo-MoE ~14 h, judge ~17 h). Does not touch report/.
# Output: results/chunks10_open/  (study.json, results.jsonl, judgments.jsonl, traces/, run.log, invocations.jsonl)
# Resumable: rerun this script to continue. Changing a study parameter below needs a new NAME.
source "$(dirname "$0")/_preflight.sh"

# ---- run ----------------------------------------------------------------------------------
NAME="chunks10_open"
N_MCQ=0                   # TeleQnA Rel-18 MCQ (of 780); MCQ ablation is chunks10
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
BROAD_K=300               # Stage 2 chunks
CHUNKS_PER_EXPERT=10      # Stage 3 crib-sheet size
PREFILTER_K=20            # Stage 3 candidates per component judged by the LLM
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
