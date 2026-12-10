#!/usr/bin/env bash
# One question through Stages 1-5 with every parameter stated.
#   bash runs/question.sh <run name> "<question>"
# Output: results/<run name>/trace_<timestamp>.json (records the settings and git commit).
# Arguments: run name and question only
NAME="${1:?usage: runs/question.sh <run name> \"<question>\"}"
QUESTION="${2:?usage: runs/question.sh <run name> \"<question>\"}"
shift 2
[[ $# -eq 0 ]] || { echo "question.sh takes exactly two arguments; edit the script to change a parameter" >&2; exit 2; }
source "$(dirname "$0")/_preflight.sh"

# ---- study parameters ---------------------------------------------------------------------
DB="${PSEUDO_MOE_DB:-data/3gpp_index}"  # index location (machine-specific)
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
WORKERS=4                 # parallel LLM calls; must match OLLAMA_NUM_PARALLEL

preflight "$BACKEND" "$DB" "$COMPONENTS"

# Stages 1-5 on the question
"$PY" -m pseudo_moe.pipeline "$QUESTION" --name "$NAME" --workers "$WORKERS" \
    --db "$DB" --components "$COMPONENTS" \
    --backend "$BACKEND" --model "$MODEL" --think "$THINK" --num-ctx "$NUM_CTX" --effort "$EFFORT" \
    --mode "$MODE" --max-components "$MAX_COMPONENTS" --broad-k "$BROAD_K" \
    --chunks-per-expert "$CHUNKS_PER_EXPERT" --prefilter-k "$PREFILTER_K" --release "$RELEASE"
