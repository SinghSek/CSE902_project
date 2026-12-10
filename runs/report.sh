#!/usr/bin/env bash
# Build report/report.pdf from the studies it reports on:
#   MCQ, pipeline statistics, cost: overnight
#   open questions:                 open_full (all 573)
#   crib-sheet ablation:            chunks10 (MCQ) and chunks10_open (open; falls back to chunks10's 50)
source "$(dirname "$0")/_preflight.sh"
ABL_OPEN="results/chunks10_open"
[[ -f "$ABL_OPEN/judgments.jsonl" ]] || ABL_OPEN="results/chunks10"
"$PY" eval/make_report.py results/overnight --open results/open_full \
    --ablation-mcq results/chunks10 --ablation-open "$ABL_OPEN"
