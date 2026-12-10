#!/usr/bin/env bash
# Run several study scripts one after another (they share one Ollama server and one GPU).
#   nohup caffeinate -is bash runs/queue.sh smoke overnight open_full chunks10 > results/queue.log 2>&1 &
# smoke must pass, or nothing else runs. Each other study runs twice: the second pass resumes and
# retries whatever failed in the first (baselines, Pseudo-MoE, judge). A failing study doesn't stop the queue.
# Export OLLAMA_HOST first if the server isn't on localhost:11434.
set -uo pipefail
cd "$(dirname "$0")/.."

for name in "$@"; do
    script="runs/$name.sh"
    [[ -f "$script" ]] || { echo "queue: no $script" >&2; exit 2; }
    passes=2
    [[ "$name" == "smoke" ]] && passes=1
    for pass in $(seq 1 "$passes"); do
        echo "=== $(date '+%F %T') $name pass $pass/$passes"
        bash "$script"
        rc=$?
        echo "=== $(date '+%F %T') $name pass $pass exit $rc"
        if [[ "$name" == "smoke" && $rc -ne 0 ]]; then
            echo "queue: smoke failed; stopping" >&2
            exit 1
        fi
    done
done
echo "=== $(date '+%F %T') queue done"
