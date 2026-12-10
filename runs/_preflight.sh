# Sourced by every run script. Holds checks only, no study parameters: each script states its own.
set -euo pipefail

# Run from the repo root so relative paths in the scripts resolve.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Python from the project env (conda activate does not work in a non-interactive script).
PY="${CONDA_PREFIX:-}/bin/python"
if [[ "${CONDA_DEFAULT_ENV:-}" != "cse902-project" ]]; then
    PY="$(conda info --base 2>/dev/null)/envs/cse902-project/bin/python"
fi
[[ -x "$PY" ]] || { echo "preflight: cse902-project python not found ($PY)" >&2; exit 1; }

preflight() {   # usage: preflight <backend> <db dir> <components csv>
    local backend="$1" db="$2" comps="$3"
    # Inputs exist
    [[ -f "$comps" ]] || { echo "preflight: component table not found: $comps" >&2; exit 1; }
    if [[ -n "$db" && ! -f "$db/index_meta.json" ]]; then
        echo "preflight: no LanceDB index at $db (set PSEUDO_MOE_DB or copy it there)" >&2; exit 1
    fi
    # Ollama is up and new enough (0.18 cannot run qwen3.6)
    if [[ "$backend" == "ollama" ]]; then
        local v
        local host="${OLLAMA_HOST:-127.0.0.1:11434}"
        v="$(curl -s --max-time 5 "${host#http://}/api/version" | sed -E 's/.*"version":"([^"]*)".*/\1/')" || true
        if [[ -z "$v" ]]; then
            echo "preflight: Ollama is not running on $host. Start it with:" >&2
            echo "  OLLAMA_NUM_PARALLEL=4 ~/Applications/Ollama.app/Contents/Resources/ollama serve" >&2
            exit 1
        fi
        if [[ "$(printf '%s\n' "0.40.0" "$v" | sort -V | head -1)" != "0.40.0" ]]; then
            echo "preflight: Ollama server on $host is $v; need >= 0.40 (the /Applications 0.18 copy is running?)." >&2
            echo "  Stop it, then: OLLAMA_NUM_PARALLEL=4 ~/Applications/Ollama.app/Contents/Resources/ollama serve" >&2
            exit 1
        fi
    fi
    # Uncommitted code makes the recorded commit incomplete
    if [[ -n "$(git status --porcelain)" ]]; then
        echo "preflight: WARNING: uncommitted changes; the recorded commit will not fully describe this run." >&2
    fi
}

# Extra arguments to an eval script may only choose steps, never change a parameter.
STEP_FLAGS=()
for a in "$@"; do
    case "$a" in
        --skip-baselines|--skip-pmoe|--no-judge|--retry-errors-only) STEP_FLAGS+=("$a") ;;
        *) echo "only step flags may be passed (--skip-baselines --skip-pmoe --no-judge --retry-errors-only);" \
                "edit the script or copy it under a new NAME to change '$a'" >&2; exit 2 ;;
    esac
done
