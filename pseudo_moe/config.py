"""Runtime settings. Every value can be overridden with an environment variable,
so the DB location (which moves between machines) never has to be edited in code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Repo root, for default paths
REPO_ROOT = Path(__file__).resolve().parent.parent


# Env var with a default
def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# All settings; env vars give the defaults
@dataclass
class Settings:
    # LanceDB index directory (contains chunks.lance/ and index_meta.json)
    db_path: Path = field(default_factory=lambda: Path(_env("PSEUDO_MOE_DB", str(REPO_ROOT / "data" / "3gpp_index"))))
    component_table: Path = field(default_factory=lambda: Path(
        _env("PSEUDO_MOE_COMPONENTS", str(REPO_ROOT / "Component_table" / "3gpp_quickref.csv"))))
    device: str = field(default_factory=lambda: _env("PSEUDO_MOE_DEVICE", "auto"))

    # LLM used by the orchestrator / assigner / experts: "ollama" (local Qwen) or "claude"
    llm_backend: str = field(default_factory=lambda: _env("PSEUDO_MOE_BACKEND", "ollama"))
    ollama_model: str = field(default_factory=lambda: _env("PSEUDO_MOE_OLLAMA_MODEL", "qwen3.6:35b"))
    ollama_host: str | None = field(default_factory=lambda: os.environ.get("OLLAMA_HOST"))
    ollama_num_ctx: int = field(default_factory=lambda: int(_env("PSEUDO_MOE_NUM_CTX", "32768")))
    # "0" off (default), "1" on, or a level "low" / "medium" / "high"
    ollama_think: bool | str = field(default_factory=lambda: {"0": False, "1": True}.get(
        _env("PSEUDO_MOE_THINK", "0"), _env("PSEUDO_MOE_THINK", "0")))
    claude_model: str = field(default_factory=lambda: _env("PSEUDO_MOE_CLAUDE_MODEL", "claude-opus-5-5"))
    claude_effort: str = field(default_factory=lambda: _env("PSEUDO_MOE_EFFORT", "medium"))

    # Dev response cache (off by default; never for evaluation runs)
    llm_cache: bool = field(default_factory=lambda: _env("PSEUDO_MOE_CACHE", "0") == "1")
    llm_cache_dir: Path = field(default_factory=lambda: Path(_env("PSEUDO_MOE_CACHE_DIR", str(REPO_ROOT / ".llm_cache"))))

    # Pipeline knobs (whiteboard numbers). Use 5 components during development for speed.
    max_components: int = field(default_factory=lambda: int(_env("PSEUDO_MOE_MAX_COMPONENTS", "8")))
    broad_k: int = 100               # Stage 2: chunks from naive RAG
    chunks_per_expert: int = 5       # Stage 3: crib-sheet size
    prefilter_k: int = 10            # Stage 3: candidates per component the LLM judges (pre-filter top-k)
    release_filter: list[int] | None = None   # e.g. [18] to avoid mixed-release duplicates
    mode: str = "single"             # Stage 1: "single" or "two_hop"

    # CLI traces go to <trace_dir>/<run name>/ (runs/ holds the run scripts, not their output)
    trace_dir: Path = field(default_factory=lambda: Path(_env("PSEUDO_MOE_TRACES", str(REPO_ROOT / "results"))))


# --- Study parameters shared by the pipeline CLI and eval/run_eval.py -------------------------

# Accepted --think values
THINK_LEVELS = ["off", "low", "medium", "high"]


def parse_release(value: str) -> list[int]:
    """'all' -> [] (no filter); '18' or '17,18' -> [18] / [17, 18]."""
    if value.strip().lower() == "all":
        return []
    return [int(x) for x in value.split(",") if x.strip()]


def add_study_args(ap, required: bool) -> None:
    """Every setting that changes a result. With required=True (evaluation) none may be left
    implicit, so a study's parameters are always on its command line and in its config."""
    g = ap.add_argument_group("study parameters" + (" (all required)" if required else ""))
    # Inputs
    g.add_argument("--db", required=required, help="LanceDB index directory (3gpp_index)")
    g.add_argument("--components", required=required, help="Component table CSV")
    # LLM
    g.add_argument("--backend", required=required, choices=["ollama", "claude"])
    g.add_argument("--model", required=required, help="Model name for the chosen backend")
    g.add_argument("--think", required=required, choices=THINK_LEVELS,
                   **({} if required else {"nargs": "?", "const": "low"}),
                   help="Ollama thinking level (off = no thinking)")
    g.add_argument("--num-ctx", type=int, required=required, help="Ollama context window")
    g.add_argument("--effort", required=required, help="Claude effort (ignored for ollama)")
    # Pipeline knobs
    g.add_argument("--mode", required=required, choices=["single", "two_hop"], help="Stage 1 mode")
    g.add_argument("--max-components", type=int, required=required, help="Stage 1 cap")
    g.add_argument("--broad-k", type=int, required=required, help="Stage 2 chunks")
    g.add_argument("--chunks-per-expert", type=int, required=required, help="Stage 3 crib-sheet size")
    g.add_argument("--prefilter-k", type=int, required=required,
                   help="Stage 3 candidates per component judged by the LLM (also the fallback search size)")
    g.add_argument("--release", type=parse_release, required=required,
                   help="Release filter: 'all', '18' or '17,18'")


def apply_study_args(s: Settings, a) -> Settings:
    """Copy the study flags that were given onto `s` (flags left as None keep the Settings value)."""
    # Inputs
    if a.db is not None:
        s.db_path = Path(a.db)
    if a.components is not None:
        s.component_table = Path(a.components)
    # LLM
    if a.backend is not None:
        s.llm_backend = a.backend
    if a.model is not None:
        setattr(s, "ollama_model" if s.llm_backend == "ollama" else "claude_model", a.model)
    if a.think is not None:
        s.ollama_think = False if a.think == "off" else a.think
    if a.num_ctx is not None:
        s.ollama_num_ctx = a.num_ctx
    if a.effort is not None:
        s.claude_effort = a.effort
    # Pipeline knobs
    if a.mode is not None:
        s.mode = a.mode
    if a.max_components is not None:
        s.max_components = a.max_components
    if a.broad_k is not None:
        s.broad_k = a.broad_k
    if a.chunks_per_expert is not None:
        s.chunks_per_expert = a.chunks_per_expert
    if a.prefilter_k is not None:
        s.prefilter_k = a.prefilter_k
    if a.release is not None:
        s.release_filter = a.release or None      # [] ("all") -> no filter
    return s


def git_state() -> dict:
    """Commit and dirty flag of the repo, recorded with every study."""
    import subprocess
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}
