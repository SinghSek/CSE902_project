"""Runtime settings. Every value can be overridden with an environment variable,
so the DB location (which moves between machines) never has to be edited in code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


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

    # Pipeline knobs (whiteboard numbers)
    max_components: int = 8          # Stage 1 cap
    broad_k: int = 100               # Stage 2: chunks from naive RAG
    chunks_per_expert: int = 5       # Stage 3: crib-sheet size
    release_filter: list[int] | None = None   # e.g. [18] to avoid mixed-release duplicates

    trace_dir: Path = field(default_factory=lambda: Path(_env("PSEUDO_MOE_TRACES", str(REPO_ROOT / "runs"))))
